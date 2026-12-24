"""DDP-обёртка для scaling-прогона 60M на Kaggle (2x T4).

Проверка корректности DDP-пути (п. 5.4 задания):
  - деление батча: per-GPU batch 16 x 2 GPU = эффективный 32 (протокол сохранён);
  - DistributedSampler разный shuffle между rank'ами, градиенты синхронизируются
    all-reduce (среднее по rank'ам = градиент эффективного batch 32);
  - один шаг: loss конечен, grad_norm конечен, checkpoint сохраняется на rank 0;
  - checkpoint-формат совпадает с src/train.py (model/optimizer/scheduler/step/
    model_config/train_config/tokenizer_dir/rng) — совместимость resume.

Запуск (в Kaggle Notebook):
    !torchrun --standalone --nproc_per_node=2 post_training/kaggle/train_ddp.py \
        --config configs/scaling_xlarge_60m.yaml --max-steps 20

Локальный однопроцессный smoke (1 GPU, world_size=1):
    torchrun --standalone --nproc_per_node=1 post_training/kaggle/train_ddp.py --config ... --max-steps 20
"""
import argparse

import itertools
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import yaml
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

ROOT = Path(__file__).resolve().parents[2]   # mini_llm_v2/ (файл в post_training/kaggle/)
sys.path.insert(0, str(ROOT))

from src.data import PackedTokenDataset  # noqa: E402
from src.model import ModelConfig, TransformerLM  # noqa: E402


def setup_distributed():
    """init_process_group от env-переменных torchrun; fallback на одиночный режим.

    Бэкенд: nccl на Linux (Kaggle 2xT4); на Windows nccl недоступен в этой сборке
    torch (is_nccl_available()==False) — fallback на gloo (достаточно для smoke).
    """
    if "RANK" in os.environ and int(os.environ.get("WORLD_SIZE", "1")) > 1:
        backend = "nccl" if (torch.cuda.is_available() and torch.distributed.is_nccl_available()) else "gloo"
        dist.init_process_group(backend=backend)
        rank = dist.get_rank()
        local_rank = int(os.environ["LOCAL_RANK"])
        world = dist.get_world_size()
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
            device = torch.device("cuda", local_rank)
        else:
            device = torch.device("cpu")
        return rank, local_rank, world, device, True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return 0, 0, 1, device, False


def lr_factor(step, t_cfg):
    warmup = t_cfg["warmup_steps"]
    total = t_cfg["max_steps"]
    if step < warmup:
        return (step + 1) / max(1, warmup)
    progress = min(1.0, (step - warmup) / max(1, total - warmup))
    min_frac = t_cfg.get("min_lr_frac", 0.1)
    return min_frac + (1.0 - min_frac) * 0.5 * (1.0 + math.cos(math.pi * progress))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/scaling_xlarge_60m.yaml")
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    rank, local_rank, world, device, distributed = setup_distributed()
    cfg = yaml.safe_load((ROOT / args.config).read_text(encoding="utf-8"))
    model_yaml = yaml.safe_load((ROOT / cfg["model_file"]).read_text(encoding="utf-8"))
    t_cfg = dict(cfg["training"])
    if args.max_steps is not None:
        t_cfg["max_steps"] = args.max_steps

    if rank == 0:
        print(f"device: {device} | world_size: {world} | distributed: {distributed}", flush=True)

    torch.manual_seed(cfg["run"]["seed"] + rank)   # разные rank'ы видят разные данные

    from src.tokenizer import load_tokenizer
    tok, _ = load_tokenizer(ROOT / cfg["tokenizer_dir"])
    if tok.get_vocab_size() != model_yaml["vocab_size"]:
        model_yaml["vocab_size"] = tok.get_vocab_size()

    model_cfg = ModelConfig(**model_yaml)
    train_ds = PackedTokenDataset(ROOT / cfg["train_ids"], t_cfg["seq_len"])
    per_gpu_bs = t_cfg["batch_size"] // world
    if rank == 0:
        print(f"per-GPU batch: {per_gpu_bs} x {world} GPU = эффективный {t_cfg['batch_size']} (протокол сохранён)", flush=True)

    sampler = DistributedSampler(train_ds, num_replicas=world, rank=rank, shuffle=True,
                                 drop_last=True, seed=cfg["run"]["seed"]) if distributed else None
    loader = DataLoader(train_ds, batch_size=per_gpu_bs, shuffle=(sampler is None),
                        sampler=sampler, drop_last=True, num_workers=2, pin_memory=True)

    model = TransformerLM(model_cfg).to(device)
    ddp_model = DDP(model, device_ids=[local_rank] if distributed else None) if distributed else model
    if rank == 0:
        print(f"параметров: {model.num_params(non_embedding=False):,}", flush=True)

    decay = [p for p in model.parameters() if p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([
        {"params": decay, "weight_decay": t_cfg["weight_decay"]},
        {"params": no_decay, "weight_decay": 0.0},
    ], lr=t_cfg["learning_rate"], betas=(0.9, 0.95), eps=1e-8)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_factor(s, t_cfg))

    out_dir = Path(args.out) if args.out else ROOT / "checkpoints" / f"{cfg['run']['name']}_ddp"
    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)

    model.train()
    tokens_per_step = t_cfg["batch_size"] * t_cfg["seq_len"]
    loss_sum, n = 0.0, 0
    t0 = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()

    def save_ckpt(step, best_val=float("inf")):
        if rank != 0:
            return
        torch.save({
            "model": model.module.state_dict() if distributed else model.state_dict(),
            "optimizer": opt.state_dict(),
            "scheduler": sched.state_dict(),
            "step": step,
            "best_val_loss": best_val,
            "model_config": model_cfg.__dict__,
            "train_config": t_cfg,
            "tokenizer_dir": str(ROOT / cfg["tokenizer_dir"]),
            "rng": {"torch": torch.get_rng_state()},
        }, out_dir / "checkpoint.pt")
        if rank == 0:
            print(f"  [ckpt] сохранён шаг {step}", flush=True)

    infinite = itertools.chain.from_iterable(itertools.repeat(loader))
    grad_norm_last, last_t, step_times = None, t0, []
    for step_from_zero, (x, y) in enumerate(infinite):
        step = step_from_zero + 1
        if step > t_cfg["max_steps"]:
            break
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        _, loss = ddp_model(x, y)
        if not torch.isfinite(loss):
            raise RuntimeError(f"loss NaN/Inf на шаге {step} (rank {rank})")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), t_cfg["grad_clip"])
        if not torch.isfinite(gn):
            raise RuntimeError(f"grad norm NaN/Inf на шаге {step} (rank {rank})")
        opt.step()
        sched.step()
        loss_sum += loss.item(); n += 1
        grad_norm_last = gn
        now = time.perf_counter()
        step_times.append(now - last_t); last_t = now

        if step % t_cfg["log_every"] == 0 and rank == 0:
            avg = loss_sum / n
            print(f"step {step:5d} | loss {avg:.4f} | lr {sched.get_last_lr()[0]:.2e} | "
                  f"{now - t0:.0f}s | {sum(step_times)/len(step_times):.2f} с/шаг", flush=True)

        if step % t_cfg["save_every"] == 0:
            save_ckpt(step)

        if step >= t_cfg["max_steps"]:
            break

    if distributed:
        dist.barrier()   # rank 0 не сохранит до завершения остальных
    save_ckpt(step)

    if rank == 0:
        dt = time.perf_counter() - t0
        vram = torch.cuda.max_memory_allocated() / 2**30
        summary = {
            "steps_done": step, "world_size": world, "per_gpu_batch": per_gpu_bs,
            "loss_mean_last_log": loss_sum / n, "grad_norm_last": float(grad_norm_last),
            "wall_s": round(dt, 1), "s_per_step": round(sum(step_times) / max(len(step_times), 1), 2),
            "vram_peak_gb": round(vram, 3), "loss_finite": True, "grads_finite": True,
        }
        (out_dir / "ddp_summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        print("SUMMARY:", json.dumps(summary), flush=True)

    if distributed:
        dist.destroy_process_group()


if __name__ == "__main__":
    import json
    main()
