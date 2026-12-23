"""Обучение мини-LLM: AdamW, warmup+cosine, grad clipping, CSV-лог, checkpoint, resume.

Запуск (из mini_llm_v2/):
    python src/train.py --config configs/train_small.yaml
Продолжение:
    python src/train.py --config configs/train_small.yaml --resume checkpoints/small_v1/checkpoint.pt
"""
import argparse
import csv
import itertools
import json
import math
import random
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import PackedTokenDataset  # noqa: E402
from src.model import ModelConfig, TransformerLM  # noqa: E402
from src.tokenizer import load_tokenizer  # noqa: E402


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def lr_factor(step: int, t_cfg: dict) -> float:
    warmup = t_cfg["warmup_steps"]
    total = t_cfg["max_steps"]
    if step < warmup:
        return (step + 1) / max(1, warmup)
    progress = min(1.0, (step - warmup) / max(1, total - warmup))
    min_frac = t_cfg.get("min_lr_frac", 0.1)
    return min_frac + (1.0 - min_frac) * 0.5 * (1.0 + math.cos(math.pi * progress))


class CsvLogger:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        is_new = not path.exists()
        self._f = open(path, "a", newline="", encoding="utf-8")
        self._w = csv.writer(self._f)
        if is_new:
            self._w.writerow(["step", "split", "loss", "ppl", "lr", "grad_norm", "tokens_seen", "elapsed_s"])
            self._f.flush()

    def log(self, row):
        self._w.writerow(row)
        self._f.flush()

    def close(self):
        self._f.close()


@torch.no_grad()
def evaluate(model, val_loader, device, max_batches):
    model.eval()
    losses = []
    for i, (x, y) in enumerate(val_loader):
        if i >= max_batches:
            break
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        _, loss = model(x, y)
        losses.append(loss.item())
    model.train()
    if not losses:
        raise RuntimeError("валидационный загрузчик пуст")
    mean = sum(losses) / len(losses)
    return mean, math.exp(mean)


def save_checkpoint(path, model, opt, sched, step, best_val, model_cfg, cfg, tokenizer_dir):
    rng = {"torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        rng["cuda"] = torch.cuda.get_rng_state_all()
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": opt.state_dict(),
            "scheduler": sched.state_dict(),
            "step": step,
            "best_val_loss": best_val,
            "model_config": asdict(model_cfg),
            "train_config": cfg,
            "tokenizer_dir": str(tokenizer_dir),
            "rng": rng,
        },
        path,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/train_small.yaml")
    ap.add_argument("--out", default=None, help="каталог запуска (по умолчанию checkpoints/<run.name>)")
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--resume", default=None)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    cfg = yaml.safe_load((ROOT / args.config).read_text(encoding="utf-8"))
    if args.max_steps is not None:
        cfg["training"]["max_steps"] = args.max_steps
    model_yaml = yaml.safe_load((ROOT / cfg["model_file"]).read_text(encoding="utf-8"))
    t_cfg = cfg["training"]

    run_dir = Path(args.out) if args.out else ROOT / "checkpoints" / cfg["run"]["name"]
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config_snapshot.yaml").write_text(
        yaml.safe_dump({"train": cfg, "model": model_yaml}, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )
    print(f"каталог запуска: {run_dir}")

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.backends.cudnn.benchmark = True
    set_seed(cfg["run"]["seed"])
    print(f"device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))

    tokenizer_dir = ROOT / cfg["tokenizer_dir"]
    tok, tok_cfg = load_tokenizer(tokenizer_dir)
    vocab_size = tok.get_vocab_size()
    if vocab_size != model_yaml["vocab_size"]:
        print(f"[info] vocab_size {model_yaml['vocab_size']} -> фактический {vocab_size} (из токенизатора)")
        model_yaml["vocab_size"] = vocab_size

    model_cfg = ModelConfig(**model_yaml)
    train_ds = PackedTokenDataset(ROOT / cfg["train_ids"], t_cfg["seq_len"])
    val_ds = PackedTokenDataset(ROOT / cfg["val_ids"], t_cfg["seq_len"])
    print(f"окна: train {len(train_ds):,} | val {len(val_ds):,} (seq_len={t_cfg['seq_len']})")

    train_loader = DataLoader(
        train_ds, batch_size=t_cfg["batch_size"], shuffle=True, drop_last=True,
        num_workers=0, pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(
        val_ds, batch_size=t_cfg["batch_size"], shuffle=False, drop_last=False,
        num_workers=0, pin_memory=(device.type == "cuda"),
    )

    model = TransformerLM(model_cfg).to(device)
    total_p, non_emb_p = model.num_params(non_embedding=False), model.num_params(non_embedding=True)
    print(f"параметров: {total_p:,} (без embedding: {non_emb_p:,})")

    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (decay if p.dim() >= 2 else no_decay).append(p)
    opt = torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": t_cfg["weight_decay"]},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=t_cfg["learning_rate"],
        betas=(0.9, 0.95),
        eps=1e-8,
    )
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_factor(s, t_cfg))

    start_step, best_val = 0, float("inf")
    if args.resume:
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=True)
        model.load_state_dict(ckpt["model"])
        opt.load_state_dict(ckpt["optimizer"])
        sched.load_state_dict(ckpt["scheduler"])
        start_step = int(ckpt["step"])
        best_val = float(ckpt.get("best_val_loss", float("inf")))
        torch.set_rng_state(ckpt["rng"]["torch"])
        if device.type == "cuda" and "cuda" in ckpt.get("rng", {}):
            torch.cuda.set_rng_state_all(ckpt["rng"]["cuda"])
        print(f"[resume] с шага {start_step}, best_val={best_val:.4f}")

    logger = CsvLogger(run_dir / "metrics.csv")
    ckpt_path = run_dir / "checkpoint.pt"
    best_path = run_dir / "checkpoint_best.pt"
    t0 = time.time()
    tokens_per_step = t_cfg["batch_size"] * t_cfg["seq_len"]

    def do_eval(step):
        nonlocal best_val
        vloss, vppl = evaluate(model, val_loader, device, t_cfg["eval_max_batches"])
        logger.log([step, "val", f"{vloss:.6f}", f"{vppl:.4f}", f"{sched.get_last_lr()[0]:.3e}", "", step * tokens_per_step, f"{time.time() - t0:.1f}"])
        print(f"  [eval] step {step} | val loss {vloss:.4f} | val ppl {vppl:.2f}")
        if vloss < best_val:
            best_val = vloss
            save_checkpoint(best_path, model, opt, sched, step, best_val, model_cfg, cfg, tokenizer_dir)
            print(f"  [ckpt] лучший сохранён: {best_path.name}")

    model.train()
    running_sum, running_n = 0.0, 0
    last_eval_step = None  # фикс проблемы B из stage1-аудита: без дубля финальной val-строки
    infinite_batches = itertools.chain.from_iterable(itertools.repeat(train_loader))
    for step_from_zero, (x, y) in enumerate(infinite_batches, start=start_step):
        step = step_from_zero + 1
        if step > t_cfg["max_steps"]:
            break
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        _, loss = model(x, y)
        if not torch.isfinite(loss):
            raise RuntimeError(f"loss NaN/Inf на шаге {step}")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), t_cfg["grad_clip"])
        if not torch.isfinite(grad_norm):
            raise RuntimeError(f"grad norm NaN/Inf на шаге {step}")
        opt.step()
        sched.step()

        running_sum += loss.item()
        running_n += 1

        if step % t_cfg["log_every"] == 0:
            avg = running_sum / running_n
            running_sum, running_n = 0.0, 0
            lr_now = sched.get_last_lr()[0]
            logger.log([step, "train", f"{avg:.6f}", f"{math.exp(avg):.4f}", f"{lr_now:.3e}", f"{float(grad_norm):.4f}", step * tokens_per_step, f"{time.time() - t0:.1f}"])
            print(f"step {step:5d} | train loss {avg:.4f} | ppl {math.exp(avg):7.2f} | lr {lr_now:.2e} | {time.time() - t0:.0f}s")

        if step % t_cfg["eval_every"] == 0:
            do_eval(step)
            last_eval_step = step
        if step % t_cfg["save_every"] == 0:
            save_checkpoint(ckpt_path, model, opt, sched, step, best_val, model_cfg, cfg, tokenizer_dir)

        if step >= t_cfg["max_steps"]:
            break

    # финал: eval (если на последнем шаге его ещё не было) + последний checkpoint + summary
    final_step = step  # переменная цикла всегда определена (хотя бы одна итерация с break)
    if final_step != last_eval_step:
        do_eval(final_step)
    save_checkpoint(ckpt_path, model, opt, sched, final_step, best_val, model_cfg, cfg, tokenizer_dir)

    summary = {
        "run": cfg["run"]["name"],
        "steps_done": final_step,
        "params_total": total_p,
        "params_non_embedding": non_emb_p,
        "vocab_size": vocab_size,
        "seq_len": t_cfg["seq_len"],
        "batch_size": t_cfg["batch_size"],
        "best_val_loss": best_val,
        "val_ppl_at_best": math.exp(best_val) if math.isfinite(best_val) else None,
        "tokens_seen": final_step * tokens_per_step,
        "wall_time_s": round(time.time() - t0, 1),
        "device": str(device),
        "metrics_csv": str(run_dir / "metrics.csv"),
    }
    (run_dir / "run_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.close()
    print("ИТОГ:", json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
