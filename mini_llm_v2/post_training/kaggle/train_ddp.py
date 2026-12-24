"""DDP-обёртка для scaling-прогона 60M на Kaggle (2x T4) — v2, аудит 25.12.

Соответствие src/train.py и scaling-протоколу (протокол не менялся):
  - эффективный batch 32: per-GPU 16 x 2 GPU; DDP all-reduce усредняет градиенты
    rank'ов -> градиент одного шага эквивалентен batch 32;
  - те же данные (train_ids/val_ids.npy), токенизатор, LR-расписание (warmup+cosine),
    weight-decay группы, grad_clip, eval-протокол: eval каждые eval_every шагов на
    val_ids, все 1440 окон (полный val, как в src/train.py);
  - checkpoint-формат: тот же набор полей (model/optimizer/scheduler/step/
    best_val_loss/model_config asdict/train_config/tokenizer_dir/rng) — загружается
    src/train.py --resume; модель DDP сохраняется через module.state_dict().

Отличия от src/train.py (задокументированы, влияние на сопоставимость):
  - порядок батчей: DistributedSampler(seed=1234) вместо DataLoader(shuffle=True);
    траектория обучения статистически эквивалентна, но не побитово совпадает;
  - dropout-маски различаются между rank (DDP не синхронизирует RNG);
    ожидаемое влияние на val loss — в пределах шума серии;
  - torch.manual_seed(seed) один на всех rank (init модели идентичен протоколу).

Windows/локальный тест: NCCL в этой сборке torch отсутствует и TCP-torchrun
блокируется firewall'ом; для локальных тестов world=1 задаётся
DDP_LOCAL_INIT_FILE=<путь> — тогда init через file-store (см. setup_distributed).
На Kaggle Linux эти ветки не используются: torchrun + nccl.

Запуск (Kaggle):
    torchrun --standalone --nproc_per_node=2 post_training/kaggle/train_ddp.py \
        --config configs/scaling_xlarge_60m.yaml [--max-steps N] [--resume]
"""
import argparse
import json
import math
import os
import sys
import time
from dataclasses import asdict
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

    Порядок: torch.cuda.set_device(local_rank) ДО init_process_group — требование
    NCCL (иначе операции могут привязаться к device 0 на всех rank).
    Бэкенд: nccl на Linux; gloo-fallback (локальная Windows-сборка без NCCL).
    DDP_LOCAL_INIT_FILE: file-store init для локальных тестов world=1 на Windows
    (torchrun-TCP там блокируется firewall'ом); на Kaggle не задавать.
    """
    in_torchrun = "RANK" in os.environ and int(os.environ.get("WORLD_SIZE", "1")) > 1
    local_file_init = os.environ.get("DDP_LOCAL_INIT_FILE")
    if not in_torchrun and not local_file_init:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return 0, 0, 1, device, False

    if torch.cuda.is_available():
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        torch.cuda.set_device(local_rank)          # ДО init_process_group (NCCL)
        device = torch.device("cuda", local_rank)
    else:
        local_rank, device = 0, torch.device("cpu")

    backend = "nccl" if (device.type == "cuda" and torch.distributed.is_nccl_available()) else "gloo"
    if local_file_init and not in_torchrun:
        init_file = Path(local_file_init)
        if init_file.exists():
            init_file.unlink()
        dist.init_process_group(backend=backend, init_method=f"file://{init_file}",
                                rank=0, world_size=1)
    else:
        dist.init_process_group(backend=backend)

    rank = dist.get_rank()
    world = dist.get_world_size()
    return rank, local_rank, world, device, True


def lr_factor(step, t_cfg):
    """Идентично src/train.py (warmup + cosine, min_lr_frac)."""
    warmup = t_cfg["warmup_steps"]
    total = t_cfg["max_steps"]
    if step < warmup:
        return (step + 1) / max(1, warmup)
    progress = min(1.0, (step - warmup) / max(1, total - warmup))
    min_frac = t_cfg.get("min_lr_frac", 0.1)
    return min_frac + (1.0 - min_frac) * 0.5 * (1.0 + math.cos(math.pi * progress))


class CsvLogger:
    """Тот же формат CSV, что в src/train.py: step,split,loss,ppl,lr,grad_norm,tokens_seen,elapsed_s."""

    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        is_new = not path.exists()
        self._f = open(path, "a", newline="", encoding="utf-8")
        import csv
        self._w = csv.writer(self._f)
        if is_new:
            self._w.writerow(["step", "split", "loss", "ppl", "lr", "grad_norm",
                              "tokens_seen", "elapsed_s"])
            self._f.flush()

    def log(self, row):
        self._w.writerow(row)
        self._f.flush()

    def close(self):
        self._f.close()


def evaluate(model, val_loader, device, max_batches, distributed):
    """Val loss на том же split и в том же объёме окон, что src/train.py.

    Конфигурация протокола проверена в main(): val_n=1440 делится на world без
    pad, и все 1440 unique окон покрываются без пересечений rank'ов, поэтому
    здесь никаких pad-допущений не требуется: rank проходит свои
    eval_batches_per_rank батчей, суммы (loss * n) all-reduce'ятся и делятся
    на фактически оценённые окна (все 1440, как в src/train.py).
    """
    was_training = model.training
    model.eval()
    loss_sum = torch.zeros(1, dtype=torch.float64, device=device)
    n_tok = torch.zeros(1, dtype=torch.float64, device=device)
    with torch.no_grad():
        for i, (x, y) in enumerate(val_loader):
            if i >= max_batches:
                break
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            _, loss = model(x, y)
            loss_sum += loss.detach().double() * x.size(0)
            n_tok += x.size(0)
    if distributed:
        dist.all_reduce(loss_sum)
        dist.all_reduce(n_tok)
    if was_training:
        model.train()
    if n_tok.item() == 0:
        raise RuntimeError("validation loader пуст — проверить val_ids и eval-бюджет")
    mean = (loss_sum / n_tok).item()
    return mean, math.exp(mean)


def save_checkpoint(path, model_ref, opt, sched, step, best_val, model_cfg, train_cfg,
                    tokenizer_dir, epoch, step_in_epoch, world, distributed, seed=None):
    """Формат совместим с src/train.py (те же ключи; model_config через asdict)."""
    rng = {"torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        rng["cuda"] = torch.cuda.get_rng_state_all()
    torch.save({
        "model": model_ref.module.state_dict() if distributed else model_ref.state_dict(),
        "optimizer": opt.state_dict(),
        "scheduler": sched.state_dict(),
        "step": step,
        "best_val_loss": best_val,
        "model_config": asdict(model_cfg),
        "train_config": train_cfg,
        "tokenizer_dir": str(tokenizer_dir),
        "rng": rng,
        "ddp_meta": {"world_size": world, "epoch": epoch,
                     "step_in_epoch": step_in_epoch,   # позиция sampler внутри эпохи
                     "sampler_seed": seed},
    }, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/scaling_xlarge_60m.yaml")
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--resume", action="store_true",
                    help="продолжить из out_dir/checkpoint.pt (шаг/optimizer/scheduler/RNG)")
    args = ap.parse_args()

    rank, local_rank, world, device, distributed = setup_distributed()
    cfg = yaml.safe_load((ROOT / args.config).read_text(encoding="utf-8"))
    model_yaml = yaml.safe_load((ROOT / cfg["model_file"]).read_text(encoding="utf-8"))
    t_cfg = dict(cfg["training"])
    if args.max_steps is not None:
        t_cfg["max_steps"] = args.max_steps
    cfg["training"] = dict(t_cfg)
    seed = cfg["run"]["seed"]

    if rank == 0:
        print(f"device: {device} | world_size: {world} | backend: "
              f"{dist.get_backend() if distributed else 'none (single-process)'}", flush=True)

    # RNG-стратегия: глобальный seed ОДИН для init модели (идентичная init на rank'ах —
    # в отличие от предыдущей версии seed+rank), но РАЗНЫЕ обучающие RNG-последовательности
    # по rank (dropout-маски различаются, как в стандартном DDP-обучении; все
    # rank'ы детерминированы в рамках прогона при известном seed).
    # ВНИМАНИЕ (p. 1.4 задания): при resume CUDA-RNG rank 0 восстанавливается ВСЕМ
    # rank'ам — точный multi-GPU dropout-resume НЕ поддерживается. Для ТЕКУЩЕГО
    # эксперимента это не влияет (dropout=0.0 в scaling-протоколе); при dropout>0
    # поведение изменилось бы. Проверка ниже делает ограничение явным.
    torch.manual_seed(seed + rank)
    np.random.seed(seed + rank)

    from src.tokenizer import load_tokenizer
    tok, _ = load_tokenizer(ROOT / cfg["tokenizer_dir"])
    # Жёсткая проверка токенизатора: протокол scaling-эксперимента зафиксирован на
    # vocab 8192; молчаливая подмена vocab_size изменила бы размерность embedding
    # и сломала сопоставимость с Small/Medium/Large и совместимость checkpoint.
    EXPECTED_VOCAB = 8192
    if tok.get_vocab_size() != EXPECTED_VOCAB:
        raise RuntimeError(
            f"Токенизатор имеет vocab_size={tok.get_vocab_size()}, ожидается "
            f"{EXPECTED_VOCAB}. Проверь {cfg['tokenizer_dir']} — вероятно, подключён "
            f"чужой токенизатор. Случайная подмена недопустима (протокол и checkpoint)")
    if tok.get_vocab_size() != model_yaml["vocab_size"]:
        raise RuntimeError(
            f"model_yaml vocab_size={model_yaml['vocab_size']} != токенизатор "
            f"{tok.get_vocab_size()} — конфигурация модели рассинхронизирована")

    model_cfg = ModelConfig(**model_yaml)
    train_ds = PackedTokenDataset(ROOT / cfg["train_ids"], t_cfg["seq_len"])
    val_ds = PackedTokenDataset(ROOT / cfg["val_ids"], t_cfg["seq_len"])
    per_gpu_bs = t_cfg["batch_size"] // world
    if t_cfg["batch_size"] % world != 0:
        raise RuntimeError(f"batch_size {t_cfg['batch_size']} не делится на world_size {world}")
    if rank == 0:
        print(f"окна: train {len(train_ds):,} | val {len(val_ds):,} (seq_len={t_cfg['seq_len']})")
        print(f"per-GPU batch {per_gpu_bs} x {world} GPU = эффективный {t_cfg['batch_size']} (протокол)", flush=True)

    # train: DistributedSampler, set_epoch() перед каждой эпохой (shuffle меняется,
    # rank'и получают непересекающиеся части)
    sampler = DistributedSampler(train_ds, num_replicas=world, rank=rank, shuffle=True,
                                 drop_last=True, seed=seed) if distributed else None
    loader = DataLoader(train_ds, batch_size=per_gpu_bs, shuffle=(sampler is None),
                        sampler=sampler, drop_last=True, num_workers=2,
                        pin_memory=(device.type == "cuda"), persistent_workers=False)

    # val: shuffle=False, drop_last=False; бюджет окон как в src/train.py:
    # eval_max_batches x global_batch окон суммарно по всем rank.
    # Стратегия (по заданию): не строить универсальный distributed-eval, а ЯВНО
    # проверять ограничения ТЕКУЩЕЙ конфигурации и падать с понятной ошибкой при
    # их нарушении — иначе pad-дубликаты могли бы молча попасть в метрики.
    val_sampler = DistributedSampler(val_ds, num_replicas=world, rank=rank, shuffle=False,
                                     drop_last=False) if distributed else None
    val_loader = DataLoader(val_ds, batch_size=per_gpu_bs, shuffle=False,
                            sampler=val_sampler, drop_last=False, num_workers=2,
                            pin_memory=(device.type == "cuda"))
    val_n = len(val_ds)
    global_eval_windows = t_cfg["eval_max_batches"] * t_cfg["batch_size"]
    # Ограничения текущего эксперимента (проверяются жёстко, см. задание п. 1.2):
    val_per_rank_total = math.ceil(val_n / world)      # sampler выдаёт ceil(n/world) на rank
    val_pad_total = val_per_rank_total * world - val_n # sum(pad) при n % world != 0
    if val_pad_total != 0:
        raise RuntimeError(
            f"Validation: val_n={val_n} не делится на world_size={world} "
            f"(pad-дубликатов было бы {val_pad_total}). DistributedSampler(pad) "
            f"молча учёл бы дубликаты в метриках — увеличить val или изменить конфиг")
    if val_n < world * per_gpu_bs:
        raise RuntimeError(f"Validation: val_n={val_n} меньше одного batch по rank")
    # все rank получают ровно val_n/world окон, без пересечений и без pad:
    eval_batches_per_rank = math.ceil(val_per_rank_total / per_gpu_bs)
    if eval_batches_per_rank != t_cfg["eval_max_batches"]:
        raise RuntimeError(
            f"Validation: требуется {eval_batches_per_rank} батчей/rank "
            f"для полного покрытия {val_n} окон, "
            f"но eval_max_batches={t_cfg['eval_max_batches']}"
        )
    # eval-бюджет протокола: 64 x 32 = 2048 ПОЗИЦИЙ > 1440 окон val — покрывается
    # весь val (как в src/train.py: его evaluate() идёт по всему val_loader, а не
    # до бюджета). Если бы бюджет был МЕНЬШЕ val — это изменение протокола:
    # явно падаем вместо молчаливой частичной оценки (п. 6 задания).
    if global_eval_windows < val_n:
        raise RuntimeError(
            f"eval-бюджет протокола ({global_eval_windows} = "
            f"eval_max_batches {t_cfg['eval_max_batches']} x batch {t_cfg['batch_size']}) "
            f"меньше validation ({val_n} окон): протокол предполагает оценку всего "
            f"val; изменение бюджета = изменение протокола — требует явного решения")
    if rank == 0:
        print(f"eval: val_n={val_n} окон, делится на {world} rank без pad; "
              f"{eval_batches_per_rank} батчей/rank x {per_gpu_bs} x {world} = {val_n} "
              f"уникальных окон (полный val, как в src/train.py)", flush=True)

    # модель: идентичная init на всех rank (общий seed внутри fork_rng); DDP при
    # создании broadcast'ит state_dict rank 0 — веса гарантированно одинаковы
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = TransformerLM(model_cfg).to(device)
    ddp_model = DDP(model, device_ids=[local_rank] if distributed else None) if distributed else model
    # DDP broadcast'ит state_dict rank 0 всем rank'ам в конструкторе — веса стали идентичными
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
    logger = CsvLogger(out_dir / "metrics.csv") if rank == 0 else None
    ckpt_path = out_dir / "checkpoint.pt"
    best_path = out_dir / "checkpoint_best.pt"

    start_step, best_val, start_epoch, start_step_in_epoch = 0, float("inf"), 0, 0
    if args.resume:
        if not ckpt_path.exists():
            raise FileNotFoundError(f"resume: не найден {ckpt_path}")
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        model.load_state_dict(ckpt["model"])           # ключи без 'module.' — совместимо
        opt.load_state_dict(ckpt["optimizer"])
        sched.load_state_dict(ckpt["scheduler"])
        start_step = int(ckpt["step"])
        current_factor = lr_factor(start_step, t_cfg)

        for group, base_lr in zip(opt.param_groups, sched.base_lrs):
            group["lr"] = base_lr * current_factor

        sched._last_lr = [group["lr"] for group in opt.param_groups]

        if rank == 0:
            print(
                f"[resume] LR пересчитан под max_steps={t_cfg['max_steps']}: "
                f"{sched.get_last_lr()[0]:.8e}",
                flush=True
            )
        best_val = float(ckpt.get("best_val_loss", float("inf")))
        meta = ckpt.get("ddp_meta", {})
        start_epoch = int(meta.get("epoch", 0))
        start_step_in_epoch = int(meta.get("step_in_epoch", 0))
        # Ограничение multi-GPU resume (p. 1.4): checkpoint хранит RNG rank 0;
        # восстановление его всем rank'ам точно воспроизводит dropout-потоки
        # только при dropout=0 (или world=1). Текущий протокол: dropout=0.0.
        if model_cfg.dropout != 0.0 and distributed and world > 1:
            raise RuntimeError(
                f"resume с dropout={model_cfg.dropout} и world={world} не поддерживает "
                f"точное воспроизведение dropout-масок (в checkpoint RNG rank 0). "
                f"Для dropout>0 на multi-GPU нужен per-rank RNG в checkpoint")
        torch.set_rng_state(ckpt["rng"]["torch"])
        if device.type == "cuda" and "cuda" in ckpt.get("rng", {}):
            torch.cuda.set_rng_state_all(ckpt["rng"]["cuda"])
        if rank == 0:
            print(f"[resume] с шага {start_step}, эпоха {start_epoch}, позиция в эпохе "
                  f"{start_step_in_epoch} батчей, best_val={best_val:.4f}", flush=True)
    if distributed:
        dist.barrier()   # все rank должны завершить resume до начала обучения

    tokens_per_step = t_cfg["batch_size"] * t_cfg["seq_len"]
    t0 = time.perf_counter()
    if rank == 0:
        torch.cuda.reset_peak_memory_stats()

    def do_eval(step):
        nonlocal best_val, eval_time_total, eval_count
        t_ev = time.perf_counter()
        vloss, vppl = evaluate(model, val_loader, device, eval_batches_per_rank, distributed)
        if rank == 0:
            logger.log([step, "val", f"{vloss:.6f}", f"{vppl:.4f}",
                        f"{sched.get_last_lr()[0]:.3e}", "", step * tokens_per_step,
                        f"{time.perf_counter() - t0:.1f}"])
            print(f"  [eval] step {step} | val loss {vloss:.4f} | val ppl {vppl:.2f}", flush=True)
            if vloss < best_val:
                best_val = vloss
                # step_in_epoch: фактическая позиция ВНУТРИ эпохи. do_eval вызывается
                # из цикла, где счётчик — batches_done_in_epoch (глобальный step
                # сюда передавать нельзя: это позиция с начала обучения, не эпохи)
                save_checkpoint(best_path, ddp_model, opt, sched, step, best_val, model_cfg,
                                cfg, ROOT / cfg["tokenizer_dir"], epoch, batches_done_in_epoch,
                                world, distributed, seed)
                print(f"  [ckpt] лучший сохранён: {best_path.name}", flush=True)
        if distributed:
            dist.barrier()   # best_val синхронен между rank перед следующим шагом
        eval_time_total += time.perf_counter() - t_ev
        eval_count += 1
        return vloss

    model.train()
    loss_sum, n = 0.0, 0            # локальная потеря rank (для отладки)
    loss_sum_global = 0.0           # средняя потеря по effective batch за ПОСЛЕДНИЙ log-интервал
                                    # (сбрасывается после каждого логирования — как src/train.py)
    step_times, last_t = [], time.perf_counter()
    grad_norm_last = None
    eval_time_total, eval_count = 0.0, 0
    epoch = start_epoch
    step = start_step
    eval_done_at = start_step if start_step > 0 else None

    resume_skip = start_step_in_epoch > 0
    while step < t_cfg["max_steps"]:
        if sampler is not None:
            sampler.set_epoch(epoch)          # корректная смена shuffle между эпохами
        batches_done_in_epoch = 0
        for x, y in loader:
            batches_done_in_epoch += 1
            if batches_done_in_epoch <= start_step_in_epoch and resume_skip:
                # resume: пропускаем уже обработанные в этой эпохе батчи
                # (sampler позиции детерминированы set_epoch(epoch)+seed)
                continue
            step += 1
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

            # loss этого rank — на ЛОКАЛЬНЫХ per_gpu_bs примерах; для метрики
            # effective batch усредняем по rank (all-reduce), иначе в metrics.csv
            # и summary попадает локальная потеря rank 0, а не общая (п. 5 задания)
            loss_sum += loss.item(); n += 1
            # all-reduce mean по rank'ам: общий loss на effective batch 32
            if distributed:
                loss_t = loss.detach().clone()
                dist.all_reduce(loss_t)
                loss_global = (loss_t / world).item()
            else:
                loss_global = loss.item()
            loss_sum_global += loss_global
            grad_norm_last = gn
            # тайминг шага: только train-время (п. 4 задания):
            #  - CUDA sync перед замером (асинхронность CUDA искажает per-step время);
            #  - eval-время НЕ входит в step_times (do_eval отдельно суммируется в
            #    eval_time_total, исключается из train-времени и не учитывается дважды
            #    в оценке полного прогона).
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            now = time.perf_counter()
            step_times.append(now - last_t); last_t = now

            if rank == 0 and step % t_cfg["log_every"] == 0:
                # среднее ПОСЛЕДНЕГО log-интервала (как в src/train.py: running_sum
                # сбрасывается после логирования) — среднее по effective batch (all-reduce)
                avg = loss_sum_global / n
                logger.log([step, "train", f"{avg:.6f}", f"{math.exp(avg):.4f}",
                            f"{sched.get_last_lr()[0]:.3e}", f"{float(gn):.4f}",
                            step * tokens_per_step, f"{now - t0:.1f}"])
                print(f"step {step:5d} | loss {avg:.4f} | lr {sched.get_last_lr()[0]:.2e} | "
                      f"{now - t0:.0f}s | {sum(step_times)/len(step_times):.2f} с/шаг", flush=True)
                loss_sum_global, n = 0.0, 0     # сброс интервала (согласовано с src/train.py)

            if step % t_cfg["save_every"] == 0 and rank == 0:
                save_checkpoint(ckpt_path, ddp_model, opt, sched, step, best_val, model_cfg,
                                cfg, ROOT / cfg["tokenizer_dir"], epoch, batches_done_in_epoch,
                                world, distributed, seed)
            if step % t_cfg["eval_every"] == 0:
                do_eval(step)
                eval_done_at = step
                # eval-время НЕ должно попадать в следующий step_times (комментарий
                # выше утверждает это, но last_t оставался до eval-времени -> sum(
                # step_times) включал периодические eval и в прогнозе полного прогона
                # eval учитывался дважды). Синхронизация CUDA + сброс last_t.
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                last_t = time.perf_counter()
            if step >= t_cfg["max_steps"]:
                break
        # epoch += 1 ТОЛЬКО если эпоха прошла до конца (не прервана по max_steps):
        # иначе в checkpoint попадает неверная эпоха и resume начнёт с другой перестановки
        if batches_done_in_epoch >= len(loader):
            epoch += 1
            batches_done_in_epoch = 0   # эпоха завершена: позиция в СЛЕДУЮЩЕЙ эпохе = 0
            # (без обнуления checkpoint содержал бы step_in_epoch == len(loader), и
            #  resume пропустил бы ВСЕ батчи новой эпохи)
        resume_skip = False   # пропуск только в первой (восстановленной) эпохе

    # финальный eval, если на последнем шаге не было (как в src/train.py)
    if eval_done_at != step:
        do_eval(step)
    if distributed:
        dist.barrier()
    if rank == 0:
        # финальный checkpoint: если последняя эпоха завершилась ровно на max_steps,
        # epoch уже инкрементирован и позиция обнулена; иначе — незавершённая эпоха
        save_checkpoint(ckpt_path, ddp_model, opt, sched, step, best_val, model_cfg,
                        cfg, ROOT / cfg["tokenizer_dir"], epoch, batches_done_in_epoch,
                        world, distributed, seed)

    if rank == 0:
        dt = time.perf_counter() - t0
        vram = torch.cuda.max_memory_allocated() / 2**30
        # последний val из CSV/кэша: берём из лучшего известного
        summary = {
            "steps_done": step, "world_size": world, "per_gpu_batch": per_gpu_bs,
            "effective_batch": per_gpu_bs * world,
            "train_loss_mean_last_log": (loss_sum_global / n) if n > 0 else None,
            # ^ среднее ПОСЛЕДНЕГО log-интервала (как CSV train-строки src/train.py);
            # имя поля оставлено для совместимости, но теперь это не среднее за весь запуск
            "grad_norm_last": float(grad_norm_last) if grad_norm_last is not None else None,
            "best_val_loss": best_val if math.isfinite(best_val) else None,
            "val_ppl_at_best": math.exp(best_val) if math.isfinite(best_val) else None,
            "eval_batches_per_rank": eval_batches_per_rank,
            "epoch": epoch,
            "sampler_seed": seed,
            "wall_s": round(dt, 1),
            # s_per_step: чистое train-время/шаг (CUDA-sync'd, без eval-времени,
            # т.к. do_eval замеряется отдельно и вычитается из train_time_s) —
            # по нему считается прогноз полного прогона, без двойного учёта eval
            "s_per_step": round(sum(step_times) / max(len(step_times), 1), 2),
            "train_time_s": round(sum(step_times), 1),   # суммарное train-время шагов
            "eval_time_s": round(eval_time_total, 1),
            "eval_count": eval_count,
            "eval_s_per_call": round(eval_time_total / max(eval_count, 1), 1),
            "vram_peak_gb": round(vram, 3),
            "loss_finite": True, "grads_finite": True,
            "max_steps_config": t_cfg["max_steps"],
            "seed": seed,
        }
        (out_dir / "ddp_summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        print("SUMMARY:", json.dumps(summary), flush=True)
    if logger is not None:
        logger.close()

    if distributed:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
