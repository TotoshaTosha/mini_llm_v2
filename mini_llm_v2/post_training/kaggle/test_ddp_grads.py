"""Численная проверка DDP-корректности (v2, самодостаточная): 2 реальных процесса,
per-rank batch 16, mean all-reduce. Сравнение градиента DDP с градиентом одиночного
процесса на полном batch 32 выполняется ВНУТРИ rank 0 (та же сессия RNG, не
зависит от межсессионных различий).

Запуск: post_training/.venv/Scripts/python post_training/kaggle/test_ddp_grads.py
(на Windows mp.spawn требует запуска из файла, не из stdin)
"""
import os
import tempfile

import torch
import torch.multiprocessing as mp

OUT_DIR = os.path.join(tempfile.gettempdir(), "ddp_grad_eq")
os.makedirs(OUT_DIR, exist_ok=True)
INIT_FILE = os.path.join(OUT_DIR, "init_v2")
SEED = 1234
B = 32


def worker(rank, world, full_x, full_y):
    try:
        import torch.distributed as dist
        from torch.nn.parallel import DistributedDataParallel as DDP

        # INIT_FILE удаляется В main() до spawn (п. 7 задания): удаление в worker
        # rank 0 создавало гонку — rank 1 мог начать рандеву до удаления файла.
        dist.init_process_group(backend="gloo", init_method=f"file://{INIT_FILE}",
                                rank=rank, world_size=world)
        torch.manual_seed(SEED)                     # идентичная init модели на rank'ах
        m = torch.nn.Linear(8, 8, bias=False)
        ddp = DDP(m)
        half = full_x.size(0) // world
        x = full_x[rank * half:(rank + 1) * half]
        y = full_y[rank * half:(rank + 1) * half]
        loss = ((ddp(x) - y) ** 2).mean()
        loss.backward()                             # all-reduce(mean) внутри backward
        g_ddp = ddp.module.weight.grad.clone()

        if rank == 0:
            # baseline в том же процессе: полный batch 32, та же init модели.
            # ВАЖНО: loss_ddp — это loss rank 0 на ЛОКАЛЬНЫХ 16 примерах (DDP
            # усредняет градиенты, а не loss-значения); сравниваются ТОЛЬКО градиенты.
            torch.manual_seed(SEED)
            m_single = torch.nn.Linear(8, 8, bias=False)
            loss_single = ((m_single(full_x) - full_y) ** 2).mean()
            loss_single.backward()
            g_single = m_single.weight.grad.clone()
            diff = (g_ddp - g_single).abs().max().item()
            torch.save({"diff": diff, "loss_ddp_rank0": loss.item(),
                        "loss_single": loss_single.item()},
                       os.path.join(OUT_DIR, "result.pt"))
        dist.destroy_process_group()
    except Exception:  # noqa: BLE001
        import traceback
        with open(os.path.join(OUT_DIR, f"err_{rank}.txt"), "w", encoding="utf-8") as f:
            traceback.print_exc(file=f)
        raise


if __name__ == "__main__":
    torch.manual_seed(SEED)
    full_x = torch.randn(B, 8)
    full_y = torch.randn(B, 8)

    # очистка артефактов прошлых прогонов ДО запуска процессов (включая INIT_FILE:
    # file-store создаётся в момент рандеву, stale-файл от прошлого прогона
    # указывал бы на чужие процессы)
    for f in ("result.pt", "err_0.txt", "err_1.txt", os.path.basename(INIT_FILE)):
        p = os.path.join(OUT_DIR, f)
        if os.path.exists(p):
            os.remove(p)
    mp.spawn(worker, args=(2, full_x, full_y), nprocs=2, join=True)

    res = os.path.join(OUT_DIR, "result.pt")
    err = os.path.join(OUT_DIR, "err_0.txt")
    if os.path.exists(err):
        print(open(err, encoding="utf-8").read())
        raise SystemExit(1)
    r = torch.load(res, weights_only=True)
    print(f"loss rank0 (локальные 16 примеров)={r['loss_ddp_rank0']:.6f} | "
          f"loss single (batch 32)={r['loss_single']:.6f} — loss-значения НЕ сравниваются "
          f"(DDP усредняет градиенты, не loss)")
    print(f"max|grad_DDP(2x16, mean all-reduce) - grad_single(batch 32)| = {r['diff']:.3e}")
    assert r["diff"] < 1e-6, "градиент DDP не эквивалентен batch 32!"
    print("PASS: градиент DDP эквивалентен одиночному batch 32 — эффективный batch "
          "протокола сохранён")
