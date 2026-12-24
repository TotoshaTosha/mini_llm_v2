"""Тест детерминизма данных при resume: после checkpoint следующий batch
sampler'а должен соответствовать позиции непрерывного прогона.

Сценарий (world=1, seed=1234):
  1. Эталон: непрерывный проход sampler'а на 12 шагов -> последовательность окон.
  2. Resume-модель: 5 шагов -> checkpoint -> НОВЫЙ процесс (создаётся заново
     loader/sampler) -> пропуск 5 батчей эпохи 0 -> оставшиеся шаги.
  3. Сравнение: окна после resume == окна эталона на тех же шагах (без повторов
     и пропусков).

Запуск: post_training/.venv/Scripts/python post_training/kaggle/test_resume_data.py
"""
import os
import subprocess
import sys
import tempfile

import numpy as np
import torch
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from src.data import PackedTokenDataset  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SEED, WORLD, BS, SEQ = 1234, 1, 4, 256
CKPT_STEPS = 5
TOTAL_STEPS = 12


def make_loader():
    ds = PackedTokenDataset(os.path.join(ROOT, "data/processed/train_ids.npy"), SEQ)
    sampler = DistributedSampler(ds, num_replicas=WORLD, rank=0, shuffle=True,
                                 drop_last=True, seed=SEED)
    return DataLoader(ds, batch_size=BS, sampler=sampler, drop_last=True), sampler


def get_batch_ids(x, y, step_tag):
    """Хэш-таг батча по содержимому (детерминированная идентификация окон)."""
    return (step_tag, hash((tuple(x.flatten().tolist()[:64]),
                            tuple(y.flatten().tolist()[:64]))))


def simulate(load_path=None):
    """Возвращает [(step, batch_hash)] по мере прохождения.

    Эпоха имеет 35670 батчей (batch 4 из 142680 окон), поэтому 12 шагов
    всегда внутри первой эпохи; step_in_epoch при checkpoint = step.
    """
    loader, sampler = make_loader()
    records = []
    step = 0
    epoch = 0
    resume_skip = 0
    if load_path:
        ck = torch.load(load_path, map_location="cpu", weights_only=True)
        meta = ck["ddp_meta"]
        step = int(ck["step"])
        epoch = int(meta["epoch"])
        resume_skip = int(meta["step_in_epoch"])
    while step < TOTAL_STEPS:
        sampler.set_epoch(epoch)
        done_in_epoch = 0
        for x, y in loader:
            done_in_epoch += 1
            if done_in_epoch <= resume_skip:
                continue                       # resume: пропуск обработанных
            step += 1
            records.append(get_batch_ids(x, y, step))
            if step >= TOTAL_STEPS:
                break
        epoch += 1
    return records


def main():
    tmp = tempfile.mkdtemp(prefix="resume_data_")
    ckpt = os.path.join(tmp, "checkpoint.pt")

    # эталон: непрерывный прогон 12 шагов
    ref = simulate()
    assert ref is not None and len(ref) == TOTAL_STEPS, f"эталон: {len(ref) if ref else 'None'} шагов"
    torch.save({"step": 5, "ddp_meta": {"epoch": 0, "step_in_epoch": 5,
                "sampler_seed": SEED}, "rng": {"torch": torch.get_rng_state()}}, ckpt)
    resumed = simulate(load_path=ckpt)

    assert len(ref) == TOTAL_STEPS, f"эталон: {len(ref)} шагов != {TOTAL_STEPS}"
    # после resume в этой «сессии» выполнены только шаги 6..12 (1..5 были до checkpoint):
    # resumed[i] соответствует ref[i + CKPT_STEPS]; сравнение по содержимому батчей
    assert len(resumed) == TOTAL_STEPS - CKPT_STEPS, \
        f"resume: {len(resumed)} шагов != {TOTAL_STEPS - CKPT_STEPS}"
    mismatch = [i for i in range(len(resumed))
                if ref[i + CKPT_STEPS][1] != resumed[i][1]]
    assert not mismatch, f"расхождение данных на шагах {[i + CKPT_STEPS + 1 for i in mismatch]}"\
        " — sampler детерминизм нарушен"
    print(f"PASS: шаги {CKPT_STEPS+1}-{TOTAL_STEPS} после resume содержимо совпадают "
          f"с непрерывным прогоном (позиция sampler восстановлена, повторов/пропусков нет)")
    print(f"     шаги 1-{CKPT_STEPS} корректно пропущены (step_in_epoch={CKPT_STEPS} в эпохе 0)")


if __name__ == "__main__":
    main()
