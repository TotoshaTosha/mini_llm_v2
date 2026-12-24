"""Тест resume через границу эпохи (п. 1.1B задания) — сравнение ПОЛНЫХ тензоров.

Сценарий: эпоха короче, чем полный прогон, поэтому прогон проходит границу эпохи.

  Эталон:  непрерывный прогон N шагов через 2 эпохи -> последовательность батчей.
  Resume:  checkpoint на шаге K1 (внутри эпохи 0) -> новая сессия -> продолжение
           через границу эпохи 0/1 -> checkpoint на шаге K2 -> продолжение.
  Сравнение: torch.equal / sha256 ПОЛНЫХ тензоров x и y каждого шага.
  Проверяется: отсутствие пропусков и повторов; корректность
  step_in_epoch на всех трёх checkpoint'ах (внутри эпохи и на границе).

Маленькая модель (d_model=64, 2 слоя) — тест данных sampler'а, не скорости.
Запуск: post_training/.venv/Scripts/python post_training/kaggle/test_epoch_boundary.py
"""
import hashlib
import os
import sys
import tempfile

import numpy as np
import torch
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)

from src.data import PackedTokenDataset  # noqa: E402

SEED = 1234
BS = 8
SEQ = 256
K1 = 4           # checkpoint внутри эпохи 0 (эпоха = 7 батчей)
K2 = 12          # checkpoint после границы эпохи (в эпохе 1, позиция 5)
TOTAL = 22       # полный эталонный прогон (3+ эпохи)
OUT = os.path.join(tempfile.gettempdir(), "epoch_boundary_test")
# путь к train_ids: по умолчанию полный датасет; main() подменяет на короткий
# фрагмент для теста границы эпохи (7 батчей/эпоху вместо 17835)
TRAIN_IDS_OVERRIDE = None


def batch_digest(x, y):
    """SHA256 от полных байтов тензоров (не hash(), не первые 64 токена)."""
    h = hashlib.sha256()
    h.update(x.contiguous().numpy().tobytes())
    h.update(y.contiguous().numpy().tobytes())
    return h.hexdigest()


def run_segment(load_path=None, stop_at=None):
    """Симуляция train_ddp-цикла: сегмент с опциональным resume.

    Возвращает (records, final_meta), records = [(step, digest)].
    Логика epoch/step_in_epoch — точная копия train_ddp.py.
    """
    ds = PackedTokenDataset(TRAIN_IDS_OVERRIDE or
                            os.path.join(ROOT, "data/processed/train_ids.npy"), SEQ)
    sampler = DistributedSampler(ds, num_replicas=1, rank=0, shuffle=True,
                                 drop_last=True, seed=SEED)
    loader = DataLoader(ds, batch_size=BS, sampler=sampler, drop_last=True)
    n_batches_per_epoch = len(loader)

    step, epoch, start_step_in_epoch = 0, 0, 0
    if load_path:
        ck = torch.load(load_path, map_location="cpu", weights_only=True)
        meta = ck["ddp_meta"]
        step = int(ck["step"])
        epoch = int(meta["epoch"])
        start_step_in_epoch = int(meta["step_in_epoch"])

    records = []
    resume_skip = start_step_in_epoch > 0
    limit = stop_at if stop_at is not None else TOTAL
    last_batches_done = 0

    while step < limit:
        sampler.set_epoch(epoch)
        batches_done_in_epoch = 0
        for x, y in loader:
            batches_done_in_epoch += 1
            if batches_done_in_epoch <= start_step_in_epoch and resume_skip:
                continue
            step += 1
            records.append((step, batch_digest(x, y)))
            if step >= limit:
                break
        # --- точная копия epoch-логики train_ddp.py (после фикса дефекта B) ---
        if batches_done_in_epoch >= n_batches_per_epoch:
            epoch += 1
            batches_done_in_epoch = 0
        resume_skip = False
        last_batches_done = batches_done_in_epoch

    final_meta = {"epoch": epoch, "step_in_epoch": last_batches_done,
                  "sampler_seed": SEED}
    return records, final_meta


def save_ckpt(path, step, meta):
    torch.save({"step": step, "ddp_meta": meta,
                "rng": {"torch": torch.get_rng_state()}}, path)


def main():
    os.makedirs(OUT, exist_ok=True)
    ck1 = os.path.join(OUT, "ckpt_k1.pt")
    ck2 = os.path.join(OUT, "ckpt_k2.pt")

    # --- setup: короткий датасет для теста границы эпохи ---
    # Реальная эпоха train-датасета огромна (17835 батчей при BS=8), поэтому для
    # теста ГРАНИЦЫ ЭПОХИ подменяем датасет на короткий фрагмент (7 батчей/эпоху).
    # Это валидно: sampler/epoch-логика train_ddp.py не зависит от длины датасета.
    import numpy as _np
    full = _np.load(os.path.join(ROOT, "data/processed/train_ids.npy"), mmap_mode="r")
    short_path = os.path.join(OUT, "train_ids_short.npy")
    _np.save(short_path, _np.asarray(full[:((7 * BS + 1) * SEQ + 1)]))
    global TRAIN_IDS_OVERRIDE
    TRAIN_IDS_OVERRIDE = short_path

    ds_short = PackedTokenDataset(short_path, SEQ)
    n_per_epoch = len(DataLoader(ds_short, batch_size=BS,
                                 sampler=DistributedSampler(ds_short, num_replicas=1,
                                                            rank=0, shuffle=True,
                                                            drop_last=True, seed=SEED),
                                 drop_last=True))
    assert K1 < n_per_epoch < K2, \
        f"тест настроен неверно: K1={K1}, эпоха={n_per_epoch}, K2={K2} — граница не пересекается"
    print(f"[setup] короткий датасет: {(7*BS+1)*SEQ+1} токенов -> {n_per_epoch} батчей/эпоху "
          f"(граница между K1={K1} и K2={K2}; всего {TOTAL} шагов = {TOTAL/n_per_epoch:.1f} эпох)")

    # --- эталон: непрерывный прогон на коротком датасете (много эпох) ---
    ref, _ = run_segment()
    assert len(ref) == TOTAL, f"эталон {len(ref)} != {TOTAL}"

    # --- сессия 1: шаги 1..K1 (checkpoint ВНУТРИ эпохи 0) ---
    seg1, meta1 = run_segment(stop_at=K1)
    assert len(seg1) == K1
    save_ckpt(ck1, K1, meta1)
    ck = torch.load(ck1, map_location="cpu", weights_only=True)
    assert ck["ddp_meta"]["epoch"] == 0, "K1 < длины эпохи: epoch должен быть 0"
    assert ck["ddp_meta"]["step_in_epoch"] == K1, \
        f"step_in_epoch {ck['ddp_meta']['step_in_epoch']} != {K1}"
    print(f"[ok] checkpoint после {K1} шагов: epoch=0, step_in_epoch={K1} (внутри эпохи)")

    # --- сессия 2: resume с K1, идём через границу эпохи до K2 ---
    seg2, meta2 = run_segment(load_path=ck1, stop_at=K2)
    save_ckpt(ck2, K2, meta2)
    ck2d = torch.load(ck2, map_location="cpu", weights_only=True)
    in_ep2 = K2 - n_per_epoch  # 12 - 7 = 5
    assert ck2d["ddp_meta"]["epoch"] == 1, \
        f"после границы эпохи epoch должен быть 1, а не {ck2d['ddp_meta']['epoch']}"
    assert ck2d["ddp_meta"]["step_in_epoch"] == in_ep2, \
        f"step_in_epoch после границы: {ck2d['ddp_meta']['step_in_epoch']} != {in_ep2}"
    print(f"[ok] checkpoint после {K2} шагов: epoch=1, step_in_epoch={in_ep2} "
          f"(граница эпохи пересечена корректно, len(эпоха)={n_per_epoch})")

    # --- сессия 3: resume с K2 до конца ---
    seg3, _ = run_segment(load_path=ck2)
    resumed = seg1 + seg2 + seg3
    assert len(resumed) == TOTAL, f"суммарно {len(resumed)} != {TOTAL}"

    # --- сравнение ПОЛНЫХ дайджестов всех батчей ---
    mism = [i for i in range(TOTAL) if resumed[i][1] != ref[i][1]]
    assert not mism, f"расхождение батчей на шагах {[i+1 for i in mism]}"
    # и числа шагов без повторов/пропусков
    steps = [s for s, _ in resumed]
    assert steps == list(range(1, TOTAL + 1)), "шаги не монотонны 1..N"

    print(f"PASS: {TOTAL} шагов через границу эпохи ({K1} -> {K2} -> конец):")
    print(f"  все батчи содержимо совпадают с непрерывным прогоном (SHA256 полных тензоров);")
    print(f"  пропуск {K1} батчей эпохи 0 при первом resume; после границы эпохи —")
    print(f"  продолжение с позиции {in_ep2} эпохи 1; пропусков/повторов нет.")


if __name__ == "__main__":
    main()
