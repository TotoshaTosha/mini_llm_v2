"""Benchmark генерации без KV-cache vs с KV-cache.

Протокол: одна и та же модель (реальный checkpoint), одинаковый промпт,
одинаковое число новых токенов (total = max_seq_len — чистый режим кеша,
без сбросов окна в обоих режимах), greedy decoding, одинаковый seed,
по 5 замеров на режим (плюс 1 прогрев), берём медиану.

Запуск:  python tests/bench_kv_cache.py   (из каталога mini_llm_v2/)
Выход:   logs/kv_cache/benchmark.csv + сводка в stdout.
"""
import csv
import statistics
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.model import ModelConfig, TransformerLM  # noqa: E402
from src.tokenizer import load_tokenizer  # noqa: E402

DEVICE = torch.device("cuda")
MODELS = [("small", "checkpoints/scaling_small/checkpoint_best.pt"),
          ("medium", "checkpoints/scaling_medium/checkpoint_best.pt"),
          ("large", "checkpoints/scaling_large/checkpoint_best.pt")]
REPEATS = 5
WARMUP = 1
SEED = 1234
PROMPT = "Once upon a time"

tok, _ = load_tokenizer(ROOT / "data/processed/tokenizer")
specials = {t: tok.token_to_id(t) for t in ("<PAD>", "<BOS>", "<EOS>", "<UNK>")}
prompt_ids = [specials["<BOS>"]] + tok.encode(PROMPT).ids

rows = []

def bench(model, cfg, name, batch, n_new, repeats):
    """Замеры двух режимов; возвращает медианы и проверяет идентичность greedy-выхода."""
    x = torch.tensor([prompt_ids], dtype=torch.long, device=DEVICE).expand(batch, -1).contiguous()
    ids_by_mode, stats = {}, {}
    for mode, use_cache in (("no_cache", False), ("cache", True)):
        times = []
        for i in range(WARMUP + repeats):
            torch.manual_seed(SEED)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            out = model.generate(x, n_new, temperature=0.0, top_k=None,
                                 eos_id=None, use_cache=use_cache)
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            if i >= WARMUP:
                times.append(dt)
            if i == WARMUP:  # первая тёплая генерация — фиксируем последовательность
                ids_by_mode[mode] = out[0].tolist()
        for r, dt in enumerate(times):
            rows.append({"model": name, "params": model.num_params(False), "mode": mode,
                         "repeat": r + 1, "time_s": f"{dt:.4f}",
                         "tokens_per_s": f"{batch * n_new / dt:.1f}",
                         "batch": batch, "prompt_tokens": len(prompt_ids), "new_tokens": n_new})
        stats[mode] = statistics.median(times)
    assert ids_by_mode["no_cache"] == ids_by_mode["cache"], \
        f"{name}: greedy-последовательности разошлись между режимами"
    return stats


def report_row(name, params, batch, n_new, stats):
    speedup = stats["no_cache"] / stats["cache"]
    print(f"{name:8s} {'no_cache':9s} {stats['no_cache']:>10.3f} "
          f"{batch * n_new / stats['no_cache']:>9.1f} {'—':>9s}")
    print(f"{name:8s} {'cache':9s} {stats['cache']:>10.3f} "
          f"{batch * n_new / stats['cache']:>9.1f} {speedup:>8.2f}x")
    return speedup


print(f"prompt: {PROMPT!r} -> {len(prompt_ids)} токенов (с BOS); greedy; seed {SEED}; device {DEVICE}")
print(f"{'модель':8s} {'режим':9s} {'медиана, с':>10s} {'tok/s':>9s} {'ускорение':>9s}")

# --- Режим A: batch=1, полный контекст (чистый кеш, без сбросов окна) ---
print("\n[Режим A] batch=1, total = max_seq_len (чистый режим кеша)")
for name, ck_path in MODELS:
    ck = torch.load(ROOT / ck_path, map_location="cpu", weights_only=True)
    cfg = ModelConfig(**ck["model_config"])
    model = TransformerLM(cfg).to(DEVICE).eval()
    model.load_state_dict(ck["model"])
    n_new = cfg.max_seq_len - len(prompt_ids)
    stats = bench(model, cfg, name, batch=1, n_new=n_new, repeats=REPEATS)
    report_row(name, model.num_params(False), 1, n_new, stats)
    del model, ck
    torch.cuda.empty_cache()

# --- Режим B: batch=32, короткая генерация (compute-bound: накладка амортизируется) ---
print("\n[Режим B] batch=32, 64 новых токена (compute-bound)")
for name, ck_path in MODELS:
    ck = torch.load(ROOT / ck_path, map_location="cpu", weights_only=True)
    cfg = ModelConfig(**ck["model_config"])
    model = TransformerLM(cfg).to(DEVICE).eval()
    model.load_state_dict(ck["model"])
    stats = bench(model, cfg, name, batch=32, n_new=64, repeats=3)
    report_row(name, model.num_params(False), 32, 64, stats)
    del model, ck
    torch.cuda.empty_cache()

# --- Режим C: batch=128 — ещё сильнее compute-bound ---
print("\n[Режим C] batch=128, 64 новых токена (сильно compute-bound)")
for name, ck_path in MODELS:
    ck = torch.load(ROOT / ck_path, map_location="cpu", weights_only=True)
    cfg = ModelConfig(**ck["model_config"])
    model = TransformerLM(cfg).to(DEVICE).eval()
    model.load_state_dict(ck["model"])
    stats = bench(model, cfg, name, batch=128, n_new=64, repeats=3)
    report_row(name, model.num_params(False), 128, 64, stats)
    del model, ck
    torch.cuda.empty_cache()

# контроль идентичности последовательностей между моделями не нужен — модели разные;
# сравнение режимов внутри каждой модели выполнено выше (assert).

out_csv = ROOT / "logs/kv_cache/benchmark.csv"
out_csv.parent.mkdir(parents=True, exist_ok=True)
with open(out_csv, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=["model", "params", "mode", "repeat", "time_s",
                                      "tokens_per_s", "batch", "prompt_tokens", "new_tokens"])
    w.writeheader()
    w.writerows(rows)
print(f"\nсохранено: {out_csv} ({len(rows)} строк замеров)")
