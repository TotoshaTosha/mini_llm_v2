"""Аудит-бенчмарк KV-cache (исправленная методика).

Отличия от tests/bench_kv_cache.py (который не изменяется):
  - режимы no_cache/cache чередуются ПОВТОР за повтором, порядок чередуется
    (устраняет влияние фиксированного порядка no_cache->cache);
  - двойной таймер: wall (perf_counter + synchronize) И device-время (CUDA events)
    — разделяет GPU-время и CPU-накладку;
  - фиксируется активность CUDA-аллокатора (num_device_alloc/free) за каждый замер
    — проверка гипотезы о cudaMalloc-задержках в no_cache при batch=128;
  - снимок состояния GPU (nvidia-smi: температура/утилизация/такты/процессы) до и после;
  - идентичность greedy-выхода проверяется на КАЖДОЙ паре повторов;
  - больше повторов для режима batch=128 (5 вместо 3).

Запуск:  python tests/bench_kv_cache_audit.py   (из каталога mini_llm_v2/)
Выход:   logs/kv_cache/audit/benchmark.csv (сырые), logs/kv_cache/audit/summary.csv (агрегаты)
"""
import csv
import statistics
import subprocess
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
SEED = 1234
PROMPT = "Once upon a time"
REGIMES = [  # (имя, batch, n_new, repeats)
    ("A", 1, None, 5),      # n_new = max_seq_len - prompt (заполнится при загрузке модели)
    ("B", 32, 64, 3),
    ("C", 128, 64, 5),
]

tok, _ = load_tokenizer(ROOT / "data/processed/tokenizer")
specials = {t: tok.token_to_id(t) for t in ("<PAD>", "<BOS>", "<EOS>", "<UNK>")}
prompt_ids = [specials["<BOS>"]] + tok.encode(PROMPT).ids


def gpu_snapshot():
    q = ("name,temperature.gpu,utilization.gpu,clocks.sm,clocks.max.sm,memory.used,memory.total")
    try:
        out = subprocess.run(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=20).stdout.strip()
        return out
    except Exception as e:
        return f"nvidia-smi недоступен: {e}"


def mem_stats():
    s = torch.cuda.memory_stats()
    return (s.get("num_device_alloc", 0), s.get("num_device_free", 0),
            s.get("allocation.all.allocated", 0))


def run_once(model, x, n_new, use_cache):
    """Один прогон генерации. Возвращает (wall_s, event_ms, ids, allocs, frees, mem_after)."""
    torch.manual_seed(SEED)
    a0, f0, m0 = mem_stats()
    torch.cuda.synchronize()
    ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    t0 = time.perf_counter()
    ev0.record()
    out = model.generate(x, n_new, temperature=0.0, top_k=None, eos_id=None,
                         use_cache=use_cache)
    ev1.record()
    torch.cuda.synchronize()
    wall = time.perf_counter() - t0
    event_ms = ev0.elapsed_time(ev1)
    a1, f1, m1 = mem_stats()
    return wall, event_ms, out[0].tolist(), a1 - a0, f1 - f0, m1 / 2**20


rows = []
print("GPU до начала:", gpu_snapshot(), flush=True)
t_start = time.perf_counter()

for name, ck_path in MODELS:
    ck = torch.load(ROOT / ck_path, map_location="cpu", weights_only=True)
    cfg = ModelConfig(**ck["model_config"])
    model = TransformerLM(cfg).to(DEVICE).eval()
    model.load_state_dict(ck["model"])
    params = model.num_params(False)

    for regime, batch, n_new_cfg, repeats in REGIMES:
        n_new = n_new_cfg if n_new_cfg is not None else cfg.max_seq_len - len(prompt_ids)
        x = torch.tensor([prompt_ids], dtype=torch.long, device=DEVICE).expand(batch, -1).contiguous()
        # прогрев каждого режима (по одному, без замера)
        for use_cache in (False, True):
            model.generate(x, n_new, temperature=0.0, top_k=None, eos_id=None,
                           use_cache=use_cache)
        torch.cuda.synchronize()

        for rep in range(1, repeats + 1):
            order = ("no_cache", "cache") if rep % 2 == 1 else ("cache", "no_cache")
            pair_ids, pair_meta = {}, {}
            for mode in order:
                wall, ev_ms, ids, allocs, frees, mem_after = run_once(
                    model, x, n_new, use_cache=(mode == "cache"))
                pair_ids[mode] = ids
                pair_meta[mode] = (wall, ev_ms, allocs, frees, mem_after)
                rows.append({"regime": regime, "model": name, "params": params,
                             "batch": batch, "mode": mode, "repeat": rep,
                             "order": "no_first" if order[0] == "no_cache" else "cache_first",
                             "wall_s": f"{wall:.4f}", "event_ms": f"{ev_ms:.1f}",
                             "tokens_per_s": f"{batch * n_new / wall:.1f}",
                             "device_alloc_delta": allocs, "device_free_delta": frees,
                             "mem_after_mb": f"{mem_after:.1f}",
                             "prompt_tokens": len(prompt_ids), "new_tokens": n_new})
            assert pair_ids["no_cache"] == pair_ids["cache"], \
                f"{name}/{regime}/rep{rep}: greedy-последовательности разошлись"
            del pair_ids, pair_meta
        torch.cuda.synchronize()
        print(f"[{regime}] {name}: {repeats} чередующихся пар готовы", flush=True)

    del model, ck
    torch.cuda.empty_cache()

wall_total = time.perf_counter() - t_start
print("GPU после конца:", gpu_snapshot())
print(f"общее время аудита: {wall_total:.0f} с")

# --- сырой CSV ---
out_dir = ROOT / "logs/kv_cache/audit"
out_dir.mkdir(parents=True, exist_ok=True)
with open(out_dir / "benchmark.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=["regime", "model", "params", "batch", "mode", "repeat",
                                      "order", "wall_s", "event_ms", "tokens_per_s",
                                      "device_alloc_delta", "device_free_delta", "mem_after_mb",
                                      "prompt_tokens", "new_tokens"])
    w.writeheader()
    w.writerows(rows)

# --- агрегаты ---
agg = {}
for r in rows:
    key = (r["regime"], r["model"], int(r["batch"]), r["mode"])
    agg.setdefault(key, []).append(r)

with open(out_dir / "summary.csv", "w", newline="", encoding="utf-8") as f:
    fields = ["regime", "model", "batch", "mode", "n", "median_wall_s", "min_wall_s",
              "max_wall_s", "spread_pct", "median_event_ms", "device_allocs_total",
              "identity_note"]
    w = csv.DictWriter(f, fieldnames=fields)
    w.writeheader()
    for (regime, name, batch, mode), rs in sorted(agg.items(), key=lambda x: (x[0][0], x[0][1], x[0][2], x[0][3])):
        walls = [float(r["wall_s"]) for r in rs]
        evs = [float(r["event_ms"]) for r in rs]
        med = statistics.median(walls)
        spread = 100 * (max(walls) - min(walls)) / med if med else 0
        w.writerow({"regime": regime, "model": name, "batch": batch, "mode": mode,
                    "n": len(rs), "median_wall_s": f"{med:.4f}",
                    "min_wall_s": f"{min(walls):.4f}", "max_wall_s": f"{max(walls):.4f}",
                    "spread_pct": f"{spread:.1f}", "median_event_ms": f"{statistics.median(evs):.1f}",
                    "device_allocs_total": sum(int(r["device_alloc_delta"]) for r in rs),
                    "identity_note": "greedy идентичен во всех парах (assert)"})

# --- speedup по медианам wall ---
print("\nСводка (медианы wall):")
for regime, batch in (("A", 1), ("B", 32), ("C", 128)):
    for name, _ in MODELS:
        tn = [float(r["wall_s"]) for r in rows if r["regime"] == regime and r["model"] == name
              and r["mode"] == "no_cache"]
        tc = [float(r["wall_s"]) for r in rows if r["regime"] == regime and r["model"] == name
              and r["mode"] == "cache"]
        if tn and tc:
            sp = statistics.median(tn) / statistics.median(tc)
            print(f"  [{regime}] {name:6s}: no={statistics.median(tn):.3f}с  "
                  f"cache={statistics.median(tc):.3f}с  speedup={sp:.2f}x")
print(f"\nсохранено: {out_dir/'benchmark.csv'} ({len(rows)} строк), {out_dir/'summary.csv'}")
