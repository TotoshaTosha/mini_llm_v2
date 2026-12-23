"""Анализ scaling-эксперимента: таблицы и графики из свежих CSV (single-run каждый).

Использует ТОЛЬКО новые metrics.csv (checkpoints/scaling_*), не старый смешанный.
"""
import csv
import math
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
RUNS = [
    ("Small", "checkpoints/scaling_small", 5_900_832),
    ("Medium", "checkpoints/scaling_medium", 12_587_904),
    ("Large", "checkpoints/scaling_large", 26_747_392),
]

def load(csv_path):
    rows = list(csv.DictReader(open(csv_path, encoding="utf-8")))
    train = [(int(r["step"]), float(r["loss"])) for r in rows if r["split"] == "train"]
    val = [(int(r["step"]), float(r["loss"])) for r in rows if r["split"] == "val"]
    gns = [float(r["grad_norm"]) for r in rows if r["split"] == "train" and r["grad_norm"]]
    # гигиена: NaN/Inf
    bad = [(r["step"], r["split"], r["loss"]) for r in rows
           if r["loss"] and (math.isnan(float(r["loss"])) or math.isinf(float(r["loss"])))]
    return train, val, gns, bad, len(rows)

results = []
for name, ckpt_dir, params in RUNS:
    train, val, gns, bad, n_rows = load(ROOT / ckpt_dir / "metrics.csv")
    assert not bad, f"{name}: NaN/Inf в CSV: {bad}"
    # дубликаты val-шагов (гигиена)
    vsteps = [s for s, _ in val]
    assert len(vsteps) == len(set(vsteps)), f"{name}: дублированные val-шаги"
    wall = None
    import json
    summary = json.load(open(ROOT / ckpt_dir / "run_summary.json", encoding="utf-8"))
    wall = summary["wall_time_s"]
    # s/step: медиана разностей elapsed между соседними train-строками (20 шагов)
    el = []
    with open(ROOT / ckpt_dir / "metrics.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["split"] == "train":
                el.append(float(r["elapsed_s"]))
    diffs = [(b - a) / 20 for a, b in zip(el, el[1:]) if b > a]
    s_per_step = statistics.median(diffs)
    tokens = 16_384_000  # 2000 * 32 * 256
    final_val = val[-1][1]
    final_train = statistics.mean([l for s, l in train if s >= 1920])
    tok_s = tokens / wall
    results.append({
        "name": name, "params": params, "final_val": final_val,
        "val_ppl": math.exp(final_val), "final_train": final_train,
        "val_curve": val, "train_curve": train,
        "wall": wall, "s_per_step": s_per_step, "tok_s": tok_s,
        "n_rows": n_rows, "val_steps": len(val), "grad_max": max(gns),
    })

# --- таблицы ---
print("=" * 100)
print("ТАБЛИЦА 1. Сравнение моделей (бюджет 16,384,000 токенов у каждой; протокол идентичен)")
hdr = f"{'Модель':8s} {'Параметры':>12s} {'Val loss':>9s} {'Val ppl':>8s} {'Train loss':>10s}"
print(hdr)
for r in results:
    print(f"{r['name']:8s} {r['params']:>12,} {r['final_val']:>9.4f} {r['val_ppl']:>8.3f} {r['final_train']:>10.4f}")

print("\nТАБЛИЦА 2. Время и compute-прокси (реальные замеры)")
hdr = (f"{'Модель':8s} {'wall, c':>8s} {'s/шаг (медиана)':>15s} {'токенов/с':>10s} "
       f"{'FLOPs-прокси 6ND':>18s} {'max grad_norm':>13s}")
print(hdr)
for r in results:
    proxy = 6 * r["params"] * 16_384_000
    print(f"{r['name']:8s} {r['wall']:>8.1f} {r['s_per_step']:>15.4f} {r['tok_s']:>10,.0f} "
          f"{proxy:>15.2e}  {r['grad_max']:>13.3f}")

print("\nCSV-гигиена: строк в CSV / val-точек:",
      [(r["name"], r["n_rows"], r["val_steps"]) for r in results])

# --- график 1: val loss vs params ---
fig, ax = plt.subplots(figsize=(7.5, 5), dpi=130)
xs = [r["params"] for r in results]
ys = [r["final_val"] for r in results]
ax.plot(xs, ys, "o-", color="tab:blue", lw=1.8, ms=8)
for r in results:
    ax.annotate(f"{r['final_val']:.4f}", (r["params"], r["final_val"]),
                textcoords="offset points", xytext=(8, 6), fontsize=9)
ax.set_xscale("log")
ax.set_xlabel("параметры модели (log)")
ax.set_ylabel("validation loss @ 16.38M токенов")
ax.set_title("Validation loss vs размер модели (фикс. бюджет данных 16.38M токенов)")
ax.grid(alpha=0.3, which="both")
# справочная log-log прямая по 3 точкам (НЕ доказательство, только ориентир)
import numpy as np
coef = np.polyfit(np.log(xs), ys, 1)
xx = np.logspace(math.log10(xs[0]), math.log10(xs[-1]), 50)
ax.plot(xx, coef[0] * np.log(xx) + coef[1], "--", color="gray", lw=1,
        label=f"log-log fit (справочно): {coef[0]:.3f}·ln(N) + {coef[1]:.2f}")
ax.legend()
fig.tight_layout()
fig.savefig(ROOT / "logs/scaling_experiment/val_loss_vs_params.png")
print("\nсохранено: logs/scaling_experiment/val_loss_vs_params.png")

# --- график 2: train loss vs tokens ---
fig, ax = plt.subplots(figsize=(7.5, 5), dpi=130)
for r, color in zip(results, ("tab:green", "tab:orange", "tab:red")):
    s = [st * 32 * 256 for st, _ in r["train_curve"]]
    ax.plot(s, [l for _, l in r["train_curve"]], "-", color=color, lw=1.4,
            label=f"{r['name']} ({r['params']:,} пар.)")
ax.set_xlabel("обработано токенов")
ax.set_ylabel("train loss (окно 20 шагов)")
ax.set_title("Train loss vs обработанные токены")
ax.set_xscale("log")
ax.grid(alpha=0.3, which="both")
ax.legend()
fig.tight_layout()
fig.savefig(ROOT / "logs/scaling_experiment/train_loss_vs_tokens.png")
print("сохранено: logs/scaling_experiment/train_loss_vs_tokens.png")

# --- график 3 (доп.): val loss vs tokens ---
fig, ax = plt.subplots(figsize=(7.5, 5), dpi=130)
for r, color in zip(results, ("tab:green", "tab:orange", "tab:red")):
    s = [st * 32 * 256 for st, _ in r["val_curve"]]
    ax.plot(s, [l for _, l in r["val_curve"]], "o-", color=color, lw=1.5, ms=5,
            label=f"{r['name']} ({r['params']:,} пар.)")
ax.set_xlabel("обработано токенов")
ax.set_ylabel("validation loss")
ax.set_title("Validation loss vs обработанные токены (eval каждые 200 шагов)")
ax.set_xscale("log")
ax.grid(alpha=0.3, which="both")
ax.legend()
fig.tight_layout()
fig.savefig(ROOT / "logs/scaling_experiment/val_loss_vs_tokens.png")
print("сохранено: logs/scaling_experiment/val_loss_vs_tokens.png")

# воспроизведение stage-1 (cross-check)
print("\nCROSS-CHECK: Medium (scaling_medium) val@2000 = "
      f"{[r['final_val'] for r in results if r['name']=='Medium'][0]:.4f} "
      "vs stage-1 small_v1 val@2000 = 2.334707")
