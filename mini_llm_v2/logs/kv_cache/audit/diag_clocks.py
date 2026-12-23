"""Точечная диагностика нестабильности no_cache при batch=128 (Large).

Фон: в аудите no_cache Large = 13-18 с, в оригинальном бенчмарке = 4.4 с,
Small бимодален (1.6-2.2 с и ~5.4 с), cache всегда стабилен. Аллокатор чист,
event_time == wall_time (GPU занят весь промежуток). Остался непроверенным
фактор тактов/температуры/троттлинга во время прогона.

Метод: фоновый поток опрашивает nvidia-smi каждые ~0.4 с; параллельно 6 прогонов
no_cache batch=128; для каждого прогона — min/средние такты, темп., power, утилизация.
"""
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3]  # .../mini_llm_v2 (script: logs/kv_cache/audit/)
sys.path.insert(0, str(ROOT))

from src.model import ModelConfig, TransformerLM  # noqa: E402

QUERY = ("clocks.sm,temperature.gpu,power.draw,utilization.gpu,pstate,"
         "clocks_throttle_reasons.active")

samples = []
stop = threading.Event()

def poller():
    while not stop.is_set():
        try:
            out = subprocess.run(["nvidia-smi", f"--query-gpu={QUERY}", "--format=csv,noheader"],
                                 capture_output=True, text=True, timeout=10).stdout.strip()
            samples.append((time.perf_counter(), out))
        except Exception as e:
            samples.append((time.perf_counter(), f"ERR {e}"))
        time.sleep(0.4)

ck = torch.load(ROOT / "checkpoints/scaling_large/checkpoint_best.pt",
                map_location="cpu", weights_only=True)
cfg = ModelConfig(**ck["model_config"])
model = TransformerLM(cfg).to("cuda").eval()
model.load_state_dict(ck["model"])

x = torch.zeros(128, 5, dtype=torch.long, device="cuda")
N_RUNS = 6
th = threading.Thread(target=poller, daemon=True)
th.start()
time.sleep(1.0)  # начальные семплы

run_marks = []
for i in range(N_RUNS):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    model.generate(x, 64, temperature=0.0, top_k=None, eos_id=None, use_cache=False)
    torch.cuda.synchronize()
    run_marks.append((t0, time.perf_counter() - t0))
    print(f"прогон {i+1}: {run_marks[-1][1]:.3f} с", flush=True)
    time.sleep(0.8)
stop.set()
th.join(timeout=3)

print("\n=== состояние GPU по прогонам (семплы внутри интервала прогона) ===")
for i, (t0, dt) in enumerate(run_marks):
    in_run = [s for ts, s in samples if t0 - 0.2 <= ts <= t0 + dt + 0.2 and not s.startswith("ERR")]
    clocks, temps, powers, utils, pstates, throttles = [], [], [], [], [], []
    for s in in_run:
        parts = [p.strip() for p in s.split(",")]
        if len(parts) < 6:
            continue
        clocks.append(int(parts[0].replace(" MHz", "").strip() or 0))
        temps.append(int(parts[1].replace(" C", "").strip() or 0))
        powers.append(float(parts[2].replace(" W", "").strip() or 0))
        utils.append(int(parts[3].replace(" %", "").strip() or 0))
        pstates.append(parts[4])
        throttles.append(parts[5])
    if clocks:
        print(f"прогон {i+1}: wall={dt:.3f}с | такты min/max {min(clocks)}/{max(clocks)} MHz | "
              f"temp {min(temps)}-{max(temps)}C | power {min(powers):.0f}-{max(powers):.0f}W | "
              f"util {min(utils)}-{max(utils)}% | pstate {set(pstates)}")
        th_set = set(throttles)
        print(f"          throttle_reasons: {th_set if th_set != {'0x0000000000000000'} else 'нет активных'}")
    else:
        print(f"прогон {i+1}: wall={dt:.3f}с (семплы nvidia-smi не попали в интервал)")

print("\nвсе семплы тактов:", sorted({s.split(',')[0].strip() for _, s in samples if not s.startswith('ERR')}))
