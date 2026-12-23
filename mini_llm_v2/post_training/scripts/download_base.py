"""Загрузка и верификация Qwen/Qwen2.5-0.5B-Instruct (шаг 2 плана).

- Гейт диска: >=10 ГБ свободно на E: до скачивания.
- snapshot_download в HF_HOME=E:/ai_project/.hf_cache (НЕ на C:).
- Фиксация: revision SHA, файлы (размер+sha256), config, chat template,
  фактическое число параметров, формат весов.
- Верификация: загрузка fp16, chat template, короткая генерация, NaN/Inf, пик VRAM.

Запуск (venv): post_training/.venv/Scripts/python post_training/scripts/download_base.py
"""
import hashlib
import json
import os
import shutil
import sys
import time

os.environ["HF_HOME"] = r"E:/ai_project/.hf_cache"  # ДО импортов hf_hub/transformers
os.environ["USE_HUB_KERNELS"] = "0"  # liger-ядра требуют triton (нет на Windows) → чистый torch

from pathlib import Path

import torch
from huggingface_hub import model_info, snapshot_download

REPO = "Qwen/Qwen2.5-0.5B-Instruct"
OUT = Path(__file__).resolve().parents[1] / "checkpoints" / "base"

# --- гейт диска ---
free_gb = shutil.disk_usage("E:/").free / 2**30
print(f"свободно на E: {free_gb:.2f} GiB")
if free_gb < 10:
    print("GATE FAIL: меньше 10 ГБ на E: — скачивание отменено")
    sys.exit(1)

# --- метаданные репозитория (revision до скачивания) ---
info = model_info(REPO)
revision = info.sha
print(f"repo {REPO} | revision {revision}")

# --- скачивание ---
t0 = time.perf_counter()
local = Path(snapshot_download(REPO))
dt = time.perf_counter() - t0
print(f"скачано в {local} за {dt:.1f} с")

# --- файлы: размер + sha256 ---
files = {}
for p in sorted(local.rglob("*")):
    if p.is_file():
        h = hashlib.sha256()
        with open(p, "rb") as f:
            for chunk in iter(lambda: f.read(4_000_000), b""):
                h.update(chunk)
        files[p.name] = {"size_bytes": p.stat().st_size, "sha256": h.hexdigest()}
total_mb = sum(f["size_bytes"] for f in files.values()) / 2**20
print(f"файлов: {len(files)}, суммарно {total_mb:.1f} MiB")

# --- модель fp16 + верификация ---
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

torch.cuda.reset_peak_memory_stats()
t1 = time.perf_counter()
tok = AutoTokenizer.from_pretrained(REPO)
model = AutoModelForCausalLM.from_pretrained(REPO, dtype=torch.float16).to("cuda")
load_s = time.perf_counter() - t1
n_params = sum(p.numel() for p in model.parameters())
print(f"модель fp16 загружена за {load_s:.1f} с | параметров: {n_params:,} | "
      f"dtype {next(model.parameters()).dtype}")

# chat template
assert tok.chat_template is not None, "chat template отсутствует"
rendered = tok.apply_chat_template(
    [{"role": "user", "content": "What is 2+2?"}], tokenize=False, add_generation_prompt=True)
print(f"chat template: {len(tok.chat_template)} символов; рендер: {rendered[:60]!r}...")

# короткая генерация + NaN/Inf + пик VRAM
enc = tok.apply_chat_template([{"role": "user", "content": "Say hello in one word."}],
                              tokenize=True, add_generation_prompt=True, return_tensors="pt")
x = enc["input_ids"] if hasattr(enc, "input_ids") else enc   # transformers 5.x возвращает BatchEncoding
x = x.to("cuda")
with torch.no_grad():
    out = model.generate(x, max_new_tokens=24, do_sample=False)
text = tok.decode(out[0][x.shape[1]:], skip_special_tokens=True)
finite = bool(torch.isfinite(out.float()).all())
peak = torch.cuda.max_memory_allocated() / 2**30
print(f"генерация: {text[:80]!r} | NaN/Inf: {'нет' if finite else 'ЕСТЬ'} | пик VRAM {peak:.2f} GiB")

# --- сохранение артефактов этапа ---
OUT.mkdir(parents=True, exist_ok=True)
config_json = json.loads((local / "config.json").read_text(encoding="utf-8"))
meta = {
    "repo_id": REPO,
    "revision": revision,
    "download_time_s": round(dt, 1),
    "files": files,
    "total_mb": round(total_mb, 1),
    "weight_format": "safetensors",
    "param_count": n_params,
    "dtype": "float16",
    "model_config": config_json,
}
(OUT / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
(local / "chat_template.jinja").write_text(tok.chat_template, encoding="utf-8")
check = {
    "fp16_load_ok": True,
    "load_time_s": round(load_s, 1),
    "chat_template_ok": True,
    "generation_sample": text,
    "generation_finite": finite,
    "vram_peak_gb": round(peak, 3),
    "nan_inf": "нет" if finite else "ЕСТЬ",
}
(OUT / "model_check.json").write_text(json.dumps(check, ensure_ascii=False, indent=2), encoding="utf-8")
print("сохранено:", OUT / "meta.json", "|", OUT / "model_check.json")
