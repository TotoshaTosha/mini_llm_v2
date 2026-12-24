"""Замер реального времени precompute_ref_log_probs в DPO (требование п. 7 задания).

compute_ref_log_probs оборачивается таймером -> чистое время ref-проходов по батчам.
Дополнительно: полное время init DPOTrainer (включает precompute) и ref-forward
с отключённым адаптером на одном батче.

Запуск (venv): post_training/.venv/Scripts/python post_training/scripts/measure_precompute.py
"""
import json
import os
import tempfile
import time
from pathlib import Path

os.environ["HF_HOME"] = r"E:/ai_project/.hf_cache"
os.environ["USE_HUB_KERNELS"] = "0"

import torch  # noqa: E402
from datasets import Dataset  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402
from trl import DPOConfig, DPOTrainer  # noqa: E402
import trl  # noqa: E402

MERGED = sorted(Path(r"E:/ai_project/.tmp_smoke").glob("pt_smoke_*/sft_merged"))[-1]
OUT = Path(__file__).resolve().parents[1] / "logs" / "smoke"
SEED = 1234
from peft import LoraConfig  # noqa: E402

LORA = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05,
                  target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                  "gate_proj", "up_proj", "down_proj"],
                  task_type="CAUSAL_LM")

ref_times = []
_orig = trl.DPOTrainer.compute_ref_log_probs


def timed_compute_ref_log_probs(self, model, inputs):
    t0 = time.perf_counter()
    out = _orig(self, model, inputs)
    ref_times.append(time.perf_counter() - t0)
    return out


trl.DPOTrainer.compute_ref_log_probs = timed_compute_ref_log_probs

tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
torch.manual_seed(SEED)
model = AutoModelForCausalLM.from_pretrained(MERGED, dtype=torch.float16).to("cuda")

train_dpo = Dataset.from_list([
    {"prompt": "Say hello.", "chosen": "Hello!", "rejected": "xyzzy plugh quux."},
    {"prompt": "What is 2+2?", "chosen": "4.", "rejected": "Banana salad forever and ever."},
    {"prompt": "Name a color.", "chosen": "Blue.", "rejected": "Clouds do not vote on Tuesdays."},
    {"prompt": "Say bye.", "chosen": "Bye.", "rejected": "Purple mathematics conquers."},
])
cfg = DPOConfig(output_dir=str(tempfile.mkdtemp(prefix="pt_precomp_")), per_device_train_batch_size=2,
                max_steps=1, learning_rate=5e-5, logging_steps=1, report_to=[], fp16=True,
                beta=0.1, max_length=256, precompute_ref_log_probs=True, save_strategy="no",
                gradient_checkpointing=True,
                gradient_checkpointing_kwargs={"use_reentrant": False}, seed=SEED)

t0 = time.perf_counter()
trainer = DPOTrainer(model=model, ref_model=None, args=cfg, train_dataset=train_dpo,
                     processing_class=tok, peft_config=LORA)
t_init = time.perf_counter() - t0

cols = [c for c in trainer.train_dataset.column_names if c.startswith("ref_")]
n_pairs = len(trainer.train_dataset)
total_ref = sum(ref_times)

# чистый ref-forward с отключённым адаптером на одном батче (для контекста масштабирования)
enc = tok.apply_chat_template([{"role": "user", "content": "Hi"}], tokenize=True,
                              add_generation_prompt=True, return_tensors="pt")
probe = enc["input_ids"].to("cuda") if hasattr(enc, "input_ids") else enc.to("cuda")
with torch.no_grad(), trainer.model.disable_adapter():
    for _ in range(10):
        trainer.model(probe)
torch.cuda.synchronize()
t0 = time.perf_counter()
with torch.no_grad(), trainer.model.disable_adapter():
    for _ in range(20):
        trainer.model(probe)
torch.cuda.synchronize()
t_fwd = (time.perf_counter() - t0) / 20

res = {
    "n_pairs": n_pairs,
    "precompute_batches": len(ref_times),
    "precompute_total_s": round(total_ref, 4),
    "precompute_per_batch_ms": round(1000 * total_ref / max(len(ref_times), 1), 2),
    "dpo_trainer_init_s": round(t_init, 3),
    "ref_forward_single_seq_ms": round(1000 * t_fwd, 2),
    "ref_columns_present": cols,
    "note": "реальное время на smoke-масштабе; для полного DPO-датасета будет замерено при подготовке данных",
}
(OUT / "precompute_timing.json").write_text(json.dumps(res, ensure_ascii=False, indent=2),
                                            encoding="utf-8")
print(json.dumps(res, ensure_ascii=False, indent=2))
