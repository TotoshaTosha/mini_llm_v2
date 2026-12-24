"""Smoke-test SFT/DPO (шаг 3 плана) — ГЕЙТ перед подготовкой датасетов и обучением.

Запуск (venv, после шагов 1–2):
    post_training/.venv/Scripts/python post_training/scripts/smoke_test.py

Проверки SFT (п. 1–9 задания): instruct-модель → LoRA → assistant_only_loss
(пользователь/система → labels=-100) → 2 шага forward/backward → NaN/Inf в loss
и градиентах → сохранение адаптера → повторная загрузка → merge_and_unload →
сохранение merged-SFT.

Проверки DPO (п. 1–7 задания): merged-SFT → новый LoRA через DPOTrainer →
ref_model=None → reference == merged-SFT (ЧИСЛЕННО) → 2 шага DPO → параметры
нового адаптера изменились → NaN/Inf. Отдельно: precompute_ref_log_probs=True.

Правка 24.12 (после диагностики diag_dpo.py/diag_dpo2.py): init scale GradScaler
1024 вместо 65536 (иначе inf в fp16-backward -> пропуск всех шагов оптимизатора),
колбэк StepDiag: счёт применённых/пропущенных шагов и проверка градиентов ДО
zero_grad (пост-проверка после train() была вакуумной), добавлена проверка
изменения обучаемых параметров для SFT (п. 5 задания).

Память/время: пик VRAM и длительность по этапам; размеры адаптеров и merged-модели.
Результаты: post_training/logs/smoke/smoke_results.json
"""
import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

os.environ["HF_HOME"] = r"E:/ai_project/.hf_cache"      # ДО импортов hf_hub/transformers
os.environ["USE_HUB_KERNELS"] = "0"  # liger-ядра требуют triton (нет на Windows) → чистый torch

import torch  # noqa: E402
from datasets import Dataset  # noqa: E402
from peft import LoraConfig, PeftModel  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402
from transformers.trainer_callback import TrainerCallback  # noqa: E402
from trl import SFTConfig, SFTTrainer, DPOConfig, DPOTrainer  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
BASE = "Qwen/Qwen2.5-0.5B-Instruct"
DEVICE = "cuda"
SEED = 1234
LORA = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05,
                  target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                  "gate_proj", "up_proj", "down_proj"],
                  task_type="CAUSAL_LM")
TMP = Path(tempfile.mkdtemp(prefix="pt_smoke_"))  # путь задаётся TMPDIR при запуске (диск E:)
OUT = ROOT / "logs" / "smoke"
OUT.mkdir(parents=True, exist_ok=True)
results = {"stages": {}, "checks": [], "sizes": {}}


def check(name, cond, note=""):
    results["checks"].append({"check": name, "pass": bool(cond), "note": note})
    print(("[PASS] " if cond else "[FAIL] ") + name + (f" | {note}" if note else ""), flush=True)
    return cond


def dir_size(p):
    return sum(f.stat().st_size for f in Path(p).rglob("*") if f.is_file()) / 2**20


# Дефолтный init_scale=65536 GradScaler вызывает переполнение fp16 в цепочке backward
# (активационные градиенты) -> inf -> found_inf -> scaler.step ПРОПУСКАЕТ обновление.
# За 2 шага scale не успевает адаптироваться (нужно ~4-6 уменьшений вдвое).
# init_scale=1024 даёт запас ~8x над наблюдаемыми немасштабированными градиентами
# (max ~8) и сохраняет защиту GradScaler от inf/nan-шагов.
# Диагностика: logs/smoke/diag_log.txt, diag2_log.txt (diag_dpo.py, diag_dpo2.py).
SCALER_INIT_SCALE = 1024.0


def use_stable_scaler(trainer):
    """Снизить init scale GradScaler (патч после создания Trainer, до train())."""
    scaler = trainer.accelerator.scaler
    if scaler is not None and getattr(scaler, "_enabled", False):
        scaler._init_scale = SCALER_INIT_SCALE


class StepDiag(TrainerCallback):
    """Счётчик применённых/пропущенных шагов + проверка градиентов ДО zero_grad.

    model.zero_grad() вызывается ПОСЛЕ optimizer.step(), поэтому пост-проверка
    p.grad после train() была вакуумно истинной (все градиенты None).
    """

    def __init__(self, trainer):
        self.trainer = trainer
        self.steps_total = 0
        self.steps_skipped = 0
        self.grads_finite_prezero = True
        self.n_grad_tensors = 0

    def on_pre_optimizer_step(self, args, state, control, **kw):
        n, finite = 0, True
        for p in self.trainer.model.parameters():
            if p.requires_grad and p.grad is not None:
                n += 1
                if not torch.isfinite(p.grad).all():
                    finite = False
        self.n_grad_tensors = n
        self.grads_finite_prezero = self.grads_finite_prezero and finite

    def on_step_end(self, args, state, control, **kw):
        self.steps_total += 1
        if self.trainer.accelerator.optimizer_step_was_skipped:
            self.steps_skipped += 1


print(f"device={DEVICE} | HF_HOME={os.environ['HF_HOME']} | seed={SEED}", flush=True)

# ============================ SFT (пункты 1–9) ============================
torch.manual_seed(SEED)
torch.cuda.reset_peak_memory_stats()
t_sft = time.perf_counter()

# 1. загрузка instruct-модели (из кэша шага 2)
tok = AutoTokenizer.from_pretrained(BASE)
model = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.float16).to(DEVICE)
print("instruct-модель загружена (fp16, из кэша)", flush=True)

# 2–3. LoRA + assistant_only_loss
train_ds = Dataset.from_list([
    {"messages": [{"role": "system", "content": "You are a terse assistant."},
                  {"role": "user", "content": "Say hello."},
                  {"role": "assistant", "content": "Hello!"}]},
    {"messages": [{"role": "user", "content": "What is 2+2?"},
                  {"role": "assistant", "content": "4."}]},
    {"messages": [{"role": "user", "content": "Name a color."},
                  {"role": "assistant", "content": "Blue."}]},
    {"messages": [{"role": "user", "content": "Say bye."},
                  {"role": "assistant", "content": "Bye."}]},
])
sft_cfg = SFTConfig(output_dir=str(TMP / "sft_out"), per_device_train_batch_size=2,
                    gradient_accumulation_steps=1, max_steps=2, learning_rate=1e-4,
                    logging_steps=1, report_to=[], fp16=True, max_length=256,
                    assistant_only_loss=True, packing=False, save_strategy="no",
                    gradient_checkpointing=True,
                    gradient_checkpointing_kwargs={"use_reentrant": False}, seed=SEED)
trainer = SFTTrainer(model=model, args=sft_cfg, train_dataset=train_ds,
                     processing_class=tok, peft_config=LORA)
use_stable_scaler(trainer)
sft_diag = StepDiag(trainer)
trainer.add_callback(sft_diag)
sft_before = {n: p.detach().clone() for n, p in trainer.model.named_parameters()
              if p.requires_grad}

# 4. пользовательские/системные токены → labels=-100
batch = trainer.data_collator([trainer.train_dataset[0], trainer.train_dataset[1]])
labels = batch["labels"]
kept_text, masked_text = [], []
for row_ids, row_lab in zip(batch["input_ids"], labels):
    for tid, lab in zip(row_ids.tolist(), row_lab.tolist()):
        (kept_text if lab != -100 else masked_text).append(tid)
im_end = tok.convert_tokens_to_ids("<|im_end|>")
kept_decoded = tok.decode([t for t in kept_text if t not in (tok.pad_token_id,)])
masked_decoded = tok.decode([t for t in masked_text if t not in (tok.pad_token_id,)])
check("4a. маскировка: пользователь/система → labels=-100",
      ("Say hello." in masked_decoded) and ("You are a terse" in masked_decoded)
      and ("Say hello." not in kept_decoded) and ("You are a terse" not in kept_decoded),
      f"в лоссе: {kept_decoded!r}")
im_end_trained = im_end in kept_text
check("4b. стоп-токен <|im_end|> внутри лосса", im_end_trained,
      "иначе модель не учится останавливаться")

# 5. два шага forward/backward (внутри check — исключения не должны убивать тест)
def _sft_steps():
    trainer.train()
    losses = [h.get("loss") for h in trainer.state.log_history if "loss" in h]
    # градиенты существуют только ДО zero_grad (проверяются в колбэке on_pre_optimizer_step)
    grads_finite = sft_diag.grads_finite_prezero
    return losses, grads_finite

try:
    losses, grads_finite = _sft_steps()
    ok = len(losses) >= 1 and all(l == l and abs(l) != float("inf") for l in losses) and grads_finite
    check("5. 2 шага SFT: loss и градиенты конечны", ok, f"losses={losses}, grads_finite={grads_finite}")
except Exception as e:
    check("5. 2 шага SFT: loss и градиенты конечны", False, f"{type(e).__name__}: {e}")

n_changed_sft = sum(1 for n, p in trainer.model.named_parameters()
                    if n in sft_before and not torch.equal(sft_before[n], p))
check("5b. обучаемые параметры изменились за 2 шага", n_changed_sft > 0,
      f"изменено тензоров: {n_changed_sft}")
sft_scale = trainer.accelerator.scaler.get_scale() if trainer.accelerator.scaler else None
check("5c. шаги SFT применены (GradScaler не пропустил)",
      sft_diag.steps_total == 2 and sft_diag.steps_skipped == 0,
      f"шагов: {sft_diag.steps_total}, пропущено: {sft_diag.steps_skipped}, "
      f"scale в конце: {sft_scale} (init {SCALER_INIT_SCALE}; снижение = были inf-шаги)")

# 6. сохранение адаптера
adapter_dir = TMP / "sft_adapter"
trainer.save_model(str(adapter_dir))
adapter_mb = dir_size(adapter_dir)
check("6. адаптер сохранён", (adapter_dir / "adapter_config.json").exists(), f"{adapter_mb:.1f} MiB")

# 7. повторная загрузка адаптера
base_reloaded = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.float16).to(DEVICE)
# is_trainable=True — иначе peft грузит адаптер в inference-режиме (trainable=0)
reloaded = PeftModel.from_pretrained(base_reloaded, adapter_dir, is_trainable=True)
n_adapter_params = sum(p.numel() for p in reloaded.parameters() if p.requires_grad)
check("7. адаптер загружен повторно", n_adapter_params > 0, f"trainable-параметров: {n_adapter_params:,}")

# 8. merge_and_unload
merged = reloaded.merge_and_unload()

# 9. сохранение merged-SFT
merged_dir = TMP / "sft_merged"
merged.save_pretrained(str(merged_dir))
merged_mb = dir_size(merged_dir)
check("9. merged-SFT сохранена", any(Path(merged_dir).glob("*.safetensors")), f"{merged_mb:.1f} MiB")

results["stages"]["sft"] = {"time_s": round(time.perf_counter() - t_sft, 1),
                            "vram_peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 3),
                            "adapter_mb": round(adapter_mb, 1), "merged_mb": round(merged_mb, 1),
                            "adapter_trainable_params": n_adapter_params,
                            "optimizer_steps_applied": sft_diag.steps_total - sft_diag.steps_skipped,
                            "scaler_init_scale": SCALER_INIT_SCALE,
                            "scaler_scale_end": sft_scale,
                            "grad_tensors_per_step": sft_diag.n_grad_tensors}
del model, trainer, merged, reloaded, base_reloaded
torch.cuda.empty_cache()

# ============================ DPO (пункты 1–7) ============================
torch.manual_seed(SEED)
torch.cuda.reset_peak_memory_stats()
t_dpo = time.perf_counter()

# 1. загрузка merged-SFT
policy = AutoModelForCausalLM.from_pretrained(merged_dir, dtype=torch.float16).to(DEVICE)

# контрольный probe: logits merged-SFT (это и есть требуемая reference)
enc = tok.apply_chat_template([{"role": "user", "content": "Hi"}],
                              tokenize=True, add_generation_prompt=True, return_tensors="pt")
probe = enc["input_ids"].to(DEVICE) if hasattr(enc, "input_ids") else torch.tensor([enc], device=DEVICE)
with torch.no_grad():
    ref_logits_merged = policy(probe).logits.clone()

# 2–4. новый LoRA через DPOTrainer, ref_model=None
train_dpo = Dataset.from_list([
    {"prompt": "Say hello.", "chosen": "Hello!", "rejected": "xyzzy plugh quux."},
    {"prompt": "What is 2+2?", "chosen": "4.", "rejected": "Banana salad forever and ever."},
    {"prompt": "Name a color.", "chosen": "Blue.", "rejected": "Clouds do not vote on Tuesdays."},
    {"prompt": "Say bye.", "chosen": "Bye.", "rejected": "Purple mathematics conquers."},
])
dpo_cfg = DPOConfig(output_dir=str(TMP / "dpo_out"), per_device_train_batch_size=2,
                    max_steps=2, learning_rate=5e-5, logging_steps=1, report_to=[],
                    fp16=True, beta=0.1, max_length=256,  # max_prompt_length удалён в TRL 1.20 (усечение через max_length/truncation_mode)
                    precompute_ref_log_probs=True, save_strategy="no",
                    gradient_checkpointing=True,
                    gradient_checkpointing_kwargs={"use_reentrant": False}, seed=SEED)
dpo_trainer = DPOTrainer(model=policy, ref_model=None, args=dpo_cfg,
                         train_dataset=train_dpo, processing_class=tok,
                         peft_config=LORA)
use_stable_scaler(dpo_trainer)
dpo_diag = StepDiag(dpo_trainer)
dpo_trainer.add_callback(dpo_diag)
check("3. ref_model=None принят (PEFT-путь)", dpo_trainer.ref_model is None
      and list(dpo_trainer.model.peft_config.keys()) == ["default"])

# отдельная проверка: precompute_ref_log_probs
precompute_ok = ("ref_chosen_logps" in dpo_trainer.train_dataset.column_names
                 and "ref_rejected_logps" in dpo_trainer.train_dataset.column_names)
if not precompute_ok:
    dpo_trainer.train()  # precompute может сработать на train()
    precompute_ok = ("ref_chosen_logps" in dpo_trainer.train_dataset.column_names)
check("precompute_ref_log_probs=True отработал", precompute_ok,
      f"колонки: {[c for c in dpo_trainer.train_dataset.column_names if c.startswith('ref_')]}")
precomputed = dpo_trainer.train_dataset["ref_chosen_logps"]
check("4. reference-логиты (precomputed) конечны", all(x == x and abs(x) != float("inf") for x in precomputed),
      f"{[round(float(v), 3) for v in precomputed]}")

# 5. ЧИСЛЕННАЯ проверка: reference == merged-SFT
with torch.no_grad(), dpo_trainer.model.disable_adapter():
    logits_ref = dpo_trainer.model(probe).logits
diff_ref = (logits_ref.float() - ref_logits_merged.float()).abs().max().item()
check("5. reference == merged-SFT (численно, diff<1e-3)", diff_ref < 1e-3,
      f"max|logits(disable_adapter) - logits(merged)| = {diff_ref:.2e}")

# 6. 2 шага DPO: параметры нового адаптера изменились
adapter_before = {n: p.detach().clone() for n, p in dpo_trainer.model.named_parameters()
                  if p.requires_grad}

def _dpo_steps():
    dpo_trainer.train()
    losses = [h.get("loss") for h in dpo_trainer.state.log_history if "loss" in h]
    changed = any(not torch.equal(adapter_before[n], p)
                  for n, p in dpo_trainer.model.named_parameters()
                  if p.requires_grad and n in adapter_before)
    grads_finite = dpo_diag.grads_finite_prezero
    return changed, losses, grads_finite

try:
    changed, losses, grads_finite = _dpo_steps()
    ok = changed and len(losses) >= 1 and all(l == l and abs(l) != float("inf") for l in losses) and grads_finite
    check("6. DPO: 2 шага, адаптер изменился, loss/градиенты конечны", ok,
          f"changed={changed}, losses={losses}, grads_finite={grads_finite}")
except Exception as e:
    check("6. DPO: 2 шага, адаптер изменился, loss/градиенты конечны", False, f"{type(e).__name__}: {e}")
dpo_scale = dpo_trainer.accelerator.scaler.get_scale() if dpo_trainer.accelerator.scaler else None
check("6b. шаги DPO применены (GradScaler не пропустил)",
      dpo_diag.steps_total == 2 and dpo_diag.steps_skipped == 0,
      f"шагов: {dpo_diag.steps_total}, пропущено: {dpo_diag.steps_skipped}, "
      f"scale в конце: {dpo_scale} (init {SCALER_INIT_SCALE}; снижение = были inf-шаги)")
with torch.no_grad():
    logits_after = dpo_trainer.model(probe).logits
delta_after = (logits_after.float() - logits_ref.float()).abs().max().item()
print(f"       max|policy - reference| после 2 шагов = {delta_after:.2e}", flush=True)

dpo_adapter_dir = TMP / "dpo_adapter"
dpo_trainer.save_model(str(dpo_adapter_dir))
dpo_adapter_mb = dir_size(dpo_adapter_dir)

results["stages"]["dpo"] = {"time_s": round(time.perf_counter() - t_dpo, 1),
                            "vram_peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 3),
                            "dpo_adapter_mb": round(dpo_adapter_mb, 1),
                            "probe_delta_after_steps": round(delta_after, 5),
                            "ref_numeric_diff": round(diff_ref, 6),
                            "optimizer_steps_applied": dpo_diag.steps_total - dpo_diag.steps_skipped,
                            "scaler_init_scale": SCALER_INIT_SCALE,
                            "scaler_scale_end": dpo_scale,
                            "grad_tensors_per_step": dpo_diag.n_grad_tensors}

# 5. сохранение DPO-адаптера в post_training/checkpoints (артефакт этапа)
dpo_keep = ROOT / "checkpoints" / "dpo_smoke"
if dpo_keep.exists():
    shutil.rmtree(dpo_keep)
shutil.copytree(dpo_adapter_dir, dpo_keep)

results["sizes"] = {"sft_adapter_mb": round(adapter_mb, 1), "sft_merged_mb": round(merged_mb, 1),
                    "dpo_adapter_mb": round(dpo_adapter_mb, 1),
                    "dpo_smoke_kept_mb": round(dir_size(dpo_keep), 1)}
results["vram_total_peak_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 3)
results["wall_total_s"] = round(time.perf_counter() - t_sft, 1)
(OUT / "smoke_results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2),
                                        encoding="utf-8")

print("\n=== ЭТАПЫ ===")
print(json.dumps(results["stages"], ensure_ascii=False, indent=1))
n_pass = sum(1 for c in results["checks"] if c["pass"])
print(f"ИТОГО: {n_pass}/{len(results['checks'])} проверок PASS | "
      f"VRAM пик {results['vram_total_peak_gb']} GiB | общее время {results['wall_total_s']} с")
sys.exit(0 if n_pass == len(results["checks"]) else 1)
