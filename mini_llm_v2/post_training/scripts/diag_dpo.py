"""Диагностика провала check 6 smoke-теста: DPO-адаптер не меняется за 2 шага.

Гипотезы:
  A. GradScaler (fp16) находит inf в градиентах -> scaler.step пропускает обновление
     (grad_norm=nan в логах; пост-проверка grads_finite была вакуумно истинной,
     т.к. model.zero_grad() обнуляет градиенты ПОСЛЕ optimizer.step).
  B. Переполнение fp16 в самом backward (активационные градиенты), независимо от масштаба.

Эксперименты:
  EXP2: ручной backward без Trainer (CE-путь): unscaled vs scaled(*65536) -> где inf
  EXP1: Trainer fp16 (воспроизведение): found_inf, вызов raw step, was_skipped,
        TEST A (адаптер в графе вычислений?), EXP2c (fused-путь backward)
  EXP3: Trainer, веса fp32 (+autocast fp16) -> валидация фикса

Запуск (venv): post_training/.venv/Scripts/python post_training/scripts/diag_dpo.py
"""
import json
import os
import tempfile
import time
from pathlib import Path

os.environ["HF_HOME"] = r"E:/ai_project/.hf_cache"   # ДО импортов hf_hub/transformers
os.environ["USE_HUB_KERNELS"] = "0"

import torch  # noqa: E402
from datasets import Dataset  # noqa: E402
from peft import LoraConfig, get_peft_model  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402
from transformers.trainer_callback import TrainerCallback  # noqa: E402
from trl import DPOConfig, DPOTrainer  # noqa: E402

MERGED = Path(r"E:/ai_project/.tmp_smoke/pt_smoke_bvi7u9x2/sft_merged")
OUT = Path(__file__).resolve().parents[1] / "logs" / "smoke"
OUT.mkdir(parents=True, exist_ok=True)
SEED = 1234
LORA = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05,
                  target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                  "gate_proj", "up_proj", "down_proj"],
                  task_type="CAUSAL_LM")
results = {}


def log(msg):
    print(msg, flush=True)


def grad_stats(model):
    stats = {"none": 0, "finite_nonzero": 0, "all_zero": 0, "has_inf_nan": 0, "max_abs": 0.0}
    for _, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.grad is None:
            stats["none"] += 1
            continue
        if not torch.isfinite(p.grad).all():
            stats["has_inf_nan"] += 1
        elif (p.grad == 0).all():
            stats["all_zero"] += 1
        else:
            stats["finite_nonzero"] += 1
        stats["max_abs"] = max(stats["max_abs"], p.grad.abs().max().item())
    return stats


def param_delta(model, before):
    n_changed, max_d = 0, 0.0
    for n, p in model.named_parameters():
        if n in before:
            d = (p.detach().float() - before[n].float()).abs().max().item()
            if d > 0:
                n_changed += 1
            max_d = max(max_d, d)
    return n_changed, max_d


def get_found_inf(scaler, raw_opt):
    try:
        st = scaler._per_optimizer_states.get(id(raw_opt))
        if st is None:
            return None
        return {str(k): float(v) for k, v in st["found_inf_per_device"].items()}
    except Exception as e:  # noqa: BLE001
        return f"err: {type(e).__name__}: {e}"


class DiagCallback(TrainerCallback):
    """Инструментирование шага оптимизатора: found_inf, вызов raw step, was_skipped."""

    def __init__(self, tag):
        self.tag = tag

    def on_train_begin(self, args, state, control, **kw):
        self.model = kw.get("model")
        acc = DPOTrainer_ref.accelerator
        self.accel = acc
        self.scaler = getattr(acc, "scaler", None)
        opt = kw.get("optimizer")
        raw = getattr(opt, "optimizer", opt)
        self.raw_opt = raw
        n_opt = sum(len(g["params"]) for g in raw.param_groups)
        model_ids = {id(p) for p in self.model.parameters()}
        opt_ids = [id(p) for g in raw.param_groups for p in g["params"]]
        same = sum(1 for pid in opt_ids if pid in model_ids)
        log(f"[{self.tag}] on_train_begin: scaler={type(self.scaler).__name__ if self.scaler else None} "
            f"scale={self.scaler.get_scale() if self.scaler else None} | "
            f"opt={type(raw).__name__} groups={len(raw.param_groups)} tensors={n_opt} "
            f"| оптимизатор держит те же тензоры модели: {same}/{len(opt_ids)}")
        # обёртка на raw step: фиксируем фактический вызов
        orig_step = raw.step

        def logged_step(*a, **k):
            log(f"[{self.tag}]   RAW optimizer.step() ВЫЗВАН")
            return orig_step(*a, **k)

        raw.step = logged_step

    def on_pre_optimizer_step(self, args, state, control, **kw):
        g = grad_stats(self.model)
        fi = get_found_inf(self.scaler, self.raw_opt) if self.scaler else None
        scale = self.scaler.get_scale() if self.scaler else None
        log(f"[{self.tag}] pre_opt_step {state.global_step}: scale={scale} found_inf={fi} grads={g}")

    def on_step_end(self, args, state, control, **kw):
        skipped = self.accel.optimizer_step_was_skipped
        scale = self.scaler.get_scale() if self.scaler else None
        lb_absmax = max((p.detach().abs().max().item()
                         for n, p in self.model.named_parameters() if "lora_B" in n), default=-1)
        log(f"[{self.tag}] step_end {state.global_step}: was_skipped={skipped} scale={scale} "
            f"lora_B absmax={lb_absmax:.3e}")


DPO_TRAIN = Dataset.from_list([
    {"prompt": "Say hello.", "chosen": "Hello!", "rejected": "xyzzy plugh quux."},
    {"prompt": "What is 2+2?", "chosen": "4.", "rejected": "Banana salad forever and ever."},
    {"prompt": "Name a color.", "chosen": "Blue.", "rejected": "Clouds do not vote on Tuesdays."},
    {"prompt": "Say bye.", "chosen": "Bye.", "rejected": "Purple mathematics conquers."},
])


def build_cfg(output_dir):
    return DPOConfig(output_dir=output_dir, per_device_train_batch_size=2, max_steps=2,
                     learning_rate=5e-5, logging_steps=1, report_to=[], fp16=True, beta=0.1,
                     max_length=256, precompute_ref_log_probs=True, save_strategy="no",
                     gradient_checkpointing=True,
                     gradient_checkpointing_kwargs={"use_reentrant": False}, seed=SEED)


tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
DPOTrainer_ref = None

# ============================ EXP2: ручной backward (CE-путь) ============================
log("\n============ EXP2: ручной backward (fp16-веса, CE-путь, без Trainer) ============")
torch.manual_seed(SEED)
model16 = AutoModelForCausalLM.from_pretrained(MERGED, dtype=torch.float16).to("cuda")
peft16 = get_peft_model(model16, LORA)
n_train = sum(p.numel() for p in peft16.parameters() if p.requires_grad)
dtypes = sorted({str(p.dtype) for p in peft16.parameters() if p.requires_grad})
log(f"EXP2: PeftModel создан: trainable={n_train:,} параметров, dtypes={dtypes}")

enc = tok.apply_chat_template([{"role": "user", "content": "What is 2+2? Answer briefly."},
                               {"role": "user", "content": "Name a color."}],
                              tokenize=True, add_generation_prompt=True, padding=True,
                              return_tensors="pt", return_dict=True)
batch = {k: v.to("cuda") for k, v in enc.items()}

# 2a. UNSCALED backward
peft16.train()
peft16.zero_grad(set_to_none=True)
out = peft16(**batch, labels=batch["input_ids"].clone())
loss_unscaled = out.loss.detach().item()
out.loss.backward()
g_unscaled = grad_stats(peft16)
log(f"EXP2a: loss={loss_unscaled:.4f} | градиенты ПОСЛЕ unscaled backward: {g_unscaled}")
peft16.zero_grad(set_to_none=True)

# 2b. SCALED backward (x65536 — начальный scale GradScaler)
out = peft16(**batch, labels=batch["input_ids"].clone())
(out.loss * 65536.0).backward()
g_scaled = grad_stats(peft16)
log(f"EXP2b: градиенты ПОСЛЕ scaled backward (x65536): {g_scaled}")
peft16.zero_grad(set_to_none=True)

results["exp2_manual_backward_ce"] = {
    "loss_unscaled": loss_unscaled,
    "unscaled_grads": g_unscaled,
    "scaled_x65536_grads": g_scaled,
    "adapter_dtypes": dtypes,
}
del peft16, model16, out
torch.cuda.empty_cache()

# ============================ EXP1: Trainer fp16 ============================
log("\n================ EXP1: Trainer fp16 (воспроизведение) ================")
torch.manual_seed(SEED)
model1 = AutoModelForCausalLM.from_pretrained(MERGED, dtype=torch.float16).to("cuda")
enc = tok.apply_chat_template([{"role": "user", "content": "Hi"}], tokenize=True,
                              add_generation_prompt=True, return_tensors="pt")
probe = enc["input_ids"].to("cuda") if hasattr(enc, "input_ids") else enc.to("cuda")

DPOTrainer_ref = DPOTrainer(model=model1, ref_model=None,
                            args=build_cfg(str(tempfile.mkdtemp(prefix="pt_diag_"))),
                            train_dataset=DPO_TRAIN, processing_class=tok, peft_config=LORA)
tm = DPOTrainer_ref.model
inv = [n for n, p in tm.named_parameters() if p.requires_grad]
log(f"EXP1: trainable-тензоров: {len(inv)}, "
    f"dtypes={sorted({str(p.dtype) for n, p in tm.named_parameters() if p.requires_grad})}")

# TEST A: адаптер в графе вычислений? (случайный lora_B -> forward должен отличаться)
with torch.no_grad():
    for n, p in tm.named_parameters():
        if "lora_B" in n:
            p.normal_(0, 0.01)
    l_on = tm(probe).logits.clone()
with torch.no_grad(), tm.disable_adapter():
    l_off = tm(probe).logits.clone()
testA = (l_on.float() - l_off.float()).abs().max().item()
log(f"EXP1 TEST A: max|logits(ON) - logits(OFF)| при случайном lora_B = {testA:.3e} "
    f"({'адаптер В графе' if testA > 1e-4 else 'АДАПТЕР НЕ ВЛИЯЕТ — проблема в графе!'})")
with torch.no_grad():
    for n, p in tm.named_parameters():
        if "lora_B" in n:
            p.zero_()  # возврат к стандартной LoRA-инициализации

# EXP2c: ручной backward через FUSED-путь (как в DPO), до train
tm.zero_grad(set_to_none=True)
tm.train()
outf = tm(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"],
          labels=batch["input_ids"].clone(), fused_lm_head=True)
(-outf.log_probs.sum()).backward()
g_fused = grad_stats(tm)
log(f"EXP2c: fused-путь backward (CE-магнитуда): grads={g_fused}")
tm.zero_grad(set_to_none=True)

before1 = {n: p.detach().clone() for n, p in tm.named_parameters() if p.requires_grad}
DPOTrainer_ref.add_callback(DiagCallback("EXP1"))
t0 = time.perf_counter()
DPOTrainer_ref.train()
t1 = time.perf_counter()
ch1, maxd1 = param_delta(tm, before1)
losses1 = [h.get("loss") for h in DPOTrainer_ref.state.log_history if "loss" in h]
log(f"EXP1 итог: изменённых параметров={ch1}, max_delta={maxd1:.3e}, losses={losses1}, time={t1-t0:.1f}s")
results["exp2c_fused_backward"] = g_fused
results["exp1_trainer_fp16"] = {"testA_adapter_in_graph_maxdiff": testA,
                                "params_changed": ch1, "max_delta": maxd1, "losses": losses1,
                                "time_s": round(t1 - t0, 1)}
del DPOTrainer_ref, model1, tm, outf
torch.cuda.empty_cache()

# ============================ EXP3: Trainer fp32-веса ============================
log("\n============ EXP3: Trainer, веса fp32 (+autocast fp16) ============")
torch.manual_seed(SEED)
model3 = AutoModelForCausalLM.from_pretrained(MERGED, dtype=torch.float32).to("cuda")
DPOTrainer_ref = DPOTrainer(model=model3, ref_model=None,
                            args=build_cfg(str(Path(tempfile.mkdtemp(prefix="pt_diag_")) / "fp32")),
                            train_dataset=DPO_TRAIN, processing_class=tok, peft_config=LORA)
tm = DPOTrainer_ref.model
log(f"EXP3: trainable dtypes={sorted({str(p.dtype) for p in tm.parameters() if p.requires_grad})}, "
    f"base dtype={next(p.dtype for p in tm.parameters() if not p.requires_grad)}")
before3 = {n: p.detach().clone() for n, p in tm.named_parameters() if p.requires_grad}
DPOTrainer_ref.add_callback(DiagCallback("EXP3"))
t0 = time.perf_counter()
DPOTrainer_ref.train()
t1 = time.perf_counter()
ch3, maxd3 = param_delta(tm, before3)
losses3 = [h.get("loss") for h in DPOTrainer_ref.state.log_history if "loss" in h]
rew_acc = [h.get("rewards/accuracies") for h in DPOTrainer_ref.state.log_history if "rewards/accuracies" in h]
vram3 = torch.cuda.max_memory_allocated() / 2**30
log(f"EXP3 итог: изменённых параметров={ch3}, max_delta={maxd3:.3e}, losses={losses3}, "
    f"rewards/accuracies={rew_acc}, time={t1-t0:.1f}s, VRAM пик={vram3:.2f} GiB")
results["exp3_trainer_fp32"] = {"params_changed": ch3, "max_delta": maxd3, "losses": losses3,
                                "rewards_accuracies": rew_acc, "time_s": round(t1 - t0, 1),
                                "vram_peak_gb": round(vram3, 3)}

(OUT / "diag_results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2),
                                       encoding="utf-8")
log("\nРезультаты сохранены: " + str(OUT / "diag_results.json"))
