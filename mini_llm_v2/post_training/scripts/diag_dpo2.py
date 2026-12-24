"""Диагностика №2: выбор фикса для пропуска шагов оптимизатора (fp16 GradScaler).

Причина, установленная в diag_dpo.py: GradScaler с init scale=65536 получает inf в
градиентах (переполнение fp16 в цепочке backward) -> scaler.step пропускает обновление.
За 2 шага scale не успевает адаптироваться.

Эксперименты:
  EXP4: дефолтный scaler, 10 шагов -> восстанавливается ли scale, когда параметры
        начинают меняться (валидация "реальное обучение заработает само").
  EXP5: scaler отключён (_enabled=False), веса fp16 + autocast fp16, 2 шага.
  EXP6: веса fp32, fp16=False (без autocast, полный fp32-compute), 2 шага.

Запуск (venv): post_training/.venv/Scripts/python post_training/scripts/diag_dpo2.py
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
from transformers.trainer_callback import TrainerCallback  # noqa: E402
from trl import DPOConfig, DPOTrainer  # noqa: E402

MERGED = Path(r"E:/ai_project/.tmp_smoke/pt_smoke_bvi7u9x2/sft_merged")
OUT = Path(__file__).resolve().parents[1] / "logs" / "smoke"
OUT.mkdir(parents=True, exist_ok=True)
SEED = 1234
from peft import LoraConfig  # noqa: E402

LORA = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05,
                  target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                  "gate_proj", "up_proj", "down_proj"],
                  task_type="CAUSAL_LM")
results = {}


def log(msg):
    print(msg, flush=True)


def param_delta(model, before):
    n_changed, max_d = 0, 0.0
    for n, p in model.named_parameters():
        if n in before:
            d = (p.detach().float() - before[n].float()).abs().max().item()
            if d > 0:
                n_changed += 1
            max_d = max(max_d, d)
    return n_changed, max_d


class Diag2(TrainerCallback):
    def __init__(self, tag):
        self.tag = tag

    def on_train_begin(self, args, state, control, **kw):
        self.model = kw.get("model")
        acc = DPOTrainer_ref.accelerator
        self.scaler = acc.scaler
        raw = getattr(kw.get("optimizer"), "optimizer", kw.get("optimizer"))
        self.raw_opt = raw
        orig = raw.step

        def logged(*a, **k):
            self.steps_called += 1
            return orig(*a, **k)

        raw.step = logged
        self.steps_called = 0
        sc = self.scaler
        log(f"[{self.tag}] on_train_begin: scaler_enabled={getattr(sc, '_enabled', None)} "
            f"scale={sc.get_scale() if sc else None}")

    def on_step_end(self, args, state, control, **kw):
        lb = max((p.detach().abs().max().item()
                  for n, p in self.model.named_parameters() if "lora_B" in n), default=-1)
        skipped = DPOTrainer_ref.accelerator.optimizer_step_was_skipped
        log(f"[{self.tag}] step {state.global_step}: raw_step_called={self.steps_called} "
            f"was_skipped={skipped} scale={self.scaler.get_scale() if self.scaler and getattr(self.scaler, '_enabled', False) else '-'} "
            f"lora_B absmax={lb:.3e}")


DPO_TRAIN = Dataset.from_list([
    {"prompt": "Say hello.", "chosen": "Hello!", "rejected": "xyzzy plugh quux."},
    {"prompt": "What is 2+2?", "chosen": "4.", "rejected": "Banana salad forever and ever."},
    {"prompt": "Name a color.", "chosen": "Blue.", "rejected": "Clouds do not vote on Tuesdays."},
    {"prompt": "Say bye.", "chosen": "Bye.", "rejected": "Purple mathematics conquers."},
])

tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
DPOTrainer_ref = None


def run(tag, max_steps, dtype, fp16_flag, disable_scaler):
    global DPOTrainer_ref
    torch.manual_seed(SEED)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    model = AutoModelForCausalLM.from_pretrained(MERGED, dtype=dtype).to("cuda")
    cfg = DPOConfig(output_dir=str(tempfile.mkdtemp(prefix="pt_diag2_")), per_device_train_batch_size=2,
                    max_steps=max_steps, learning_rate=5e-5, logging_steps=1, report_to=[],
                    fp16=fp16_flag, beta=0.1, max_length=256, precompute_ref_log_probs=True,
                    save_strategy="no", gradient_checkpointing=True,
                    gradient_checkpointing_kwargs={"use_reentrant": False}, seed=SEED)
    DPOTrainer_ref = DPOTrainer(model=model, ref_model=None, args=cfg,
                                train_dataset=DPO_TRAIN, processing_class=tok, peft_config=LORA)
    tm = DPOTrainer_ref.model
    if disable_scaler:
        DPOTrainer_ref.accelerator.scaler._enabled = False
    before = {n: p.detach().clone() for n, p in tm.named_parameters() if p.requires_grad}
    DPOTrainer_ref.add_callback(Diag2(tag))
    t0 = time.perf_counter()
    DPOTrainer_ref.train()
    dt = time.perf_counter() - t0
    ch, maxd = param_delta(tm, before)
    losses = [round(h["loss"], 4) for h in DPOTrainer_ref.state.log_history if "loss" in h]
    acc = [h.get("rewards/accuracies") for h in DPOTrainer_ref.state.log_history if "rewards/accuracies" in h]
    vram = torch.cuda.max_memory_allocated() / 2**30
    log(f"[{tag}] ИТОГ: params_changed={ch}, max_delta={maxd:.3e}, losses={losses}, "
        f"rewards/acc={acc}, время={dt:.1f}s ({dt/max_steps:.2f}s/шаг), VRAM={vram:.2f} GiB\n")
    out = {"params_changed": ch, "max_delta": maxd, "losses": losses, "rewards_acc": acc,
           "time_s": round(dt, 1), "s_per_step": round(dt / max_steps, 3), "vram_peak_gb": round(vram, 3)}
    del DPOTrainer_ref, model, tm
    torch.cuda.empty_cache()
    return out


log("============ EXP4: дефолтный scaler, fp16-веса, 10 шагов (восстановление) ============")
results["exp4_default_scaler_10steps"] = run("EXP4", 10, torch.float16, True, False)

log("============ EXP5: scaler ОТКЛЮЧЁН, fp16-веса + autocast, 2 шага ============")
results["exp5_scaler_disabled_fp16"] = run("EXP5", 2, torch.float16, True, True)

log("============ EXP6: веса fp32, fp16=False (полный fp32-compute), 2 шага ============")
results["exp6_fp32_no_autocast"] = run("EXP6", 2, torch.float32, False, False)

(OUT / "diag2_results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2),
                                        encoding="utf-8")
log("Результаты сохранены: " + str(OUT / "diag2_results.json"))
