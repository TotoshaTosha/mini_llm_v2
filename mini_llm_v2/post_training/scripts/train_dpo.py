"""Полноценное DPO: merged-SFT + новый LoRA (направление A, п. 4.5).

Проверенная схема из smoke-теста:
  1. Загрузить merged-SFT (merge_sft.py) как обычную модель.
  2. DPOTrainer(model=..., ref_model=None, peft_config=НОВЫЙ LoRA).
  3. Reference = отключённый адаптер (== merged-SFT; численно проверено: diff 0.0).
  4. precompute_ref_log_probs=True — время фиксируется.
  5. GradScaler init_scale=1024 (use_stable_scaler), StepDiag — применённые/
     пропущенные шаги, конечность градиентов до zero_grad.

Датасет подготовлен с гарантией укладки в max_length=512 (prepare_dpo_data.py),
поэтому TRL-усечение не срабатывает; политика — фильтрация вместо усечения.

Запуск (venv, из mini_llm_v2/):
    post_training/.venv/Scripts/python post_training/scripts/train_dpo.py \
        --config post_training/configs/train_dpo.yaml [--max-steps 6] [--resume]
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ["HF_HOME"] = r"E:/ai_project/.hf_cache"
os.environ["USE_HUB_KERNELS"] = "0"

import torch  # noqa: E402
import yaml  # noqa: E402
from datasets import load_dataset  # noqa: E402
from peft import LoraConfig  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402
from trl import DPOConfig, DPOTrainer  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from posttrain_utils import StepDiag, use_stable_scaler  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="post_training/configs/train_dpo.yaml")
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    cfg_path = ROOT / args.config
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    m_cfg, l_cfg, d_cfg, t_cfg = cfg["model"], cfg["lora"], cfg["data"], cfg["training"]
    if args.max_steps is not None:
        t_cfg["max_steps"] = args.max_steps

    merged_path = ROOT / m_cfg["merged_sft_path"]
    assert (merged_path / "config.json").exists(), \
        f"merged-SFT не найдена: {merged_path} — сначала запусти merge_sft.py"
    if not (merged_path / "merge_meta.json").exists():
        print("ВНИМАНИЕ: merge_meta.json отсутствует — происхождение merged-модели не зафиксировано")

    out_dir = ROOT / t_cfg["output_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    import transformers, peft, trl, accelerate
    snap = {
        "config": cfg,
        "versions": {"torch": torch.__version__, "transformers": transformers.__version__,
                     "trl": trl.__version__, "peft": peft.__version__,
                     "accelerate": accelerate.__version__},
        "merged_sft_path": str(merged_path),
        "started": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (out_dir / "run_config.json").write_text(json.dumps(snap, ensure_ascii=False, indent=2),
                                             encoding="utf-8")
    print(f"out_dir: {out_dir} | merged-SFT: {merged_path} | max_steps: {t_cfg['max_steps']}", flush=True)

    tok = AutoTokenizer.from_pretrained(str(merged_path))
    model = AutoModelForCausalLM.from_pretrained(str(merged_path), dtype=torch.float16).to("cuda")

    # контрольный probe merged-SFT ДО подключения адаптера (для численной проверки reference)
    probe_msgs = [{"role": "user", "content": "Hi"}]
    probe_ids = tok.apply_chat_template(probe_msgs, tokenize=True, add_generation_prompt=True,
                                        return_dict=True)["input_ids"]
    probe = torch.tensor([probe_ids], device="cuda")
    was_training = model.training
    model.eval()
    with torch.no_grad():
        ref_logits_merged = model(probe).logits.clone()
    if was_training:
        model.train()

    train_ds = load_dataset("json", data_files=str(ROOT / d_cfg["train_file"]), split="train")
    val_ds = load_dataset("json", data_files=str(ROOT / d_cfg["val_file"]), split="train")
    print(f"данные: train {len(train_ds)}, val {len(val_ds)}", flush=True)

    dpo_cfg = DPOConfig(
        output_dir=str(out_dir),
        per_device_train_batch_size=t_cfg["per_device_train_batch_size"],
        gradient_accumulation_steps=t_cfg["gradient_accumulation_steps"],
        max_steps=t_cfg["max_steps"],
        learning_rate=t_cfg["learning_rate"],
        warmup_steps=t_cfg["warmup_steps"],
        lr_scheduler_type=t_cfg["lr_scheduler_type"],
        beta=t_cfg["beta"],
        loss_type=t_cfg["loss_type"],
        max_length=t_cfg["max_length"],
        precompute_ref_log_probs=t_cfg["precompute_ref_log_probs"],
        fp16=t_cfg["fp16"],
        logging_steps=t_cfg["logging_steps"],
        eval_strategy=t_cfg["eval_strategy"],
        eval_steps=t_cfg["eval_steps"],
        per_device_eval_batch_size=t_cfg["per_device_eval_batch_size"],
        save_strategy=t_cfg["save_strategy"],
        save_steps=t_cfg["save_steps"],
        save_total_limit=t_cfg["save_total_limit"],
        seed=t_cfg["seed"],
        gradient_checkpointing=t_cfg["gradient_checkpointing"],
        gradient_checkpointing_kwargs=t_cfg["gradient_checkpointing_kwargs"],
        report_to=[],
    )
    lora = LoraConfig(r=l_cfg["r"], lora_alpha=l_cfg["lora_alpha"],
                      lora_dropout=l_cfg["lora_dropout"],
                      target_modules=l_cfg["target_modules"],
                      task_type=l_cfg["task_type"])

    # ref_model=None + НОВЫЙ peft_config: reference = отключённый адаптер == merged-SFT
    trainer = DPOTrainer(model=model, ref_model=None, args=dpo_cfg,
                         train_dataset=train_ds, eval_dataset=val_ds,
                         processing_class=tok, peft_config=lora)
    assert trainer.ref_model is None, "ref_model должен быть None (PEFT-путь, одна копия весов)"

    patched = use_stable_scaler(trainer)
    scaler = trainer.accelerator.scaler
    print(f"[scaler] patched={patched}, init_scale_now={scaler.get_scale() if scaler else None}", flush=True)
    assert patched, "GradScaler не найден/не включён"

    diag = StepDiag(trainer, log_path=out_dir / "step_diag.jsonl")
    trainer.add_callback(diag)

    # численная проверка reference == merged-SFT (до precompute)
    with torch.no_grad(), trainer.model.disable_adapter():
        logits_ref = trainer.model(probe).logits
    diff_ref = (logits_ref.float() - ref_logits_merged.float()).abs().max().item()
    print(f"[reference] max|logits(disable_adapter) - logits(merged SFT)| = {diff_ref:.2e}", flush=True)
    assert diff_ref < 1e-3, "reference != merged-SFT — схема DPO нарушена"

    # замер precompute: выполняется внутри DPOTrainer.__init__ или при train()
    has_ref_cols = "ref_chosen_logps" in trainer.train_dataset.column_names
    t_pre = time.perf_counter()
    if not has_ref_cols:
        # TRL вычислит при train(); замерим общий init+train в summary
        print("[precompute] колонки отсутствуют — будут вычислены при train()", flush=True)
        precompute_note = "вычисление внутри train() (замер по разнице wall-времени)"
    else:
        precompute_note = f"вычислено в __init__ за {time.perf_counter() - t_pre:.1f}s (замер неточен, init включает токенизацию)"
    print(f"[precompute] {precompute_note}", flush=True)

    t0 = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    train_result = trainer.train(resume_from_checkpoint=args.resume)
    wall = time.perf_counter() - t0
    vram = torch.cuda.max_memory_allocated() / 2**30

    adapter_dir = out_dir / "adapter"
    trainer.save_model(str(adapter_dir))
    summary = {
        "train_result": {k: v for k, v in train_result.metrics.items()},
        "reference_check_max_diff": diff_ref,
        "precompute": precompute_note,
        "scaler_init_scale": 1024.0,
        "scaler_scale_end": scaler.get_scale() if scaler else None,
        "step_diag": diag.summary(),
        "wall_s": round(wall, 1),
        "vram_peak_gb": round(vram, 3),
        "adapter_dir": str(adapter_dir),
    }
    (out_dir / "run_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                                              encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
