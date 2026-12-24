"""Полноценное SFT: Qwen2.5-0.5B-Instruct + LoRA (направление A, п. 4.4).

Перенос проверенной стратегии из smoke-теста:
  - GradScaler init_scale=1024 (use_stable_scaler, НЕ второй scaler);
  - StepDiag: применённые/пропущенные шаги, конечность градиентов до zero_grad;
  - assistant_only_loss=True (валидация маски — check_datasets.py).

Resume: trainer.train(resume_from_checkpoint=True) при наличии checkpoint-*
в output_dir (запуск с флагом --resume).

Запуск (venv, из mini_llm_v2/):
    post_training/.venv/Scripts/python post_training/scripts/train_sft.py \
        --config post_training/configs/train_sft.yaml [--max-steps 8] [--resume]
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ["HF_HOME"] = r"E:/ai_project/.hf_cache"      # ДО импортов hf_hub/transformers
os.environ["USE_HUB_KERNELS"] = "0"

import torch  # noqa: E402
import yaml  # noqa: E402
from datasets import load_dataset  # noqa: E402
from peft import LoraConfig  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402
from trl import SFTConfig, SFTTrainer  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from posttrain_utils import StepDiag, use_stable_scaler  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="post_training/configs/train_sft.yaml")
    ap.add_argument("--max-steps", type=int, default=None, help="переопределить max_steps (для коротких тестов)")
    ap.add_argument("--resume", action="store_true", help="resume_from_checkpoint при наличии")
    args = ap.parse_args()

    cfg_path = ROOT / args.config
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    m_cfg, l_cfg, d_cfg, t_cfg = cfg["model"], cfg["lora"], cfg["data"], cfg["training"]
    if args.max_steps is not None:
        t_cfg["max_steps"] = args.max_steps

    out_dir = ROOT / t_cfg["output_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    # snapshot конфигурации + версии
    import transformers, peft, trl, accelerate
    snap = {
        "config": cfg,
        "versions": {"torch": torch.__version__, "transformers": transformers.__version__,
                     "trl": trl.__version__, "peft": peft.__version__,
                     "accelerate": accelerate.__version__},
        "base_model_revision": "7ae557604adf67be50417f59c2c2f167def9a775",
        "started": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (out_dir / "run_config.json").write_text(json.dumps(snap, ensure_ascii=False, indent=2),
                                             encoding="utf-8")
    print(f"out_dir: {out_dir} | max_steps: {t_cfg['max_steps']}", flush=True)

    torch.manual_seed(t_cfg["seed"])
    tok = AutoTokenizer.from_pretrained(m_cfg["base_model"])
    model = AutoModelForCausalLM.from_pretrained(m_cfg["base_model"], dtype=torch.float16).to("cuda")

    train_ds = load_dataset("json", data_files=str(ROOT / d_cfg["train_file"]), split="train")
    val_ds = load_dataset("json", data_files=str(ROOT / d_cfg["val_file"]), split="train")
    print(f"данные: train {len(train_ds)}, val {len(val_ds)}", flush=True)

    sft_cfg = SFTConfig(
        output_dir=str(out_dir),
        per_device_train_batch_size=t_cfg["per_device_train_batch_size"],
        gradient_accumulation_steps=t_cfg["gradient_accumulation_steps"],
        max_steps=t_cfg["max_steps"],
        learning_rate=t_cfg["learning_rate"],
        warmup_steps=t_cfg["warmup_steps"],
        lr_scheduler_type=t_cfg["lr_scheduler_type"],
        weight_decay=t_cfg["weight_decay"],
        max_grad_norm=t_cfg["max_grad_norm"],
        fp16=t_cfg["fp16"],
        max_length=t_cfg["max_length"],
        assistant_only_loss=d_cfg["assistant_only_loss"],
        packing=d_cfg["packing"],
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

    trainer = SFTTrainer(model=model, args=sft_cfg, train_dataset=train_ds,
                         eval_dataset=val_ds, processing_class=tok, peft_config=lora)

    # GradScaler-стратегия (перенос из smoke; проверка фактического применения)
    patched = use_stable_scaler(trainer)
    scaler = trainer.accelerator.scaler
    print(f"[scaler] patched={patched}, init_scale_now={scaler.get_scale() if scaler else None} "
          f"(ожидается 1024 после первого unscale)", flush=True)
    assert patched, "GradScaler не найден/не включён — fp16-стратегия не применена"

    diag = StepDiag(trainer, log_path=out_dir / "step_diag.jsonl")
    trainer.add_callback(diag)

    t0 = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    train_result = trainer.train(resume_from_checkpoint=args.resume)
    wall = time.perf_counter() - t0
    vram = torch.cuda.max_memory_allocated() / 2**30

    # сохранение адаптера + метаданные
    adapter_dir = out_dir / "adapter"
    trainer.save_model(str(adapter_dir))
    summary = {
        "train_result": {k: v for k, v in train_result.metrics.items()},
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
