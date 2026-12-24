"""Объединение SFT-адаптера с базовой моделью (merge_and_unload) — п. 4.4/4.5.

Не перезаписывает исходную Qwen: merged-модель сохраняется в отдельный каталог
post_training/checkpoints/sft_merged/ (+ sha256 весов для воспроизводимости).
Эта merged-модель — исходная точка DPO (требование TRL 1.20: PeftModel +
peft_config вместе запрещены).

Запуск (venv, из mini_llm_v2/):
    post_training/.venv/Scripts/python post_training/scripts/merge_sft.py \
        --adapter post_training/runs/sft_full/adapter
"""
import argparse
import hashlib
import json
import os
import time
from pathlib import Path

os.environ["HF_HOME"] = r"E:/ai_project/.hf_cache"
os.environ["USE_HUB_KERNELS"] = "0"

import torch  # noqa: E402
from peft import PeftModel  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
BASE = "Qwen/Qwen2.5-0.5B-Instruct"


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(4_000_000), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", default="post_training/runs/sft_full/adapter")
    ap.add_argument("--out", default="post_training/checkpoints/sft_merged")
    args = ap.parse_args()

    adapter_path = ROOT / args.adapter
    out_dir = ROOT / args.out
    assert (adapter_path / "adapter_config.json").exists(), f"адаптер не найден: {adapter_path}"
    assert "sft_merged" in str(out_dir), "выход должен быть в checkpoints/sft_merged (не перезаписывать Qwen)"

    t0 = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.float16)
    peft_model = PeftModel.from_pretrained(model, adapter_path)
    merged = peft_model.merge_and_unload()
    print(f"merge_and_unload: {time.perf_counter() - t0:.1f}s", flush=True)

    # контрольный forward до сохранения
    ids = torch.tensor([[151644, 872, 198, 9707, 151645, 151644, 77091, 198]])  # "<|im_start|>user\nHi<|im_end|><|im_start|>assistant\n"
    with torch.no_grad():
        logits = merged(ids).logits
    assert torch.isfinite(logits).all(), "NaN/Inf в logits merged-модели"
    print(f"forward ok: logits {tuple(logits.shape)}, finite=True", flush=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(str(out_dir))
    # токенизатор обязателен: DPO загружает его из merged-каталога (chat template)
    tok = AutoTokenizer.from_pretrained(BASE)
    tok.save_pretrained(str(out_dir))
    weights = sorted(out_dir.glob("*.safetensors"))
    meta = {
        "base_model": BASE,
        "base_revision": "7ae557604adf67be50417f59c2c2f167def9a775",
        "adapter_source": str(adapter_path),
        "adapter_sha256": {p.name: sha256_file(p) for p in adapter_path.glob("*.safetensors")},
        "merged_weights_sha256": {p.name: sha256_file(p) for p in weights},
        "param_count": sum(p.numel() for p in merged.parameters()),
        "dtype": "float16",
        "forward_check": "finite logits",
        "merged_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (out_dir / "merge_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2),
                                             encoding="utf-8")
    print(f"сохранено: {out_dir} ({sum(p.stat().st_size for p in weights)/2**20:.0f} MiB) + merge_meta.json")


if __name__ == "__main__":
    main()
