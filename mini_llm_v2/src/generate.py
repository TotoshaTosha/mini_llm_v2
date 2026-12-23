"""Генерация текста из checkpoint: greedy / sampling с temperature и top-k.

Пример:
    python src/generate.py --checkpoint checkpoints/small_v1/checkpoint.pt \
        --prompt "One day, a little girl named Lily" --mode sample \
        --temperature 0.8 --top-k 50 --num-samples 4
"""
import argparse
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.model import ModelConfig, TransformerLM  # noqa: E402
from src.tokenizer import load_tokenizer  # noqa: E402


@torch.no_grad()
def generate_text(model, tok, tok_cfg, model_cfg, prompt, max_new_tokens,
                  mode="sample", temperature=0.8, top_k=50, device="cpu", seed=None):
    specials = {t: tok.token_to_id(t) for t in ("<PAD>", "<BOS>", "<EOS>", "<UNK>")}
    if seed is not None:
        torch.manual_seed(seed)
    ids = tok.encode(prompt).ids if prompt else []
    ids = [specials["<BOS>"]] + ids
    idx = torch.tensor([ids], dtype=torch.long, device=device)
    t0 = time.time()
    out = model.generate(
        idx,
        max_new_tokens=max_new_tokens,
        temperature=0.0 if mode == "greedy" else temperature,
        top_k=top_k if mode == "sample" else None,
        eos_id=specials["<EOS>"],
    )
    elapsed = time.time() - t0
    text = tok.decode(out[0].tolist(), skip_special_tokens=True)
    return text, out.size(1) - idx.size(1), elapsed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--prompt", default="One day, a little girl named Lily")
    ap.add_argument("--mode", choices=["greedy", "sample"], default="sample")
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-k", type=int, default=50)
    ap.add_argument("--max-new-tokens", type=int, default=150)
    ap.add_argument("--num-samples", type=int, default=1)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", default=None, help="файл для примеров генерации")
    args = ap.parse_args()

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model_cfg = ModelConfig(**ckpt["model_config"])
    model = TransformerLM(model_cfg).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    tok, tok_cfg = load_tokenizer(ckpt["tokenizer_dir"])
    print(f"checkpoint: {args.checkpoint} | step {ckpt['step']} | params {model.num_params(False):,} | device {device}")

    lines = [
        f"# Генерация из checkpoint {args.checkpoint} (step {ckpt['step']})",
        f"# mode={args.mode} temperature={args.temperature} top_k={args.top_k} "
        f"max_new_tokens={args.max_new_tokens}",
        f"# prompt: {args.prompt!r}",
        "",
    ]
    for i in range(args.num_samples):
        text, n_new, elapsed = generate_text(
            model, tok, tok_cfg, model_cfg, args.prompt, args.max_new_tokens,
            mode=args.mode, temperature=args.temperature, top_k=args.top_k,
            device=device, seed=args.seed + i,
        )
        header = f"--- sample {i + 1} | {n_new} новых токенов за {elapsed:.2f} c ---"
        print(header)
        print(text)
        print()
        lines += [header, text, ""]

    out_path = Path(args.out) if args.out else ROOT / "logs" / f"generation_{Path(args.checkpoint).parent.name}.txt"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"сохранено: {out_path}")


if __name__ == "__main__":
    main()
