"""Обучение BPE-токенизатора ТОЛЬКО на train-части + претокенизация корпуса.

Выход:
  data/processed/tokenizer/tokenizer.json + tokenizer_config.json
  data/processed/train_ids.npy, val_ids.npy (uint16; каждая история в рамке <BOS>...<EOS>)
  data/processed/tokenizer_stats.json — статистика токенизации и проверки
"""
import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.tokenizer import SPECIAL_TOKENS, load_tokenizer, train_bpe  # noqa: E402


def stories(path: Path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield line


def encode_corpus(tok, path: Path, specials) -> np.ndarray:
    """Каждая история -> [BOS] + ids + [EOS]; склейка в один uint16-поток."""
    bos, eos = specials["<BOS>"], specials["<EOS>"]
    unk = specials["<UNK>"]
    lines = list(stories(path))
    encodings = tok.encode_batch(lines)
    chunks, n_unk = [], 0
    for enc in encodings:
        ids = enc.ids
        n_unk += ids.count(unk)
        chunks.append(np.asarray([bos] + ids + [eos], dtype=np.uint16))
    ids = np.concatenate(chunks) if chunks else np.empty(0, dtype=np.uint16)
    return ids, n_unk, lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="data/processed/train.txt")
    ap.add_argument("--val", default="data/processed/val.txt")
    ap.add_argument("--out-dir", default="data/processed/tokenizer")
    ap.add_argument("--ids-dir", default="data/processed")
    ap.add_argument("--vocab-size", type=int, default=8192)
    ap.add_argument("--seed", type=int, default=1234)
    args = ap.parse_args()

    train_path = ROOT / args.train
    val_path = ROOT / args.val
    out_dir = ROOT / args.out_dir
    ids_dir = ROOT / args.ids_dir

    print(f"обучение BPE (vocab_size={args.vocab_size}) на {train_path} ...")
    tok = train_bpe([str(train_path)], str(out_dir), args.vocab_size)

    tok_loaded, cfg = load_tokenizer(out_dir)
    specials = {t: tok_loaded.token_to_id(t) for t in SPECIAL_TOKENS}
    assert all(v is not None for v in specials.values()), "спец-токены не попали в словарь"
    print("спец-токены:", specials, "| vocab_size:", tok_loaded.get_vocab_size())

    # --- проверки токенизатора ---
    rng = random.Random(args.seed)
    val_stories = list(stories(val_path))
    sample = rng.sample(val_stories, min(30, len(val_stories)))
    n_rt_ok = sum(tok_loaded.decode(tok_loaded.encode(s).ids, skip_special_tokens=False) == s for s in sample)
    print(f"round-trip: {n_rt_ok}/{len(sample)} историй восстановлены точно")

    weird = ["🚀🎉✨", "中文测试", "Привет, мир!", "Ω≈ç√∫˜µ≤≥÷"]
    weird_ok = all(
        tok_loaded.decode(tok_loaded.encode(s).ids, skip_special_tokens=False) == s for s in weird
    )
    unk_in_weird = any(specials["<UNK>"] in tok_loaded.encode(s).ids for s in weird)
    print(f"round-trip юникода/эмодзи: {weird_ok}; UNK встретился: {unk_in_weird}")

    # --- претокенизация train/val ---
    print("токенизация train ...")
    train_ids, train_unk, train_lines = encode_corpus(tok_loaded, train_path, specials)
    print("токенизация val ...")
    val_ids, val_unk, _ = encode_corpus(tok_loaded, val_path, specials)

    np.save(ids_dir / "train_ids.npy", train_ids)
    np.save(ids_dir / "val_ids.npy", val_ids)

    n_train_chars = sum(map(len, train_lines))
    stats = {
        "vocab_size": tok_loaded.get_vocab_size(),
        "special_tokens_ids": specials,
        "trained_on": str(train_path.relative_to(ROOT)),
        "train": {
            "stories": len(train_lines),
            "tokens": int(len(train_ids)),
            "unk_tokens": int(train_unk),
            "unk_rate": float(train_unk) / max(1, len(train_ids)),
            "chars_per_token": float(n_train_chars) / max(1, len(train_ids)),
        },
        "val": {
            "stories": len(val_stories),
            "tokens": int(len(val_ids)),
            "unk_tokens": int(val_unk),
        },
        "checks": {
            "round_trip_exact": f"{n_rt_ok}/{len(sample)}",
            "unicode_round_trip": bool(weird_ok),
            "unk_in_unicode_test": bool(unk_in_weird),
        },
        "note": "UNK не должен встречаться: ByteLevel BPE покрывает все 256 байтов",
    }
    (ids_dir / "tokenizer_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
