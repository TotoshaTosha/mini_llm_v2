"""Очистка, дедупликация, split train/val и статистика корпуса.

Вход:  data/raw/TinyStories-train.first160MB.txt — истории, разделённые "<|endoftext|>".
Выход: data/processed/train.txt, val.txt (одна история = одна строка), stats.json.

Правила подготовки (без утечки):
  1. разбор историй по разделителю;
  2. фильтры: пустые, слишком короткие, с управляющими символами;
  3. точная дедупликация (по нормализованному тексту) ДО split;
  4. перемешивание с фиксированным seed и разбиение на уровне целых историй.
"""
import argparse
import json
import random
import re
from pathlib import Path

SEPARATOR = "<|endoftext|>"
CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
WS_RE = re.compile(r"\s+")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw/TinyStories-train.first160MB.txt")
    ap.add_argument("--out-dir", default="data/processed")
    ap.add_argument("--min-chars", type=int, default=200)
    ap.add_argument("--min-words", type=int, default=30)
    ap.add_argument("--val-frac", type=float, default=0.01)
    ap.add_argument("--seed", type=int, default=1234)
    args = ap.parse_args()

    root = Path(__file__).resolve().parents[1]
    raw_path = root / args.raw
    out_dir = root / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"чтение {raw_path}")
    text = raw_path.read_text(encoding="utf-8", errors="replace")
    blocks = text.split(SEPARATOR)
    n_raw = len(blocks)

    stories, n_empty, n_short, n_control = [], 0, 0, 0
    for block in blocks:
        story = WS_RE.sub(" ", block).strip()
        if not story:
            n_empty += 1
            continue
        if len(story) < args.min_chars or len(story.split()) < args.min_words:
            n_short += 1
            continue
        if CONTROL_RE.search(story):
            n_control += 1
            continue
        stories.append(story)

    # точная дедупликация по нормализованному тексту (до split — без утечки)
    seen, unique, n_dup = set(), [], 0
    for story in stories:
        key = story.lower()
        if key in seen:
            n_dup += 1
            continue
        seen.add(key)
        unique.append(story)
    stories = unique

    rng = random.Random(args.seed)
    rng.shuffle(stories)
    n_val = max(1, int(round(len(stories) * args.val_frac)))
    val, train = stories[:n_val], stories[n_val:]

    train_path = out_dir / "train.txt"
    val_path = out_dir / "val.txt"
    train_path.write_text("\n".join(train) + "\n", encoding="utf-8")
    val_path.write_text("\n".join(val) + "\n", encoding="utf-8")

    all_words = [w for s in stories for w in s.lower().split()]
    lens = sorted(len(s) for s in stories)

    def deciles(seq):
        n = len(seq)
        return {f"p{p}": seq[min(n - 1, int(n * p / 100))] for p in (0, 10, 25, 50, 75, 90, 100)}

    stats = {
        "raw": {
            "file": str(raw_path.relative_to(root)),
            "bytes": raw_path.stat().st_size,
            "blocks_split": n_raw,
        },
        "filters": {
            "empty_removed": n_empty,
            "short_removed(min_chars=%d,min_words=%d)" % (args.min_chars, args.min_words): n_short,
            "control_chars_removed": n_control,
            "exact_duplicates_removed": n_dup,
            "stories_final": len(stories),
        },
        "split": {
            "method": "shuffle(seed=%d) + история целиком в train или val (без утечки), дедуп ДО split" % args.seed,
            "val_frac": args.val_frac,
            "train_stories": len(train),
            "val_stories": len(val),
            "train_chars": sum(map(len, train)),
            "val_chars": sum(map(len, val)),
            "train_lines_written": len(train),
            "val_lines_written": len(val),
        },
        "text": {
            "unique_words_lowercased": len(set(all_words)),
            "total_words": len(all_words),
            "story_len_chars_deciles": deciles(lens),
        },
    }
    stats_path = out_dir / "stats.json"
    stats_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps(stats, ensure_ascii=False, indent=2))
    print(f"train.txt: {len(train)} историй | val.txt: {len(val)} историй | {stats_path}")


if __name__ == "__main__":
    main()
