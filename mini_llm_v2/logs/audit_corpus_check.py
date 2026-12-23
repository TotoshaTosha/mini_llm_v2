"""Аудит корпуса и токенизатора (только чтение). Временный скрипт аудита."""
import hashlib
import json

import numpy as np

SEP = "<|" + "end" + "oftext" + "|>"  # собрано по частям, чтобы исключить искажение литерала при пересылке; см. stage1_audit.md

# --- 1. пересечение train/val ---
train = [l.rstrip("\n") for l in open("data/processed/train.txt", encoding="utf-8")]
val = [l.rstrip("\n") for l in open("data/processed/val.txt", encoding="utf-8")]
print(f"train: {len(train)} строк, val: {len(val)} строк")

tr_set, va_set = set(train), set(val)
print("точное пересечение строк train∩val:", len(tr_set & va_set))

norm = lambda s: " ".join(s.lower().split())
tr_norm, va_norm = set(map(norm, train)), set(map(norm, val))
print("пересечение после нормализации (регистр/пробелы):", len(tr_norm & va_norm))


def head_key(s):
    return hashlib.md5(norm(s)[:100].encode()).hexdigest()


tr_heads = set(head_key(s) for s in train)
cross = sum(1 for s in val if head_key(s) in tr_heads)
print(f"совпадений первых 100 символов train∩val (эвристика near-dup): {cross}")

# --- 2. целостность последней записи raw (префикс 160 МБ) ---
raw = open("data/raw/TinyStories-train.first160MB.txt", encoding="utf-8", errors="replace").read()
print("\nraw: размер", len(raw), "символов; конец файла:", repr(raw[-60:]))
blocks = raw.split(SEP)
print("блоков после split по", repr(SEP), ":", len(blocks))
last_block = blocks[-1].strip()
print(f"последний блок: {len(last_block)} символов, {len(last_block.split())} слов")
print("начало:", repr(last_block[:80]))
print("конец: ", repr(last_block[-80:]))
norm_last = norm(last_block)
in_train = any(norm(s) == norm_last for s in train)
in_val = any(norm(s) == norm_last for s in val)
print("последний блок в train.txt?", in_train, "| в val.txt?", in_val)

# --- 3. границы историй в processed ---
cnt_sep = sum(1 for l in train if SEP in l)
print(f"\nстрок train, содержащих {SEP!r}: {cnt_sep} (должно быть 0)")
empty_tr = sum(1 for l in open("data/processed/train.txt", encoding="utf-8") if not l.strip())
empty_va = sum(1 for l in open("data/processed/val.txt", encoding="utf-8") if not l.strip())
print("пустых строк: train", empty_tr, "| val", empty_va)

# --- 4. доля спец-токенов в потоке ---
ids = np.load("data/processed/train_ids.npy", mmap_mode="r")
n = len(ids)
counts = {name: int(np.count_nonzero(ids == i)) for name, i in (("PAD", 0), ("BOS", 1), ("EOS", 2), ("UNK", 3))}
print(f"\ntrain_ids: {n:,} токенов")
for k, v in counts.items():
    print(f"  {k}: {v:,} ({100 * v / n:.3f}%)")
va = np.load("data/processed/val_ids.npy", mmap_mode="r")
print(f"val_ids: {len(va):,} токенов; EOS {int(np.count_nonzero(va == 2)):,} (историй в val: {len(val)})")
bpe = json.load(open("data/processed/tokenizer_stats.json", encoding="utf-8"))
print("tokenizer_stats.trained_on:", bpe["trained_on"])
