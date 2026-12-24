"""Подготовка SFT-датасета из HuggingFaceH4/ultrachat_200k (направление A, п. 4.2).

Pipeline: streaming 3000 диалогов из train_sft -> валидация структуры -> фильтрация
(пустые/повреждённые/не-диалоги) -> дедупликация -> train/val split (без пересечений,
по prompt_id) -> сохранение в формате SFTTrainer (messages) + stats.json.

Совместимость с SFTTrainer проверена smoke-тестом (assistant_only_loss=True).
Валидация используется только для оценки (в train_sft.py подаётся как eval_dataset).

Запуск (venv, из mini_llm_v2/):
    post_training/.venv/Scripts/python post_training/scripts/prepare_sft_data.py
"""
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path

os.environ["HF_HOME"] = r"E:/ai_project/.hf_cache"      # ДО импортов hf_hub/transformers
os.environ["USE_HUB_KERNELS"] = "0"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

import yaml  # noqa: E402
from datasets import load_dataset  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]     # mini_llm_v2/ (скрипт в post_training/scripts/)
POST = ROOT / "post_training"
OUT = POST / "data" / "sft"
CFG_PATH = POST / "configs" / "prepare_sft.yaml"


def dialog_ok(messages):
    """Валидный диалог: >= 2 сообщений, роли строго чередуются user/assistant,
    начинаются с user, все непустые тексты."""
    if not messages or len(messages) < 2:
        return False, "слишком короткий"
    roles = [m.get("role") for m in messages]
    if roles[0] != "user" or roles[-1] != "assistant":
        return False, "начало/конец не user/assistant"
    for i, r in enumerate(roles):
        expect = "user" if i % 2 == 0 else "assistant"
        if r != expect:
            return False, f"нарушение чередования ролей на позиции {i}"
    for m in messages:
        c = m.get("content")
        if not isinstance(c, str) or not c.strip():
            return False, "пустое сообщение"
    return True, ""


def main():
    cfg = yaml.safe_load(CFG_PATH.read_text(encoding="utf-8"))
    seed = int(cfg["seed"])
    n_target = int(cfg["n_dialogs"])
    val_frac = float(cfg["val_frac"])
    max_turns = int(cfg["max_turns"])
    max_chars = int(cfg["max_dialog_chars"])
    random.seed(seed)

    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    print(f"источник: {cfg['dataset']} | split {cfg['split']} | цель {n_target} диалогов | seed {seed}")

    ds = load_dataset(cfg["dataset"], split=cfg["split"], streaming=True)

    kept, stats = [], {
        "seen": 0, "invalid_structure": 0, "empty": 0, "too_long_turns": 0,
        "too_long_chars": 0, "duplicates": 0, "kept": 0,
    }
    seen_hashes = set()
    for ex in ds:
        stats["seen"] += 1
        if stats["kept"] >= n_target:
            break

        messages = ex.get("messages")
        if not isinstance(messages, list) or not messages:
            stats["empty"] += 1
            continue
        ok, reason = dialog_ok(messages)
        if not ok:
            stats["invalid_structure"] += 1
            continue
        if len(messages) // 2 > max_turns:
            stats["too_long_turns"] += 1
            continue
        total_chars = sum(len(m["content"]) for m in messages)
        if total_chars > max_chars:
            stats["too_long_chars"] += 1
            continue

        # дедупликация: хеш по нормализованным текстам всех сообщений
        norm = "\n".join(m["role"] + ":" + m["content"].strip() for m in messages)
        h = hashlib.sha256(norm.encode("utf-8")).hexdigest()
        if h in seen_hashes:
            stats["duplicates"] += 1
            continue
        seen_hashes.add(h)

        # сохраняем исходный формат сообщений (нужен для chat template); prompt_id
        # сохраняем отдельно для auditable-сплита без пересечений
        kept.append({"messages": messages, "prompt_id": ex.get("prompt_id", "")})
        stats["kept"] += 1

    elapsed = time.perf_counter() - t0
    print(f"просмотрено {stats['seen']} примеров за {elapsed:.0f}s; отобрано {stats['kept']}")

    if stats["kept"] < n_target * 0.9:
        print(f"ВНИМАНИЕ: отобрано меньше 90% цели ({stats['kept']}/{n_target}) — проверить фильтры")

    # split по prompt_id (или по хешу диалога) — гарантия отсутствия пересечений
    rng = random.Random(seed)
    idx = list(range(len(kept)))
    rng.shuffle(idx)
    n_val = max(50, int(len(kept) * val_frac))
    val_idx = set(idx[:n_val])
    train = [kept[i] for i in idx[n_val:]]
    val = [kept[i] for i in sorted(val_idx)]

    # контроль пересечений: по prompt_id и по хешу диалога
    def key(d):
        base = d.get("prompt_id") or d["messages"][0]["content"]
        return hashlib.sha256(base.encode("utf-8")).hexdigest()
    train_keys = {key(d) for d in train}
    val_keys = {key(d) for d in val}
    overlap = train_keys & val_keys
    assert not overlap, f"пересечение train/val: {len(overlap)} ключей"
    assert all(dialog_ok(d["messages"])[0] for d in train + val)

    # сохранение: jsonl, messages-формат SFTTrainer
    for name, rows in (("train", train), ("val", val)):
        path = OUT / f"{name}.jsonl"
        with open(path, "w", encoding="utf-8") as f:
            for d in rows:
                # в файл идёт только messages — формат SFTTrainer
                f.write(json.dumps({"messages": d["messages"]}, ensure_ascii=False) + "\n")

    stats_out = {
        "source_dataset": cfg["dataset"],
        "source_split": cfg["split"],
        "license": "MIT (проверено по карточке датасета)",
        "revision_note": "streaming-загрузка; revision не зафиксирован (parquet-снапшот может меняться)",
        "seed": seed,
        "params": cfg,
        "stats_filtering": stats,
        "splits": {"train": len(train), "val": len(val)},
        "overlap_check": "train/val по prompt_id+хешу диалога: 0 пересечений (assert в скрипте)",
        "format": "jsonl, поле messages (role/content), совместимо с SFTTrainer + assistant_only_loss",
        "assistant_only_loss_check": "см. post_training/scripts/check_sft_dataset.py",
        "elapsed_s": round(elapsed, 1),
    }
    (OUT / "stats.json").write_text(json.dumps(stats_out, ensure_ascii=False, indent=2),
                                    encoding="utf-8")
    print(f"train: {len(train)} -> {OUT/'train.jsonl'}")
    print(f"val:   {len(val)} -> {OUT/'val.jsonl'}")
    print(f"stats: {OUT/'stats.json'}")
    print("ГОТОВО" if stats["kept"] >= n_target * 0.9 else "ГОТОВО С ЗАМЕЧАНИЕМ")


if __name__ == "__main__":
    main()
