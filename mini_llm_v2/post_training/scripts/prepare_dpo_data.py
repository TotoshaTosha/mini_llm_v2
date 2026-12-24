"""Подготовка DPO-датасета из Intel/orca_dpo_pairs (направление A, п. 4.3).

Pipeline: загрузка train (12,859 строк) -> валидация структуры -> фильтрация
(пустые/повреждённые/chosen==rejected/JSON-ответы) -> лимиты длины в токенах
Qwen (исключение, не молчаливое усечение) -> дедупликация -> train/val split
-> сохранение jsonl (prompt/chosen/rejected) + stats.json.

Политика усечения (в TRL 1.20.0 НЕТ max_prompt_length в DPOConfig):
  - формат conversational: prompt = [system (если непустой), user(question)];
  - примеры исключаются, если рендер промпта > max_prompt_tokens (256) или
    выбранный ответ > max_completion_tokens (224) — фиксируется в статистике;
  - выбранные примеры гарантированно укладываются в max_length=512, поэтому
    TRL-усечение (keep_start/keep_end) не срабатывает вовсе — политика
    "фильтрация вместо молчаливого усечения", число исключений зафиксировано.

Запуск (venv, из mini_llm_v2/):
    post_training/.venv/Scripts/python post_training/scripts/prepare_dpo_data.py
"""
import hashlib
import json
import os
import random
import time
from pathlib import Path

os.environ["HF_HOME"] = r"E:/ai_project/.hf_cache"      # ДО импортов hf_hub/transformers
os.environ["USE_HUB_KERNELS"] = "0"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

import yaml  # noqa: E402
from datasets import load_dataset  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
POST = ROOT / "post_training"
OUT = POST / "data" / "dpo"
CFG_PATH = POST / "configs" / "prepare_dpo.yaml"


def pair_ok_raw(ex):
    """Валидация ИСХОДНОЙ записи (строки): chosen/rejected непустые и различные."""
    ch, rj = ex.get("chosen"), ex.get("rejected")
    for v in (ch, rj):
        if not isinstance(v, str) or not v.strip():
            return False, "пустой chosen/rejected"
    if ch.strip() == rj.strip():
        return False, "chosen == rejected"
    return True, ""


def pair_ok(ex):
    """Валидация ВЫХОДНОЙ записи (conversational): список с assistant-сообщением."""
    ch, rj = ex.get("chosen"), ex.get("rejected")
    try:
        ch_c = ch[0]["content"]
        rj_c = rj[0]["content"]
        ch_role, rj_role = ch[0]["role"], rj[0]["role"]
    except (TypeError, KeyError, IndexError):
        return False, "неверный формат chosen/rejected"
    for v in (ch_c, rj_c):
        if not isinstance(v, str) or not v.strip():
            return False, "пустой chosen/rejected"
    if ch_role != "assistant" or rj_role != "assistant":
        return False, "роль не assistant"
    if ch_c.strip() == rj_c.strip():
        return False, "chosen == rejected"
    return True, ""


def looks_like_json(s):
    s = s.strip()
    return (s.startswith("[") and s.endswith("]")) or (s.startswith("{") and s.endswith("}"))


def main():
    cfg = yaml.safe_load(CFG_PATH.read_text(encoding="utf-8"))
    seed = int(cfg["seed"])
    n_target = int(cfg["n_pairs"])
    val_frac = float(cfg["val_frac"])
    max_prompt_tok = int(cfg["max_prompt_tokens"])
    max_completion_tok = int(cfg["max_completion_tokens"])
    random.seed(seed)

    tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    print(f"источник: {cfg['dataset']} | цель {n_target} пар | seed {seed}")
    print(f"лимиты: prompt <= {max_prompt_tok} ток., ответ <= {max_completion_tok} ток. (исключение, не усечение)")

    ds = load_dataset(cfg["dataset"], split="train")
    print(f"загружено {len(ds)} строк")

    stats = {"total": len(ds), "invalid": 0, "chosen_eq_rejected": 0, "json_answer": 0,
             "too_long_prompt": 0, "too_long_completion": 0, "duplicates": 0, "kept": 0}
    kept, seen = [], set()

    for ex in ds:
        ok, reason = pair_ok_raw(ex)
        if not ok:
            if reason == "chosen == rejected":
                stats["chosen_eq_rejected"] += 1
            else:
                stats["invalid"] += 1
            continue
        ch_c, rj_c = ex["chosen"], ex["rejected"]
        # orca: ответы часто являются JSON-массивами — для чат-тренажа это нерелевантный стиль
        if looks_like_json(ch_c):
            stats["json_answer"] += 1
            continue

        # conversational prompt: system только если непустой, затем user (question)
        messages = []
        if (ex.get("system") or "").strip():
            messages.append({"role": "system", "content": ex["system"].strip()})
        messages.append({"role": "user", "content": ex["question"].strip()})

        # рендерим промпт как его отрендерит DPOTrainer (add_generation_prompt=True)
        prompt_ids = tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
        if len(prompt_ids) > max_prompt_tok:
            stats["too_long_prompt"] += 1
            continue
        ch_ids = tok(ch_c, add_special_tokens=False)["input_ids"]
        rj_ids = tok(rj_c, add_special_tokens=False)["input_ids"]
        if len(ch_ids) > max_completion_tok or len(rj_ids) > max_completion_tok:
            stats["too_long_completion"] += 1
            continue
        if len(prompt_ids) + max(len(ch_ids), len(rj_ids)) > int(cfg["max_length"]):
            stats["too_long_completion"] += 1   # суммарно не влезает в max_length
            continue

        norm = ex["question"].strip()[:500]
        h = hashlib.sha256(norm.encode("utf-8")).hexdigest()
        if h in seen:
            stats["duplicates"] += 1
            continue
        seen.add(h)

        kept.append({
            "prompt": messages,
            "chosen": [{"role": "assistant", "content": ch_c.strip()}],
            "rejected": [{"role": "assistant", "content": rj_c.strip()}],
        })
        stats["kept"] += 1
        if stats["kept"] >= n_target:
            break

    elapsed = time.perf_counter() - t0
    print(f"готово за {elapsed:.0f}s: {stats}")
    if stats["kept"] < n_target:
        print(f"ВНИМАНИЕ: цели не достигнуто ({stats['kept']}/{n_target})")

    # split без пересечений
    rng = random.Random(seed)
    idx = list(range(len(kept)))
    rng.shuffle(idx)
    n_val = max(50, int(len(kept) * val_frac))
    val_idx = set(idx[:n_val])
    train = [kept[i] for i in idx[n_val:]]
    val = [kept[i] for i in sorted(val_idx)]

    def key(d):
        return hashlib.sha256(d["prompt"][-1]["content"][:500].encode("utf-8")).hexdigest()
    overlap = {key(d) for d in train} & {key(d) for d in val}
    assert not overlap, f"пересечение train/val: {len(overlap)}"
    assert all(pair_ok(d)[0] for d in train + val)

    for name, rows in (("train", train), ("val", val)):
        with open(OUT / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for d in rows:
                f.write(json.dumps(d, ensure_ascii=False) + "\n")

    stats_out = {
        "source_dataset": cfg["dataset"],
        "license": "apache-2.0 (проверено по карточке датасета)",
        "seed": seed,
        "params": cfg,
        "stats_filtering": stats,
        "splits": {"train": len(train), "val": len(val)},
        "truncation_policy": (
            "фильтрация вместо усечения: примеры с промптом > %d токенов или ответом > %d "
            "токенов ИСКЛЮЧЕНЫ (числа в stats_filtering); отобранные пары укладываются в "
            "max_length=%d, поэтому TRL-усечение не срабатывает; TRL 1.20 не имеет "
            "max_prompt_length в DPOConfig — параметр не используется" % (max_prompt_tok, max_completion_tok, cfg["max_length"])
        ),
        "format": "jsonl conversational: prompt ([system?, user]), chosen/rejected ([assistant]) — требование TRL 1.20 is_conversational",
        "elapsed_s": round(elapsed, 1),
    }
    (OUT / "stats.json").write_text(json.dumps(stats_out, ensure_ascii=False, indent=2),
                                    encoding="utf-8")
    print(f"train: {len(train)} -> {OUT/'train.jsonl'}")
    print(f"val:   {len(val)} -> {OUT/'val.jsonl'}")


if __name__ == "__main__":
    main()
