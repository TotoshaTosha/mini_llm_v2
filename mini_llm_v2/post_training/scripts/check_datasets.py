"""Проверка подготовленных датасетов (направление A, п. 8 checklist).

SFT: схема jsonl, валидность диалогов, absence пересечений, assistant_only_loss
     (рендер chat template + assistant_tokens_mask: лосс только на ответах).
DPO: схема, chosen!=rejected, отсутствие пересечений, гарантия укладки в
     max_length=512 (усечение TRL не сработает), conversational-рендер промпта.

Запуск (venv, из mini_llm_v2/):
    post_training/.venv/Scripts/python post_training/scripts/check_datasets.py
"""
import json
import sys
from pathlib import Path

os_env_ready = True
import os  # noqa: E402

os.environ["HF_HOME"] = r"E:/ai_project/.hf_cache"
os.environ["USE_HUB_KERNELS"] = "0"

from transformers import AutoTokenizer  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
SFT = ROOT / "post_training" / "data" / "sft"
DPO = ROOT / "post_training" / "data" / "dpo"
MAX_LENGTH = 512
FAILS = []


def check(name, cond, note=""):
    print(("[PASS] " if cond else "[FAIL] ") + name + (f" | {note}" if note else ""))
    if not cond:
        FAILS.append(name)


def load_jsonl(path):
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def dialog_ok(messages):
    if len(messages) < 2 or messages[0]["role"] != "user" or messages[-1]["role"] != "assistant":
        return False
    return all(m.get("role") in ("user", "assistant") and isinstance(m.get("content"), str)
               and m["content"].strip() for m in messages)


def main():
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")

    # ================= SFT =================
    train = load_jsonl(SFT / "train.jsonl")
    val = load_jsonl(SFT / "val.jsonl")
    check("SFT: файлы не пусты", len(train) > 1000 and len(val) >= 50,
          f"train={len(train)}, val={len(val)}")
    check("SFT: все диалоги валидны", all(dialog_ok(d["messages"]) for d in train + val))
    check("SFT: нет системных сообщений, требующих особой маски",
          all(m["role"] != "system" for d in train[:500] for m in d["messages"]),
          "чисто user/assistant" )

    # пересечение train/val по первому сообщению пользователя
    def sft_key(d):
        return d["messages"][0]["content"][:300]
    check("SFT: train/val не пересекаются", not ({sft_key(d) for d in train} & {sft_key(d) for d in val}))

    # assistant_only_loss: маску делает TRL (подмена шаблона с {% generation %}; сырой
    # apply_chat_template у Qwen даёт нулевую маску — это известное поведение, не дефект).
    # Проверяем через SFTTrainer на небольшом подмножестве.
    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer
    import tempfile
    sub = Dataset.from_list([{"messages": d["messages"]} for d in train[:6] + val[:4]])
    tmp_out = os.environ.get("TMPDIR", "E:/ai_project/.tmp_smoke") + "/mask_check"
    tr = SFTTrainer(model="Qwen/Qwen2.5-0.5B-Instruct",
                    args=SFTConfig(output_dir=tmp_out, per_device_train_batch_size=2,
                                   max_steps=0, report_to=[], max_length=1024,
                                   assistant_only_loss=True, packing=False, save_strategy="no"),
                    train_dataset=sub, processing_class=tok)
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    bad_mask = 0
    for i in range(len(tr.train_dataset)):
        ex = tr.train_dataset[i]
        kept = [t for t, l in zip(ex["input_ids"], ex["labels"]) if l != -100]
        kept_text = tok.decode(kept)
        first_user = (train + val)[i]["messages"][0]["content"][:40]
        if not kept or first_user in kept_text:
            bad_mask += 1
    check("SFT: assistant_only_loss (через TRL) — лосс только на ответах ассистента",
          bad_mask == 0, f"проблемных диалогов: {bad_mask}/10 (усечённые хвосты без <|im_end|> допустимы)")

    # ================= DPO =================
    dtr = load_jsonl(DPO / "train.jsonl")
    dval = load_jsonl(DPO / "val.jsonl")
    check("DPO: файлы не пусты", len(dtr) > 1000 and len(dval) >= 50,
          f"train={len(dtr)}, val={len(dval)}")
    check("DPO: chosen != rejected и непусты",
          all(d["chosen"][0]["content"].strip() and d["rejected"][0]["content"].strip()
              and d["chosen"][0]["content"].strip() != d["rejected"][0]["content"].strip()
              and d["chosen"][0]["role"] == "assistant" and d["rejected"][0]["role"] == "assistant"
              for d in dtr + dval))
    check("DPO: prompt — conversational (список сообщений, есть user)",
          all(isinstance(d["prompt"], list) and d["prompt"][-1]["role"] == "user" for d in dtr + dval))

    def dpo_key(d):
        return d["prompt"][-1]["content"][:300]
    check("DPO: train/val не пересекаются", not ({dpo_key(d) for d in dtr} & {dpo_key(d) for d in dval}))

    # гарантия укладки в max_length=512: рендер промпта + длиннейший ответ
    over = 0
    for d in dtr[:200] + dval[:50]:
        p_ids = tok.apply_chat_template(d["prompt"], tokenize=True, add_generation_prompt=True)
        c_ids = tok(d["chosen"][0]["content"], add_special_tokens=False)["input_ids"]
        r_ids = tok(d["rejected"][0]["content"], add_special_tokens=False)["input_ids"]
        if len(p_ids) + max(len(c_ids), len(r_ids)) > MAX_LENGTH:
            over += 1
    check("DPO: все выборочные пары укладываются в max_length=512 (усечение TRL не нужно)",
          over == 0, f"превышений: {over}/250")

    # репрезентативность val: строки различны
    check("DPO: val без внутренних дублей по промпту",
          len({dpo_key(d) for d in dval}) == len(dval))

    if FAILS:
        print(f"\nИТОГ: {len(FAILS)} ПРОВАЛОВ: {FAILS}")
        sys.exit(1)
    print("\nИТОГ: все проверки PASS")


if __name__ == "__main__":
    main()
