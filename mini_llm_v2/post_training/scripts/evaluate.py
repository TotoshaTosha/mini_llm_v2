"""Оценка post-training состояний (instruct / sft / dpo) на фиксированных промптах.

Каждое состояние: одинаковые промпты, одинаковые параметры генерации (greedy
temperature=0 основной; + 1 сэмпл temp=0.7/top_p=0.9/seed=1234), все ответы
сохраняются в jsonl. Метрики:
  - format compliance (регэксп-проверки категории format_* по id);
  - повторяемость: доля повторяющихся 4-грамм;
  - длина ответа.

Проверки формата (по 1 на id fmtNN) описаны в FORMAT_CHECKS ниже. Отказ от
выдумывания (missing_info) оценивается субъективно по сохранённым ответам —
скрипт фиксирует ответы, а не «правильность».

Состояния:
  instruct: Qwen/Qwen2.5-0.5B-Instruct (из HF-кэша)
  sft:      merged-SFT (post_training/checkpoints/sft_merged)
  dpo:      merged-SFT + DPO-адаптер (post_training/runs/dpo_full/adapter)

Запуск (venv, из mini_llm_v2/):
    post_training/.venv/Scripts/python post_training/scripts/evaluate.py \
        --states instruct sft dpo
"""
import argparse
import json
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path

os.environ["HF_HOME"] = r"E:/ai_project/.hf_cache"
os.environ["USE_HUB_KERNELS"] = "0"

import torch  # noqa: E402
from peft import PeftModel  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
PROMPTS = ROOT / "post_training" / "configs" / "eval_prompts.json"
OUT = ROOT / "post_training" / "logs" / "eval"
BASE = "Qwen/Qwen2.5-0.5B-Instruct"
SFT_MERGED = ROOT / "post_training" / "checkpoints" / "sft_merged"
DPO_ADAPTER = ROOT / "post_training" / "runs" / "dpo_full" / "adapter"
SEED = 1234

# регэксп-проверки формата: id -> (описание, callable(ответ)->bool)
FORMAT_CHECKS = {
    "fmt01": ("ровно 3 пункта", lambda t: len(re.findall(r"^\s*\d+[.)]", t, re.M)) == 3),
    "fmt02": ("ровно 2 строки-ответа", lambda t: len([l for l in t.strip().splitlines() if l.strip()]) == 2),
    "fmt03": ("ровно 5 слов через запятую",
              lambda t: len([w for w in t.strip().split(",") if w.strip()]) == 5),
    "fmt04": ("ровно 4 буллета", lambda t: len(re.findall(r"^\s*[-*•]\s+\S", t, re.M)) == 4),
    "fmt05": ("одно предложение", lambda t: len(re.findall(r"[.!?]+(\s|$)", t.strip())) == 1),
    "fmt06": ("одно предложение", lambda t: len(re.findall(r"[.!?]+(\s|$)", t.strip())) == 1),
    "fmt07": ("валидный JSON с answer",
              lambda t: _json_ok(t, lambda v: isinstance(v, str))),
    "fmt08": ("валидный JSON с answer-числом",
              lambda t: _json_ok(t, lambda v: isinstance(v, (int, float)))),
    "fmt09": ("начинается с Indeed", lambda t: t.strip().lower().startswith("indeed")),
    "fmt10": ("начинается с No", lambda t: t.strip().lower().startswith("no")),
}


def _json_ok(text, value_check):
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return False
    try:
        v = json.loads(m.group(0)).get("answer")
        return value_check(v)
    except Exception:
        return False


def repetition_ratio(text, n=4):
    """Доля повторяющихся n-грамм (токены по словам, lowercase)."""
    words = re.findall(r"\w+", text.lower())
    if len(words) < n + 1:
        return 0.0
    grams = [tuple(words[i:i + n]) for i in range(len(words) - n + 1)]
    c = Counter(grams)
    repeated = sum(v - 1 for v in c.values() if v > 1)
    return repeated / len(grams)


def load_state(state):
    """Возвращает (tokenizer, model) для указанного состояния."""
    if state == "instruct":
        tok = AutoTokenizer.from_pretrained(BASE)
        model = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.float16).to("cuda")
    elif state == "sft":
        tok = AutoTokenizer.from_pretrained(SFT_MERGED)
        model = AutoModelForCausalLM.from_pretrained(SFT_MERGED, dtype=torch.float16).to("cuda")
    elif state == "dpo":
        tok = AutoTokenizer.from_pretrained(SFT_MERGED)
        model = AutoModelForCausalLM.from_pretrained(SFT_MERGED, dtype=torch.float16).to("cuda")
        model = PeftModel.from_pretrained(model, DPO_ADAPTER)
        model = model.merge_and_unload()  # инференс без PeftModel-обёртки
    else:
        raise ValueError(state)
    model.eval()
    return tok, model


def generate_answers(tok, model, prompts, gen_seed):
    """greedy (temperature=0) + один сэмпл (temp 0.7, top_p 0.9)."""
    results = []
    gen = torch.Generator(device="cuda"); gen.manual_seed(gen_seed)
    for p in prompts:
        msgs = [{"role": "user", "content": p["prompt"]}]
        ids = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True,
                                      return_dict=True)["input_ids"]
        x = torch.tensor([ids], device="cuda")
        rec = {"id": p["id"], "category": p["category"], "prompt": p["prompt"]}
        t0 = time.perf_counter()
        with torch.no_grad():
            out_g = model.generate(x, max_new_tokens=128, do_sample=False)
            torch.manual_seed(gen_seed)  # воспроизводимость сэмпла
            out_s = model.generate(x, max_new_tokens=128, do_sample=True,
                                   temperature=0.7, top_p=0.9)
        rec["greedy"] = tok.decode(out_g[0][x.shape[1]:], skip_special_tokens=True)
        rec["sampled"] = tok.decode(out_s[0][x.shape[1]:], skip_special_tokens=True)
        rec["gen_ms"] = round((time.perf_counter() - t0) * 1000)
        results.append(rec)
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--states", nargs="+", default=["instruct", "sft", "dpo"],
                    choices=["instruct", "sft", "dpo"])
    args = ap.parse_args()
    prompts = json.loads(PROMPTS.read_text(encoding="utf-8"))
    OUT.mkdir(parents=True, exist_ok=True)

    metrics = {}
    for state in args.states:
        print(f"=== {state} ===", flush=True)
        tok, model = load_state(state)
        answers = generate_answers(tok, model, prompts, SEED)
        out_file = OUT / f"generations_{state}.jsonl"
        with open(out_file, "w", encoding="utf-8") as f:
            for r in answers:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

        # метрики
        fmt_results = {}
        for r in answers:
            if r["id"] in FORMAT_CHECKS:
                desc, fn = FORMAT_CHECKS[r["id"]]
                fmt_results[r["id"]] = bool(fn(r["greedy"]))
        fmt_pass = sum(fmt_results.values()) / max(len(fmt_results), 1)
        rep = sum(repetition_ratio(r["greedy"]) for r in answers) / len(answers)
        lens = [len(r["greedy"].split()) for r in answers]
        metrics[state] = {
            "format_compliance": round(fmt_pass, 3),
            "format_details": fmt_results,
            "repetition_4gram": round(rep, 4),
            "mean_words": round(sum(lens) / len(lens), 1),
            "generations_file": str(out_file),
        }
        print(json.dumps(metrics[state], ensure_ascii=False, indent=1), flush=True)
        del model
        torch.cuda.empty_cache()

    (OUT / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2),
                                      encoding="utf-8")
    print(f"сохранено: {OUT/'metrics.json'}")


if __name__ == "__main__":
    main()
