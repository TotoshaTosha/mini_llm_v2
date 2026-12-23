"""Проверки всей контура mini_llm_v2 в одном прогоне.

Запуск:  python tests/test_pipeline.py   (из каталога mini_llm_v2/)
Предусловие: prepare_corpus.py и train_tokenizer.py уже выполнены
(иначе проверки токенизатора/данных вернут FAIL с пояснением).

Порядок проверок:
  1. окружение (CUDA, VRAM)
  2. токенизатор: round-trip, спец-токены, UNK/byte-fallback
  3. forward pass + размерности logits
  4. causal mask ( будущее не влияет на прошлое )
  5. backward pass + отсутствие NaN/Inf в loss и градиентах
  6. dataset: targets = вход, сдвинутый на 1 (next-token)
  7. обучения на реальных данных: loss конечен и падает
  8. checkpoint: save -> load (weights_only=True) -> идентичные logits + resume
  9. генерация после загрузки checkpoint: greedy/sampling
"""
import math
import sys
import tempfile
import traceback
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import PackedTokenDataset  # noqa: E402
from src.model import ModelConfig, TransformerLM  # noqa: E402
from src.tokenizer import load_tokenizer  # noqa: E402

RESULTS = []
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def check(name):
    def deco(fn):
        try:
            fn()
            RESULTS.append((name, "PASS", ""))
            print(f"[PASS] {name}")
        except Exception as e:
            RESULTS.append((name, "FAIL", f"{type(e).__name__}: {e}"))
            print(f"[FAIL] {name}: {type(e).__name__}: {e}")
    return deco


def require_artifacts():
    tok_dir = ROOT / "data/processed/tokenizer"
    val_ids = ROOT / "data/processed/val_ids.npy"
    if not (tok_dir / "tokenizer.json").exists() or not val_ids.exists():
        raise RuntimeError(
            "требуется запустить prepare_corpus.py и train_tokenizer.py до теста"
        )


print("=" * 70)
print("PROBE 1: окружение")
if DEVICE.type == "cuda":
    free, total = torch.cuda.mem_get_info(0)
    print(f"CUDA: да, {torch.cuda.get_device_name(0)}")
    print(f"VRAM: свободно {free / 2**30:.2f} GiB / всего {total / 2**30:.2f} GiB")
else:
    print("CUDA: нет (проверки пойдут на CPU)")


@check("2. токенизатор: round-trip + спец-токены")
def _():
    require_artifacts()
    tok, cfg = load_tokenizer(ROOT / "data/processed/tokenizer")
    for t, id_ in (("<PAD>", 0), ("<BOS>", 1), ("<EOS>", 2), ("<UNK>", 3)):
        assert tok.token_to_id(t) == id_, f"{t} имеет id {tok.token_to_id(t)}, ожидалось {id_}"
    with open(ROOT / "data/processed/val.txt", encoding="utf-8") as f:
        lines = [ln.strip() for ln in f if ln.strip()]
    rng = np.random.default_rng(7)
    sample = [lines[i] for i in rng.choice(len(lines), 40, replace=False)]
    bad = [s for s in sample if tok.decode(tok.encode(s).ids, skip_special_tokens=False) != s]
    assert not bad, f"round-trip сломался на {len(bad)}/40: {bad[0][:60]!r}"
    print(f"       round-trip: 40/40 историй точно восстановлены, vocab={tok.get_vocab_size()}")


@check("3. токенизатор: незнакомые символы (byte-fallback, UNK не нужен)")
def _():
    require_artifacts()
    tok, _ = load_tokenizer(ROOT / "data/processed/tokenizer")
    unk_id = tok.token_to_id("<UNK>")
    for text in ["🚀✨🎉", "中文测试内容", "Ω≈ç√∫˜µ≤≥÷", "Привет, мир!"]:
        ids = tok.encode(text).ids
        assert unk_id not in ids, f"UNK встречается для {text!r} (ByteLevel должен давать byte-fallback)"
        assert tok.decode(ids, skip_special_tokens=False) == text
    print("       эмодзи/кириллица/китайские символы кодируются без UNK, round-trip точен")


TINY_CONFIG = ModelConfig(
    vocab_size=256, d_model=128, n_layers=2, n_heads=4, n_kv_heads=2,
    max_seq_len=64, ffn_mult=8.0 / 3.0, multiple_of=32, tie_embeddings=True,
)


@check("4. forward pass + размерности logits")
def _():
    model = TransformerLM(TINY_CONFIG).to(DEVICE).eval()
    n = model.num_params(non_embedding=False)
    assert n > 0, "параметры не посчитаны"
    B, T = 4, 16
    x = torch.randint(0, TINY_CONFIG.vocab_size, (B, T), device=DEVICE)
    logits, _ = model(x)
    assert logits.shape == (B, T, TINY_CONFIG.vocab_size), f"logits {tuple(logits.shape)}"
    logits16, _ = model(x[:, :8])
    assert logits16.shape == (B, 8, TINY_CONFIG.vocab_size)
    if TINY_CONFIG.tie_embeddings:
        assert model.lm_head.weight is model.token_embedding.weight, "weight tying не подключён"
    print(f"       logits (B, T, V) корректны; параметров: {n:,}")


@check("5. causal mask: будущее не влияет на прошлое")
def _():
    model = TransformerLM(TINY_CONFIG).to(DEVICE).eval()
    x = torch.randint(0, TINY_CONFIG.vocab_size, (1, 16), device=DEVICE)
    with torch.no_grad():
        base, _ = model(x)
        x2 = x.clone()
        x2[0, 10] = (x2[0, 10] + 1) % TINY_CONFIG.vocab_size
        alt, _ = model(x2)
    assert torch.allclose(base[0, :10], alt[0, :10], atol=1e-5), "позиция в 0..9 изменилась — causal mask сломан"
    assert not torch.allclose(base[0, 10:], alt[0, 10:]), "изменение не повлияло на позиции >= 10 — что-то не так"
    print("       токены после позиции 10 не меняют logits на позициях 0..9")


@check("6. backward pass + нет NaN/Inf в loss и градиентах")
def _():
    model = TransformerLM(TINY_CONFIG).to(DEVICE).train()
    x = torch.randint(0, TINY_CONFIG.vocab_size, (2, 16), device=DEVICE)
    logits, loss = model(x, x)
    assert torch.isfinite(loss), f"loss не конечен: {loss}"
    loss.backward()
    missing, bad = [], 0
    for name, p in model.named_parameters():
        if p.grad is None:
            missing.append(name)
        elif not torch.isfinite(p.grad).all():
            bad += 1
    assert not missing, f"нет градиента у: {missing[:5]}"
    assert bad == 0, f"градиент не конечен у {bad} параметров"
    model.zero_grad(set_to_none=True)
    print("       loss и все градиенты конечны; градиенты есть у всех параметров")


@check("7. dataset: targets = вход, сдвинутый на 1")
def _():
    require_artifacts()
    ids = np.arange(2000, dtype=np.uint16) % 200
    ds = PackedTokenDataset.__new__(PackedTokenDataset)
    ds.ids, ds.seq_len = ids, 32
    ds.n_windows = (len(ids) - 1) // 32
    x, y = ds[0]
    assert torch.equal(x[1:], y[:-1]), "targets не являются сдвигом входа на 1"
    assert x[0].item() == ids[0] and y[-1].item() == ids[32], "окно не начинается с позиции 0*seq_len"
    ds2 = PackedTokenDataset.__new__(PackedTokenDataset)
    ds2.ids, ds2.seq_len = ids, 32
    ds2.n_windows = (len(ids) - 1) // 32
    x1, _ = ds[0]
    x2, _ = ds2[1]
    assert x1[-1].item() == x2[0].item() - 1, "окна не непрерывны"
    print("       x[1:] == y[:-1]; соседние окна стыкуются без пропусков")


@check("8. обучения на реальных данных: loss конечен и падает")
def _():
    require_artifacts()
    tok, _ = load_tokenizer(ROOT / "data/processed/tokenizer")
    vocab = tok.get_vocab_size()
    real_cfg = ModelConfig(vocab_size=vocab, d_model=128, n_layers=2, n_heads=4, n_kv_heads=2,
                           max_seq_len=64, ffn_mult=8.0 / 3.0, multiple_of=32)
    model = TransformerLM(real_cfg).to(DEVICE).train()
    val_ids = np.load(ROOT / "data/processed/val_ids.npy")[:20_000]
    ds = PackedTokenDataset.__new__(PackedTokenDataset)
    ds.ids, ds.seq_len, ds.n_windows = val_ids, 64, (len(val_ids) - 1) // 64
    loader = torch.utils.data.DataLoader(ds, batch_size=8, shuffle=True)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    torch.manual_seed(0)
    losses = []
    for _ in range(40):
        x, y = next(iter(loader))
        x, y = x.to(DEVICE), y.to(DEVICE)
        _, loss = model(x, y)
        assert torch.isfinite(loss), f"loss NaN/Inf на шаге {len(losses)}"
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        losses.append(loss.item())
    head, tail = sum(losses[:5]) / 5, sum(losses[-5:]) / 5
    print(f"       loss: {head:.3f} -> {tail:.3f}")
    assert tail < head - 0.1, f"loss не падает: {head:.3f} -> {tail:.3f}"


TMP = Path(tempfile.mkdtemp(prefix="mini_llm_v2_smoke_"))
TRAINED_MODEL = None


@check("9. checkpoint: save -> load -> одинаковые logits + resume шага")
def _():
    require_artifacts()
    global TRAINED_MODEL
    # модель с реальным vocab токенизатора — чтобы в проверке 10 промпт из
    # настоящего токенизатора не выходил за пределы словаря
    tok, _ = load_tokenizer(ROOT / "data/processed/tokenizer")
    ck_cfg = ModelConfig(vocab_size=tok.get_vocab_size(), d_model=128, n_layers=2,
                         n_heads=4, n_kv_heads=2, max_seq_len=64,
                         ffn_mult=8.0 / 3.0, multiple_of=32, tie_embeddings=True)
    TRAINED_MODEL = TransformerLM(ck_cfg).to(DEVICE).eval()
    ckpt_path = TMP / "checkpoint.pt"
    torch.save(
        {
            "model": TRAINED_MODEL.state_dict(),
            "optimizer": torch.optim.AdamW(TRAINED_MODEL.parameters(), lr=1e-4).state_dict(),
            "scheduler": {},
            "step": 42,
            "best_val_loss": 1.5,
            "model_config": ck_cfg.__dict__,
            "train_config": {"training": {}},
            "tokenizer_dir": str(ROOT / "data/processed/tokenizer"),
            "rng": {"torch": torch.get_rng_state()},
        },
        ckpt_path,
    )
    # загрузка ведётся weights_only=True, как в train.py / generate.py
    ck = torch.load(ckpt_path, map_location=DEVICE, weights_only=True)
    fresh = TransformerLM(ModelConfig(**ck["model_config"])).to(DEVICE).eval()
    fresh.load_state_dict(ck["model"])
    assert ck["step"] == 42, "шаг checkpoint не сохраняется"
    x = torch.randint(0, ck_cfg.vocab_size, (2, 16), device=DEVICE)
    with torch.no_grad():
        a, _ = TRAINED_MODEL(x)
        b, _ = fresh(x)
    assert torch.allclose(a, b, atol=1e-5), "logits после загрузки checkpoint отличаются"
    opt2 = torch.optim.AdamW(fresh.parameters(), lr=1e-4)
    opt2.load_state_dict(ck["optimizer"])
    fresh.train()
    _, loss = fresh(x, x)
    opt2.zero_grad(set_to_none=True)
    loss.backward()
    opt2.step()
    assert torch.isfinite(loss), "loss после resume не конечен"
    print(f"       checkpoint обходится weights_only=True; logits повторяются; step=42; шаг продолжается")


@check("10. генерация из загруженного checkpoint (greedy/sampling)")
def _():
    require_artifacts()
    tok, _ = load_tokenizer(ROOT / "data/processed/tokenizer")
    ck = torch.load(TMP / "checkpoint.pt", map_location=DEVICE, weights_only=True)
    model = TransformerLM(ModelConfig(**ck["model_config"])).to(DEVICE).eval()
    model.load_state_dict(ck["model"])
    specials = {t: tok.token_to_id(t) for t in ("<PAD>", "<BOS>", "<EOS>", "<UNK>")}
    ids = [specials["<BOS>"]] + tok.encode("Once upon a time").ids
    x = torch.tensor([ids], dtype=torch.long, device=DEVICE)
    g1 = model.generate(x, 24, temperature=0.0, eos_id=specials["<EOS>"])
    g2 = model.generate(x, 24, temperature=0.0, eos_id=specials["<EOS>"])
    assert torch.equal(g1, g2), "greedy-генерация не детерминирована"
    assert g1.shape[1] > 0
    s = model.generate(x, 24, temperature=0.9, top_k=40, eos_id=specials["<EOS>"])
    text = tok.decode(s[0].tolist(), skip_special_tokens=True)
    assert isinstance(text, str) and len(text) > 0
    assert tok.decode(g1[0].tolist(), skip_special_tokens=True) == tok.decode(g2[0].tolist(), skip_special_tokens=True)
    print(f"       greedy повторяемый; sampling T=0.9, top-k=40 работает; decode корректен")


print("=" * 70)
print("ИТОГ ТЕСТОВ:")
n_pass = sum(1 for _, st, _ in RESULTS if st == "PASS")
for name, st, err in RESULTS:
    print(f"  [{st}] {name}")
    if err:
        print(f"         -> {err}")
print(f"итого: {n_pass}/{len(RESULTS)} PASS, каталог теста: {TMP}")
sys.exit(0 if n_pass == len(RESULTS) else 1)
