"""Тесты KV-cache для авторегрессионной генерации (stage: kv_cache).

Запуск:  python tests/test_kv_cache.py   (из каталога mini_llm_v2/)

Проверки:
  1. обычный forward без кеша (размерности, конечность);
  2. prefill + 1 инкрементальный шаг == полный forward (logits на одной позиции);
  3. 8 последовательных шагов с кешем == полные forward на каждом префиксе;
  4. multi-token шаг с past (общий путь маски (T, past+T));
  5. greedy: cached == baseline (в пределах окна);
  6. генерация через границу окна (total > max_seq_len): cached == baseline (путь сброса кеша);
  7. несколько генераций подряд с разными промптами: нет утечки состояния;
  8. KVCache.reset(): очистка и повторное использование;
  9. отсутствие NaN/Inf;
 10. все три конфигурации Small/Medium/Large на реальных checkpoint + форма GQA-кеша.
"""
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.model import KVCache, ModelConfig, TransformerLM  # noqa: E402

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
RESULTS = []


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


TINY = ModelConfig(vocab_size=256, d_model=128, n_layers=2, n_heads=4, n_kv_heads=2,
                   max_seq_len=64, ffn_mult=8.0 / 3.0, multiple_of=32, tie_embeddings=True)
torch.manual_seed(0)
TINY_MODEL = TransformerLM(TINY).to(DEVICE).eval()

T0 = 12  # длина префикса для инкрементальных тестов


@check("1. forward без кеша: размерности и конечность")
def _():
    x = torch.randint(0, TINY.vocab_size, (2, 9), device=DEVICE)
    logits, loss = TINY_MODEL(x, x)
    assert logits.shape == (2, 9, TINY.vocab_size)
    assert torch.isfinite(logits).all() and torch.isfinite(loss)


@check("2. prefill + 1 инкрементальный шаг == полный forward")
def _():
    x = torch.randint(0, TINY.vocab_size, (1, T0 + 1), device=DEVICE)
    with torch.no_grad():
        full_logits, _ = TINY_MODEL(x)
        _, _, present = TINY_MODEL(x[:, :T0], use_cache=True)
        k, v = present[0]
        assert k.shape[1] == TINY.n_kv_heads, f"кеш должен быть в форме n_kv_heads={TINY.n_kv_heads}, got {k.shape}"
        assert k.shape[2] == T0, "длина кеша после prefill неверна"
        inc_logits, _, _ = TINY_MODEL(x[:, T0:], past_kv=present, use_cache=True)
    d = (full_logits[:, -1] - inc_logits[:, -1]).abs().max().item()
    print(f"       max|full - cached| = {d:.2e}")
    assert d < 1e-4, f"logits разошлись: {d}"


@check("3. 8 последовательных шагов с кешем == полные forward на каждом префиксе")
def _():
    x = torch.randint(0, TINY.vocab_size, (1, T0 + 8), device=DEVICE)
    with torch.no_grad():
        _, _, present = TINY_MODEL(x[:, :T0], use_cache=True)
        for i in range(T0, T0 + 8):
            full_logits, _ = TINY_MODEL(x[:, :i + 1])
            inc_logits, _, present = TINY_MODEL(x[:, i:i + 1], past_kv=present, use_cache=True)
            d = (full_logits[:, -1] - inc_logits[:, -1]).abs().max().item()
            assert d < 1e-4, f"шаг {i}: расхождение {d}"
    print(f"       все 8 шагов совпали (atol 1e-4)")


@check("4. multi-token шаг с past (маска (T, past+T))")
def _():
    x = torch.randint(0, TINY.vocab_size, (1, T0 + 3), device=DEVICE)
    with torch.no_grad():
        _, _, present = TINY_MODEL(x[:, :T0], use_cache=True)
        chunk_logits, _, _ = TINY_MODEL(x[:, T0:], past_kv=present, use_cache=True)
        full_logits, _ = TINY_MODEL(x)
    d_last = (full_logits[:, -1] - chunk_logits[:, -1]).abs().max().item()
    d_mid = (full_logits[:, T0] - chunk_logits[:, 0]).abs().max().item()
    print(f"       max|последняя позиция| = {d_last:.2e}, max|первая новая| = {d_mid:.2e}")
    assert d_last < 1e-4 and d_mid < 1e-4


@check("5. greedy: cached == baseline в пределах окна")
def _():
    prompt = torch.randint(0, TINY.vocab_size, (1, 5), device=DEVICE)
    torch.manual_seed(1234)
    base = TINY_MODEL.generate(prompt, 40, temperature=0.0, use_cache=False)
    torch.manual_seed(1234)
    cach = TINY_MODEL.generate(prompt, 40, temperature=0.0, use_cache=True)
    assert torch.equal(base, cach), "greedy-последовательности разошлись"
    assert base.shape[1] == 45
    print("       40 токенов greedy идентичны в обоих режимах")


@check("6. генерация через границу окна (total > max_seq_len): путь сброса кеша")
def _():
    prompt = torch.randint(0, TINY.vocab_size, (1, 10), device=DEVICE)  # max_seq_len=64
    n_new = 120  # total = 130 > 64 -> кеш сбрасывается и перепрефиляется
    torch.manual_seed(1234)
    base = TINY_MODEL.generate(prompt, n_new, temperature=0.0, use_cache=False)
    torch.manual_seed(1234)
    cach = TINY_MODEL.generate(prompt, n_new, temperature=0.0, use_cache=True)
    assert base.shape == cach.shape and torch.equal(base, cach), \
        f"после пересечения окна последовательности разошлись (len {base.shape[1]} vs {cach.shape[1]})"
    assert torch.isfinite(base.float()).all()
    print(f"       120 токенов через 2 сброса кеша: идентичны baseline")


@check("7. несколько генераций подряд с разными промптами (нет утечки состояния)")
def _():
    p1 = torch.tensor([[1, 5, 9, 20, 3]], device=DEVICE)
    p2 = torch.tensor([[1, 33, 7, 44, 11]], device=DEVICE)
    torch.manual_seed(0)
    c1 = TINY_MODEL.generate(p1, 30, temperature=0.0, use_cache=True)
    torch.manual_seed(0)
    c2 = TINY_MODEL.generate(p2, 30, temperature=0.0, use_cache=True)
    torch.manual_seed(0)
    b1 = TINY_MODEL.generate(p1, 30, temperature=0.0, use_cache=False)
    torch.manual_seed(0)
    b2 = TINY_MODEL.generate(p2, 30, temperature=0.0, use_cache=False)
    assert torch.equal(c1, b1), "генерация 1 (cached) != baseline той же генерации"
    assert torch.equal(c2, b2), "генерация 2 (после 1-й) != baseline — утечка состояния кеша"
    print("       cached(P1)==baseline(P1), cached(P2 после P1)==baseline(P2)")


@check("8. KVCache.reset(): очистка и повторное использование")
def _():
    x = torch.randint(0, TINY.vocab_size, (1, 8), device=DEVICE)
    with torch.no_grad():
        cache = KVCache(TINY.n_layers)
        assert cache.length == 0
        _, _, present = TINY_MODEL(x, use_cache=True)
        cache.update(present)
        assert cache.length == 8
        cache.reset()
        assert cache.length == 0
        # повторное использование после очистки: тот же ввод -> те же logits
        fresh_logits, _, fresh_present = TINY_MODEL(x, use_cache=True)
        reuse_logits, _, reuse_present = TINY_MODEL(x, past_kv=cache.layers, use_cache=True)
        cache.update(reuse_present)
        assert cache.length == 8
        d = (fresh_logits - reuse_logits).abs().max().item()
    print(f"       после reset: length=0; повторный prefill: max diff = {d:.2e}")
    assert d < 1e-6
    for (fk, fv), (rk, rv) in zip(fresh_present, cache.layers):
        assert torch.equal(fk, rk) and torch.equal(fv, rv), "кеш после reset != свежему"


@check("9. отсутствие NaN/Inf в кешированных логитах и сэмплах")
def _():
    x = torch.randint(0, TINY.vocab_size, (1, 6), device=DEVICE)
    with torch.no_grad():
        logits, _, present = TINY_MODEL(x, use_cache=True)
        inc, _, _ = TINY_MODEL(x[:, :1], past_kv=present, use_cache=True)
    for t in (logits, inc):
        assert torch.isfinite(t).all(), "NaN/Inf в кешированных логитах"
    for k, v in present:
        assert torch.isfinite(k).all() and torch.isfinite(v).all(), "NaN/Inf в самом кеше"
    print("       logits, кеш, инкремент — всё конечно")


@check("10. все три конфигурации Small/Medium/Large на реальных checkpoint")
def _():
    for name in ("small", "medium", "large"):
        ck_path = ROOT / f"checkpoints/scaling_{name}/checkpoint_best.pt"
        ck = torch.load(ck_path, map_location="cpu", weights_only=True)
        cfg = ModelConfig(**ck["model_config"])
        model = TransformerLM(cfg).to(DEVICE).eval()
        model.load_state_dict(ck["model"])
        x = torch.randint(0, cfg.vocab_size, (1, 20), device=DEVICE)
        with torch.no_grad():
            full_logits, _ = model(x)
            _, _, present = model(x[:, :16], use_cache=True)
            k, v = present[0]
            assert k.shape == (1, cfg.n_kv_heads, 16, cfg.d_model // cfg.n_heads), \
                f"{name}: форма кеша {tuple(k.shape)} не соответствует GQA"
            step_logits, _, _ = model(x[:, 16:], past_kv=present, use_cache=True)
            d = (full_logits[:, -1] - step_logits[:, -1]).abs().max().item()
            gen = model.generate(x[:, :8], 30, temperature=0.0, use_cache=True)
            assert gen.shape[1] == 38 and torch.isfinite(gen.float()).all()
            assert (gen >= 0).all() and (gen < cfg.vocab_size).all()
        print(f"       {name}: params {model.num_params(False):,}, "
              f"kv_heads={cfg.n_kv_heads}, max|full-cached| = {d:.2e}, генерация OK")
        assert d < 1e-4, f"{name}: расхождение {d}"
        del model
        torch.cuda.empty_cache()


print("=" * 70)
n_pass = sum(1 for _, st, _ in RESULTS if st == "PASS")
for name, st, err in RESULTS:
    print(f"  [{st}] {name}")
    if err:
        print(f"         -> {err}")
print(f"итого: {n_pass}/{len(RESULTS)} PASS, device={DEVICE}")
sys.exit(0 if n_pass == len(RESULTS) else 1)
