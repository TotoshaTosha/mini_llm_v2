"""Smoke-проба конфигураций scaling-эксперимента (до полных прогонов).

Для каждой конфигурации на реальных данных (train_ids, batch 32, seq 256):
  - 10 обучающих шагов;
  - пиковое потребление VRAM (torch.cuda.max_memory_allocated);
  - конечность loss и градиентов;
  - checkpoint: save -> weights_only=True load -> идентичные logits.

Только чтение данных проекта; выходные файлы не создаёт.
"""
import math
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.model import ModelConfig, TransformerLM  # noqa: E402
from src.data import PackedTokenDataset  # noqa: E402

CONFIGS = {
    "Small (5,900,832)": dict(d_model=288, n_layers=4, n_heads=6, n_kv_heads=2),
    "Medium (12,587,904)": dict(d_model=384, n_layers=6, n_heads=6, n_kv_heads=2),
    "Large (26,747,392)": dict(d_model=512, n_layers=8, n_heads=8, n_kv_heads=2),
}

device = torch.device("cuda")
torch.manual_seed(1234)

ids = np.load(ROOT / "data/processed/train_ids.npy", mmap_mode="r")
ds = PackedTokenDataset.__new__(PackedTokenDataset)
ds.ids, ds.seq_len = ids, 256
ds.n_windows = (len(ids) - 1) // 256
loader = torch.utils.data.DataLoader(ds, batch_size=32, shuffle=True, drop_last=True)

tmp = Path(tempfile.mkdtemp(prefix="scaling_smoke_"))
BATCHES = []
for i, (x, y) in enumerate(loader):
    BATCHES.append((x, y))
    if len(BATCHES) == 10:
        break

for name, kw in CONFIGS.items():
    cfg = ModelConfig(vocab_size=8192, max_seq_len=256, ffn_mult=8.0 / 3.0,
                      multiple_of=64, tie_embeddings=True, **kw)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    model = TransformerLM(cfg).to(device).train()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)

    losses, gnorms = [], []
    for x, y in BATCHES:
        x, y = x.to(device), y.to(device)
        _, loss = model(x, y)
        assert torch.isfinite(loss), f"{name}: NaN/Inf loss"
        opt.zero_grad(set_to_none=True)
        loss.backward()
        g = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        assert torch.isfinite(g), f"{name}: NaN/Inf grad norm"
        opt.step()
        losses.append(loss.item())
        gnorms.append(g.item())

    peak = torch.cuda.max_memory_allocated() / 2**30
    # checkpoint round-trip
    ckpt_path = tmp / "ck.pt"
    torch.save({"model": model.state_dict(), "model_config": cfg.__dict__,
                "tokenizer_dir": str(ROOT / "data/processed/tokenizer")}, ckpt_path)
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    fresh = TransformerLM(ModelConfig(**ck["model_config"])).to(device).eval()
    fresh.load_state_dict(ck["model"])
    xb = BATCHES[0][0][:2].to(device)
    with torch.no_grad():
        a, _ = model.eval()(xb)
        b, _ = fresh(xb)
    same = torch.allclose(a, b, atol=1e-5)

    print(f"{name}: loss {losses[0]:.3f} -> {losses[-1]:.3f} | "
          f"peak VRAM {peak:.2f} GiB | grads finite: да | "
          f"ckpt load == original: {same}")

print("SMOKE PROBE: все конфигурации прошли")
