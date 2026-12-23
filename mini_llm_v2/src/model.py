"""Decoder-only трансформер с нуля на PyTorch: RMSNorm, RoPE, GQA, SwiGLU.

Собственная реализация (не nn.Transformer и не внешние библиотеки).
Референс архитектуры — LLaMA (Touvron et al., 2023).
"""
import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml


@dataclass
class ModelConfig:
    vocab_size: int = 8192
    d_model: int = 384
    n_layers: int = 6
    n_heads: int = 6
    n_kv_heads: int = 2
    max_seq_len: int = 256
    ffn_mult: float = 2.6666666666666665
    multiple_of: int = 64
    dropout: float = 0.0
    tie_embeddings: bool = True

    @classmethod
    def from_file(cls, path):
        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
        valid = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**valid)


def multiple_of_ceil(n: int, multiple_of: int) -> int:
    """Округление вверх до кратности multiple_of (как в LLaMA)."""
    return ((n + multiple_of - 1) // multiple_of) * multiple_of


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization (Zhang & Sennrich, 2019).

    y = x / sqrt(mean(x^2) + eps) * weight — без вычитания среднего.
    """

    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        # x: (B, T, C); вычисление в float32 для численной стабильности (как в LLaMA)
        dtype = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return self.weight * x.to(dtype)


def precompute_rope_cos_sin(head_dim, max_seq_len, base=10000.0):
    """Таблицы cos/sin для RoPE (Su et al., 2021), форма (max_seq_len, head_dim).

    Каждая пара половин вектора поворачивается на частоту base^(-2i/head_dim).
    """
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    t = torch.arange(max_seq_len, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)            # (T, head_dim//2)
    emb = torch.cat((freqs, freqs), dim=-1)     # (T, head_dim) — дубль для второй половины
    return emb.cos(), emb.sin()


def apply_rope(x, cos, sin):
    """Поворот «half-rotate» вариант из GPT-NeoX/Llama.

    x: (B, n_heads, T, head_dim); cos/sin: (max_seq_len, head_dim),
    вторая половина таблицы — дубль первой, поэтому для каждой пары
    координат (i, i + head_dim//2) частота одна и та же.
    """
    T = x.shape[2]
    half = x.shape[-1] // 2
    cos = cos[:T, :half].view(1, 1, T, half)
    sin = sin[:T, :half].view(1, 1, T, half)
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)


class KVCache:
    """KV-кеш по слоям для инкрементальной генерации.

    layers[i] = (k, v); k/v: (B, n_kv_heads, T_cached, head_dim).
    Кешируются К/V ДО repeat_interleave (форма GQA с n_kv_heads) и ПОСЛЕ RoPE
    (позиции «запечены» в ключи на своих абсолютных позициях).
    """

    def __init__(self, n_layers):
        self.n_layers = n_layers
        self.layers = [None] * n_layers  # каждый элемент — (k, v) или None

    @property
    def length(self):
        """Число закешированных позиций (одинаково по слоям)."""
        for item in self.layers:
            if item is not None:
                return item[0].shape[2]
        return 0

    def update(self, present):
        """Сохранить результат последнего прохода (список пар по слоям)."""
        self.layers = list(present)

    def reset(self):
        """Полная очистка — кеш готов для новой последовательности без утечки состояния."""
        self.layers = [None] * self.n_layers


class Attention(nn.Module):
    """Causal self-attention с GQA (Ainslie et al., 2023).

    n_heads query-голов делят n_kv_heads KV-голов (n_heads % n_kv_heads == 0).
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        assert cfg.n_heads % cfg.n_kv_heads == 0, "n_heads должно делиться на n_kv_heads"
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        self.n_rep = cfg.n_heads // cfg.n_kv_heads

        self.wq = nn.Linear(cfg.d_model, cfg.n_heads * self.head_dim, bias=False)
        self.wk = nn.Linear(cfg.d_model, cfg.n_kv_heads * self.head_dim, bias=False)
        self.wv = nn.Linear(cfg.d_model, cfg.n_kv_heads * self.head_dim, bias=False)
        self.wo = nn.Linear(cfg.n_heads * self.head_dim, cfg.d_model, bias=False)
        self.attn_dropout = cfg.dropout
        self.resid_dropout = nn.Dropout(cfg.dropout)

    def forward(self, x, cos, sin, attn_mask, past_kv=None, use_cache=False):
        """attn_mask: bool (T, T+past_len) или None; past_kv: (k, v) или None.

        Кеш хранится в форме n_kv_heads (до repeat_interleave) и уже с RoPE.
        Возвращает (y, present): present — (k, v) с текущим проходом,
        конкатенированные с прошлыми (при use_cache=True), иначе None.
        """
        B, T, C = x.shape
        q = self.wq(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)      # (B, Hq, T, hd)
        k = self.wk(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)   # (B, Hkv, T, hd)
        v = self.wv(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)

        # RoPE применяется ТОЛЬКО к новым q/k (кеш уже с RoPE на своих позициях)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        if past_kv is not None:
            k_past, v_past = past_kv
            k = torch.cat([k_past, k], dim=2)   # конкатенация по оси позиций
            v = torch.cat([v_past, v], dim=2)

        present = (k, v) if use_cache else None

        # GQA: каждая KV-голова обслуживает n_rep query-голов (повтор после конкатенации)
        if self.n_rep > 1:
            k = k.repeat_interleave(self.n_rep, dim=1)   # (B, Hq, T_past+T, hd)
            v = v.repeat_interleave(self.n_rep, dim=1)

        y = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=attn_mask,       # bool (T, T+past_len): True = разрешено смотреть
            dropout_p=self.attn_dropout if self.training else 0.0,
        )
        y = y.transpose(1, 2).reshape(B, T, -1)
        return self.resid_dropout(self.wo(y)), present


class SwiGLU(nn.Module):
    """SwiGLU FFN (Shazeer, 2020): W2 * ( SiLU(W1 x) * W3 x ), hidden ≈ 8/3*d_model."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        hidden = multiple_of_ceil(int(cfg.ffn_mult * cfg.d_model), cfg.multiple_of)
        self.w1 = nn.Linear(cfg.d_model, hidden, bias=False)
        self.w3 = nn.Linear(cfg.d_model, hidden, bias=False)
        self.w2 = nn.Linear(hidden, cfg.d_model, bias=False)

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class Block(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.attn_norm = RMSNorm(cfg.d_model)
        self.attn = Attention(cfg)
        self.ffn_norm = RMSNorm(cfg.d_model)
        self.ffn = SwiGLU(cfg)

    def forward(self, x, cos, sin, attn_mask, past_kv=None, use_cache=False):
        a, present = self.attn(self.attn_norm(x), cos, sin, attn_mask, past_kv, use_cache)
        x = x + a
        x = x + self.ffn(self.ffn_norm(x))
        return x, present


def _sample_token(logits, temperature, top_k):
    """logits: (B, V) -> next ids (B, 1). temperature<=1e-6 -> greedy."""
    if temperature <= 1e-6:
        return torch.argmax(logits, dim=-1, keepdim=True)
    logits = logits / temperature
    if top_k is not None:
        v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
        logits[logits < v[:, [-1]]] = float("-inf")
    probs = F.softmax(logits, dim=-1)
    return torch.multinomial(probs, num_samples=1)


class TransformerLM(nn.Module):
    """Decoder-only LM: TokenEmbedding -> N x Block -> RMSNorm -> LM head (pre-norm, residual)."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.token_embedding = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layers)])
        self.norm_f = RMSNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        if cfg.tie_embeddings:
            self.lm_head.weight = self.token_embedding.weight  # общий вес (weight tying)

        head_dim = cfg.d_model // cfg.n_heads
        cos, sin = precompute_rope_cos_sin(head_dim, cfg.max_seq_len)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        causal = torch.tril(torch.ones(cfg.max_seq_len, cfg.max_seq_len, dtype=torch.bool))
        self.register_buffer("causal_mask", causal, persistent=False)

        self.apply(self._init_weights)
        # Инициализация выходных проекций остаточных ветвей (GPT-2, sec 2.3): std / sqrt(2*n_layers)
        for name, p in self.named_parameters():
            if name.endswith(("wo.weight", "w2.weight")):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * cfg.n_layers))

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None, past_kv=None, use_cache=False):
        """idx: (B, T) int64; targets: (B, T) — токены, сдвинутые на 1 вперёд.

        past_kv: список пар (k, v) по слоям (или None); k/v: (B, n_kv_heads, T_past, hd),
        ключи уже с RoPE на абсолютных позициях 0..T_past-1.
        use_cache=False -> (logits, loss)  [совместимо со всеми прежними вызовами]
        use_cache=True  -> (logits, loss, present), present — past_kv + текущий проход.

        Позиции RoPE при past_kv: новые токены сидят на позициях T_past..T_past+T-1.
        Маска: при past_len>0 — (T, past_len+T): прошлые позиции разрешены целиком,
        новые — нижнетреугольная часть.
        """
        B, T = idx.shape
        assert T <= self.cfg.max_seq_len, f"T={T} > max_seq_len={self.cfg.max_seq_len}"
        has_past = past_kv is not None and past_kv[0] is not None  # после reset слои могут быть None
        past_len = past_kv[0][0].shape[2] if has_past else 0
        cos = self.rope_cos[past_len:past_len + T]   # абсолютные позиции новых токенов
        sin = self.rope_sin[past_len:past_len + T]
        if past_len == 0:
            mask = self.causal_mask[:T, :T]
        elif T == 1:
            mask = None  # единственный запрос смотрит на все прошлые + себя — маска не нужна
        else:
            device = idx.device
            past_ok = torch.ones(T, past_len, dtype=torch.bool, device=device)
            cur = torch.tril(torch.ones(T, T, dtype=torch.bool, device=device))
            mask = torch.cat([past_ok, cur], dim=1)  # (T, past_len + T)

        x = self.token_embedding(idx)
        present = [] if use_cache else None
        for i, block in enumerate(self.blocks):
            pk = past_kv[i] if has_past else None
            x, pr = block(x, cos, sin, mask, pk, use_cache)
            if use_cache:
                present.append(pr)
        x = self.norm_f(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
        if use_cache:
            return logits, loss, present
        return logits, loss

    def num_params(self, non_embedding=True):
        """Число параметров; non_embedding=True исключает tied embedding/head (один тензор)."""
        n = sum(p.numel() for p in self.parameters())
        if non_embedding and self.cfg.tie_embeddings:
            n -= self.token_embedding.weight.numel()
        return n

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None, eos_id=None, use_cache=False):
        """Авторегрессионная генерация. temperature=0 -> greedy; иначе sampling (+top-k).

        use_cache=False: прежний путь — полный forward контекста на каждом шаге.
        use_cache=True: prefill промпта одним проходом, далее по одному токену
        с KV-кешем. Семантика окна идентична режиму без кеша: когда кеш заполняется
        до max_seq_len, он сбрасывается и перепрефиляется на последних
        (max_seq_len - 1) токенах — это эквивалентно обрезанию контекста
        idx[:, -max_seq_len:] в базовом режиме (позиции в окне совпадают).
        Каждый вызов создаёт новый KVCache — состояние не утекает между запросами.
        """
        was_training = self.training
        self.eval()

        if not use_cache:
            for _ in range(max_new_tokens):
                idx_cond = idx if idx.size(1) <= self.cfg.max_seq_len else idx[:, -self.cfg.max_seq_len:]
                logits, _ = self(idx_cond)
                next_id = _sample_token(logits[:, -1, :], temperature, top_k)
                idx = torch.cat([idx, next_id], dim=1)
                if eos_id is not None and (next_id == eos_id).all():
                    break
            if was_training:
                self.train()
            return idx

        # --- кешированный путь ---
        cache = KVCache(self.cfg.n_layers)
        prefill = idx if idx.size(1) <= self.cfg.max_seq_len else idx[:, -self.cfg.max_seq_len:]
        logits, _, present = self(prefill, use_cache=True)
        cache.update(present)
        next_id = _sample_token(logits[:, -1, :], temperature, top_k)
        idx = torch.cat([idx, next_id], dim=1)
        generated = 1
        done = eos_id is not None and (next_id == eos_id).all()
        while not done and generated < max_new_tokens:
            if cache.length >= self.cfg.max_seq_len:
                # окно заполнено: сброс кеша и перепрефиляция последних (max_seq_len-1)
                cache.reset()
                window = idx[:, -(self.cfg.max_seq_len - 1):]
                logits, _, present = self(window, use_cache=True)
                cache.update(present)
                next_logits = logits[:, -1, :]  # логиты последнего (свежедобавленного) токена
            else:
                step_logits, _, present = self(idx[:, -1:], past_kv=cache.layers, use_cache=True)
                cache.update(present)
                next_logits = step_logits[:, -1, :]  # (B, V) — logits последнего токена
            next_id = _sample_token(next_logits, temperature, top_k)
            idx = torch.cat([idx, next_id], dim=1)
            generated += 1
            if eos_id is not None and (next_id == eos_id).all():
                done = True
        if was_training:
            self.train()
        return idx
