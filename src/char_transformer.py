"""Character-level Transformer encoder-decoder for Franco -> Egyptian Arabic.

Branch `exp-mhc-hyper` adds `--arch mhc`, combining two rare, cutting-edge ideas:
1. Manifold-Constrained Hyper-Connections / mHC (DeepSeek-AI, 2026):
   Expands the single residual highway `x + F(x)` into `n=4` parallel streams `(B, L, 4, D)`
   mixed by Sinkhorn-Knopp doubly-stochastic matrices on the Birkhoff polytope (rows & cols
   sum to 1, spectral norm <= 1), so parallel streams can specialize in raw Franco chars,
   phonetics, grammar/gender, and hamza/punctuation with mathematically stable gradients.
2. Multi-Scale Arabizi Phonetic Stem (custom Franco frontend):
   Runs parallel 1-char, 3-char, and 5-char depthwise convolutions fused by a learned gate
   directly on Franco embeddings before Layer 1.

Also retains `--arch vanilla` and `--arch modern`, RoPE + SwiGLU + RMSNorm, R2L support,
and multi-line `\\n` preservation in `predict()`.
"""

from __future__ import annotations

from collections import Counter
from contextlib import nullcontext
import math
from pathlib import Path
import time
from typing import Iterable, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from clean import ARABIC_LETTER, LATIN_LETTER, SENT_END, clean_franco_input, fix_spaces
except ImportError:
    from src.clean import ARABIC_LETTER, LATIN_LETTER, SENT_END, clean_franco_input, fix_spaces

PAD_TOKEN = "<pad>"
BOS_TOKEN = "<bos>"
EOS_TOKEN = "<eos>"
UNK_TOKEN = "<unk>"

PAD_ID = 0
BOS_ID = 1
EOS_ID = 2
UNK_ID = 3

DEFAULT_CHECKPOINT = Path(__file__).resolve().parent.parent / "models" / "char_transformer_best.pt"


class CharVocab:
    """Character <-> integer ID vocabulary."""

    def __init__(self, itos: Sequence[str]):
        self.itos: list[str] = list(itos)
        self.stoi: dict[str, int] = {ch: i for i, ch in enumerate(self.itos)}
        assert self.itos[:4] == [PAD_TOKEN, BOS_TOKEN, EOS_TOKEN, UNK_TOKEN], (
            "First 4 vocab entries must be <pad>, <bos>, <eos>, <unk>."
        )

    @classmethod
    def build(cls, texts: Iterable[str], min_freq: int = 5) -> "CharVocab":
        counts: Counter[str] = Counter()
        for text in texts:
            counts.update(text)
        chars = sorted(ch for ch, freq in counts.items() if freq >= min_freq)
        return cls([PAD_TOKEN, BOS_TOKEN, EOS_TOKEN, UNK_TOKEN] + chars)

    def __len__(self) -> int:
        return len(self.itos)

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> list[int]:
        ids: list[int] = []
        if add_bos:
            ids.append(BOS_ID)
        stoi = self.stoi
        for ch in text:
            ids.append(stoi.get(ch, UNK_ID))
        if add_eos:
            ids.append(EOS_ID)
        return ids

    def decode(self, ids: Iterable[int]) -> str:
        chars: list[str] = []
        itos = self.itos
        for idx in ids:
            idx = int(idx)
            if idx == EOS_ID:
                break
            if idx in (PAD_ID, BOS_ID, UNK_ID):
                continue
            if 0 <= idx < len(itos):
                chars.append(itos[idx])
        return "".join(chars)

    def to_dict(self) -> dict:
        return {"itos": self.itos}

    @classmethod
    def from_dict(cls, data: dict) -> "CharVocab":
        return cls(data["itos"])


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_fp32 = x.float()
        normed = x_fp32 * torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return normed.to(dtype=x.dtype) * self.weight


class SinusoidalPositionalEncoding(nn.Module):
    """Parameter-free sinusoidal positional encoding (arch='vanilla')."""

    def __init__(self, d_model: int, max_len: int = 2048):
        super().__init__()
        self.d_model = d_model
        self.register_buffer("pe", self._build_pe(max_len, d_model), persistent=False)

    @staticmethod
    def _build_pe(max_len: int, d_model: int, device: torch.device | None = None) -> torch.Tensor:
        position = torch.arange(max_len, dtype=torch.float32, device=device).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32, device=device)
            * (-math.log(10000.0) / d_model)
        )
        pe = torch.zeros(max_len, d_model, dtype=torch.float32, device=device)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term[: pe[:, 1::2].shape[1]])
        return pe

    def forward(self, x: torch.Tensor, offset: int = 0) -> torch.Tensor:
        seq_len = x.size(1)
        needed = offset + seq_len
        if needed > self.pe.size(0):
            new_len = max(needed, self.pe.size(0) * 2)
            self.pe = self._build_pe(new_len, self.d_model, device=x.device)
        return x + self.pe[offset : offset + seq_len].unsqueeze(0).to(dtype=x.dtype)


class RotaryEmbedding(nn.Module):
    """Rotary Positional Embeddings (RoPE)."""

    def __init__(self, head_dim: int, max_len: int = 2048, base: float = 10000.0):
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError(f"RoPE requires even head_dim, got {head_dim}")
        self.head_dim = head_dim
        self.base = base
        cos, sin = self._build_cache(max_len, head_dim, base)
        self.register_buffer("cos_cached", cos, persistent=False)
        self.register_buffer("sin_cached", sin, persistent=False)

    @staticmethod
    def _build_cache(
        max_len: int,
        head_dim: int,
        base: float,
        device: torch.device | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        inv_freq = 1.0 / (
            base ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=device) / head_dim)
        )
        positions = torch.arange(max_len, dtype=torch.float32, device=device)
        freqs = torch.outer(positions, inv_freq)
        return torch.cos(freqs), torch.sin(freqs)

    def _ensure_len(self, needed: int, device: torch.device) -> None:
        if needed > self.cos_cached.size(0):
            new_len = max(needed, self.cos_cached.size(0) * 2)
            cos, sin = self._build_cache(new_len, self.head_dim, self.base, device=device)
            self.cos_cached = cos
            self.sin_cached = sin

    def apply(self, x: torch.Tensor, offset: int = 0) -> torch.Tensor:
        seq_len = x.size(2)
        self._ensure_len(offset + seq_len, x.device)
        cos = self.cos_cached[offset : offset + seq_len].to(device=x.device, dtype=x.dtype)
        sin = self.sin_cached[offset : offset + seq_len].to(device=x.device, dtype=x.dtype)
        cos = cos.unsqueeze(0).unsqueeze(0)
        sin = sin.unsqueeze(0).unsqueeze(0)
        half = self.head_dim // 2
        x1 = x[..., :half]
        x2 = x[..., half:]
        return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)


class MultiScalePhoneticStem(nn.Module):
    """Custom Arabizi phonetic frontend: parallel k=1,3,5 depthwise convs with learned scale gate."""

    def __init__(self, d_model: int, dropout: float = 0.1):
        super().__init__()
        self.conv1 = nn.Conv1d(d_model, d_model, kernel_size=1, groups=d_model)
        self.conv3 = nn.Conv1d(d_model, d_model, kernel_size=3, padding=1, groups=d_model)
        self.conv5 = nn.Conv1d(d_model, d_model, kernel_size=5, padding=2, groups=d_model)
        self.scale_gate = nn.Linear(d_model, 3)
        self.norm = RMSNorm(d_model)
        self.drop = nn.Dropout(dropout)
        # Small init so stem starts gently around residual x
        for c in (self.conv1, self.conv3, self.conv5):
            nn.init.normal_(c.weight, mean=0.0, std=0.02)
            nn.init.zeros_(c.bias)

    def forward(self, x: torch.Tensor, pad_mask_1d: torch.Tensor) -> torch.Tensor:
        mask = pad_mask_1d.unsqueeze(-1).to(dtype=x.dtype)
        h = x * mask
        ht = h.transpose(1, 2)
        c1 = self.conv1(ht).transpose(1, 2)
        c3 = self.conv3(ht).transpose(1, 2)
        c5 = self.conv5(ht).transpose(1, 2)
        weights = F.softmax(self.scale_gate(h), dim=-1)  # (B, L, 3)
        fused = (
            weights[..., 0:1] * c1
            + weights[..., 1:2] * c3
            + weights[..., 2:3] * c5
        )
        return x + self.drop(self.norm(fused)) * mask


def sinkhorn_knopp(logits: torch.Tensor, n_iters: int = 8) -> torch.Tensor:
    """Project (..., n, n) matrices onto the Birkhoff polytope (doubly stochastic)."""
    x = logits.float()
    x = x - x.amax(dim=-1, keepdim=True)
    p = torch.exp(x.clamp(min=-20.0, max=0.0))
    for _ in range(n_iters):
        p = p / (p.sum(dim=-1, keepdim=True) + 1e-6)
        p = p / (p.sum(dim=-2, keepdim=True) + 1e-6)
    return p


class ManifoldHyperConnection(nn.Module):
    """DeepSeek-AI 2026 mHC (Manifold-Constrained Hyper-Connection) for n parallel residual streams.

    For residual tensor H of shape (B, L, n, D):
      sub_in = sum_i H_pre[i] * H[:, :, i, :]
      y      = sublayer(sub_in)
      H_next = H_res @ H + H_post * y
    where H_res is projected onto doubly-stochastic matrices via Sinkhorn-Knopp.
    Strictly token-wise (100% compatible with KV-cached decoding).
    """

    def __init__(self, d_model: int, n_streams: int = 4, sinkhorn_iters: int = 8):
        super().__init__()
        self.d_model = d_model
        self.n_streams = n_streams
        self.sinkhorn_iters = sinkhorn_iters

        self.in_norm = RMSNorm(d_model)
        # Compact router: projects (n * D) -> H_pre (n) + H_post (n) + H_res (n*n)
        self.router = nn.Linear(n_streams * d_model, n_streams + n_streams + n_streams * n_streams, bias=False)
        nn.init.normal_(self.router.weight, mean=0.0, std=0.01)

        # Small dynamic gating factors per mHC paper
        self.alpha_pre = nn.Parameter(torch.tensor(0.01))
        self.alpha_post = nn.Parameter(torch.tensor(0.01))
        self.alpha_res = nn.Parameter(torch.tensor(0.01))

        # Static biases initialized near clean identity mapping across streams
        self.b_pre = nn.Parameter(torch.zeros(n_streams))
        self.b_post = nn.Parameter(torch.zeros(n_streams))
        eye = torch.eye(n_streams)
        self.b_res = nn.Parameter(4.0 * eye - 1.0 * (1.0 - eye))

    def compute_routing(
        self, h_streams: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute (sub_in, H_res, H_post) from h_streams (B, L, n, D)."""
        bsz, seq_len, n, d = h_streams.shape
        h_flat = self.in_norm(h_streams).reshape(bsz, seq_len, n * d)
        dyn = self.router(h_flat).float()

        pre_raw = self.alpha_pre * dyn[..., :n] + self.b_pre
        post_raw = self.alpha_post * dyn[..., n : 2 * n] + self.b_post
        res_raw = (self.alpha_res * dyn[..., 2 * n :]).view(bsz, seq_len, n, n) + self.b_res

        # Non-negative convex pre-weights (sum to 1 across streams)
        h_pre = torch.sigmoid(pre_raw)
        h_pre = h_pre / (h_pre.sum(dim=-1, keepdim=True) + 1e-6)
        # Non-negative write weights centered around 1.0
        h_post = 2.0 * torch.sigmoid(post_raw)
        # Doubly-stochastic residual mixing matrix on Birkhoff polytope
        h_res = sinkhorn_knopp(res_raw, n_iters=self.sinkhorn_iters)

        sub_in = torch.einsum("bln,blnd->bld", h_pre.to(h_streams.dtype), h_streams)
        return sub_in, h_res.to(h_streams.dtype), h_post.to(h_streams.dtype), h_pre

    @staticmethod
    def merge(
        h_streams: torch.Tensor,
        h_res: torch.Tensor,
        h_post: torch.Tensor,
        sub_out: torch.Tensor,
    ) -> torch.Tensor:
        mixed = torch.einsum("blij,bljd->blid", h_res, h_streams)
        return mixed + h_post.unsqueeze(-1) * sub_out.unsqueeze(2)


class SwiGLUFFN(nn.Module):
    """Gated SwiGLU feed-forward block."""

    def __init__(self, d_model: int, dim_feedforward: int, dropout: float = 0.1):
        super().__init__()
        hidden = max(64, int(round((dim_feedforward * 2 / 3) / 64) * 64))
        self.w_gate = nn.Linear(d_model, hidden, bias=False)
        self.w_up = nn.Linear(d_model, hidden, bias=False)
        self.w_down = nn.Linear(hidden, d_model, bias=False)
        self.drop1 = nn.Dropout(dropout)
        self.drop2 = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.w_gate(x)) * self.w_up(x)
        return self.drop2(self.w_down(self.drop1(h)))


def _make_norm(d_model: int, arch: str) -> nn.Module:
    return RMSNorm(d_model) if arch in ("modern", "mhc") else nn.LayerNorm(d_model)


def _make_ffn(d_model: int, dim_feedforward: int, dropout: float, arch: str) -> nn.Module:
    if arch in ("modern", "mhc"):
        return SwiGLUFFN(d_model, dim_feedforward, dropout=dropout)
    return nn.Sequential(
        nn.Linear(d_model, dim_feedforward),
        nn.GELU(),
        nn.Dropout(dropout),
        nn.Linear(dim_feedforward, d_model),
        nn.Dropout(dropout),
    )


class MultiHeadAttention(nn.Module):
    """Multi-head attention backed by PyTorch 2.x SDPA with optional RoPE & KV caching."""

    def __init__(self, d_model: int, nhead: int, dropout: float = 0.1):
        super().__init__()
        if d_model % nhead != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by nhead ({nhead})")
        self.d_model = d_model
        self.nhead = nhead
        self.head_dim = d_model // nhead
        self.dropout = dropout

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        return x.view(bsz, seq_len, self.nhead, self.head_dim).transpose(1, 2)

    def project_kv(self, kv: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self._split_heads(self.k_proj(kv)), self._split_heads(self.v_proj(kv))

    def forward(
        self,
        q_in: torch.Tensor,
        kv_in: torch.Tensor | None = None,
        attn_mask: torch.Tensor | None = None,
        is_causal: bool = False,
        past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        use_cache: bool = False,
        is_cross_attn: bool = False,
        rope: RotaryEmbedding | None = None,
        pos_offset: int = 0,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        q = self._split_heads(self.q_proj(q_in))

        if is_cross_attn:
            if past_kv is not None:
                k, v = past_kv
            else:
                assert kv_in is not None
                k, v = self.project_kv(kv_in)
            new_kv = (k, v) if use_cache else None
        else:
            src = q_in if kv_in is None else kv_in
            k_new, v_new = self.project_kv(src)
            if rope is not None:
                q = rope.apply(q, offset=pos_offset)
                k_new = rope.apply(k_new, offset=pos_offset)
            if past_kv is not None:
                k = torch.cat([past_kv[0], k_new], dim=2)
                v = torch.cat([past_kv[1], v_new], dim=2)
            else:
                k, v = k_new, v_new
            new_kv = (k, v) if use_cache else None

        drop_p = self.dropout if self.training else 0.0
        out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, dropout_p=drop_p, is_causal=is_causal
        )
        bsz, _, q_len, _ = out.shape
        out = out.transpose(1, 2).contiguous().view(bsz, q_len, self.d_model)
        return self.out_proj(out), new_kv


class EncoderLayer(nn.Module):
    """Encoder layer supporting standard residual (vanilla/modern) or 4-stream mHC."""

    def __init__(
        self,
        d_model: int,
        nhead: int,
        dim_feedforward: int,
        dropout: float = 0.1,
        arch: str = "vanilla",
        n_streams: int = 4,
    ):
        super().__init__()
        self.use_mhc = arch == "mhc"
        self.norm1 = _make_norm(d_model, arch)
        self.self_attn = MultiHeadAttention(d_model, nhead, dropout=dropout)
        self.drop1 = nn.Dropout(dropout)

        self.norm2 = _make_norm(d_model, arch)
        self.ffn = _make_ffn(d_model, dim_feedforward, dropout, arch)

        if self.use_mhc:
            self.mhc_attn = ManifoldHyperConnection(d_model, n_streams=n_streams)
            self.mhc_ffn = ManifoldHyperConnection(d_model, n_streams=n_streams)
        else:
            self.mhc_attn = None
            self.mhc_ffn = None

    def forward(
        self,
        x: torch.Tensor,
        src_keep_mask: torch.Tensor | None = None,
        rope: RotaryEmbedding | None = None,
    ) -> torch.Tensor:
        if not self.use_mhc:
            h, _ = self.self_attn(
                self.norm1(x), attn_mask=src_keep_mask, is_causal=False, rope=rope, pos_offset=0
            )
            x = x + self.drop1(h)
            x = x + self.ffn(self.norm2(x))
            return x

        assert self.mhc_attn is not None and self.mhc_ffn is not None
        sub_in, h_res, h_post, _ = self.mhc_attn.compute_routing(x)
        h, _ = self.self_attn(
            self.norm1(sub_in), attn_mask=src_keep_mask, is_causal=False, rope=rope, pos_offset=0
        )
        x = self.mhc_attn.merge(x, h_res, h_post, self.drop1(h))

        sub_in, h_res, h_post, _ = self.mhc_ffn.compute_routing(x)
        y = self.ffn(self.norm2(sub_in))
        x = self.mhc_ffn.merge(x, h_res, h_post, y)
        return x


class DecoderLayer(nn.Module):
    """Decoder layer supporting standard residual or 4-stream mHC with exact KV caching."""

    def __init__(
        self,
        d_model: int,
        nhead: int,
        dim_feedforward: int,
        dropout: float = 0.1,
        arch: str = "vanilla",
        n_streams: int = 4,
    ):
        super().__init__()
        self.use_mhc = arch == "mhc"
        self.norm1 = _make_norm(d_model, arch)
        self.self_attn = MultiHeadAttention(d_model, nhead, dropout=dropout)
        self.drop1 = nn.Dropout(dropout)

        self.norm2 = _make_norm(d_model, arch)
        self.cross_attn = MultiHeadAttention(d_model, nhead, dropout=dropout)
        self.drop2 = nn.Dropout(dropout)

        self.norm3 = _make_norm(d_model, arch)
        self.ffn = _make_ffn(d_model, dim_feedforward, dropout, arch)

        if self.use_mhc:
            self.mhc_self = ManifoldHyperConnection(d_model, n_streams=n_streams)
            self.mhc_cross = ManifoldHyperConnection(d_model, n_streams=n_streams)
            self.mhc_ffn = ManifoldHyperConnection(d_model, n_streams=n_streams)
        else:
            self.mhc_self = None
            self.mhc_cross = None
            self.mhc_ffn = None

    def forward(
        self,
        x: torch.Tensor,
        memory: torch.Tensor | None,
        src_keep_mask: torch.Tensor | None = None,
        is_causal: bool = True,
        past_self_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        past_cross_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        use_cache: bool = False,
        rope: RotaryEmbedding | None = None,
        pos_offset: int = 0,
    ) -> tuple[
        torch.Tensor,
        tuple[torch.Tensor, torch.Tensor] | None,
        tuple[torch.Tensor, torch.Tensor] | None,
    ]:
        if not self.use_mhc:
            h, new_self_kv = self.self_attn(
                self.norm1(x),
                is_causal=is_causal,
                past_kv=past_self_kv,
                use_cache=use_cache,
                is_cross_attn=False,
                rope=rope,
                pos_offset=pos_offset,
            )
            x = x + self.drop1(h)
            h, new_cross_kv = self.cross_attn(
                self.norm2(x),
                kv_in=memory,
                attn_mask=src_keep_mask,
                is_causal=False,
                past_kv=past_cross_kv,
                use_cache=use_cache,
                is_cross_attn=True,
            )
            x = x + self.drop2(h)
            x = x + self.ffn(self.norm3(x))
            return x, new_self_kv, new_cross_kv

        assert self.mhc_self is not None and self.mhc_cross is not None and self.mhc_ffn is not None
        sub_in, h_res, h_post, _ = self.mhc_self.compute_routing(x)
        h, new_self_kv = self.self_attn(
            self.norm1(sub_in),
            is_causal=is_causal,
            past_kv=past_self_kv,
            use_cache=use_cache,
            is_cross_attn=False,
            rope=rope,
            pos_offset=pos_offset,
        )
        x = self.mhc_self.merge(x, h_res, h_post, self.drop1(h))

        sub_in, h_res, h_post, _ = self.mhc_cross.compute_routing(x)
        h, new_cross_kv = self.cross_attn(
            self.norm2(sub_in),
            kv_in=memory,
            attn_mask=src_keep_mask,
            is_causal=False,
            past_kv=past_cross_kv,
            use_cache=use_cache,
            is_cross_attn=True,
        )
        x = self.mhc_cross.merge(x, h_res, h_post, self.drop2(h))

        sub_in, h_res, h_post, _ = self.mhc_ffn.compute_routing(x)
        y = self.ffn(self.norm3(sub_in))
        x = self.mhc_ffn.merge(x, h_res, h_post, y)
        return x, new_self_kv, new_cross_kv


class CharTransformer(nn.Module):
    """Character-level Seq2Seq Transformer (vanilla, modern, or DeepSeek 2026 mHC)."""

    def __init__(
        self,
        src_vocab_size: int,
        tgt_vocab_size: int,
        d_model: int = 256,
        nhead: int = 4,
        num_encoder_layers: int = 4,
        num_decoder_layers: int = 4,
        dim_feedforward: int = 1024,
        dropout: float = 0.1,
        max_len: int = 2048,
        arch: str = "vanilla",
        n_streams: int = 4,
        reverse_target: bool = False,
    ):
        super().__init__()
        if arch not in ("vanilla", "modern", "mhc"):
            raise ValueError(f"Unsupported arch='{arch}'. Choose 'vanilla', 'modern', or 'mhc'.")

        self.arch = arch
        self.n_streams = n_streams
        self.reverse_target = reverse_target
        self.config = {
            "src_vocab_size": src_vocab_size,
            "tgt_vocab_size": tgt_vocab_size,
            "d_model": d_model,
            "nhead": nhead,
            "num_encoder_layers": num_encoder_layers,
            "num_decoder_layers": num_decoder_layers,
            "dim_feedforward": dim_feedforward,
            "dropout": dropout,
            "max_len": max_len,
            "arch": arch,
            "n_streams": n_streams,
            "reverse_target": reverse_target,
        }
        self.d_model = d_model
        self.emb_scale = math.sqrt(d_model)

        self.src_embed = nn.Embedding(src_vocab_size, d_model, padding_idx=PAD_ID)
        self.tgt_embed = nn.Embedding(tgt_vocab_size, d_model, padding_idx=PAD_ID)

        if arch in ("modern", "mhc"):
            self.pos_enc = None
            self.rope = RotaryEmbedding(d_model // nhead, max_len=max_len)
        else:
            self.pos_enc = SinusoidalPositionalEncoding(d_model, max_len=max_len)
            self.rope = None

        self.phonetic_stem = MultiScalePhoneticStem(d_model, dropout=dropout) if arch == "mhc" else None
        self.embed_drop = nn.Dropout(dropout)

        self.encoder_layers = nn.ModuleList(
            [
                EncoderLayer(d_model, nhead, dim_feedforward, dropout, arch=arch, n_streams=n_streams)
                for _ in range(num_encoder_layers)
            ]
        )
        self.encoder_norm = _make_norm(d_model, arch)

        self.decoder_layers = nn.ModuleList(
            [
                DecoderLayer(d_model, nhead, dim_feedforward, dropout, arch=arch, n_streams=n_streams)
                for _ in range(num_decoder_layers)
            ]
        )
        self.decoder_norm = _make_norm(d_model, arch)
        self.lm_head = nn.Linear(d_model, tgt_vocab_size)

        self._init_parameters()

    def _init_parameters(self) -> None:
        for name, p in self.named_parameters():
            if "mhc_" in name or "phonetic_stem" in name:
                continue
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def encode(self, src_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        src_mask_1d = src_ids != PAD_ID
        src_keep_mask = src_mask_1d.unsqueeze(1).unsqueeze(2)
        x = self.src_embed(src_ids) * self.emb_scale
        if self.pos_enc is not None:
            x = self.pos_enc(x, offset=0)
        if self.phonetic_stem is not None:
            x = self.phonetic_stem(x, src_mask_1d)
        x = self.embed_drop(x)

        if self.arch == "mhc":
            h = x.unsqueeze(2).expand(-1, -1, self.n_streams, -1).contiguous()
            for layer in self.encoder_layers:
                h = layer(h, src_keep_mask=src_keep_mask, rope=self.rope)
            x = h.mean(dim=2)
        else:
            for layer in self.encoder_layers:
                x = layer(x, src_keep_mask=src_keep_mask, rope=self.rope)
        return self.encoder_norm(x), src_keep_mask

    def decode(
        self,
        tgt_ids: torch.Tensor,
        memory: torch.Tensor | None,
        src_keep_mask: torch.Tensor | None,
        past_self_kvs: list | None = None,
        past_cross_kvs: list | None = None,
        use_cache: bool = False,
        pos_offset: int = 0,
    ) -> tuple[torch.Tensor, list | None, list | None]:
        x = self.tgt_embed(tgt_ids) * self.emb_scale
        if self.pos_enc is not None:
            x = self.pos_enc(x, offset=pos_offset)
        x = self.embed_drop(x)
        is_causal = tgt_ids.size(1) > 1

        new_self_kvs = [] if use_cache else None
        new_cross_kvs = [] if use_cache else None

        if self.arch == "mhc":
            h = x.unsqueeze(2).expand(-1, -1, self.n_streams, -1).contiguous()
            for i, layer in enumerate(self.decoder_layers):
                p_self = None if past_self_kvs is None else past_self_kvs[i]
                p_cross = None if past_cross_kvs is None else past_cross_kvs[i]
                h, ns, nc = layer(
                    h,
                    memory=memory,
                    src_keep_mask=src_keep_mask,
                    is_causal=is_causal,
                    past_self_kv=p_self,
                    past_cross_kv=p_cross,
                    use_cache=use_cache,
                    rope=self.rope,
                    pos_offset=pos_offset,
                )
                if use_cache:
                    assert new_self_kvs is not None and new_cross_kvs is not None
                    new_self_kvs.append(ns)
                    new_cross_kvs.append(nc)
            x = h.mean(dim=2)
        else:
            for i, layer in enumerate(self.decoder_layers):
                p_self = None if past_self_kvs is None else past_self_kvs[i]
                p_cross = None if past_cross_kvs is None else past_cross_kvs[i]
                x, ns, nc = layer(
                    x,
                    memory=memory,
                    src_keep_mask=src_keep_mask,
                    is_causal=is_causal,
                    past_self_kv=p_self,
                    past_cross_kv=p_cross,
                    use_cache=use_cache,
                    rope=self.rope,
                    pos_offset=pos_offset,
                )
                if use_cache:
                    assert new_self_kvs is not None and new_cross_kvs is not None
                    new_self_kvs.append(ns)
                    new_cross_kvs.append(nc)

        logits = self.lm_head(self.decoder_norm(x))
        return logits, new_self_kvs, new_cross_kvs

    def forward(self, src_ids: torch.Tensor, tgt_in_ids: torch.Tensor) -> torch.Tensor:
        memory, src_keep_mask = self.encode(src_ids)
        logits, _, _ = self.decode(tgt_in_ids, memory, src_keep_mask, use_cache=False, pos_offset=0)
        return logits


@torch.inference_mode()
def greedy_decode(
    model: CharTransformer,
    src_ids: torch.Tensor,
    max_new_tokens: int | None = None,
    length_ratio_cap: float = 1.6,
    min_extra_tokens: int = 24,
    amp_dtype: torch.dtype | None = None,
) -> list[list[int]]:
    device = src_ids.device
    bsz, src_len = src_ids.shape
    if max_new_tokens is None:
        max_new_tokens = min(1024, int(src_len * length_ratio_cap) + min_extra_tokens)

    use_amp = amp_dtype is not None and device.type == "cuda"
    amp_ctx = torch.amp.autocast(device_type="cuda", dtype=amp_dtype) if use_amp else nullcontext()
    with amp_ctx:
        memory, src_keep_mask = model.encode(src_ids)
        next_token = torch.full((bsz, 1), BOS_ID, dtype=torch.long, device=device)
        finished = torch.zeros(bsz, dtype=torch.bool, device=device)
        generated = torch.full((bsz, max_new_tokens), PAD_ID, dtype=torch.long, device=device)

        past_self_kvs = None
        past_cross_kvs = None

        for step in range(max_new_tokens):
            logits, past_self_kvs, past_cross_kvs = model.decode(
                next_token,
                memory=memory if step == 0 else None,
                src_keep_mask=src_keep_mask,
                past_self_kvs=past_self_kvs,
                past_cross_kvs=past_cross_kvs,
                use_cache=True,
                pos_offset=step,
            )
            pred = logits[:, -1, :].argmax(dim=-1)
            pred = torch.where(finished, torch.full_like(pred, EOS_ID), pred)
            generated[:, step] = pred
            finished |= pred == EOS_ID
            if bool(finished.all()):
                generated = generated[:, : step + 1]
                break
            next_token = pred.unsqueeze(1)

    return generated.cpu().tolist()


@torch.inference_mode()
def beam_search_decode(
    model: CharTransformer,
    src_ids: torch.Tensor,
    beam_size: int = 5,
    length_penalty: float = 0.6,
    max_new_tokens: int | None = None,
    length_ratio_cap: float = 1.6,
    min_extra_tokens: int = 24,
    amp_dtype: torch.dtype | None = None,
) -> list[list[int]]:
    if beam_size <= 1:
        return greedy_decode(
            model,
            src_ids,
            max_new_tokens=max_new_tokens,
            length_ratio_cap=length_ratio_cap,
            min_extra_tokens=min_extra_tokens,
            amp_dtype=amp_dtype,
        )

    device = src_ids.device
    bsz, src_len = src_ids.shape
    vocab_size = model.lm_head.out_features
    if max_new_tokens is None:
        max_new_tokens = min(1024, int(src_len * length_ratio_cap) + min_extra_tokens)

    use_amp = amp_dtype is not None and device.type == "cuda"
    amp_ctx = torch.amp.autocast(device_type="cuda", dtype=amp_dtype) if use_amp else nullcontext()
    with amp_ctx:
        memory, src_keep_mask = model.encode(src_ids)

        bos = torch.full((bsz, 1), BOS_ID, dtype=torch.long, device=device)
        logits0, self_kvs0, cross_kvs0 = model.decode(
            bos, memory=memory, src_keep_mask=src_keep_mask, use_cache=True, pos_offset=0
        )
        log_probs0 = F.log_softmax(logits0[:, -1, :].float(), dim=-1)
        log_probs0[:, PAD_ID] = -1e9
        log_probs0[:, BOS_ID] = -1e9

        topk_scores, topk_tokens = log_probs0.topk(beam_size, dim=-1)

        def _expand_kv(kv_list):
            expanded = []
            for k, v in kv_list:
                k_exp = k.unsqueeze(1).expand(bsz, beam_size, -1, -1, -1).reshape(
                    bsz * beam_size, k.size(1), k.size(2), k.size(3)
                )
                v_exp = v.unsqueeze(1).expand(bsz, beam_size, -1, -1, -1).reshape(
                    bsz * beam_size, v.size(1), v.size(2), v.size(3)
                )
                expanded.append((k_exp.contiguous(), v_exp.contiguous()))
            return expanded

        past_self_kvs = _expand_kv(self_kvs0)
        past_cross_kvs = _expand_kv(cross_kvs0)
        src_keep_mask_exp = (
            src_keep_mask.unsqueeze(1)
            .expand(bsz, beam_size, 1, 1, src_len)
            .reshape(bsz * beam_size, 1, 1, src_len)
        )

        beam_scores = topk_scores
        sequences = topk_tokens.unsqueeze(-1)
        finished = topk_tokens == EOS_ID
        lengths = torch.ones((bsz, beam_size), dtype=torch.float32, device=device)
        next_token = topk_tokens.reshape(bsz * beam_size, 1)

        batch_offsets = (torch.arange(bsz, device=device) * beam_size).unsqueeze(1)

        for step in range(1, max_new_tokens):
            if bool(finished.all()):
                break

            logits, past_self_kvs, past_cross_kvs = model.decode(
                next_token,
                memory=None,
                src_keep_mask=src_keep_mask_exp,
                past_self_kvs=past_self_kvs,
                past_cross_kvs=past_cross_kvs,
                use_cache=True,
                pos_offset=step,
            )
            log_probs = F.log_softmax(logits[:, -1, :].float(), dim=-1).view(bsz, beam_size, vocab_size)
            log_probs[:, :, PAD_ID] = -1e9
            log_probs[:, :, BOS_ID] = -1e9

            if bool(finished.any()):
                fin_mask = finished.unsqueeze(-1)
                fin_lp = torch.full_like(log_probs, -1e9)
                fin_lp[:, :, PAD_ID] = 0.0
                log_probs = torch.where(fin_mask, fin_lp, log_probs)

            cand_scores = beam_scores.unsqueeze(-1) + log_probs
            cand_lengths = lengths.unsqueeze(-1) + (~finished).float().unsqueeze(-1)
            norm_scores = cand_scores / (cand_lengths.clamp(min=1.0) ** length_penalty)

            flat_norm = norm_scores.view(bsz, beam_size * vocab_size)
            _, best_flat_idx = flat_norm.topk(beam_size, dim=-1)

            parent_beam = best_flat_idx // vocab_size
            chosen_token = best_flat_idx % vocab_size

            flat_raw = cand_scores.view(bsz, beam_size * vocab_size)
            beam_scores = flat_raw.gather(1, best_flat_idx)
            prev_finished = finished.gather(1, parent_beam)
            lengths = lengths.gather(1, parent_beam) + (~prev_finished).float()
            finished = prev_finished | (chosen_token == EOS_ID)

            gather_seq_idx = parent_beam.unsqueeze(-1).expand(-1, -1, sequences.size(-1))
            sequences = torch.cat([sequences.gather(1, gather_seq_idx), chosen_token.unsqueeze(-1)], dim=-1)

            reorder_idx = (batch_offsets + parent_beam).reshape(-1)
            past_self_kvs = [
                (k.index_select(0, reorder_idx), v.index_select(0, reorder_idx))
                for k, v in past_self_kvs
            ]

            next_token = torch.where(finished, torch.full_like(chosen_token, EOS_ID), chosen_token)
            next_token = next_token.reshape(bsz * beam_size, 1)

        final_norm_scores = beam_scores / (lengths.clamp(min=1.0) ** length_penalty)
        best_beam = final_norm_scores.argmax(dim=-1)
        best_seqs = sequences[torch.arange(bsz, device=device), best_beam]

    return best_seqs.cpu().tolist()


def is_already_arabic(text: str) -> bool:
    return bool(ARABIC_LETTER.search(text)) and not bool(LATIN_LETTER.search(text))


def split_long_franco(text: str, max_chars: int = 550) -> list[str]:
    if len(text) <= max_chars:
        return [text]

    sentences = [s.strip() for s in SENT_END.split(text) if s.strip()]
    chunks: list[str] = []
    cur = ""

    for sent in sentences:
        if len(sent) > max_chars:
            if cur:
                chunks.append(cur)
                cur = ""
            words = sent.split()
            buf = ""
            for w in words:
                if not buf:
                    buf = w
                elif len(buf) + 1 + len(w) <= max_chars:
                    buf += " " + w
                else:
                    chunks.append(buf)
                    buf = w
            if buf:
                chunks.append(buf)
        elif not cur:
            cur = sent
        elif len(cur) + 1 + len(sent) <= max_chars:
            cur += " " + sent
        else:
            chunks.append(cur)
            cur = sent

    if cur:
        chunks.append(cur)
    return chunks or [text]


def save_checkpoint(
    path: str | Path,
    model: CharTransformer,
    src_vocab: CharVocab,
    tgt_vocab: CharVocab,
    extra: dict | None = None,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_state_dict": model.state_dict(),
        "config": model.config,
        "src_vocab": src_vocab.to_dict(),
        "tgt_vocab": tgt_vocab.to_dict(),
    }
    if extra:
        payload["extra"] = extra
    torch.save(payload, path)


def load_checkpoint(
    path: str | Path = DEFAULT_CHECKPOINT,
    device: str | torch.device | None = None,
) -> tuple[CharTransformer, CharVocab, CharVocab, dict]:
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device)

    ckpt = torch.load(path, map_location=device, weights_only=False)
    src_vocab = CharVocab.from_dict(ckpt["src_vocab"])
    tgt_vocab = CharVocab.from_dict(ckpt["tgt_vocab"])
    model = CharTransformer(**ckpt["config"]).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, src_vocab, tgt_vocab, ckpt.get("extra", {})


def average_checkpoints(ckpt_paths: Sequence[str | Path], out_path: str | Path) -> Path:
    if not ckpt_paths:
        raise ValueError("Need at least one checkpoint to average.")
    base = torch.load(ckpt_paths[0], map_location="cpu", weights_only=False)
    avg_state = {k: v.float().clone() for k, v in base["model_state_dict"].items()}

    for p in ckpt_paths[1:]:
        sd = torch.load(p, map_location="cpu", weights_only=False)["model_state_dict"]
        for k in avg_state:
            avg_state[k] += sd[k].float()

    n = float(len(ckpt_paths))
    for k, orig_v in base["model_state_dict"].items():
        if orig_v.is_floating_point():
            avg_state[k] = (avg_state[k] / n).to(dtype=orig_v.dtype)
        else:
            avg_state[k] = orig_v.clone()

    base["model_state_dict"] = avg_state
    extra = dict(base.get("extra", {}))
    extra["averaged_from"] = [str(p) for p in ckpt_paths]
    base["extra"] = extra

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(base, out_path)
    return out_path


@torch.inference_mode()
def translate_sentences(
    model: CharTransformer,
    src_vocab: CharVocab,
    tgt_vocab: CharVocab,
    franco_sentences: Sequence[str],
    beam_size: int = 1,
    length_penalty: float = 0.6,
    batch_size: int = 128,
    max_chunk_chars: int = 550,
    apply_clean: bool = True,
    pass_through_arabic: bool = True,
    preserve_newlines: bool = True,
    show_progress: bool = True,
    device: torch.device | None = None,
    amp_dtype: torch.dtype | None = None,
) -> list[str]:
    if not franco_sentences:
        return []

    model.eval()
    if device is None:
        device = next(model.parameters()).device
    if amp_dtype is None and device.type == "cuda":
        native_bf16 = torch.cuda.get_device_capability(device)[0] >= 8 and torch.cuda.is_bf16_supported()
        amp_dtype = torch.bfloat16 if native_bf16 else torch.float16

    chunks: list[str] = []
    doc_plans: list[list[tuple[str, int, int] | tuple[str, str]]] = []
    passthrough_count = 0

    for raw in franco_sentences:
        raw_str = "" if raw is None else str(raw)
        lines = raw_str.split("\n") if (preserve_newlines and "\n" in raw_str) else [raw_str]
        line_plan: list[tuple[str, int, int] | tuple[str, str]] = []
        for line in lines:
            if not line.strip():
                line_plan.append(("empty", ""))
                continue
            if pass_through_arabic and is_already_arabic(line):
                line_plan.append(("passthrough", fix_spaces(line)))
                passthrough_count += 1
                continue
            text = clean_franco_input(line) if apply_clean else line
            if not text:
                line_plan.append(("empty", ""))
                continue
            pieces = split_long_franco(text, max_chars=max_chunk_chars)
            start = len(chunks)
            chunks.extend(pieces)
            line_plan.append(("chunks", start, len(chunks)))
        doc_plans.append(line_plan)

    if not chunks:
        return [
            "\n".join(item[1] if item[0] == "passthrough" else "" for item in lp)
            for lp in doc_plans
        ]

    order = sorted(range(len(chunks)), key=lambda i: len(chunks[i]))
    chunk_preds = [""] * len(chunks)
    total_chunks = len(order)
    report_step = max(batch_size, total_chunks // 5) if (show_progress and total_chunks >= 1000) else 0
    next_report = report_step
    t0 = time.time()

    for start in range(0, total_chunks, batch_size):
        batch_indices = order[start : start + batch_size]
        encoded = [src_vocab.encode(chunks[i], add_eos=True) for i in batch_indices]
        max_len = max(len(seq) for seq in encoded)
        src_tensor = torch.full((len(encoded), max_len), PAD_ID, dtype=torch.long, device=device)
        for row_i, seq in enumerate(encoded):
            src_tensor[row_i, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)

        if beam_size > 1:
            pred_ids = beam_search_decode(
                model, src_tensor, beam_size=beam_size, length_penalty=length_penalty, amp_dtype=amp_dtype
            )
        else:
            pred_ids = greedy_decode(model, src_tensor, amp_dtype=amp_dtype)

        for idx, token_ids in zip(batch_indices, pred_ids):
            text_out = tgt_vocab.decode(token_ids)
            if getattr(model, "reverse_target", False):
                text_out = text_out[::-1]
            chunk_preds[idx] = text_out

        done = min(start + batch_size, total_chunks)
        if report_step and done >= next_report:
            pct = 100.0 * done / total_chunks
            print(
                f"  [decode beam={beam_size}] {pct:5.1f}% ({done:,}/{total_chunks:,} chunks) "
                f"| {time.time() - t0:.1f}s",
                flush=True,
            )
            next_report += report_step

    if show_progress and passthrough_count > 0 and total_chunks >= 1000:
        print(f"  [decode] passed through {passthrough_count:,} already-Arabic line(s) verbatim", flush=True)

    outputs: list[str] = []
    for lp in doc_plans:
        out_lines = []
        for item in lp:
            if item[0] == "passthrough":
                out_lines.append(item[1])
            elif item[0] == "empty":
                out_lines.append("")
            else:
                _, s, e = item
                out_lines.append(" ".join(chunk_preds[s:e]).strip())
        outputs.append("\n".join(out_lines))
    return outputs


_CACHED_MODEL: dict[str, tuple[CharTransformer, CharVocab, CharVocab]] = {}


def predict(
    franco_sentences: Sequence[str],
    checkpoint_path: str | Path = DEFAULT_CHECKPOINT,
    beam_size: int = 5,
    batch_size: int = 128,
) -> list[str]:
    key = str(Path(checkpoint_path).resolve())
    if key not in _CACHED_MODEL:
        model, src_vocab, tgt_vocab, _ = load_checkpoint(checkpoint_path)
        _CACHED_MODEL[key] = (model, src_vocab, tgt_vocab)
    model, src_vocab, tgt_vocab = _CACHED_MODEL[key]
    return translate_sentences(
        model,
        src_vocab,
        tgt_vocab,
        franco_sentences,
        beam_size=beam_size,
        batch_size=batch_size,
        apply_clean=True,
        pass_through_arabic=True,
        preserve_newlines=True,
        show_progress=False,
    )
