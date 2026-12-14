"""Unified Character-level Seq2Seq architectures for Franco -> Egyptian Arabic.

Branch `arabizinet-2026` unifies ALL 6 architectures in one codebase so every checkpoint
trained across our experiments can be loaded and ensembled seamlessly:
  - `vanilla`        : 2017 Vaswani Pre-LN Transformer (Sinusoidal PE + GELU + LayerNorm)
  - `modern`         : RoPE + SwiGLU + RMSNorm
  - `frontier`       : Meta Canon 1D + NeurIPS 2025 Gated Attn + ACL 2025 Value Residuals
  - `mhc`            : DeepSeek 2026 4-stream Birkhoff mHC + Multi-Scale k=1,3,5 Phonetic Stem
  - `diff_conformer` : ICLR 2025 Differential Attn + RoPE-Conformer Macaron + Aux CTC
  - `arabizinet`     : Custom `ArabiziNet-2026` fusing the winning layers from our controlled
                       50k bake-off:
                         1) Arabizi Char-Type Feature Embeddings (10 linguistic roles)
                         2) Multi-Scale k=1,3,5 Arabizi Phonetic Stem (from #1 CER winner `mhc`)
                         3) Fast Unrolled 4-Stream Birkhoff mHC (2x faster Sinkhorn, from #1 `mhc`)
                         4) ICLR 2025 Differential RoPE Self & Cross-Attention (from #2 `diff_conformer`)
                         5) ACL 2025 Value Residuals V_1 + Meta FAIR Causal Canon 1D (from #3 `frontier`,
                            #1 WER & Exact Match winner)
                         6) Auxiliary Encoder CTC Head (from #2 `diff_conformer`, #1 alignment speed)

All 6 architectures support exact KV-cached Greedy, Beam Search, N-best Beam Search,
teacher-forced sequence scoring (for L2R+R2L reranking), already-Arabic pass-through,
and multi-line `\\n` document preservation.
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

VALID_ARCHS = ("vanilla", "modern", "frontier", "mhc", "diff_conformer", "arabizinet")
DEFAULT_CHECKPOINT = Path(__file__).resolve().parent.parent / "models" / "char_transformer_best.pt"

ARABIZI_LETTER_DIGITS = set("2356789")
PURE_DIGITS = set("014")
LOWER_VOWELS = set("aeiouy")
UPPER_VOWELS = set("AEIOUY")
LOWER_CONSONANTS = set("bcdfghjklmnpqrstvwxz")
UPPER_CONSONANTS = set("BCDFGHJKLMNPQRSTVWXZ")
ARABIZI_JOINERS = set("'-")


def classify_arabizi_char(ch: str) -> int:
    """Map a source vocabulary token to one of 10 Arabizi linguistic feature roles."""
    if ch in (PAD_TOKEN, BOS_TOKEN, EOS_TOKEN, UNK_TOKEN):
        return 0
    if ch in ARABIZI_LETTER_DIGITS:
        return 1
    if ch in PURE_DIGITS:
        return 2
    if ch in LOWER_VOWELS:
        return 3
    if ch in LOWER_CONSONANTS:
        return 4
    if ch in UPPER_VOWELS:
        return 5
    if ch in UPPER_CONSONANTS:
        return 6
    if ch in ARABIZI_JOINERS:
        return 7
    if ch.isspace():
        return 8
    return 9


def build_char_type_lut(itos: Sequence[str]) -> torch.Tensor:
    return torch.tensor([classify_arabizi_char(ch) for ch in itos], dtype=torch.long)


class CharVocab:
    """Character <-> integer ID vocabulary."""

    is_bpe: bool = False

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
        if data.get("type") == "bpe":
            return BPEVocab.from_dict(data)
        return cls(data["itos"])


class BPEVocab:
    """Subword BPE <-> integer ID vocabulary (drop-in compatible with CharVocab).

    Trained strictly from scratch on competition data using Metaspace (`▁`) BPE so
    Arabic UTF-8 characters remain atomic units and whitespace is preserved losslessly.
    """

    is_bpe: bool = True

    def __init__(self, tokenizer_json: str):
        from tokenizers import Tokenizer

        self._tok = Tokenizer.from_str(tokenizer_json)
        self._json = tokenizer_json
        vocab = self._tok.get_vocab()
        size = len(vocab)
        itos = [""] * size
        for tok_str, idx in vocab.items():
            itos[idx] = tok_str
        self.itos: list[str] = itos
        self.stoi: dict[str, int] = vocab
        assert self.itos[:4] == [PAD_TOKEN, BOS_TOKEN, EOS_TOKEN, UNK_TOKEN], (
            f"First 4 BPE vocab entries must be special tokens, got {self.itos[:4]}."
        )

    @classmethod
    def build(
        cls,
        texts: Iterable[str],
        vocab_size: int = 8000,
        min_freq: int = 5,
    ) -> "BPEVocab":
        from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

        tok = Tokenizer(models.BPE(unk_token=UNK_TOKEN))
        tok.pre_tokenizer = pre_tokenizers.Metaspace()
        tok.decoder = decoders.Metaspace()
        trainer = trainers.BpeTrainer(
            vocab_size=int(vocab_size),
            min_frequency=int(min_freq),
            special_tokens=[PAD_TOKEN, BOS_TOKEN, EOS_TOKEN, UNK_TOKEN],
            show_progress=False,
        )
        tok.train_from_iterator(texts, trainer=trainer)
        return cls(tok.to_str())

    def __len__(self) -> int:
        return len(self.itos)

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> list[int]:
        ids = self._tok.encode(text, add_special_tokens=False).ids
        if add_bos:
            ids = [BOS_ID] + ids
        if add_eos:
            ids = ids + [EOS_ID]
        return ids

    def encode_batch(
        self,
        texts: Sequence[str],
        add_bos: bool = False,
        add_eos: bool = False,
    ) -> list[list[int]]:
        encs = self._tok.encode_batch(list(texts), add_special_tokens=False)
        out: list[list[int]] = []
        for enc in encs:
            ids = enc.ids
            if add_bos and add_eos:
                out.append([BOS_ID] + ids + [EOS_ID])
            elif add_bos:
                out.append([BOS_ID] + ids)
            elif add_eos:
                out.append(ids + [EOS_ID])
            else:
                out.append(ids)
        return out

    def decode(self, ids: Iterable[int]) -> str:
        clean: list[int] = []
        for idx in ids:
            idx = int(idx)
            if idx == EOS_ID:
                break
            if idx in (PAD_ID, BOS_ID, UNK_ID):
                continue
            clean.append(idx)
        if not clean:
            return ""
        return self._tok.decode(clean, skip_special_tokens=False)

    def to_dict(self) -> dict:
        return {"type": "bpe", "tokenizer_json": self._json, "itos": self.itos}

    @classmethod
    def from_dict(cls, data: dict) -> "BPEVocab":
        return cls(data["tokenizer_json"])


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


class Canon1D(nn.Module):
    """Meta FAIR Canon Layer (arXiv:2512.17351 / 2611.24963) with exact causal decode cache."""

    def __init__(self, d_model: int, kernel_size: int = 4, causal: bool = True):
        super().__init__()
        self.d_model = d_model
        self.kernel_size = kernel_size
        self.causal = causal
        self.conv = nn.Conv1d(
            d_model,
            d_model,
            kernel_size=kernel_size,
            groups=d_model,
            padding=0 if causal else kernel_size // 2,
            bias=True,
        )
        nn.init.normal_(self.conv.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.conv.bias)

    def forward(
        self,
        x: torch.Tensor,
        pad_mask_1d: torch.Tensor | None = None,
        past_state: torch.Tensor | None = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if not self.causal:
            h = x * pad_mask_1d.unsqueeze(-1).to(dtype=x.dtype) if pad_mask_1d is not None else x
            y = self.conv(h.transpose(1, 2)).transpose(1, 2)
            if pad_mask_1d is not None:
                y = y * pad_mask_1d.unsqueeze(-1).to(dtype=x.dtype)
            return x + y, None

        x_t = x.transpose(1, 2)
        pad_len = self.kernel_size - 1
        padded = F.pad(x_t, (pad_len, 0)) if past_state is None else torch.cat([past_state, x_t], dim=-1)
        new_state = padded[:, :, -pad_len:].contiguous() if use_cache else None
        y = self.conv(padded).transpose(1, 2)
        return x + y, new_state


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
        weights = F.softmax(self.scale_gate(h), dim=-1)
        fused = weights[..., 0:1] * c1 + weights[..., 1:2] * c3 + weights[..., 2:3] * c5
        return x + self.drop(self.norm(fused)) * mask


def sinkhorn_knopp(logits: torch.Tensor, n_iters: int = 4) -> torch.Tensor:
    """Fast Sinkhorn-Knopp projection onto the Birkhoff polytope (doubly stochastic)."""
    x = logits.float()
    x = x - x.amax(dim=-1, keepdim=True)
    p = torch.exp(x.clamp(min=-20.0, max=0.0))
    if n_iters == 4:
        # Unrolled 4-step path cuts Python dispatch overhead cleanly on GPU
        p = p / (p.sum(dim=-1, keepdim=True) + 1e-6)
        p = p / (p.sum(dim=-2, keepdim=True) + 1e-6)
        p = p / (p.sum(dim=-1, keepdim=True) + 1e-6)
        p = p / (p.sum(dim=-2, keepdim=True) + 1e-6)
        p = p / (p.sum(dim=-1, keepdim=True) + 1e-6)
        p = p / (p.sum(dim=-2, keepdim=True) + 1e-6)
        p = p / (p.sum(dim=-1, keepdim=True) + 1e-6)
        p = p / (p.sum(dim=-2, keepdim=True) + 1e-6)
        return p
    for _ in range(n_iters):
        p = p / (p.sum(dim=-1, keepdim=True) + 1e-6)
        p = p / (p.sum(dim=-2, keepdim=True) + 1e-6)
    return p


class ManifoldHyperConnection(nn.Module):
    """DeepSeek-AI 2026 mHC (Manifold-Constrained Hyper-Connection) for n parallel streams."""

    def __init__(self, d_model: int, n_streams: int = 4, sinkhorn_iters: int = 4):
        super().__init__()
        self.d_model = d_model
        self.n_streams = n_streams
        self.sinkhorn_iters = sinkhorn_iters

        self.in_norm = RMSNorm(d_model)
        self.router = nn.Linear(n_streams * d_model, n_streams + n_streams + n_streams * n_streams, bias=False)
        nn.init.normal_(self.router.weight, mean=0.0, std=0.01)

        self.alpha_pre = nn.Parameter(torch.tensor(0.01))
        self.alpha_post = nn.Parameter(torch.tensor(0.01))
        self.alpha_res = nn.Parameter(torch.tensor(0.01))

        self.b_pre = nn.Parameter(torch.zeros(n_streams))
        self.b_post = nn.Parameter(torch.zeros(n_streams))
        eye = torch.eye(n_streams)
        self.b_res = nn.Parameter(4.0 * eye - 1.0 * (1.0 - eye))

    def compute_routing(
        self, h_streams: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, seq_len, n, d = h_streams.shape
        h_flat = self.in_norm(h_streams).reshape(bsz, seq_len, n * d)
        dyn = self.router(h_flat).float()

        pre_raw = self.alpha_pre * dyn[..., :n] + self.b_pre
        post_raw = self.alpha_post * dyn[..., n : 2 * n] + self.b_post
        res_raw = (self.alpha_res * dyn[..., 2 * n :]).view(bsz, seq_len, n, n) + self.b_res

        h_pre = torch.sigmoid(pre_raw)
        h_pre = h_pre / (h_pre.sum(dim=-1, keepdim=True) + 1e-6)
        h_post = 2.0 * torch.sigmoid(post_raw)
        h_res = sinkhorn_knopp(res_raw, n_iters=self.sinkhorn_iters)

        sub_in = torch.einsum("bln,blnd->bld", h_pre.to(h_streams.dtype), h_streams)
        return sub_in, h_res.to(h_streams.dtype), h_post.to(h_streams.dtype)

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


class ConformerConvModule(nn.Module):
    """Conformer local convolution block (used by arch='diff_conformer')."""

    def __init__(self, d_model: int, kernel_size: int = 7, dropout: float = 0.1):
        super().__init__()
        self.norm = RMSNorm(d_model)
        self.pw1 = nn.Linear(d_model, 2 * d_model)
        self.dw = nn.Conv1d(
            d_model, d_model, kernel_size=kernel_size, padding=kernel_size // 2, groups=d_model
        )
        self.post_norm = RMSNorm(d_model)
        self.pw2 = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, pad_mask_1d: torch.Tensor | None = None) -> torch.Tensor:
        h = F.glu(self.pw1(self.norm(x)), dim=-1)
        if pad_mask_1d is not None:
            mask = pad_mask_1d.unsqueeze(-1).to(dtype=h.dtype)
            h = h * mask
        h = self.dw(h.transpose(1, 2)).transpose(1, 2)
        if pad_mask_1d is not None:
            h = h * mask
        h = F.silu(self.post_norm(h))
        return self.drop(self.pw2(h))


def _make_norm(d_model: int, arch: str) -> nn.Module:
    return nn.LayerNorm(d_model) if arch == "vanilla" else RMSNorm(d_model)


def _make_ffn(d_model: int, dim_feedforward: int, dropout: float, arch: str) -> nn.Module:
    if arch == "vanilla":
        return nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model),
            nn.Dropout(dropout),
        )
    return SwiGLUFFN(d_model, dim_feedforward, dropout=dropout)


class MultiHeadAttention(nn.Module):
    """Standard SDPA Multi-Head Attention with optional RoPE, Gated Attn, and Value Residuals."""

    def __init__(
        self,
        d_model: int,
        nhead: int,
        dropout: float = 0.1,
        use_gate: bool = False,
        use_value_residual: bool = False,
    ):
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

        if use_gate:
            self.gate_proj = nn.Linear(d_model, d_model, bias=True)
            nn.init.xavier_uniform_(self.gate_proj.weight)
            nn.init.constant_(self.gate_proj.bias, 1.0)
        else:
            self.gate_proj = None

        self.v_res_logit = (
            nn.Parameter(torch.full((1, nhead, 1, 1), -1.0)) if use_value_residual else None
        )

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
        v1_residual: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None, torch.Tensor | None]:
        q = self._split_heads(self.q_proj(q_in))
        raw_v_new: torch.Tensor | None = None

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
            raw_v_new = v_new
            if self.v_res_logit is not None and v1_residual is not None:
                alpha = torch.sigmoid(self.v_res_logit).to(dtype=v_new.dtype)
                v_new = (1.0 - alpha) * v_new + alpha * v1_residual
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
        if self.gate_proj is not None:
            out = out * torch.sigmoid(self.gate_proj(q_in))
        return self.out_proj(out), new_kv, raw_v_new


class DiffMultiHeadAttention(nn.Module):
    """ICLR 2025 Differential Attention (arXiv:2410.05258) with optional ACL 2025 Value Residuals."""

    def __init__(
        self,
        d_model: int,
        nhead: int,
        dropout: float = 0.1,
        layer_idx: int = 0,
        use_value_residual: bool = False,
    ):
        super().__init__()
        if d_model % nhead != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by nhead ({nhead})")
        head_dim = d_model // nhead
        if head_dim % 4 != 0:
            raise ValueError(f"DiffAttention requires head_dim divisible by 4, got {head_dim}")
        self.d_model = d_model
        self.nhead = nhead
        self.head_dim = head_dim
        self.half_dim = head_dim // 2
        self.dropout = dropout

        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

        self.lambda_init = 0.8 - 0.6 * math.exp(-0.3 * float(layer_idx))
        self.lambda_q1 = nn.Parameter(torch.zeros(self.half_dim).normal_(mean=0.0, std=0.1))
        self.lambda_k1 = nn.Parameter(torch.zeros(self.half_dim).normal_(mean=0.0, std=0.1))
        self.lambda_q2 = nn.Parameter(torch.zeros(self.half_dim).normal_(mean=0.0, std=0.1))
        self.lambda_k2 = nn.Parameter(torch.zeros(self.half_dim).normal_(mean=0.0, std=0.1))
        self.subln = RMSNorm(head_dim, eps=1e-5)

        self.v_res_logit = (
            nn.Parameter(torch.full((1, nhead, 1, 1), -1.0)) if use_value_residual else None
        )

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        return x.view(bsz, seq_len, self.nhead, self.head_dim).transpose(1, 2)

    def _compute_lambda(self, dtype: torch.dtype) -> torch.Tensor:
        lam1 = torch.exp(torch.sum(self.lambda_q1.float() * self.lambda_k1.float()))
        lam2 = torch.exp(torch.sum(self.lambda_q2.float() * self.lambda_k2.float()))
        return (lam1 - lam2 + self.lambda_init).to(dtype=dtype)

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
        v1_residual: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None, torch.Tensor | None]:
        q_full = self._split_heads(self.q_proj(q_in))
        q1, q2 = q_full[..., : self.half_dim], q_full[..., self.half_dim :]
        raw_v_new: torch.Tensor | None = None

        if is_cross_attn:
            if past_kv is not None:
                k_full, v = past_kv
            else:
                assert kv_in is not None
                k_full = self._split_heads(self.k_proj(kv_in))
                v = self._split_heads(self.v_proj(kv_in))
            k1, k2 = k_full[..., : self.half_dim], k_full[..., self.half_dim :]
            new_kv = (k_full, v) if use_cache else None
        else:
            src = q_in if kv_in is None else kv_in
            k_new_full = self._split_heads(self.k_proj(src))
            v_new = self._split_heads(self.v_proj(src))
            raw_v_new = v_new
            if self.v_res_logit is not None and v1_residual is not None:
                alpha = torch.sigmoid(self.v_res_logit).to(dtype=v_new.dtype)
                v_new = (1.0 - alpha) * v_new + alpha * v1_residual
            k1_new, k2_new = k_new_full[..., : self.half_dim], k_new_full[..., self.half_dim :]
            if rope is not None:
                q1 = rope.apply(q1, offset=pos_offset)
                q2 = rope.apply(q2, offset=pos_offset)
                k1_new = rope.apply(k1_new, offset=pos_offset)
                k2_new = rope.apply(k2_new, offset=pos_offset)
            k_new_packed = torch.cat([k1_new, k2_new], dim=-1)
            if past_kv is not None:
                k_full = torch.cat([past_kv[0], k_new_packed], dim=2)
                v = torch.cat([past_kv[1], v_new], dim=2)
            else:
                k_full, v = k_new_packed, v_new
            k1, k2 = k_full[..., : self.half_dim], k_full[..., self.half_dim :]
            new_kv = (k_full, v) if use_cache else None

        drop_p = self.dropout if self.training else 0.0
        attn1 = F.scaled_dot_product_attention(
            q1, k1, v, attn_mask=attn_mask, dropout_p=drop_p, is_causal=is_causal
        )
        attn2 = F.scaled_dot_product_attention(
            q2, k2, v, attn_mask=attn_mask, dropout_p=drop_p, is_causal=is_causal
        )

        lam = self._compute_lambda(attn1.dtype)
        out = self.subln(attn1 - lam * attn2) * (1.0 - self.lambda_init)
        bsz, _, q_len, _ = out.shape
        out = out.transpose(1, 2).contiguous().view(bsz, q_len, self.d_model)
        return self.out_proj(out), new_kv, raw_v_new


class EncoderLayer(nn.Module):
    """Unified Encoder layer supporting all 6 architectures cleanly."""

    def __init__(
        self,
        d_model: int,
        nhead: int,
        dim_feedforward: int,
        dropout: float = 0.1,
        arch: str = "vanilla",
        layer_idx: int = 0,
        n_streams: int = 4,
        sinkhorn_iters: int = 4,
    ):
        super().__init__()
        self.arch = arch
        self.use_mhc = arch in ("mhc", "arabizinet")
        self.is_conformer = arch == "diff_conformer"

        if arch == "diff_conformer":
            half_ffn = max(128, dim_feedforward // 2)
            self.norm_ffn1 = RMSNorm(d_model)
            self.ffn1 = SwiGLUFFN(d_model, half_ffn, dropout=dropout)
            self.norm1 = RMSNorm(d_model)
            self.self_attn = DiffMultiHeadAttention(d_model, nhead, dropout=dropout, layer_idx=layer_idx)
            self.drop1 = nn.Dropout(dropout)
            self.conv_module = ConformerConvModule(d_model, kernel_size=7, dropout=dropout)
            self.norm2 = RMSNorm(d_model)
            self.ffn = SwiGLUFFN(d_model, half_ffn, dropout=dropout)
            self.final_norm = RMSNorm(d_model)
            return

        use_canon = arch in ("frontier", "arabizinet")
        self.canon_attn = Canon1D(d_model, kernel_size=5, causal=False) if use_canon else None
        self.norm1 = _make_norm(d_model, arch)
        if arch == "arabizinet":
            self.self_attn = DiffMultiHeadAttention(
                d_model,
                nhead,
                dropout=dropout,
                layer_idx=layer_idx,
                use_value_residual=(layer_idx > 0),
            )
        else:
            self.self_attn = MultiHeadAttention(
                d_model,
                nhead,
                dropout=dropout,
                use_gate=(arch == "frontier"),
                use_value_residual=(arch == "frontier" and layer_idx > 0),
            )
        self.drop1 = nn.Dropout(dropout)

        self.canon_ffn = Canon1D(d_model, kernel_size=5, causal=False) if use_canon else None
        self.norm2 = _make_norm(d_model, arch)
        self.ffn = _make_ffn(d_model, dim_feedforward, dropout, arch)

        if self.use_mhc:
            iters = 8 if arch == "mhc" else sinkhorn_iters
            self.mhc_attn = ManifoldHyperConnection(d_model, n_streams=n_streams, sinkhorn_iters=iters)
            self.mhc_ffn = ManifoldHyperConnection(d_model, n_streams=n_streams, sinkhorn_iters=iters)
        else:
            self.mhc_attn = None
            self.mhc_ffn = None

    def forward(
        self,
        x: torch.Tensor,
        src_keep_mask: torch.Tensor | None = None,
        src_mask_1d: torch.Tensor | None = None,
        rope: RotaryEmbedding | None = None,
        v1_residual: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if self.is_conformer:
            x = x + 0.5 * self.ffn1(self.norm_ffn1(x))
            h, _, _ = self.self_attn(
                self.norm1(x), attn_mask=src_keep_mask, is_causal=False, rope=rope, pos_offset=0
            )
            x = x + self.drop1(h)
            x = x + self.conv_module(x, pad_mask_1d=src_mask_1d)
            x = x + 0.5 * self.ffn(self.norm2(x))
            return self.final_norm(x), None

        if self.use_mhc:
            assert self.mhc_attn is not None and self.mhc_ffn is not None
            sub_in, h_res, h_post = self.mhc_attn.compute_routing(x)
            if self.canon_attn is not None:
                sub_in, _ = self.canon_attn(sub_in, pad_mask_1d=src_mask_1d)
            h, _, raw_v = self.self_attn(
                self.norm1(sub_in),
                attn_mask=src_keep_mask,
                is_causal=False,
                rope=rope,
                pos_offset=0,
                v1_residual=v1_residual,
            )
            x = self.mhc_attn.merge(x, h_res, h_post, self.drop1(h))

            sub_in, h_res, h_post = self.mhc_ffn.compute_routing(x)
            if self.canon_ffn is not None:
                sub_in, _ = self.canon_ffn(sub_in, pad_mask_1d=src_mask_1d)
            y = self.ffn(self.norm2(sub_in))
            x = self.mhc_ffn.merge(x, h_res, h_post, y)
            return x, raw_v

        if self.canon_attn is not None:
            x, _ = self.canon_attn(x, pad_mask_1d=src_mask_1d)
        h, _, raw_v = self.self_attn(
            self.norm1(x),
            attn_mask=src_keep_mask,
            is_causal=False,
            rope=rope,
            pos_offset=0,
            v1_residual=v1_residual,
        )
        x = x + self.drop1(h)
        if self.canon_ffn is not None:
            x, _ = self.canon_ffn(x, pad_mask_1d=src_mask_1d)
        x = x + self.ffn(self.norm2(x))
        return x, raw_v


class DecoderLayer(nn.Module):
    """Unified Decoder layer with exact KV-cache + causal Canon state cache across all 6 archs."""

    def __init__(
        self,
        d_model: int,
        nhead: int,
        dim_feedforward: int,
        dropout: float = 0.1,
        arch: str = "vanilla",
        layer_idx: int = 0,
        n_streams: int = 4,
        sinkhorn_iters: int = 4,
    ):
        super().__init__()
        self.arch = arch
        self.use_mhc = arch in ("mhc", "arabizinet")
        use_canon = arch in ("frontier", "arabizinet")
        use_diff = arch in ("diff_conformer", "arabizinet")

        self.canon_attn = Canon1D(d_model, kernel_size=4, causal=True) if use_canon else None
        self.norm1 = _make_norm(d_model, arch)
        if use_diff:
            self.self_attn = DiffMultiHeadAttention(
                d_model,
                nhead,
                dropout=dropout,
                layer_idx=layer_idx,
                use_value_residual=(arch == "arabizinet" and layer_idx > 0),
            )
            self.cross_attn = DiffMultiHeadAttention(
                d_model, nhead, dropout=dropout, layer_idx=layer_idx, use_value_residual=False
            )
        else:
            self.self_attn = MultiHeadAttention(
                d_model,
                nhead,
                dropout=dropout,
                use_gate=(arch == "frontier"),
                use_value_residual=(arch == "frontier" and layer_idx > 0),
            )
            self.cross_attn = MultiHeadAttention(
                d_model, nhead, dropout=dropout, use_gate=(arch == "frontier"), use_value_residual=False
            )
        self.drop1 = nn.Dropout(dropout)
        self.norm2 = _make_norm(d_model, arch)
        self.drop2 = nn.Dropout(dropout)

        self.canon_ffn = Canon1D(d_model, kernel_size=4, causal=True) if use_canon else None
        self.norm3 = _make_norm(d_model, arch)
        self.ffn = _make_ffn(d_model, dim_feedforward, dropout, arch)

        if self.use_mhc:
            iters = 8 if arch == "mhc" else sinkhorn_iters
            self.mhc_self = ManifoldHyperConnection(d_model, n_streams=n_streams, sinkhorn_iters=iters)
            self.mhc_cross = ManifoldHyperConnection(d_model, n_streams=n_streams, sinkhorn_iters=iters)
            self.mhc_ffn = ManifoldHyperConnection(d_model, n_streams=n_streams, sinkhorn_iters=iters)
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
        past_conv: tuple[torch.Tensor | None, torch.Tensor | None] | None = None,
        use_cache: bool = False,
        rope: RotaryEmbedding | None = None,
        pos_offset: int = 0,
        v1_residual: torch.Tensor | None = None,
    ) -> tuple[
        torch.Tensor,
        tuple[torch.Tensor, torch.Tensor] | None,
        tuple[torch.Tensor, torch.Tensor] | None,
        tuple[torch.Tensor | None, torch.Tensor | None] | None,
        torch.Tensor | None,
    ]:
        c_attn_prev = None if past_conv is None else past_conv[0]
        c_ffn_prev = None if past_conv is None else past_conv[1]
        c_attn_new = None
        c_ffn_new = None

        if self.use_mhc:
            assert self.mhc_self is not None and self.mhc_cross is not None and self.mhc_ffn is not None
            sub_in, h_res, h_post = self.mhc_self.compute_routing(x)
            if self.canon_attn is not None:
                sub_in, c_attn_new = self.canon_attn(sub_in, past_state=c_attn_prev, use_cache=use_cache)
            h, new_self_kv, raw_v = self.self_attn(
                self.norm1(sub_in),
                is_causal=is_causal,
                past_kv=past_self_kv,
                use_cache=use_cache,
                is_cross_attn=False,
                rope=rope,
                pos_offset=pos_offset,
                v1_residual=v1_residual,
            )
            x = self.mhc_self.merge(x, h_res, h_post, self.drop1(h))

            sub_in, h_res, h_post = self.mhc_cross.compute_routing(x)
            h, new_cross_kv, _ = self.cross_attn(
                self.norm2(sub_in),
                kv_in=memory,
                attn_mask=src_keep_mask,
                is_causal=False,
                past_kv=past_cross_kv,
                use_cache=use_cache,
                is_cross_attn=True,
            )
            x = self.mhc_cross.merge(x, h_res, h_post, self.drop2(h))

            sub_in, h_res, h_post = self.mhc_ffn.compute_routing(x)
            if self.canon_ffn is not None:
                sub_in, c_ffn_new = self.canon_ffn(sub_in, past_state=c_ffn_prev, use_cache=use_cache)
            y = self.ffn(self.norm3(sub_in))
            x = self.mhc_ffn.merge(x, h_res, h_post, y)
            new_conv = (c_attn_new, c_ffn_new) if (use_cache and self.canon_attn is not None) else None
            return x, new_self_kv, new_cross_kv, new_conv, raw_v

        if self.canon_attn is not None:
            x, c_attn_new = self.canon_attn(x, past_state=c_attn_prev, use_cache=use_cache)
        h, new_self_kv, raw_v = self.self_attn(
            self.norm1(x),
            is_causal=is_causal,
            past_kv=past_self_kv,
            use_cache=use_cache,
            is_cross_attn=False,
            rope=rope,
            pos_offset=pos_offset,
            v1_residual=v1_residual,
        )
        x = x + self.drop1(h)

        h, new_cross_kv, _ = self.cross_attn(
            self.norm2(x),
            kv_in=memory,
            attn_mask=src_keep_mask,
            is_causal=False,
            past_kv=past_cross_kv,
            use_cache=use_cache,
            is_cross_attn=True,
        )
        x = x + self.drop2(h)

        if self.canon_ffn is not None:
            x, c_ffn_new = self.canon_ffn(x, past_state=c_ffn_prev, use_cache=use_cache)
        x = x + self.ffn(self.norm3(x))
        new_conv = (c_attn_new, c_ffn_new) if (use_cache and self.canon_attn is not None) else None
        return x, new_self_kv, new_cross_kv, new_conv, raw_v


class CharTransformer(nn.Module):
    """Unified Character-level Seq2Seq supporting vanilla, modern, frontier, mhc, diff_conformer, and arabizinet."""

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
        sinkhorn_iters: int = 4,
        reverse_target: bool = False,
        src_itos: Sequence[str] | None = None,
    ):
        super().__init__()
        if arch not in VALID_ARCHS:
            raise ValueError(f"Unsupported arch='{arch}'. Choose one of {VALID_ARCHS}.")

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
            "sinkhorn_iters": sinkhorn_iters,
            "reverse_target": reverse_target,
        }
        self.d_model = d_model
        self.emb_scale = math.sqrt(d_model)

        self.src_embed = nn.Embedding(src_vocab_size, d_model, padding_idx=PAD_ID)
        self.tgt_embed = nn.Embedding(tgt_vocab_size, d_model, padding_idx=PAD_ID)

        if arch == "arabizinet":
            self.char_type_embed = nn.Embedding(10, d_model, padding_idx=0)
            nn.init.normal_(self.char_type_embed.weight, mean=0.0, std=0.02)
            with torch.no_grad():
                self.char_type_embed.weight[0].zero_()
            lut = (
                build_char_type_lut(src_itos)
                if src_itos is not None and len(src_itos) == src_vocab_size
                else torch.zeros(src_vocab_size, dtype=torch.long)
            )
            self.register_buffer("char_type_lut", lut, persistent=True)
        else:
            self.char_type_embed = None
            self.char_type_lut = None

        if arch in ("diff_conformer", "arabizinet"):
            self.pos_enc = None
            self.rope = RotaryEmbedding((d_model // nhead) // 2, max_len=max_len)
        elif arch in ("modern", "frontier", "mhc"):
            self.pos_enc = None
            self.rope = RotaryEmbedding(d_model // nhead, max_len=max_len)
        else:
            self.pos_enc = SinusoidalPositionalEncoding(d_model, max_len=max_len)
            self.rope = None

        self.phonetic_stem = (
            MultiScalePhoneticStem(d_model, dropout=dropout) if arch in ("mhc", "arabizinet") else None
        )
        self.embed_drop = nn.Dropout(dropout)

        self.encoder_layers = nn.ModuleList(
            [
                EncoderLayer(
                    d_model,
                    nhead,
                    dim_feedforward,
                    dropout,
                    arch=arch,
                    layer_idx=i,
                    n_streams=n_streams,
                    sinkhorn_iters=sinkhorn_iters,
                )
                for i in range(num_encoder_layers)
            ]
        )
        self.encoder_norm = _make_norm(d_model, arch)
        self.ctc_head = (
            nn.Linear(d_model, tgt_vocab_size) if arch in ("diff_conformer", "arabizinet") else None
        )

        self.decoder_layers = nn.ModuleList(
            [
                DecoderLayer(
                    d_model,
                    nhead,
                    dim_feedforward,
                    dropout,
                    arch=arch,
                    layer_idx=i,
                    n_streams=n_streams,
                    sinkhorn_iters=sinkhorn_iters,
                )
                for i in range(num_decoder_layers)
            ]
        )
        self.decoder_norm = _make_norm(d_model, arch)
        self.lm_head = nn.Linear(d_model, tgt_vocab_size)

        self._init_parameters()

    def _init_parameters(self) -> None:
        skip = ("canon_", "gate_proj", "v_res_logit", "mhc_", "phonetic_stem", "lambda_", "char_type_embed")
        for name, p in self.named_parameters():
            if any(s in name for s in skip):
                continue
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def encode(self, src_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        src_mask_1d = src_ids != PAD_ID
        src_keep_mask = src_mask_1d.unsqueeze(1).unsqueeze(2)
        x = self.src_embed(src_ids) * self.emb_scale
        if self.char_type_embed is not None and self.char_type_lut is not None:
            x = x + self.char_type_embed(self.char_type_lut[src_ids])
        if self.pos_enc is not None:
            x = self.pos_enc(x, offset=0)
        if self.phonetic_stem is not None:
            x = self.phonetic_stem(x, src_mask_1d)
        x = self.embed_drop(x)

        v1_enc: torch.Tensor | None = None
        if self.arch in ("mhc", "arabizinet"):
            h = x.unsqueeze(2).expand(-1, -1, self.n_streams, -1).contiguous()
            for i, layer in enumerate(self.encoder_layers):
                h, raw_v = layer(
                    h,
                    src_keep_mask=src_keep_mask,
                    src_mask_1d=src_mask_1d,
                    rope=self.rope,
                    v1_residual=v1_enc,
                )
                if i == 0:
                    v1_enc = raw_v
            x = h.mean(dim=2)
        else:
            for i, layer in enumerate(self.encoder_layers):
                x, raw_v = layer(
                    x,
                    src_keep_mask=src_keep_mask,
                    src_mask_1d=src_mask_1d,
                    rope=self.rope,
                    v1_residual=v1_enc,
                )
                if i == 0:
                    v1_enc = raw_v
        return self.encoder_norm(x), src_keep_mask

    def decode(
        self,
        tgt_ids: torch.Tensor,
        memory: torch.Tensor | None,
        src_keep_mask: torch.Tensor | None,
        past_self_kvs: list | None = None,
        past_cross_kvs: list | None = None,
        past_convs: list | None = None,
        use_cache: bool = False,
        pos_offset: int = 0,
    ) -> tuple[torch.Tensor, list | None, list | None, list | None]:
        x = self.tgt_embed(tgt_ids) * self.emb_scale
        if self.pos_enc is not None:
            x = self.pos_enc(x, offset=pos_offset)
        x = self.embed_drop(x)
        is_causal = tgt_ids.size(1) > 1

        new_self_kvs = [] if use_cache else None
        new_cross_kvs = [] if use_cache else None
        new_convs = [] if use_cache else None
        v1_dec: torch.Tensor | None = None

        use_mhc = self.arch in ("mhc", "arabizinet")
        state = x.unsqueeze(2).expand(-1, -1, self.n_streams, -1).contiguous() if use_mhc else x

        for i, layer in enumerate(self.decoder_layers):
            p_self = None if past_self_kvs is None else past_self_kvs[i]
            p_cross = None if past_cross_kvs is None else past_cross_kvs[i]
            p_conv = None if past_convs is None else past_convs[i]
            state, ns, nc, nconv, raw_v = layer(
                state,
                memory=memory,
                src_keep_mask=src_keep_mask,
                is_causal=is_causal,
                past_self_kv=p_self,
                past_cross_kv=p_cross,
                past_conv=p_conv,
                use_cache=use_cache,
                rope=self.rope,
                pos_offset=pos_offset,
                v1_residual=v1_dec,
            )
            if i == 0:
                v1_dec = raw_v
            if use_cache:
                assert new_self_kvs is not None and new_cross_kvs is not None and new_convs is not None
                new_self_kvs.append(ns)
                new_cross_kvs.append(nc)
                new_convs.append(nconv)

        out = state.mean(dim=2) if use_mhc else state
        logits = self.lm_head(self.decoder_norm(out))
        return logits, new_self_kvs, new_cross_kvs, new_convs

    def forward(self, src_ids: torch.Tensor, tgt_in_ids: torch.Tensor) -> torch.Tensor:
        memory, src_keep_mask = self.encode(src_ids)
        logits, _, _, _ = self.decode(tgt_in_ids, memory, src_keep_mask, use_cache=False, pos_offset=0)
        return logits

    def forward_with_ctc(
        self, src_ids: torch.Tensor, tgt_in_ids: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        memory, src_keep_mask = self.encode(src_ids)
        logits, _, _, _ = self.decode(tgt_in_ids, memory, src_keep_mask, use_cache=False, pos_offset=0)
        ctc_logits = self.ctc_head(memory) if self.ctc_head is not None else None
        return logits, ctc_logits


def apply_repetition_guard(
    scores: torch.Tensor,
    seq_history: torch.Tensor,
    max_repeat_char: int = 10,
    no_repeat_ngram: int = 20,
    max_ngram_occ: int = 2,
) -> torch.Tensor:
    """Vectorized GPU-safe anti-repetition guard preventing infinite char & phrase loops.

    Calibrated on 20k real gold rows of val_clean.csv:
      - `max_repeat_char=10`: caps runs of >10 identical chars (0.03% gold overlap; kills `يااااا...(800x)`).
      - `no_repeat_ngram=20, max_ngram_occ=2`: allows legitimate 2x phrases while blocking 3rd repeats
        and ALL periodic loops of any period (0.66% gold overlap; kills `التحكم في التحكم في...`).
    """
    if seq_history.numel() == 0:
        return scores
    orig_shape = scores.shape
    vocab_size = orig_shape[-1]
    flat_scores = scores.reshape(-1, vocab_size)
    flat_seq = seq_history.reshape(-1, seq_history.size(-1))
    cur_len = flat_seq.size(1)

    if max_repeat_char > 0 and cur_len >= max_repeat_char:
        tail = flat_seq[:, -max_repeat_char:]
        last_tok = tail[:, -1:]
        all_same = (tail == last_tok).all(dim=-1)
        valid_tok = (last_tok.squeeze(-1) != PAD_ID) & (last_tok.squeeze(-1) != EOS_ID)
        ban = (all_same & valid_tok).unsqueeze(-1)
        cur_val = flat_scores.gather(1, last_tok)
        new_val = torch.where(ban, torch.full_like(cur_val, -1e9), cur_val)
        flat_scores = flat_scores.scatter(1, last_tok, new_val)

    if no_repeat_ngram > 1 and max_ngram_occ > 0 and cur_len >= no_repeat_ngram:
        n = no_repeat_ngram
        prefix_len = n - 1
        windows = flat_seq.unfold(1, n, 1)  # (N, W, n)
        cur_prefix = flat_seq[:, -prefix_len:].unsqueeze(1)  # (N, 1, n-1)
        matches = (windows[:, :, :-1] == cur_prefix).all(dim=-1)  # (N, W)
        next_toks = windows[:, :, -1]  # (N, W)
        counts = torch.zeros((flat_scores.size(0), vocab_size), dtype=torch.int32, device=flat_scores.device)
        counts.scatter_add_(1, next_toks, matches.to(torch.int32))
        counts[:, PAD_ID] = 0
        counts[:, EOS_ID] = 0
        flat_scores = flat_scores.masked_fill(counts >= max_ngram_occ, -1e9)

    return flat_scores.view(orig_shape)


@torch.inference_mode()
def greedy_decode(
    model: CharTransformer,
    src_ids: torch.Tensor,
    max_new_tokens: int | None = None,
    length_ratio_cap: float = 1.6,
    min_extra_tokens: int = 24,
    amp_dtype: torch.dtype | None = None,
    max_repeat_char: int = 10,
    no_repeat_ngram: int = 20,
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
        past_convs = None

        for step in range(max_new_tokens):
            logits, past_self_kvs, past_cross_kvs, past_convs = model.decode(
                next_token,
                memory=memory if step == 0 else None,
                src_keep_mask=src_keep_mask,
                past_self_kvs=past_self_kvs,
                past_cross_kvs=past_cross_kvs,
                past_convs=past_convs,
                use_cache=True,
                pos_offset=step,
            )
            step_logits = logits[:, -1, :].float()
            step_logits[:, PAD_ID] = -1e9
            step_logits[:, BOS_ID] = -1e9
            if step > 0 and (max_repeat_char > 0 or no_repeat_ngram > 1):
                step_logits = apply_repetition_guard(
                    step_logits,
                    generated[:, :step],
                    max_repeat_char=max_repeat_char,
                    no_repeat_ngram=no_repeat_ngram,
                )
            pred = step_logits.argmax(dim=-1)
            pred = torch.where(finished, torch.full_like(pred, EOS_ID), pred)
            generated[:, step] = pred
            finished |= pred == EOS_ID
            if bool(finished.all()):
                generated = generated[:, : step + 1]
                break
            next_token = pred.unsqueeze(1)

    return generated.cpu().tolist()


@torch.inference_mode()
def beam_search_nbest(
    model: CharTransformer,
    src_ids: torch.Tensor,
    beam_size: int = 5,
    length_penalty: float = 0.6,
    max_new_tokens: int | None = None,
    length_ratio_cap: float = 1.6,
    min_extra_tokens: int = 24,
    amp_dtype: torch.dtype | None = None,
    max_repeat_char: int = 10,
    no_repeat_ngram: int = 20,
) -> tuple[list[list[list[int]]], list[list[float]]]:
    """Return top-K beam token sequences and their length-normalized log-prob scores per item."""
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
        logits0, self_kvs0, cross_kvs0, convs0 = model.decode(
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

        def _expand_convs(conv_list):
            if conv_list is None:
                return None
            expanded = []
            for item in conv_list:
                if item is None:
                    expanded.append(None)
                else:
                    c1, c2 = item
                    e1 = (
                        c1.unsqueeze(1).expand(bsz, beam_size, -1, -1).reshape(bsz * beam_size, c1.size(1), c1.size(2)).contiguous()
                        if c1 is not None
                        else None
                    )
                    e2 = (
                        c2.unsqueeze(1).expand(bsz, beam_size, -1, -1).reshape(bsz * beam_size, c2.size(1), c2.size(2)).contiguous()
                        if c2 is not None
                        else None
                    )
                    expanded.append((e1, e2))
            return expanded

        past_self_kvs = _expand_kv(self_kvs0)
        past_cross_kvs = _expand_kv(cross_kvs0)
        past_convs = _expand_convs(convs0)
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

            logits, past_self_kvs, past_cross_kvs, past_convs = model.decode(
                next_token,
                memory=None,
                src_keep_mask=src_keep_mask_exp,
                past_self_kvs=past_self_kvs,
                past_cross_kvs=past_cross_kvs,
                past_convs=past_convs,
                use_cache=True,
                pos_offset=step,
            )
            log_probs = F.log_softmax(logits[:, -1, :].float(), dim=-1).view(bsz, beam_size, vocab_size)
            log_probs[:, :, PAD_ID] = -1e9
            log_probs[:, :, BOS_ID] = -1e9
            if max_repeat_char > 0 or no_repeat_ngram > 1:
                log_probs = apply_repetition_guard(
                    log_probs,
                    sequences,
                    max_repeat_char=max_repeat_char,
                    no_repeat_ngram=no_repeat_ngram,
                )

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
            if past_convs is not None:
                past_convs = [
                    None
                    if item is None
                    else (
                        item[0].index_select(0, reorder_idx) if item[0] is not None else None,
                        item[1].index_select(0, reorder_idx) if item[1] is not None else None,
                    )
                    for item in past_convs
                ]

            next_token = torch.where(finished, torch.full_like(chosen_token, EOS_ID), chosen_token)
            next_token = next_token.reshape(bsz * beam_size, 1)

        final_norm_scores = beam_scores / (lengths.clamp(min=1.0) ** length_penalty)
        order = final_norm_scores.argsort(dim=-1, descending=True)
        sorted_scores = final_norm_scores.gather(1, order)
        sorted_seqs = sequences.gather(1, order.unsqueeze(-1).expand(-1, -1, sequences.size(-1)))

    return sorted_seqs.cpu().tolist(), sorted_scores.cpu().tolist()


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
    max_repeat_char: int = 10,
    no_repeat_ngram: int = 20,
) -> list[list[int]]:
    if beam_size <= 1:
        return greedy_decode(
            model,
            src_ids,
            max_new_tokens=max_new_tokens,
            length_ratio_cap=length_ratio_cap,
            min_extra_tokens=min_extra_tokens,
            amp_dtype=amp_dtype,
            max_repeat_char=max_repeat_char,
            no_repeat_ngram=no_repeat_ngram,
        )
    nbest_seqs, _ = beam_search_nbest(
        model,
        src_ids,
        beam_size=beam_size,
        length_penalty=length_penalty,
        max_new_tokens=max_new_tokens,
        length_ratio_cap=length_ratio_cap,
        min_extra_tokens=min_extra_tokens,
        amp_dtype=amp_dtype,
        max_repeat_char=max_repeat_char,
        no_repeat_ngram=no_repeat_ngram,
    )
    return [beams[0] for beams in nbest_seqs]


@torch.inference_mode()
def score_target_sequences(
    model: CharTransformer,
    src_vocab: CharVocab,
    tgt_vocab: CharVocab,
    src_texts: Sequence[str],
    tgt_texts: Sequence[str],
    length_penalty: float = 0.6,
    batch_size: int = 128,
    amp_dtype: torch.dtype | None = None,
) -> list[float]:
    """Compute length-normalized log-prob scores for (src, tgt) pairs (used in L2R+R2L reranking)."""
    assert len(src_texts) == len(tgt_texts)
    if not src_texts:
        return []
    device = next(model.parameters()).device
    if amp_dtype is None and device.type == "cuda":
        native_bf16 = torch.cuda.get_device_capability(device)[0] >= 8 and torch.cuda.is_bf16_supported()
        amp_dtype = torch.bfloat16 if native_bf16 else torch.float16
    use_amp = amp_dtype is not None and device.type == "cuda"
    reverse = getattr(model, "reverse_target", False)

    scores: list[float] = []
    for start in range(0, len(src_texts), batch_size):
        s_batch = src_texts[start : start + batch_size]
        t_batch = tgt_texts[start : start + batch_size]
        s_enc = [src_vocab.encode(s, add_eos=True) for s in s_batch]
        t_enc = [tgt_vocab.encode(t[::-1] if reverse else t, add_bos=True, add_eos=True) for t in t_batch]
        max_s = max(len(x) for x in s_enc)
        max_t = max(len(x) - 1 for x in t_enc)

        src = torch.full((len(s_enc), max_s), PAD_ID, dtype=torch.long, device=device)
        tgt_in = torch.full((len(t_enc), max_t), PAD_ID, dtype=torch.long, device=device)
        tgt_out = torch.full((len(t_enc), max_t), PAD_ID, dtype=torch.long, device=device)
        for i, (se, te) in enumerate(zip(s_enc, t_enc)):
            src[i, : len(se)] = torch.tensor(se, dtype=torch.long, device=device)
            t_t = torch.tensor(te, dtype=torch.long, device=device)
            tgt_in[i, : len(te) - 1] = t_t[:-1]
            tgt_out[i, : len(te) - 1] = t_t[1:]

        amp_ctx = torch.amp.autocast(device_type="cuda", dtype=amp_dtype) if use_amp else nullcontext()
        with amp_ctx:
            logits = model(src, tgt_in)
            log_probs = F.log_softmax(logits.float(), dim=-1)
            tok_lp = log_probs.gather(-1, tgt_out.unsqueeze(-1)).squeeze(-1)
            mask = ((tgt_out != PAD_ID) & (tgt_out != UNK_ID)).float()
            seq_lp = (tok_lp * mask).sum(dim=-1)
            if getattr(tgt_vocab, "is_bpe", False):
                # Normalize BPE log-likelihood by character length so Char and BPE
                # exact sequence log-probabilities live on the same numerical scale.
                char_lens = torch.tensor(
                    [max(1.0, float(len(t) + 1)) for t in t_batch],
                    dtype=torch.float32,
                    device=device,
                )
                norm_lp = seq_lp / (char_lens**length_penalty)
            else:
                seq_len = mask.sum(dim=-1).clamp(min=1.0)
                norm_lp = seq_lp / (seq_len**length_penalty)
            scores.extend(norm_lp.cpu().tolist())
    return scores


def is_already_arabic(text: str) -> bool:
    """Return True if a line is pure Arabic or overwhelmingly Arabic (>=75% Arabic letters).

    Prevents already-Arabic paragraphs containing an embedded acronym (e.g. 'EEAC', 'GPS')
    from turning into <unk> tokens when passed to a Franco-trained encoder.
    """
    ar_n = len(ARABIC_LETTER.findall(text))
    if ar_n == 0:
        return False
    lat_n = len(LATIN_LETTER.findall(text))
    return lat_n == 0 or ar_n >= 3 * lat_n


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
    cfg = dict(ckpt["config"])
    if cfg.get("arch") == "arabizinet":
        cfg["src_itos"] = src_vocab.itos
    model = CharTransformer(**cfg).to(device)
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
    max_repeat_char: int = 10,
    no_repeat_ngram: int = 20,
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
                model,
                src_tensor,
                beam_size=beam_size,
                length_penalty=length_penalty,
                amp_dtype=amp_dtype,
                max_repeat_char=max_repeat_char,
                no_repeat_ngram=no_repeat_ngram,
            )
        else:
            pred_ids = greedy_decode(
                model,
                src_tensor,
                amp_dtype=amp_dtype,
                max_repeat_char=max_repeat_char,
                no_repeat_ngram=no_repeat_ngram,
            )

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
    """Team-standard inference entry point (README rule 5)."""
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
