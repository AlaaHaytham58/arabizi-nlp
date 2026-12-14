"""Training, evaluation, and decoding experiments for ArabiziNet-2026 & Character Seq2Seq baselines.

Student C deliverable. Unified trainer for all 6 architectures:
  vanilla | modern | frontier | mhc | diff_conformer | arabizinet (default)

Examples (run from the `arabizi-nlp/` repo root):
  # 1) Fast 16-example overfit sanity check (L2R or R2L):
  python -X utf8 src/train_char_transformer.py --overfit-test --arch arabizinet
  python -X utf8 src/train_char_transformer.py --overfit-test --arch arabizinet --reverse-target

  # 2) Controlled 50k bake-off of ArabiziNet-2026 (~15 min on A100-80GB):
  python -X utf8 src/train_char_transformer.py \
      --train data/train_clean.csv --val data/val_clean.csv \
      --arch arabizinet --max-train-rows 50000 --epochs 15 \
      --d-model 256 --layers 4 --nhead 4 --ffn-dim 1024 --ctc-weight 0.15 \
      --max-tokens 32768 --eval-batch-size 128 --avg-top-k 3 \
      --cache-dir /content/cache_50k \
      --run-name bakeoff_50k_arabizinet --out-dir models

  # 3) Full 3.91M-row ArabiziNet-2026 (L2R, asymmetric 8+4 or symmetric 6+6):
  python -X utf8 src/train_char_transformer.py \
      --train data/train_clean.csv --val data/val_clean.csv --val-raw data/val.csv \
      --arch arabizinet --max-train-rows 0 --min-freq 20 --epochs 4 \
      --d-model 512 --enc-layers 6 --dec-layers 6 --nhead 8 --ffn-dim 2048 \
      --dropout 0.1 --ctc-weight 0.15 \
      --max-tokens 32768 --grad-accum 2 --eval-batch-size 128 --eval-every 2500 --avg-top-k 5 \
      --cache-dir /content/cache_char_full \
      --run-name arabizinet_full_512_l2r --out-dir models

  # 4) Full 3.91M-row R2L companion model (for L2R+R2L bidirectional reranking & MBR):
  python -X utf8 src/train_char_transformer.py \
      --train data/train_clean.csv --val data/val_clean.csv \
      --arch arabizinet --reverse-target --max-train-rows 0 --min-freq 20 --epochs 4 \
      --d-model 512 --enc-layers 6 --dec-layers 6 --nhead 8 --ffn-dim 2048 \
      --max-tokens 32768 --grad-accum 2 --eval-batch-size 128 --eval-every 2500 --avg-top-k 3 \
      --cache-dir /content/cache_char_full_r2l \
      --run-name arabizinet_full_512_r2l --out-dir models

  # 5) Decoding comparison (greedy vs beam=5 on 20k clean + raw val):
  python -X utf8 src/train_char_transformer.py --eval-only \
      --checkpoint models/arabizinet_full_512_l2r_best.pt \
      --val data/val_clean.csv --val-raw data/val.csv \
      --beam-size 5 --eval-batch-size 128 --run-name arabizinet_full_beam5
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import copy
import csv
import json
import math
from pathlib import Path
import random
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Sampler

try:
    from char_transformer import (
        BOS_ID,
        EOS_ID,
        PAD_ID,
        VALID_ARCHS,
        BPEVocab,
        CharTransformer,
        CharVocab,
        average_checkpoints,
        load_checkpoint,
        save_checkpoint,
        translate_sentences,
    )
    from metrics import ENGINE as METRICS_ENGINE, score
except ImportError:
    from src.char_transformer import (
        BOS_ID,
        EOS_ID,
        PAD_ID,
        VALID_ARCHS,
        BPEVocab,
        CharTransformer,
        CharVocab,
        average_checkpoints,
        load_checkpoint,
        save_checkpoint,
        translate_sentences,
    )
    from src.metrics import ENGINE as METRICS_ENGINE, score

csv.field_size_limit(10**9)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_amp_dtype(device: torch.device) -> tuple[torch.dtype | None, bool]:
    """Use native bfloat16 on Ampere+ (A100/L4/4090) and native float16 + GradScaler on T4/V100."""
    if device.type != "cuda":
        return None, False
    native_bf16 = torch.cuda.get_device_capability(device)[0] >= 8 and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if native_bf16 else torch.float16
    return amp_dtype, (amp_dtype == torch.float16)


def load_val_sample(val_path: Path, sample_size: int = 20000, seed: int = 42) -> tuple[list[str], list[str]]:
    """Load the team-standard validation benchmark (keep_default_na=False, seed=42)."""
    df = pd.read_csv(val_path, usecols=["franco", "egyptian"], keep_default_na=False)
    if sample_size > 0 and len(df) > sample_size:
        df = df.sample(n=sample_size, random_state=seed).reset_index(drop=True)
    return df["franco"].tolist(), df["egyptian"].tolist()


class CompactSeq2SeqDataset(Dataset):
    """Memory-efficient flat uint16 storage for millions of Franco -> Arabic rows.

    All 3.91M rows occupy ~2.4 GB total RAM instead of 15-25 GB as Python lists,
    and can be cached to disk as .npy files so subsequent runs load in ~2 seconds.
    """

    def __init__(
        self,
        src_data: np.ndarray,
        src_offsets: np.ndarray,
        tgt_data: np.ndarray,
        tgt_offsets: np.ndarray,
    ):
        self.src_data = src_data
        self.src_offsets = src_offsets
        self.tgt_data = tgt_data
        self.tgt_offsets = tgt_offsets
        self.n = len(src_offsets) - 1
        src_lens = np.diff(src_offsets)
        tgt_lens = np.diff(tgt_offsets)
        self.lengths = np.maximum(src_lens, tgt_lens).astype(np.int32)

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, idx: int) -> tuple[np.ndarray, np.ndarray]:
        s0, s1 = int(self.src_offsets[idx]), int(self.src_offsets[idx + 1])
        t0, t1 = int(self.tgt_offsets[idx]), int(self.tgt_offsets[idx + 1])
        return self.src_data[s0:s1], self.tgt_data[t0:t1]

    def save(self, cache_dir: Path, src_vocab: CharVocab, tgt_vocab: CharVocab, meta: dict) -> None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        np.save(cache_dir / "src_data.npy", self.src_data)
        np.save(cache_dir / "src_offsets.npy", self.src_offsets)
        np.save(cache_dir / "tgt_data.npy", self.tgt_data)
        np.save(cache_dir / "tgt_offsets.npy", self.tgt_offsets)
        with (cache_dir / "vocab_meta.json").open("w", encoding="utf-8") as f:
            json.dump(
                {"src_vocab": src_vocab.to_dict(), "tgt_vocab": tgt_vocab.to_dict(), "meta": meta},
                f,
                ensure_ascii=False,
            )

    @classmethod
    def load(cls, cache_dir: Path) -> tuple["CompactSeq2SeqDataset", CharVocab, CharVocab, dict]:
        src_data = np.load(cache_dir / "src_data.npy")
        src_offsets = np.load(cache_dir / "src_offsets.npy")
        tgt_data = np.load(cache_dir / "tgt_data.npy")
        tgt_offsets = np.load(cache_dir / "tgt_offsets.npy")
        with (cache_dir / "vocab_meta.json").open("r", encoding="utf-8") as f:
            blob = json.load(f)
        ds = cls(src_data, src_offsets, tgt_data, tgt_offsets)
        return ds, CharVocab.from_dict(blob["src_vocab"]), CharVocab.from_dict(blob["tgt_vocab"]), blob["meta"]


def compute_aux_ctc_loss(
    ctc_logits: torch.Tensor,
    src_ids: torch.Tensor,
    tgt_out: torch.Tensor,
) -> torch.Tensor | None:
    """Compute monotonic auxiliary CTC loss on encoder outputs (blank=PAD_ID)."""
    src_lens = (src_ids != PAD_ID).sum(dim=1)
    tgt_valid_mask = (tgt_out != PAD_ID) & (tgt_out != EOS_ID)
    tgt_lens = tgt_valid_mask.sum(dim=1)
    keep = (src_lens >= tgt_lens) & (tgt_lens > 0)
    if not bool(keep.any()):
        return None
    log_probs = F.log_softmax(ctc_logits[keep].float(), dim=-1).transpose(0, 1)  # (S, B_v, V)
    flat_targets = tgt_out[keep][tgt_valid_mask[keep]]
    return F.ctc_loss(
        log_probs,
        flat_targets,
        src_lens[keep],
        tgt_lens[keep],
        blank=PAD_ID,
        reduction="mean",
        zero_infinity=True,
    )


def build_compact_dataset(
    csv_path: Path,
    max_rows: int = 0,
    min_freq: int = 5,
    vocab_sample_rows: int = 500000,
    src_vocab: CharVocab | BPEVocab | None = None,
    tgt_vocab: CharVocab | BPEVocab | None = None,
    reverse_target: bool = False,
    bpe_vocab_size: int = 0,
) -> tuple[CompactSeq2SeqDataset, CharVocab | BPEVocab, CharVocab | BPEVocab]:
    """Stream CSV into compact flat uint16 arrays (character-level or BPE subword-level)."""
    t0 = time.time()

    if src_vocab is None or tgt_vocab is None:
        limit = max_rows if max_rows > 0 else vocab_sample_rows
        if bpe_vocab_size > 0:
            src_samples: list[str] = []
            tgt_samples: list[str] = []
            scanned = 0
            with csv_path.open("r", encoding="utf-8", newline="") as f:
                reader = csv.DictReader(f)
                for scanned, row in enumerate(reader, 1):
                    fr = row["franco"]
                    ar = row["egyptian"]
                    if fr and ar:
                        src_samples.append(fr)
                        tgt_samples.append(ar[::-1] if reverse_target else ar)
                    if limit > 0 and scanned >= limit:
                        break
            src_vocab = BPEVocab.build(src_samples, vocab_size=bpe_vocab_size, min_freq=min_freq)
            tgt_vocab = BPEVocab.build(tgt_samples, vocab_size=bpe_vocab_size, min_freq=min_freq)
            del src_samples, tgt_samples
            print(
                f"[vocab-bpe] src={len(src_vocab)} subwords, tgt={len(tgt_vocab)} subwords "
                f"(target={bpe_vocab_size}, min_freq={min_freq}, scanned {scanned:,} rows in {time.time() - t0:.1f}s)"
            )
        else:
            from collections import Counter

            src_counts: Counter[str] = Counter()
            tgt_counts: Counter[str] = Counter()
            scanned = 0
            with csv_path.open("r", encoding="utf-8", newline="") as f:
                reader = csv.DictReader(f)
                for scanned, row in enumerate(reader, 1):
                    src_counts.update(row["franco"])
                    tgt_counts.update(row["egyptian"])
                    if limit > 0 and scanned >= limit:
                        break

            src_chars = sorted(ch for ch, c in src_counts.items() if c >= min_freq)
            tgt_chars = sorted(ch for ch, c in tgt_counts.items() if c >= min_freq)
            src_vocab = CharVocab(["<pad>", "<bos>", "<eos>", "<unk>"] + src_chars)
            tgt_vocab = CharVocab(["<pad>", "<bos>", "<eos>", "<unk>"] + tgt_chars)
            print(
                f"[vocab] src={len(src_vocab)} chars, tgt={len(tgt_vocab)} chars "
                f"(min_freq={min_freq}, scanned {scanned:,} rows in {time.time() - t0:.1f}s)"
            )

    use_bpe = bool(getattr(src_vocab, "is_bpe", False) or getattr(tgt_vocab, "is_bpe", False))
    src_chunks: list[np.ndarray] = []
    tgt_chunks: list[np.ndarray] = []
    src_lens: list[int] = []
    tgt_lens: list[int] = []
    flush_every = 50000
    row_count = 0
    t1 = time.time()

    if use_bpe:
        fr_buf: list[str] = []
        ar_buf: list[str] = []

        def _flush_bpe() -> None:
            if not fr_buf:
                return
            if getattr(src_vocab, "is_bpe", False):
                s_batch = src_vocab.encode_batch(fr_buf, add_eos=True)
            else:
                s_batch = [src_vocab.encode(s, add_eos=True) for s in fr_buf]
            if getattr(tgt_vocab, "is_bpe", False):
                t_batch = tgt_vocab.encode_batch(ar_buf, add_bos=True, add_eos=True)
            else:
                t_batch = [tgt_vocab.encode(t, add_bos=True, add_eos=True) for t in ar_buf]

            flat_s: list[int] = []
            flat_t: list[int] = []
            for s_ids, t_ids in zip(s_batch, t_batch):
                flat_s.extend(s_ids)
                flat_t.extend(t_ids)
                src_lens.append(len(s_ids))
                tgt_lens.append(len(t_ids))
            src_chunks.append(np.asarray(flat_s, dtype=np.uint16))
            tgt_chunks.append(np.asarray(flat_t, dtype=np.uint16))
            fr_buf.clear()
            ar_buf.clear()

        with csv_path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                if max_rows > 0 and row_count >= max_rows:
                    break
                fr = row["franco"]
                ar = row["egyptian"]
                if not fr or not ar:
                    continue
                fr_buf.append(fr)
                ar_buf.append(ar[::-1] if reverse_target else ar)
                row_count += 1
                if row_count % flush_every == 0:
                    _flush_bpe()
                    if row_count % 500000 == 0:
                        print(f"[data] encoded {row_count:,} rows ({time.time() - t1:.1f}s)...", flush=True)
        _flush_bpe()
    else:
        src_stoi = src_vocab.stoi
        tgt_stoi = tgt_vocab.stoi
        buf_src: list[int] = []
        buf_tgt: list[int] = []

        with csv_path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                if max_rows > 0 and row_count >= max_rows:
                    break
                fr = row["franco"]
                ar = row["egyptian"]
                if not fr or not ar:
                    continue
                if reverse_target:
                    ar = ar[::-1]

                s_ids = [src_stoi.get(ch, 3) for ch in fr]
                s_ids.append(EOS_ID)
                t_ids = [BOS_ID] + [tgt_stoi.get(ch, 3) for ch in ar] + [EOS_ID]

                buf_src.extend(s_ids)
                buf_tgt.extend(t_ids)
                src_lens.append(len(s_ids))
                tgt_lens.append(len(t_ids))
                row_count += 1

                if row_count % flush_every == 0:
                    src_chunks.append(np.asarray(buf_src, dtype=np.uint16))
                    tgt_chunks.append(np.asarray(buf_tgt, dtype=np.uint16))
                    buf_src.clear()
                    buf_tgt.clear()
                    if row_count % 500000 == 0:
                        print(f"[data] encoded {row_count:,} rows ({time.time() - t1:.1f}s)...", flush=True)

        if buf_src:
            src_chunks.append(np.asarray(buf_src, dtype=np.uint16))
            tgt_chunks.append(np.asarray(buf_tgt, dtype=np.uint16))

    src_data = np.concatenate(src_chunks) if src_chunks else np.empty(0, dtype=np.uint16)
    tgt_data = np.concatenate(tgt_chunks) if tgt_chunks else np.empty(0, dtype=np.uint16)

    src_offsets = np.zeros(len(src_lens) + 1, dtype=np.int64)
    np.cumsum(src_lens, out=src_offsets[1:])
    tgt_offsets = np.zeros(len(tgt_lens) + 1, dtype=np.int64)
    np.cumsum(tgt_lens, out=tgt_offsets[1:])

    ds = CompactSeq2SeqDataset(src_data, src_offsets, tgt_data, tgt_offsets)
    ram_mb = (src_data.nbytes + tgt_data.nbytes + src_offsets.nbytes + tgt_offsets.nbytes) / (1024 * 1024)
    print(f"[data] loaded {len(ds):,} train pairs in {time.time() - t1:.1f}s ({ram_mb:.1f} MB RAM)")
    return ds, src_vocab, tgt_vocab


class TokenBucketBatchSampler(Sampler[list[int]]):
    """Groups similar-length sequences and fills each batch up to `max_tokens`."""

    def __init__(
        self,
        lengths: np.ndarray,
        max_tokens: int = 16384,
        max_batch_size: int = 512,
        pool_size: int = 32768,
        seed: int = 42,
    ):
        self.lengths = lengths
        self.max_tokens = max_tokens
        self.max_batch_size = max_batch_size
        self.pool_size = pool_size
        self.seed = seed
        self.epoch = 0
        self._batches: list[list[int]] = []
        self._build_batches()

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch
        self._build_batches()

    def _build_batches(self) -> None:
        rng = np.random.default_rng(self.seed + self.epoch)
        n = len(self.lengths)
        perm = rng.permutation(n)

        batches: list[list[int]] = []
        for start in range(0, n, self.pool_size):
            pool = perm[start : start + self.pool_size]
            order = pool[np.argsort(self.lengths[pool], kind="mergesort")]

            cur_batch: list[int] = []
            cur_max_len = 0
            for idx in order:
                seq_len = int(self.lengths[idx])
                next_max = max(cur_max_len, seq_len)
                next_size = len(cur_batch) + 1
                if cur_batch and (next_max * next_size > self.max_tokens or next_size > self.max_batch_size):
                    batches.append(cur_batch)
                    cur_batch = [int(idx)]
                    cur_max_len = seq_len
                else:
                    cur_batch.append(int(idx))
                    cur_max_len = next_max
            if cur_batch:
                batches.append(cur_batch)

        rng.shuffle(batches)
        self._batches = batches

    def __iter__(self):
        return iter(self._batches)

    def __len__(self) -> int:
        return len(self._batches)


def _round_up_8(x: int) -> int:
    return ((x + 7) // 8) * 8


def collate_batch(batch: list[tuple[np.ndarray, np.ndarray]]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pad batch dynamically (rounded to multiple of 8 for Tensor Cores) and shift targets."""
    bsz = len(batch)
    max_src = _round_up_8(max(len(s) for s, _ in batch))
    max_tgt = _round_up_8(max(len(t) - 1 for _, t in batch))

    src = torch.full((bsz, max_src), PAD_ID, dtype=torch.long)
    tgt_in = torch.full((bsz, max_tgt), PAD_ID, dtype=torch.long)
    tgt_out = torch.full((bsz, max_tgt), PAD_ID, dtype=torch.long)

    for i, (s_arr, t_arr) in enumerate(batch):
        s_len = len(s_arr)
        t_len = len(t_arr) - 1
        src[i, :s_len] = torch.from_numpy(s_arr.astype(np.int64))
        t_tensor = torch.from_numpy(t_arr.astype(np.int64))
        tgt_in[i, :t_len] = t_tensor[:-1]
        tgt_out[i, :t_len] = t_tensor[1:]

    return src, tgt_in, tgt_out


def build_lr_scheduler(
    optimizer: torch.optim.Optimizer,
    warmup_steps: int,
    total_steps: int,
    min_lr_ratio: float = 0.02,
):
    """Linear warmup followed by cosine decay down to `min_lr_ratio` of peak LR."""
    warmup_steps = max(1, warmup_steps)
    total_steps = max(warmup_steps + 1, total_steps)
    min_lr_ratio = max(0.0, min(1.0, float(min_lr_ratio)))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        progress = min(1.0, max(0.0, progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


class ModelEMA:
    """Exponential Moving Average of model weights with warmup-adjusted decay."""

    def __init__(self, model: nn.Module, decay: float = 0.999):
        self.decay = float(decay)
        self.updates = 0
        self.model = copy.deepcopy(model).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self._ema_params = [p for p in self.model.parameters() if p.is_floating_point()]

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.updates += 1
        d = min(self.decay, (1.0 + self.updates) / (10.0 + self.updates))
        src_params = [p for p in model.parameters() if p.is_floating_point()]
        torch._foreach_lerp_(self._ema_params, src_params, 1.0 - d)


class _TrainForwardWrapper(nn.Module):
    """Unified forward wrapper so torch.compile accelerates both CE-only and CE+CTC paths."""

    def __init__(self, core: CharTransformer, with_ctc: bool):
        super().__init__()
        self.core = core
        self.with_ctc = with_ctc

    def forward(
        self, src_ids: torch.Tensor, tgt_in_ids: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if self.with_ctc:
            return self.core.forward_with_ctc(src_ids, tgt_in_ids)
        return self.core(src_ids, tgt_in_ids), None


def compute_rdrop_kl(
    logits1: torch.Tensor, logits2: torch.Tensor, tgt_out: torch.Tensor
) -> torch.Tensor:
    """Symmetric KL divergence between two dropout passes (R-Drop, NeurIPS 2021)."""
    mask = (tgt_out != PAD_ID).float()
    denom = mask.sum().clamp(min=1.0)
    lp1 = F.log_softmax(logits1.float(), dim=-1)
    lp2 = F.log_softmax(logits2.float(), dim=-1)
    p1 = lp1.exp()
    p2 = lp2.exp()
    kl12 = (p1 * (lp1 - lp2)).sum(dim=-1)
    kl21 = (p2 * (lp2 - lp1)).sum(dim=-1)
    return 0.5 * ((kl12 + kl21) * mask).sum() / denom


def log_experiment(
    model_name: str,
    notes: str,
    res: dict[str, float],
    path: Path,
) -> None:
    """Append one row to results/experiments.csv (matches baseline_dict.py format)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    row = pd.DataFrame(
        [{"model": model_name, "notes": notes, **{k: round(v, 4) for k, v in res.items()}}]
    )
    row.to_csv(path, mode="a", header=not path.exists(), index=False)


def evaluate_model(
    model: CharTransformer,
    src_vocab: CharVocab,
    tgt_vocab: CharVocab,
    val_franco: list[str],
    val_gold: list[str],
    beam_size: int = 1,
    length_penalty: float = 0.6,
    batch_size: int = 128,
    amp_dtype: torch.dtype | None = None,
    apply_clean: bool = False,
    pass_through_arabic: bool = True,
    show_progress: bool = True,
    max_repeat_char: int = 10,
    no_repeat_ngram: int = 20,
) -> tuple[dict[str, float], list[str]]:
    preds = translate_sentences(
        model,
        src_vocab,
        tgt_vocab,
        val_franco,
        beam_size=beam_size,
        length_penalty=length_penalty,
        batch_size=batch_size,
        apply_clean=apply_clean,
        pass_through_arabic=pass_through_arabic,
        show_progress=show_progress,
        amp_dtype=amp_dtype,
        max_repeat_char=max_repeat_char,
        no_repeat_ngram=no_repeat_ngram,
    )
    res = score(preds, val_gold)
    return res, preds


def run_overfit_sanity_check(args: argparse.Namespace) -> None:
    """Overfit 16 pairs to prove masking, RoPE/Canon/mHC/DiffAttn, CTC, greedy, and beam=5 have zero bugs."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(
        f"=== Running 16-example overfit sanity check (arch={args.arch}, rev={args.reverse_target}) "
        f"on {device} (metrics: {METRICS_ENGINE}) ==="
    )

    if args.train and Path(args.train).exists():
        pairs = []
        with Path(args.train).open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                if 10 <= len(row["franco"]) <= 60:
                    pairs.append((row["franco"], row["egyptian"]))
                if len(pairs) == 16:
                    break
        print(f"Loaded {len(pairs)} real short pairs from {args.train}")
    else:
        pairs = [
            ("ana 3ayza aroo7 el gam3a", "أنا عايزة أروح الجامعة"),
            ("ezayak ya sa7by 3amel eh", "إزيك يا صاحبي عامل إيه"),
            ("el 7amdolellah kollo tamam", "الحمد لله كله تمام"),
            ("el naharda el gaw 7elw awy", "النهاردة الجو حلو أوي"),
            ("momken tes3edny fe el mashroo3", "ممكن تساعدني في المشروع"),
            ("mesh 3aref haroo7 emta", "مش عارف هروح إمتى"),
            ("rabena yewafa2ak ya rab", "ربنا يوفقك يا رب"),
            ("el akl dah to7fa bgd", "الأكل ده تحفة بجد"),
            ("ya nhar abyad 3ala el za7ma", "يا نهار أبيض على الزحمة"),
            ("shokran gedan lekom kolokom", "شكراً جداً ليكم كلكم"),
            ("hanet2abel el sa3a 5 b3d el dohr", "هنتقابل الساعة 5 بعد الضهر"),
            ("el ketab dah mofeed awy", "الكتاب ده مفيد أوي"),
            ("tab3an mawafe2 3ala el fekra", "طبعاً موافق على الفكرة"),
            ("kol sana wento taybeen", "كل سنة وإنتوا طيبين"),
            ("mafeesh moshkela 5ales", "مفيش مشكلة خالص"),
            ("n2l w t7weel el ta2a", "نقل وتحويل الطاقة"),
        ]
        print("Using 16 built-in Franco-Arabic pairs")

    franco_list = [p[0] for p in pairs]
    arabic_list = [p[1] for p in pairs]
    src_vocab = CharVocab.build(franco_list, min_freq=1)
    tgt_vocab = CharVocab.build(arabic_list, min_freq=1)

    model = CharTransformer(
        src_vocab_size=len(src_vocab),
        tgt_vocab_size=len(tgt_vocab),
        d_model=128,
        nhead=4,
        num_encoder_layers=2,
        num_decoder_layers=2,
        dim_feedforward=256,
        dropout=0.0,
        arch=args.arch,
        n_streams=args.n_streams,
        sinkhorn_iters=args.sinkhorn_iters,
        reverse_target=args.reverse_target,
        src_itos=src_vocab.itos,
    ).to(device)

    batch_items = [
        (
            np.asarray(src_vocab.encode(fr, add_eos=True), dtype=np.uint16),
            np.asarray(
                tgt_vocab.encode(ar[::-1] if args.reverse_target else ar, add_bos=True, add_eos=True),
                dtype=np.uint16,
            ),
        )
        for fr, ar in pairs
    ]
    src, tgt_in, tgt_out = collate_batch(batch_items)
    src, tgt_in, tgt_out = src.to(device), tgt_in.to(device), tgt_out.to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3)
    criterion = nn.CrossEntropyLoss(ignore_index=PAD_ID)
    use_ctc = (model.ctc_head is not None) and (args.ctc_weight > 0) and (not args.reverse_target)

    t0 = time.time()
    model.train()
    for step in range(1, 301):
        optimizer.zero_grad(set_to_none=True)
        if use_ctc:
            logits, ctc_logits = model.forward_with_ctc(src, tgt_in)
            ce_loss = criterion(logits.reshape(-1, logits.size(-1)), tgt_out.reshape(-1))
            ctc_loss = compute_aux_ctc_loss(ctc_logits, src, tgt_out)
            loss = ce_loss + (args.ctc_weight * ctc_loss if ctc_loss is not None else 0.0)
        else:
            logits = model(src, tgt_in)
            loss = criterion(logits.reshape(-1, logits.size(-1)), tgt_out.reshape(-1))
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step in (1, 50, 100, 200, 300):
            print(f"  step {step:3d} | loss = {loss.item():.4f} ({time.time() - t0:.1f}s)")

    greedy_res, _ = evaluate_model(
        model,
        src_vocab,
        tgt_vocab,
        franco_list,
        arabic_list,
        beam_size=1,
        batch_size=16,
        apply_clean=False,
        show_progress=False,
    )
    beam_res, _ = evaluate_model(
        model,
        src_vocab,
        tgt_vocab,
        franco_list,
        arabic_list,
        beam_size=5,
        batch_size=16,
        apply_clean=False,
        show_progress=False,
    )
    print(f"Greedy result : { {k: round(v, 4) for k, v in greedy_res.items()} }")
    print(f"Beam=5 result : { {k: round(v, 4) for k, v in beam_res.items()} }")
    assert greedy_res["CER"] < 0.02 and beam_res["CER"] < 0.02, (
        f"Sanity check failed! Expected CER < 0.02, got greedy={greedy_res['CER']}, beam={beam_res['CER']}"
    )
    print(f"PASS: Overfit sanity check succeeded for arch={args.arch} (greedy & beam=5 verified).")


def _evaluate_and_save(
    model: CharTransformer,
    src_vocab: CharVocab,
    tgt_vocab: CharVocab,
    val_path: Path,
    run_name: str,
    notes_prefix: str,
    args: argparse.Namespace,
    beam_size: int,
    amp_dtype: torch.dtype | None,
    apply_clean: bool,
) -> dict[str, float]:
    val_franco, val_gold = load_val_sample(val_path, sample_size=args.val_size, seed=args.seed)
    t0 = time.time()
    res, preds = evaluate_model(
        model,
        src_vocab,
        tgt_vocab,
        val_franco,
        val_gold,
        beam_size=beam_size,
        length_penalty=args.length_penalty,
        batch_size=args.eval_batch_size,
        amp_dtype=amp_dtype,
        apply_clean=apply_clean,
        pass_through_arabic=True,
        show_progress=True,
        max_repeat_char=args.max_repeat_char,
        no_repeat_ngram=args.no_repeat_ngram,
    )
    elapsed = time.time() - t0
    print(
        f"[eval {run_name} | {val_path.name} | beam={beam_size}] ({elapsed:.1f}s) "
        f"CER={res['CER'] * 100:.2f}% | WER={res['WER'] * 100:.2f}% | EXACT={res['EXACT'] * 100:.2f}%",
        flush=True,
    )
    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    pred_path = results_dir / f"dev_preds_{run_name}.csv"
    pd.DataFrame({"Franco": val_franco, "gold": val_gold, "pred": preds}).to_csv(
        pred_path, index=False, encoding="utf-8"
    )
    notes = f"{notes_prefix}, val={val_path.name}({len(val_franco)}), beam={beam_size}"
    log_experiment(run_name, notes, res, results_dir / "experiments.csv")
    print(f"[saved] predictions -> {pred_path} | row -> {results_dir / 'experiments.csv'}")
    return res


def run_eval_only(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype, _ = get_amp_dtype(device)
    model, src_vocab, tgt_vocab, _ = load_checkpoint(args.checkpoint, device=device)
    notes_prefix = f"ckpt={Path(args.checkpoint).name}, arch={model.arch}, lp={args.length_penalty}"

    print(f"[eval-only] ckpt={args.checkpoint} (arch={model.arch}) | beam={args.beam_size} | device={device}")
    _evaluate_and_save(
        model,
        src_vocab,
        tgt_vocab,
        Path(args.val),
        run_name=args.run_name,
        notes_prefix=notes_prefix,
        args=args,
        beam_size=args.beam_size,
        amp_dtype=amp_dtype,
        apply_clean=args.apply_clean,
    )

    if args.val_raw and Path(args.val_raw).exists():
        print(f"\n=== Evaluating on raw unmodified val: {args.val_raw} ===")
        _evaluate_and_save(
            model,
            src_vocab,
            tgt_vocab,
            Path(args.val_raw),
            run_name=f"{args.run_name}_raw_val",
            notes_prefix=notes_prefix,
            args=args,
            beam_size=args.beam_size,
            amp_dtype=amp_dtype,
            apply_clean=True,
        )


def train(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda = device.type == "cuda"
    if use_cuda:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    amp_dtype, use_scaler = get_amp_dtype(device)

    print(
        f"[setup] device={device} | amp_dtype={amp_dtype} | arch={args.arch} | "
        f"metrics={METRICS_ENGINE} | run_name={args.run_name}"
    )

    # 1) If resuming, load checkpoint FIRST so dataset encoding uses its exact saved vocab
    start_epoch = 1
    global_step = 0
    best_cer = float("inf")
    resumed_model = None
    src_vocab = None
    tgt_vocab = None

    if args.resume:
        resumed_model, src_vocab, tgt_vocab, extra = load_checkpoint(args.resume, device=device)
        best_cer = float(extra.get("best_cer", float("inf")))
        global_step = int(extra.get("global_step", 0))
        start_epoch = int(extra.get("epoch", 0)) + 1
        args.reverse_target = bool(getattr(resumed_model, "reverse_target", False))
        print(
            f"[resume] loaded {args.resume} "
            f"(arch={resumed_model.arch}, rev={args.reverse_target}, "
            f"completed_epoch={start_epoch - 1}, best_cer={best_cer:.4f})"
        )

    # 2) Load or build compact training dataset
    cache_dir = Path(args.cache_dir) if args.cache_dir else None
    loaded_from_cache = False
    if cache_dir and (cache_dir / "vocab_meta.json").exists():
        ds, cached_sv, cached_tv, meta = CompactSeq2SeqDataset.load(cache_dir)
        vocab_ok = (not args.resume) or (
            cached_sv.itos == src_vocab.itos and cached_tv.itos == tgt_vocab.itos
        )
        if (
            vocab_ok
            and meta.get("max_rows") == args.max_train_rows
            and meta.get("min_freq") == args.min_freq
            and bool(meta.get("reverse_target", False)) == bool(args.reverse_target)
            and int(meta.get("bpe_vocab_size", 0)) == int(args.bpe_vocab_size)
        ):
            src_vocab, tgt_vocab = cached_sv, cached_tv
            print(f"[cache] loaded {len(ds):,} train pairs from {cache_dir}")
            loaded_from_cache = True

    if not loaded_from_cache:
        ds, src_vocab, tgt_vocab = build_compact_dataset(
            Path(args.train),
            max_rows=args.max_train_rows,
            min_freq=args.min_freq,
            src_vocab=src_vocab,
            tgt_vocab=tgt_vocab,
            reverse_target=args.reverse_target,
            bpe_vocab_size=args.bpe_vocab_size,
        )
        if cache_dir:
            ds.save(
                cache_dir,
                src_vocab,
                tgt_vocab,
                meta={
                    "max_rows": args.max_train_rows,
                    "min_freq": args.min_freq,
                    "reverse_target": bool(args.reverse_target),
                    "bpe_vocab_size": int(args.bpe_vocab_size),
                },
            )
            print(f"[cache] saved encoded dataset -> {cache_dir}")

    # 3) Load validation benchmark (20k clean benchmark + fast subset for mid-training checks)
    val_franco_full, val_gold_full = load_val_sample(
        Path(args.val), sample_size=args.val_size, seed=args.seed
    )
    fast_n = min(args.fast_val_size, len(val_franco_full))
    val_franco_fast = val_franco_full[:fast_n]
    val_gold_fast = val_gold_full[:fast_n]
    print(f"[val] official clean benchmark={len(val_franco_full):,} | fast check subset={fast_n:,}")

    # 4) Finalize model
    enc_layers = args.enc_layers if args.enc_layers > 0 else args.layers
    dec_layers = args.dec_layers if args.dec_layers > 0 else args.layers
    if resumed_model is not None:
        model = resumed_model
        enc_layers = int(model.config.get("num_encoder_layers", enc_layers))
        dec_layers = int(model.config.get("num_decoder_layers", dec_layers))
    else:
        model = CharTransformer(
            src_vocab_size=len(src_vocab),
            tgt_vocab_size=len(tgt_vocab),
            d_model=args.d_model,
            nhead=args.nhead,
            num_encoder_layers=enc_layers,
            num_decoder_layers=dec_layers,
            dim_feedforward=args.ffn_dim,
            dropout=args.dropout,
            arch=args.arch,
            n_streams=args.n_streams,
            sinkhorn_iters=args.sinkhorn_iters,
            reverse_target=args.reverse_target,
            src_itos=src_vocab.itos,
        ).to(device)

    use_ctc = (model.ctc_head is not None) and (args.ctc_weight > 0) and (not model.reverse_target)
    use_rdrop = (args.rdrop_alpha > 0.0) and (args.dropout > 0.0)
    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"[model] CharTransformer ({model.arch}) params = {n_params / 1e6:.2f}M | "
        f"use_ctc={use_ctc} (w={args.ctc_weight if use_ctc else 0.0}) | "
        f"ema={args.ema_decay} | rdrop={args.rdrop_alpha if use_rdrop else 0.0} | "
        f"compile={args.compile and use_cuda} | config = {model.config}"
    )

    ema = ModelEMA(model, decay=args.ema_decay) if args.ema_decay > 0.0 else None
    train_runner: nn.Module = _TrainForwardWrapper(model, with_ctc=use_ctc)
    if args.compile and use_cuda:
        print("[compile] wrapping training forward with torch.compile(dynamic=True)...")
        train_runner = torch.compile(train_runner, dynamic=True)

    sampler = TokenBucketBatchSampler(
        ds.lengths,
        max_tokens=args.max_tokens,
        max_batch_size=args.max_batch_size,
        seed=args.seed,
    )
    steps_per_epoch = max(1, math.ceil(len(sampler) / args.grad_accum))
    remaining_epochs = max(1, args.epochs - start_epoch + 1)
    total_steps = steps_per_epoch * remaining_epochs
    if args.warmup_steps > 0:
        warmup_steps = args.warmup_steps
    elif args.resume:
        warmup_steps = min(500, max(100, int(0.02 * total_steps)))
    else:
        warmup_steps = max(100, int(0.05 * total_steps))
    print(
        f"[schedule] ~{len(sampler):,} microbatches/epoch -> ~{steps_per_epoch:,} optim steps/epoch "
        f"| remaining_epochs={remaining_epochs} | total_steps~{total_steps:,} "
        f"| warmup={warmup_steps:,} | min_lr_ratio={args.min_lr_ratio}"
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        betas=(0.9, 0.98),
        eps=1e-9,
        weight_decay=args.weight_decay,
    )
    scheduler = build_lr_scheduler(
        optimizer,
        warmup_steps=warmup_steps,
        total_steps=total_steps,
        min_lr_ratio=args.min_lr_ratio,
    )
    criterion = nn.CrossEntropyLoss(ignore_index=PAD_ID, label_smoothing=args.label_smoothing)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt_path = out_dir / f"{args.run_name}_best.pt"
    last_ckpt_path = out_dir / f"{args.run_name}_last.pt"
    top_k_records: list[tuple[float, Path]] = []

    no_improve_evals = 0
    stop_training = False
    t_start = time.time()

    def run_validation(tag: str, epoch_idx: int) -> None:
        nonlocal best_cer, no_improve_evals, stop_training
        if use_cuda:
            torch.cuda.empty_cache()
        eval_target = ema.model if ema is not None else model
        t_val = time.time()
        res, _ = evaluate_model(
            eval_target,
            src_vocab,
            tgt_vocab,
            val_franco_fast,
            val_gold_fast,
            beam_size=1,
            batch_size=args.eval_batch_size,
            amp_dtype=amp_dtype,
            apply_clean=False,
            pass_through_arabic=False,
            show_progress=False,
            max_repeat_char=args.max_repeat_char,
            no_repeat_ngram=args.no_repeat_ngram,
        )
        cer = res["CER"]
        improved = cer < best_cer - 1e-4
        flag = " *NEW BEST*" if improved else ""
        ema_tag = " [EMA]" if ema is not None else ""
        print(
            f"[val {tag}{ema_tag}] CER={cer * 100:.2f}% | WER={res['WER'] * 100:.2f}% | "
            f"EXACT={res['EXACT'] * 100:.2f}% ({time.time() - t_val:.1f}s){flag}",
            flush=True,
        )
        extra = {
            "epoch": epoch_idx,
            "global_step": global_step,
            "best_cer": min(best_cer, cer),
            "val_metrics_fast": res,
            "args": vars(args),
        }
        save_checkpoint(last_ckpt_path, model, src_vocab, tgt_vocab, extra=extra)
        if improved:
            best_cer = cer
            no_improve_evals = 0
            save_checkpoint(best_ckpt_path, eval_target, src_vocab, tgt_vocab, extra=extra)
        else:
            no_improve_evals += 1
            if args.patience > 0 and no_improve_evals >= args.patience:
                print(f"[early-stop] No CER improvement for {no_improve_evals} evals. Stopping.")
                stop_training = True

        # Maintain top-K best checkpoints for weight averaging at the end
        if args.avg_top_k > 1:
            if len(top_k_records) < args.avg_top_k or cer < top_k_records[-1][0]:
                top_path = out_dir / f"{args.run_name}_top_{tag}.pt"
                save_checkpoint(top_path, eval_target, src_vocab, tgt_vocab, extra=extra)
                top_k_records.append((cer, top_path))
                top_k_records.sort(key=lambda item: item[0])
                while len(top_k_records) > args.avg_top_k:
                    _, evicted = top_k_records.pop()
                    if evicted.exists():
                        evicted.unlink()

        model.train()

    for epoch in range(start_epoch, args.epochs + 1):
        if stop_training:
            break
        sampler.set_epoch(epoch)
        loader = DataLoader(
            ds,
            batch_sampler=sampler,
            num_workers=args.num_workers,
            pin_memory=use_cuda,
            collate_fn=collate_batch,
            persistent_workers=args.num_workers > 0,
        )

        model.train()
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        running_ce = 0.0
        running_ctc = 0.0
        running_batches = 0
        epoch_t0 = time.time()

        for step_in_epoch, (src, tgt_in, tgt_out) in enumerate(loader, 1):
            src = src.to(device, non_blocking=use_cuda)
            tgt_in = tgt_in.to(device, non_blocking=use_cuda)
            tgt_out = tgt_out.to(device, non_blocking=use_cuda)

            amp_ctx = torch.amp.autocast(device_type="cuda", dtype=amp_dtype) if use_cuda else nullcontext()
            with amp_ctx:
                logits, ctc_logits = train_runner(src, tgt_in)
                ce_loss = criterion(logits.reshape(-1, logits.size(-1)), tgt_out.reshape(-1))
                ctc_loss = compute_aux_ctc_loss(ctc_logits, src, tgt_out) if ctc_logits is not None else None
                if use_rdrop:
                    logits2, ctc_logits2 = train_runner(src, tgt_in)
                    ce_loss2 = criterion(logits2.reshape(-1, logits2.size(-1)), tgt_out.reshape(-1))
                    ce_loss = 0.5 * (ce_loss + ce_loss2)
                    if ctc_logits2 is not None:
                        ctc_loss2 = compute_aux_ctc_loss(ctc_logits2, src, tgt_out)
                        if ctc_loss is not None and ctc_loss2 is not None:
                            ctc_loss = 0.5 * (ctc_loss + ctc_loss2)
                    kl_loss = compute_rdrop_kl(logits, logits2, tgt_out)
                    loss = ce_loss + args.rdrop_alpha * kl_loss + (args.ctc_weight * ctc_loss if ctc_loss is not None else 0.0)
                else:
                    loss = ce_loss + (args.ctc_weight * ctc_loss if ctc_loss is not None else 0.0)
                loss_scaled = loss / args.grad_accum

            if use_scaler:
                scaler.scale(loss_scaled).backward()
            else:
                loss_scaled.backward()

            running_loss += float(loss.item())
            running_ce += float(ce_loss.item())
            if ctc_loss is not None:
                running_ctc += float(ctc_loss.item())
            running_batches += 1

            is_update_step = (step_in_epoch % args.grad_accum == 0) or (step_in_epoch == len(loader))
            if is_update_step:
                if use_scaler:
                    scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                if use_scaler:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                if ema is not None:
                    ema.update(model)
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

                if args.log_every > 0 and global_step % args.log_every == 0:
                    denom = max(running_batches, 1)
                    avg_loss = running_loss / denom
                    lr = scheduler.get_last_lr()[0]
                    elapsed = time.time() - t_start
                    if use_ctc:
                        msg = (
                            f"[ep {epoch}/{args.epochs} | step {global_step:,}] "
                            f"loss={avg_loss:.4f} (ce={running_ce / denom:.4f}, ctc={running_ctc / denom:.4f}) "
                            f"| lr={lr:.2e} | elapsed={elapsed / 60:.1f}m"
                        )
                    else:
                        msg = (
                            f"[ep {epoch}/{args.epochs} | step {global_step:,}] "
                            f"loss={avg_loss:.4f} | lr={lr:.2e} | elapsed={elapsed / 60:.1f}m"
                        )
                    print(msg, flush=True)
                    running_loss = 0.0
                    running_ce = 0.0
                    running_ctc = 0.0
                    running_batches = 0

                if args.eval_every > 0 and global_step % args.eval_every == 0:
                    run_validation(f"ep{epoch}_step{global_step}", epoch)
                    if stop_training:
                        break

        if not stop_training:
            print(f"[ep {epoch}] finished in {(time.time() - epoch_t0) / 60:.1f}m", flush=True)
            run_validation(f"ep{epoch}_end", epoch)

    # 4) Optional Top-K checkpoint averaging — pick whichever scores better on fast val
    ckpt_to_eval = best_ckpt_path if best_ckpt_path.exists() else last_ckpt_path
    used_avg = False
    if args.avg_top_k > 1 and len(top_k_records) >= 2:
        avg_ckpt_path = out_dir / f"{args.run_name}_avg{len(top_k_records)}.pt"
        top_paths = [p for _, p in top_k_records]
        average_checkpoints(top_paths, avg_ckpt_path)
        print(
            f"\n[avg] averaged top {len(top_paths)} checkpoints "
            f"(fast CERs: {[round(c * 100, 2) for c, _ in top_k_records]}) -> {avg_ckpt_path}"
        )
        avg_model, sv_a, tv_a, _ = load_checkpoint(avg_ckpt_path, device=device)
        avg_fast_res, _ = evaluate_model(
            avg_model,
            sv_a,
            tv_a,
            val_franco_fast,
            val_gold_fast,
            beam_size=1,
            batch_size=args.eval_batch_size,
            amp_dtype=amp_dtype,
            apply_clean=False,
            pass_through_arabic=False,
            show_progress=False,
            max_repeat_char=args.max_repeat_char,
            no_repeat_ngram=args.no_repeat_ngram,
        )
        print(
            f"[avg check] single best fast CER={best_cer * 100:.2f}% vs "
            f"avg{len(top_paths)} fast CER={avg_fast_res['CER'] * 100:.2f}%"
        )
        if avg_fast_res["CER"] <= best_cer:
            ckpt_to_eval = avg_ckpt_path
            used_avg = True
            print(f"[avg] -> using averaged checkpoint {avg_ckpt_path} for final evaluation!")
        else:
            print(f"[avg] -> keeping single best checkpoint {best_ckpt_path} for final evaluation.")

        # Clean up temporary top_k shard files so Drive stays tidy
        for p in top_paths:
            if p.exists():
                p.unlink()

    # 5) Final official evaluation on the team's 20,000-row val_clean.csv benchmark
    print(f"\n=== Final evaluation on {len(val_franco_full):,} clean val rows using {ckpt_to_eval} ===")
    best_model, src_vocab, tgt_vocab, _ = load_checkpoint(ckpt_to_eval, device=device)
    notes_prefix = (
        f"arch={best_model.arch}, d={best_model.config['d_model']}, "
        f"L={best_model.config['num_encoder_layers']}+{best_model.config['num_decoder_layers']}, "
        f"h={best_model.config['nhead']}, ffn={best_model.config['dim_feedforward']}, "
        f"ctc={args.ctc_weight if use_ctc else 0.0}, rev={best_model.reverse_target}, "
        f"drop={args.dropout}, ls={args.label_smoothing}, rows={len(ds)}, avg={used_avg}"
    )
    _evaluate_and_save(
        best_model,
        src_vocab,
        tgt_vocab,
        Path(args.val),
        run_name=args.run_name,
        notes_prefix=notes_prefix,
        args=args,
        beam_size=args.final_beam_size,
        amp_dtype=amp_dtype,
        apply_clean=False,
    )

    # 6) Optional realistic evaluation on raw unmodified val.csv (mirrors hidden test day!)
    if args.val_raw and Path(args.val_raw).exists():
        print(f"\n=== Final realistic evaluation on raw unmodified {args.val_raw} ===")
        _evaluate_and_save(
            best_model,
            src_vocab,
            tgt_vocab,
            Path(args.val_raw),
            run_name=f"{args.run_name}_raw_val",
            notes_prefix=notes_prefix,
            args=args,
            beam_size=args.final_beam_size,
            amp_dtype=amp_dtype,
            apply_clean=True,
        )


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Train/evaluate Character Transformer for Franco -> Arabic.")
    ap.add_argument("--overfit-test", action="store_true", help="Run 16-example overfit sanity check.")
    ap.add_argument("--eval-only", action="store_true", help="Evaluate an existing checkpoint on val.")
    ap.add_argument("--checkpoint", type=str, default="models/char_transformer_best.pt")
    ap.add_argument(
        "--apply-clean",
        action="store_true",
        help="Apply clean_franco_input() on --val in --eval-only (use when --val is raw val.csv).",
    )

    ap.add_argument("--train", type=str, default="data/train_clean.csv")
    ap.add_argument("--val", type=str, default="data/val_clean.csv")
    ap.add_argument("--val-raw", type=str, default="", help="Optional raw unmodified val.csv for true test-day CER.")
    ap.add_argument("--cache-dir", type=str, default="", help="Optional dir to cache encoded uint16 data.")
    ap.add_argument("--max-train-rows", type=int, default=50000, help="0 = use all 3.91M train rows.")
    ap.add_argument("--min-freq", type=int, default=5, help="Minimum char/subword frequency in vocab.")
    ap.add_argument(
        "--bpe-vocab-size",
        type=int,
        default=0,
        help="0 = char-level (default); >0 (e.g. 8000) = from-scratch Metaspace BPE subword Transformer.",
    )
    ap.add_argument("--val-size", type=int, default=20000, help="Official team val benchmark size.")
    ap.add_argument("--fast-val-size", type=int, default=2000, help="Fast val subset during training.")

    # Model architecture
    ap.add_argument(
        "--arch",
        type=str,
        default="arabizinet",
        choices=list(VALID_ARCHS),
        help=(
            "vanilla | modern | frontier | mhc | diff_conformer | "
            "arabizinet (default: custom fused ArabiziNet-2026)."
        ),
    )
    ap.add_argument("--d-model", type=int, default=256)
    ap.add_argument("--nhead", type=int, default=4)
    ap.add_argument("--layers", type=int, default=4, help="Default encoder & decoder layer count.")
    ap.add_argument("--enc-layers", type=int, default=0, help="Optional encoder layer override (0 = --layers).")
    ap.add_argument("--dec-layers", type=int, default=0, help="Optional decoder layer override (0 = --layers).")
    ap.add_argument("--ffn-dim", type=int, default=1024)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--n-streams", type=int, default=4, help="Parallel residual streams for mhc / arabizinet.")
    ap.add_argument("--sinkhorn-iters", type=int, default=4, help="Sinkhorn-Knopp iterations for arabizinet mHC.")
    ap.add_argument(
        "--ctc-weight",
        type=float,
        default=0.15,
        help="Auxiliary encoder CTC loss weight for diff_conformer / arabizinet (auto-disabled for R2L).",
    )
    ap.add_argument(
        "--reverse-target",
        action="store_true",
        help="Train a Right-to-Left (R2L) Arabic decoder for L2R+R2L bidirectional reranking.",
    )

    # Optimization
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--max-tokens", type=int, default=32768, help="Token budget per batch (49152 on A100-80GB).")
    ap.add_argument("--max-batch-size", type=int, default=512)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--min-lr-ratio", type=float, default=0.02, help="Final cosine LR floor as fraction of peak LR.")
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--label-smoothing", type=float, default=0.05)
    ap.add_argument("--warmup-steps", type=int, default=0, help="0 = auto 5% of total steps.")
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--patience", type=int, default=6, help="Early stopping eval patience (0 = off).")
    ap.add_argument("--avg-top-k", type=int, default=3, help="Average top-K best checkpoints at end (0/1 = off).")
    ap.add_argument("--ema-decay", type=float, default=0.0, help="EMA weight decay (e.g. 0.999 on full runs; 0 = off).")
    ap.add_argument("--rdrop-alpha", type=float, default=0.0, help="Optional R-Drop symmetric KL weight (e.g. 0.5; 0 = off).")
    ap.add_argument("--compile", action="store_true", help="Use torch.compile(dynamic=True) on CUDA for ~35-45% speedup.")

    # Decoding & logging
    ap.add_argument("--beam-size", type=int, default=5, help="Beam size for --eval-only.")
    ap.add_argument("--final-beam-size", type=int, default=1, help="Beam size for end-of-training 20k eval.")
    ap.add_argument("--length-penalty", type=float, default=0.6)
    ap.add_argument("--max-repeat-char", type=int, default=10, help="Cap identical consecutive chars (0 = off).")
    ap.add_argument("--no-repeat-ngram", type=int, default=20, help="Block 3rd repeat of N-char phrase (0 = off).")
    ap.add_argument("--eval-batch-size", type=int, default=128)
    ap.add_argument("--eval-every", type=int, default=0, help="Validate every N steps (e.g. 2500 on full data).")
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--resume", type=str, default="", help="Optional checkpoint path to resume training.")

    ap.add_argument("--run-name", type=str, default="char_transformer_v1")
    ap.add_argument("--out-dir", type=str, default="models")
    ap.add_argument("--results-dir", type=str, default="results")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    if args.overfit_test:
        run_overfit_sanity_check(args)
    elif args.eval_only:
        run_eval_only(args)
    else:
        train(args)


if __name__ == "__main__":
    main()
