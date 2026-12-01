"""Training, evaluation, and decoding experiments for the Character Transformer.

Student C deliverable. Designed for Colab Pro (L4/A100), Kaggle, or local CPU sanity tests.

Examples (run from the `arabizi-nlp/` repo root):
  # 1) Fast 16-example overfit sanity check (verifies masks, shifts, greedy & beam=5):
  python -X utf8 src/train_char_transformer.py --overfit-test

  # 2) Week 9 v1 on 50k examples:
  python -X utf8 src/train_char_transformer.py \
      --train data/train_clean.csv --val data/val_clean.csv \
      --max-train-rows 50000 --epochs 15 --d-model 256 --layers 4 --nhead 4 \
      --run-name char_transformer_50k_v1 --out-dir models

  # 3) Week 10 full 3.91M-row training (caches encoded data so tuning runs reload in 2s):
  python -X utf8 src/train_char_transformer.py \
      --train data/train_clean.csv --val data/val_clean.csv \
      --max-train-rows 0 --epochs 4 --d-model 384 --layers 4 --nhead 6 --ffn-dim 1536 \
      --max-tokens 24576 --eval-every 3000 --cache-dir data/cache_char \
      --run-name char_transformer_full --out-dir models

  # 4) Week 10 decoding comparison (Task 20: greedy vs beam=5 on 20k team val benchmark):
  python -X utf8 src/train_char_transformer.py --eval-only \
      --checkpoint models/char_transformer_full_best.pt --val data/val_clean.csv \
      --beam-size 1 --run-name char_transformer_full_greedy
  python -X utf8 src/train_char_transformer.py --eval-only \
      --checkpoint models/char_transformer_full_best.pt --val data/val_clean.csv \
      --beam-size 5 --run-name char_transformer_full_beam5
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import csv
import json
import math
import os
from pathlib import Path
import random
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, Sampler

try:
    from char_transformer import (
        BOS_ID,
        EOS_ID,
        PAD_ID,
        CharTransformer,
        CharVocab,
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
        CharTransformer,
        CharVocab,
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


def build_compact_dataset(
    csv_path: Path,
    max_rows: int = 0,
    min_freq: int = 5,
    vocab_sample_rows: int = 500000,
    src_vocab: CharVocab | None = None,
    tgt_vocab: CharVocab | None = None,
) -> tuple[CompactSeq2SeqDataset, CharVocab, CharVocab]:
    """Stream CSV once (or twice if building vocab) into compact flat uint16 arrays."""
    t0 = time.time()

    if src_vocab is None or tgt_vocab is None:
        from collections import Counter

        src_counts: Counter[str] = Counter()
        tgt_counts: Counter[str] = Counter()
        limit = max_rows if max_rows > 0 else vocab_sample_rows
        with csv_path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for i, row in enumerate(reader):
                if limit > 0 and i >= limit:
                    break
                src_counts.update(row["franco"])
                tgt_counts.update(row["egyptian"])

        src_chars = sorted(ch for ch, c in src_counts.items() if c >= min_freq)
        tgt_chars = sorted(ch for ch, c in tgt_counts.items() if c >= min_freq)
        src_vocab = CharVocab(["<pad>", "<bos>", "<eos>", "<unk>"] + src_chars)
        tgt_vocab = CharVocab(["<pad>", "<bos>", "<eos>", "<unk>"] + tgt_chars)
        print(
            f"[vocab] src={len(src_vocab)} chars, tgt={len(tgt_vocab)} chars "
            f"(min_freq={min_freq}, scanned {min(i + 1, limit) if limit else i + 1:,} rows in {time.time() - t0:.1f}s)"
        )

    src_stoi = src_vocab.stoi
    tgt_stoi = tgt_vocab.stoi
    src_chunks: list[np.ndarray] = []
    tgt_chunks: list[np.ndarray] = []
    src_lens: list[int] = []
    tgt_lens: list[int] = []

    buf_src: list[int] = []
    buf_tgt: list[int] = []
    flush_every = 50000
    row_count = 0

    t1 = time.time()
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if max_rows > 0 and row_count >= max_rows:
                break
            fr = row["franco"]
            ar = row["egyptian"]
            if not fr or not ar:
                continue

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
                    print(f"[data] encoded {row_count:,} rows ({time.time() - t1:.1f}s)...")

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
    """Groups similar-length sequences and fills each batch up to `max_tokens`.

    Eliminates wasted compute on <pad> tokens (2-3x faster on character-level data)
    and prevents OOMs on 600-character lines.
    """

    def __init__(
        self,
        lengths: np.ndarray,
        max_tokens: int = 16384,
        max_batch_size: int = 256,
        pool_size: int = 16384,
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
            # Sort pool by sequence length so adjacent items have almost identical length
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
    # Target arrays include <bos> ... <eos>, so decoder input & target label have length len(t) - 1
    max_tgt = _round_up_8(max(len(t) - 1 for _, t in batch))

    src = torch.full((bsz, max_src), PAD_ID, dtype=torch.long)
    tgt_in = torch.full((bsz, max_tgt), PAD_ID, dtype=torch.long)
    tgt_out = torch.full((bsz, max_tgt), PAD_ID, dtype=torch.long)

    for i, (s_arr, t_arr) in enumerate(batch):
        s_len = len(s_arr)
        t_len = len(t_arr) - 1
        src[i, :s_len] = torch.from_numpy(s_arr.astype(np.int64))
        t_tensor = torch.from_numpy(t_arr.astype(np.int64))
        tgt_in[i, :t_len] = t_tensor[:-1]   # [<bos>, c_0, ..., c_{L-1}]
        tgt_out[i, :t_len] = t_tensor[1:]   # [c_0,   c_1, ..., <eos>]

    return src, tgt_in, tgt_out


def build_lr_scheduler(optimizer: torch.optim.Optimizer, warmup_steps: int, total_steps: int):
    """Linear warmup followed by cosine decay down to 10% of peak LR."""
    warmup_steps = max(1, warmup_steps)
    total_steps = max(warmup_steps + 1, total_steps)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        progress = min(1.0, max(0.0, progress))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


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
    batch_size: int = 64,
    amp_dtype: torch.dtype | None = None,
    apply_clean: bool = False,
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
        amp_dtype=amp_dtype,
    )
    res = score(preds, val_gold)
    return res, preds


def run_overfit_sanity_check(args: argparse.Namespace) -> None:
    """Overfit 16 pairs to prove masking, teacher forcing, greedy, and beam=5 have zero bugs."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Running 16-example overfit sanity check on {device} (metrics: {METRICS_ENGINE}) ===")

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
    ).to(device)

    batch_items = [
        (
            np.asarray(src_vocab.encode(fr, add_eos=True), dtype=np.uint16),
            np.asarray(tgt_vocab.encode(ar, add_bos=True, add_eos=True), dtype=np.uint16),
        )
        for fr, ar in pairs
    ]
    src, tgt_in, tgt_out = collate_batch(batch_items)
    src, tgt_in, tgt_out = src.to(device), tgt_in.to(device), tgt_out.to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3)
    criterion = nn.CrossEntropyLoss(ignore_index=PAD_ID)

    t0 = time.time()
    model.train()
    for step in range(1, 301):
        optimizer.zero_grad(set_to_none=True)
        logits = model(src, tgt_in)
        loss = criterion(logits.reshape(-1, logits.size(-1)), tgt_out.reshape(-1))
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step in (1, 50, 100, 200, 300):
            print(f"  step {step:3d} | loss = {loss.item():.4f} ({time.time() - t0:.1f}s)")

    greedy_res, greedy_preds = evaluate_model(
        model, src_vocab, tgt_vocab, franco_list, arabic_list, beam_size=1, batch_size=16, apply_clean=False
    )
    beam_res, beam_preds = evaluate_model(
        model, src_vocab, tgt_vocab, franco_list, arabic_list, beam_size=5, batch_size=16, apply_clean=False
    )
    print(f"Greedy result : { {k: round(v, 4) for k, v in greedy_res.items()} }")
    print(f"Beam=5 result : { {k: round(v, 4) for k, v in beam_res.items()} }")
    assert greedy_res["CER"] < 0.02 and beam_res["CER"] < 0.02, (
        f"Sanity check failed! Expected CER < 0.02, got greedy={greedy_res['CER']}, beam={beam_res['CER']}"
    )
    print("PASS: Overfit sanity check succeeded (masking, shifting, greedy, and beam=5 all verified).")


def run_eval_only(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = (
        (
            torch.bfloat16
            if (torch.cuda.get_device_capability(device)[0] >= 8 and torch.cuda.is_bf16_supported())
            else torch.float16
        )
        if device.type == "cuda"
        else None
    )
    model, src_vocab, tgt_vocab, extra = load_checkpoint(args.checkpoint, device=device)
    val_franco, val_gold = load_val_sample(Path(args.val), sample_size=args.val_size, seed=args.seed)

    print(
        f"[eval-only] ckpt={args.checkpoint} | val={len(val_franco):,} | "
        f"beam={args.beam_size} | len_pen={args.length_penalty} | device={device}"
    )
    t0 = time.time()
    res, preds = evaluate_model(
        model,
        src_vocab,
        tgt_vocab,
        val_franco,
        val_gold,
        beam_size=args.beam_size,
        length_penalty=args.length_penalty,
        batch_size=args.eval_batch_size,
        amp_dtype=amp_dtype,
        apply_clean=False,
    )
    elapsed = time.time() - t0
    print(
        f"[eval-only] done in {elapsed:.1f}s | "
        f"CER={res['CER'] * 100:.2f}% | WER={res['WER'] * 100:.2f}% | EXACT={res['EXACT'] * 100:.2f}%"
    )

    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    pred_path = results_dir / f"dev_preds_{args.run_name}.csv"
    pd.DataFrame({"Franco": val_franco, "gold": val_gold, "pred": preds}).to_csv(
        pred_path, index=False, encoding="utf-8"
    )
    notes = (
        f"ckpt={Path(args.checkpoint).name}, beam={args.beam_size}, "
        f"lp={args.length_penalty}, val_n={len(val_franco)}"
    )
    log_experiment(args.run_name, notes, res, results_dir / "experiments.csv")
    print(f"[eval-only] saved predictions -> {pred_path} and logged -> {results_dir / 'experiments.csv'}")


def train(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda = device.type == "cuda"
    if use_cuda:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        # Only use bfloat16 on Ampere+ (sm_80+: A100/L4/4090); T4/V100 use native float16
        native_bf16 = torch.cuda.get_device_capability(device)[0] >= 8 and torch.cuda.is_bf16_supported()
        amp_dtype = torch.bfloat16 if native_bf16 else torch.float16
        use_scaler = amp_dtype == torch.float16
    else:
        amp_dtype = None
        use_scaler = False

    print(
        f"[setup] device={device} | amp_dtype={amp_dtype} | metrics={METRICS_ENGINE} | "
        f"run_name={args.run_name}"
    )

    # 1) Load or build compact training dataset
    cache_dir = Path(args.cache_dir) if args.cache_dir else None
    loaded_from_cache = False
    if cache_dir and (cache_dir / "vocab_meta.json").exists():
        ds, src_vocab, tgt_vocab, meta = CompactSeq2SeqDataset.load(cache_dir)
        if meta.get("max_rows") == args.max_train_rows and meta.get("min_freq") == args.min_freq:
            print(f"[cache] loaded {len(ds):,} train pairs from {cache_dir}")
            loaded_from_cache = True

    if not loaded_from_cache:
        ds, src_vocab, tgt_vocab = build_compact_dataset(
            Path(args.train),
            max_rows=args.max_train_rows,
            min_freq=args.min_freq,
        )
        if cache_dir:
            ds.save(
                cache_dir,
                src_vocab,
                tgt_vocab,
                meta={"max_rows": args.max_train_rows, "min_freq": args.min_freq},
            )
            print(f"[cache] saved encoded dataset -> {cache_dir}")

    # 2) Load validation benchmark (team 20k sample, plus fast subset for mid-training checks)
    val_franco_full, val_gold_full = load_val_sample(
        Path(args.val), sample_size=args.val_size, seed=args.seed
    )
    fast_n = min(args.fast_val_size, len(val_franco_full))
    val_franco_fast = val_franco_full[:fast_n]
    val_gold_fast = val_gold_full[:fast_n]
    print(f"[val] official benchmark={len(val_franco_full):,} | fast check subset={fast_n:,}")

    # 3) Build or resume model
    start_epoch = 1
    global_step = 0
    best_cer = float("inf")

    if args.resume:
        model, src_vocab, tgt_vocab, extra = load_checkpoint(args.resume, device=device)
        best_cer = float(extra.get("best_cer", float("inf")))
        global_step = int(extra.get("global_step", 0))
        start_epoch = int(extra.get("epoch", 0)) + 1
        print(f"[resume] loaded {args.resume} (epoch={start_epoch - 1}, best_cer={best_cer:.4f})")
    else:
        model = CharTransformer(
            src_vocab_size=len(src_vocab),
            tgt_vocab_size=len(tgt_vocab),
            d_model=args.d_model,
            nhead=args.nhead,
            num_encoder_layers=args.layers,
            num_decoder_layers=args.layers,
            dim_feedforward=args.ffn_dim,
            dropout=args.dropout,
        ).to(device)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"[model] CharTransformer params = {n_params / 1e6:.2f}M | config = {model.config}")

    sampler = TokenBucketBatchSampler(
        ds.lengths,
        max_tokens=args.max_tokens,
        max_batch_size=args.max_batch_size,
        seed=args.seed,
    )
    steps_per_epoch = max(1, math.ceil(len(sampler) / args.grad_accum))
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = args.warmup_steps if args.warmup_steps > 0 else max(100, int(0.05 * total_steps))
    print(
        f"[schedule] ~{len(sampler):,} microbatches/epoch -> ~{steps_per_epoch:,} optim steps/epoch "
        f"| total_steps~{total_steps:,} | warmup={warmup_steps:,}"
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        betas=(0.9, 0.98),
        eps=1e-9,
        weight_decay=args.weight_decay,
    )
    scheduler = build_lr_scheduler(optimizer, warmup_steps=warmup_steps, total_steps=total_steps)
    criterion = nn.CrossEntropyLoss(ignore_index=PAD_ID, label_smoothing=args.label_smoothing)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt_path = out_dir / f"{args.run_name}_best.pt"
    last_ckpt_path = out_dir / f"{args.run_name}_last.pt"

    no_improve_evals = 0
    stop_training = False
    t_start = time.time()

    def run_validation(tag: str, epoch_idx: int) -> None:
        nonlocal best_cer, no_improve_evals, stop_training
        if use_cuda:
            torch.cuda.empty_cache()
        t_val = time.time()
        res, _ = evaluate_model(
            model,
            src_vocab,
            tgt_vocab,
            val_franco_fast,
            val_gold_fast,
            beam_size=1,
            batch_size=args.eval_batch_size,
            amp_dtype=amp_dtype,
            apply_clean=False,
        )
        cer = res["CER"]
        improved = cer < best_cer - 1e-4
        flag = " *NEW BEST*" if improved else ""
        print(
            f"[val {tag}] CER={cer * 100:.2f}% | WER={res['WER'] * 100:.2f}% | "
            f"EXACT={res['EXACT'] * 100:.2f}% ({time.time() - t_val:.1f}s){flag}"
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
            save_checkpoint(best_ckpt_path, model, src_vocab, tgt_vocab, extra=extra)
        else:
            no_improve_evals += 1
            if args.patience > 0 and no_improve_evals >= args.patience:
                print(f"[early-stop] No CER improvement for {no_improve_evals} evals. Stopping.")
                stop_training = True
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
        running_batches = 0
        epoch_t0 = time.time()

        for step_in_epoch, (src, tgt_in, tgt_out) in enumerate(loader, 1):
            src = src.to(device, non_blocking=use_cuda)
            tgt_in = tgt_in.to(device, non_blocking=use_cuda)
            tgt_out = tgt_out.to(device, non_blocking=use_cuda)

            amp_ctx = torch.amp.autocast(device_type="cuda", dtype=amp_dtype) if use_cuda else nullcontext()
            with amp_ctx:
                logits = model(src, tgt_in)
                loss = criterion(logits.reshape(-1, logits.size(-1)), tgt_out.reshape(-1))
                loss_scaled = loss / args.grad_accum

            if use_scaler:
                scaler.scale(loss_scaled).backward()
            else:
                loss_scaled.backward()

            running_loss += float(loss.item())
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
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

                if args.log_every > 0 and global_step % args.log_every == 0:
                    avg_loss = running_loss / max(running_batches, 1)
                    lr = scheduler.get_last_lr()[0]
                    elapsed = time.time() - t_start
                    print(
                        f"[ep {epoch}/{args.epochs} | step {global_step:,}] "
                        f"loss={avg_loss:.4f} | lr={lr:.2e} | elapsed={elapsed / 60:.1f}m"
                    )
                    running_loss = 0.0
                    running_batches = 0

                if args.eval_every > 0 and global_step % args.eval_every == 0:
                    run_validation(f"ep{epoch}_step{global_step}", epoch)
                    if stop_training:
                        break

        if not stop_training:
            print(f"[ep {epoch}] finished in {(time.time() - epoch_t0) / 60:.1f}m")
            run_validation(f"ep{epoch}_end", epoch)

    # 4) Final official evaluation on the team's 20,000-row val sample using best checkpoint
    ckpt_to_eval = best_ckpt_path if best_ckpt_path.exists() else last_ckpt_path
    print(f"\n=== Final evaluation on {len(val_franco_full):,} val rows using {ckpt_to_eval} ===")
    best_model, src_vocab, tgt_vocab, _ = load_checkpoint(ckpt_to_eval, device=device)
    t_eval = time.time()
    final_res, final_preds = evaluate_model(
        best_model,
        src_vocab,
        tgt_vocab,
        val_franco_full,
        val_gold_full,
        beam_size=args.final_beam_size,
        length_penalty=args.length_penalty,
        batch_size=args.eval_batch_size,
        amp_dtype=amp_dtype,
        apply_clean=False,
    )
    print(
        f"[final | beam={args.final_beam_size}] ({time.time() - t_eval:.1f}s) "
        f"CER={final_res['CER'] * 100:.2f}% | WER={final_res['WER'] * 100:.2f}% | "
        f"EXACT={final_res['EXACT'] * 100:.2f}%"
    )

    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    pred_path = results_dir / f"dev_preds_{args.run_name}.csv"
    pd.DataFrame({"Franco": val_franco_full, "gold": val_gold_full, "pred": final_preds}).to_csv(
        pred_path, index=False, encoding="utf-8"
    )
    notes = (
        f"d={args.d_model}, L={args.layers}, h={args.nhead}, ffn={args.ffn_dim}, "
        f"drop={args.dropout}, ls={args.label_smoothing}, rows={len(ds)}, beam={args.final_beam_size}"
    )
    log_experiment(args.run_name, notes, final_res, results_dir / "experiments.csv")
    print(f"[saved] predictions -> {pred_path}")
    print(f"[saved] experiment row -> {results_dir / 'experiments.csv'}")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Train/evaluate Character Transformer for Franco -> Arabic.")
    ap.add_argument("--overfit-test", action="store_true", help="Run 16-example overfit sanity check.")
    ap.add_argument("--eval-only", action="store_true", help="Evaluate an existing checkpoint on val.")
    ap.add_argument("--checkpoint", type=str, default="models/char_transformer_best.pt")

    ap.add_argument("--train", type=str, default="data/train_clean.csv")
    ap.add_argument("--val", type=str, default="data/val_clean.csv")
    ap.add_argument("--cache-dir", type=str, default="", help="Optional dir to cache encoded uint16 data.")
    ap.add_argument("--max-train-rows", type=int, default=50000, help="0 = use all 3.91M train rows.")
    ap.add_argument("--min-freq", type=int, default=5, help="Minimum char frequency in vocab.")
    ap.add_argument("--val-size", type=int, default=20000, help="Official team val benchmark size.")
    ap.add_argument("--fast-val-size", type=int, default=2000, help="Fast val subset during training.")

    # Model architecture
    ap.add_argument("--d-model", type=int, default=256)
    ap.add_argument("--nhead", type=int, default=4)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--ffn-dim", type=int, default=1024)
    ap.add_argument("--dropout", type=float, default=0.1)

    # Optimization
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--max-tokens", type=int, default=16384, help="Token budget per batch (24k-32k on A100).")
    ap.add_argument("--max-batch-size", type=int, default=256)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--label-smoothing", type=float, default=0.05)
    ap.add_argument("--warmup-steps", type=int, default=0, help="0 = auto 5% of total steps.")
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--patience", type=int, default=5, help="Early stopping eval patience (0 = off).")

    # Decoding & logging
    ap.add_argument("--beam-size", type=int, default=5, help="Beam size for --eval-only.")
    ap.add_argument("--final-beam-size", type=int, default=1, help="Beam size for end-of-training 20k eval.")
    ap.add_argument("--length-penalty", type=float, default=0.6)
    ap.add_argument("--eval-batch-size", type=int, default=64)
    ap.add_argument("--eval-every", type=int, default=0, help="Validate every N steps (e.g. 3000 on full data).")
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
