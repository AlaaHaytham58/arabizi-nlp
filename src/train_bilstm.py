"""
train_bilstm.py - train the char BiLSTM + Luong attention model (src/bilstm_attn.py).   (Person B)

Run from the repo root (Kaggle: after cell 2 of the starter notebook has set $DATA):
    python -X utf8 src/train_bilstm.py --train $DATA/train_clean.csv --val $DATA/val_clean.csv
    python -X utf8 src/train_bilstm.py --feat_mode onehot ...        # feature-comparison run
    python -X utf8 src/train_bilstm.py --max_train_lines 0 ...       # ALL train lines

What it does
  - reads the CSVs with keep_default_na=False ("NA"/"null" lines stay text)
  - builds the source/target character vocabularies from the TRAIN lines only
  - length-bucketed batches, mixed precision on GPU (torch.amp), gradient clipping 1.0
  - after every epoch: greedy-decodes the FIXED val sample (val.sample(n=20000, random_state=42),
    the same lines evaluate.py uses), scores it with src/metrics.py, and keeps the best CER
  - early stopping when val CER has not improved for --patience epochs
  - saves the best checkpoint (weights + vocab + hyperparams) to --save_path,
    best dev predictions to <out_dir>/dev_preds_<name>.csv, and appends one row to
    <out_dir>/experiments.csv (model, notes, CER, WER, EXACT)

Afterwards, score the checkpoint on the raw val set too:
    BILSTM_CKPT=<save_path> python -X utf8 src/evaluate.py --model bilstm_attn --name <name> --modes raw
"""
import argparse
import os
import random
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from bilstm_attn import (EOS, PAD, SOS, BiLSTMAttentionSeq2Seq, CharVocab, save_checkpoint,
                         translate)
from evaluate import log_result, run_model
from metrics import score

VAL_SAMPLE, VAL_SEED = 20000, 42     # same fixed sample as evaluate.py


def parse_args():
    ap = argparse.ArgumentParser(description="Train the char BiLSTM + attention seq2seq model.")
    ap.add_argument("--train", default="data/train_clean.csv")
    ap.add_argument("--val", default="data/val_clean.csv")
    ap.add_argument("--max_train_lines", type=int, default=50000, help="first N train lines; 0 = all")
    ap.add_argument("--feat_mode", choices=["trainable", "onehot"], default="trainable")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--hidden_size", type=int, default=256)
    ap.add_argument("--emb_dim", type=int, default=128, help="ignored for onehot (dim = vocab size)")
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--num_layers", type=int, default=2)
    ap.add_argument("--attn", choices=["dot", "general"], default="general")
    ap.add_argument("--max_len", type=int, default=600,
                    help="drop train pairs longer than this (chars); longer test lines are cut into sentences")
    ap.add_argument("--min_char_freq", type=int, default=3, help="rarer characters become <unk>")
    ap.add_argument("--patience", type=int, default=3, help="early stopping: epochs without better val CER")
    ap.add_argument("--val_n", type=int, default=VAL_SAMPLE,
                    help="score only the first N lines of the fixed 20k sample (faster; logged as such)")
    ap.add_argument("--max_steps", type=int, default=0, help="stop each epoch after N batches (0 = full; for tests)")
    ap.add_argument("--log_every", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--name", default=None, help="name in experiments.csv (default bilstm_attn_<feat_mode>)")
    ap.add_argument("--notes", default="")
    ap.add_argument("--save_path", default="/kaggle/working/models/bilstm_attn.pt")
    ap.add_argument("--out_dir", default="/kaggle/working/results")
    return ap.parse_args()


# ---------------- data ----------------
def read_pairs(path, nrows=None):
    df = pd.read_csv(path, keep_default_na=False, dtype=str, usecols=["franco", "egyptian"], nrows=nrows)
    return df["franco"].tolist(), df["egyptian"].tolist()


def load_val_sample(path, n):
    """The SAME lines as evaluate.load_sample('clean'), then the first n of them."""
    df = pd.read_csv(path, keep_default_na=False, dtype=str)
    if VAL_SAMPLE < len(df):
        df = df.sample(n=VAL_SAMPLE, random_state=VAL_SEED)
    df = df.iloc[:n]
    return df["franco"].tolist(), df["egyptian"].tolist()


class BucketBatcher:
    """Shuffle, then sort by source length inside pools of batch_size*100 lines, so each batch has
    lines of similar length (little padding); the batch order is shuffled again."""

    def __init__(self, src_ids, src_lens, tgt_ids, tgt_lens, batch_size, seed):
        self.src_ids, self.src_lens = src_ids, src_lens
        self.tgt_ids, self.tgt_lens = tgt_ids, tgt_lens
        self.src_off = np.concatenate([[0], np.cumsum(src_lens)[:-1]])
        self.tgt_off = np.concatenate([[0], np.cumsum(tgt_lens)[:-1]])
        self.batch_size = batch_size
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return (len(self.src_lens) + self.batch_size - 1) // self.batch_size

    def batches(self):
        perm = self.rng.permutation(len(self.src_lens))
        pool = self.batch_size * 100
        out = []
        for i in range(0, len(perm), pool):
            chunk = perm[i:i + pool]
            chunk = chunk[np.argsort(-self.src_lens[chunk], kind="stable")]
            out += [chunk[j:j + self.batch_size] for j in range(0, len(chunk), self.batch_size)]
        self.rng.shuffle(out)
        for idx in out:
            yield self.collate(idx)

    def collate(self, idx):
        B = len(idx)
        sl, tl = self.src_lens[idx], self.tgt_lens[idx]
        src = np.full((B, sl.max()), PAD, dtype=np.int64)
        tgt_in = np.full((B, tl.max() + 1), PAD, dtype=np.int64)
        tgt_out = np.full((B, tl.max() + 1), PAD, dtype=np.int64)
        for r, i in enumerate(idx):
            s, t = self.src_off[i], self.tgt_off[i]
            y = self.tgt_ids[t:t + tl[r]]
            src[r, :sl[r]] = self.src_ids[s:s + sl[r]]
            tgt_in[r, 0] = SOS                       # <sos> y1 .. yn   (decoder input)
            tgt_in[r, 1:tl[r] + 1] = y
            tgt_out[r, :tl[r]] = y                   # y1 .. yn <eos>   (what it must predict)
            tgt_out[r, tl[r]] = EOS
        return (torch.from_numpy(src), torch.from_numpy(sl.astype(np.int64)),
                torch.from_numpy(tgt_in), torch.from_numpy(tgt_out))


# ---------------- main ----------------
def main():
    args = parse_args()
    name = args.name or "bilstm_attn_%s" % args.feat_mode
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    print("device:", device, "| mixed precision:", use_amp)

    # data
    t0 = time.time()
    fr, ar = read_pairs(args.train, args.max_train_lines or None)
    n_read = len(fr)
    keep = [i for i, (f, a) in enumerate(zip(fr, ar))
            if f and a and len(f) <= args.max_len and len(a) <= args.max_len]
    fr, ar = [fr[i] for i in keep], [ar[i] for i in keep]
    print("train lines read %s, used %s (max_len %d)  [%.0f s]"
          % (format(n_read, ","), format(len(fr), ","), args.max_len, time.time() - t0))

    src_vocab = CharVocab.build(fr, args.min_char_freq)
    tgt_vocab = CharVocab.build(ar, args.min_char_freq)
    print("vocab: franco %d chars, arabic %d chars (incl. 4 specials)" % (len(src_vocab), len(tgt_vocab)))
    src_ids, src_lens = src_vocab.encode_many(fr)
    tgt_ids, tgt_lens = tgt_vocab.encode_many(ar)
    del fr, ar
    batcher = BucketBatcher(src_ids, src_lens, tgt_ids, tgt_lens, args.batch_size, args.seed)

    val_fr, val_gold = load_val_sample(args.val, args.val_n)
    val_label = "val_clean 20k" if len(val_gold) >= VAL_SAMPLE else "val_clean %d" % len(val_gold)
    print("val sample: %s lines" % format(len(val_gold), ","))

    # model
    hp = {"feat_mode": args.feat_mode, "emb_dim": args.emb_dim, "hidden_size": args.hidden_size,
          "num_layers": args.num_layers, "dropout": args.dropout, "attn": args.attn,
          "max_len": args.max_len, "min_char_freq": args.min_char_freq, "lr": args.lr,
          "batch_size": args.batch_size, "train_lines": len(src_lens)}
    model = BiLSTMAttentionSeq2Seq(len(src_vocab), len(tgt_vocab), args.feat_mode, args.emb_dim,
                                   args.hidden_size, args.num_layers, args.dropout, args.attn).to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    print("trainable parameters: %s" % format(sum(p.numel() for p in params), ","))
    opt = torch.optim.Adam(params, lr=args.lr)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=1)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    def predict_fn(lines):
        return translate(model, src_vocab, tgt_vocab, lines, device, max_src_len=args.max_len)

    best, best_epoch, bad = None, 0, 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        t_ep, tot_loss, tot_tok = time.time(), 0.0, 0
        for step, (src, src_len, tgt_in, tgt_out) in enumerate(batcher.batches(), 1):
            src, tgt_in, tgt_out = src.to(device), tgt_in.to(device), tgt_out.to(device)
            with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                logits = model(src, src_len, tgt_in)
            loss = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), tgt_out.reshape(-1),
                                   ignore_index=PAD)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt)
            scaler.update()

            n_tok = int((tgt_out != PAD).sum())
            tot_loss += loss.item() * n_tok
            tot_tok += n_tok
            if step % args.log_every == 0:
                print("  epoch %d step %d/%d  loss %.4f  [%.0f s]"
                      % (epoch, step, len(batcher), tot_loss / tot_tok, time.time() - t_ep))
            if args.max_steps and step >= args.max_steps:
                break

        # validation on the fixed sample, scored exactly like evaluate.py
        t_val = time.time()
        preds, _ = run_model(predict_fn, val_fr)
        res = score(preds, val_gold)
        sched.step(res["CER"])
        print("epoch %d  train loss %.4f  | val CER %.4f  WER %.4f  EXACT %.4f  | train %.0f s, val %.0f s"
              % (epoch, tot_loss / max(tot_tok, 1), res["CER"], res["WER"], res["EXACT"],
                 t_val - t_ep, time.time() - t_val))

        if best is None or res["CER"] < best["CER"]:
            best, best_epoch, bad = res, epoch, 0
            save_checkpoint(args.save_path, model, src_vocab, tgt_vocab, hp,
                            {"epoch": epoch, "val": dict(res)})
            os.makedirs(args.out_dir, exist_ok=True)
            pd.DataFrame({"Franco": val_fr, "gold": val_gold, "pred": preds}).to_csv(
                os.path.join(args.out_dir, "dev_preds_%s.csv" % name), index=False)
            print("  new best -> saved", args.save_path)
        else:
            bad += 1
            if bad >= args.patience:
                print("early stopping: no better val CER for %d epochs" % args.patience)
                break

    notes = "%s | char BiLSTM+Luong-%s attn, %s feats, %dx%d, %s train lines, best epoch %d" % (
        val_label, args.attn, args.feat_mode, args.num_layers, args.hidden_size,
        format(len(src_lens), ","), best_epoch)
    if args.notes:
        notes += "; " + args.notes
    os.makedirs(args.out_dir, exist_ok=True)
    log_result(name, notes, best, os.path.join(args.out_dir, "experiments.csv"))
    print("best val CER %.4f (epoch %d) -> row added to %s"
          % (best["CER"], best_epoch, os.path.join(args.out_dir, "experiments.csv")))


if __name__ == "__main__":
    main()
