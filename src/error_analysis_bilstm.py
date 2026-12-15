"""
error_analysis_bilstm.py - where does a model go wrong?   (Person A, step 9)

Reads a dev-predictions file (columns franco/Franco, gold, pred: what evaluate.py and
train_bilstm.py write) and reports:
  1. per-line CER (same edit distance as src/metrics.py: rapidfuzz Levenshtein)
  2. summary: corpus CER/WER/EXACT (metrics.score), median and 90th-percentile line CER,
     CER by Franco length bucket, top 15 character substitutions / deletions / insertions
  3. a seeded random sample of wrong lines -> results/bilstm_error_sample.txt

Run from the repo root:
    python -X utf8 src/error_analysis_bilstm.py
    python -X utf8 src/error_analysis_bilstm.py --preds results/dev_preds_baseline_dict.csv --out results/baseline_error_sample.txt
"""
import argparse
import os
from collections import Counter

import numpy as np
import pandas as pd
from rapidfuzz.distance import Levenshtein

from metrics import edit_distance, score

BUCKETS = [(0, 20), (21, 50), (51, 100), (101, 200), (201, 400), (401, 600), (601, 10**9)]


def show(c):
    """Make invisible characters visible in the tables."""
    return {" ": "␣", "\n": "\\n", "\t": "\\t", "": "∅"}.get(c, c)


def load(path):
    df = pd.read_csv(path, keep_default_na=False, dtype=str)
    df.columns = [c.lower() for c in df.columns]     # Franco / franco both work
    missing = {"franco", "gold", "pred"} - set(df.columns)
    if missing:
        raise SystemExit("missing columns %s in %s (have %s)" % (sorted(missing), path, list(df.columns)))
    for c in ("franco", "gold", "pred"):
        df[c] = df[c].str.strip()                    # metrics.score strips too
    return df


def char_errors(golds, preds):
    """Count character edits turning gold into pred: substitutions (gold->pred), deletions
    (gold char missing in pred), insertions (extra pred char)."""
    subs, dels, ins = Counter(), Counter(), Counter()
    for g, p in zip(golds, preds):
        if g == p:
            continue
        for op in Levenshtein.editops(g, p):
            if op.tag == "replace":
                subs[(g[op.src_pos], p[op.dest_pos])] += 1
            elif op.tag == "delete":
                dels[g[op.src_pos]] += 1
            else:
                ins[p[op.dest_pos]] += 1
    return subs, dels, ins


def main():
    ap = argparse.ArgumentParser(description="Error analysis of a dev predictions file.")
    ap.add_argument("--preds", default="results/dev_preds_bilstm_full_512.csv")
    ap.add_argument("--out", default="results/bilstm_error_sample.txt")
    ap.add_argument("--n", type=int, default=60, help="wrong lines in the sample")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--top", type=int, default=15)
    args = ap.parse_args()

    df = load(args.preds)
    df["dist"] = [edit_distance(p, g) for p, g in zip(df.pred, df.gold)]
    df["gold_len"] = [max(len(g), 1) for g in df.gold]     # same denominator as metrics.score
    df["cer"] = df.dist / df.gold_len
    df["flen"] = df.franco.str.len()

    L = []
    w = L.append
    res = score(df.pred.tolist(), df.gold.tolist())
    wrong = df[df.dist > 0]
    w("ERROR ANALYSIS: %s" % args.preds)
    w("lines %s | corpus CER %.4f  WER %.4f  EXACT %.4f   (metrics.score)"
      % (format(len(df), ","), res["CER"], res["WER"], res["EXACT"]))
    w("exact match: %.2f%% of lines (%s wrong)" % (100 * (df.dist == 0).mean(), format(len(wrong), ",")))
    w("per-line CER: mean %.4f | median %.4f | 90th pct %.4f | 99th pct %.4f | max %.4f"
      % (df.cer.mean(), df.cer.median(), np.percentile(df.cer, 90), np.percentile(df.cer, 99), df.cer.max()))
    w("per-line CER over WRONG lines only: median %.4f | 90th pct %.4f"
      % (wrong.cer.median(), np.percentile(wrong.cer, 90)))
    w("empty predictions: %d" % (df.pred == "").sum())

    w("")
    w("=== CER by Franco length (chars) ===")
    w("%-10s %8s %9s %11s %9s %9s %14s" % ("bucket", "lines", "% lines", "% gold chr", "CER", "EXACT",
                                             "% of all errs"))
    tot_chars, tot_err = df.gold_len.sum(), df.dist.sum()
    for lo, hi in BUCKETS:
        b = df[(df.flen >= lo) & (df.flen <= hi)]
        if not len(b):
            continue
        name = "%d-%d" % (lo, hi) if hi < 10**9 else "%d+" % lo
        w("%-10s %8s %8.1f%% %10.1f%% %9.4f %8.1f%% %13.1f%%"
          % (name, format(len(b), ","), 100 * len(b) / len(df), 100 * b.gold_len.sum() / tot_chars,
             b.dist.sum() / b.gold_len.sum(), 100 * (b.dist == 0).mean(), 100 * b.dist.sum() / tot_err))

    subs, dels, ins = char_errors(df.gold.tolist(), df.pred.tolist())
    n_ops = sum(subs.values()) + sum(dels.values()) + sum(ins.values())
    w("")
    w("=== character edits (gold -> pred): %s total = %s substitutions, %s deletions, %s insertions ==="
      % (format(n_ops, ","), format(sum(subs.values()), ","), format(sum(dels.values()), ","),
         format(sum(ins.values()), ",")))
    w("(editops picks ONE optimal alignment, so the total can differ slightly from the CER numerator)")
    tables = [("SUBSTITUTIONS  gold -> pred", [("%s -> %s" % (show(g), show(p)), n) for (g, p), n in subs.most_common(args.top)]),
              ("DELETIONS  (gold char missing in pred)", [(show(c), n) for c, n in dels.most_common(args.top)]),
              ("INSERTIONS  (extra char in pred)", [(show(c), n) for c, n in ins.most_common(args.top)])]
    for title, rows in tables:
        w("")
        w("--- top %d %s ---" % (args.top, title))
        for k, (label, n) in enumerate(rows, 1):
            w("%3d. %-10s %8s  %5.2f%% of all edits" % (k, label, format(n, ","), 100 * n / n_ops))

    summary = "\n".join(L)
    print(summary)

    # seeded sample of wrong lines
    sample = wrong.sample(n=min(args.n, len(wrong)), random_state=args.seed)
    E = ["%d WRONG PREDICTIONS (random sample, seed %d) from %s" % (len(sample), args.seed, args.preds),
         "cer = this line's edit distance / gold length", ""]
    for k, (i, r) in enumerate(sample.iterrows(), 1):
        E += ["[%d] row %d   cer %.3f   (%d edits / %d gold chars)" % (k, i, r.cer, r.dist, r.gold_len),
              "  FRANCO: " + r.franco, "  GOLD  : " + r.gold, "  PRED  : " + r.pred, ""]
    examples = "\n".join(E)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(summary + "\n\n" + "=" * 100 + "\n\n" + examples)
    print("\n" + "=" * 100 + "\n")
    print(examples)
    print("saved summary + sample to", args.out)


if __name__ == "__main__":
    main()
