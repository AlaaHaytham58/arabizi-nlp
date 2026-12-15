"""
evaluate.py - score ANY model the same way, and log the result.   (Person A, step 7)

Every model file must have   predict(list_of_franco_sentences) -> list_of_arabic
(README team rule 5). evaluate.py calls it on two FIXED test sets:

  clean : 20,000 lines of data/val_clean.csv  (pandas .sample(n=20000, random_state=42))
          -> the number we use to COMPARE team models. Same lines as the baseline's score.
  raw   : 20,000 lines of data/val.csv, the val split BEFORE clean.py (same sample rule)
          -> our best guess of the REAL hidden-test score. The input is prepared exactly
             like on test day (see run_model) and the gold answers are NOT cleaned:
             they still have copied English words, ٠-٩ digits, emoji, and the lines
             clean.py would have dropped.
          If data/val.csv is missing (e.g. on Kaggle), raw is skipped with a message.

How to use it
  1) Command line, for a model file in src/ (run from the repo root):
       python -X utf8 src/evaluate.py --model baseline_dict --notes "word lookup + letter rules"
       python -X utf8 src/evaluate.py --model baseline_dict --quick 500   # fast check, writes NOTHING
       python -X utf8 src/evaluate.py --model baseline_dict --modes raw   # only the raw set
  2) From your own code or a Kaggle notebook:
       import sys; sys.path.append("src")
       from evaluate import evaluate
       evaluate(my_predict, "char_transformer", "6 layers, 10 epochs", data_dir=DATA)

Writes (not for --quick)
  results/experiments.csv            one row per test set; notes start with "val_clean 20k" or "val RAW 20k"
  results/dev_preds_<name>.csv       clean set: columns Franco, gold, pred  (README team rule 4)
  results/dev_preds_<name>_raw.csv   raw set: same columns + "how" (model / copied)
"""
import argparse
import importlib
import os
import time

import pandas as pd

from clean import ARABIC_LETTER, LATIN_LETTER, clean_franco_input
from metrics import score

SAMPLE_SIZE = 20000
SEED = 42
FILES = {"clean": "val_clean.csv", "raw": "val.csv"}
LABELS = {"clean": "val_clean 20k", "raw": "val RAW 20k"}


# ---------------- test-day input handling (make_submission.py uses the same code) ----------------
def needs_model(text):
    """True when the line really is Franco (more Latin letters than Arabic letters).
    False when it is already Arabic, or has no letters at all (numbers, '---', phone numbers).
    Checked on all 608k raw val lines: copying those lines as the answer gives
    CER 10.7% (mostly-Arabic lines, 4.55% of lines) and 82% exact (no letters, 0.05%).
    Lines with only a FEW Arabic letters (1.87%) still go to the model: copying them is useless."""
    return len(LATIN_LETTER.findall(text)) > len(ARABIC_LETTER.findall(text))


def run_model(predict_fn, franco_lines):
    """Prepare the input like on test day and call the model ONCE.
    - lines that need the model are cleaned with clean_franco_input() (same as the training data)
    - the other lines are copied as the answer, ORIGINAL text (a bit better than the cleaned text)
    Returns (predictions, how): how[i] is "model" or "copied"."""
    preds = [str(t) for t in franco_lines]
    how = ["copied"] * len(preds)
    todo = [i for i, t in enumerate(preds) if needs_model(t)]
    outputs = list(predict_fn([clean_franco_input(preds[i]) for i in todo]))
    if len(outputs) != len(todo):
        raise ValueError("predict() got %d lines but returned %d" % (len(todo), len(outputs)))
    for i, out in zip(todo, outputs):
        preds[i] = "" if out is None else str(out)
        how[i] = "model"
    return preds, how


# ---------------- the fixed test sets ----------------
def load_sample(mode, data_dir="data", n=SAMPLE_SIZE):
    """The fixed sample of one test set: (franco_list, gold_list), or None if the file is missing."""
    path = os.path.join(data_dir, FILES[mode])
    if not os.path.exists(path):
        return None
    # keep_default_na=False: otherwise lines like "NA" or "null" become empty
    df = pd.read_csv(path, keep_default_na=False, dtype=str)
    if n and n < len(df):
        df = df.sample(n=n, random_state=SEED)   # the SAME lines for everyone
    return df["franco"].tolist(), df["egyptian"].tolist()


def log_result(name, notes, res, path="results/experiments.csv"):
    """Same columns as the rows already in experiments.csv: model, notes, CER, WER, EXACT."""
    row = pd.DataFrame([{"model": name, "notes": notes, **{k: round(v, 4) for k, v in res.items()}}])
    row.to_csv(path, mode="a", header=not os.path.exists(path), index=False)


# ---------------- main function ----------------
def evaluate(predict_fn, name, notes="", modes=("clean", "raw"), data_dir="data",
             out_dir="results", quick=0):
    """Score predict_fn on each test set in `modes`.
    quick=N: only the first N lines of each fixed sample, and write NOTHING (for testing).
    Returns {mode: {"CER": .., "WER": .., "EXACT": ..}}."""
    results = {}
    for mode in modes:
        sample = load_sample(mode, data_dir)
        if sample is None:
            print("[%s] SKIPPED: %s not found in %s" % (mode, FILES[mode], data_dir))
            continue
        franco, gold = sample
        if quick:
            franco, gold = franco[:quick], gold[:quick]

        t0 = time.time()
        preds, how = run_model(predict_fn, franco)
        seconds = time.time() - t0
        res = score(preds, gold)
        results[mode] = res

        copied = how.count("copied")
        empty = sum(1 for p, h in zip(preds, how) if h == "model" and p.strip() == "")
        print("[%s] %s lines  CER %.4f  WER %.4f  EXACT %.4f   (model time %.0f s)"
              % (mode, format(len(gold), ","), res["CER"], res["WER"], res["EXACT"], seconds))
        print("       copied as-is (already Arabic / no letters): %d lines" % copied)
        if empty:
            print("       WARNING: the model returned %d EMPTY lines" % empty)

        if quick:
            continue
        os.makedirs(out_dir, exist_ok=True)
        table = pd.DataFrame({"Franco": franco, "gold": gold, "pred": preds})
        if mode == "raw":
            table["how"] = how
        suffix = "" if mode == "clean" else "_" + mode
        table.to_csv(os.path.join(out_dir, "dev_preds_%s%s.csv" % (name, suffix)), index=False)
        log_result(name, LABELS[mode] + (" | " + notes if notes else ""), res,
                   os.path.join(out_dir, "experiments.csv"))

    if quick:
        print("quick test (%d lines) -> nothing written" % quick)
    elif results:
        print("added %d row(s) to %s" % (len(results), os.path.join(out_dir, "experiments.csv")))
    return results


def main():
    ap = argparse.ArgumentParser(description="Score a model on the fixed val samples.")
    ap.add_argument("--model", required=True, help="file name in src/ without .py, e.g. baseline_dict")
    ap.add_argument("--name", default=None, help="name in experiments.csv (default: same as --model)")
    ap.add_argument("--notes", default="", help="what is special about this run")
    ap.add_argument("--modes", default="clean,raw", help="clean, raw, or clean,raw")
    ap.add_argument("--quick", type=int, default=0, help="only N lines per set, write nothing")
    ap.add_argument("--data", default="data", help="folder with val_clean.csv / val.csv")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    model = importlib.import_module(args.model)
    evaluate(model.predict, args.name or args.model, args.notes, args.modes.split(","),
             args.data, args.out, args.quick)


if __name__ == "__main__":
    main()
