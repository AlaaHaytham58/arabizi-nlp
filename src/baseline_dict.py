"""
Baseline model 0 (no neural net): a word dictionary + letter rules.
For each Franco word, output the Arabic word it was most often paired with in
training. Unknown words (never seen in training) fall back to simple letter rules.

Every neural model we train must BEAT this number, or it is not worth reporting.

Run from the repo root (after split.py and clean.py):
    python -X utf8 src/baseline_dict.py                        # learn from ALL of train_clean
    python -X utf8 src/baseline_dict.py --train_lines 200000   # quick test: first 200k train lines only

It scores on the FIXED val sample everyone uses:
    val_clean.csv, pandas .sample(n=20000, random_state=42)
and scores against the ORIGINAL Arabic text of those lines (with its diacritics etc.),
because that is what the Kaggle answers look like.

Writes:
    results/dev_preds_baseline_dict.csv   columns Franco, gold, pred (for error analysis)
    results/experiments.csv               one new row (only for a full run, not a quick test)
    models/baseline_dict.pkl              the learned dictionary (only for a full run)

Other scripts call   predict(list_of_franco) -> list_of_arabic   (team rule 5), e.g.
    python -X utf8 src/evaluate.py --model baseline_dict
It loads models/baseline_dict.pkl (or learns + saves it first if it is missing).
"""
import argparse
import csv
import os
import pickle
import time
from collections import Counter, defaultdict

import pandas as pd

from metrics import score
from preprocess import clean_arabic, clean_franco, detok

csv.field_size_limit(10**9)

# longest patterns first; only a fallback for words never seen in training
RULES = [("sh", "ش"), ("kh", "خ"), ("gh", "غ"), ("th", "ث"), ("ou", "و"),
         ("oo", "و"), ("ee", "ي"), ("2", "ء"), ("3", "ع"), ("5", "خ"),
         ("6", "ط"), ("7", "ح"), ("8", "ق"), ("9", "ص"), ("a", "ا"), ("b", "ب"),
         ("t", "ت"), ("g", "ج"), ("d", "د"), ("r", "ر"), ("z", "ز"), ("s", "س"),
         ("f", "ف"), ("q", "ق"), ("k", "ك"), ("l", "ل"), ("m", "م"), ("n", "ن"),
         ("h", "ه"), ("w", "و"), ("y", "ي"), ("i", "ي"), ("o", "و"), ("u", "و"),
         ("e", ""), ("j", "ج"), ("v", "ف"), ("p", "ب"), ("c", "ك"), ("x", "كس")]


def rule_translit(word):
    out, i = [], 0
    while i < len(word):
        for src, tgt in RULES:
            if word.startswith(src, i):
                out.append(tgt)
                i += len(src)
                break
        else:
            out.append(word[i])  # punctuation / unknown: keep as is
            i += 1
    res = "".join(out)
    return res.replace("?", "؟").replace(",", "،") or word


def franco_tokens(text):
    # lower case, squeeze 3+ repeated letters, punctuation as separate words
    return clean_franco(text).split()


def arabic_tokens(text):
    # punctuation as separate words, but KEEP diacritics and tatweel:
    # the gold answers have them, so the dictionary must be able to output them
    return clean_arabic(text, strip_diacritics=False, strip_tatweel=False).split()


def fit(path, max_lines=0):
    """Read the train file ONE LINE AT A TIME (low RAM) and count word pairs.
    Returns (table, lines_read, lines_used)."""
    counts = defaultdict(Counter)
    lines = used = 0
    with open(path, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if max_lines and lines >= max_lines:
                break
            lines += 1
            fw, aw = franco_tokens(row["franco"]), arabic_tokens(row["egyptian"])
            if len(fw) == len(aw):  # only lines we can align word by word
                used += 1
                for x, y in zip(fw, aw):
                    counts[x][y] += 1
            if lines % 500000 == 0:
                print("  read %d train lines..." % lines)
    # keep only the most common Arabic word per Franco word;
    # popitem() frees the big counts as we go
    table = {}
    while counts:
        w, c = counts.popitem()
        table[w] = c.most_common(1)[0][0]
    return table, lines, used


def predict_one(table, sentence):
    """One Franco sentence -> one Arabic sentence."""
    return detok(" ".join(table.get(w, rule_translit(w)) for w in franco_tokens(sentence)))


# ---------------- team standard: predict(list) -> list (README rule 5) ----------------
MODEL_FILE = "models/baseline_dict.pkl"   # models/ is not in git (too big)
_table = None


def save_table(table, path=MODEL_FILE):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(table, f, protocol=pickle.HIGHEST_PROTOCOL)


def load_table(path=MODEL_FILE, train="data/train_clean.csv"):
    """The dictionary saved by a full run; if there is none yet, learn it now and save it."""
    if os.path.exists(path):
        with open(path, "rb") as f:
            return pickle.load(f)
    print("no saved dictionary in %s -> learning it from %s (~2.5 min)" % (path, train))
    table, _, _ = fit(train)
    save_table(table, path)
    return table


def predict(sentences):
    """List of Franco lines -> list of Arabic lines. Used by evaluate.py / make_submission.py."""
    global _table
    if _table is None:
        _table = load_table()
    return [predict_one(_table, s) for s in sentences]


def peak_ram_gb():
    try:
        import psutil
        mem = psutil.Process().memory_info()
        return getattr(mem, "peak_wset", mem.rss) / 1e9
    except ImportError:
        return float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="data/train_clean.csv")
    ap.add_argument("--dev", default="data/val_clean.csv")
    ap.add_argument("--sample", type=int, default=20000, help="fixed val sample size (0 = all val)")
    ap.add_argument("--train_lines", type=int, default=0, help="0 = all; e.g. 200000 for a quick test")
    ap.add_argument("--out", default="results/")
    args = ap.parse_args()

    t0 = time.time()
    table, n_lines, n_used = fit(args.train, args.train_lines)
    print(f"train lines read: {n_lines:,}   used (same word count): {n_used:,} ({n_used / n_lines:.1%})")
    print(f"dictionary size: {len(table):,} Franco words   (learning took {time.time() - t0:.0f} s)")
    if not args.train_lines:
        save_table(table)   # so evaluate.py / make_submission.py can use it without relearning
        print("dictionary saved to", MODEL_FILE)

    dev = pd.read_csv(args.dev, keep_default_na=False)
    if args.sample and args.sample < len(dev):
        dev = dev.sample(n=args.sample, random_state=42)  # the SAME lines for everyone
    preds = [predict_one(table, s) for s in dev.franco]
    golds = dev.egyptian.tolist()  # the original Arabic, NOT a cleaned copy
    res = score(preds, golds)

    tokens = [w for s in dev.franco for w in franco_tokens(s)]
    oov = sum(w not in table for w in tokens)
    print(f"val lines scored: {len(dev):,}   unknown (OOV) Franco words: {oov / len(tokens):.1%}")
    print({k: round(v, 4) for k, v in res.items()})
    print(f"peak RAM used: {peak_ram_gb():.1f} GB")

    os.makedirs(args.out, exist_ok=True)
    pd.DataFrame({"Franco": dev.franco.tolist(), "gold": golds, "pred": preds}).to_csv(
        os.path.join(args.out, "dev_preds_baseline_dict.csv"), index=False)
    if args.train_lines:
        print("quick test -> NOT added to experiments.csv")
    else:
        log_result("baseline_dict",
                   f"word lookup + letter rules; train_clean {n_lines:,} lines; val_clean 20k sample",
                   res, os.path.join(args.out, "experiments.csv"))
        print("added a row to", os.path.join(args.out, "experiments.csv"))


def log_result(name, notes, res, path="results/experiments.csv"):
    """Everyone appends their dev scores here -> becomes the report's table."""
    row = pd.DataFrame([{"model": name, "notes": notes, **{k: round(v, 4) for k, v in res.items()}}])
    row.to_csv(path, mode="a", header=not os.path.exists(path), index=False)


if __name__ == "__main__":
    main()
