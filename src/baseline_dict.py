"""
Baseline model (no neural net): a word dictionary.
For each Franco word, output the Arabic word it was most often paired with in
training. Unknown words fall back to simple letter rules.

Every neural model we train must BEAT this number, or it is not worth reporting.

    python src/baseline_dict.py --train data/train.csv --dev data/dev.csv
"""
import argparse
import json
import os
from collections import Counter, defaultdict

import pandas as pd

from metrics import score
from preprocess import detok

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


def fit(train):
    counts = defaultdict(Counter)
    for a, b in zip(train.franco_clean, train.egyptian_clean):
        aw, bw = a.split(), b.split()
        if len(aw) == len(bw):  # only use pairs we can align word-by-word
            for x, y in zip(aw, bw):
                counts[x][y] += 1
    return {w: c.most_common(1)[0][0] for w, c in counts.items()}


def predict(table, sentence):
    return " ".join(table.get(w, rule_translit(w)) for w in sentence.split())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="data/train.csv")
    ap.add_argument("--dev", default="data/dev.csv")
    ap.add_argument("--out", default="results/")
    args = ap.parse_args()

    train, dev = pd.read_csv(args.train), pd.read_csv(args.dev)
    table = fit(train)
    preds = [detok(predict(table, s)) for s in dev.franco_clean]
    golds = [detok(g) for g in dev.egyptian_clean]  # always score on detokenized text
    res = score(preds, golds)
    oov = sum(w not in table for s in dev.franco_clean for w in s.split())
    total = sum(len(s.split()) for s in dev.franco_clean)
    print(f"dictionary size: {len(table)}   dev OOV words: {oov / total:.1%}")
    print({k: round(v, 4) for k, v in res.items()})

    os.makedirs(args.out, exist_ok=True)
    pd.DataFrame({"Franco": dev.Franco, "gold": golds,
                  "pred": preds}).to_csv(
        os.path.join(args.out, "dev_preds_baseline_dict.csv"), index=False)
    log_result("baseline_dict", "word lookup + letter rules", res,
               os.path.join(args.out, "experiments.csv"))


def log_result(name, notes, res, path="results/experiments.csv"):
    """Everyone appends their dev scores here -> becomes the report's table."""
    row = pd.DataFrame([{"model": name, "notes": notes, **{k: round(v, 4) for k, v in res.items()}}])
    row.to_csv(path, mode="a", header=not os.path.exists(path), index=False)


if __name__ == "__main__":
    main()
