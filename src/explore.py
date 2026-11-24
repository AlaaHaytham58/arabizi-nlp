"""
Step 1 of the project: LOOK at the data before modeling. Paste the output in the
team chat - the answers decide which models make sense.

    python src/explore.py --data data/dataset.csv
"""
import argparse
from collections import Counter

import pandas as pd

from preprocess import clean_arabic, clean_franco


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/dataset.csv")
    ap.add_argument("--sample", type=int, default=0, help="0 = use all rows")
    args = ap.parse_args()

    df = pd.read_csv(args.data).dropna(subset=["Franco", "Egyptian"])
    if args.sample:
        df = df.sample(args.sample, random_state=0)
    f = df["Franco"].map(clean_franco)
    e = df["Egyptian"].map(clean_arabic)

    fw, ew = f.str.split().str.len(), e.str.split().str.len()
    print("rows:", len(df))
    print("duplicate Franco sentences:", f.duplicated().sum())
    print("\nwords per sentence (franco):\n", fw.describe().round(1).to_string())
    print("\nchars per sentence (franco):\n", f.str.len().describe().round(1).to_string())

    # KEY QUESTION: does each Franco word map to exactly one Arabic word?
    same = (fw == ew).mean()
    print(f"\n*** same number of words in input and output: {same:.1%} ***")
    print("    (high -> we can model word-by-word; low -> need full seq2seq)")

    print("\nFranco chars:", "".join(sorted(Counter("".join(f)).keys())))
    print("Arabic chars:", "".join(sorted(Counter("".join(e)).keys())))
    has_diac = df["Egyptian"].astype(str).str.contains(r"[ً-ْ]").mean()
    print(f"targets containing diacritics: {has_diac:.1%}")

    # how ambiguous is the word mapping?
    pairs = Counter()
    for a, b in zip(f[fw == ew], e[fw == ew]):
        pairs.update(zip(a.split(), b.split()))
    by_word = {}
    for (fr, ar), c in pairs.items():
        by_word.setdefault(fr, Counter())[ar] = c
    amb = sum(1 for v in by_word.values() if len(v) > 1)
    print(f"\nunique Franco words: {len(by_word)}, with >1 Arabic spelling: {amb}")
    top = sorted(by_word.items(), key=lambda kv: -sum(kv[1].values()))[:15]
    for fr, cnt in top:
        print(f"  {fr:12s} -> {cnt.most_common(3)}")

    print("\n5 random examples:")
    for a, b in zip(f.head(5), e.head(5)):
        print("  ", a, " | ", b)


if __name__ == "__main__":
    main()
