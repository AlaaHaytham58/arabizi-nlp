"""
Make the ONE shared train/dev split. Run it once; everyone uses the same files.

    python src/split.py --data data/dataset.csv --out data/ --dev-size 20000

Output: data/train.csv, data/dev.csv (columns: ID, Franco, Egyptian, plus cleaned
versions franco_clean, egyptian_clean).
"""
import argparse
import os

import pandas as pd

from preprocess import clean_arabic, clean_franco

SEED = 42  # never change this, or our dev numbers stop being comparable


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/dataset.csv")
    ap.add_argument("--out", default="data/")
    ap.add_argument("--dev-size", type=int, default=20000)
    args = ap.parse_args()

    df = pd.read_csv(args.data)
    before = len(df)
    df = df.dropna(subset=["Franco", "Egyptian"])
    df["franco_clean"] = df["Franco"].map(clean_franco)
    df["egyptian_clean"] = df["Egyptian"].map(clean_arabic)
    df = df[(df.franco_clean != "") & (df.egyptian_clean != "")]
    print(f"rows: {before} -> {len(df)} after dropping empty")

    # split by UNIQUE input sentence so the same sentence is not in both sets
    # (otherwise dev would just test memorization and look too good)
    uniq = df["franco_clean"].drop_duplicates().sample(frac=1.0, random_state=SEED)
    dev_keys = set(uniq.iloc[: args.dev_size])
    is_dev = df["franco_clean"].isin(dev_keys)
    train, dev = df[~is_dev], df[is_dev]

    os.makedirs(args.out, exist_ok=True)
    train.to_csv(os.path.join(args.out, "train.csv"), index=False)
    dev.to_csv(os.path.join(args.out, "dev.csv"), index=False)
    print(f"train: {len(train)}  dev: {len(dev)}")


if __name__ == "__main__":
    main()
