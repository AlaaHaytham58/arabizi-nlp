"""
Make the ONE shared split. Run once; everyone on the team uses the same 3 files.

    python src/split.py

What it does, in order:
1. Reads dataset.csv in pieces of 20,000 rows (so RAM stays low).
2. Puts each ROW (article) into train / val / test: 75% / 12.5% / 12.5%.
   We split by row BEFORE cutting into lines, so lines from the same article
   never end up in two different sets.
3. Drops rows where Franco and Arabic have a different number of lines
   (we can't tell which line goes with which).
4. Cuts each kept row into line pairs and saves:
   data/train.csv, data/val.csv, data/test.csv
   columns: row_id, line_no, franco, egyptian
"""
import hashlib
import os

import pandas as pd

DATA = "data/dataset.csv"
OUT = "data"
CHUNK = 20000


def which_set(row_id):
    """Same ID always goes to the same set (no randomness that changes)."""
    h = int(hashlib.md5(str(row_id).encode()).hexdigest(), 16) % 8
    if h == 0:
        return "val"    # 1/8 = 12.5%
    if h == 1:
        return "test"   # 1/8 = 12.5%
    return "train"      # 6/8 = 75%


def lines(text):
    return [l.strip() for l in str(text).split("\n") if l.strip()]


def main():
    paths = {s: os.path.join(OUT, f"{s}.csv") for s in ["train", "val", "test"]}
    for p in paths.values():
        if os.path.exists(p):
            os.remove(p)  # start fresh every run

    stats = {"rows": 0, "dropped_rows": 0, "train": 0, "val": 0, "test": 0}
    for chunk in pd.read_csv(DATA, chunksize=CHUNK):
        chunk = chunk.dropna(subset=["Franco", "Egyptian"])
        out = {"train": [], "val": [], "test": []}
        for rid, fr, eg in zip(chunk["ID"], chunk["Franco"], chunk["Egyptian"]):
            stats["rows"] += 1
            fl, el = lines(fr), lines(eg)
            if len(fl) != len(el) or not fl:
                stats["dropped_rows"] += 1
                continue
            s = which_set(rid)
            for i, (a, b) in enumerate(zip(fl, el)):
                out[s].append((rid, i, a, b))
        for s, recs in out.items():
            if recs:
                pd.DataFrame(recs, columns=["row_id", "line_no", "franco", "egyptian"]).to_csv(
                    paths[s], mode="a", header=not os.path.exists(paths[s]), index=False)
                stats[s] += len(recs)
        print(f"processed {stats['rows']} rows...", end="\r")

    print()
    print(f"rows read: {stats['rows']}   dropped (line counts differ): {stats['dropped_rows']}")
    print(f"line pairs ->  train: {stats['train']}   val: {stats['val']}   test: {stats['test']}")


if __name__ == "__main__":
    main()