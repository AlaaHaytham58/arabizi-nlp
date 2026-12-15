"""
Test deterministic Arabic post-processing rules on saved BiLSTM dev predictions.

Each rule is applied ALONE to the raw predictions and scored with src/metrics.py
(same corpus CER / WER / EXACT as evaluate.py). A final row combines only the
rules that strictly lowered CER, applied in the order listed below.

Run (CPU, a few seconds):
    python -X utf8 src/test_postprocess.py
    python -X utf8 src/test_postprocess.py --preds results/dev_preds_other.csv
"""
import argparse
import os
import re
import sys
import unicodedata

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from metrics import score  # noqa: E402

TAN_FATH = "ً"   # tanween fath  ً
ALEF = "ا"       # alef          ا

ZW_RE = re.compile("[​‌‍﻿]")
MULTISPACE_RE = re.compile(r"[ \t]{2,}")
PUNCT_SPACE_RE = re.compile(r"\s+([،؛؟!.])")
WAW_JOIN_RE = re.compile(r"(?<!\S)و (?=ال)")          # standalone و then space then ال
HARAKAT_RE = re.compile("[ً-ْ]")


def tanween_after_alef(s):       # ًا -> اً
    return s.replace(TAN_FATH + ALEF, ALEF + TAN_FATH)


def tanween_before_alef(s):      # اً -> ًا
    return s.replace(ALEF + TAN_FATH, TAN_FATH + ALEF)


def strip_zw_collapse_ws(s):
    return MULTISPACE_RE.sub(" ", ZW_RE.sub("", s)).strip()


def punct_space(s):
    return PUNCT_SPACE_RE.sub(r"\1", s)


def waw_join(s):
    return WAW_JOIN_RE.sub("و", s)


def strip_diacritics(s):
    return HARAKAT_RE.sub("", s)


def nfc(s):
    return unicodedata.normalize("NFC", s)


RULES = [
    ("tanween_after_alef", tanween_after_alef),
    ("tanween_before_alef", tanween_before_alef),
    ("strip_zw_collapse_ws", strip_zw_collapse_ws),
    ("punct_space", punct_space),
    ("waw_join", waw_join),
    ("strip_diacritics", strip_diacritics),
    ("nfc", nfc),
]


def count(lines, sub):
    return sum(s.count(sub) for s in lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", default="results/dev_preds_bilstm_full_512.csv")
    args = ap.parse_args()

    df = pd.read_csv(args.preds, keep_default_na=False, dtype=str)
    df.columns = [c.lower() for c in df.columns]
    gold, pred = df["gold"].tolist(), df["pred"].tolist()
    print("loaded %d lines from %s\n" % (len(df), args.preds))

    # 1. tanween placement counts
    print("tanween placement counts:")
    print("  %-26s %8s %8s" % ("pattern", "gold", "pred"))
    for label, sub in [("tanween-before-alef  ًا", TAN_FATH + ALEF),
                       ("alef-before-tanween  اً", ALEF + TAN_FATH)]:
        print("  %-26s %8d %8d" % (label, count(gold, sub), count(pred, sub)))
    print()

    # 2. each rule alone vs. the raw baseline
    base = score(pred, gold)
    rows = [("baseline (raw)", base, 0)]
    improving = []
    for name, fn in RULES:
        new = [fn(p) for p in pred]
        res = score(new, gold)
        changed = sum(a != b for a, b in zip(pred, new))
        rows.append((name, res, changed))
        if res["CER"] < base["CER"]:
            improving.append((name, fn))

    # 3. combine the strictly-improving rules (in list order)
    if improving:
        new = pred
        for _, fn in improving:
            new = [fn(p) for p in new]
        res = score(new, gold)
        changed = sum(a != b for a, b in zip(pred, new))
        rows.append(("combined: " + " + ".join(n for n, _ in improving), res, changed))
    else:
        rows.append(("combined: (no rule improved CER)", base, 0))

    print("| rule | CER | delta_CER | WER | EXACT | lines_changed |")
    print("|---|---|---|---|---|---|")
    for name, r, changed in rows:
        print("| %s | %.5f | %+.5f | %.5f | %.4f | %d |" % (
            name, r["CER"], r["CER"] - base["CER"], r["WER"], r["EXACT"], changed))


if __name__ == "__main__":
    main()
