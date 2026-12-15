"""Automatic Error Analysis & 50-Example Inspection Generator (Project Task 29).

Reads any saved `results/dev_preds_<run>.csv` (`Franco, gold, pred`), computes official
metrics via `src/metrics.py`, categorizes every wrong prediction into concrete Arabizi/Arabic
error types, and writes:
  1) `results/error_summary_<stem>.txt` : full statistics + report-ready markdown table + worst 10 rows
  2) `results/error_50_<stem>.csv`      : 50 sampled wrong outputs labeled by error category

Example:
  python -X utf8 src/error_analysis.py \
      --preds results/dev_preds_arabizinet_full_512_l2r.csv \
      --out-dir results --n-samples 50 --seed 42
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import random
import re

import pandas as pd

try:
    from rapidfuzz.distance import Levenshtein as _RFLevenshtein

    def _edit_distance(a: str, b: str) -> int:
        return int(_RFLevenshtein.distance(a, b))
except ImportError:
    try:
        from metrics import edit_distance as _edit_distance
    except ImportError:
        from src.metrics import edit_distance as _edit_distance

try:
    from metrics import score
except ImportError:
    from src.metrics import score

ARABIC_DIACRITICS = re.compile(r"[\u064B-\u065F\u0670\u0640]")
PUNCT_WS = re.compile(r"[\s\.,!?;:،؛؟\-_\"'()\[\]{}/\\]+")
DIGITS_RE = re.compile(r"[0-9\u0660-\u0669]")

CATEGORY_DESCRIPTIONS = {
    "whitespace_punct": "Whitespace / punctuation only (word split or punctuation diff)",
    "diacritics_only": "Arabic diacritics / tashkeel / tatweel only",
    "hamza_alef_only": "Hamza / Alef normalization only (أ/إ/آ vs ا, ؤ/ئ)",
    "taa_yaa_only": "Taa Marbouta / Yaa only (ة vs ه, ى vs ي)",
    "digits_numbers": "Numeric digits mismatch (0-9 / ٠-٩ / spelled numbers)",
    "length_truncation": "Severe length mismatch / truncation / repetition",
    "minor_char_1_2": "Minor 1-2 char phonetic/spelling diff (e.g. ق/ك, ض/د, ذ/ز, vowel)",
    "lexical_major": "Larger phonetic / dialectal / lexical mismatch (3+ edits)",
}


def _strip_diacritics(s: str) -> str:
    return ARABIC_DIACRITICS.sub("", s)


def _norm_hamza(s: str) -> str:
    return (
        _strip_diacritics(s)
        .replace("أ", "ا")
        .replace("إ", "ا")
        .replace("آ", "ا")
        .replace("ٱ", "ا")
        .replace("ؤ", "و")
        .replace("ئ", "ي")
    )


def _norm_taa_yaa(s: str) -> str:
    return _strip_diacritics(s).replace("ة", "ه").replace("ى", "ي")


def _norm_ws_punct(s: str) -> str:
    return PUNCT_WS.sub("", s)


def classify_error(gold: str, pred: str, edits: int) -> str:
    """Assign a primary diagnostic category to a wrong (gold != pred) prediction."""
    if edits == 0:
        return "exact"
    if _norm_ws_punct(gold) == _norm_ws_punct(pred):
        return "whitespace_punct"
    if _strip_diacritics(gold) == _strip_diacritics(pred):
        return "diacritics_only"
    if _norm_hamza(gold) == _norm_hamza(pred):
        return "hamza_alef_only"
    if _norm_taa_yaa(gold) == _norm_taa_yaa(pred):
        return "taa_yaa_only"

    g_len = max(1, len(gold))
    p_len = len(pred)
    if p_len == 0 or p_len < 0.75 * g_len or p_len > 1.30 * g_len:
        return "length_truncation"

    if DIGITS_RE.findall(gold) != DIGITS_RE.findall(pred):
        return "digits_numbers"

    if edits <= 2:
        return "minor_char_1_2"
    return "lexical_major"


def analyze_predictions(
    preds_csv: str | Path,
    out_dir: str | Path = "results",
    n_samples: int = 50,
    seed: int = 42,
) -> tuple[Path, Path]:
    preds_path = Path(preds_csv)
    df = pd.read_csv(preds_path, keep_default_na=False)
    for col in ("Franco", "gold", "pred"):
        if col not in df.columns:
            raise ValueError(f"{preds_path} must contain columns Franco, gold, pred (found {list(df.columns)})")

    francos = df["Franco"].tolist()
    golds = df["gold"].tolist()
    preds = df["pred"].tolist()

    overall = score(preds, golds)
    total_rows = len(df)

    wrong_rows: list[dict] = []
    cat_counts: Counter[str] = Counter()
    cat_edits: Counter[str] = Counter()
    total_edits = 0
    total_gold_chars = 0

    for idx, (fr, g, p) in enumerate(zip(francos, golds, preds)):
        g_len = len(g)
        total_gold_chars += g_len
        if g == p:
            continue
        ed = _edit_distance(p, g)
        total_edits += ed
        cat = classify_error(g, p, ed)
        cat_counts[cat] += 1
        cat_edits[cat] += ed
        row_cer = ed / max(1, g_len)
        wrong_rows.append(
            {
                "row_idx": idx,
                "category": cat,
                "cer": round(row_cer, 4),
                "edits": ed,
                "gold_len": g_len,
                "pred_len": len(p),
                "Franco": fr,
                "gold": g,
                "pred": p,
            }
        )

    n_wrong = len(wrong_rows)
    n_exact = total_rows - n_wrong

    # Stratified sample of n_samples wrong outputs so every category is represented in the 50 examples
    rng = random.Random(seed)
    sampled: list[dict] = []
    if n_wrong <= n_samples:
        sampled = list(wrong_rows)
    else:
        by_cat: dict[str, list[dict]] = {}
        for row in wrong_rows:
            by_cat.setdefault(row["category"], []).append(row)
        for rows in by_cat.values():
            rng.shuffle(rows)

        # Allocate proportionally with at least 1 sample per non-empty category
        quotas: dict[str, int] = {}
        for cat, rows in by_cat.items():
            quotas[cat] = max(1, int(round(n_samples * len(rows) / n_wrong)))
        while sum(quotas.values()) > n_samples:
            largest = max(quotas, key=lambda c: quotas[c])
            if quotas[largest] > 1:
                quotas[largest] -= 1
            else:
                break
        while sum(quotas.values()) < n_samples:
            candidates = [c for c, rows in by_cat.items() if quotas[c] < len(rows)]
            if not candidates:
                break
            pick = max(candidates, key=lambda c: len(by_cat[c]) - quotas[c])
            quotas[pick] += 1

        for cat in sorted(by_cat.keys(), key=lambda c: -len(by_cat[c])):
            sampled.extend(by_cat[cat][: quotas[cat]])

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    stem = preds_path.stem.removeprefix("dev_preds_")
    summary_path = out_path / f"error_summary_{stem}.txt"
    sample_csv_path = out_path / f"error_50_{stem}.csv"

    pd.DataFrame(sampled).to_csv(sample_csv_path, index=False, encoding="utf-8")

    # Build clean human-readable + markdown summary report
    lines = [
        f"Error Analysis Report: {preds_path.name}",
        "=" * 78,
        f"Total rows      : {total_rows:,}",
        f"Exact matches   : {n_exact:,} ({100.0 * n_exact / max(1, total_rows):.2f}%)",
        f"Wrong rows      : {n_wrong:,} ({100.0 * n_wrong / max(1, total_rows):.2f}%)",
        f"Official CER    : {overall['CER'] * 100:.2f}%  (total edits={total_edits:,} / gold chars={total_gold_chars:,})",
        f"Official WER    : {overall['WER'] * 100:.2f}%",
        f"Official EXACT  : {overall['EXACT'] * 100:.2f}%",
        "",
        "Error Category Breakdown (copy-ready Markdown table for Final Report):",
        "| Category | Wrong Rows | % of Errors | Share of Total Edits | Description |",
        "| --- | ---: | ---: | ---: | --- |",
    ]
    for cat, count in cat_counts.most_common():
        pct_rows = 100.0 * count / max(1, n_wrong)
        pct_ed = 100.0 * cat_edits[cat] / max(1, total_edits)
        desc = CATEGORY_DESCRIPTIONS.get(cat, cat)
        lines.append(f"| `{cat}` | {count:,} | {pct_rows:.1f}% | {pct_ed:.1f}% | {desc} |")

    lines.extend(["", "Top 10 Highest-Edit Errors:"])
    worst = sorted(wrong_rows, key=lambda r: (-r["edits"], -r["cer"]))[:10]
    for rank, r in enumerate(worst, 1):
        lines.append(
            f"  #{rank:2d} [row={r['row_idx']}, cat={r['category']}, edits={r['edits']}, cer={r['cer']*100:.1f}%]"
        )
        lines.append(f"      Franco: {r['Franco'][:140]}")
        lines.append(f"      Gold  : {r['gold'][:140]}")
        lines.append(f"      Pred  : {r['pred'][:140]}")

    summary_text = "\n".join(lines) + "\n"
    summary_path.write_text(summary_text, encoding="utf-8")
    print(summary_text)
    print(f"[saved] summary -> {summary_path}")
    print(f"[saved] {len(sampled)} sampled errors -> {sample_csv_path}")
    return summary_path, sample_csv_path


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Analyze prediction errors and sample 50 wrong outputs.")
    ap.add_argument("--preds", type=str, required=True, help="Path to results/dev_preds_*.csv.")
    ap.add_argument("--out-dir", type=str, default="results")
    ap.add_argument("--n-samples", type=int, default=50)
    ap.add_argument("--seed", type=int, default=42)
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    analyze_predictions(args.preds, out_dir=args.out_dir, n_samples=args.n_samples, seed=args.seed)


if __name__ == "__main__":
    main()
