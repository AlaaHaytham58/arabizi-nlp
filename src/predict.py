"""End-to-End Inference & Week-13 Submission CLI (Project Task 33).

Supports single-model decoding, multi-model step-by-step Ensemble Beam Search,
bidirectional L2R + R2L reranking, and CER-MBR selection. Preserves multi-line `\\n`
documents, passes through already-Arabic lines verbatim, cleans raw Franco inputs via
`src/clean.py`, and verifies submission integrity (row count, ID alignment, zero nulls/empties).

Examples (run from `arabizi-nlp/` repo root):
  # 1) Single-model submission (beam=5):
  python -X utf8 src/predict.py \
      --input data/test.csv --output results/submission.csv \
      --checkpoints models/arabizinet_full_512_l2r_best.pt --beam-size 5

  # 2) Full competition ensemble (L2R ArabiziNet + L2R Modern + R2L ArabiziNet + CER-MBR):
  python -X utf8 src/predict.py \
      --input data/test.csv --output results/submission_ensemble.csv \
      --checkpoints models/arabizinet_full_512_l2r_best.pt models/char_transformer_full_modern_512_best.pt \
      --r2l-checkpoints models/arabizinet_full_512_r2l_best.pt \
      --weights 1.3 1.0 --r2l-weights 1.0 --beam-size 5 --mbr --batch-size 128
"""

from __future__ import annotations

import argparse
from pathlib import Path
import re
import time
from typing import Sequence

import pandas as pd
import torch

try:
    from char_transformer import load_checkpoint, translate_sentences
    from ensemble_decode import _default_amp_dtype, translate_ensemble
except ImportError:
    from src.char_transformer import load_checkpoint, translate_sentences
    from src.ensemble_decode import _default_amp_dtype, translate_ensemble


# Official Competition FAQ post-processing table (Q5 & Q6; Q7 keeps ' and " untouched):
#   Q5: 0-9 (and Persian digits) -> Arabic-Indic ٠-٩; comma -> ،; decimal dot '.' stays '.'
#   Q6: % -> ٪, ? -> ؟, , -> ،, ; -> ؛
_FAQ_TRANSLATION_TABLE = str.maketrans(
    "0123456789۰۱۲۳۴۵۶۷۸۹%?,;",
    "٠١٢٣٤٥٦٧٨٩٠١٢٣٤٥٦٧٨٩٪؟،؛",
)
_LEADING_SPACES_RE = re.compile(r"^[ \t]+")
_TRAILING_SPACES_RE = re.compile(r"[ \t]+$")
_LATIN_RE = re.compile(r"[A-Za-z]")


def _restore_line_edge_spaces(pred_doc: str, raw_franco: str) -> str:
    """Restore per-line leading/trailing spaces, tabs, and blank lines from raw Franco (FAQ Q4/Q9/Q12)."""
    raw_norm = raw_franco.replace("\r\n", "\n").replace("\r", "\n")
    pred_norm = pred_doc.replace("\r\n", "\n").replace("\r", "\n")
    raw_lines = raw_norm.split("\n")
    pred_lines = pred_norm.split("\n")
    if len(raw_lines) != len(pred_lines):
        return pred_norm
    restored: list[str] = []
    for raw_ln, pred_ln in zip(raw_lines, pred_lines):
        if not raw_ln.strip():
            # Whitespace-only or blank line (FAQ Q12): mirror exact raw whitespace
            restored.append(raw_ln)
            continue
        lead_m = _LEADING_SPACES_RE.match(raw_ln)
        trail_m = _TRAILING_SPACES_RE.search(raw_ln)
        lead = lead_m.group(0) if lead_m else ""
        trail = trail_m.group(0) if trail_m else ""
        restored.append(f"{lead}{pred_ln.strip(' \t')}{trail}")
    return "\n".join(restored)


def apply_faq_postprocess(text: str, raw_franco: str | None = None) -> str:
    """Apply official hidden-test FAQ rules (Q4, Q5, Q6, Q7, Q9) to an Arabic prediction.

    - Q5: Converts all Western/Persian digits to Arabic-Indic (0-9 -> ٠-٩);
          thousands commas become Arabic comma '،'; decimal dot '.' stays '.'.
    - Q6: Maps % -> ٪, ? -> ؟, , -> ،, ; -> ؛.
    - Q7: Leaves single (') and double (") quotation marks untouched.
    - Q8: Leaves Alef (ا أ إ آ), Yaa/Alef Maqsura (ي ى), Taa Marbouta/Haa (ة ه) untouched.
    - Q3: Leaves tashkeel (diacritics) and tatweel untouched.
    - Q4 & Q9: Preserves exact newlines and (when raw_franco is passed) per-line edge spaces.
    """
    out = ("" if text is None else str(text)).translate(_FAQ_TRANSLATION_TABLE)
    if raw_franco is not None:
        out = _restore_line_edge_spaces(out, str(raw_franco))
    return out


def _detect_column(columns: Sequence[str], candidates: Sequence[str]) -> str | None:
    col_map = {c.lower(): c for c in columns}
    for cand in candidates:
        if cand in columns:
            return cand
        if cand.lower() in col_map:
            return col_map[cand.lower()]
    return None


def predict_batch(
    franco_sentences: Sequence[str],
    checkpoints: Sequence[str | Path],
    r2l_checkpoints: Sequence[str | Path] = (),
    weights: Sequence[float] | None = None,
    r2l_weights: Sequence[float] | None = None,
    beam_size: int = 5,
    length_penalty: float = 0.6,
    use_mbr: bool = False,
    mbr_temp: float = 0.05,
    batch_size: int = 128,
    apply_clean: bool = True,
    faq_postprocess: bool = True,
    device: str | torch.device | None = None,
    show_progress: bool = True,
    max_repeat_char: int = 10,
    no_repeat_ngram: int = 20,
) -> list[str]:
    """Programmatic inference helper for demos and submission generation."""
    if not checkpoints and not r2l_checkpoints:
        raise ValueError("Provide at least one checkpoint.")
    franco_sentences = [
        ("" if s is None else str(s)).replace("\r\n", "\n").replace("\r", "\n")
        for s in franco_sentences
    ]
    dev = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if device is None
        else torch.device(device)
    )
    amp_dtype = _default_amp_dtype(dev)

    # Fast single-model path when no ensemble, no R2L, and no MBR
    if len(checkpoints) == 1 and not r2l_checkpoints and not use_mbr:
        model, sv, tv, _ = load_checkpoint(checkpoints[0], device=dev)
        preds = translate_sentences(
            model,
            sv,
            tv,
            franco_sentences,
            beam_size=beam_size,
            length_penalty=length_penalty,
            batch_size=batch_size,
            apply_clean=apply_clean,
            pass_through_arabic=True,
            preserve_newlines=True,
            show_progress=show_progress,
            device=dev,
            amp_dtype=amp_dtype,
            max_repeat_char=max_repeat_char,
            no_repeat_ngram=no_repeat_ngram,
        )
        if faq_postprocess:
            preds = [apply_faq_postprocess(p, raw_franco=f) for p, f in zip(preds, franco_sentences)]
        return preds

    l2r_w = [1.0] * len(checkpoints) if weights is None else [float(w) for w in weights]
    r2l_w = [1.0] * len(r2l_checkpoints) if r2l_weights is None else [float(w) for w in r2l_checkpoints]
    if len(l2r_w) != len(checkpoints):
        raise ValueError(f"weights length ({len(l2r_w)}) != checkpoints ({len(checkpoints)}).")
    if len(r2l_w) != len(r2l_checkpoints):
        raise ValueError(f"r2l_weights length ({len(r2l_w)}) != r2l_checkpoints ({len(r2l_checkpoints)}).")

    l2r_bundle = []
    r2l_bundle = []
    for p, w in zip(checkpoints, l2r_w):
        m, sv, tv, _ = load_checkpoint(p, device=dev)
        (r2l_bundle if getattr(m, "reverse_target", False) else l2r_bundle).append((m, sv, tv, w))
    for p, w in zip(r2l_checkpoints, r2l_w):
        m, sv, tv, _ = load_checkpoint(p, device=dev)
        r2l_bundle.append((m, sv, tv, w))

    preds = translate_ensemble(
        l2r_bundle,
        franco_sentences,
        r2l_bundle=r2l_bundle,
        beam_size=beam_size,
        length_penalty=length_penalty,
        batch_size=batch_size,
        apply_clean=apply_clean,
        pass_through_arabic=True,
        preserve_newlines=True,
        use_mbr=use_mbr,
        mbr_temperature=mbr_temp,
        show_progress=show_progress,
        device=dev,
        amp_dtype=amp_dtype,
        max_repeat_char=max_repeat_char,
        no_repeat_ngram=no_repeat_ngram,
    )
    if faq_postprocess:
        preds = [apply_faq_postprocess(p, raw_franco=f) for p, f in zip(preds, franco_sentences)]
    return preds


def run_submission_cli(args: argparse.Namespace) -> None:
    in_path = Path(args.input)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(in_path, keep_default_na=False, dtype=str)
    df.columns = [c.lstrip("\ufeff").strip() for c in df.columns]
    text_col = args.text_col or _detect_column(df.columns, ("Franco", "franco", "text", "input"))
    if text_col is None:
        raise SystemExit(f"Could not find Franco text column in {list(df.columns)}; pass --text-col.")
    id_col = args.id_col if args.id_col else _detect_column(df.columns, ("ID", "row_id", "id"))
    out_col = args.out_col or ("Egyptian" if text_col == "Franco" else "egyptian")

    franco_list = [s.replace("\r\n", "\n").replace("\r", "\n") for s in df[text_col].astype(str).tolist()]
    faq_pp = not args.no_faq_postprocess
    print(
        f"[predict] input={in_path} ({len(franco_list):,} rows) | "
        f"id_col={id_col} | text_col={text_col} -> out_col={out_col} | "
        f"beam={args.beam_size} | mbr={args.mbr} | clean={not args.no_clean} | faq_pp={faq_pp}"
    )

    t0 = time.time()
    preds = predict_batch(
        franco_list,
        checkpoints=args.checkpoints,
        r2l_checkpoints=args.r2l_checkpoints,
        weights=args.weights,
        r2l_weights=args.r2l_weights,
        beam_size=args.beam_size,
        length_penalty=args.length_penalty,
        use_mbr=args.mbr,
        mbr_temp=args.mbr_temp,
        batch_size=args.batch_size,
        apply_clean=not args.no_clean,
        faq_postprocess=faq_pp,
        show_progress=True,
        max_repeat_char=args.max_repeat_char,
        no_repeat_ngram=args.no_repeat_ngram,
    )
    elapsed = time.time() - t0

    # Strict submission validation checks (FAQ Q1, Q4, Q5, Q6, Q9, Q12)
    assert len(preds) == len(df), f"Prediction count {len(preds)} != input rows {len(df)}"
    non_empty_in = sum(1 for s in franco_list if s.strip())
    empty_out_on_non_empty = sum(1 for s, p in zip(franco_list, preds) if s.strip() and not p.strip())
    multiline_in = sum(1 for s in franco_list if "\n" in s)
    multiline_ok = sum(1 for s, p in zip(franco_list, preds) if "\n" in s and s.count("\n") == p.count("\n"))
    western_digits_left = sum(1 for p in preds if any("0" <= c <= "9" for c in p))
    ascii_punct_left = sum(1 for p in preds if any(c in "%?,;" for c in p))
    latin_rows_left = sum(1 for p in preds if _LATIN_RE.search(p))

    out_cols: dict[str, list] = {}
    if id_col is not None:
        out_cols[id_col] = df[id_col].tolist()
    if args.keep_franco:
        out_cols[text_col] = franco_list
    out_cols[out_col] = preds
    out_df = pd.DataFrame(out_cols)
    out_df.to_csv(out_path, index=False, encoding="utf-8", lineterminator="\n")

    # Re-read check to confirm zero NaN/corruption/ID drift in serialized CSV
    check_df = pd.read_csv(out_path, keep_default_na=False, dtype=str)
    assert len(check_df) == len(df), "Serialized CSV row count mismatch!"
    if id_col is not None:
        assert (check_df[id_col].tolist() == df[id_col].tolist()), "ID column alignment mismatch!"
        assert not check_df[id_col].duplicated().any(), "Duplicate IDs detected!"

    print(
        f"[done] wrote {len(out_df):,} rows -> {out_path} in {elapsed:.1f}s "
        f"({len(out_df) / max(elapsed, 1e-6):.1f} rows/s)"
    )
    print(
        f"[checks] row_count=PASS | id_align={'PASS' if id_col else 'N/A'} | "
        f"empty_on_non_empty={empty_out_on_non_empty}/{non_empty_in} | "
        f"multiline_preserved={multiline_ok}/{multiline_in} | "
        f"western_digits_rows={western_digits_left} | ascii_punct_rows={ascii_punct_left} | "
        f"latin_rows={latin_rows_left}"
    )
    if empty_out_on_non_empty > 0:
        print(f"[warn] {empty_out_on_non_empty} non-empty Franco row(s) produced empty output.")

    print("\nSample predictions (first 5 rows):")
    for i in range(min(5, len(franco_list))):
        fr_preview = franco_list[i].replace("\n", " \\n ")[:90]
        ar_preview = preds[i].replace("\n", " \\n ")[:90]
        print(f"  [{i}] {fr_preview}  ==>  {ar_preview}")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Generate Arabic predictions / Week-13 submission CSV.")
    ap.add_argument("--input", type=str, required=True, help="Input CSV containing Franco text.")
    ap.add_argument("--output", type=str, required=True, help="Output submission CSV path.")
    ap.add_argument("--checkpoints", nargs="*", default=[], help="L2R checkpoint .pt path(s).")
    ap.add_argument("--r2l-checkpoints", nargs="*", default=[], help="Optional R2L checkpoint .pt path(s).")
    ap.add_argument("--weights", nargs="*", type=float, default=None)
    ap.add_argument("--r2l-weights", nargs="*", type=float, default=None)

    ap.add_argument("--id-col", type=str, default="", help="Override ID column name (auto-detected by default).")
    ap.add_argument("--text-col", type=str, default="", help="Override Franco input column name.")
    ap.add_argument("--out-col", type=str, default="", help="Override output Arabic column name.")
    ap.add_argument("--keep-franco", action="store_true", help="Also include the input Franco column in output CSV.")
    ap.add_argument("--no-clean", action="store_true", help="Disable clean_franco_input() (if input is already clean).")
    ap.add_argument(
        "--no-faq-postprocess",
        action="store_true",
        help="Disable official FAQ Q4/Q5/Q6 post-processing (0-9->٠-٩, %?,;->٪؟،؛, edge spaces).",
    )

    ap.add_argument("--beam-size", type=int, default=5)
    ap.add_argument("--length-penalty", type=float, default=0.6)
    ap.add_argument("--max-repeat-char", type=int, default=10, help="Cap identical consecutive chars (0 = off).")
    ap.add_argument("--no-repeat-ngram", type=int, default=20, help="Block 3rd repeat of N-char phrase (0 = off).")
    ap.add_argument("--mbr", action="store_true", help="Use CER-MBR selection.")
    ap.add_argument("--mbr-temp", type=float, default=0.05)
    ap.add_argument("--batch-size", type=int, default=128)
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    if not args.checkpoints and not args.r2l_checkpoints:
        raise SystemExit("Pass at least one checkpoint via --checkpoints (or --r2l-checkpoints).")
    run_submission_cli(args)


if __name__ == "__main__":
    main()
