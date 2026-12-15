"""
make_submission.py - turn the hidden test file into the file we upload.   (Person A, step 8)

Run from the repo root:
    python -X utf8 src/make_submission.py --model baseline_dict --test data/hidden_test.csv
Options:
    --out submissions/my_file.csv       default: submissions/submission_<model>.csv
    --digits eastern                    write numbers as ٠-٩ (default "western" = 0-9) -> after the TA answers
    --id_col / --in_col / --out_col     column names (default ID / Franco / Egyptian, like dataset.csv)

The model file (src/<model>.py) must have   predict(list_of_franco) -> list_of_arabic   (team rule 5).

What it does:
  1. reads the test file: one row per document (like dataset.csv). A document can have many lines.
  2. cuts every document into lines, like split.py (blank lines are skipped: the Arabic answers
     in our data have no blank lines)
  3. sends ALL lines through evaluate.run_model -> the SAME input handling as evaluate.py's RAW score:
        Franco lines  -> clean_franco_input() -> model.predict()   (ONE call for the whole file)
        lines that are already Arabic / have no letters -> copied as the answer
  4. digits switch (see --digits)
  5. glues the answer lines back into one answer per document, with "\n"
  6. writes the CSV, then READS IT BACK and checks: same number of rows as the test file,
     same IDs in the same order, no duplicate IDs, no empty answers.
"""
import argparse
import importlib
import os

import pandas as pd

from clean import TO_EAST
from evaluate import run_model


def doc_lines(text):
    """Same as split.py: cut on "\n", strip, skip blank lines."""
    return [l.strip() for l in str(text).split("\n") if l.strip()]


def predict_docs(predict_fn, docs, digits="western"):
    """List of Franco documents -> (list of Arabic documents, stats)."""
    all_lines, owner = [], []          # every line of every document, and which document it is from
    for d, text in enumerate(docs):
        for line in doc_lines(text):
            all_lines.append(line)
            owner.append(d)

    preds, how = run_model(predict_fn, all_lines)   # ONE model call for the whole file
    if digits == "eastern":
        preds = [p.translate(TO_EAST) for p in preds]

    answers = [[] for _ in docs]
    for d, p in zip(owner, preds):
        answers[d].append(p)
    out = ["\n".join(a) for a in answers]

    stats = {"documents": len(docs), "lines": len(all_lines),
             "copied lines": how.count("copied"),
             "empty model lines": sum(1 for p, h in zip(preds, how) if h == "model" and not p.strip())}
    return out, stats


def check_file(path, ids, out_col, id_col):
    """Read the written file back and check it. Returns a list of problems (empty = all good)."""
    back = pd.read_csv(path, keep_default_na=False, dtype=str)
    problems = []
    if list(back.columns) != [id_col, out_col]:
        problems.append("columns are %s, expected %s" % (list(back.columns), [id_col, out_col]))
        return problems
    if len(back) != len(ids):
        problems.append("%d rows written, test file has %d" % (len(back), len(ids)))
    if back[id_col].tolist() != list(ids):
        problems.append("IDs are not the same as in the test file (or not in the same order)")
    if back[id_col].duplicated().any():
        problems.append("%d duplicate IDs" % back[id_col].duplicated().sum())
    empty = (back[out_col].str.strip() == "").sum()
    if empty:
        problems.append("%d empty answers" % empty)
    return problems


def main():
    ap = argparse.ArgumentParser(description="Make the Kaggle submission file.")
    ap.add_argument("--model", required=True, help="file name in src/ without .py, e.g. baseline_dict")
    ap.add_argument("--test", required=True, help="the hidden test CSV")
    ap.add_argument("--out", default=None, help="default: submissions/submission_<model>.csv")
    ap.add_argument("--digits", default="western", choices=["western", "eastern"],
                    help="western = 0-9 (default), eastern = ٠-٩")
    ap.add_argument("--id_col", default="ID")
    ap.add_argument("--in_col", default="Franco")
    ap.add_argument("--out_col", default="Egyptian")
    args = ap.parse_args()
    out_path = args.out or os.path.join("submissions", "submission_%s.csv" % args.model)

    # 1. read the test file (dtype=str: IDs are written back EXACTLY as they were, e.g. "007")
    test = pd.read_csv(args.test, keep_default_na=False, dtype=str)
    test.columns = [c.lstrip("﻿").strip() for c in test.columns]   # remove a hidden BOM / spaces
    for col in (args.id_col, args.in_col):
        if col not in test.columns:
            raise SystemExit("column %r not in the test file. Columns are: %s  (use --id_col / --in_col)"
                             % (col, list(test.columns)))
    print("test file: %s documents, columns %s" % (format(len(test), ","), list(test.columns)))

    # 2-5. predict
    model = importlib.import_module(args.model)
    answers, stats = predict_docs(model.predict, test[args.in_col].tolist(), args.digits)
    for k, v in stats.items():
        print("  %-18s %s" % (k, format(v, ",")))
    print("  digits written as  %s" % ("٠-٩" if args.digits == "eastern" else "0-9"))

    # 6. write + check
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    sub = pd.DataFrame({args.id_col: test[args.id_col], args.out_col: answers})
    sub.to_csv(out_path, index=False, encoding="utf-8", lineterminator="\n")
    problems = check_file(out_path, test[args.id_col].tolist(), args.out_col, args.id_col)
    print("written:", out_path)
    if problems:
        print("CHECK FAILED:")
        for p in problems:
            print("  -", p)
        raise SystemExit(1)
    print("CHECK OK: same rows and IDs as the test file, no duplicates, no empty answers")


if __name__ == "__main__":
    main()
