"""
ngram_knn.py - Person D, README model R1: char n-gram TF-IDF + nearest neighbour over candidate words.

For every Franco word, take the shared candidate list (src/d_candidates.py) and output the BEST candidate:
  - seen word   -> the Arabic word it was most often paired with in training (same as the baseline)
  - unseen word -> TF-IDF char n-gram nearest neighbours among known words, their Arabic words merged
                   (the baseline uses letter rules here; THIS is what R1 changes)
  - nothing similar enough -> the baseline's letter rules;  numbers -> copied
R2 (w2v_rerank.py) reuses the same candidates and only changes HOW one is picked.

Status: R1 is SUPERSEDED as a model by d_combo.py (logged R1 rows stay in results/experiments.csv), but this file
is still used by the final system: load_or_build() (builds the candidate table if it is missing) and table_path().

Run from the repo root with the Python 3.12 venv (see PROGRESS_PERSON_D.md rule 7). In PowerShell:
  $PY = "C:\\Users\\Asma\\Desktop\\nlp\\venv312\\Scripts\\python.exe"
  & $PY -X utf8 src/ngram_knn.py --train_lines 50000 --quick 2000   # small test: learn from 50k lines, score 2,000 val lines, writes nothing
  & $PY -X utf8 src/ngram_knn.py --train_lines 50000 --no_knn --quick 2000   # same, k-NN off (= baseline way)
  & $PY -X utf8 src/ngram_knn.py                                    # REAL run: all train, scored by evaluate.py (clean + raw), logged
  & $PY -X utf8 src/ngram_knn.py --no_knn                           # sanity check: must give the baseline's CER 0.1258
  & $PY -X utf8 src/evaluate.py --model ngram_knn                   # score the saved table later (default settings)
On Kaggle:  !python src/ngram_knn.py --data $DATA --models /kaggle/working/models --out /kaggle/working/results
(CPU only: scikit-learn, no GPU needed.)

Rules followed: train only on train_clean.csv (our data), score only with evaluate.py on the fixed
val sample, a quick test (--quick or --train_lines) is never written to experiments.csv.

Writes
  models/d_candidates.pkl  (all train)  or  models/d_candidates_<N>.pkl  (--train_lines N)   [not in git]
  results/ngram_knn_examples.txt   which words used k-NN + their neighbours, to check by eye (UTF-8)
  evaluate.py's usual files for a real run: results/dev_preds_<name>.csv (+ _raw), rows in experiments.csv
"""
import argparse
import os
import random
import time
from collections import Counter

from d_candidates import INDEX_MIN_COUNT, KNN_K, MIN_SIM, TOP_K, CandidateTable, join_groups
from preprocess import detok

MODEL_FILE = os.environ.get("NGRAM_KNN_MODEL", "models/d_candidates.pkl")
_cand = None          # the CandidateTable used by predict()
USE_KNN = True
LAST_STATS = []       # one entry per predict() call: how many tokens came from seen / knn / rule / copy


def join_suffix(join):
    """[] -> "", ["el"] -> "_join" (name used before the other groups existed), ["el", "w"] -> "_join-el-w"."""
    groups = join_groups(join)
    if not groups:
        return ""
    return "_join" if groups == ["el"] else "_join-" + "-".join(groups)


def table_path(models_dir, train_lines, join=False, pair1=False):
    name = "d_candidates" + ("_%d" % train_lines if train_lines else "") + join_suffix(join) + ("_p1" if pair1 else "")
    return os.path.join(models_dir, name + ".pkl")


def join_from_path(path):
    base = os.path.basename(path)[:-4]
    if base.endswith("_p1"):
        base = base[:-3]
    if base.endswith("_join"):
        return ["el"]
    return base.split("_join-")[1].split("-") if "_join-" in base else []


def load_or_build(path, train="data/train_clean.csv"):
    if os.path.exists(path):
        print("loading candidate table", path)
        return CandidateTable.load(path)
    print("no candidate table in %s -> learning it from %s (all lines, a few minutes)" % (path, train))
    cand = CandidateTable.fit(train, join=join_from_path(path), pair1=path.endswith("_p1.pkl"))
    cand.save(path)
    return cand


def predict_with(cand, sentences, use_knn=True):
    """Franco lines -> Arabic lines, picking the top candidate of every word."""
    toks = [cand.franco_tokens(s) for s in sentences]
    found = cand.lookup([w for t in toks for w in t], use_knn=use_knn)
    sources = Counter(found[w][1] for t in toks for w in t)
    LAST_STATS.append({"lines": len(sentences), "sources": sources,
                       "knn_words": {w: v for w, v in found.items() if v[1] == "knn"},
                       "rule_after_knn": {w: v for w, v in found.items() if v[1] == "rule" and v[2]}})
    out = []
    for s, t in zip(sentences, toks):
        if not t:                      # nothing to translate: give the input back, never an empty answer
            out.append(s)
        else:
            out.append(detok(" ".join(found[w][0][0][0] for w in t)))
    return out


def predict(sentences):
    """Team standard (README rule 5): list of Franco lines -> list of Arabic lines."""
    global _cand
    if _cand is None:
        _cand = load_or_build(MODEL_FILE)
    return predict_with(_cand, list(sentences), USE_KNN)


# ---------------- report helpers ----------------
def print_sources(stats, label):
    total = sum(stats["sources"].values()) or 1
    parts = ["%s %.2f%%" % (k, 100 * stats["sources"][k] / total) for k in ("seen", "knn", "rule", "copy")]
    print("  [%s] %s tokens: %s" % (label, format(total, ","), "   ".join(parts)))


def write_examples(stats, path, n=60):
    rng = random.Random(42)
    knn = sorted(stats["knn_words"].items())
    rule = sorted(stats["rule_after_knn"].items())
    with open(path, "w", encoding="utf-8") as f:
        f.write("Unseen Franco words that got their answer from k-NN (random %d of %d)\n" % (min(n, len(knn)), len(knn)))
        f.write("word -> chosen Arabic | candidates | nearest known words (similarity)\n\n")
        for w, (cands, _, neigh) in rng.sample(knn, min(n, len(knn))):
            f.write("%s -> %s | %s | %s\n" % (
                w, cands[0][0], ", ".join("%s %.2f" % c for c in cands[:3]),
                ", ".join("%s %.2f" % x for x in neigh[:3])))
        f.write("\n\nUnseen words where NO neighbour was similar enough -> letter rules (random %d of %d)\n\n"
                % (min(n // 2, len(rule)), len(rule)))
        for w, (cands, _, neigh) in rng.sample(rule, min(n // 2, len(rule))):
            f.write("%s -> %s | best neighbours: %s\n" % (w, cands[0][0], ", ".join("%s %.2f" % x for x in neigh[:3])))


def main():
    global _cand, USE_KNN
    ap = argparse.ArgumentParser(description="R1: char n-gram TF-IDF + nearest neighbour over candidate words")
    ap.add_argument("--data", default="data", help="folder with train_clean.csv / val_clean.csv / val.csv")
    ap.add_argument("--models", default="models", help="where the candidate table is saved")
    ap.add_argument("--out", default="results")
    ap.add_argument("--train_lines", type=int, default=0, help="0 = all; e.g. 50000 for a small test (not logged)")
    ap.add_argument("--quick", type=int, default=0, help="score only N val lines, write nothing to experiments.csv")
    ap.add_argument("--rebuild", action="store_true", help="learn the table again even if the .pkl exists")
    ap.add_argument("--no_knn", action="store_true", help="unseen words -> letter rules only (= baseline)")
    ap.add_argument("--join_article", action="store_true", help='glue "el"/"al"/"il" to the next word (= --join el)')
    ap.add_argument("--join", default="", help='prefix groups glued to the next word, e.g. "el,b,l,w" (el b l w f)')
    ap.add_argument("--pair1", action="store_true", help="also use lines whose word counts differ by one (letters must line up)")
    ap.add_argument("--top_k", type=int, default=TOP_K)
    ap.add_argument("--knn_k", type=int, default=KNN_K)
    ap.add_argument("--min_sim", type=float, default=MIN_SIM)
    ap.add_argument("--index_min_count", type=int, default=INDEX_MIN_COUNT)
    ap.add_argument("--modes", default="clean,raw")
    ap.add_argument("--name", default=None, help="default: ngram_knn (or ngram_knn_noknn)")
    ap.add_argument("--notes", default="")
    args = ap.parse_args()
    from evaluate import evaluate          # here, so that importing this file stays light

    # 1. the candidate table
    join = join_groups(args.join or args.join_article)
    path = table_path(args.models, args.train_lines, join, args.pair1)
    t0 = time.time()
    if os.path.exists(path) and not args.rebuild:
        cand = CandidateTable.load(path)
        print("loaded candidate table %s" % path)
    else:
        cand = CandidateTable.fit(os.path.join(args.data, "train_clean.csv"), args.train_lines, args.top_k,
                                  join=join, pair1=args.pair1)
        cand.save(path)
        print("saved candidate table %s" % path)
    m = cand.meta
    print("train lines read %s, used (same word count) %s (%.1f%%); %s Franco words; %.0f s"
          % (format(m["lines_read"], ","), format(m["lines_used"], ","),
             100 * m["lines_used"] / max(m["lines_read"], 1), format(len(cand.table), ","), time.time() - t0))
    if m.get("pair1"):
        print("  + off-by-one lines used (pair1): %s (%.1f%%)" % (format(m["lines_used_pair1"], ","),
                                                             100 * m["lines_used_pair1"] / max(m["lines_read"], 1)))
    cand.set_options(knn_k=args.knn_k, min_sim=args.min_sim, index_min_count=args.index_min_count)
    cache_path = path.replace("d_candidates", "knn_cache")     # saved k-NN answers (shared with R2 / tagger)
    print("saved k-NN answers loaded:", format(cand.load_cache(cache_path), ","))
    if not args.no_knn:
        cand.build_index()

    # 2. score with evaluate.py (the team's only scorer)
    _cand, USE_KNN = cand, not args.no_knn
    name = args.name or ("ngram_knn_noknn" if args.no_knn else "ngram_knn") + join_suffix(join) + ("_p1" if args.pair1 else "")
    knn_txt = "k-NN off (letter rules)" if args.no_knn else \
        "k-NN char %d-%d TF-IDF k=%d min_sim=%.2f index>=%d" % (cand.ngrams + (cand.knn_k, cand.min_sim, cand.index_min_count))
    notes = "R1 top-1 candidate; %s; top_k=%d;%s train_clean %s lines (%s aligned%s)" % (
        knn_txt, m["top_k"], " joined %s+word;" % "/".join(cand.join) if cand.join else "",
        format(m["lines_read"], ","), format(m["lines_used"], ","),
        " + %s off-by-one" % format(m["lines_used_pair1"], ",") if m.get("pair1") else "")
    if args.notes:
        notes += "; " + args.notes
    # a small-train run is a test: score the full sample but write nothing (evaluate's quick mode)
    quick = args.quick or (20000 if args.train_lines else 0)
    if quick:
        print("TEST RUN -> nothing written to experiments.csv")
    LAST_STATS.clear()
    evaluate(predict, name, notes, args.modes.split(","), args.data, args.out, quick)
    if not args.no_knn:
        cand.save_cache(cache_path)

    # 3. where did the words come from?
    print("where the output words came from (seen = in training, knn = n-gram neighbours, rule = letter rules):")
    for stats, label in zip(LAST_STATS, args.modes.split(",")):
        print_sources(stats, label)
    if LAST_STATS and not args.no_knn:
        os.makedirs(args.out, exist_ok=True)
        ex = os.path.join(args.out, "ngram_knn_examples.txt")
        write_examples(LAST_STATS[0], ex)
        print("examples written to", ex)


if __name__ == "__main__":
    main()
