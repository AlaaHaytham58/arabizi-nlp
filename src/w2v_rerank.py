"""
w2v_rerank.py - Person D, README model R2: word2vec context reranker on top of R1's candidates.

R1 (ngram_knn.py) always outputs the FIRST candidate of every word. R2 looks at the neighbouring words
and may pick another candidate when it fits the sentence better:

    score(candidate) = log P(candidate | franco word)  +  LAMBDA * cosine(candidate, context)

  - P(candidate | franco word): from the shared candidate list (src/d_candidates.py), e.g. 0.81 / 0.15 / 0.04
  - context: average word2vec vector of the TOP candidates of the CTX words to the left and right
  - word2vec: trained HERE with gensim on the Arabic (egyptian) column of train_clean.csv = OUR data only
    (no pretrained vectors: rule 1). Same tokens as the candidates (baseline_dict.arabic_tokens).
  - LAMBDA = 0 gives exactly R1. A candidate without a vector gets the average similarity of the others
    at that position (neutral). Words with only one candidate are never changed.

Status: R2 is SUPERSEDED as a model by d_combo.py, but this file is still used by the final system:
write_corpus() + train_w2v() make models/arabic_tokens_all.txt (also the LM's corpus) and models/w2v_arabic_all.model;
load_wv() / UnitVectors give d_combo its word2vec term.

Run from the repo root with the venv python ($PY, see PROGRESS_PERSON_D.md rule 7), PowerShell:
  & $PY -X utf8 src/w2v_rerank.py --train_lines 50000 --w2v_lines 50000 --quick 2000   # small test, writes nothing
  & $PY -X utf8 src/w2v_rerank.py --w2v_lines 0                                         # REAL: word2vec on ALL train (long), logged
  & $PY -X utf8 src/evaluate.py --model w2v_rerank                                      # score saved models later
On Kaggle: !python src/w2v_rerank.py --data $DATA --models /kaggle/working/models --out /kaggle/working/results
(CPU only: gensim. No GPU needed.)

Writes
  models/arabic_tokens_<N|all>.txt     tokenised Arabic corpus, one line per sentence (for gensim; not in git)
  models/w2v_arabic_<N|all>.model      the word2vec model (+ .npy files)                      (not in git)
  evaluate.py's usual files for a real run: results/dev_preds_<name>.csv (+ _raw), rows in experiments.csv
"""
import argparse
import csv
import math
import os
import time
from collections import Counter

import numpy as np

import ngram_knn
from baseline_dict import arabic_tokens
from d_candidates import INDEX_MIN_COUNT, KNN_K, MIN_SIM, CandidateTable, join_groups
from preprocess import detok

csv.field_size_limit(10**9)

LAMBDA = 1.0
CTX = 2               # context words on EACH side
W2V = dict(vector_size=100, window=5, min_count=5, epochs=5, sg=0)   # sg=0: CBOW (faster), 1: skip-gram

MODEL_FILE = os.environ.get("W2V_MODEL", "models/w2v_arabic_all.model")
_state = {"cand": None, "wv": None, "lam": LAMBDA, "ctx": CTX, "use_knn": True}
LAST_STATS = []


# ---------------- word2vec on OUR Arabic text ----------------
def name_part(lines):
    return "all" if not lines else str(lines)


def write_corpus(train_path, out_path, max_lines=0):
    """Tokenise the Arabic column ONCE into a text file (space-separated tokens, one line per sentence).
    gensim's corpus_file mode reads it with all CPU cores, much faster than a Python iterator."""
    t0, n, ntok = time.time(), 0, 0
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(train_path, encoding="utf-8", newline="") as f, open(out_path + ".tmp", "w", encoding="utf-8") as out:
        for row in csv.DictReader(f):
            if max_lines and n >= max_lines:
                break
            n += 1
            toks = arabic_tokens(row["egyptian"])
            if toks:
                ntok += len(toks)
                out.write(" ".join(toks) + "\n")
            if n % 500000 == 0:
                print("  tokenised %s lines..." % format(n, ","))
    os.replace(out_path + ".tmp", out_path)     # only a COMPLETE file gets the real name
    print("corpus: %s lines, %s tokens -> %s (%.0f s)" % (format(n, ","), format(ntok, ","), out_path, time.time() - t0))


def train_w2v(corpus_path, model_path, **kw):
    from gensim.models import Word2Vec
    params = dict(W2V, **{k: v for k, v in kw.items() if v is not None})
    workers = max(1, (os.cpu_count() or 2) - 1)
    print("training word2vec %s, %d workers ..." % (params, workers))
    t0 = time.time()
    model = Word2Vec(corpus_file=corpus_path, workers=workers, **params)
    model.save(model_path)
    print("word2vec: %s words in vocabulary, trained in %.0f s -> %s"
          % (format(len(model.wv), ","), time.time() - t0, model_path))
    return model.wv


def load_wv(path):
    from gensim.models import Word2Vec
    return Word2Vec.load(path).wv


# ---------------- the reranker ----------------
class UnitVectors:
    """Cached unit-length word vectors; None for words word2vec does not know."""
    def __init__(self, wv):
        self.wv, self.cache = wv, {}

    def __call__(self, w):
        if w not in self.cache:
            self.cache[w] = self.wv.get_vector(w, norm=True) if w in self.wv.key_to_index else None
        return self.cache[w]


def rerank_line(cands, vec, lam, ctx, stats):
    """cands: one candidate list per word [(arabic, p), ...]. Returns the chosen Arabic words."""
    top_vecs = [vec(c[0][0]) for c in cands]
    chosen = []
    for i, cl in enumerate(cands):
        if lam == 0 or len(cl) == 1:
            chosen.append(cl[0][0])
            continue
        ctxv = [top_vecs[j] for j in range(max(0, i - ctx), min(len(cands), i + ctx + 1))
                if j != i and top_vecs[j] is not None]
        if not ctxv:
            stats["no_context"] += 1
            chosen.append(cl[0][0])
            continue
        c = np.sum(ctxv, axis=0)
        c /= (np.linalg.norm(c) or 1.0)
        sims = [None if vec(a) is None else float(vec(a) @ c) for a, _ in cl]
        known = [s for s in sims if s is not None]
        fill = sum(known) / len(known) if known else 0.0      # neutral value for words without a vector
        scores = [math.log(p) + lam * (fill if s is None else s) for (_, p), s in zip(cl, sims)]
        best = int(np.argmax(scores))
        stats["reranked"] += 1
        stats["changed"] += int(best != 0)
        chosen.append(cl[best][0])
    return chosen


def predict_with(cand, wv, sentences, lam=LAMBDA, ctx=CTX, use_knn=True):
    toks = [cand.franco_tokens(s) for s in sentences]
    found = cand.lookup([w for t in toks for w in t], use_knn=use_knn)
    vec = UnitVectors(wv)
    stats = Counter(lines=len(sentences), tokens=sum(len(t) for t in toks))
    out = []
    for s, t in zip(sentences, toks):
        if not t:
            out.append(s)
        else:
            out.append(detok(" ".join(rerank_line([found[w][0] for w in t], vec, lam, ctx, stats))))
    LAST_STATS.append(stats)
    return out


def predict(sentences):
    """Team standard (README rule 5): list of Franco lines -> list of Arabic lines."""
    if _state["cand"] is None:
        _state["cand"] = ngram_knn.load_or_build(ngram_knn.MODEL_FILE)
    if _state["wv"] is None:
        print("loading word2vec", MODEL_FILE)
        _state["wv"] = load_wv(MODEL_FILE)
    return predict_with(_state["cand"], _state["wv"], list(sentences), _state["lam"], _state["ctx"], _state["use_knn"])


def main():
    ap = argparse.ArgumentParser(description="R2: word2vec context reranker over R1's candidates")
    ap.add_argument("--data", default="data")
    ap.add_argument("--models", default="models")
    ap.add_argument("--out", default="results")
    ap.add_argument("--train_lines", type=int, default=0, help="candidate table from N train lines (0 = all)")
    ap.add_argument("--w2v_lines", type=int, default=0, help="word2vec on N train lines (0 = all = long!)")
    ap.add_argument("--quick", type=int, default=0, help="score only N val lines, write nothing")
    ap.add_argument("--retrain_w2v", action="store_true")
    ap.add_argument("--no_knn", action="store_true")
    ap.add_argument("--join_article", action="store_true", help='glue "el"/"al"/"il" to the next word (= --join el)')
    ap.add_argument("--join", default="", help='prefix groups glued to the next word, e.g. "el,b,l,w"')
    ap.add_argument("--lam", type=float, default=LAMBDA)
    ap.add_argument("--ctx", type=int, default=CTX)
    ap.add_argument("--vector_size", type=int, default=None)
    ap.add_argument("--window", type=int, default=None)
    ap.add_argument("--min_count", type=int, default=None)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--sg", type=int, default=None, help="0 = CBOW (default), 1 = skip-gram")
    ap.add_argument("--modes", default="clean,raw")
    ap.add_argument("--name", default="w2v_rerank")
    ap.add_argument("--notes", default="")
    args = ap.parse_args()
    from evaluate import evaluate

    # 1. candidate table (same as R1)
    join = join_groups(args.join or args.join_article)
    cpath = ngram_knn.table_path(args.models, args.train_lines, join)
    if os.path.exists(cpath):
        cand = CandidateTable.load(cpath)
        print("loaded candidate table", cpath)
    else:
        cand = CandidateTable.fit(os.path.join(args.data, "train_clean.csv"), args.train_lines, join=join)
        cand.save(cpath)
        print("saved candidate table", cpath)
    cand.set_options(knn_k=KNN_K, min_sim=MIN_SIM, index_min_count=INDEX_MIN_COUNT)
    cache_path = cpath.replace("d_candidates", "knn_cache")     # saved k-NN answers (made by R1 / tagger)
    print("saved k-NN answers loaded:", format(cand.load_cache(cache_path), ","))
    if not args.no_knn:
        cand.build_index()

    # 2. word2vec on the Arabic column
    part = name_part(args.w2v_lines)
    corpus = os.path.join(args.models, "arabic_tokens_%s.txt" % part)
    wpath = os.path.join(args.models, "w2v_arabic_%s.model" % part)
    if os.path.exists(wpath) and not args.retrain_w2v:
        wv = load_wv(wpath)
        print("loaded word2vec %s (%s words)" % (wpath, format(len(wv), ",")))
    else:
        if not os.path.exists(corpus):
            write_corpus(os.path.join(args.data, "train_clean.csv"), corpus, args.w2v_lines)
        wv = train_w2v(corpus, wpath, vector_size=args.vector_size, window=args.window,
                       min_count=args.min_count, epochs=args.epochs, sg=args.sg)

    # 3. score with evaluate.py
    _state.update(cand=cand, wv=wv, lam=args.lam, ctx=args.ctx, use_knn=not args.no_knn)
    m = cand.meta
    notes = (("joined %s+word; " % "/".join(cand.join) if cand.join else "") + "R2 word2vec rerank lam=%.2f ctx=%d; w2v %s (CBOW=%s) on Arabic of %s train lines, vocab %s; "
             "candidates R1 (%s, train_clean %s lines)" % (
                 args.lam, args.ctx, "dim=%d" % wv.vector_size, "yes" if (args.sg or 0) == 0 else "no",
                 "all" if not args.w2v_lines else format(args.w2v_lines, ","), format(len(wv), ","),
                 "k-NN off" if args.no_knn else "k-NN k=%d min_sim=%.2f" % (cand.knn_k, cand.min_sim),
                 format(m["lines_read"], ",")))
    if args.notes:
        notes += "; " + args.notes
    quick = args.quick or (20000 if (args.train_lines or args.w2v_lines) else 0)
    if quick:
        print("TEST RUN -> nothing written to experiments.csv")
    LAST_STATS.clear()
    evaluate(predict, args.name, notes, args.modes.split(","), args.data, args.out, quick)
    if not args.no_knn:
        cand.save_cache(cache_path)
    for st, label in zip(LAST_STATS, args.modes.split(",")):
        print("  [%s] %s tokens; with >1 candidate + context: %s (%.1f%%); changed vs R1: %s (%.2f%% of tokens)"
              % (label, format(st["tokens"], ","), format(st["reranked"], ","),
                 100 * st["reranked"] / max(st["tokens"], 1), format(st["changed"], ","),
                 100 * st["changed"] / max(st["tokens"], 1)))


if __name__ == "__main__":
    main()
