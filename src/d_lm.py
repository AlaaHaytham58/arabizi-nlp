"""
d_lm.py - Person D: word-level Arabic n-gram language model (trigram, interpolated Kneser-Ney) + Viterbi.

Why: R2 picks each word with a 2-word word2vec window, one word at a time. A language model scores the whole
line: "which SEQUENCE of candidates is most likely Arabic?". For every line we search (Viterbi) over the
candidates of all its words (src/d_candidates.py) for the best

    sum over words of   log P(candidate | franco word)  +  LAM * log P_LM(candidate | two words before)

Training text: ONLY the Arabic (egyptian) column of data/train_clean.csv (rule 1: no outside data), tokenised
like the candidates (baseline_dict.arabic_tokens) = models/arabic_tokens_all.txt, made by w2v_rerank.py.
Counting 112M tokens with Python dicts would not fit in RAM, so the n-grams are numbered and counted with numpy
(a trigram (a, b, c) of word ids becomes ONE int64 number (a*V + b)*V + c; np.unique counts them).

Smoothing (interpolated Kneser-Ney, discount D per order from the counts-of-counts):
  P(c|a,b) = max(c(abc) - D3, 0) / c(ab.)  +  D3 * N1+(ab.) / c(ab.) * P2(c|b)
  P2(c|b)  = max(N1+(.bc) - D2, 0) / N1+(.b.)  +  D2 * N1+(b.) / N1+(.b.) * P1(c)
  P1(c)    = N1+(.c) / N1+(..)  (how many different words come before c), unknown words: a small floor
  (a history never seen falls back to the lower order completely)

Inputs:  models/arabic_tokens_all.txt (one tokenised Arabic train line per line; w2v_rerank.write_corpus)
Outputs: models/lm3_all.npz (1.35 GB, not in git) - word list + sorted n-gram keys and counts
Used by: d_combo.py (NgramLM, lm_lookups, viterbi_lines)

Run from the repo root with the venv python (PROGRESS_PERSON_D.md rule 7):
  & $PY -X utf8 src/d_lm.py build                      # all train (160 s on my laptop) -> models/lm3_all.npz
  & $PY -X utf8 src/d_lm.py build --lines 50000        # small test -> models/lm3_50000.npz
"""
import argparse
import math
import os
import time
from array import array
from collections import Counter

import numpy as np

BOS, EOS, UNK = "<s>", "</s>", "<unk>"
BOS_ID, EOS_ID, UNK_ID = 0, 1, 2      # their word ids (always the first three words)
MIN_COUNT = 2           # words seen fewer times -> <unk>
DEFAULT_DISCOUNT = 0.75  # KN discount if there are no count-1/count-2 n-grams (tiny corpora only)
ADD_HALF = 0.5          # unigram continuation counts get + ADD_HALF, so no word has probability 0
LOG_FLOOR = 1e-9        # candidate probabilities are floored at this before the log
LM_FILE = os.environ.get("D_LM_FILE", "models/lm3_all.npz")


# ---------------------------------------------------------------- building
def _discount(counts):
    n1, n2 = int((counts == 1).sum()), int((counts == 2).sum())
    return n1 / (n1 + 2 * n2) if n1 + n2 else DEFAULT_DISCOUNT


def build(corpus, out_path, max_lines=0, min_count=MIN_COUNT):
    """Count the trigrams of `corpus` (first max_lines lines, 0 = all) and save the KN model to out_path."""
    t0 = time.time()
    wc = Counter()
    n = 0
    with open(corpus, encoding="utf-8") as f:
        for line in f:
            if max_lines and n >= max_lines:
                break
            n += 1
            wc.update(line.split())
    words = [BOS, EOS, UNK] + sorted(w for w, c in wc.items() if c >= min_count)
    ids = {w: i for i, w in enumerate(words)}
    V = len(words)
    del wc
    print("vocab %s words (seen >= %d times) from %s lines (%.0f s)" % (format(V, ","), min_count, format(n, ","), time.time() - t0))

    seq = array("i")
    get = ids.get
    n = 0
    with open(corpus, encoding="utf-8") as f:
        for line in f:
            if max_lines and n >= max_lines:
                break
            n += 1
            seq.extend((BOS_ID, BOS_ID))
            seq.extend(get(w, UNK_ID) for w in line.split())
            seq.append(EOS_ID)
    s = np.frombuffer(seq, dtype=np.int32).astype(np.int64)
    del seq
    print("encoded %s tokens (%.0f s)" % (format(len(s), ","), time.time() - t0))

    # trigrams (a, b, c): drop the ones that cross a line start (c = <s>)
    a, b, c = s[:-2], s[1:-1], s[2:]
    keep = c != BOS_ID
    tri = ((a[keep] * V + b[keep]) * V + c[keep])
    del a, b, c, keep, s
    tri, tri_n = np.unique(tri, return_counts=True)
    tri_n = tri_n.astype(np.int32)
    print("trigram types %s (%.0f s)" % (format(len(tri), ","), time.time() - t0))

    # history (a, b): total count c(ab.) and number of different continuations N1+(ab.)
    ab = tri // V
    h3, start = np.unique(ab, return_index=True)
    h3_tot = np.add.reduceat(tri_n.astype(np.int64), start)
    h3_types = np.diff(np.append(start, len(ab)))
    del ab
    # middle level, continuation counts: N1+(.bc) = number of different a before (b, c)
    bc = tri % (V * V)
    bc, bc_cont = np.unique(bc, return_counts=True)
    b2 = bc // V
    h2, start2 = np.unique(b2, return_index=True)
    h2_tot = np.add.reduceat(bc_cont.astype(np.int64), start2)     # N1+(.b.)
    h2_types = np.diff(np.append(start2, len(b2)))                 # N1+(b.) (continuation types)
    # unigram continuation: N1+(.c) = number of different b before c
    p1 = np.bincount(bc % V, minlength=V).astype(np.float64)
    p1[BOS_ID] = 0
    p1 = (p1 + ADD_HALF) / (p1.sum() + ADD_HALF * V)                # no word has probability 0
    D3, D2 = _discount(tri_n), _discount(bc_cont)
    print("D3 %.3f D2 %.3f; bigram (continuation) types %s; total %.0f s" % (D3, D2, format(len(bc), ","), time.time() - t0))
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    np.savez(out_path, words=np.array(words, dtype=object), tri=tri, tri_n=tri_n, h3=h3, h3_tot=h3_tot,
             h3_types=h3_types.astype(np.int32), bc=bc, bc_cont=bc_cont.astype(np.int32), h2=h2, h2_tot=h2_tot,
             h2_types=h2_types.astype(np.int32), p1=p1, D=np.array([D2, D3]), V=np.array([V]))
    print("saved", out_path, "(%.0f s)" % (time.time() - t0))


# ---------------------------------------------------------------- using it
def _find(keys, q):
    """Index of each q in the sorted array keys, or -1."""
    i = np.searchsorted(keys, q)
    i = np.minimum(i, len(keys) - 1)
    return np.where(keys[i] == q, i, -1)


class NgramLM:
    """The saved trigram KN model (d_lm.build), loaded for look-ups."""

    def __init__(self, path=LM_FILE):
        t0 = time.time()
        d = np.load(path, allow_pickle=True)
        self.words = list(d["words"])
        self.ids = {w: i for i, w in enumerate(self.words)}
        for k in ("tri", "tri_n", "h3", "h3_tot", "h3_types", "bc", "bc_cont", "h2", "h2_tot", "h2_types", "p1"):
            setattr(self, k, d[k])
        self.D2, self.D3 = (float(x) for x in d["D"])
        self.V = int(d["V"][0])
        print("loaded LM %s: %s words, %s trigram types (%.0f s)" % (path, format(self.V, ","), format(len(self.tri), ","), time.time() - t0))

    def wid(self, w):
        return self.ids.get(w, UNK_ID)

    def logprob(self, a, b, c):
        """Natural log P(c | a, b) for arrays of word ids."""
        a, b, c = (np.asarray(x, dtype=np.int64) for x in (a, b, c))
        V = self.V
        p1 = self.p1[c]
        # middle level
        j2 = _find(self.h2, b)
        has2 = j2 >= 0
        j2s = np.where(has2, j2, 0)
        tot2 = np.where(has2, self.h2_tot[j2s], 1).astype(np.float64)
        typ2 = np.where(has2, self.h2_types[j2s], 0)
        k2 = _find(self.bc, b * V + c)
        cont = np.where(k2 >= 0, self.bc_cont[np.where(k2 >= 0, k2, 0)], 0)
        p2 = np.where(has2, np.maximum(cont - self.D2, 0) / tot2 + self.D2 * typ2 / tot2 * p1, p1)
        # top level
        j3 = _find(self.h3, a * V + b)
        has3 = j3 >= 0
        j3s = np.where(has3, j3, 0)
        tot3 = np.where(has3, self.h3_tot[j3s], 1).astype(np.float64)
        typ3 = np.where(has3, self.h3_types[j3s], 0)
        k3 = _find(self.tri, (a * V + b) * V + c)
        n3 = np.where(k3 >= 0, self.tri_n[np.where(k3 >= 0, k3, 0)], 0)
        p3 = np.where(has3, np.maximum(n3 - self.D3, 0) / tot3 + self.D3 * typ3 / tot3 * p2, p2)
        return np.log(p3)

    def unigram_logprob(self, c):
        return np.log(self.p1[np.asarray(c, dtype=np.int64)])


def viterbi_lines(lm, lines_cands, lam=1.0, beta=0.0, unary=None, prep=None):
    """lines_cands: per line, per word, the candidate list [(arabic, p), ...]. A candidate may hold several
    Arabic words separated by a space (pair1 table): its LM score is the sum over its words.
    score = log p + lam * (log P_LM(word | 2 before) - beta * log P_unigram(word)) [+ unary[i][j]]
    Returns per line the chosen candidate indexes. All LM look-ups of a batch of lines are done at once."""
    toks, LP = lm_lookups(lm, lines_cands, beta) if prep is None else prep
    return viterbi_decode(lines_cands, toks, LP, lam, unary)


def lm_lookups(lm, lines_cands, beta=0.0):
    """Step 1 of viterbi_lines (the slow part, does not depend on lam): every (h1, h2, w) the search can need,
    looked up in one batch. Returns (token ids per candidate, {(h1, h2, w): log prob})."""
    need = set()
    toks = []
    for cl_line in lines_cands:
        tl = [[tuple(lm.wid(x) for x in a.split()) or (UNK_ID,) for a, _ in cl] for cl in cl_line]
        toks.append(tl)
        hist_sets = [{(BOS_ID, BOS_ID)}]   # possible "last two ids" histories before each word
        for cands in tl:
            new = set()
            for h in hist_sets[-1]:
                for t in cands:
                    hh = h
                    for w in t:
                        need.add((hh[0], hh[1], w))
                        hh = (hh[1], w)
                    new.add(hh)
            hist_sets.append(new)
        for h in hist_sets[-1]:
            need.add((h[0], h[1], EOS_ID))
    need = list(need)
    arr = np.array(need, dtype=np.int64).reshape(-1, 3)
    lp = lm.logprob(arr[:, 0], arr[:, 1], arr[:, 2]) if len(arr) else np.zeros(0)
    if beta:
        lp = lp - beta * lm.unigram_logprob(arr[:, 2])
    return toks, dict(zip(need, lp.tolist()))


def viterbi_decode(lines_cands, toks, LP, lam=1.0, unary=None):
    """Step 2: Viterbi per line; a state = the last two word ids (enough for a trigram LM)."""
    out = []
    for li, (cl_line, tl) in enumerate(zip(lines_cands, toks)):
        # state: history tuple (last two ids) -> (score, back pointer list of choices)
        states = {(BOS_ID, BOS_ID): (0.0, [])}
        for i, (cl, cands) in enumerate(zip(cl_line, tl)):
            new = {}
            for h, (sc, path) in states.items():
                for j, ((a, p), t) in enumerate(zip(cl, cands)):
                    s = sc + math.log(max(p, LOG_FLOOR))
                    if unary is not None:
                        s += unary[li][i][j]
                    hh = h
                    for w in t:
                        s += lam * LP[(hh[0], hh[1], w)]
                        hh = (hh[1], w)
                    if hh not in new or s > new[hh][0]:
                        new[hh] = (s, path + [j])
            states = new
        best = max(states.items(), key=lambda kv: kv[1][0] + lam * LP[(kv[0][0], kv[0][1], EOS_ID)])
        out.append(best[1][1])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["build"])
    ap.add_argument("--corpus", default="models/arabic_tokens_all.txt")
    ap.add_argument("--lines", type=int, default=0)
    ap.add_argument("--min_count", type=int, default=MIN_COUNT)
    args = ap.parse_args()
    out = "models/lm3_%s.npz" % ("all" if not args.lines else args.lines)
    build(args.corpus, out, args.lines, args.min_count)


if __name__ == "__main__":
    main()
