"""
d_combo.py - Person D: the COMBINED word-level system (built after the #30 error analysis).

  1. candidates: shared table (src/d_candidates.py); best table = join el,b,l,w,be,wel,ll + pair1
     (off-by-one lines paired when the letters line up), k-NN for unseen words
  2. choose a candidate per word for the whole line at once (Viterbi, src/d_lm.py):
        log P(candidate | franco word)
          +  LAM_LM * (log P_LM(candidate | 2 words before) - BETA * log P_unigram(candidate))
          +  LAM_W2V * cosine(candidate, word2vec context)                          (= R2's term)
          +  LAM_TAG * log P_tagger(candidate)      (full-data BiLSTM tagger: v3 = word_tagger_all_v3.pt, trained on this table)
     LAM_LM = LAM_TAG = 0, LAM_W2V = 1 is exactly R2; all 0 is exactly R1.
     BETA > 0 takes away part of the plain word frequency, so the LM rewards words that FIT the context
     rather than words that are just common (with BETA = 1 the LM term is a PMI-like score).
  3. (optional, off by default: TAG_MARGIN = 1) the tagger may overrule a word on lines with fewer than
     TAG_MAXLEN words if P_tagger(its word) - P_tagger(chosen word) > TAG_MARGIN (first version of the combination)

predict(list_of_franco) -> list_of_arabic (team rule). prepare() does the slow part once (k-NN, word2vec,
tagger); decide() applies the settings, so settings can be tuned fast on saved data.
Every line gets an output (rule 11): no tokens -> the input is given back; every word has >= 1 candidate.

Run from the repo root with the venv python (PROGRESS_PERSON_D.md rule 7):
  & $PY -X utf8 src/d_combo.py --quick 5000 --modes clean     # test, writes nothing
  & $PY -X utf8 src/d_combo.py --name d_combo                  # REAL run: clean + raw 20k, logged by evaluate.py
"""
import argparse
import math
import os
import sys
import time
from collections import Counter

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ngram_knn          # noqa: E402
import w2v_rerank         # noqa: E402
from preprocess import detok   # noqa: E402

SETTINGS = dict(
    table=os.environ.get("D_COMBO_TABLE", "models/d_candidates_join-el-b-l-w-be-wel-ll_p1.pkl"),
    w2v="models/w2v_arabic_all.model", lm="models/lm3_all.npz", tagger="models/word_tagger_all_v3.pt",
    # final settings, tuned on d_combo.tuning_sample() (5k val_clean lines outside the fixed 20k sample)
    # d_combo_v3 (2026-12-14): tagger v3 (trained on this table), lam_lm 0.6, lam_tag 1.5.
    # The first d_combo (logged 5.96% / 7.43%) = --tagger models/word_tagger_all_v2.pt --lam_lm 0.5 --lam_tag 1.0
    min_sim=0.6, lam_lm=0.6, beta=1.0, lam_w2v=1.0, lam_tag=1.5, ctx=2, tag_margin=1.0, tag_maxlen=60)
_models = {}


TUNE_N, TUNE_SEED = 5000, 2026
LM_BLOCK = 6000           # Viterbi in blocks of this many lines (RAM)


def tuning_sample(data_dir="data", n=TUNE_N, seed=TUNE_SEED):
    """The lines used for TUNING (franco, gold): n lines of val_clean.csv that are NOT in evaluate.py's fixed
    20k sample (same pandas sample rule as evaluate.load_sample), picked with a fixed seed from the rest.
    So the logged 20k score stays a score on lines no setting was chosen on."""
    import pandas as pd
    from evaluate import SAMPLE_SIZE, SEED
    df = pd.read_csv(os.path.join(data_dir, "val_clean.csv"), keep_default_na=False, dtype=str)
    fixed = df.sample(n=SAMPLE_SIZE, random_state=SEED).index
    rest = df.drop(index=fixed)
    tune = rest.sample(n=n, random_state=seed)
    assert not set(tune.index) & set(fixed)
    return tune["franco"].tolist(), tune["egyptian"].tolist(), tune.index.tolist()


# ---------------------------------------------------------------- loading
def load(settings=SETTINGS):
    s = settings
    if "cand" not in _models:
        cand = ngram_knn.load_or_build(s["table"])
        cand.set_options(min_sim=s["min_sim"])
        cache = s["table"].replace("d_candidates", "knn_cache")
        print("saved k-NN answers loaded:", format(cand.load_cache(cache), ","))
        _models.update(cand=cand, cache=cache)
    if "wv" not in _models and s["lam_w2v"]:
        _models["wv"] = w2v_rerank.load_wv(s["w2v"])
    if "lm" not in _models and s["lam_lm"]:
        from d_lm import NgramLM
        _models["lm"] = NgramLM(s["lm"])
    if "tg" not in _models and (s["tag_margin"] < 1 or s["lam_tag"]):
        import torch
        import word_tagger as wt
        ck = torch.load(s["tagger"], map_location=wt.DEVICE, weights_only=False)
        vocabs = tuple(wt.Vocab(itos[2:]) for itos in (ck["words"], ck["chars"], ck["out"]))
        model = wt.Tagger(len(vocabs[0]), len(vocabs[1]), len(vocabs[2]), **ck["config"]["model"]).to(wt.DEVICE)
        model.load_state_dict(ck["state_dict"])
        model.eval()
        _models["tg"] = (model, vocabs)
    return _models


# ---------------------------------------------------------------- slow part
def w2v_unary(cands, vec, ctx):
    """R2's term for every candidate: cosine(candidate, mean vector of the TOP candidates of ctx words left and
    right). Same as w2v_rerank.rerank_line (no context -> 0 for all; no vector -> mean of the others)."""
    top = [vec(c[0][0]) for c in cands]
    out = []
    for i, cl in enumerate(cands):
        if len(cl) == 1:
            out.append([0.0])
            continue
        ctxv = [top[j] for j in range(max(0, i - ctx), min(len(cands), i + ctx + 1)) if j != i and top[j] is not None]
        if not ctxv:
            out.append([0.0] * len(cl))
            continue
        c = np.sum(ctxv, axis=0)
        c /= (np.linalg.norm(c) or 1.0)
        sims = [None if vec(a) is None else float(vec(a) @ c) for a, _ in cl]
        known = [x for x in sims if x is not None]
        fill = sum(known) / len(known) if known else 0.0
        out.append([fill if x is None else x for x in sims])
    return out


def prepare(sentences, settings=SETTINGS):
    m = load(settings)
    cand = m["cand"]
    t0 = time.time()
    toks = [cand.franco_tokens(s) for s in sentences]
    n_cached = len(cand._cache)
    found = cand.lookup([w for t in toks for w in t])
    if len(cand._cache) > n_cached:
        cand.save_cache(m["cache"])
    t_knn = time.time() - t0
    lines = []
    vec = w2v_rerank.UnitVectors(m["wv"]) if "wv" in m else None
    for s, t in zip(sentences, toks):
        cl = [found[w][0] for w in t]
        lines.append({"inp": s, "toks": t, "cands": cl, "src": [found[w][1] for w in t],
                      "w2v": w2v_unary(cl, vec, settings["ctx"]) if vec and t else None, "tg": None})
    if "tg" in m:
        from d_analysis import tagger_probs
        probs = tagger_probs(m["tg"], cand, toks, found)
        for L, p in zip(lines, probs):
            L["tg"] = p
    print("  prepared %d lines: k-NN %.0f s, total %.0f s" % (len(lines), t_knn, time.time() - t0))
    return lines


# ---------------------------------------------------------------- fast part
def line_unary(L, s):
    """Extra score of every candidate of every word: LAM_W2V * word2vec cosine + LAM_TAG * log P_tagger."""
    out = []
    for k, cl in enumerate(L["cands"]):
        u = [0.0] * len(cl)
        if s["lam_w2v"] and L["w2v"]:
            u = [x + s["lam_w2v"] * w for x, w in zip(u, L["w2v"][k])]
        if s["lam_tag"] and L["tg"] is not None and L["tg"][k] is not None:
            u = [x + s["lam_tag"] * math.log(max(float(q), 1e-9)) for x, q in zip(u, L["tg"][k])]
        out.append(u)
    return out


def decide(lines, settings=SETTINGS):
    """Candidate index per word for every line, with the given settings."""
    s = settings
    todo = [i for i, L in enumerate(lines) if L["toks"]]
    choice = [[] for _ in lines]
    if s["lam_lm"]:
        from d_lm import lm_lookups, viterbi_lines
        if len(todo) <= LM_BLOCK:
            # small batch (tuning): LM look-ups do not depend on lam -> keep them and reuse them
            key = (id(lines), len(lines), s["beta"])
            if _models.get("lm_prep_key") != key:
                _models["lm_prep"] = lm_lookups(_models["lm"], [lines[i]["cands"] for i in todo], s["beta"])
                _models["lm_prep_key"] = key
            blocks = [(todo, _models["lm_prep"])]
        else:
            # big batch: blocks of LM_BLOCK lines, so the look-up table stays small in RAM (same result)
            blocks = [(todo[b:b + LM_BLOCK], None) for b in range(0, len(todo), LM_BLOCK)]
        for idx, prep in blocks:
            res = viterbi_lines(_models["lm"], [lines[i]["cands"] for i in idx], s["lam_lm"], s["beta"],
                                [line_unary(lines[i], s) for i in idx], prep=prep)
            for i, r in zip(idx, res):
                choice[i] = r
    else:
        for i in todo:
            L = lines[i]
            ch = []
            un = line_unary(L, s)
            for k, cl in enumerate(L["cands"]):
                sc = [math.log(max(p, 1e-9)) + un[k][j] for j, (_, p) in enumerate(cl)]
                ch.append(int(np.argmax(sc)))
            choice[i] = ch
    if s["tag_margin"] < 1:
        for i in todo:
            L = lines[i]
            if L["tg"] is None or len(L["toks"]) >= s["tag_maxlen"]:
                continue
            for k, p in enumerate(L["tg"]):
                if p is not None:
                    t = int(np.argmax(p))
                    if p[t] - p[choice[i][k]] > s["tag_margin"]:
                        choice[i][k] = t
    return choice


def render(lines, choice):
    return [detok(" ".join(c[j][0] for c, j in zip(L["cands"], ch))) if L["toks"] else L["inp"]
            for L, ch in zip(lines, choice)]


def predict(sentences):
    """Team standard (README rule 5): list of Franco lines -> list of Arabic lines."""
    lines = prepare(list(sentences))
    return render(lines, decide(lines))


def describe(s=SETTINGS):
    m = _models["cand"].meta
    return ("table %s (train_clean %s lines, %s aligned + %s off-by-one); k-NN k=%d min_sim=%.2f; "
            "Viterbi lam_lm=%.2f beta=%.2f (trigram KN LM on Arabic of all train); w2v lam=%.2f ctx=%d; "
            "tagger %s log-prob lam=%.2f, overrules if margin > %.2f on lines < %d words" % (
                os.path.basename(s["table"]), format(m["lines_read"], ","), format(m["lines_used"], ","),
                format(m.get("lines_used_pair1", 0), ","), _models["cand"].knn_k, s["min_sim"], s["lam_lm"],
                s["beta"], s["lam_w2v"], s["ctx"], os.path.basename(s["tagger"])[:-3], s["lam_tag"], s["tag_margin"],
                s["tag_maxlen"]))


def main():
    ap = argparse.ArgumentParser(description="Person D combined system")
    ap.add_argument("--quick", type=int, default=0)
    ap.add_argument("--modes", default="clean,raw")
    ap.add_argument("--name", default="d_combo")
    ap.add_argument("--notes", default="")
    for k, v in SETTINGS.items():
        ap.add_argument("--" + k, type=type(v), default=v)
    args = ap.parse_args()
    for k in SETTINGS:
        SETTINGS[k] = getattr(args, k)
    from evaluate import evaluate
    load()
    notes = describe() + ("; " + args.notes if args.notes else "")
    print(notes)
    if args.quick:
        print("TEST RUN -> nothing written")
    evaluate(predict, args.name, notes, args.modes.split(","), quick=args.quick)


if __name__ == "__main__":
    main()
