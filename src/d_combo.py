"""
d_combo.py - Person D: the FINAL combined word-level system (d_combo_v3 = my best model).

Franco line -> Arabic line, word by word, choosing the whole line at once:
  1. candidates: shared table (src/d_candidates.py), join el,b,l,w,be,wel,ll + pair1 (off-by-one lines paired when
     the letters line up); TF-IDF char n-gram k-NN for unseen words; letter rules / copy as the last fallback
  2. Viterbi over the candidates of all words of the line (src/d_lm.py) maximising
        log P(candidate | franco word)
          +  LAM_LM  * (log P_LM(candidate | 2 words before) - BETA * log P_unigram(candidate))   trigram KN LM
          +  LAM_W2V * cosine(candidate, word2vec context)                                       (= R2's term)
          +  LAM_TAG * log P_tagger(candidate)                       BiLSTM tagger v3 (word_tagger_all_v3.pt)
     LAM_LM = LAM_TAG = 0, LAM_W2V = 1 is exactly R2; all 0 is exactly R1. BETA = 1 makes the LM term PMI-like
     (rewards words that FIT the context, not words that are just frequent).
  3. (off by default: TAG_MARGIN = 1) the tagger may overrule a word on lines with fewer than TAG_MAXLEN words if
     P_tagger(its word) - P_tagger(chosen word) > TAG_MARGIN. Tested, did not help -> off.

Configs (all settings tuned on tuning_sample() = 5k val_clean lines OUTSIDE the fixed 20k evaluate.py sample):
  v3 (default) tagger v3, lam_lm 0.6, beta 1.0, lam_w2v 1.0, lam_tag 1.5  -> d_combo_v3: clean CER 5.87%, raw 7.35%
  v2           tagger v2, lam_lm 0.5, beta 1.0, lam_w2v 1.0, lam_tag 1.0  -> d_combo:    clean CER 5.96%, raw 7.43%

Inputs (models/, not in git - see notes/student_d_weights.md): candidate table + knn_cache, w2v_arabic_all.model,
lm3_all.npz, word_tagger_all_v3.pt; data/val_clean.csv + data/val.csv for scoring. Needs ~7 GB RAM.
Outputs (real run, via the shared evaluate.py): results/dev_preds_<name>.csv (+ _raw), one row per split in
results/experiments.csv. predict(list_of_franco) -> list_of_arabic (team rule). Every line gets an output.

Run from the repo root with the venv python (PROGRESS_PERSON_D.md rule 7), PowerShell:
  & $PY -X utf8 src/d_combo.py --config v3 --split val_clean      # clean 20k, logged as d_combo_v3
  & $PY -X utf8 src/d_combo.py --config v3 --split val            # raw 20k (val.csv), logged as d_combo_v3
  & $PY -X utf8 src/d_combo.py --config v3 --split both --quick 2000   # test on 2,000 lines, writes nothing
  & $PY -X utf8 src/d_combo.py --text "ana 3ayza aroo7 el gam3a"   # translate one line (inference only)
  & $PY -X utf8 src/d_combo.py --build                            # make missing models (not the tagger: Kaggle)
Any setting can be overridden, e.g. --lam_lm 0.5. A real run appends rows each time it is run.
"""
# ==========================================================================================
# STUDENT D EXPLANATION NOTES (comments only - no code was changed)
# ==========================================================================================
# MY FINAL SYSTEM: d_combo_v3.  clean CER 5.87% | WER 16.81% | EXACT 22.14%
#                                raw   CER 7.35% | WER 18.72% | EXACT 20.36%   (baseline 12.58% / 13.58%)
# INPUT : list of Franco sentences.  OUTPUT: list of Arabic sentences (every line gets an output).
# STEPS:
#   1. candidates from the final table (join el,b,l,w,be,wel,ll + pair1), k-NN for unseen words
#      (min_sim 0.6), letter rules / copy as fallback
#   2. VITERBI over the candidates of all words of the line, maximising the sum over words of:
#         log P(candidate | franco word)                         count prior   (= R1)
#       + 0.6 * (log P_LM(cand | 2 words before) - 1.0 * log P_unigram(cand))  trigram KN LM
#       + 1.0 * cosine(candidate, word2vec context)                            (= R2's term)
#       + 1.5 * log P_tagger(candidate)                                        BiLSTM tagger v3
#      All weights 0 = R1; only w2v = R2. One system that contains all my earlier models.
# TUNING (honest): all weights tuned on 5,000 val_clean lines OUTSIDE evaluate.py's fixed 20k
#   sample (tuning_sample), so the logged 20k score is on lines no setting was chosen on.
#   Grid: lam_lm 0.25-0.75, beta 0.25-1.0, w2v 0/1, lam_tag 0.25-2, min_sim 0.3-0.7. The top is a flat
#   plateau (differences of ~0.01 = noise).
# WHERE THE GAIN CAME FROM (tuning lines, approx.): new table (more prefixes + pair1) ~-0.75,
#   trigram LM -0.68, tagger as a Viterbi term -0.12, min_sim 0.6 -0.04; tagger v2 -> v3 -0.09.
# TRIED AND DROPPED: letting the tagger overrule a word when very confident (TAG_MARGIN):
#   slightly worse once the tagger was already a Viterbi term -> switched off (tag_margin = 1).
# NEEDS: ~7 GB RAM (table, k-NN index, LM, word2vec, tagger). Models are in models/ (not in git).
# ==========================================================================================
import argparse
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ngram_knn          # noqa: E402
import w2v_rerank         # noqa: E402
from preprocess import detok   # noqa: E402

# LOG_FLOOR: probabilities are floored before log() so log(0) never happens.
# TUNE_N / TUNE_SEED: 5,000 tuning lines, seed 2026. LM_BLOCK: Viterbi in blocks of 6,000 lines (RAM).
LOG_FLOOR = 1e-9          # probabilities are floored at this before the log
TUNE_N, TUNE_SEED = 5000, 2026   # tuning lines: tuning_sample()
LM_BLOCK = 6000           # Viterbi in blocks of this many lines (RAM)

# shared settings of every config (the k-NN min_sim, w2v window, override switch)
# SETTINGS = the final values: table file, word2vec, LM, tagger files, min_sim 0.6,
# lam_lm 0.6, beta 1.0, lam_w2v 1.0, lam_tag 1.5, ctx 2 (word2vec window), tag_margin 1.0 (= override off).
SETTINGS = dict(
    table=os.environ.get("D_COMBO_TABLE", "models/d_candidates_join-el-b-l-w-be-wel-ll_p1.pkl"),
    w2v="models/w2v_arabic_all.model", lm="models/lm3_all.npz", tagger="models/word_tagger_all_v3.pt",
    min_sim=0.6, lam_lm=0.6, beta=1.0, lam_w2v=1.0, lam_tag=1.5, ctx=2, tag_margin=1.0, tag_maxlen=60)
# CONFIGS: v3 = final (tagger v3); v2 = the first d_combo (tagger v2, lam_lm 0.5, lam_tag 1.0) = 5.96%.
CONFIGS = {   # name -> (settings that differ, name in experiments.csv)
    "v3": (dict(tagger="models/word_tagger_all_v3.pt", lam_lm=0.6, lam_tag=1.5), "d_combo_v3"),
    "v2": (dict(tagger="models/word_tagger_all_v2.pt", lam_lm=0.5, lam_tag=1.0), "d_combo"),
}
SPLITS = {"val_clean": ["clean"], "val": ["raw"], "both": ["clean", "raw"]}   # -> evaluate.py modes
_models = {}


# tuning_sample: takes val_clean.csv, removes EXACTLY the 20k rows evaluate.py scores on
# (same pandas sample rule, random_state 42), then samples 5,000 of the rest with seed 2026.
# The assert proves no overlap. This keeps the reported score honest.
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
# load: loads each model ONCE (kept in the _models dict): candidate table + saved k-NN answers,
# word2vec, trigram LM, tagger. A part whose weight is 0 is not loaded.
def load(settings=SETTINGS):
    """Load (once) everything the settings need: candidate table + saved k-NN answers, word2vec, LM, tagger."""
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
        from word_tagger import load_tagger
        _models["tg"] = load_tagger(s["tagger"])[:2]
    return _models


# ---------------------------------------------------------------- slow part
# w2v_unary: R2's context score for EVERY candidate (same math as w2v_rerank.rerank_line), but
# returns the scores instead of choosing, so Viterbi can add them up with the other terms.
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


# prepare: the SLOW part, done once per batch: tokens, candidates (k-NN for unseen words),
# word2vec scores and tagger probabilities. Returns one dict per line. Splitting slow
# (prepare) from fast (decide) is what made tuning many weight settings quick.
def prepare(sentences, settings=SETTINGS):
    """The slow part, done once per batch: tokens, candidates (k-NN for unseen words), word2vec term, tagger probs.
    Returns one dict per line; decide() then only applies the weights (fast, used for tuning)."""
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
        from word_tagger import tagger_probs
        probs = tagger_probs(m["tg"], cand, toks, found)
        for L, p in zip(lines, probs):
            L["tg"] = p
    print("  prepared %d lines: k-NN %.0f s, total %.0f s" % (len(lines), t_knn, time.time() - t0))
    return lines


# ---------------------------------------------------------------- fast part
# line_unary: per candidate, the extra score = lam_w2v * w2v cosine + lam_tag * log P_tagger
def line_unary(L, s):
    """Extra score of every candidate of every word: LAM_W2V * word2vec cosine + LAM_TAG * log P_tagger."""
    out = []
    for k, cl in enumerate(L["cands"]):
        u = [0.0] * len(cl)
        if s["lam_w2v"] and L["w2v"]:
            u = [x + s["lam_w2v"] * w for x, w in zip(u, L["w2v"][k])]
        if s["lam_tag"] and L["tg"] is not None and L["tg"][k] is not None:
            u = [x + s["lam_tag"] * math.log(max(float(q), LOG_FLOOR)) for x, q in zip(u, L["tg"][k])]
        out.append(u)
    return out


# decide: the FAST part. With the LM on: Viterbi (d_lm.viterbi_lines) over each line using
# count prior + LM + line_unary. Small batches reuse the LM look-ups across settings (tuning);
# big batches go in blocks of 6,000 lines to save RAM. Without the LM: just argmax per word.
# The tag_margin override (off by default) is the experiment that was dropped.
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
                sc = [math.log(max(p, LOG_FLOOR)) + un[k][j] for j, (_, p) in enumerate(cl)]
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


# render: chosen candidate indexes -> words -> one Arabic sentence (detok fixes punctuation spacing).
def render(lines, choice):
    """Chosen candidates -> Arabic lines (a line without tokens gives its input back)."""
    return [detok(" ".join(c[j][0] for c, j in zip(L["cands"], ch))) if L["toks"] else L["inp"]
            for L, ch in zip(lines, choice)]


# predict: team-standard interface = prepare + decide + render.
def predict(sentences):
    """Team standard (README rule 5): list of Franco lines -> list of Arabic lines."""
    lines = prepare(list(sentences))
    return render(lines, decide(lines))


# describe: one-line summary of the settings, saved as the notes of the experiments.csv row.
def describe(s=SETTINGS):
    """One-line description of the settings, used as the notes of the experiments.csv row."""
    m = _models["cand"].meta
    return ("table %s (train_clean %s lines, %s aligned + %s off-by-one); k-NN k=%d min_sim=%.2f; "
            "Viterbi lam_lm=%.2f beta=%.2f (trigram KN LM on Arabic of all train); w2v lam=%.2f ctx=%d; "
            "tagger %s log-prob lam=%.2f, overrules if margin > %.2f on lines < %d words" % (
                os.path.basename(s["table"]), format(m["lines_read"], ","), format(m["lines_used"], ","),
                format(m.get("lines_used_pair1", 0), ","), _models["cand"].knn_k, s["min_sim"], s["lam_lm"],
                s["beta"], s["lam_w2v"], s["ctx"], os.path.basename(s["tagger"])[:-3], s["lam_tag"], s["tag_margin"],
                s["tag_maxlen"]))


# build_missing: rebuilds every missing model from train_clean.csv in order:
# table (~5-10 min) -> Arabic corpus (~3 min) -> word2vec (~9 min) -> trigram LM (~3 min).
# The tagger needs a GPU, so it is trained on Kaggle (notebooks/student_d_kaggle.ipynb, ~3.7 h).
def build_missing(s=SETTINGS, data_dir="data"):
    """Make every missing model file the system needs from data/train_clean.csv (our data only), in order:
    candidate table -> Arabic corpus -> word2vec -> trigram LM. The tagger is trained on Kaggle (GPU) only."""
    train = os.path.join(data_dir, "train_clean.csv")
    corpus = os.path.join(os.path.dirname(s["w2v"]) or ".", "arabic_tokens_all.txt")
    print("candidate table:", s["table"], "exists" if os.path.exists(s["table"]) else "MISSING -> building (~5-10 min)")
    if not os.path.exists(s["table"]):
        ngram_knn.load_or_build(s["table"], train)
    if not (os.path.exists(s["w2v"]) and os.path.exists(s["lm"])) and not os.path.exists(corpus):
        print("Arabic corpus MISSING -> writing", corpus, "(~3 min)")
        w2v_rerank.write_corpus(train, corpus)
    print("word2vec:", s["w2v"], "exists" if os.path.exists(s["w2v"]) else "MISSING -> training (~9 min)")
    if not os.path.exists(s["w2v"]):
        w2v_rerank.train_w2v(corpus, s["w2v"])
    print("trigram LM:", s["lm"], "exists" if os.path.exists(s["lm"]) else "MISSING -> building (~3 min)")
    if not os.path.exists(s["lm"]):
        from d_lm import build
        build(corpus, s["lm"])
    if os.path.exists(s["tagger"]):
        print("tagger:", s["tagger"], "exists")
    else:
        print("tagger:", s["tagger"], "MISSING -> train it on Kaggle with notebooks/student_d_kaggle.ipynb (~3.7 h GPU)")
    print("(the k-NN answers file is made by the first real run: ~15-20 min of k-NN search per 20k lines)")


# main: command line. Examples:
#   --config v3 --split val_clean   -> score the clean 20k sample with evaluate.py (logged)
#   --text "ana 3ayza aroo7 el gam3a" -> translate one line (good for a live demo)
#   --build                          -> make missing models
def main():
    ap = argparse.ArgumentParser(description="Person D final system d_combo (default config v3 = d_combo_v3)")
    ap.add_argument("--config", choices=sorted(CONFIGS), default="v3")
    ap.add_argument("--split", choices=sorted(SPLITS), default="both",
                    help="val_clean = fixed 20k of val_clean.csv, val = fixed 20k of raw val.csv, both")
    ap.add_argument("--quick", type=int, default=0, help="score only the first N lines of each sample, write nothing")
    ap.add_argument("--name", default=None, help="name in experiments.csv (default: from the config)")
    ap.add_argument("--notes", default="")
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="results", help="where evaluate.py writes dev_preds + experiments.csv")
    ap.add_argument("--text", default=None, help="translate this one Franco line, print it, write nothing")
    ap.add_argument("--build", action="store_true", help="make the missing model files, then stop")
    for k, v in SETTINGS.items():
        ap.add_argument("--" + k, type=type(v), default=None, help="override (config value: see CONFIGS)")
    args = ap.parse_args()
    changes, default_name = CONFIGS[args.config]
    SETTINGS.update(changes)
    for k in list(SETTINGS):
        if getattr(args, k) is not None:
            SETTINGS[k] = getattr(args, k)
    if args.build:
        build_missing(SETTINGS, args.data)
        return
    from evaluate import evaluate, run_model
    load()
    if args.text is not None:
        pred, how = run_model(predict, [args.text])
        print("Franco:", args.text)
        print("Arabic:", pred[0], "" if how[0] == "model" else "(copied as-is: not Franco)")
        return
    notes = describe() + ("; " + args.notes if args.notes else "")
    print(notes)
    if args.quick:
        print("TEST RUN -> nothing written")
    evaluate(predict, args.name or default_name, notes, SPLITS[args.split], args.data, args.out, quick=args.quick)


if __name__ == "__main__":
    main()
