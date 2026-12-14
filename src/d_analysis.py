"""
d_analysis.py - Person D, task #30: error analysis of R2 (w2v_rerank) and the full-data tagger.

Step 1  collect: run R2 and the tagger again on the fixed val sample (same input handling as evaluate.py)
        and SAVE, for every word, its candidates, where they came from (seen / knn / rule / copy), R2's choice
        and the tagger's probabilities. Checked against the logged dev_preds (must be identical).
        -> models/d_words_<mode>.pkl  (not in git; used again by the combination / LM experiments)
Step 2  buckets: split the CHARACTER errors (the CER numerator) into buckets:
          (d) the line's word count differs from gold (alignment problem; the whole line's errors)
          otherwise word by word (a line's errors are shared out over its wrong words in proportion to
          their own edit distance; a line with no wrong word but some errors = spacing -> (f)):
          (f) punctuation / spacing          (c) unseen Franco word (k-NN / letter rules / copied)
          (e) spelling variant only (hamza, ة/ه, ى/ي, diacritics, tatweel)
          (a) gold word NOT among the candidates (ceiling)   (b) gold among the candidates, wrong one chosen
          (g) line copied as-is by evaluate.py (already Arabic / no letters)
        -> results/error_analysis_student_d.md

Run from the repo root with the venv python (PROGRESS_PERSON_D.md rule 7):
  & $PY -X utf8 src/d_analysis.py collect --modes clean,raw
  & $PY -X utf8 src/d_analysis.py buckets      # writes the report
  & $PY -X utf8 src/d_analysis.py extra        # appends the (d) detail + CER by line length
"""
import argparse
import os
import pickle
import re
import sys
import time
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from baseline_dict import arabic_tokens                       # noqa: E402
from clean import clean_franco_input                          # noqa: E402
from evaluate import load_sample, needs_model                 # noqa: E402
from metrics import edit_distance, score                      # noqa: E402
from preprocess import detok                                  # noqa: E402

TABLE = "models/d_candidates_join-el-b-l-w.pkl"
W2V = "models/w2v_arabic_all.model"
TAGGER = "models/word_tagger_all_v2.pt"
R2_PREDS = "results/dev_preds_w2v_rerank_join-el-b-l-w%s.csv"
TG_PREDS = "results/dev_preds_word_tagger_all_v2%s.csv"

WORDCHAR = re.compile(r"\w")
HAMZA = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا", "ة": "ه", "ى": "ي", "ـ": None})
DIAC = re.compile(r"[ؐ-ًؚ-ٰٟۖ-ۭ]")


def norm(w):
    """Spelling-variant key: hamza forms -> ا, ة -> ه, ى -> ي, no diacritics / tatweel."""
    return DIAC.sub("", w).translate(HAMZA)


def words_path(mode):
    return "models/d_words_%s.pkl" % mode


# ---------------------------------------------------------------- step 1: collect
def load_models(with_tagger=True):
    import ngram_knn
    import w2v_rerank
    cand = ngram_knn.load_or_build(TABLE)
    print("saved k-NN answers loaded:", cand.load_cache(TABLE.replace("d_candidates", "knn_cache")))
    wv = w2v_rerank.load_wv(W2V)
    tg = None
    if with_tagger:
        import torch
        import word_tagger as wt
        ck = torch.load(TAGGER, map_location=wt.DEVICE, weights_only=False)
        vocabs = tuple(wt.Vocab(itos[2:]) for itos in (ck["words"], ck["chars"], ck["out"]))
        model = wt.Tagger(len(vocabs[0]), len(vocabs[1]), len(vocabs[2]), **ck["config"]["model"]).to(wt.DEVICE)
        model.load_state_dict(ck["state_dict"])
        model.eval()
        tg = (model, vocabs)
    return cand, wv, tg


def tagger_probs(tg, cand, toks, found, batch_size=128):
    """Softmax over each word's candidates (None for words with one candidate). Same as TaggerPredictor."""
    import torch
    import word_tagger as wt
    model, vocabs = tg
    probs = [[None] * len(t) for t in toks]
    todo = [i for i, t in enumerate(toks) if any(len(found[w][0]) > 1 for w in t)]
    with torch.no_grad():
        for start in range(0, len(todo), batch_size):
            idx = todo[start:start + batch_size]
            items = [wt.encode(toks[i], [found[w][0] for w in toks[i]], vocabs, cand.freq) for i in idx]
            words, chars, lens, cands, prior, _ = wt.collate(items)
            p = torch.softmax(model(words, chars, lens, cands, prior), -1).cpu().numpy()
            for b, i in enumerate(idx):
                for t, w in enumerate(toks[i]):
                    k = len(found[w][0])
                    if k > 1:
                        probs[i][t] = p[b, t, :k].astype(np.float32)
            if start % (batch_size * 40) == 0:
                print("  tagger %d / %d lines" % (start, len(todo)))
    return probs


def collect(mode, cand, wv, tg, n=20000):
    import w2v_rerank
    t0 = time.time()
    franco, gold = load_sample(mode)
    franco, gold = franco[:n], gold[:n]
    lines = []
    for f, g in zip(franco, gold):
        f = str(f)
        if needs_model(f):
            lines.append({"franco": f, "gold": g, "how": "model", "inp": clean_franco_input(f)})
        else:
            lines.append({"franco": f, "gold": g, "how": "copied", "inp": None})
    model_lines = [L for L in lines if L["how"] == "model"]
    toks = [cand.franco_tokens(L["inp"]) for L in model_lines]
    found = cand.lookup([w for t in toks for w in t])
    print("[%s] lookup done (%.0f s)" % (mode, time.time() - t0))
    vec = w2v_rerank.UnitVectors(wv)
    stats = Counter()
    probs = tagger_probs(tg, cand, toks, found) if tg else [[None] * len(t) for t in toks]
    print("[%s] tagger done (%.0f s)" % (mode, time.time() - t0))
    for L, t, pr in zip(model_lines, toks, probs):
        cl = [found[w][0] for w in t]
        r2 = w2v_rerank.rerank_line(cl, vec, w2v_rerank.LAMBDA, w2v_rerank.CTX, stats)
        L["toks"] = t
        L["cands"] = cl
        L["src"] = [found[w][1] for w in t]
        L["r2"] = [[a for a, _ in c].index(x) for c, x in zip(cl, r2)]
        L["tg"] = pr
    with open(words_path(mode), "wb") as f:
        pickle.dump(lines, f, protocol=pickle.HIGHEST_PROTOCOL)
    print("[%s] saved %s (%.0f s)" % (mode, words_path(mode), time.time() - t0))
    return lines


def line_pred(L, choice):
    """choice: list of candidate indexes (one per token) -> the prediction string (like predict())."""
    if L["how"] == "copied":
        return L["franco"]
    if not L["toks"]:
        return L["inp"]
    return detok(" ".join(c[j][0] for c, j in zip(L["cands"], choice)))


def tagger_choice(L):
    return [0 if p is None else int(np.argmax(p)) for p in L["tg"]]


def check(mode, lines):
    suf = "" if mode == "clean" else "_" + mode
    for name, path, fn in (("R2", R2_PREDS % suf, lambda L: L["r2"]), ("tagger", TG_PREDS % suf, tagger_choice)):
        if not os.path.exists(path):
            continue
        ref = pd.read_csv(path, keep_default_na=False, dtype=str)["pred"].tolist()[:len(lines)]
        mine = [line_pred(L, fn(L) if L["how"] == "model" else None) for L in lines]
        diff = sum(a != b for a, b in zip(mine, ref))
        s = score(mine, [L["gold"] for L in lines])
        print("[%s] %s: %d lines differ from %s | CER %.4f WER %.4f EXACT %.4f"
              % (mode, name, diff, path, s["CER"], s["WER"], s["EXACT"]))


def load_words(mode):
    with open(words_path(mode), "rb") as f:
        return pickle.load(f)


# ---------------------------------------------------------------- step 2: buckets
BUCKETS = [("a", "gold word not among the candidates (ceiling)"),
           ("b", "gold among the candidates, wrong one chosen"),
           ("c", "unseen Franco word (k-NN / letter rules / copied)"),
           ("d", "line word count differs from gold (alignment)"),
           ("e", "spelling variant only (hamza, ة/ه, ى/ي, diacritics)"),
           ("f", "punctuation / spacing"),
           ("g", "line copied as-is (already Arabic / no letters)")]


def align_words(pw, gw):
    """Word alignment allowing 1-1, 2-1 (two predicted words = one gold word), 1-2, insert, delete.
    Returns a list of (op, pred indexes, gold indexes)."""
    n, m = len(pw), len(gw)
    INF = 1e9
    D = np.full((n + 1, m + 1), INF)
    B = {}
    D[0, 0] = 0

    def sub(a, b):
        return edit_distance(a, b) / max(len(a), len(b), 1)
    for i in range(n + 1):
        for j in range(m + 1):
            if i == 0 and j == 0:
                continue
            best, bp = INF, None
            if i and j and D[i - 1, j - 1] + sub(pw[i - 1], gw[j - 1]) < best:
                best, bp = D[i - 1, j - 1] + sub(pw[i - 1], gw[j - 1]), ("1-1", 1, 1)
            if i >= 2 and j and D[i - 2, j - 1] + sub(pw[i - 2] + pw[i - 1], gw[j - 1]) + 0.1 < best:
                best, bp = D[i - 2, j - 1] + sub(pw[i - 2] + pw[i - 1], gw[j - 1]) + 0.1, ("2-1", 2, 1)
            if i and j >= 2 and D[i - 1, j - 2] + sub(pw[i - 1], gw[j - 2] + gw[j - 1]) + 0.1 < best:
                best, bp = D[i - 1, j - 2] + sub(pw[i - 1], gw[j - 2] + gw[j - 1]) + 0.1, ("1-2", 1, 2)
            if i and D[i - 1, j] + 1 < best:
                best, bp = D[i - 1, j] + 1, ("del", 1, 0)
            if j and D[i, j - 1] + 1 < best:
                best, bp = D[i, j - 1] + 1, ("ins", 0, 1)
            D[i, j], B[i, j] = best, bp
    ops, i, j = [], n, m
    while i or j:
        op, di, dj = B[i, j]
        ops.append((op, list(range(i - di, i)), list(range(j - dj, j))))
        i, j = i - di, j - dj
    return ops[::-1]


def analyse(lines, choose, n_ex=2):
    """Bucket the char errors of one system. choose(L) -> candidate indexes."""
    err, ex = Counter(), defaultdict(list)
    words = Counter()          # word-level counts on aligned lines
    mis_tokens = Counter()     # (d): Franco tokens involved in 2-1 / 1-2 / del / ins
    mis_ops = Counter()
    total_err = total_chars = 0
    for L in lines:
        ch = choose(L) if L["how"] == "model" else None
        p, g = line_pred(L, ch).strip(), str(L["gold"]).strip()
        e = edit_distance(p, g)
        total_err += e
        total_chars += max(len(g), 1)
        if L["how"] == "copied" or not L["toks"]:
            err["g"] += e
            continue
        pw = [c[j][0] for c, j in zip(L["cands"], ch)]
        gw = arabic_tokens(g)
        if len(pw) != len(gw):
            err["d"] += e
            if len(pw) <= 80 and len(gw) <= 80:
                for op, pi, gi in align_words(pw, gw):
                    if op != "1-1":
                        mis_ops[op] += 1
                        for k in pi:
                            mis_tokens[(op, L["toks"][k])] += 1
                        if op == "ins" and pi == [] and gi:
                            pass
            if len(ex["d"]) < n_ex and e and len(L["toks"]) < 12:
                ex["d"].append((L["inp"], p, g))
            continue
        wrong = []
        for k, (w, c, j, gj) in enumerate(zip(L["toks"], L["cands"], ch, gw)):
            pj = c[j][0]
            words["all"] += 1
            in_c = any(a == gj for a, _ in c)
            words["gold_in_cands"] += in_c
            if pj == gj:
                continue
            words["wrong"] += 1
            if not WORDCHAR.search(pj) or not WORDCHAR.search(gj):
                b = "f"
            elif L["src"][k] != "seen":
                b = "c"
            elif norm(pj) == norm(gj):
                b = "e"
                words["e_in_cands"] += in_c
            elif not in_c:
                b = "a"
            else:
                b = "b"
            words["wrong_" + b] += 1
            wrong.append((b, edit_distance(pj, gj), w, pj, gj, c))
        s = sum(x[1] for x in wrong)
        if s == 0:
            err["f"] += e
            continue
        for b, we, w, pj, gj, c in wrong:
            err[b] += e * we / s
            if len(ex[b]) < n_ex and (not ex[b] or ex[b][-1][0] != w):
                ex[b].append((w, pj, gj, ", ".join("%s %.2f" % (a, q) for a, q in c[:4])))
    return {"err": err, "total_err": total_err, "total_chars": total_chars, "ex": ex, "words": words,
            "mis_tokens": mis_tokens, "mis_ops": mis_ops}


def bucket_table(res):
    rows = ["| Bucket | CER points | share of all char errors | example(s) |", "|---|---|---|---|"]
    for b, label in BUCKETS:
        e = res["err"][b]
        exs = []
        for x in res["ex"][b]:
            if b == "d":
                exs.append("`%s` -> %s (gold %s)" % (x[0][:60], x[1][:60], x[2][:60]))
            else:
                exs.append("`%s` -> %s (gold %s; cands: %s)" % x)
        rows.append("| (%s) %s | %.2f | %.1f%% | %s |" % (b, label, 100 * e / res["total_chars"],
                                                          100 * e / max(res["total_err"], 1), "<br>".join(exs)))
    rows.append("| **total** | **%.2f** | 100%% | |" % (100 * res["total_err"] / res["total_chars"]))
    return "\n".join(rows)


def compare(lines, r2, tg, n_top=12):
    """Where the tagger beats R2 and where it loses (lines + words + most common swaps)."""
    better = worse = 0
    gain = loss = 0
    win, lose, both = Counter(), Counter(), Counter()
    wins_ex, loss_ex = Counter(), Counter()
    by_bucket = Counter()
    for L in lines:
        if L["how"] != "model" or not L["toks"]:
            continue
        a, b = r2(L), tg(L)
        g = str(L["gold"]).strip()
        ea = edit_distance(line_pred(L, a).strip(), g)
        eb = edit_distance(line_pred(L, b).strip(), g)
        better += eb < ea
        worse += eb > ea
        gain += max(ea - eb, 0)
        loss += max(eb - ea, 0)
        gw = arabic_tokens(g)
        if len(gw) != len(L["toks"]):
            continue
        for c, i, j, gj, src in zip(L["cands"], a, b, gw, L["src"]):
            if i == j:
                continue
            pa, pb = c[i][0], c[j][0]
            if pb == gj:
                win["tagger right"] += 1
                wins_ex[(pa, pb)] += 1
            elif pa == gj:
                lose["R2 right"] += 1
                loss_ex[(pa, pb)] += 1
            else:
                both["both wrong"] += 1
            kind = "same spelling key" if norm(pa) == norm(pb) else "different word"
            by_bucket[(kind, "tagger right" if pb == gj else "R2 right" if pa == gj else "both wrong")] += 1
    return {"better": better, "worse": worse, "gain": gain, "loss": loss, "win": win, "lose": lose,
            "both": both, "wins_ex": wins_ex.most_common(n_top), "loss_ex": loss_ex.most_common(n_top),
            "by_kind": by_bucket}


def buckets(out_path="results/error_analysis_student_d.md", mode="clean"):
    lines = load_words(mode)
    r2 = lambda L: L["r2"]                                     # noqa: E731
    res_r2, res_tg = analyse(lines, r2), analyse(lines, tagger_choice)
    md = ["# Error analysis, Person D (task #30)", "",
          "Fixed val sample `%s`, %d lines; system errors split into buckets (see src/d_analysis.py)." % (mode, len(lines)),
          "CER points of all buckets add up to the system's CER. A line whose word count matches gold has its",
          "errors shared out over its wrong words (in proportion to each word's own edit distance).", ""]
    for name, res in (("R2 w2v_rerank_join-el-b-l-w", res_r2), ("tagger word_tagger_all_v2", res_tg)):
        w = res["words"]
        md += ["## %s" % name, "", bucket_table(res), "",
               "Word level, on lines whose word count matches gold: %s words, %s wrong (%.2f%%); gold among the "
               "candidates for **%.2f%%** of all words (ceiling); wrong words by bucket: %s." % (
                   format(w["all"], ","), format(w["wrong"], ","), 100 * w["wrong"] / max(w["all"], 1),
                   100 * w["gold_in_cands"] / max(w["all"], 1),
                   ", ".join("%s %s" % (b, format(w["wrong_" + b], ",")) for b in "abcef")),
               "Of the spelling-variant words (e), gold was among the candidates for %s." % format(w["e_in_cands"], ","),
               ""]
    d = res_r2
    md += ["## (d) lines whose word count differs from gold (R2)", "",
           "Word alignment of R2's words to gold (1-1, 2-1 = two of our words are ONE gold word, 1-2 = one of our "
           "words is TWO gold words, del = our extra word, ins = gold word we have nothing for): %s." %
           ", ".join("%s %s" % (k, format(v, ",")) for k, v in d["mis_ops"].most_common()), ""]
    for op in ("2-1", "1-2", "del"):
        top = [(t, c) for (o, t), c in d["mis_tokens"].most_common() if o == op][:20]
        md.append("- **%s**, most common Franco tokens: %s" % (op, ", ".join("`%s` %d" % x for x in top)))
    cmp_ = compare(lines, r2, tagger_choice)
    md += ["", "## Tagger vs R2", "",
           "Lines: tagger better %s, worse %s (char errors won %s, lost %s)." % (
               format(cmp_["better"], ","), format(cmp_["worse"], ","), format(cmp_["gain"], ","), format(cmp_["loss"], ",")),
           "Words where they choose differently (lines with matching word count): tagger right %s, R2 right %s, "
           "both wrong %s." % (format(cmp_["win"]["tagger right"], ","), format(cmp_["lose"]["R2 right"], ","),
                               format(cmp_["both"]["both wrong"], ",")),
           "By kind of swap: %s." % ", ".join("%s / %s %s" % (k[0], k[1], format(v, ",")) for k, v in sorted(cmp_["by_kind"].items())),
           "", "Tagger wins most often (R2 word -> tagger word = gold): " +
           ", ".join("%s -> %s %d" % (a, b, c) for (a, b), c in cmp_["wins_ex"]),
           "", "Tagger loses most often (R2 word = gold -> tagger word): " +
           ", ".join("%s -> %s %d" % (a, b, c) for (a, b), c in cmp_["loss_ex"]), ""]
    text = "\n".join(md)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(text + "\n")
    print("wrote", out_path)
    return res_r2, res_tg, cmp_


def extra(out_path="results/error_analysis_student_d.md", mode="clean"):
    """(d) split by alignment operation + CER by line length (R2 vs tagger). Appended to the report."""
    lines = load_words(mode)
    md = ["## (d) in detail: how much is the word-count mismatch itself?", ""]
    for name, ch in (("R2", lambda L: L["r2"]), ("tagger", tagger_choice)):
        tot = totc = dl = dc = de = m_err = m_ch = 0
        op_err, pairs, pex = Counter(), Counter(), {}
        for L in lines:
            if L["how"] != "model" or not L["toks"]:
                continue
            g = str(L["gold"]).strip()
            c = ch(L)
            e = edit_distance(line_pred(L, c).strip(), g)
            tot += e
            totc += max(len(g), 1)
            pw, gw = [cc[j][0] for cc, j in zip(L["cands"], c)], arabic_tokens(g)
            if len(pw) == len(gw):
                m_err, m_ch = m_err + e, m_ch + len(g)
                continue
            dl, dc, de = dl + 1, dc + len(g), de + e
            if len(pw) > 80 or len(gw) > 80:
                op_err["line > 80 words (not aligned)"] += e
                continue
            for op, pi, gi in align_words(pw, gw):
                op_err[op] += edit_distance("".join(pw[k] for k in pi), "".join(gw[k] for k in gi))
                if op == "2-1":
                    key = (L["toks"][pi[0]], "X" if len(L["toks"][pi[1]]) > 3 else L["toks"][pi[1]])
                    pairs[key] += 1
                    pex.setdefault(key, (L["toks"][pi[0]] + " " + L["toks"][pi[1]], " ".join(pw[k] for k in pi),
                                         "".join(gw[k] for k in gi)))
        md += ["**%s**: mismatched lines %s (%.1f%% of lines, %.1f%% of gold characters); CER inside them %.2f%%, "
               "on matched lines %.2f%%. (d) errors by alignment operation, in CER points: %s." % (
                   name, format(dl, ","), 100 * dl / len(lines), 100 * dc / totc, 100 * de / dc, 100 * m_err / m_ch,
                   ", ".join("%s %.2f" % (k, 100 * v / totc) for k, v in op_err.most_common())), ""]
        if name == "R2":
            md += ["Most common 2-1 cases (two of our tokens = one gold word; X = any word longer than 3 letters):", ""]
            md += ["- %d `%s` + %s, e.g. `%s` -> %s (gold %s)" % (v, k[0], k[1], *pex[k]) for k, v in pairs.most_common(20)]
            md.append("")
    B = [(0, 10), (10, 20), (20, 40), (40, 80), (80, 10**6)]
    agg = Counter()
    for L in lines:
        if L["how"] != "model" or not L["toks"]:
            continue
        n, g = len(L["toks"]), str(L["gold"]).strip()
        b = next(x for x in B if x[0] <= n < x[1])
        agg[(b, "n")] += 1
        agg[(b, "ch")] += len(g)
        agg[(b, "r2")] += edit_distance(line_pred(L, L["r2"]).strip(), g)
        agg[(b, "tg")] += edit_distance(line_pred(L, tagger_choice(L)).strip(), g)
    tc = sum(agg[(b, "ch")] for b in B)
    md += ["## CER by line length (Franco tokens), R2 vs tagger", "",
           "| tokens | lines | share of gold chars | R2 CER | tagger CER |", "|---|---|---|---|---|"]
    for b in B:
        md.append("| %d-%s | %s | %.1f%% | %.2f%% | %.2f%% |" % (
            b[0], b[1] - 1 if b[1] < 10**6 else "", format(agg[(b, "n")], ","), 100 * agg[(b, "ch")] / tc,
            100 * agg[(b, "r2")] / agg[(b, "ch")], 100 * agg[(b, "tg")] / agg[(b, "ch")]))
    with open(out_path, "a", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    print("appended to", out_path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["collect", "buckets", "extra"])
    ap.add_argument("--modes", default="clean")
    ap.add_argument("--n", type=int, default=20000)
    ap.add_argument("--no_tagger", action="store_true")
    args = ap.parse_args()
    if args.step == "collect":
        cand, wv, tg = load_models(not args.no_tagger)
        for mode in args.modes.split(","):
            lines = collect(mode, cand, wv, tg, args.n)
            check(mode, lines)
    elif args.step == "buckets":
        buckets()
    else:
        extra()


if __name__ == "__main__":
    main()
