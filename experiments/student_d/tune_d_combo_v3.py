"""
tune_d_combo_v3.py - Person D: how the d_combo_v3 settings were chosen (2026-12-15). EXPERIMENT, not the pipeline.

Tuning lines: d_combo.tuning_sample() = 5,000 val_clean lines that are NOT in evaluate.py's fixed 20k sample
(seed 2026), so the logged 20k scores stay unseen. Never test files.
  1. d_combo with config v2 (tagger v2, lam_lm 0.5, beta 1.0, lam_tag 1.0) - reproduces 5.866% CER
  2. same lines + candidates, tagger probabilities swapped to v3
  3. grid lam_lm 0.35/0.5/0.6 x beta 0.75/1.0 x lam_tag 0.5/0.75/1/1.5/2 -> best 5.774% (lam_lm 0.6, beta 1.0, lam_tag 1.5)
Writes nothing in the repo (prints only). ~3 min after loading; needs ~7 GB RAM.

Run from the repo root:  & $PY -X utf8 experiments/student_d/tune_d_combo_v3.py
"""
import itertools
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
import d_combo                                   # noqa: E402
from clean import clean_franco_input            # noqa: E402
from evaluate import needs_model                # noqa: E402
from metrics import score                       # noqa: E402
from word_tagger import load_tagger, tagger_probs   # noqa: E402

BETAS, LAM_LMS, LAM_TAGS = (0.75, 1.0), (0.35, 0.5, 0.6), (0.5, 0.75, 1.0, 1.5, 2.0)

franco, gold, _ = d_combo.tuning_sample()
rows = [(str(f), g, needs_model(str(f))) for f, g in zip(franco, gold)]
S = dict(d_combo.SETTINGS, **d_combo.CONFIGS["v2"][0])      # the first d_combo (tagger v2)
d_combo.load(S)
lines = d_combo.prepare([clean_franco_input(f) for f, g, m in rows if m], S)


def run(s, label):
    out = iter(d_combo.render(lines, d_combo.decide(lines, s)))
    r = score([next(out) if m else f for f, g, m in rows], gold)
    print("%-55s CER %.3f  WER %.2f  EXACT %.2f" % (label, 100 * r["CER"], 100 * r["WER"], 100 * r["EXACT"]), flush=True)
    return 100 * r["CER"]


base = run(S, "d_combo config v2 (tagger v2)  [5.866]")
# swap in the v3 tagger: same lines, same candidates, only the tagger probabilities change
model, vocabs, _ = load_tagger("models/word_tagger_all_v3.pt")
found = {w: (c, None, None) for L in lines for w, c in zip(L["toks"], L["cands"])}
t0 = time.time()
for L, p in zip(lines, tagger_probs((model, vocabs), d_combo._models["cand"], [L["toks"] for L in lines], found)):
    L["tg"] = p
print("v3 tagger probabilities done (%.0f s)" % (time.time() - t0), flush=True)
run(S, "same settings, tagger v3  [5.788]")
best = (99, None)
for beta, lam, mu in itertools.product(BETAS, LAM_LMS, LAM_TAGS):
    s = dict(S, lam_lm=lam, beta=beta, lam_tag=mu)
    c = run(s, "v3: lam_lm %.2f beta %.2f lam_tag %.2f" % (lam, beta, mu))
    if c < best[0]:
        best = (c, s)
print("BEST v3:", {k: best[1][k] for k in ("lam_lm", "beta", "lam_tag")}, "CER %.3f vs v2 %.3f" % (best[0], base))
