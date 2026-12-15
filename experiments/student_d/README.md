# Student D: experiments and superseded code

The final system is `src/d_combo.py --config v3` (= d_combo_v3). Everything below is kept for the record and for
the report, but is NOT needed to run d_combo_v3. Result CSVs (`results/dev_preds_*.csv`, rows in
`results/experiments.csv`) are all kept.

| What | Where | Status |
|---|---|---|
| v3 settings tuning (5k lines outside the 20k sample) | `experiments/student_d/tune_d_combo_v3.py` | how lam_lm 0.6 / beta 1.0 / lam_tag 1.5 were chosen |
| R1 char n-gram k-NN, top-1 (`ngram_knn`, `ngram_knn_join-el-b-l-w`) | `src/ngram_knn.py` | superseded as a model; its `load_or_build` is still used by d_combo |
| R2 word2vec reranker (`w2v_rerank`, `w2v_rerank_join-el-b-l-w`) | `src/w2v_rerank.py` | superseded as a model; still makes the word2vec model + Arabic corpus |
| tagger v1 (`word_tagger_50k`) | `src/word_tagger.py --learn_prior_weight --loo --no_join_article` | superseded |
| tagger v2 (`word_tagger_50k_v2`, `word_tagger_all_v2`) | `src/word_tagger.py --join el,b,l,w` (no `--pair1`) | superseded by v3 |
| fastText word embeddings (#21, `word_tagger_50k_v2_ft`) | `src/word_tagger.py --make_fasttext` | no gain, not used |
| first d_combo (tagger v2) | `src/d_combo.py --config v2` | superseded by d_combo_v3 |
| tagger override (Fix A) | `src/d_combo.py --tag_margin 0.4` | tested, off (tag_margin 1.0) |
| rejected prefix joins f, k, fa, ma, mesh, ya, 3a | `src/d_candidates.py` JOIN_GROUPS | tested, not used |
| error analysis #30 (R2 + tagger v2) | `src/d_analysis.py` -> `results/error_analysis_student_d.md` | analysis only |

The earlier tuning runs (Fix A-D, 2026-12-14) were one-off scratch scripts; their settings and results are in
PROGRESS_PERSON_D.md (findings). Their first round used lines inside the 20k sample, so it was redone on
`d_combo.tuning_sample()` (see the honesty note there).
