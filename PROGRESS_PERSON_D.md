# Person D progress (handoff, updated 2026-12-09)

Project: Egyptian Arabizi (Franco) -> Arabic script transliteration. Ranking metric: CER (also WER, exact match).
I am Person / Student D. I am a beginner: explain simply, small steps, show results before moving on.
All my work is on branch `student-d` (made from master `f3c1553`).
Sources of truth, in order: README.md (WHO does what) -> PROGRESS_PERSON_A.md (HOW to run things) -> the task sheet.
I must finish BOTH the README's Student D work (R1-R3) AND the task-sheet Student D tasks.

## RULES (point future prompts here)
1. **NO external data**, including pretrained embeddings. All embeddings (fastText, word2vec) are trained
   only on our own data. Otherwise zero grade.
2. **Never edit other people's files**: split.py, metrics.py, clean.py, evaluate.py, preprocess.py,
   baseline_dict.py, make_submission.py, the original notebooks/kaggle_starter.ipynb, PROGRESS_PERSON_A.md,
   anyone's branch. Only create my own files (importing functions from them is fine).
   The ONE shared file I may touch is `results/experiments.csv`, by appending rows.
   If something shared needs a change: tell the user and stop.
3. Each model file exposes `predict(list_of_franco) -> list_of_arabic`.
4. Score only with `src/evaluate.py` on the fixed val sample
   (`val_clean.csv`, `.sample(n=20000, random_state=42)`). Never make a new split.
5. One row per real run in `results/experiments.csv`; dev predictions saved to
   `results/dev_preds_<model>.csv` (columns Franco, gold, pred). (evaluate.py does both.)
6. Never commit data CSVs, checkpoints, `*.pkl`, `*.pt`, or `models/`.
   (Note: .gitignore covers data/*.csv, models/, *.pt, *.pth but NOT *.pkl -> always save .pkl inside models/.)
7. `pd.read_csv(..., keep_default_na=False)`. Run every script from the repo root with the **Python 3.12 venv**
   (outside the repo):
   `C:\Users\Asma\Desktop\nlp\venv312\Scripts\python.exe -X utf8 src/<script>.py ...`
   Do NOT use `py` / Python 3.14 (gensim cannot install there) and do not change the 3.14 install.
   Arabic output goes to UTF-8 files, not the terminal.
8. Keep Arabizi digits (2,3,5,6,7,8,9) in the Franco input. Arabic-side digits are 0-9.
9. Libraries from requirements.txt only (pandas, numpy, torch, scikit-learn, gensim, gradio, rapidfuzz);
   ask before adding any.
10. Code runs locally (CPU, `--quick` / `--train_lines` flag for small tests) AND on Kaggle (GPU auto-detect).
11. Word-level models: only ~30% of lines have equal word counts, so train on those; every line must
    still get an output at predict time (fallback, never an empty answer).
12. **Never use data/test.csv or data/test_clean.csv** (reserved for the team's one-time final evaluation).
    Only train_clean.csv (training) and val_clean.csv / val.csv (scoring, via evaluate.py).
13. Commit small and often on `student-d`; push or open a PR only when the user says so.

## STATUS (checked against the repo + all remote branches on 2026-12-09)
No Student D code exists yet on any branch (master, Mazen, char-transformer, arabizinet-2026, exp-*).

| # | Task | Status | Notes |
|---|---|---|---|
| R1 | README: char n-gram model (TF-IDF char n-grams + nearest neighbour / classifier over candidate words) | 🟨 Partly done | code written 2026-12-09: src/d_candidates.py (shared candidate list) + src/ngram_knn.py. NOT run yet (waiting for data) |
| R2 | README: word2vec context reranker trained on our data | ⬜ To do | |
| R3 | README: Gradio demo | ⬜ To do | |
| 5 | Repo + Kaggle notebook template | ✅ Done (by Person A) | repo exists; notebooks/kaggle_starter.ipynb (commit 57ef36b, updated 2026-11-30). Nothing left for me. |
| 9 | Learn word-level tagging (BiLSTM, char-CNN, fastText) | ✅ Done 2026-12-09 | notes/student_d.md |
| 13 | v1 word-level model on 50k lines | ⬜ To do | |
| 17 | Full-data training, early stopping on dev CER | ⬜ To do | needs Kaggle GPU |
| 21 | fastText (trained by us on Franco) vs random embeddings | ⬜ To do | |
| 25 | Tuning (lr, size, dropout, label smoothing), log every try | ⬜ To do | |
| 30 | Error analysis of 50 wrong outputs | ⬜ To do | Person C has src/error_analysis.py on branch arabizinet-2026 (not on master yet) - reuse only if merged |
| 35 | Demo (Gradio): type Franco -> see Arabic | ⬜ To do | same as R3 |
| 39 | My report section | ⬜ To do | |
| 43 | Clean code + save final weights | ⬜ To do | |
| 47 | Practice explaining the whole project | ⬜ To do | for me, not for Claude |
| 48 | Merge all report sections + pipeline intro + final model choice | ⬜ To do | no report sections exist yet |
| 52 | Package deliverables (code, weights, demo, report) | ⬜ To do | |

## Setup check (2026-12-09)
- **Data: ✅ there 2026-12-09** (team Kaggle Dataset arabizi-clean-v1): train_clean, val_clean, val, test, test_clean.
- (old note) **Missing data (all of it):** data/ has only .gitkeep. Need `train_clean.csv`, `val_clean.csv`,
  `test_clean.csv` and `val.csv` (val.csv = raw set for evaluate.py's second score). Get them from the
  team's private Kaggle Dataset (Person A), or get dataset.csv and run split.py then clean.py (both deterministic).
- **Libraries: ✅ solved 2026-12-09.** On Python 3.14 gensim failed to install (no ready-made wheel; building it
  needs MS C++ Build Tools), so pip installed nothing. Fix: venv `C:\Users\Asma\Desktop\nlp\venv312`
  (Python 3.12.10) with `pip install -r requirements.txt`. All import: pandas 3.1.2, numpy 2.5.5,
  torch 2.15.0+cpu (no GPU locally), scikit-learn 1.9.1, gensim 4.4.0 (Word2Vec test ok), gradio 6.33.0,
  rapidfuzz 3.14.7 (metrics.py reports the fast engine).
- Numbers to know (val_clean 20k unless said): baseline_dict **CER 12.58%** (raw 13.58%);
  Person B char BiLSTM 50k **11.25%** (branch Mazen); Person C char Transformer full data **3.87%**
  (2k fast val, branch arabizinet-2026). My word-level model answers "is char-level better than word-level?".

## README is out of date vs PROGRESS_PERSON_A.md (not my file - just noting it)
- "Run locally" uses `cd src`, `train.csv` / `dev.csv`, and `baseline_dict.py --train ../data/train.csv
  --dev ../data/dev.csv`. Now: run from the repo root with `python -X utf8`, files are `train_clean.csv` /
  `val_clean.csv` (made by split.py then clean.py), and scoring is `src/evaluate.py`.
- Repo layout does not list clean.py, evaluate.py, make_submission.py, eda_noise.py, check_lines.py,
  measure_lines.py, peek_examples.py.
- Says split is "seed 42, split by unique sentence"; really it is by document ID (md5 % 8) into
  train/val/test (~75/12.5/12.5 % of docs). The task sheet's 94/3/3 + dev.csv/internal_test.csv is also outdated.
- Team rule 3/kaggle notebook say "score with metrics.py"; now the standard is evaluate.py (which uses
  metrics.py inside). The notebook's expected CER 0.1259 = old baseline run; evaluate.py gives 0.1258.
- Does not mention the baseline number, `keep_default_na=False`, the digits decision (0-9), or the
  copied-English rule (tip 3).
- Task sheet owners for #3 (split), #4 (evaluate.py), #5 (repo) differ from who actually did them (Person A).

## Next step (waiting for the user)
Step 1 result (2026-12-09, train 50k lines, 2,000 val lines, nothing logged):
| Run | clean CER | WER | EXACT | raw CER | words: seen / knn / rule |
|---|---|---|---|---|---|
| k-NN off (= baseline way) | 20.42% | 59.02% | 2.30% | 20.95% | 77.8 / 0 / 22.1 % |
| k-NN on (k=5, min_sim 0.5) | 20.30% | 58.13% | 2.25% | 20.79% | 77.8 / 14.9 / 7.2 % |
k-NN helps only a little: neighbours are near spellings but often with a different prefix/suffix
(`elmar7al` -> `المرحلة`, `belsha3er` -> `مشاعر`, `beekoon` -> `يكون`) -> the word is wrong, only partly closer.
Tests to run once the data is there (venv python, repo root):
1. `src/ngram_knn.py --train_lines 50000 --no_knn --quick 2000` and the same without --no_knn (small, fast)
2. `src/ngram_knn.py --no_knn` on all train, `--quick 20000` -> must equal the baseline (CER 0.1258)
3. `src/ngram_knn.py` real run -> logged by evaluate.py.
User is downloading the data (Kaggle Dataset arabizi-clean-v1) -> check the 4 files when they say "data is there".
Then, agreed order: shared candidate list (src/d_candidates.py) -> R1 + R2 -> tagger (task #13).
