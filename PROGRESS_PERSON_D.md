# Person D progress (handoff, updated 2026-12-15)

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
| R1 | README: char n-gram model (TF-IDF char n-grams + nearest neighbour / classifier over candidate words) | ✅ Done 2026-12-10 | src/d_candidates.py + src/ngram_knn.py. With `--join el,b,l,w`: **clean CER 7.59%**, raw 8.94% (baseline 12.58% / 13.58%). k-NN settings not tuned yet (#25) |
| R2 | README: word2vec context reranker trained on our data | ✅ Done 2026-12-10 | src/w2v_rerank.py, word2vec on all our Arabic train text. With `--join el,b,l,w`: **clean CER 7.49%**, raw 8.84% (best until 2026-12-14; now beaten by d_combo, see below) |
| R3 | README: Gradio demo | ⬜ To do | |
| 5 | Repo + Kaggle notebook template | ✅ Done (by Person A) | repo exists; notebooks/kaggle_starter.ipynb (commit 57ef36b, updated 2026-11-30). Nothing left for me. |
| 9 | Learn word-level tagging (BiLSTM, char-CNN, fastText) | ✅ Done 2026-12-09 | notes/student_d.md |
| 13 | v1 word-level model on 50k lines | ✅ Done 2026-12-09 | src/word_tagger.py. v1 22.83%, **v2 18.25%** clean CER (joined el, fixed prior). Still worse than R1-50k-join 17.44% / R2-50k-join 17.22% (see findings). Code ready for full data (#17) |
| 17 | Full-data training, early stopping on dev CER | ✅ Done 2026-12-14 | Kaggle GPU run (notebooks/student_d_kaggle.ipynb), word_tagger_all_v2: clean CER 7.68%, raw 9.00%. **Best WER/EXACT of all my models** (clean WER 20.05%, EXACT 17.57%) but CER 0.19 points worse than R2 (see findings) |
| 21 | fastText (trained by us on Franco) vs random embeddings | ✅ Done 2026-12-10 | 50k, same tagger: random 18.25% vs fastText 18.61% clean CER -> no gain (see findings) |
| 25 | Tuning (lr, size, dropout, label smoothing), log every try | 🟨 Partly done 2026-12-14 | combined system tuned (LM lam/beta, w2v, tagger weight, k-NN min_sim, joins, pair1) on 5k val_clean lines outside the 20k sample; all tries in findings. Tagger training settings (lr, size, dropout) not tuned (needs Kaggle) |
| new | Combined system d_combo (new table + trigram LM Viterbi + w2v + tagger) | ✅ Done 2026-12-14 | clean CER 5.96%, raw 7.43% (R2 was 7.49% / 8.84%); beaten by d_combo_v3 |
| new | Tagger v3 (Kaggle, d_combo table + off-by-one lines) + d_combo_v3 | ✅ Done 2026-12-15 | tagger v3 alone 6.33% / 7.79%; **d_combo_v3 clean CER 5.87%, raw 7.35% = my best model** (src/d_combo.py defaults) |
| 30 | Error analysis of 50 wrong outputs | 🟨 Diagnosis done 2026-12-14 | src/d_analysis.py -> results/error_analysis_student_d.md: char errors of R2 + tagger split into buckets (see findings) |
| 35 | Demo (Gradio): type Franco -> see Arabic | ⬜ To do | same as R3 |
| 39 | My report section | ⬜ To do | |
| 43 | Clean code + save final weights | ✅ Done 2026-12-15 | code cleanup (no behaviour change, verified: identical predictions) + notes/student_d_weights.md (artifacts, reproduce, inference, versions); see findings |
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

## Findings for the report

### R1 small test (2026-12-09): does TF-IDF char n-gram k-NN help for unseen words?
Setup: candidate table from the first 50k train lines (13,999 = 28.0% have equal word counts, 71,515 Franco
words); k-NN index = 20,808 known words seen >= 2 times, char_wb 2-4-grams; k=5, min_sim 0.5.
Scored with evaluate.py on the first 2,000 lines of the fixed 20k val sample (quick test, not logged).

| Run | clean CER | WER | EXACT | raw CER | raw WER | words: seen / knn / rule / copy |
|---|---|---|---|---|---|---|
| k-NN off (unseen -> letter rules = baseline way) | 20.42% | 59.02% | 2.30% | 20.95% | 58.52% | 77.8 / 0 / 22.1 / 0.2 % |
| k-NN on | **20.30%** | **58.13%** | 2.25% | **20.79%** | **57.71%** | 77.8 / 14.9 / 7.2 / 0.2 % |

k-NN answered 15% of all words, but CER improved only 0.12 points (WER 0.9 points).

**Good matches** (same word, only a spelling variant) - this is what k-NN is for:
- `llmostashfa` -> `المستشفى` (neighbours elmostashfa 0.85, mostashfa 0.81)
- `tabe3'eya` -> `طبيعية` (tabe3eya 0.53: `3'` vs `3` spelling)
- `kawkbna` -> `كوكبنا` (kawkabna 0.60: missing vowel)
- `jzyra` -> `جزيرة`, `warra2` -> `ورق` (wara2 0.62: doubled letter), `beta3't'hom` -> `بتاعهم`,
  `byesh3'al` -> `بتشتغل` (close: gold is probably بيشتغل)

**Bad matches, type 1: the stem is right but the prefix/suffix is lost or wrong.** The nearest known word
shares most n-grams but has a different beginning or ending, and k-NN copies that word's Arabic as a whole:
- `elmar7al` -> `المرحلة` (neighbour elmar7ala: an extra ة at the end)
- `belsha3er` -> `مشاعر` (neighbour masha3er: the "bel" = بال prefix is lost)
- `beekoon` -> `يكون` (neighbours tekoon / betekoon: should be بيكون)
- `beta5od` -> `ياخد` (neighbour ya5od: should be بتاخد)
- `zorofhom` -> `أشوفهم` (neighbour ashofhom shares the "-hom" ending; gold ظروفهم)
- `el-sayeed` -> `السائل` 0.20 (nearest is el-sayed 0.69, but its votes are split between السيدة 0.19 and
  السيد 0.17, so el-sayel's single answer السائل wins by a hair)
Why: char n-grams treat every piece equally, so a long shared ending/beginning (el-, b-, -at, -hom)
can count more than the stem. Arabic forms the word by gluing on prefixes/suffixes, so one wrong affix
= a wrong word (bad for WER, only small CER damage).

**Bad matches, type 2: a different word that only looks similar.**
- `5me` -> `خميرة` (5meera), `napoli` -> `أنابوليس` (anapolis), `emtelak` -> `استهلاك` (estelak),
  `moder` -> `موديل` (model), `el3bar` -> `لعبة` (l3ba), `wn7a2el` -> `ونحافظ` (wn7afez)
- Short words are the worst: a few shared n-grams already give a high similarity.

**No neighbour >= 0.5 -> letter rules (7% of words)**, mostly rare or long words, e.g.
`ra9m` -> `راصم`, `m6areda` -> `مطاردا`, `el-aytman` -> `ل-ايتمان`, `lltdwyr` -> `للتدوير` (good),
`mabytdmdsh` -> `مابيتدمدش`. The rules do not know that `el-` = `ال` (they write `ل-`).

### R1 step 2 (2026-12-09): k-NN off on ALL train = sanity check against the baseline
Candidate table from all 3,912,417 train lines (1,114,875 = 28.5% aligned), 1,713,361 Franco words, 281 s,
models/d_candidates.pkl = 96 MB. Full fixed 20k samples, quick mode (not logged).

| Run | clean CER | WER | EXACT | raw CER | raw WER | raw EXACT |
|---|---|---|---|---|---|---|
| baseline_dict (its own predict, same run) | 12.58% | 45.63% | 6.82% | 13.58% | 45.76% | 6.78% |
| R1 with k-NN off | **12.55%** | **45.60%** | **6.87%** | **13.54%** | **45.73%** | **6.82%** |

- The table is correct: same 1,713,361 words as the baseline's dictionary, and the top-1 answer is
  identical for **all** of them (0 differences).
- Lines that differ from the baseline: 243 of 20k (clean), 267 (raw). **Every one** contains an unseen token
  with digits and no Latin letter, which I copy and the baseline sends through letter rules:
  `504-835-3116` -> baseline `خ04-قعخ-ع11ط`, mine `504-835-3116` (gold has the number);
  `387-398` -> `عقح-عصق` vs `387-398`; `106°` -> `10ط°` vs `106°`.
  This "copy numbers" rule alone gives -0.03 CER points (clean), -0.04 (raw).
- With all train data only 5.0% of val words are unseen (clean; raw 5.3%) -> that is all R1's k-NN can change.

### R1 step 3 (2026-12-09): the REAL run, logged (default settings, not tuned)
`src/ngram_knn.py` = all train, k-NN index 673,423 known words (seen >= 2), 224,776 char 2-4-grams, k=5, min_sim 0.5.
Scored by evaluate.py on the fixed 20k samples. Rows in experiments.csv; results/dev_preds_ngram_knn.csv (+ _raw).

| Model | clean CER | clean WER | clean EXACT | raw CER | raw WER | raw EXACT |
|---|---|---|---|---|---|---|
| baseline_dict | 12.58% | 45.63% | 6.82% | 13.58% | 45.76% | 6.78% |
| R1 k-NN off (step 2, not logged) | 12.55% | 45.60% | 6.87% | 13.54% | 45.73% | 6.82% |
| **R1 ngram_knn** | **12.22%** | **45.14%** | **6.97%** | **13.25%** | **45.30%** | **6.91%** |

- R1 beats the baseline by 0.36 CER points (clean) / 0.33 (raw); about 0.03 of that is the number copying.
- Where the words came from (clean): seen 94.93%, k-NN 4.69%, letter rules 0.34%, copied 0.04%.
  So k-NN now answers 93% of the unseen words (letter rules dropped from 5.03% to 0.34% of words).
- Gain is small because only ~5% of words are unseen, and many k-NN answers have a wrong prefix/suffix (see above).
- **Slow:** the k-NN search took ~400 s per 20k lines (brute-force cosine over 673k words), the rest takes seconds.
  Matters for the demo and for R2 test runs. Possible fixes later: smaller index (min count 3+), a saved
  cache of k-NN answers.

### R2 small test (2026-12-09): word2vec context reranker (src/w2v_rerank.py)
score(candidate) = log P(candidate | franco word) + λ · cosine(candidate, context); context = mean word2vec
vector of the top candidates of 2 words left + 2 right. word2vec (gensim CBOW, 100 dims, window 5,
min_count 5, 5 epochs) trained on the Arabic column of the first 50k train lines (1.44M tokens, 26,067 words,
8 s). Candidates = the 50k R1 table. 2,000 val lines, quick test (not logged).

| Run | clean CER | WER | EXACT | raw CER | words changed vs R1 |
|---|---|---|---|---|---|
| R1 (50k, step 1) | 20.30% | 58.13% | 2.25% | 20.79% | - |
| R2 λ = 0 (check: must equal R1) | 20.30% | 58.13% | 2.25% | 20.79% | 0 ✅ |
| R2 λ = 1 | **20.09%** | **58.00%** | **2.30%** | **20.57%** | 2.68% of words |

74.7% of words have more than one candidate and some context; λ = 1 changes the choice for 2.7% of words
and CER drops 0.21 points. λ = 1 is a first guess, not tuned (#25).

### R2 full run (2026-12-09): logged, λ = 1, ctx = 2 (not tuned)
word2vec (CBOW, 100 dims, window 5, min_count 5, 5 epochs) on the Arabic column of ALL 3,912,417 train lines
= 112,826,925 tokens -> 298,481 words. Times: tokenising 151 s, word2vec 511 s, scoring ~420 s per 20k lines
(almost all of it is R1's k-NN search). Rows in experiments.csv; results/dev_preds_w2v_rerank.csv (+ _raw).

| Model | clean CER | clean WER | clean EXACT | raw CER | raw WER | raw EXACT |
|---|---|---|---|---|---|---|
| baseline_dict | 12.58% | 45.63% | 6.82% | 13.58% | 45.76% | 6.78% |
| R1 ngram_knn | 12.22% | 45.14% | 6.97% | 13.25% | 45.30% | 6.91% |
| **R2 w2v_rerank (λ = 1)** | **12.19%** | **44.93%** | **7.11%** | **13.22%** | **45.09%** | **7.01%** |

- R2 vs R1: CER only -0.03 points, but WER -0.21 points and EXACT +0.14 points (clean; same on raw).
  94.1% of words have >1 candidate + context, R2 changes 1.73% of words.
- Why CER barely moves (checked on the clean dev preds): R2 makes 3,547 lines better but 2,977 lines worse
  -> gains and losses almost cancel. Of 10,787 swapped words, only 29% differ by 1 character from R1's word
  (24% by 2, 15% by 3), so many swaps are a different word. Most common swaps: `إلى` -> `لـ` (425),
  `ل` -> `لـ` (268), `بعد` -> `بعض` (236), `لـ` -> `للـ` (139), `عام` -> `عم` (59), `ف` -> `في` (51).
  Context vectors pull towards very frequent short function words (لـ, في) even when the count prior was right.
  Next (#25): smaller λ, or rerank only when the top candidate's probability is below a threshold.
- Small test (50k lines) gave -0.21 CER points: with little data the counts are weak, so context helps more.
  With all data the counts already pick well.
- To try in #25: λ (0.5, 2, 3), ctx (1, 3), skip-gram instead of CBOW.

### Task #13 (2026-12-09): word-level BiLSTM tagger v1, 50k lines (src/word_tagger.py), logged
Design (notes/student_d.md): char-CNN (widths 2/3/4 x 64) + random word embedding (100) -> BiLSTM 256 ->
score only each word's candidates (R1 list): h·e(a) + b(a) + w_prior·log prior(a); leave-one-out prior in
training; single-candidate words skip the model. 8.2M parameters. Train: first 50k train lines -> 13,999 aligned
sentences, 246,068 words; 60.8% of words have >1 candidate, gold among them for 95.1%.
5 epochs, best epoch picked by CER on the first 2,000 lines of the fixed val sample.

| Model (trained on) | clean CER | clean WER | clean EXACT | raw CER | raw WER | raw EXACT |
|---|---|---|---|---|---|---|
| baseline_dict (all train) | 12.58% | 45.63% | 6.82% | 13.58% | 45.76% | 6.78% |
| R1 ngram_knn (all train) | 12.22% | 45.14% | 6.97% | 13.25% | 45.30% | 6.91% |
| R2 w2v_rerank (all train) | 12.19% | 44.93% | 7.11% | 13.22% | 45.09% | 7.01% |
| R1 (50k, test run, not logged) | 20.57% | 58.43% | 2.48% | 21.05% | 57.79% | 3.19% |
| R2 (50k, test run, not logged) | **20.32%** | 58.21% | 2.55% | **20.83%** | 57.59% | 3.24% |
| **word_tagger_50k v1 (logged)** | 22.83% | **56.23%** | 2.50% | 23.15% | **55.67%** | 3.18% |

Fair comparison = the three 50k rows (same 20k lines, same candidate table). The tagger has the best WER but
the worst CER.

Epochs (dev = 2,000 lines): CER 22.57 -> 26.29 -> 26.00 -> 28.78 -> 29.26%; train loss 0.36 -> 0.18;
prior weight 0.92 -> 0.62. Best = epoch 1. The model fits the training labels better and better and gets
WORSE on dev -> it is learning something wrong.

What it learns wrong (compared word by word with R1-50k on the 20k clean lines):
- It changes 12.6% of words vs R1's top candidate (R2 changes 2.7%). Lines: tagger better 2,900, worse 10,821.
- Most common swap by far: `الـ` -> `في` **2,416 times** (e.g. `ممكن تتبرع لصندوق الـ موجة` -> `... في موجة`).
  Next: `ب` -> `باسم` 150, `المدني` -> `و` 114, `رعايتك` -> `بدناء` 97. These are not spelling choices,
  they are wrong words that sit next to the right one.
- Why: "same word count" does NOT mean "word i matches word i". `el` is usually glued to the next word in
  Arabic (`el gam3a` -> `الجامعة`), so a line with a separate `el` only has equal counts when something else
  is off by one -> `el` is paired with the NEIGHBOUR word (often `في`). The count prior averages this noise
  away; the BiLSTM sees the context and learns the shifted pattern. Leave-one-out makes it worse: it teaches
  the model to trust the prior less (prior weight 1.0 -> 0.62).
- Why WER is still better: not fully understood yet (on lines where word counts match the gold, the tagger
  fixes 480 R1 words and breaks 588). To check in #30.

Timings (my CPU, 15 threads): preparing data 6 s; 72-75 s per epoch; dev 2,000 lines 16-22 s per epoch;
training total 466 s; final scoring 192 s (clean) + 181 s (raw), of which k-NN lookup 35 s / 29 s.
k-NN answers are saved per unique word in models/knn_cache_<N>.pkl and reused: after epoch 1 the dev lookup
takes 0 s, and predict() loads the saved answers (the full-data table needs the slow k-NN only once per word).

Fixes to try (not done; #17/#25): train only on pairs that look aligned (e.g. drop pairs whose Franco word
and Arabic word have a very low candidate prior / very different length); keep the prior weight fixed at 1 and
no leave-one-out; only let the model change a word when the top prior is below a threshold; fewer epochs /
more dropout.

### Fix 1 (2026-12-09): glue the Franco article to the next word (`join_article`)
Option in src/d_candidates.py (`el`/`al`/`il`/`el-`/`al-`/`il-` + next word with a Latin letter -> one token,
`el gam3a` -> `elgam3a`). Stored in the candidate table -> predict() tokenises the same way (R1, R2, tagger
all call `table.franco_tokens()`). Flags: `--join_article` (R1/R2), default ON in word_tagger (`--no_join_article`).

First 50k train lines: lines with equal word counts 13,999 (28.0%) -> **18,294 (36.6%)** = +31% training pairs.
Separate article tokens were 5.94% of all Franco tokens; the Arabic side has only 260 separate ال/الـ tokens.

| R1, 50k lines, 20k val (test runs) | clean CER | clean WER | clean EXACT | raw CER | separate `الـ` in output |
|---|---|---|---|---|---|
| not joined | 20.57% | 58.43% | 2.48% | 21.05% | 43,168 |
| **joined** | **17.44%** | **46.47%** | **3.53%** | **18.10%** | 122 (gold: 119) |

-3.1 CER points and -12 WER points: the biggest single gain so far. The baseline (and our full R1/R2)
still write `الـ مساعدة` for `el mosa3da` (Person A listed it as the main baseline error).
**Worth rebuilding the full table for R1/R2: yes.** Cost: full table ~5 min, R1 scoring ~15 min (k-NN),
R2 reuses models/w2v_arabic_all.model (the Arabic side does not change) -> ~15 min more. Not done yet (waiting for the user).

### Fix 2 (2026-12-09): glue the OTHER separate one-letter prefixes too (`--join`)
`--join` takes prefix groups (src/d_candidates.py JOIN_GROUPS): el = el/al/il (+ "-" forms), b = b/bel,
l = l/le/lel, w = w/we, f = f/fe/fel. Glued from the END of the line so prefixes chain
(`w el gam3a` -> `welgam3a` = والجامعة). Stored in the table (meta "join"), so predict() always matches.
(The el-only table was rebuilt with this right-to-left joining: 18,296 aligned lines instead of 18,294.)

R1 test runs, first 50k train lines, clean 20k val (not logged):

| Join | equal word count lines | clean CER | clean WER | clean EXACT | vs el only |
|---|---|---|---|---|---|
| none | 13,999 (28.0%) | 20.57% | 58.43% | 2.48% | |
| el | 18,296 (36.6%) | 17.44% | 46.46% | 3.54% | - |
| el + b | 18,678 (37.4%) | 17.21% | 45.99% | 3.60% | -0.23 ✅ |
| el + l | 19,886 (39.8%) | 16.84% | 44.63% | 3.72% | -0.60 ✅ |
| el + w | 29,245 (58.5%) | 14.58% | 36.08% | 4.98% | **-2.86** ✅ |
| el + f | 16,804 (33.6%) | 22.29% | 51.15% | 2.91% | **+4.85** ❌ |
| el + l + w | 32,597 (65.2%) | 13.87% | 34.07% | 5.39% | |
| el + b + w | 30,328 (60.7%) | 14.37% | 35.55% | 5.15% | |
| **el + b + l + w** | **33,969 (67.9%)** | **13.59%** | **33.50%** | **5.51%** | **-3.85** |

- `w` (و "and") is by far the biggest: Arabic always glues و to the next word (`وده`, `ويا ريت`), so a
  separate `w` broke the word counts of more than 1 in 5 lines.
- `f`/`fe`/`fel` makes it much WORSE: in Arabic `في` ("in") is its own word, so `fel bet` = `في البيت`
  (2 words) already lined up; gluing makes the counts differ. -> not used.
- All of b, l, w still help together (dropping b or l from el+b+l+w costs 0.28-0.78 points). -> best set = **el,b,l,w**.
- Total from joining: 20.57% -> 13.59% CER (-7.0 points), WER 58.4% -> 33.5% on 50k lines.

### Full data with the best join set el,b,l,w (2026-12-10), R1 + R2 logged
Full table models/d_candidates_join-el-b-l-w.pkl: all 3,912,417 train lines, **2,664,631 aligned (68.1%)**
(was 1,114,875 = 28.5% without joining), 3,335,750 Franco words (188 MB). k-NN index 1,418,168 known words.
R2 reuses models/w2v_arabic_all.model (the Arabic side does not change with joining).

| Model (all train data) | clean CER | clean WER | clean EXACT | raw CER | raw WER | raw EXACT |
|---|---|---|---|---|---|---|
| baseline_dict (Person A) | 12.58% | 45.63% | 6.82% | 13.58% | 45.76% | 6.78% |
| R1 ngram_knn (no join) | 12.22% | 45.14% | 6.97% | 13.25% | 45.30% | 6.91% |
| R2 w2v_rerank (no join) | 12.19% | 44.93% | 7.11% | 13.22% | 45.09% | 7.01% |
| R1 ngram_knn_join-el-b-l-w | 7.59% | 21.12% | 14.46% | 8.94% | 22.72% | 13.34% |
| **R2 w2v_rerank_join-el-b-l-w** | **7.49%** | **20.93%** | **14.97%** | **8.84%** | **22.54%** | **13.67%** |

- Joining alone takes R1 from 12.22% to 7.59% CER (-4.6 points) and WER from 45.1% to 21.1%:
  the separate prefixes were the biggest error of every word-level model so far (incl. the baseline).
- R2 still adds a little on top (-0.10 CER, -0.19 WER, +0.5 EXACT); it changes 1.43% of the words.
- Where R1's words come from (clean): seen 95.69%, k-NN 4.05%, letter rules 0.22%, copied 0.04%.
- For comparison (other people's branches, not merged): Person B char BiLSTM 50k 11.25%, Person C char
  Transformer full data 3.87% (2k fast val). Char-level is still clearly better than my word-level models.
- Timings: k-NN is slower with the bigger index: ~1,250 s (clean) + ~1,150 s (raw) for R1. R2 loaded the
  52,609 saved k-NN answers from models/knn_cache_join-el-b-l-w.pkl -> 45 s + 42 s.
- Note: the first run (2026-12-09) had only been PAUSED by the laptop sleeping (clean scoring shows 73,817 s);
  it finished when the laptop came back, at the same time as the restarted run. Both gave identical numbers;
  the 4 duplicate experiments.csv rows were removed (dev_preds re-scored: identical to the logged numbers).

### Tagger v2 (2026-12-09), 50k lines, logged as word_tagger_50k_v2
Changes vs v1: joined articles; prior weight fixed at 1.0; no leave-one-out (both are flags now, default off);
training batches built on the fly from the CSV (--buffer sentences in memory); Arabic output vocab capped
(--max_out 200,000; 50k has only 43,051 so no effect here); early stopping (--patience 2).
Training: 18,294 sentences, 317,106 words, 64.0% with >1 candidate (gold among them 95.3%); 9.4M parameters.
Epochs (dev 2,000 lines): CER 17.96 -> 19.17 -> 20.90% (early stop), changed vs R1 top-1 5.3 -> 8.5 -> 11.9%.
Timings: 102-104 s per epoch, dev 15-21 s, training total 368 s; final scoring 194 s + 181 s (k-NN lookup 43 s / 36 s).

| Model, all trained on the first 50k lines, 20k val | clean CER | clean WER | clean EXACT | raw CER | raw WER | raw EXACT |
|---|---|---|---|---|---|---|
| R1 not joined (test) | 20.57% | 58.43% | 2.48% | 21.05% | 57.79% | 3.19% |
| R2 not joined (test) | 20.32% | 58.21% | 2.55% | 20.83% | 57.59% | 3.24% |
| tagger v1 (logged) | 22.83% | 56.23% | 2.50% | 23.15% | 55.67% | 3.18% |
| R1 joined (test) | 17.44% | 46.47% | 3.53% | 18.10% | 46.47% | 4.06% |
| **R2 joined (test)** | **17.22%** | **46.14%** | **3.62%** | **17.89%** | **46.17%** | **4.20%** |
| **tagger v2 (logged)** | 18.25% | 47.07% | 3.54% | 18.90% | 47.06% | 4.11% |

- v2 is 4.6 CER points better than v1, but still 0.8 worse than R1 with the same (joined) candidates.
- Same pattern as v1, smaller: dev CER is best after epoch 1 and gets worse while the model changes more words.
  vs R1-50k-join: lines better 3,903 / worse 7,252; words (where counts match gold) fixed 599 / broken 668.
- Most common swaps now: `ب` -> `بـ` 871, `بعد` -> `بعض` 512, `لـ` -> `إلى` 435, `لـ` -> `ل` 278,
  `للقصة` -> `في` 139, `انت` -> `إنت` 138. -> the same kind of alignment noise from OTHER separate one-letter
  prefixes (`b`, `l`/`le`, probably `w`/`fe`), plus spelling choices.
- Ideas for #25: also join `b`/`l`/`le`/`w`/`fe` + next word (measure first, like `el`); train on more data (#17:
  the prior gets better too, so the model must beat a stronger R1); 1 epoch / lower lr; only let the model
  change a word when the top prior is below a threshold.

### Task #21 (2026-12-10): fastText (trained by us) vs random word embeddings
Same tagger v2, same first 50k train lines, join `el`, seed 42, all settings equal; ONLY the starting values of
the 100-dim Franco word embeddings differ. fastText = gensim FastText trained by us on the Franco column of the
same 50k train lines (88,595 words, 5 epochs, 43 s) -> rule 1 OK (no outside data).
(Small difference: the `el` table was rebuilt on 2026-12-09 with right-to-left joining, so the fastText run has
18,296 training sentences, the random run 18,294.)

| Tagger, 50k, join el | clean CER | clean WER | clean EXACT | raw CER | raw WER | raw EXACT | best epoch | train time |
|---|---|---|---|---|---|---|---|---|
| random word emb (word_tagger_50k_v2) | **18.25%** | **47.07%** | 3.54% | **18.90%** | **47.06%** | 4.11% | 1 | 368 s |
| fastText word emb (word_tagger_50k_v2_ft) | 18.61% | 47.29% | 3.60% | 19.22% | 47.23% | 4.15% | 1 | 540 s (+43 s fastText) |

- fastText does NOT help here (+0.36 CER points; EXACT +0.06). Both stop after epoch 1 and then get worse
  (fastText dev CER 18.37 -> 19.45 -> 21.03%), same pattern as before.
- Simple explanation: fastText gives similar spellings similar vectors (`3ayza`, `3ayzaa`, `aayza`) because it
  builds each word from its letter pieces. But the tagger already HAS a char-CNN that reads the letters, and the
  candidate list + prior already decide most words. So the extra spelling knowledge is mostly already there.
  The tagger's real problem is the noisy word pairs (alignment), not how words are represented.
- One run each: 0.36 points could partly be chance (different random start). To be sure: repeat with 2-3 seeds (#25).
- For the report: this is the required "word embeddings" feature representation, compared with random
  trainable embeddings; char-CNN = the "char-to-word" representation; TF-IDF char n-grams = R1.

### Task #17 preparation (2026-12-10): full-data tagger on Kaggle
Measured on the full joined table (el,b,l,w): 2,664,631 training sentences, 65,804,981 words (24.7 per
sentence), 90.6% of words have >1 candidate; 747,163 Arabic candidate words (cap 200,000).
- Franco word vocab: min count 2 -> 1,428,123 words = 143M embedding parameters (170M total) -> too big.
  `--word_min_count 20` -> 188,526 words, still covering 88.2% of training words (19M params; ~50M total).
- Speed: data preparation alone (read CSV, tokenise, encode, collate) = ~9,300 words/s on my CPU -> ~2 h per
  epoch for 65.8M words, even with a GPU (the GPU part is fast). Kaggle CPUs are probably a bit slower.
- RAM measured: table 1.6 GB, + vocabularies 1.9 GB, + k-NN index 2.9 GB; batches are built on the fly
  -> expect ~5-8 GB on Kaggle (~30 GB available). GPU memory: ~50M params + Adam -> < 2 GB.
- Notebook notebooks/student_d_kaggle.ipynb: BRANCH student-d, pip rapidfuzz + gensim, JOIN el,b,l,w,
  2 epochs, patience 1, batch 128, word_min_count 20, name word_tagger_all_v2; evaluate.py runs inside
  word_tagger.py (clean + raw); outputs copied to /kaggle/working/student_d_out/
  (checkpoint, dev_preds, new_experiments_rows.csv, train log, k-NN answers). Exact command smoke-tested locally.
- Expected run time: ~5-6 h with the optional dataset `student-d-models` (my local
  models/d_candidates_join-el-b-l-w.pkl 188 MB + models/knn_cache_join-el-b-l-w.pkl), ~6-7 h without
  (table ~10 min + first k-NN search ~40 min on Kaggle CPU).

### Task #17 result (2026-12-14): full-data tagger on Kaggle, logged as word_tagger_all_v2
Kaggle GPU run of notebooks/student_d_kaggle.ipynb (join el,b,l,w, 2 epochs, patience 1, batch 128,
word_min_count 20). The optional `student-d-models` dataset was NOT used: the table was rebuilt on Kaggle
(same 2,664,631 aligned lines as locally) and the k-NN search started from 0 saved answers.
- Model: 45,919,555 parameters; vocab 188,528 Franco words (>= 20 times), 200,000 Arabic output words (of 747,163).
- Training data: 2,664,631 sentences, 65,804,981 words; 90.6% have >1 candidate, gold among them 97.7%.
- Epochs (dev 2,000 lines): epoch 1 CER 7.33% / WER 19.08% (changed vs R1 top-1 5.9%);
  epoch 2 CER 7.51% / WER 19.16% (7.1%) -> early stop, best = epoch 1 (again).
- Times: 4,509 + 4,497 s per epoch (~1 h 15 min each), training total 9,511 s; scoring 1,093 s (clean) +
  1,134 s (raw), of which the k-NN lookup is ~1,050 s each time. Total ~3.5 h.
- Brought into the repo: rows appended to results/experiments.csv; results/dev_preds_word_tagger_all_v2.csv
  (+ _raw); models/word_tagger_all_v2.pt (191 MB, not in git) + models/train_word_tagger_all_v2.log.
  Re-scored both dev_preds files with src/metrics.py: identical to the logged numbers, same 20k lines in the
  same order as R2's dev_preds, 0 empty answers.

| Model (all train data, join el,b,l,w unless said) | clean CER | clean WER | clean EXACT | raw CER | raw WER | raw EXACT |
|---|---|---|---|---|---|---|
| baseline_dict (Person A, no join) | 12.58% | 45.63% | 6.82% | 13.58% | 45.76% | 6.78% |
| R1 ngram_knn_join-el-b-l-w | 7.59% | 21.12% | 14.46% | 8.94% | 22.72% | 13.34% |
| **R2 w2v_rerank_join-el-b-l-w** | **7.49%** | 20.93% | 14.97% | **8.84%** | 22.54% | 13.67% |
| tagger word_tagger_all_v2 | 7.68% | **20.05%** | **17.57%** | 9.00% | **21.67%** | **16.03%** |

- Tagger vs R2: CER **+0.19** points worse (raw +0.16), but WER **-0.88** better (raw -0.87) and EXACT
  **+2.60** better (raw +2.36). So the tagger gets more whole words and whole lines right, but when it is
  wrong it is wrong by more characters (it swaps to a different word, not a 1-letter spelling variant).
  -> for the ranking metric (CER) R2 is still my best model; the tagger is best on WER/EXACT.
- Full data helped the tagger a lot: 50k v2 (join el only) 18.25% -> 7.68% clean CER. With full data it beats R1
  on WER/EXACT but not on CER; on 50k it was worse than R1 on everything.
- The tagger changes 6.0% of the words vs R1's top-1 (R2 changes 1.4%).
- Overfitting pattern is the same as on 50k: best after epoch 1, epoch 2 is worse on dev.
- Ideas for #25/#30: combine R2 + tagger (e.g. take the tagger's word only when it is confident, or only when
  the change is small); measure how often the gold word is among the candidates on val (ceiling).

### Task #30 diagnosis (2026-12-14): where do R2's and the tagger's character errors come from?
src/d_analysis.py `collect` reruns R2 + the tagger (CPU) on the fixed 20k samples and saves every word's
candidates, source, R2 choice and tagger probabilities (models/d_words_clean.pkl / _raw.pkl, ~4 min each).
Check: the rebuilt predictions are identical to the logged dev_preds (0 lines differ, clean and raw, both models).
`buckets` + `extra` -> results/error_analysis_student_d.md (full tables with examples). Clean 20k:

| Bucket (share of all char errors) | R2 CER points | R2 share | tagger CER points | tagger share |
|---|---|---|---|---|
| (a) gold word not among the candidates (ceiling) | 0.61 | 8.2% | 0.63 | 8.2% |
| (b) gold among the candidates, wrong one chosen | 0.78 | 10.4% | 0.57 | 7.5% |
| (c) unseen Franco word (k-NN / rules / copied) | 0.87 | 11.6% | 0.90 | 11.7% |
| (d) line word count differs from gold | **4.99** | **66.6%** | **5.34** | **69.5%** |
| (e) spelling variant only (hamza, ة/ه, ى/ي, diacritics) | 0.13 | 1.8% | 0.13 | 1.7% |
| (f) punctuation / spacing | 0.11 | 1.5% | 0.11 | 1.5% |
| (g) line copied as-is | 0.00 | 0.0% | 0.00 | 0.0% |
| total | 7.49 | | 7.68 | |

- Ceiling: on lines whose word count matches gold, the gold word is among the candidates for **93.4%** of words.
- (d) is big because mismatched lines are LONG: 33% of lines but 48% of gold characters; R2 CER inside them
  10.3% vs 4.85% on matched lines. Split of (d) (R2, CER points): lines > 80 words 1.73 (not aligned),
  ordinary 1-1 word errors 1.44, 1-2 (one of our words = two gold words) 0.93, 2-1 (two of ours = one gold) 0.59.
  Most 1-2 cases look like loose translations (gold adds words), not fixable by a word model.
- **2-1 cases = prefixes we do not join yet:** `be` + word 774 (`be nseb` -> بنسبة), `wel` + word 761
  (`wel shoroot` -> والشروط; R2 even outputs `،` for `wel`), `ll` + word 164 (للحرب), `fa` 48 (فمحتاج), `k` 45 (كمسلم).
  The user's list (fe/fel, 3al/3a, ya, ma/mesh) appears much less: fe 55, ma 22, mesh 20, 3ala 26, ya not in the top 20.
- Tagger vs R2: the tagger is better on matched lines (4.53% vs 4.85%) but worse on mismatched ones (11.06% vs 10.33%),
  and by line length it is better below 40 tokens and worse above (80+ tokens: 10.67% vs 9.69%).
  Words where they differ (matched lines): tagger right 6,927, R2 right 2,654, both wrong 6,092.
  Tagger wins: بعد -> بعض 202, بعض -> بعد 148, ، -> , 90, عشان -> لأن 56; loses: إيه -> ايه 44, بعد -> بعض 27.
- Plan from this: (1) combine R2 + tagger (confidence + line length); (2) join be / wel / ll / k / fa (+ test the
  user's list); (3) n-gram LM + Viterbi for bucket (b); k-NN tuning for (c).

### Task 2 fixes (2026-12-14), each tested fast first (first 5k lines of the fixed clean sample, not logged)

**Fix A: combine R2 + tagger** (offline from models/d_words_clean.pkl, so every setting takes seconds).
Rule: use the tagger's word only if P_tagger(its word) - P_tagger(R2's word) > margin, and only on lines with
fewer than maxlen tokens. Tuned on lines 1-5,000; checked on lines 5,001-20,000 (not used for tuning).

| Setting | tune 5k CER | held-out 15k CER |
|---|---|---|
| R2 alone | 7.458% | 7.506% |
| tagger alone | 7.601% | 7.709% |
| margin 0.4, every line | 7.351% | 7.403% |
| margin 0.6, every line | 7.334% | 7.369% |
| margin 0.2, lines < 40 tokens | 7.339% | 7.393% |
| **margin 0.4, lines < 60 tokens** | **7.324%** | **7.339%** |

-> kept (margin 0.4, lines < 60): -0.13 / -0.17 CER points, same gain on the held-out part = not overfitted.

**Fix B: more prefix joins** (one at a time, R1, table from the first 50k train lines, 5k clean val lines, like Fix 2 before):

| Join | lines usable | CER | vs el,b,l,w |
|---|---|---|---|
| el,b,l,w (current) | 67.9% | 13.57% | |
| + be | 70.4% | 13.26% | **-0.31** ✅ |
| + wel (wel/wal) | 69.5% | 13.38% | **-0.19** ✅ |
| + ll (ll/lil) | 68.3% | 13.50% | -0.07 ✅ (small, but free) |
| + fa | 68.1% | 13.55% | -0.02 (noise) -> no |
| + k (k/kel) | 67.9% | 13.57% | 0.00 -> no |
| + 3a (3a/3al) | 66.1% | 13.81% | +0.24 ❌ |
| + ya | 63.2% | 14.00% | +0.43 ❌ |
| + ma | 64.4% | 14.03% | +0.46 ❌ |
| + mesh (mesh/msh/mish) | 61.4% | 14.33% | +0.76 ❌ |
| (+ f = f/fe/fel, measured 2026-12-09) | | | +4.85 ❌ |
| + be + wel | 72.1% | 13.07% | -0.50 |
| **+ be + wel + ll** | **72.4%** | **13.01%** | **-0.56** ✅ chosen |
| + be + wel + ll + fa | 72.6% | 13.00% | -0.57 |

ma / mesh / ya / 3a / fe hurt: Arabic writes ما, مش, يا, على, في as separate words, so gluing breaks lines that were aligned.

**Fix C: smarter pairing (`--pair1`, d_candidates.pair_off_by_one).** Lines whose word counts differ by ONE: try every
place where 2 Franco words = 1 Arabic word (or 1 = 2), score how well the letters line up (baseline letter rules
-> Arabic letters, edit similarity after removing hamza / ة / ى differences), keep the best place, and use the line
only if the mean similarity >= 0.7 (aligned lines have >= 0.72 for 90% of lines). The 2-1 pair itself is skipped
(at predict time those are 2 tokens); the 1-2 pair becomes a two-word candidate (`el7amdellah` -> `الحمد لله`).
50k test (join el,b,l,w,be,wel,ll): +7,862 lines (15.7%) used; CER **13.01% -> 12.38% (-0.63)**.
Threshold: 0.6 -> 12.37% (8,632 lines), 0.7 -> 12.38%, 0.8 -> 12.67% (3,882 lines) -> kept 0.7 (fewer noisy pairs).
Final table = join el,b,l,w,be,wel,ll + pair1, built ONCE on all train (models/d_candidates_join-el-b-l-w-be-wel-ll_p1.pkl).

**Which lines were used for tuning (honesty note, 2026-12-14).** Everything above (Fix A, B, C and the first LM
grid) was tuned on the FIRST 5,000 lines of evaluate.py's fixed 20k clean sample, so those lines are also inside
the logged 20k score. From here on (user's request) ALL tuning uses a separate set:
`d_combo.tuning_sample()` = 5,000 rows of data/val_clean.csv that are NOT in the fixed 20k sample
(`df.drop(fixed_20k_index).sample(n=5000, random_state=2026)`; pandas row index min 158, max 562,103, first
158, 233, 400, 900, 943; 4,983 of them go to the model, 17 are copied as already-Arabic). Never test files.
Re-check of the earlier choices on these new lines (R1, 50k tables, like Fix B/C):

| Join (R1, 50k table) | CER on new tuning lines | vs el,b,l,w |
|---|---|---|
| el,b,l,w | 13.405% | |
| + be | 13.077% | -0.33 |
| + wel | 13.223% | -0.18 |
| + ll | 13.358% | -0.05 |
| + fa | 13.382% | -0.02 (noise) |
| + be + wel | 12.895% | -0.51 |
| **+ be + wel + ll** | **12.853%** | **-0.55** (chosen, unchanged) |
| + be + wel + ll + fa | 12.835% | -0.57 |
| + be + wel + ll, pair1 min sim 0.6 | 12.202% | |
| **+ be + wel + ll, pair1 min sim 0.7** | **12.224%** | (chosen, unchanged) |
| + be + wel + ll, pair1 min sim 0.8 | 12.528% | |

-> same picture as on the old lines; no join / pair1 choice changes (0.6 vs 0.7 = 0.02, noise; 0.7 keeps fewer noisy pairs).

**Fix D: word trigram language model + Viterbi (src/d_lm.py) and the final combined system (src/d_combo.py).**
LM: trigram, interpolated Kneser-Ney, trained only on the Arabic column of train_clean.csv (models/arabic_tokens_all.txt,
124.6M tokens incl. line ends; vocab 552,805 words seen >= 2 times; 58,089,251 trigram types; D3 0.836, D2 0.752;
built with numpy in 160 s -> models/lm3_all.npz, 1.35 GB, not in git). Checked: probabilities sum to 1 for every
history; Viterbi with lam 0 = R1's top-1 exactly. Score of a candidate in the Viterbi search:
log P(cand | franco) + lam_lm * (log P_LM(cand | 2 before) - beta * log P_unigram(cand)) + lam_w2v * w2v cosine
+ lam_tag * log P_tagger(cand). (beta > 0 = do not just reward frequent words; beta 1 = PMI-like.)
All with the NEW table (join el,b,l,w,be,wel,ll + pair1). Tuning lines = d_combo.tuning_sample() (see above):

| System (new table, 5k tuning lines outside the 20k sample) | CER | WER | EXACT |
|---|---|---|---|
| R1 | 6.789% | 19.44% | 15.68% |
| R2 (word2vec rerank) | 6.715% | 19.25% | 15.98% |
| tagger alone (word_tagger_all_v2, trained with the OLD table) | 6.379% | 17.95% | 19.16% |
| R2 + tagger override (Fix A, margin 0.4, lines < 60) | 6.487% | 18.52% | 19.30% |
| LM lam 0.35, beta 0.25, + w2v | 6.170% | 17.26% | 21.08% |
| LM lam 0.35, beta 0.5, + w2v | 6.079% | 17.16% | 21.10% |
| LM lam 0.35, beta 0.75, + w2v (best LM without tagger) | 6.032% | 17.15% | 21.12% |
| LM lam 0.35, beta 0.75, no w2v | 6.072% | 17.21% | 21.10% |
| LM lam 0.5, beta 0.75, + w2v, + tagger lam_tag 0.75 | 5.916% | 16.82% | 21.98% |
| LM lam 0.6, beta 0.75, + w2v, + tagger 1.0 | 5.912% | 16.79% | 22.02% |
| **LM lam 0.5, beta 1.0, + w2v, + tagger 1.0** (min_sim 0.5) | **5.909%** | 16.84% | 22.02% |
| same + override margin 0.8 (lines < 60) | 5.931% | 16.87% | 21.72% -> override dropped |
| same, k-NN min_sim 0.3 / 0.4 / **0.6** / 0.7 | 5.978 / 5.968 / **5.866** / 5.882% | | |

- Grid: beta 0.25/0.5/0.75 x lam 0.25/0.35/0.5 x w2v 0/1; then lam_tag 0.25-1.5 x lam; then lam 0.5/0.6/0.75 x
  beta 0.75/1.0 x lam_tag 0.5/0.75/1.0. The top is a flat plateau (5.909-5.919% for lam 0.5-0.6, beta 0.75-1,
  lam_tag 0.75-1): differences of 0.01 are noise; I took the best by rule.
- **The choice CHANGED vs the first tuning on the old lines** (there: lam 0.35, beta 0.5, tagger as override
  margin 0.6-0.8). Reasons: beta 0.75 / 1.0 and the tagger as a Viterbi term (lam_tag) were not tried on the old lines;
  on the new lines the tagger as a score term takes the best LM from 6.032% to 5.909%, while an override on top
  of it makes things slightly worse (5.931-5.975%).
- k-NN min_sim 0.6 is a bit better than 0.5 (-0.04). Saved k-NN answers keep their neighbour lists, so a cache made
  with another min_sim is now rebuilt from the neighbours (d_candidates.load_cache) instead of searching again.
- word2vec still helps a little on top of the LM (6.032% vs 6.072%).
- **Final settings (d_combo.SETTINGS):** table join el,b,l,w,be,wel,ll + pair1 (0.7); k-NN k 5, min_sim 0.6;
  lam_lm 0.5, beta 1.0, lam_w2v 1.0 (ctx 2), lam_tag 1.0 (word_tagger_all_v2.pt), no override.
  Checked end to end: predict() on the tuning lines = 5.866% (same as the tuning run).
- Note: the tagger was trained (Kaggle) with the OLD table (join el,b,l,w); here it scores the new table's candidates.
  Retraining it on the new table (Kaggle, ~3.5 h) is a possible next step.

### Final logged run (2026-12-14): d_combo, scored by evaluate.py (clean + raw run as two separate steps)
`src/d_combo.py --name d_combo --modes clean` (1,408 s; k-NN 888 s) and `--modes raw` (1,626 s; k-NN 1,115 s).
Rows in results/experiments.csv; results/dev_preds_d_combo.csv (+ _raw). Re-scored with src/metrics.py: identical,
same 20k lines as R2, 0 empty answers. None of these 20k lines was used to choose the final settings.

| Model (all train data) | clean CER | clean WER | clean EXACT | raw CER | raw WER | raw EXACT |
|---|---|---|---|---|---|---|
| baseline_dict (Person A) | 12.58% | 45.63% | 6.82% | 13.58% | 45.76% | 6.78% |
| R1 ngram_knn_join-el-b-l-w | 7.59% | 21.12% | 14.46% | 8.94% | 22.72% | 13.34% |
| R2 w2v_rerank_join-el-b-l-w | 7.49% | 20.93% | 14.97% | 8.84% | 22.54% | 13.67% |
| tagger word_tagger_all_v2 | 7.68% | 20.05% | 17.57% | 9.00% | 21.67% | 16.03% |
| **d_combo (new best)** | **5.96%** | **17.13%** | **21.75%** | **7.43%** | **19.02%** | **19.96%** |

- vs R2: clean CER -1.53 points (-20% relative), raw -1.41; WER -3.8 points; EXACT +6.8 points.
- vs the baseline: clean CER 12.58% -> 5.96% (more than halved).
- Where the gain comes from (tuning lines, rough): new table (more joins + pair1) R2 7.46 -> 6.72 (~-0.75),
  trigram LM -0.68, tagger as a Viterbi term -0.12, min_sim 0.6 -0.04.
- Still behind Person C's char Transformer (3.87% on a 2k fast val, other branch): char-level remains better.

### Tagger v3 + d_combo_v3 (2026-12-15)
**Tagger v3** = word_tagger_all_v3 (Kaggle GPU, notebooks/student_d_kaggle.ipynb): same table as d_combo (join
el,b,l,w,be,wel,ll + pair1) and trained also on the off-by-one lines. The `student-d-models` dataset WAS used this time
(table loaded, k-NN answers rebuilt from the saved neighbours for min_sim 0.5 -> k-NN lookup ~1 s).
Download: "results (1).zip" unzipped OUTSIDE the repo into student_d_out_v3/ (it also holds a copy of the Kaggle repo
clone; only student_d_out/ was used). Rows appended (no duplicates before), dev_preds in results/, .pt + train log in
models/ (not in git). Re-scored with src/metrics.py: identical, same 20k lines as R2, 0 empty answers.
- Training: 3,464,030 sentences (2,845,256 aligned + 618,629 off-by-one), 94.3M words, 91.2% with >1 candidate,
  gold among them 97.9%; vocab 251,379 Franco words (>= 20), 200,000 Arabic output words (of 997,819); 52.2M parameters.
- Epochs (dev 2,000 lines): 1 -> CER 6.05% / WER 16.93%, 2 -> **6.04%** / 16.72% (best = epoch 2, unlike v2;
  still improving a little). 6,586 + 6,558 s per epoch (~1 h 50 min), training total 13,203 s (3.7 h).

| Tagger alone | clean CER | clean WER | clean EXACT | raw CER | raw WER | raw EXACT |
|---|---|---|---|---|---|---|
| v2 (table el,b,l,w; aligned lines only) | 7.68% | 20.05% | 17.57% | 9.00% | 21.67% | 16.03% |
| **v3 (d_combo table + off-by-one lines)** | **6.33%** | **17.62%** | **20.18%** | **7.79%** | **19.46%** | **18.39%** |

**d_combo with the v3 tagger, re-tuned on the SAME 5k tuning lines (d_combo.tuning_sample(), outside the 20k sample).**
Same lines + candidates, only the tagger probabilities swapped. Small grid: lam_lm 0.35/0.5/0.6 x beta 0.75/1.0 x
lam_tag 0.5/0.75/1/1.5/2 (min_sim 0.6, w2v 1 unchanged).

| On the 5k tuning lines | CER | WER | EXACT |
|---|---|---|---|
| d_combo as logged (tagger v2, lam_lm 0.5, beta 1.0, lam_tag 1.0) - reproduced | 5.866% | 16.90% | 21.98% |
| same settings, tagger v3 | 5.788% | 16.65% | 22.04% |
| v3, lam_lm 0.5, beta 1.0, lam_tag 1.5 | 5.783% | 16.65% | 21.94% |
| v3, lam_lm 0.6, beta 0.75, lam_tag 1.0 | 5.781% | 16.59% | 22.10% |
| **v3, lam_lm 0.6, beta 1.0, lam_tag 1.5 (chosen)** | **5.774%** | **16.60%** | **22.04%** |
| v3, lam_lm 0.35 (any beta / lam_tag) | 5.827-5.860% | | |

- v3 is better (-0.09 on the tuning lines); flat top (5.774-5.79% for lam_lm 0.5-0.6, lam_tag 1-2): best taken by rule.
  With the stronger tagger the best tagger weight went up (1.0 -> 1.5) and the LM weight a bit too (0.5 -> 0.6).
- d_combo.py defaults now = d_combo_v3 (tagger v3, lam_lm 0.6, lam_tag 1.5). The first d_combo is reproduced with
  `--tagger models/word_tagger_all_v2.pt --lam_lm 0.5 --lam_tag 1.0`. Checked: predict() on the tuning lines = 5.774%.
- Final logged runs `src/d_combo.py --name d_combo_v3 --modes clean` (472 s) and `--modes raw` (608 s) (k-NN answers
  all saved -> no slow search). Rows in experiments.csv; results/dev_preds_d_combo_v3.csv (+ _raw); re-scored with
  src/metrics.py: identical, same 20k lines, 0 empty answers.

**Final table (fixed 20k samples; none of these lines was used for tuning d_combo / d_combo_v3):**

| Model (all train data) | clean CER | clean WER | clean EXACT | raw CER | raw WER | raw EXACT |
|---|---|---|---|---|---|---|
| baseline_dict (Person A) | 12.58% | 45.63% | 6.82% | 13.58% | 45.76% | 6.78% |
| R1 ngram_knn_join-el-b-l-w | 7.59% | 21.12% | 14.46% | 8.94% | 22.72% | 13.34% |
| R2 w2v_rerank_join-el-b-l-w | 7.49% | 20.93% | 14.97% | 8.84% | 22.54% | 13.67% |
| tagger v2 word_tagger_all_v2 | 7.68% | 20.05% | 17.57% | 9.00% | 21.67% | 16.03% |
| tagger v3 word_tagger_all_v3 | 6.33% | 17.62% | 20.18% | 7.79% | 19.46% | 18.39% |
| d_combo (tagger v2) | 5.96% | 17.13% | 21.75% | 7.43% | 19.02% | 19.96% |
| **d_combo_v3 (tagger v3) = my best** | **5.87%** | **16.81%** | **22.14%** | **7.35%** | **18.72%** | **20.36%** |

- d_combo_v3 vs d_combo: clean CER -0.09, raw -0.08 (same size as on the tuning lines -> the tuning gain holds).
- vs R2: clean -1.62 points (7.49 -> 5.87), raw -1.49; vs the baseline: 12.58% -> 5.87% (-53%).
- Note: the git tag `d_combo-final-v2` mentioned by the user does not exist (local or GitHub; only `v5m-models`).
  The first d_combo is commit 0224d81.

**k-NN speed (for the final run):** 32 ms per unseen word on the full index. 8 parallel jobs: only 1.3x faster;
a sparse dot product: same answers but not faster. -> kept as is.

Ideas (not done yet): higher min_sim for short words; weight the stem more than the affixes; use only the
top neighbour instead of summing; let R2 (word2vec context) choose between the candidates.

### Code cleanup + weights notes (2026-12-15, task #43)
- Only my files changed (src/d_*.py, ngram_knn.py, w2v_rerank.py, word_tagger.py); no teammate file, no shared file,
  experiments.csv untouched. No model logic or setting changed.
- Cleanup: docstrings (what / inputs / outputs) at the top of every file and on the main functions; named constants
  instead of magic numbers (LM word ids BOS_ID/EOS_ID/UNK_ID, LOG_FLOOR, PRIOR_FLOOR, IGNORE, NO_CAND, KNN_CHUNK, ...);
  dead code removed (unused join_articles / join_article, an unused variable in d_lm, an empty if in d_analysis,
  an unused import in d_combo); the tagger checkpoint loading (copied in 3 files) is now ONE function
  word_tagger.load_tagger(), and tagger_probs moved from d_analysis to word_tagger (d_analysis re-exports it).
- One command: `src/d_combo.py --config v3 --split val_clean` (and `--split val` for raw, `both` = default);
  `--config v2` = the first d_combo; `--build` makes missing models (table, corpus, word2vec, LM; tagger = Kaggle);
  `--text "..."` translates one line; `--out` chooses where evaluate.py writes.
- Superseded / experimental parts listed in experiments/student_d/README.md (R1, R2, tagger v1/v2, fastText, first
  d_combo, override, rejected joins, #30 analysis); the v3 tuning script is kept as experiments/student_d/tune_d_combo_v3.py.
  No result CSV deleted.
- notes/student_d_weights.md: every artifact (file, size, where, how made, not in git), reproduce-from-scratch steps
  with exact commands, inference-only steps + example, hardware/time, Python 3.12.10 + pinned versions
  (notes/student_d_requirements.txt). .gitignore needed no change (models/ and *.pt already ignored).
- **Verification:** full d_combo_v3 run after the cleanup with the shared evaluate.py on both fixed 20k samples
  (`--split both --out <scratch folder>`, so no duplicate rows in results/experiments.csv): clean CER 0.0587 / WER 0.1681 /
  EXACT 0.2214, raw 0.0735 / 0.1872 / 0.2036 = the logged numbers; all 40,000 predictions identical to the committed
  results/dev_preds_d_combo_v3*.csv (0 lines differ). Time 531 s (clean) + 508 s (raw).

## Next step (waiting for the user)
Test steps for R1 (venv python, repo root):
1. ✅ `src/ngram_knn.py --train_lines 50000 --no_knn --quick 2000` and the same without --no_knn (results above)
2. ✅ `src/ngram_knn.py --no_knn --quick 20000` on all train: 0.1255 vs baseline 0.1258, difference fully explained (number copying, see findings)
3. ✅ `src/ngram_knn.py` real run -> logged: clean CER 12.22%, raw 13.25%.
Agreed order: shared candidate list (src/d_candidates.py) -> R1 + R2 (✅ both done) -> tagger v1 + v2 (✅ #13) -> full joined R1/R2 (✅) -> #21 (✅) -> #17 full-data tagger on Kaggle (✅ 2026-12-14).
-> #30 diagnosis + Task 2 fixes + final combined system d_combo (✅ 2026-12-14, clean 5.96% / raw 7.43%).
-> tagger v3 on Kaggle + d_combo_v3 (✅ 2026-12-15, clean 5.87% / raw 7.35% = my best model, see findings).
**Tagger v3 (prepared 2026-12-14, run on Kaggle, results in 2026-12-15):** word_tagger.py `--pair1` = same table as d_combo
(join el,b,l,w,be,wel,ll + pair1) AND training also on the off-by-one lines: the whole Franco line is kept; the two words
of a 2 -> 1 merge get no target (d_candidates.align_off_by_one; pair_off_by_one now uses it, same pairs as before,
checked on made-up lines); a word missing from the table gets one dummy candidate (never scored).
notebooks/student_d_kaggle.ipynb -> run word_tagger_all_v3 (v2 kept), loads the table + k-NN answers from the Kaggle
dataset `student-d-models`: upload models/d_candidates_join-el-b-l-w-be-wel-ll_p1.pkl (238,852,423 bytes = 239 MB)
and models/knn_cache_join-el-b-l-w-be-wel-ll_p1.pkl (11,579,487 bytes = 12 MB).
Smoke test of the exact command, 2,000 train lines (--dev_lines 200 --quick 300, nothing written): 1,433 aligned +
337 off-by-one lines -> 1,770 training sentences, 2 epochs, early stop, checkpoint reload + clean/raw scoring OK (89 s).
**Next (waiting for the user), ideas:** tagger v3 was still improving at epoch 2 (dev 6.05% -> 6.04%): a 3rd epoch on
Kaggle might help a little; error analysis (#30 buckets) of d_combo_v3;
Gradio demo (R3/#35) with d_combo_v3 (note: predict() needs ~7 GB RAM: table, k-NN index, LM, w2v, tagger).
models/ also holds now: d_candidates_join-el-b-l-w-be-wel-ll_p1.pkl (239 MB) + its knn_cache, lm3_all.npz (1.35 GB),
d_words_clean/raw.pkl and d_combo_*_5000.pkl (analysis / tuning data, can be deleted and remade).
models/ now holds d_candidates.pkl (96 MB), w2v_arabic_all.model (+2 .npy, 250 MB), arabic_tokens_all.txt (1 GB, can be deleted and remade), baseline_dict.pkl.
