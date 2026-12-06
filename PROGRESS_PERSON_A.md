# Person A progress (handoff, updated 2026-11-30)

Project: Egyptian Arabizi (Franco) -> Arabic script transliteration. Ranking metric: CER (also WER, exact match).
dataset.csv columns: ID, Franco, Egyptian. 542,947 docs. No external data allowed.
Team of 4; I am Person A (data prep + evaluation tools). I am a beginner: explain simply, small steps.
Run scripts from the repo root with `python -X utf8 ...` (Windows terminal scrambles Arabic, so scripts write UTF-8 report files).

## Status

| Step | Status |
|---|---|
| 1-3. Repo, Kaggle, line check, split into train/val/test | ✅ Done |
| 4a. EDA to check the TA's tips on our data | ✅ Done, re-run with fixed line splitting |
| Verify old work (line splitting, leakage) | ✅ Done 2026-11-30 |
| 4. clean.py | ✅ Done 2026-11-30 (long train lines are split into sentences, not dropped) |
| 5. Check metrics.py speed | ✅ Done 2026-11-30 (rapidfuzz: 20k lines in 0.4 s instead of 8 min, same scores) |
| Share: commit + push, *_clean.csv on the team's private Kaggle Dataset, tell team about metrics.py | ✅ Done 2026-11-30 (clean files made by code commit `c8a7dd0`) |
| 6. Update baseline_dict.py to use the cleaned files | ✅ Done 2026-11-30: **baseline CER 12.59%** (WER 45.65%, EXACT 6.67%) |
| 7. evaluate.py (fixed 20k val sample, appends results/experiments.csv) | ✅ Done 2026-12-06: baseline **clean CER 12.58% / RAW CER 13.58%** |
| 7b. KEEP_COPIED_ENGLISH switch in clean.py -> extra *_clean_en.csv files (Mohamed's plan) | ⬜ |
| 8. make_submission.py | ✅ Done 2026-12-06 (tested on a fake hidden test of 3,000 val docs) |
| 9. error_analysis.py (optional) | ⬜ |

## Done
- check_lines.py: 88.3% of docs have matching line counts; ~11 lines/doc, ~2,300 chars/doc.
- split.py: 542,935 docs read, 62,680 dropped (line counts differ); line pairs train 3,608,029 / val 608,253 / test 601,990 (split by doc ID, md5 % 8).
  Docs per split: train 359,720 / val 60,548 / test 59,987 (480,255 total).
- measure_lines.py + peek_examples.py.
- eda_noise.py (src/): `python -X utf8 src/eda_noise.py data/dataset.csv [n_docs, default 50000, 0 = all]` -> results/eda_report.txt + results/eda_examples/.

## Verification done 2026-11-30
- **Line splitting difference explained and FIXED.** eda_noise.py skipped 31% of docs, split.py ~11.5%.
  Cause: Franco often has a BLANK line between paragraphs, Arabic does not. eda_noise.py kept empty
  lines, split.py drops them. Not `\r` (0 docs contain `\r`). eda_noise.py now uses the same
  `split_lines()` as split.py -> skips 11.7%. Old report kept as results/eda_report_before_fix.txt.
- **No doc-ID leakage:** 0 IDs shared between train/val/test.
- clean.py reads the split files (already line pairs), so it cannot have the line-splitting problem.

## EDA results (50k docs, fixed splitting, 442,847 line pairs; % of line pairs)
Percentages moved < 1 point vs the old run, so the cleaning rules did not change.
- Same word count both sides: only 30.2% -> word-by-word alignment NOT possible.
- Franco mostly Arabic 4.30%; Franco some Arabic 1.85%.
- Arabic mostly Latin 0.87%; Arabic some Latin 7.89% (82% of Latin words in Arabic are copied as-is from Franco).
- Arabic has 0-9: 21.26%; already ٠-٩: 3.02%; Persian digits: 4 lines.
- Franco digit-only tokens -> 0-9 81%, -> ٠-٩ 13%, -> Arabic word 6% (mostly misalignment false positives).
- Emoji 0.18%. URL 0.59%. @ 0.18%. # 0.10%. Empty one side: 0 (blank lines are removed before pairing).
- Diacritics in 25% of Arabic lines (mostly ً and ّ). Tatweel 2.1%. Uppercase in 58% of Franco lines.
- Franco , -> Arabic ، ; ? -> ؟ (8.6% of lines).

## Digits study (100k val lines, 2026-11-30)
- In Franco, 89% of digits are LETTERS (3=ع, 2=ء/ق, 7=ح, 5=خ, 6=ط, 9=ص/ق), 11% are real numbers.
- In the Arabic answers, **88% of number digits are 0-9**, 12% are ٠-٩.
- Each doc sticks to one style (6,240 docs only 0-9, 1,172 only ٠-٩, 160 mixed) and the Franco
  input gives NO clue which one -> a model can only pick one style.
- metrics.py compares characters exactly ('2' != '٢'). Cost if the model is perfect otherwise:
  always ٠-٩ -> CER +0.70%; always 0-9 -> CER +0.10%.
- **Decision: Arabic digits -> 0-9** (changed from ٠-٩). Switch `DIGITS` at the top of clean.py
  ("western" / "eastern" / "keep") in case the TA says otherwise.

## FINAL cleaning rules (implemented in src/clean.py)
Order: first CHANGE the text, then DROP bad pairs (each dropped pair counted under the first rule).
Change the text:
1. Franco: NFKC.
2. Both: delete emoji characters (same pattern as eda_noise.py).
3. Franco: ٠-٩ / ۰-۹ -> 0-9. Arabic: ٠-٩ / ۰-۹ -> 0-9 (`DIGITS = "western"`).
4. Both: fix spaces (strip, collapse multiple spaces).
5. Tip 3: an Arabic-column word with Latin letters that is ALSO in the Franco line (compared without
   edge punctuation, case-insensitive) is deleted from both sides, only as many times as it appears in both.
Drop the line pair if:
a. either side empty
b. Franco has ANY Arabic letter
c. after tip 3, Arabic still has any Latin letter (e.g. `وPG2a`, Latin glued to an Arabic letter)
d. length ratio franco/arabic outside 0.7-2.0
e. (train only) Franco line > 600 chars AND it cannot be split (below)
Split (train only, `long_line_split`): a Franco line > 600 chars is cut into sentences on both sides
(after . ! ? ؟ … + space). Same number of sentences AND every piece passes ratio 0.7-2.0 and <= 600
-> keep the pieces as separate rows (same row_id + line_no, in order). Otherwise drop (rule e).
Keep as-is: uppercase in Franco, digits 2/3/5/7 etc. in Franco, apostrophes (7'=خ, 3'=غ), hyphens,
punctuation (, ، ? ؟), diacritics, tatweel, hamza forms, ة/ه, ى/ي.
NOT doing: squeezing repeated letters. Ignore: numbers written as Arabic words (~0.3%, mostly misalignment).

## clean.py
`python -X utf8 src/clean.py` (all lines) or `python -X utf8 src/clean.py 1000` (test run, first 1000 lines per split).
Writes data/{train,val,test}_clean.csv (same columns: row_id, line_no, franco, egyptian),
results/clean_report.txt, results/clean_examples/*.txt, results/clean_spotcheck.txt (20 random kept pairs).
`clean_franco_input()` = the Franco-side changes only; make_submission.py must apply it to the Kaggle test input.
**Read the cleaned files with `pd.read_csv(path, keep_default_na=False)`** (otherwise "NA"/"null" lines become empty).

Test run (1,000 lines per split): 92.0% kept. Dropped: franco_has_arabic 5.6% (EDA ~6.2%),
arabic_has_latin 1.0%, franco_too_long 3.8% of train, length_ratio 0.07%, empty 0.03%.
Changed: tip 3 10.1% (693 words), digits_arabic 3.1% (EDA 3.0%). 20 spot-check pairs all correct.
Hand-made tests of every rule passed. One bug found and fixed (tip-3 word count when a line is also dropped).

**Final full run (2026-11-30, with long-line splitting):**

| Split | Lines in | Lines kept | Kept | Rows written |
|---|---|---|---|---|
| train | 3,608,029 | 3,327,691 | 92.2% | **3,912,417** |
| val | 608,253 | 562,236 | 92.4% | 562,236 |
| test | 601,990 | 556,238 | 92.4% | 556,238 |

(Before splitting, train had only 3,217,310 rows. Splitting added 695,107 sentence pairs:
train_clean.csv grew from 1.53 GB to 1.77 GB.)

| Rule | Full run (% of all lines) | EDA expected |
|---|---|---|
| DROP franco_has_arabic | 6.46% | 6.15% (4.30 + 1.85) |
| DROP arabic_has_latin | 0.89% | - (8.76% had Latin; tip 3 fixed most) |
| SPLIT long_line_split (train only) | 110,381 lines -> 695,107 sentence pairs | 95.2% splittable (study) |
| DROP franco_too_long (train only, could not split) | 5,203 = 0.14% of train | - |
| DROP length_ratio | 0.17% | - |
| DROP empty_side (after tip 3) | 0.09% | - |
| CHANGE tip3_copied_english | 8.18% (952,774 words) | 82% of Latin words are copies |
| CHANGE digits_arabic | 3.15% | 3.02% ٠-٩ + 4 Persian lines |
| CHANGE emoji_removed | 0.17% | 0.18% |
| CHANGE digits_franco / spaces / nfkc | 0.33% / 0.19% / 0.08% | 0.30% Franco ٠-٩ |

All close to the EDA. 20 random spot-check pairs: all real pairs (a few are loose translations or
formal Arabic instead of Egyptian = normal data noise, not a clean.py bug).

## metrics.py speed (step 5, 2026-11-30)
- Old pure-Python edit distance: 20,000 val lines (avg 170 chars, longest 3,715) = 1.1 billion table
  cells = **8.2 minutes** (one 3,715-char line alone: 13 s). Full val would take hours.
- Now `edit_distance` uses **rapidfuzz** (C) when installed, else falls back to the old code
  (`edit_distance_python`, kept). `score()` is unchanged. `rapidfuzz` added to requirements.txt.
- Proof, 3 fake models (hamza->alef on 20k lines; random typos on 2k; Franco text as output on 2k):
  all 48,000 char + word distances identical, CER/WER/EXACT identical to the last decimal.
  Speed-up 750-1,800x (20k lines: 0.39 s).
- Fake "hamza model" (perfect except أإآ -> ا) already scores CER 2.0%, WER 11.7%, EXACT 21%:
  hamza matters a lot.
- metrics.py is CORPUS-level (sum of errors / sum of gold chars): long lines weigh more.
  If Kaggle averages per line, short lines matter more -> ask the TA.

## Baseline (step 6, 2026-11-30)
`python -X utf8 src/baseline_dict.py` (all train) or `--train_lines 200000` (quick test, not logged).
Fixes vs the starter version: reads train_clean/val_clean (old one read a missing data/dev.csv and
missing columns); reads train line by line (low RAM); keeps diacritics + tatweel in what it learns;
scores against the ORIGINAL val Arabic (old one scored against a diacritic-stripped copy = too optimistic);
uses the fixed 20k val sample; quick tests are not written to experiments.csv.

| Run | Train rows | Dictionary | OOV in val | CER | WER | EXACT | Time / RAM |
|---|---|---|---|---|---|---|---|
| quick test | 200,000 | 210,468 | 14.7% | 17.27% | 53.44% | 3.64% | 14 s / 0.7 GB |
| **full (official)** | 3,912,417 (28.5% usable: same word count) | 1,713,361 | 5.1% | **12.59%** | **45.65%** | **6.67%** | 2.5 min / 1.3 GB |

Main error types seen: "el + word" (`el mosa3da` -> `الـ مساعدة`, gold `المساعدة`: Franco splits
the article, Arabic joins it); unknown words via weak letter rules (`2` -> ء but often ق; s/ص, k/ق);
spelling choices of the writer (`متقلقش` vs `متقلقيش`). Predictions: results/dev_preds_baseline_dict.csv.

## evaluate.py (step 7, 2026-12-06)
`python -X utf8 src/evaluate.py --model baseline_dict --notes "..."` (any src/ file with `predict(list) -> list`)
`--quick 500` = fast check, writes nothing. `--modes raw` = one set only. In a notebook:
`from evaluate import evaluate; evaluate(my_predict, "name", "notes", data_dir=DATA)`.
Two fixed test sets, both `.sample(n=20000, random_state=42)`:
- **clean** = val_clean.csv -> compare team models (same 20k lines as the baseline).
- **raw** = val.csv (never changed by clean.py) -> best guess of the REAL test score. Input prepared like
  test day; gold NOT cleaned. Skipped with a message if val.csv is missing (Kaggle: upload val.csv too).
Test-day input (`run_model`, make_submission.py must reuse it): a line goes to the model only if it has
MORE Latin letters than Arabic letters (cleaned with clean_franco_input). Otherwise the ORIGINAL line is
copied as the answer. Checked on all 608k raw val lines: mostly-Arabic lines (4.55%) copied -> CER 10.7%;
no-letter lines (0.05%, numbers/phone numbers/`---`) -> 82% exact; copying the original beats copying the
cleaned text. Lines with only a FEW Arabic letters (1.87%) must go to the model (copying = CER ~100%).
baseline_dict.py now has the team-standard `predict(list)` (old one renamed `predict_one`); a full run
saves the dictionary to models/baseline_dict.pkl (45 MB, not in git) so predict() loads it in seconds.
Verified: evaluate.py uses the same 20k lines in the same order as the old baseline run; only the 32
copied lines changed (numbers the letter rules used to garble, e.g. `3745072` -> `عح4خ0حء`).

| Baseline on | Copied lines | CER | WER | EXACT |
|---|---|---|---|---|
| clean 20k | 67 | **12.58%** | 45.63% | 6.82% |
| RAW 20k | 930 | **13.58%** | 45.76% | 6.78% |

Raw is ~1 CER point worse: the real test will be harder than our clean number.
In the raw 20k sample: 8.3% of gold lines have copied English (= 0.8% of gold characters = the most a
keep-English model can gain); ٠-٩ digits are only 0.09% of gold characters (digit choice barely matters).

## make_submission.py (step 8, 2026-12-06)
`python -X utf8 src/make_submission.py --model baseline_dict --test data/hidden_test.csv`
(`--digits eastern` for ٠-٩; `--id_col/--in_col/--out_col` if the TA's column names differ from
ID / Franco / Egyptian; `--out`, default submissions/submission_<model>.csv, folder not in git).
One row per DOCUMENT in, one row per document out. Documents are cut into lines like split.py (blank lines
skipped), ALL lines go through evaluate.run_model in ONE predict() call (same handling as the RAW score),
answers are joined back with "\n". The written file is read back and checked: same row count, same IDs
in the same order, no duplicate IDs, no empty answers (exits with an error otherwise).
Rehearsal: fake hidden test = first 3,000 val docs of dataset.csv with only ID + Franco (including docs
split.py dropped). Check OK; a deliberately broken file (missing row + empty answer) was caught; the
digit switch converted all 42k digits.
- Per-DOCUMENT CER of the baseline: **17.19%**. Docs with matching line counts (89% of docs) -> 13.3%
  (= our RAW line score); docs split.py dropped (11% of docs but 21% of gold characters) -> 31.9%: their
  Arabic has text that is not in the Franco (length ratio 0.99 vs 0.84). No model can win those parts,
  so if Kaggle scores whole docs, all scores go up; our RAW 13.58% is still a bit optimistic.
- Keeping Franco's blank lines in the answer: CER 17.18% vs 17.19% -> no difference, kept the simple way.

## Notes for teammates (B-D can start now)
- **Number to beat: baseline_dict clean CER 12.58% (raw 13.58%)** with evaluate.py. (Old number 12.59%
  = same lines without copying number-only lines.)
- **Kaggle:** import `notebooks/kaggle_starter.ipynb` (updated 2026-11-30): clones the repo, installs
  rapidfuzz, finds the cleaned files in /kaggle/input by itself, runs the baseline as a setup test
  (must print CER 0.1259).
- Need: my code pushed + the *_clean.csv files (upload to the team's private Kaggle Dataset, or run
  split.py then clean.py: both are deterministic).
- Train on train_clean.csv; read with `keep_default_na=False`. Arabic numbers are 0-9; copied English removed.
- **Score with evaluate.py** (see above). Your model file needs `predict(list_of_franco) -> list_of_arabic`.
  evaluate.py already cleans the input with `clean_franco_input()` and copies already-Arabic lines.
- **Person B / D (word-by-word models):** only ~30% of lines have the same word count on both sides
  (e.g. `el gam3a` -> `الجامعة`). Train on those lines only; expect losses where word counts differ.
- README already says pretrained embeddings on other text = external data = zero grade.

## Next steps (plan agreed 2026-12-06 from Mohamed's list: build both options now, TA answer picks one)
7b. KEEP_COPIED_ENGLISH switch in clean.py (default OFF = current files unchanged); ON writes extra
    data/*_clean_en.csv (copied English kept on both sides; Latin in Arabic that is NOT in Franco still dropped).
-> 9. error_analysis.py (optional). (8. make_submission.py done.)
When the hidden test arrives (1 day before delivery): check its column names, then run make_submission.py
with the winning model (+ `--digits eastern` only if the TA says ٠-٩).
Last day only: retrain the winning model on train + val + test (+33% data). Choose all settings first
(val can no longer be scored), and long lines in val/test would need splitting like train.

## Watch out
- ✅ SOLVED: franco_too_long used to drop GOOD data. Study of 500k train lines: lines > 600 chars are
  3.75% of lines but hold **15.4% of all Franco characters**; 95.2% can be split into matching sentence
  pairs. Now done in clean.py (long_line_split). Mismatches (extra title on one side, abbreviations like
  "p. g. t.") are still dropped.
- The model must also handle long test lines. If our model is bad with long input, make_submission.py
  can use the same sentence cutting on the test input and join the outputs.
- Some pairs are loose translations or formal Arabic (فصحى) instead of Egyptian. Normal noise; no rule for it.
- Tip 3 removes copied English words from training, but the test answers still contain them (~7.9% of
  lines). The model will not learn to copy them -> plan changed 2026-12-06: step 7b (keep them in extra
  files so the model learns WHICH words to copy; a rule at prediction time cannot tell English words apart).

## Open questions for the TA
- Test format (whole docs with \n?), submission format.
- **CER calculation: corpus-level (like our metrics.py) or average per line? Any normalization?**
- **Digits:** do the test answers use 0-9 or ٠-٩? What exactly did tip 5 mean? (Data says 0-9.)
- **Copied English:** do the test answers keep English words in English letters (`GPS` stays `GPS`)?
  (Our data says yes: 8.3% of answer lines.) If yes -> use the *_clean_en.csv files (step 7b).
- (Answered by README: pretrained embeddings trained on other text count as external data -> not allowed.)
