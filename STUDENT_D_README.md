# Student D: word-level Franco → Arabic system (explained)

**My final model:** `d_combo_v3` (`src/d_combo.py`), which reaches **5.87% CER** on the clean 20k validation sample and **7.35%** on the raw one. The baseline was 12.58% and 13.58%.

**One-sentence summary:** for every Franco word I build a short list of possible Arabic words (candidates), then choose one per word using more and more context: none (R1), word2vec (R2), a BiLSTM tagger, and a trigram language model. The final system combines all of them with Viterbi decoding.

> CER = character edits needed to fix our output ÷ characters in the correct answer (lower is better).
> WER is the same for whole words. EXACT = share of sentences that are 100% correct.
> 5.87% CER means about 94% of characters are correct. It is an error rate, not an accuracy.

---

12.58% is the starting point, the team's baseline. It got about 13 letters wrong out of 100.
7.59% came after you glued prefixes like "el" and "w" onto the next word. That was your biggest jump.
7.49% came after you added word2vec context. It only helped a tiny bit.
5.87% is your final system, which combines everything. That's about 6 wrong letters out of 100.

## 1. Important numbers

All scores come from the team's `src/evaluate.py` on the fixed 20k sample (`val_clean.csv`, `random_state=42`) and the raw `val.csv` sample.

| Model | clean CER | clean WER | clean EXACT | raw CER |
|---|---|---|---|---|
| baseline_dict (Person A) | 12.58% | 45.63% | 6.82% | 13.58% |
| R1 ngram_knn (no prefix gluing) | 12.22% | 45.14% | 6.97% | 13.25% |
| R2 w2v_rerank (no prefix gluing) | 12.19% | 44.93% | 7.11% | 13.22% |
| R1 + gluing el,b,l,w | 7.59% | 21.12% | 14.46% | 8.94% |
| R2 + gluing el,b,l,w | 7.49% | 20.93% | 14.97% | 8.84% |
| BiLSTM tagger v2 (full data) | 7.68% | 20.05% | 17.57% | 9.00% |
| BiLSTM tagger v3 (full data) | 6.33% | 17.62% | 20.18% | 7.79% |
| d_combo (with tagger v2) | 5.96% | 17.13% | 21.75% | 7.43% |
| **d_combo_v3 = final** | **5.87%** | **16.81%** | **22.14%** | **7.35%** |

- Final vs baseline: 12.58% → 5.87%, so the error rate is **more than halved (−53%)**.
- Data: 3,912,417 training lines. With the final prefix gluing, 2,845,256 lines have equal word counts, plus 618,629 off-by-one lines recovered.
- For comparison: Person B's char BiLSTM (50k lines) scored 11.25%, and Person C's char Transformer (full data) about 3.9%. Character-level models are still better than my word-level ones.

## 2. The pipeline (input → output)

**Input:** a Franco sentence, e.g. `ana 3ayza aroo7 el gam3a`. **Output:** an Arabic sentence.

1. **Tokenize and glue prefixes** (`d_candidates.py`): `el gam3a` → `elgam3a`, `w el gam3a` → `welgam3a`.
2. **Candidates** (`d_candidates.py`): each word gets up to 5 Arabic words with probabilities. There are four sources:
   - **seen**: counted from aligned training lines
   - **knn**: unseen words, matched with TF-IDF char 2–4-grams to their nearest known words
   - **rule**: the baseline letter rules
   - **copy**: numbers
3. **Choose** one candidate per word. Each model does this differently:
   - **R1** (`ngram_knn.py`): the top candidate, with no context.
   - **R2** (`w2v_rerank.py`): log prior + λ·cosine(candidate, word2vec context of 2 words each side).
   - **Tagger** (`word_tagger.py`): word embedding + char-CNN → BiLSTM → softmax over the word's own candidates.
   - **Final** (`d_combo.py`): Viterbi over the whole line, scoring
     `log P(cand|franco) + 0.6·(log P_LM − 1.0·log P_unigram) + 1.0·w2v cosine + 1.5·log P_tagger`.
     The language model is a trigram Kneser-Ney model in `d_lm.py`.
4. **Detokenize** the chosen words back into one sentence. Every line always gets an output.

## 3. Problems faced, solutions and trials (in the order they happened)

### Problem 1: few usable training pairs, and wrong pairs
A word-level model needs to know which Arabic word belongs to which Franco word. That is only clear when both sides have the same number of words, and that was true for just **28.5%** of lines.

The cause was that Franco writes prefixes apart (`el gam3a`, `w ana`) while Arabic glues them to the word (الجامعة, وأنا). Worse, a separate `el` only produced equal counts when something else was also off by one, so words got paired with their **neighbour**.

**Solution: glue prefixes to the next word.** I tested each prefix group alone (R1, 50k lines):

| Join | effect on CER |
|---|---|
| el + w | −2.86 points (biggest: و is always glued in Arabic) |
| el + l | −0.60 |
| el + b | −0.23 |
| **el,b,l,w together** | **−3.85** (usable lines 28% → 68%) |
| f / fe / fel | **+4.85, worse**: في is a separate word in Arabic |
| be, wel, ll (added later) | −0.31, −0.19, −0.07, kept |
| ma, mesh, ya, 3a | worse (ما, مش, يا, على are separate words), rejected |

On full data, gluing alone took R1 from **12.22% to 7.59%**. This was the **biggest single improvement** of my work.

### Problem 2: lines that are off by one word were thrown away
**Solution: `pair1`.** For a line with one word too many or too few, try every position where two words could have merged or split. Score each position by letter similarity (Franco turned into Arabic letters by the letter rules, then edit similarity ignoring hamza, ة/ه and ى/ي). Keep the best position, and only if the average similarity is ≥ 0.7. This added 15.7% more lines, and the 50k test CER went from 13.01% to 12.38%. Thresholds 0.6, 0.7 and 0.8 were tried; 0.7 was kept.

### Problem 3: unseen words
About 5% of validation words never appear in training. **Solution:** TF-IDF character 2–4-gram vectors, then the 5 nearest known words by cosine similarity. Their candidates are merged, weighted by similarity. This now answers 93% of unseen words instead of the letter rules. Its limit: it can copy a neighbour's wrong prefix or suffix (`belsha3er` → مشاعر). The final similarity threshold, min_sim 0.6, was tuned from 0.3 to 0.7.

### Problem 4: no context (R1)
**Solution, R2:** word2vec trained by us (CBOW, 100 dimensions, window 5, on 112.8M Arabic tokens). It reranks candidates by how well they fit the 2+2 neighbouring words. The gain was small (7.59% → 7.49%) because gains and losses almost cancel: the averaged context pulls towards frequent short words like لـ and في.

### Problem 5: the BiLSTM tagger learned the wrong thing (v1)
v1 on 50k lines scored **22.83%**, worse than R1. Dev CER got worse every epoch, and the model swapped الـ → في 2,416 times. The causes were the misaligned pairs from Problem 1, plus a leave-one-out prior and a learned prior weight that made it trust the counts less.

**Fixes (v2):** prefix gluing, prior weight fixed at 1.0, and no leave-one-out, giving 18.25% on 50k. Then full data on the Kaggle GPU gave **7.68%**. That had the best WER and EXACT of my models but a slightly worse CER than R2, because when it is wrong it chooses a different word. v3 used the final table plus off-by-one lines and reached **6.33%**.

Other fixes:
- **Too many parameters:** a Franco vocabulary with min count 2 gave 1.4M words, or 143M embedding parameters. I raised the threshold to min count 20, which still covers 88% of training words.
- **RAM:** batches are built on the fly from the CSV.
- **Training:** early stopping on dev CER.

### Trial: fastText vs random embeddings (task #21)
FastText was trained by us on the Franco column; it was not pretrained. With the same tagger and the same 50k lines, it scored **18.61%** against **18.25%** for random embeddings, so there was no gain. The char-CNN already reads the spelling, which is what fastText's subwords would add.

### Problem 6: words chosen one at a time, so the sentence can read badly
**Solution:** a trigram language model with interpolated Kneser-Ney smoothing, trained on our Arabic text: 124.6M tokens, 552,805 words and 58M trigrams, counted with numpy to fit in RAM. Viterbi then picks the best **whole sentence**, with the last two words as its state. This gave about **−0.68 CER points**.

### Final combination and honest tuning
`d_combo` puts the count prior, the LM, word2vec and the tagger into one Viterbi score. All weights were tuned on **5,000 val_clean lines that are not in the fixed 20k scoring sample** (`d_combo.tuning_sample()`), so the reported score is on lines no setting was chosen on.

- **Tried and dropped:** letting the tagger overrule words when confident. It was slightly worse once the tagger was already a score term.
- **Where the gain came from** (approximately, on the tuning lines):
  - new table (more prefixes + pair1): ≈ −0.75
  - language model: −0.68
  - tagger term: −0.12
  - min_sim 0.6: −0.04
  - tagger v3 instead of v2: −0.09

## 4. Error analysis (task #30, `src/d_analysis.py`, R2 on clean 20k)

| Error type | share of all character errors |
|---|---|
| line word count differs from gold | **66.6%** |
| unseen Franco word | 11.6% |
| gold among the candidates but the wrong one chosen | 10.4% |
| gold not among the candidates (ceiling) | 8.2% |
| spelling variant only (hamza, ة/ه, ى/ي) | 1.8% |
| punctuation / spacing | 1.5% |

On lines whose word count matches, the correct word is among the candidates for **93.4%** of words.

These findings directly led to three changes:
- the extra prefixes `be`, `wel` and `ll` (774 + 761 + 164 cases)
- `pair1`
- the language model plus Viterbi, and combining the tagger with R2 into d_combo

## 5. Rules we followed
- No outside data and no pretrained embeddings. word2vec, fastText and the LM were trained only on `train_clean.csv`.
- Scored only with the team's `evaluate.py`; the test files were never used.
- Tuning was done on separate validation lines.
- Every model exposes `predict(list_of_franco) -> list_of_arabic` (team rule).
- Shared files (split.py, metrics.py, clean.py, evaluate.py) were never edited.

## 6. Files

| File | What it does |
|---|---|
| `src/d_candidates.py` | shared candidate table: prefix gluing, pair1, TF-IDF k-NN |
| `src/ngram_knn.py` | R1: top candidate; also builds and loads the table |
| `src/w2v_rerank.py` | R2: word2vec reranker; also makes the Arabic corpus and word2vec |
| `src/word_tagger.py` | char-CNN + BiLSTM tagger (training + prediction) |
| `src/d_lm.py` | trigram Kneser-Ney language model + Viterbi |
| `src/d_combo.py` | **final system** |
| `src/d_analysis.py` | error analysis (not part of the final system) |

Every file now has a header comment and per-function comments ("STUDENT D EXPLANATION NOTES"). They are comments only; no code changed.

**Run it** (from the repo root, with the Python 3.12 venv):
```
python -X utf8 src/d_combo.py --text "ana 3ayza aroo7 el gam3a"   # translate one line
python -X utf8 src/d_combo.py --config v3 --split val_clean       # score clean 20k
```
Models live in `models/` (not in git, ~7 GB RAM needed); see `notes/student_d_weights.md`.
The Gradio demo (R3 / #35) is **not** on the `student-d` branch.
