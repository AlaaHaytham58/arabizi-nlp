<!--
INSTRUCTIONS FOR CLAUDE (the user may edit this block before sending)

Turn this Markdown into a clean, professional PDF report for a university NLP course.
- Keep the section order and numbering. Sections 1-5 answer the assignment's parts (a)-(e); keep those labels.
- Keep every number exactly as written. Do not round, invent, shorten or "improve" numbers or results.
- Keep all the content: this is the final report, not a summary. Do not drop subsections, tables or rows.
- Render the tables as real tables, the pipeline as a simple box-and-arrow diagram, and the formulas as math.
- Anything marked [TODO ...] is missing information: show it as a visible yellow placeholder, do not guess.
- Audience: the course TA and graders. Formal, clear English.
- Title page: title, course, team number, the member table, date.
-->

# Egyptian Arabizi (Franco) to Egyptian Arabic Transliteration

**Natural Language Processing: Final Project Report (Fall 2026)**
Team # [TODO] · Kaggle competition: arabizi-nlp-f-26 · December 2026

| Role | Team Member | Student ID | Main Contributions |
|---|---|---|---|
| Student A | Alaa Haytham | 1220116 | EDA, noise analysis, document split, cleaning pipeline, metrics, dictionary baseline, evaluation and submission checker |
| Student B | Mazen Mohamed | 1220139 | Character BiLSTM + Luong attention, one-hot vs. trainable char embeddings, chunking/beam, char LM, BiLSTM error analysis |
| Student C | Mohammed Abdelrahman | [TODO: add ID] | Character and subword Transformers (Modern, Frontier, Diff-Conformer+CTC, mHC, ArabiziNet, BPE-2000/8000), L2R+R2L ensemble, anti-repetition guard, error analysis, predict.py & demo.py |
| Student D | Asmahan Ibrahim | 1220165 | Word-level models: char n-gram TF-IDF k-NN, el/b/l/w prefix joining, CBOW Word2Vec reranker, neural word tagger, fastText vs. random ablation, off-by-one pairing, word trigram LM + Viterbi combined system (d_combo_v3), word-level error analysis |

---

## 1. Project Pipeline — part (a)

The objective of this project is to transliterate Egyptian Arabizi (Franco) text into Egyptian Arabic script while preserving the original Egyptian dialect and meaning (e.g. `ana 3ayza aroo7 el gam3a` → `أنا عايزة أروح الجامعة`). In strict compliance with competition rules, all models, vocabularies, and embeddings were trained from scratch solely on the provided dataset (542,947 paired documents), with zero external data and zero pretrained weights. Every model was evaluated using one shared script (`src/metrics.py`) reporting Character Error Rate (CER, primary ranking metric), Word Error Rate (WER), and Exact Match.

```
dataset.csv (542,947 documents)
   │
   ▼
[1] EDA + split by document ID  →  train 75% / val 12.5% / test 12.5%
   │
   ▼
[2] Line pairing + cleaning (clean.py)  →  train_clean / val_clean / test_clean
   │
   ▼
[3] Feature extraction + 4 model families, built in parallel
      dictionary baseline (A) │ word-level k-NN / word2vec / tagger / LM (D)
      char BiLSTM + attention (B) │ char + subword Transformers (C)
   │
   ▼
[4] Development selection on one shared 20k val_clean sample → one-time internal test
   │
   ▼
[5] Final models retrained on all clean data (5.03M lines) → 5-model L2R + R2L ensemble
   │
   ▼
[6] Kaggle inference: chunking, already-Arabic pass-through, ensemble beam search,
    cross-scoring, official FAQ post-processing, submission checks → submission.csv
```

Our end-to-end pipeline is organized into five stages:

1. **Data Exploration, Splitting, and Cleaning:** Inspected 50,000 documents (442,847 line pairs) to measure noise patterns, split `dataset.csv` by a hash of the document ID (md5 % 8 → 75% / 12.5% / 12.5%) so lines from one document never leak across splits (checked: 0 shared IDs), and applied deterministic cleaning rules to create `train_clean.csv`, `val_clean.csv`, and `test_clean.csv`.
2. **Feature Extraction:** Implemented and compared six distinct feature representations across the team (word lookup counts, character 2–4 n-gram TF-IDF, CBOW Word2Vec, fastText/Char-CNN, one-hot characters, and trainable character/subword embeddings with positional and local convolutional features).
3. **Model Building and Development Selection:** Trained and compared four model families on the identical 20,000-row sample of `val_clean.csv` (seed 42): a dictionary + letter-rules baseline (Student A), word-level retrieval/reranking and tagging models (Student D), a character BiLSTM with Luong attention (Student B), and five character Transformer architectures combined into a bidirectional L2R+R2L ensemble (Student C).
4. **Final Testing and Error Analysis:** Evaluated the selected system once on the untouched internal test set (`test_clean.csv`: 3.20% CER, 8.54% WER, 36.16% Exact) and conducted categorized error analysis.
5. **Final Training and Submission:** Retrained the chosen Transformers on all clean data (train + val + test = 5,030,891 rows), added two subword (BPE) Transformers to the ensemble, and produced the Kaggle submission with `src/predict.py`, which applies the official test-set formatting rules. `src/demo.py` provides the interactive demo.

---

## 2. Data Preprocessing and Feature Extraction — part (b)

### 2.1 Exploratory Data Analysis and Cleaning (Student A)

**Split (src/split.py).** Each document is assigned to train / val / test by a hash of its ID *before* it is cut into lines. Documents whose Franco and Arabic sides have a different number of lines were dropped, because the lines cannot be paired (62,680 documents, about 11.5%). Result: 359,720 / 60,548 / 59,987 documents and 3,608,029 / 608,253 / 601,990 line pairs.

**EDA (src/eda_noise.py).** Before training, `src/eda_noise.py` audited 50,000 documents (442,847 aligned line pairs; 5,837 docs skipped due to mismatched line counts) and identified the main dataset characteristics:

- **Word-count mismatch:** 69.83% of lines (309,253 / 442,847) have different word counts in Franco vs. Arabic, because Arabic attaches clitics (ال، و، ب، ل) directly to stems while Franco often separates them.
- **Case, diacritics, and tatweel:** 58.20% of Franco lines contain uppercase letters; 24.95% of Arabic lines contain tashkeel (diacritics) and 2.10% contain tatweel.
- **Mixed digit scripts:** Among pure-digit tokens, 81.08% appeared as Western digits (0–9) in Arabic and 12.85% as Eastern Arabic-Indic digits (٠–٩), while 6.03% were spelled out as words.
- **Cross-script noise:** 7.89% of Arabic lines contained Latin letters (82.22% copied verbatim from Franco, such as URLs, html, pdf); 6.15% of Franco lines contained Arabic script.
- **Digits as letters:** in a study of 100k val lines, 89% of the digits in Franco are letters (2=ء/ق, 3=ع, 5=خ, 6=ط, 7=ح, 9=ص/ق) and only 11% are real numbers. Each document sticks to one digit style in its Arabic answer, and the Franco input gives no clue which one, so a model can only learn one consistent style.

**Cleaning (src/clean.py).** Using these findings, `src/clean.py` applies ordered cleaning rules after document-level splitting:

- **Text normalization:** NFKC normalization on Franco (0.08%), emoji removal on both sides (0.17%), collapsing repeated spaces (0.19%), and unifying digits to 0–9 during training so models do not randomly alternate between 0–9 and ٠–٩ (converted deterministically to ٠–٩ at test time, Section 5.3).
- **Copied English removal (Tip 3):** Removed English words appearing identically on both Franco and Arabic sides (952,774 copied words removed across 8.18% of lines), while keeping English words transliterated into Arabic letters (e.g., meeting → ميتينج).
- **Long-line rescue:** Train lines longer than 600 chars were split on sentence punctuation when both sides had matching sentence counts (110,381 long lines rescued into 695,107 sentence pairs). These lines were only 3.75% of lines but held 15.4% of all Franco characters, so dropping them would have lost a lot of good data. Val and test lines were never split.
- **Filtering rules:** Dropped lines with an empty side (0.09%), Arabic letters in Franco (6.46%), remaining Latin letters in Arabic (0.89%), length ratio outside [0.7, 2.0] (0.17%), or unsplittable train lines > 600 chars (0.11%).
- **Preserved linguistic signals:** Kept Arabizi numerals (2, 3, 5, 6, 7, 8, 9), apostrophes (`3'` = غ, `7'` = خ), Arabic tashkeel, tatweel, and all Alef/Yaa/Taa Marbouta forms (ا/أ/إ/آ, ي/ى, ة/ه) untouched to match the evaluation rules. Repeated letters were not squeezed.

All rule percentages of the full run were within about 0.3 points of what the EDA predicted, and 20 randomly chosen cleaned pairs were checked by hand (all correct).

| Split | Raw Lines In | Lines Kept | Kept % | Clean Rows Written |
|---|---|---|---|---|
| Train | 3,608,029 | 3,327,691 | 92.23% | 3,912,417 |
| Val | 608,253 | 562,236 | 92.43% | 562,236 |
| Test | 601,990 | 556,238 | 92.40% | 556,238 |
| **Total** | **4,818,272** | **4,446,165** | **92.28%** | **5,030,891** |

### 2.2 Feature Representations Compared (6 Representations)

Across our four team members, we implemented and evaluated six distinct feature representations (exceeding the minimum of three), all learned strictly from our training split:

| # | Feature Representation | Owner | Best val_clean CER | Main Observation |
|---|---|---|---|---|
| 1 | Word-level lookup counts + char rules | Student A | 12.58% | Fast on frequent words; fails on spelling variants and lacks sentence context. |
| 2 | Character 2–4 n-gram TF-IDF (k-NN) | Student D | 7.59% | Handles unseen Franco spellings; joining el/b/l/w prefixes cut CER from 12.22% to 7.59%. |
| 3 | From-scratch CBOW Word2Vec (100d) | Student D | 7.49% | Trained on 3.91M Arabic lines (298,481 vocab); ±2 context reranking improved R1 from 7.59% to 7.49%. |
| 4 | Char-CNN + Word Embeddings (Random vs. fastText) | Student D | 18.25% (50k) | Used in the word BiLSTM tagger; from-scratch fastText (18.61%) gave no gain over random init (18.25%). |
| 5 | One-hot character vectors | Student B | 13.81% (50k) | Zero OOV, but characters stay orthogonal with no shared phonetic similarity. |
| 6 | Trainable char / subword embeddings (+ RoPE / local conv / Arabizi char-type; BPE-2000 and BPE-8000 subwords) | Students B & C | 3.38% (Full) | Beat one-hot by −2.56% CER on Student B's 50k BiLSTM (11.25% vs. 13.81%) and yielded our best results in Transformers. |

### 2.3 Character-Level vs. Word-Level Findings

- **Spelling variation & OOV:** Because Franco has no fixed spelling (e.g., 3shan, 3ashan, ashan, 3shaan), word vocabularies explode with OOV variants, while character models use only ~145–322 symbols with zero OOV.
- **Data coverage:** Since 69.83% of lines have mismatched word counts, naive word alignment used only 1.11M of 3.91M lines; even after Student D's el/b/l/w prefix joining raised alignment to 2.66M lines (3.46M with off-by-one pairing), character Seq2Seq models still train on 100% of all 3.91M lines.
- **Accuracy gap:** Character Seq2Seq models use full-sentence context to resolve ambiguous letters (2→أ/ق, s→س/ص, t→ت/ط) and agreement, achieving 4.23% CER (BiLSTM) and 3.38% CER (Transformer ensemble) vs. 5.87% CER for our best word-level system (d_combo_v3, Section 3.2).

---

## 3. Model Architectures, Training Procedures, and Development Selection — part (c)

All development models were trained strictly on `train_clean.csv` and compared on the same 20,000-row sample of `val_clean.csv` (seed 42). Only the final submission models were retrained on all clean data, after every choice had been made (Section 5.2). Below is a summary of each teammate's models and training strategy.

### 3.0 Development-Set Selection Protocol

- **One shared evaluation sample:** 20,000 lines drawn once from `val_clean.csv` (`random_state=42`). Every model in Section 4 is scored on exactly these lines with `src/metrics.py`, so all numbers are directly comparable.
- **A second "raw" sample:** 20,000 lines from the *uncleaned* `val.csv`, prepared exactly like test-day input with the gold answers left uncleaned. It estimates the real test score and is about 1–2 CER points worse than the clean score.
- **Tuning data kept apart from the evaluation sample:** Transformers early-stop on a fast 2,000-line val subset; the BiLSTM early-stops on 5,000 val_clean lines; Student D tuned on 5,000 val_clean lines outside the 20k sample (seed 2026).
- **Internal test used once:** `test_clean.csv` was opened a single time, for the selected ensemble (5,000 lines; Section 4.3).

### 3.1 Dictionary Baseline (Student A — src/baseline_dict.py)

Counts aligned Franco-to-Arabic word pairs on the training lines whose two sides have the same number of words (28.5% of the 3,912,417 training lines), predicts the most frequent Arabic translation for seen Franco words (1,713,361 Franco words in the dictionary), and falls back to deterministic letter transliteration rules for unseen words (5.1% of val words). It trains in 2.5 minutes on a laptop and provides our non-neural reference point at 12.58% clean CER (45.63% WER, 6.82% Exact; 13.58% raw val CER).

Its main error types guided the other models: separated articles (`el mosa3da` → `الـ مساعدة` instead of gold `المساعدة`), unknown words garbled by weak letter rules (`2` is written ء but often means ق; s/ص, k/ق), and the writer's own spelling choices (`متقلقش` vs. `متقلقيش`).

**Shared tools built by Student A:**
- `src/metrics.py`: the single CER/WER/Exact scorer. Switching the edit distance to the `rapidfuzz` C library made scoring 20,000 lines take 0.39 s instead of 8.2 minutes, with identical scores on 48,000 checked distances.
- `src/evaluate.py`: scores any model on the two fixed samples (clean and raw) and appends one row to `results/experiments.csv`. On raw input, a line goes to the model only if it has more Latin than Arabic letters; mostly-Arabic lines (4.55% of raw val lines) are copied unchanged.
- `src/make_submission.py`: the first submission writer and checker (same row count, same IDs in the same order, no duplicates, no empty answers), later extended by Student C into `src/predict.py`.

### 3.2 Word-Level Retrieval, Word2Vec Reranking, and Word Tagger (Student D)

- **R1 — Char N-Gram TF-IDF k-NN (src/ngram_knn.py):** Retrieves top-5 Arabic candidates per Franco word via character 2–4 n-gram TF-IDF cosine similarity (k=5, min_sim=0.50). Joining separated clitics (el/b/l/w + word) expanded aligned training data from 1,114,875 to 2,664,631 lines and lowered CER from 12.22% to 7.59%.
- **R2 — Word2Vec Context Reranker (src/w2v_rerank.py):** Trains a 100-dim CBOW Word2Vec model on all 3.91M Arabic training lines (298,481 vocab) and rescores R1 candidates using log P(candidate|franco) + cosine(candidate, ±2 context), reaching 7.49% clean CER / 20.93% WER / 14.97% Exact (8.84% raw val).
- **Neural Word Tagger (src/word_tagger.py):** Concatenates word embeddings with a Char-CNN over each word's characters, runs a 256-dim sentence BiLSTM, and applies masked softmax over R1 candidates. On 50k lines, v2 (el-joined, fixed prior weight=1.0) improved v1 from 22.83% to 18.25% CER; initializing with from-scratch fastText gave 18.61% CER (no improvement over random init).

#### 3.2.1 Shared candidate list and unseen-word retrieval (src/d_candidates.py)

All Student D models translate word by word: every Franco token is replaced by exactly one Arabic word chosen from a short candidate list, so they differ only in how they choose. From each training line whose Franco and Arabic sides have the same number of tokens, token i of Franco is paired with token i of Arabic and the pairs are counted. For a Franco word f the 5 most frequent Arabic words a are kept with the prior

P(a | f) = count(f, a) / count(f).

About 5% of validation words never occur in training. Every known Franco word is represented by an L2-normalised TF-IDF vector of its character 2–4-grams (scikit-learn, analyzer=char_wb), with tfidf(t, w) = tf(t, w) · (log((1 + N) / (1 + df(t))) + 1). The k = 5 nearest known words are found by cosine similarity sim(u, v) = u·v / (‖u‖ ‖v‖), neighbours below a threshold τ are ignored, and the rest vote with score(a) = Σ_n sim(w, n) · P(a | n), renormalised to sum to 1. If no neighbour reaches τ, the baseline's letter rules are used, and tokens made only of digits and symbols (phone numbers, years) are copied unchanged. The same table feeds R1, R2, the tagger and the final system, which keeps every comparison fair.

#### 3.2.2 Problems faced and how each was solved

- **Only 28.5% of training lines were usable, and those were misaligned.** A word model needs word pairs, but only 1,114,875 of 3,912,417 training lines had equal word counts, and equal counts did not mean token i matched token i. Franco writes the article and one-letter prefixes as separate words (el gam3a, w kont) while Arabic attaches them (الجامعة، وكنت), so a line with a separate el only had equal counts when something else was shifted by one, and el was paired with its neighbour. The first neural tagger learned exactly this noise: its most frequent change was الـ → في (2,416 times) and its dev CER rose every epoch (22.6% → 29.3%). *Solution:* glue separable prefixes to the next token before pairing, identically in training and prediction (stored inside the candidate table, so the two can never disagree). Every prefix was measured on its own (R1, first 50k training lines, CER change): el −3.13 (usable lines 28.0% → 36.6%); w −2.86 more (→ 58.5%); b and l together bring the total to −7.0 (20.57% → 13.59%, 67.9% usable); be, wel and ll −0.56 more (72.4% usable). Joining f/fe/fel made it worse (+4.85), and ma, mesh, ya and 3a also hurt (+0.24 to +0.76). The rule that explains the table: prefixes that Arabic attaches (ال، و، ب، ل) must be glued; words that Arabic keeps separate (في، ما، مش، يا، على) must not be. On the full data, joining alone took R1 from 12.22% to 7.59% CER and from 45.1% to 21.1% WER, and separate الـ in the output fell from 43,168 to 122 (gold: 119), removing the baseline's main error type.
- **Lines whose word counts differ by one were still discarded.** *Solution (off-by-one pairing, pair1):* for these lines, every place where two Franco tokens could form one Arabic word (or one token two words) is tried; each option is scored by converting the Franco tokens with the letter rules and measuring their edit similarity to the Arabic words, ignoring hamza, ة/ه and ى/ي differences. The best option is kept only if the mean similarity is at least 0.7 (90% of truly aligned lines score above 0.72). This added 618,629 lines, so 3,464,030 training sentences (88.5% of all lines) are now used, for −0.63 CER at 50k lines.
- **Unseen words were guessed letter by letter.** The baseline's rules write ra9m as راصم and always map 2 to ء even when it stands for ق. *Solution:* the TF-IDF k-NN of 3.2.1. On the full data it answers 93% of unseen words and letter rules fall from 5.03% to 0.34% of all words (R1 12.55% → 12.22% before joining). Its known weakness: a neighbour can share the stem but not the affix (beekoon → يكون instead of بيكون), because shared prefix or suffix n-grams can outweigh the stem.
- **Numbers were turned into letters.** The letter rules wrote 504-835-3116 as خ04-قعخ-ع11ط, since Franco digits are letters. *Solution:* tokens with digits and no Latin letters are copied unchanged (all 243 lines that then differed from the baseline contained such a token; −0.03 CER).
- **A 2-word context window was too weak.** The word2vec reranker R2 changed only 1.4% of words, and its gains and losses almost cancelled (3,547 lines better, 2,977 worse); the context vectors pulled towards frequent short words (إلى → لـ 425 times, بعد → بعض 236). *Solution:* a word trigram language model with a Viterbi search over the whole line (3.2.3), plus a frequency correction (β) so the LM rewards words that fit the context instead of simply frequent words: about −0.68 CER, the second-largest single gain.
- **The tagger trusted noisy pairs more than the counts.** Tagger v1 learned its prior weight (it fell from 1.0 to 0.62) and used leave-one-out priors, both of which taught it to override the reliable counts. *Solution:* prior weight fixed at 1.0, no leave-one-out, early stopping on dev CER, and training on the joined (cleaner) pairs: 22.83% → 18.25% CER at 50k lines.
- **The full-data tagger did not fit in memory.** With every Franco word seen at least twice in the embedding table the model would have had 170M parameters (1.43M words). *Solution:* Franco words seen fewer than 20 times share one `<unk>` embedding (the char-CNN still reads their letters; 88% of training tokens stay covered), the Arabic output vocabulary is capped at 200,000 words, and batches are built on the fly from the CSV. This gave about 50M parameters, trained on a Kaggle T4 GPU.
- **The tagger was trained on an older candidate table.** After the table changed (more prefixes and pair1), tagger v2 was scoring candidates it had never been trained on. *Solution:* retrain it as v3 on the final table, including the off-by-one lines (3.46M sentences, 94.3M tokens, 52.2M parameters, 3.7 h on Kaggle). Alone it improved from 7.68% to 6.33% CER, and inside the final system it gave −0.09 more.
- **The k-NN search was slow.** A brute-force cosine search over 1.8M known words took about 400 s per 20,000 lines. *Solution:* each unique unseen word is searched once and its neighbour list is cached on disk; when only τ changes, answers are rebuilt from the saved neighbours instead of searched again, so a full 20k scoring run takes 8–10 minutes instead of 25.
- **Honest tuning.** The first tuning runs used lines from inside the official 20k evaluation sample, which would make the final score slightly optimistic. *Solution:* all final settings were re-chosen on a separate set of 5,000 val_clean lines that are not in the 20k sample (fixed seed 2026), and the internal test files were never opened. The chosen settings changed after the switch (β 0.5 → 1.0; tagger as a score term instead of an override), and the gain measured on the tuning lines (−0.09) reappeared unchanged on the 20k sample (−0.09 clean, −0.08 raw), which indicates no over-fitting.
- **Environment and infrastructure.** gensim has no prebuilt package for Python 3.14, so a separate Python 3.12 environment was used; the private repository needed a GitHub token stored as a Kaggle secret; and a run paused by the laptop sleeping later logged duplicate rows, which were removed after re-scoring every saved prediction file with `src/metrics.py`.

#### 3.2.3 Neural word tagger and the final combined system (src/word_tagger.py, src/d_lm.py, src/d_combo.py)

**Tagger.** Each Franco token w becomes x_w = [E_word(w) ; CNN(w)]: a 100-d trainable word embedding (random start, or fastText trained by us on the Franco column) concatenated with a character CNN (32-d character embeddings, 1-D convolutions of widths 2, 3 and 4 with 64 filters each, ReLU, max-pooling over the word, 192-d). A BiLSTM (256 units each direction) reads the sentence and its states are projected to q_i (128-d). Only the word's own candidates are scored, s(a) = q_i · e_a + b_a + log P(a | f), and P_tag(a) is the softmax of s over the candidates (a softmax over the Arabic vocabulary masked to the candidate list). Training minimises −log P_tag(gold) on aligned pairs; e_a and b_a start at zero, so an untrained candidate falls back to its prior.

**Language model.** A word trigram model with interpolated Kneser-Ney smoothing was trained on the Arabic column of all training lines (124.6M tokens, 552,805-word vocabulary, 58.1M trigram types, discounts D3 = 0.836 and D2 = 0.752):

P_KN(w | u, v) = max(c(u, v, w) − D3, 0) / c(u, v) + (D3 · N1+(u, v, •) / c(u, v)) · P_KN(w | v),

with the same recursion down to the unigram continuation probability (probabilities were checked to sum to 1 for every history).

**Combined score and Viterbi search.** Every candidate a at position i receives

S_i(a) = log P(a | f_i) + λ_LM · [log P_LM(a | a_{i−2}, a_{i−1}) − β · log P_uni(a)] + λ_w2v · cos(v_a, c_i) + λ_tag · log P_tag(a),

where c_i is the word2vec context vector of R2. The best candidate sequence for the whole line is found by dynamic programming over the candidate lattice, with the last two chosen words as the state: V_i(a_{i−1}, a_i) = max over a_{i−2} of [V_{i−1}(a_{i−2}, a_{i−1}) + S_i(a_i)]. The −β · log P_uni term removes part of the plain word frequency (β = 1 gives a PMI-like score), so the LM favours words that fit their neighbours rather than common words. With all weights at 0 the system reduces exactly to R1, and with only λ_w2v = 1 to R2, which served as correctness checks. Final settings: λ_LM = 0.6, β = 1.0, λ_w2v = 1.0 (±2 words), λ_tag = 1.5 (tagger v3), k-NN k = 5, τ = 0.6.

#### 3.2.4 Tuning, feature experiment and final word-level results

Tuning used only the 5,000 separate val_clean lines described above. The grid covered λ_LM ∈ {0.25, 0.35, 0.5, 0.6, 0.75}, β ∈ {0.25, 0.5, 0.75, 1.0}, λ_w2v ∈ {0, 1}, λ_tag ∈ {0.25 … 2.0}, τ ∈ {0.3 … 0.7} and the pair1 threshold ∈ {0.6, 0.7, 0.8}. The top of the grid is flat (5.774–5.79% for λ_LM 0.5–0.6 and λ_tag 1–2), so the best point was taken by a fixed rule rather than by chasing 0.01-point differences that are within noise. Approximate contribution of each step on the tuning lines: final table with more prefixes and pair1 −0.75; trigram LM + Viterbi −0.68; tagger as a score term −0.12; retrained tagger v3 −0.09; τ = 0.6 −0.04.

**Feature experiment (fastText vs. random word embeddings).** Same tagger, same 50k lines, same seed; only the starting word embeddings differ: random 18.25% CER / 47.07% WER vs. fastText (trained by us on the Franco column) 18.61% / 47.29%. fastText builds each word vector from its character n-grams, so it gives spelling variants similar vectors, but the tagger's char-CNN already reads every word's letters and the candidate prior already decides most words, so it adds no new information; the tagger's real limitation was the noisy word pairs, not the word representation.

| Student D model (all training data) | Clean CER | Clean WER | Clean EXACT | Raw CER | Raw WER | Raw EXACT |
|---|---|---|---|---|---|---|
| Baseline dictionary (Student A, reference) | 12.58% | 45.63% | 6.82% | 13.58% | 45.76% | 6.78% |
| R1 n-gram k-NN, no prefix joining | 12.22% | 45.14% | 6.97% | 13.25% | 45.30% | 6.91% |
| R1, joined el/b/l/w | 7.59% | 21.12% | 14.46% | 8.94% | 22.72% | 13.34% |
| R2 Word2Vec rerank, joined el/b/l/w | 7.49% | 20.93% | 14.97% | 8.84% | 22.54% | 13.67% |
| Neural tagger v2 (table el/b/l/w) | 7.68% | 20.05% | 17.57% | 9.00% | 21.67% | 16.03% |
| Neural tagger v3 (final table + off-by-one lines) | 6.33% | 17.62% | 20.18% | 7.79% | 19.46% | 18.39% |
| d_combo (LM + Viterbi + w2v + tagger v2) | 5.96% | 17.13% | 21.75% | 7.43% | 19.02% | 19.96% |
| **d_combo_v3 (LM + Viterbi + w2v + tagger v3)** | **5.87%** | **16.81%** | **22.14%** | **7.35%** | **18.72%** | **20.36%** |

**Selection among the word-level models:** d_combo_v3 has the lowest CER (the ranking metric) on both the clean and raw samples and is also the best on WER and exact match; it more than halves the baseline's character error rate (12.58% → 5.87%, −53%) and triples its exact-match rate. Its cost is size: it needs about 7 GB of RAM (candidate table, k-NN index, language model, word2vec and tagger).

### 3.3 Character-Level BiLSTM with Luong Attention (Student B — src/bilstm_attn.py, src/train_bilstm.py)

- **Architecture & training:** 2-layer BiLSTM encoder and 2-layer LSTM decoder with general Luong attention, writing the Arabic line character by character. Trained with Adam, ReduceLROnPlateau (factor 0.5), label smoothing 0.05, and early stopping on the CER of 5,000 val_clean lines.
- **Feature ablation (Task #19):** On 50k lines (2×256), trainable character embeddings (11.25% CER) beat frozen one-hot character inputs (13.81% CER) by −2.56% CER.
- **Full-data scaling & decoding:** Scaled to 2×512 on all 3.91M lines (5 epochs): 5.17% greedy CER. Adding punctuation-aware chunking (max_src_len=300, addressing 7.85% CER on lines > 600 chars) dropped CER to 4.86%, and beam=4 decoding achieved 4.66% clean CER / 11.95% WER / 26.94% Exact (6.47% raw val).
- **Longer training (best BiLSTM):** Resuming training for epochs 6–10 at learning rate 5e-4 brought the model, with chunking and beam=4, to **4.23% clean CER / 10.89% WER / 29.63% Exact** (5.96% raw val CER).
- Student B also built a 5-gram Arabic character LM rescorer (`src/char_lm.py`). [TODO: Student B, add its result if measured, and any extra BiLSTM details.]

### 3.4 Character-Level Seq2Seq Transformers and Bidirectional Ensemble (Student C)

Student C implemented a unified PyTorch character Transformer framework (`src/char_transformer.py`, `src/train_char_transformer.py`, `src/ensemble_decode.py`) using dynamic token-bucket batching, bfloat16 mixed precision, KV-cached decoding, EMA weight averaging (decay=0.999), and top-K checkpoint averaging.

- **Controlled 50k Architecture Bake-Off:** Before full-scale training, we benchmarked five architectures under the same 50k split and ~8M parameter budget (d_model=256, 4+4 layers, 15 epochs, greedy): (1) Modern Transformer (RoPE + SwiGLU + RMSNorm: 7.75% CER); (2) Frontier (Gated Attention SDPA(Q,K,V)⊙σ(W_g x) + Canon-1D local depthwise conv + Layer-1 Value Residuals: 7.32% CER, best WER 18.54% & Exact 14.69%); (3) Diff-Conformer+CTC (Differential Attention subtracting two softmax maps to cancel attention noise + Conformer conv + 0.15× auxiliary encoder CTC loss: 7.17% CER); (4) mHC (4-stream Sinkhorn-Knopp Birkhoff Manifold-Constrained Hyper-Connections + multi-scale phonetic stem: 7.09% CER, best single CER); and (5) ArabiziNet (custom fusion adding 10-role Arabizi char-type embeddings: 7.55% CER, which trailed because it trained with half the optimizer steps and stacked redundant local convs). Text-only CSV CER-MBR over 4 of these models dropped CER to 6.56% (−0.53% below the best single model).
- **Full 3.91M Models (L2R + R2L Diversity):** Since mHC ran ~2× slower per epoch for only a 0.08% edge over Diff-Conformer, we scaled three complementary 44–50M architectures (d_model=512, 6+6 layers, 8 heads, FFN=2048, AdamW, cosine LR schedule with warm-up, label smoothing 0.05, dropout 0.1) on all 3,912,417 training lines: (1) modern_512 (L2R, 43.92M, 8 epochs + EMA + avg3: 3.56% CER beam=5); (2) diff_conformer_512 (L2R + 0.15× CTC, 49.67M, 6 epochs + EMA: 3.68% CER beam=5); and (3) frontier_512_r2l (48.98M, 6 epochs + EMA, trained Right-to-Left on reversed Arabic targets so it generates backwards from the sentence ending: 3.57% greedy / 3.49% beam=5 — our #1 single model).
- **Anti-Repetition Guard & Beam Search:** Error analysis on greedy modern_512 revealed 60 infinite character repetition loops (e.g., ياااا...) causing 6.6% of all edits. Adding a vectorized GPU anti-repetition guard calibrated on gold val_clean.csv (max_repeat_char=10, no_repeat_ngram=20) with beam=5 cut CER from 3.97% to 3.81% (−5,700 edits).
- **Bidirectional Cross-Scoring Ensemble:** Each model generates top-5 beam candidates (reversing R2L outputs back to normal order), yielding up to 15 unique candidates per line. All 3 models then cross-score every candidate in parallel via teacher forcing (masking `<unk>` so disjoint 145-char and 322-char vocabularies score fairly). Sweeping over all 202,456 candidates showed weighted bidirectional log-prob selection (w=[1.0, 0.5, 1.5], no MBR) outperformed equal weights and CER-MBR, achieving 3.381% CER, 8.73% WER, and 35.91% Exact Match.
- **Subword (BPE) Transformers:** two `modern` models that read and write BPE subword pieces instead of single characters, with vocabularies learned from scratch on our data: `bpe8k_modern_512` (BPE-8000, d=512, 8 heads, 6+6 layers, 56.0M parameters) and `bpe2k_modern_768` (BPE-2000, d=768, 12 heads, 6+6 layers, 103.8M parameters, our largest model). Subword units let the model see common letter groups and short words as one piece, so they make different mistakes from the character models, which makes them useful ensemble members. Thanks to the `<unk>`-masked cross-scoring above, character and subword models can score each other's candidates. [TODO: Student C, add their training settings and validation scores, if measured.]

---

## 4. Evaluation and Error Analysis — part (d)

### 4.0 Metrics

- **CER** = total character edits (insertions + deletions + substitutions, Levenshtein distance) needed to turn the predictions into the gold answers, divided by the total number of gold characters. It is computed over the whole sample (corpus level), so long lines weigh more.
- **WER** = the same, counted on words.
- **Exact Match** = percentage of lines predicted perfectly.
- Lower is better for CER and WER; higher is better for Exact Match. All numbers below come from `src/metrics.py` and are logged in `results/experiments.csv`.

### 4.1 Controlled 50k Experiments (val_clean.csv, 20,000 rows)

| Owner | Model / Experiment | Configuration / Features | CER | WER | EXACT |
|---|---|---|---|---|---|
| Student D | word_tagger_50k v1 | Char-CNN + random word emb | 22.83% | 56.23% | 2.50% |
| Student D | word_tagger_50k v2_ft | Char-CNN + fastText (ours) + el-join | 18.61% | 47.29% | 3.60% |
| Student D | word_tagger_50k v2 | Char-CNN + random word emb + el-join | 18.25% | 47.07% | 3.54% |
| Student B | bilstm_v1_50k_onehot | 2×256 BiLSTM, frozen one-hot chars | 13.81% | 27.74% | 10.77% |
| Student B | bilstm_v1_50k_trainable | 2×256 BiLSTM, trainable char emb | 11.25% | 23.86% | 12.67% |
| Student C | transformer_50k_modern | 7.58M, RoPE + SwiGLU + RMSNorm (beam=1) | 7.75% | 20.27% | 12.52% |
| Student C | bakeoff_50k_arabizinet | 8.13M, fused + 10-role CharType (4.2k steps) | 7.55% | 19.39% | 13.83% |
| Student C | bakeoff_50k_frontier | 8.40M, Canon-1D + GatedAttn + ValRes | 7.32% | 18.54% | 14.69% |
| Student C | bakeoff_50k_diff_conformer | 8.21M, DiffAttn + Conformer + 0.15 CTC | 7.17% | 18.68% | 14.29% |
| Student C | bakeoff_50k_mhc | 8.08M, 4-stream Birkhoff mHC | 7.09% | 18.57% | 14.56% |
| Student C | ensemble_50k_4model_mbr | CSV CER-MBR over 4 archs | 6.56% | 17.85% | 15.12% |

### 4.2 Full 3.91M-Row Model Comparison (val_clean.csv, 20,000 rows)

| Owner | Model & Decoding | CER | WER | EXACT |
|---|---|---|---|---|
| Student A | baseline_dict (word lookup + letter rules) | 12.58% | 45.63% | 6.82% |
| Student D | ngram_knn (R1, no prefix join) | 12.22% | 45.14% | 6.97% |
| Student D | ngram_knn (R1, join el/b/l/w) | 7.59% | 21.12% | 14.46% |
| Student D | w2v_rerank (R2, CBOW 100d, join el/b/l/w) | 7.49% | 20.93% | 14.97% |
| Student D | word_tagger v3 (final table + off-by-one) | 6.33% | 17.62% | 20.18% |
| Student D | d_combo_v3 (LM + Viterbi + w2v + tagger v3) | 5.87% | 16.81% | 22.14% |
| Student B | bilstm_full_512 (Ep 5, greedy) | 5.17% | 12.53% | 26.37% |
| Student B | bilstm_full_512 (Ep 5, chunk=300, greedy) | 4.86% | 12.27% | 26.37% |
| Student B | bilstm_full_512 (Ep 5, chunk=300, beam=4) | 4.66% | 11.95% | 26.94% |
| Student B | bilstm_full_512 (Ep 10, chunk=300, beam=4) | 4.23% | 10.89% | 29.63% |
| Student C | modern_512 Ep 4 (L2R, greedy) | 3.97% | 9.96% | 32.25% |
| Student C | modern_512 Ep 4 (L2R, beam=5 + anti-rep) | 3.81% | 9.79% | 32.58% |
| Student C | diff_conformer_512 Ep 6 (L2R+CTC, greedy / beam=5) | 3.76% / 3.68% | 9.70% / 9.57% | 32.16% / 32.58% |
| Student C | modern_512 Ep 8 + EMA + avg3 (L2R, beam=5) | 3.56% | 9.18% | 34.30% |
| Student C | frontier_512_r2l Ep 6 + EMA (R2L, greedy / beam=5) | 3.57% / 3.49% | 9.13% / 8.99% | 34.90% / 35.07% |
| Student C | 2-Model Ensemble (modern L2R + frontier R2L, w=[1.0, 1.2]) | 3.384% | 8.73% | 35.98% |
| Student C | **3-Model Ensemble (w=[1.0, 0.5, 1.5], beam=5, UNK-fair argmax)** | **3.381%** | **8.73%** | **35.91%** |

### 4.3 Ensemble Reranking Ablation & Untouched Internal Test Set (test_clean.csv)

| Split / Configuration | Weights [Mod, Diff, Fro-R2L] | Selection Mode | CER | WER | EXACT |
|---|---|---|---|---|---|
| val_clean (20k) — pre-fix temp=1.0 | [1.2, 1.0, 1.3] | MBR (t=1.0) | 3.410% | 8.98% | 33.40% |
| val_clean (20k) — CSV-MBR top-1 | [1.2, 1.0, 1.3] | CSV-MBR | 3.470% | 8.98% | 34.93% |
| val_clean (20k) — UNK-fair MBR | [1.2, 0.6, 1.4] | MBR (t=0.05) | 3.384% | 8.77% | 35.76% |
| val_clean (20k) — Final Selected | [1.0, 0.5, 1.5] | Bidirectional Argmax | 3.381% | 8.73% | 35.91% |
| test_clean (5k, untouched, one-time) | [1.0, 0.5, 1.5] | Bidirectional Argmax | 3.20% | 8.54% | 36.16% |

On the completely untouched internal test split (`test_clean.csv`, 5,000 rows), our selected 3-model ensemble achieved 3.20% CER, 8.54% WER, and 36.16% Exact Match: as good as on the dev set, so the dev-set choices did not overfit.

### 4.4 Error Analysis

Running `src/error_analysis.py` on the final ensemble's 20,000 `val_clean.csv` predictions (3,396,037 gold characters; 114,805 total edits; 7,181 exact matches) categorized the 12,819 non-exact rows as follows:

| Category | Wrong Rows | % of Errors | Share of Edits | Description |
|---|---|---|---|---|
| lexical_major | 7,936 | 61.9% | 87.8% | Larger phonetic, dialectal, or paraphrase difference (3+ edits) |
| minor_char_1_2 | 3,192 | 24.9% | 4.2% | Minor 1–2 char phonetic/spelling diff (ق/ك, ض/د, ذ/ز, vowel) |
| hamza_alef_only | 590 | 4.6% | 0.9% | Hamza / Alef form difference only (أ/إ/آ vs. ا) |
| diacritics_only | 417 | 3.3% | 0.7% | Arabic tashkeel / tatweel difference only |
| whitespace_punct | 341 | 2.7% | 0.5% | Whitespace or punctuation difference only |
| digits_numbers | 171 | 1.3% | 3.2% | Numeric digits mismatch (digits vs. spelled numbers) |
| taa_yaa_only | 128 | 1.0% | 0.2% | Taa Marbouta / Yaa difference only (ة vs. ه, ى vs. ي) |
| length_truncation | 44 | 0.3% | 2.7% | Severe length mismatch / truncation (down from 6.6% pre-guard) |

Key observations from error inspection:

- **Orthography & length errors are minimal:** Hamza/Alef (0.9%), diacritics (0.7%), whitespace/punctuation (0.5%), and Taa Marbouta/Yaa (0.2%) account for only 2.3% of total edits (~0.08% CER). Student B's BiLSTM analysis similarly highlighted Alef/Hamza (ا→أ/إ) and emphatic pairs (ص/س, ط/ت), plus steep long-line decay (7.85% CER on 601+ chars) solved by chunking and RoPE Transformers.
- **Dataset noise & paraphrase ceiling:** Inspecting the top-10 highest-edit rows showed that the largest remaining penalties come from dataset noise and dialect-vs-MSA paraphrasing: e.g., row 17743 (1,047 edits) where our model faithfully wrote Egyptian 'قبل ما أبدأ، دعني أشير إن ده أفضل موقع' while gold paraphrased into MSA 'قبل أن أبدأ، دعني أشير إلى أن هذا هو أفضل موقع'; row 9668 (357 edits) where the model transliterated the 1808 paragraph accurately while gold was a completely unrelated text; and row 11270 (343 edits) where Franco contained pure English prose paired with an Arabic translation.
- **Raw-input acronym rescue:** On raw `val.csv`, error inspection caught already-Arabic paragraphs containing stray English acronyms (such as EEAC) that had been fed to the Franco encoder; updating `is_already_arabic()` to pass through lines with ≥75% Arabic characters rescued 73 lines and reduced raw val CER from 6.03% to 5.56%.

**Word-level error analysis (Student D, src/d_analysis.py).** The character errors of the word-level system were split into buckets that add up exactly to its CER (R2 on the 20,000 val_clean rows; the full-data tagger in brackets):

| Error bucket | CER points | Share of all errors |
|---|---|---|
| (a) Gold word not among the candidates | 0.61 (0.63) | 8.2% (8.2%) |
| (b) Gold among the candidates, wrong one chosen | 0.78 (0.57) | 10.4% (7.5%) |
| (c) Unseen Franco word (k-NN / rules) | 0.87 (0.90) | 11.6% (11.7%) |
| (d) Line's word segmentation differs from gold | 4.99 (5.34) | 66.6% (69.5%) |
| (e) Spelling variant only (hamza, ة/ه, ى/ي) | 0.13 (0.13) | 1.8% (1.7%) |
| (f) Punctuation / spacing | 0.11 (0.11) | 1.5% (1.5%) |

- **Segmentation is the dominant error:** lines whose word segmentation differs from gold are 33% of rows but 48% of gold characters (they are long), with 10.3% CER inside them against 4.85% on matched lines. Within them the causes are very long lines that cannot be aligned (1.73 points), prefixes still written as separate words (be nseb → بنسبة, wel shoroot → والشروط, which the be/wel/ll joins then fixed), and gold sentences that are looser translations than a word-for-word transliteration.
- **Word-level ceiling:** even on well-aligned lines the correct Arabic word is among the candidates for only 93.4% of words; a word-level system cannot output a word it never saw paired in training, so these errors cannot be fixed by choosing better.
- **Choosing is no longer the main problem:** bucket (b) is only about 10% of errors, and the tagger reduces it further (0.78 → 0.57), which is why it has the best WER and exact match of the single word-level models. The tagger wins on short and medium lines (below 40 tokens) and loses on very long ones (80+ tokens: 10.67% vs. 9.69%); its most frequent correct changes are context choices such as بعد ↔ بعض and عشان → لأن.
- **Character-level vs. word-level:** the two largest error sources of the word-level system, segmentation mismatch (about 67%) and candidates missing from the list (about 8%), are structural limits of translating word by word: the model must pair Franco words with Arabic words and can only write words it has seen. A character-level sequence-to-sequence model has neither limit, since it never aligns words and can generate unseen words letter by letter. This explains with numbers why the best word-level system (5.87% CER) remains behind the character Transformers, and supports choosing character-level representations for the final system.

### 4.5 Kaggle Leaderboard (hidden test set)

| Submission | Kaggle CER |
|---|---|
| 4-model ensemble (modern, diff_conformer, frontier R2L, bpe8k), full-data models | 0.01897 |
| **Final 5-model ensemble (Section 5.2)** | **[TODO: final score]** |

[TODO: one sentence on why the Kaggle CER is lower than our internal CER, if the TA explained how Kaggle computes it.]

---

## 5. Final Model Selection and Submission Pipeline — part (e)

### 5.1 Selection on the development set

On the development set we selected the **3-Model Bidirectional Character Transformer Ensemble**: modern_512_ep8 (L2R, w=1.0), diff_conformer_512 (L2R+CTC, w=0.5), and frontier_512_r2l (R2L, w=1.5), decoded with beam=5, the anti-repetition guard, and UNK-fair bidirectional log-prob reranking.

- **Best overall accuracy & generalization:** Achieved our lowest CER on both `val_clean.csv` (3.381% CER, 8.73% WER, 35.91% Exact) and the untouched `test_clean.csv` (3.20% CER, 8.54% WER, 36.16% Exact), beating every single model (−0.11% below frontier_512_r2l and −0.85% below the best BiLSTM).
- **Why weaker models were excluded from voting:** We intentionally excluded the best word-level system (d_combo_v3, 5.87% CER) and the BiLSTM (4.23% CER) from the final ensemble vote, because combining models with substantially higher error rates dilutes ensemble accuracy.
- **Character-level generation:** unlike the word-level models, it can write unseen words, join or split words freely (`el gam3a` → `الجامعة`), and use the whole sentence as context (Section 4.4).

### 5.2 Final submission system (5-model ensemble)

For the Kaggle submission, the chosen Transformers were **retrained on all clean data** (train + val + test = 5,030,891 rows, files `*_full5m_best.pt`) with the settings already chosen on the dev set, because more data helps and no further choices needed the dev set. The two **subword (BPE) models** were added, as they make different errors from the character models:

| # | Checkpoint | Arch / Units / Direction | Scale | Weight |
|---|---|---|---|---|
| 1 | bpe2k_modern_768_l2r_full5m_best.pt | modern / BPE-2000 / L2R | 103.8M (d=768, 12 heads, 6+6 layers) | 3.0 |
| 2 | frontier_512_r2l_full5m_best.pt | frontier (Gated Attn + Canon-1D + V_1) / Char / R2L | 49.0M (d=512, 8 heads, 6+6 layers) | 2.0 |
| 3 | modern_512_full5m_best.pt | modern (RoPE + SwiGLU + RMSNorm) / Char / L2R | 43.9M (d=512, 8 heads, 6+6 layers) | 1.0 |
| 4 | bpe8k_modern_512_full5m_best.pt | modern / BPE-8000 / L2R | 56.0M (d=512, 8 heads, 6+6 layers) | 0.3 |
| 5 | diff_conformer_512_full5m_best.pt | diff_conformer (Diff Attn + Conformer + CTC) / Char / L2R | 49.7M (d=512, 8 heads, 6+6 layers) | 0.2 |

Total: about 302M parameters. A higher weight means that model's score counts more when the ensemble picks the final answer. Adding the subword models improved the Kaggle score over the 4-model submission (0.01897 → [TODO: final score], Section 4.5).

**How the weights were chosen.** The final weights keep the pattern found by the weight sweep on the dev set (Section 4.3), where the R2L model received the largest weight and diff_conformer the smallest: among the three character models the order stays the same (dev: frontier R2L 1.5, modern 1.0, diff_conformer 0.5; final: 2.0, 1.0, 0.2). The R2L model writes the Arabic backwards, so its errors differ most from the L2R models', which makes it the most useful second opinion. The new BPE-2000 model, our largest model (103.8M parameters), received the highest weight (3.0), while the BPE-8000 model received only a small weight (0.3). Because the full5m models were also trained on the val and test splits, these final weights could not be measured on our own dev set.

[TODO: keep the ONE sentence below that matches what Student C actually did, and delete the other two:
(A) "The weights were tuned on a held-out set of [N] lines before the models were retrained on all data."
(B) "The weights were chosen by comparing several Kaggle submissions; this combination scored best ([score] vs. 0.01897 for the 4-model ensemble)."
(C) "The weights were set by hand from the dev-set results above, giving the strongest and most different models the largest weights."]

### 5.3 Inference and official formatting (src/predict.py)

- **Input handling:** In the Kaggle test file each of the 5,668 documents is one row. Long documents are cut into pieces of at most 550 characters at sentence ends (falling back to word boundaries), which gave 22,090 pieces; the pieces are translated and joined back, so each answer stays one row. The Franco input is cleaned with the same `clean_franco_input()` used in training, and lines that are already mostly Arabic (≥75% Arabic letters) are copied unchanged.
- **Official test-set formatting compliance:** Our submission CLI (`src/predict.py`) applies deterministic test-time post-processing matching all official FAQ rules: (a) converting Western digits 0–9 to Arabic-Indic ٠–٩ while keeping decimal '.' unchanged (2026 → ٢٠٢٦, 3.75 → ٣.٧٥, 1,250,000 → ١،٢٥٠،٠٠٠), (b) mapping % → ٪, ? → ؟, , → ،, and ; → ؛ while keeping single/double quotes unchanged, (c) preserving tashkeel, tatweel, and Alef/Yaa/Taa Marbouta forms, and (d) splitting multi-line documents on '\n' and restoring exact blank lines and per-line leading/trailing spaces, followed by automated checks for row count, ID alignment, zero duplicates, and zero remaining Western digits or ASCII punctuation.
- **Compute:** inference runs on Kaggle's two free T4 GPUs, each translating a length-balanced half of the test set, merged back in `sample_submission.csv` order (the 4-model run took about 4 h 15 min).

### 5.4 Working Demo (src/demo.py)

An interactive Gradio and CLI demo (`src/demo.py`) wraps the same warm-loaded models and post-processor for live sentence transliteration during the discussion. Example: `ana 3ayza aroo7 el gam3a` → `أنا عايزة أروح الجامعة`. It also runs on a laptop CPU, in a few seconds per sentence.

```
pip install torch gradio rapidfuzz pandas
python -X utf8 src/demo.py \
    --checkpoints bpe2k_modern_768_l2r_full5m_best.pt modern_512_full5m_best.pt \
                  bpe8k_modern_512_full5m_best.pt diff_conformer_512_full5m_best.pt \
    --weights 3.0 1.0 0.3 0.2 \
    --r2l-checkpoints frontier_512_r2l_full5m_best.pt --r2l-weights 2.0 \
    --beam-size 5
```

Then open http://127.0.0.1:7860. [TODO: add a demo screenshot.]

**Final models (public link):** [TODO: Google Drive link to the 5 `.pt` files]
