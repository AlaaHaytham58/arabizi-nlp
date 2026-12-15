# Student D learning notes (task #9 + README model)

Goal: turn a Franco line (`ana 3ayza aroo7 el gam3a`) into Arabic (`أنا عايزة أروح الجامعة`).
Both of my models work **word by word**: for each Franco word, pick one Arabic word.
Person B and C work **character by character**; my results answer "is char-level better than word-level?"

## 0. What "word-level" means here (shared by both models)
1. Tokenize like the baseline: `franco_tokens()` / `arabic_tokens()` from src/baseline_dict.py
   (lower case, punctuation as its own word). Import them, do not copy-edit them.
2. Training pairs: only lines where Franco and Arabic have the **same number of words** (~30% of lines,
   still ~1.1M lines on full train). Word i of Franco <-> word i of Arabic.
3. Every Franco word gets one Arabic word, then join with spaces and `detok()`.
   A word-level model can only output Arabic words it saw in training. For an unknown Franco word it needs a
   **fallback** (e.g. the baseline's letter rules `rule_translit`), so no line is ever empty.
4. Known weak spot: `el gam3a` (2 Franco words) -> `الجامعة` (1 Arabic word). Lines like that are not in
   training, and at test time we output two words. Could be fixed later with a small "join ال" rule.

## 1. Task-sheet model: BiLSTM tagger with char-CNN + fastText word vectors
Think of it like part-of-speech tagging, but the "tag" of each Franco word is its Arabic word.

**a) Turning one Franco word into a vector (two parts, glued together):**
- **Word embedding:** a lookup table, one learned vector (e.g. 100 numbers) per known Franco word.
  - *Random* start: the vectors begin random and are learned during training.
  - *fastText* start: we first train fastText (gensim `FastText`) on the **Franco column of our train data**
    (allowed: our data). fastText learns a vector for every character n-gram (`3ay`, `ayz`, ...) and adds them up,
    so similar spellings (`3ayza`, `3ayzaa`, `aayza`) get similar vectors, and even a new word gets a vector.
  - Task #21 = compare these two starts on the same model.
- **Char-CNN:** look at the letters of the word. Each letter -> small vector; a 1-D convolution slides windows of
  2-4 letters over the word (like learned n-gram detectors); max-pooling keeps the strongest signal ->
  one fixed-size vector. This helps with spelling variants and unknown words (`7` = ح, `sh` = ش ...).

**b) Reading the sentence:** a **BiLSTM** runs over the word vectors left->right and right->left, so each
word's output also knows its neighbours. Example: `ana 3ayza` (a woman speaking) makes `عايزة` more likely
than `عايز`; `ya` before a name is `يا`, not `ي`. Context helps when one Franco spelling has several Arabic words.

**c) Choosing the Arabic word (the output design):** a linear layer + softmax gives a score for Arabic words.
Options:
1. Softmax over the **whole Arabic vocabulary** (top-K frequent, e.g. 50k words). Simple but slow and it can
   pick a totally unrelated word.
2. **Candidate-restricted softmax:** same output layer, but for each Franco word only its *candidates* are allowed
   (Arabic words it was paired with in training, plus n-gram neighbours for unknown words, see section 2).
   Everything else is masked out. Much easier problem: usually choose between 1-5 words.
3. Per-word char decoder (generate the Arabic word letter by letter). Can produce new words, but that is
   basically Person B's model, so we skip it.

**Recommendation for the tagger: option 2** (full-vocab output layer, masked to candidates; letter-rule
fallback when there are no candidates). Reasons: much higher accuracy for the same size, cheap on CPU for
`--quick` runs, never outputs a crazy word, and it reuses the candidate list from model R1.
Training loss = cross-entropy on the gold Arabic word; early stopping on dev CER (task #17).

## 2. README model: char n-gram TF-IDF + nearest neighbour, then word2vec reranker
A lighter, mostly non-neural pipeline in two steps: **make candidates**, then **pick one using context**.

**Step 1 - candidates (R1).**
- From the aligned training pairs, count `franco word -> Arabic word` (like the baseline, but keep the
  **top 5** Arabic words with their counts, not just the top 1).
- Seen Franco word -> its top-5 list (with probability = count / total).
- **Unseen** Franco word (~5% of val words with full data): represent every known Franco word by its
  **TF-IDF char n-grams** (scikit-learn `TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4))`).
  TF-IDF = n-grams that are common in this word but rare overall get more weight.
  Find the **nearest neighbours** (cosine similarity, `NearestNeighbors`) among known words:
  `3ayzaaa` -> `3ayza`, `3ayzah`. Their Arabic words become the candidates.
  (Option: a classifier over n-gram features instead of k-NN; with ~1M possible Arabic words k-NN is simpler.)
- Still nothing good (low similarity)? -> letter-rule fallback.

**Step 2 - word2vec reranker (R2).**
- Train gensim `Word2Vec` on the **Egyptian (Arabic) column of our train data**. It learns that words used in
  similar contexts have similar vectors (`الجامعة` near `الكلية`).
- For each word position: context vector = average vector of the neighbouring words' best candidates
  (e.g. 2 left + 2 right). Score of a candidate =
  `log P(candidate | franco word) + λ · cosine(candidate, context)`; pick the highest.
  λ is tuned on dev (λ = 0 is exactly "top-1 dictionary", so we can see what the reranker adds).
- Why Arabic side: the candidates are Arabic, so we need Arabic vectors to compare them with Arabic context.

## 3. How the two models differ, and what they can share
| | R1+R2 (n-gram + word2vec) | Task-sheet BiLSTM tagger |
|---|---|---|
| Type | counts + k-NN + simple scoring | neural network, trained end to end |
| Features | TF-IDF char n-grams, word2vec (Arabic) | char-CNN, fastText (Franco) or random embeddings |
| Context | small window, fixed formula | whole sentence, learned by the BiLSTM |
| Training cost | minutes on CPU | GPU for full data |
| Unknown words | n-gram neighbours | char-CNN + fastText n-grams, but output still from candidates |

**Shared parts (build once, in my own file, used by both):**
- tokenization + aligned word pairs (from baseline_dict.py functions),
- the **candidate list** (top-5 table + TF-IDF k-NN for unknown words + letter-rule fallback),
- the evaluation path (evaluate.py) and the predict() wrapper.
So R1 is also the first half of the tagger, and R2 vs the tagger is a clean comparison: same candidates,
different way of choosing (word2vec formula vs BiLSTM).
Limit for both: they cannot write an Arabic word never seen in training (or fixed by letter rules).

## 4. Recommended output design (summary)
- **R1+R2:** candidate list -> rerank with `prior + λ·word2vec context`. Simple, explainable, tunable with one number.
- **Tagger:** BiLSTM with char-CNN + (fastText | random) inputs, softmax **masked to the same candidates**,
  letter-rule fallback. Fair comparison with R1+R2 and with B/C's char-level models.

## 5. Plan (not started - waiting for the user)
1. `src/d_candidates.py` (shared candidate builder) -> 2. `src/ngram_knn.py` = R1 (+ R2 reranker, λ = 0 first)
-> score with evaluate.py -> 3. `src/word_tagger.py` = task #13 on 50k lines -> #21 fastText vs random
-> #17 full data on Kaggle -> #25 tuning -> #30 errors -> R3/#35 Gradio demo (`src/demo_app.py`).
