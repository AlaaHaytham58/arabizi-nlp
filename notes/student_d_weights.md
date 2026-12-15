# Student D: weights, artifacts and how to reproduce d_combo_v3

Final system: **d_combo_v3** = `src/d_combo.py --config v3` (λ_LM 0.6, β 1.0, λ_w2v 1.0, λ_tag 1.5, k-NN min_sim 0.6).
The scores on the fixed 20k samples, from the shared `src/evaluate.py`:

| split | CER | WER | EXACT |
|---|---|---|---|
| `val_clean` | 5.87% | 16.81% | 22.14% |
| `val` (raw) | 7.35% | 18.72% | 20.36% |

All models are trained only on `train_clean.csv` (our data, no external data or pretrained vectors).
Test files are never used.

## 1. Artifacts the final system needs

None of these are in git: `.gitignore` already ignores the whole `models/` folder and `*.pt`, so no
`.gitignore` change was needed. Sizes are of the files on my laptop. The models are not hosted anywhere public.
The only copies are on my laptop in `models/`, plus the Kaggle copies listed in the "Where" column.
To share them, upload the `models/` files listed below to a private Kaggle dataset (for example `student-d-models`).

| Artifact | File (in `models/`) | Size | Where | How it was made | In git? |
|---|---|---|---|---|---|
| Candidate table (join el,b,l,w,be,wel,ll + pair1, top-5 per Franco word) | `d_candidates_join-el-b-l-w-be-wel-ll_p1.pkl` | 238,852,423 B (239 MB) | laptop + Kaggle dataset `student-d-models` | `d_candidates.CandidateTable.fit` via `ngram_knn.load_or_build`; now `src/d_combo.py --build` | no |
| Saved k-NN answers (neighbour lists of unseen val words) | `knn_cache_join-el-b-l-w-be-wel-ll_p1.pkl` | ~11.6 MB | laptop + `student-d-models` | written automatically by the first real `d_combo.py` run | no (optional: only saves time) |
| TF-IDF char 2-4-gram k-NN index | not saved | (in RAM) | n/a | built in memory on the first unseen word (~1 min, ~3 GB RAM) | n/a |
| word2vec (CBOW, 100 dim, window 5, min_count 5, 5 epochs) on the Arabic column | `w2v_arabic_all.model` + `w2v_arabic_all.model.wv.vectors.npy` + `w2v_arabic_all.model.syn1neg.npy` | 11.1 MB + 119.4 MB + 119.4 MB | laptop | `src/w2v_rerank.py --w2v_lines 0` (2026-12-09); now `src/d_combo.py --build` | no |
| Tokenised Arabic corpus (input for word2vec + the LM) | `arabic_tokens_all.txt` | 1,047,186,317 B (1.05 GB) | laptop | `w2v_rerank.write_corpus` (same commands) | no (only needed to build; can be deleted) |
| Trigram Kneser-Ney LM (552,805 words, 58.1M trigram types) | `lm3_all.npz` | 1,354,697,609 B (1.35 GB) | laptop | `src/d_lm.py build`; now `src/d_combo.py --build` | no |
| BiLSTM tagger v3 (weights + its 3 vocabularies + settings, 52.2M params) | `word_tagger_all_v3.pt` | 217,757,461 B (218 MB) | laptop + Kaggle notebook output `student_d_out/` | `notebooks/student_d_kaggle.ipynb` on Kaggle GPU (command below) | no (`*.pt`) |
| Tagger v3 training log | `train_word_tagger_all_v3.log` | 1.9 KB | laptop + Kaggle output | same run | no |

The tagger's vocabularies are inside the `.pt` file, so no separate vocab pickle exists. `models/` holds other
files too: 50k test tables, the v2 tagger, fastText models and analysis pickles. d_combo_v3 does not need them.

## 2. Reproduce from scratch

The data comes from the team's private Kaggle dataset **arabizi-clean-v1**. Put `train_clean.csv`, `val_clean.csv`
and `val.csv` in `data/`; they are not in git. Use the Python 3.12 venv from the repo root. In PowerShell:

```powershell
$PY = "C:\Users\Asma\Desktop\nlp\venv312\Scripts\python.exe"
# 1) candidate table -> Arabic corpus -> word2vec -> trigram LM (CPU, about 25 min in total; skips files that exist)
& $PY -X utf8 src/d_combo.py --build
```

| Step | What `--build` runs | Time on my laptop |
|---|---|---|
| table | `ngram_knn.load_or_build("models/d_candidates_join-el-b-l-w-be-wel-ll_p1.pkl")` (reads all 3.9M train lines) | ~5-15 min |
| corpus | `w2v_rerank.write_corpus("data/train_clean.csv", "models/arabic_tokens_all.txt")` | ~2.5 min |
| word2vec | `w2v_rerank.train_w2v(corpus, "models/w2v_arabic_all.model")` | ~8.5 min |
| LM | `d_lm.build(corpus, "models/lm3_all.npz")` | ~3 min |

2) **Tagger v3 on Kaggle (GPU).** Training takes about 3.7 h; the whole notebook takes about 4 h.
   - Upload `models/d_candidates_join-el-b-l-w-be-wel-ll_p1.pkl` and `models/knn_cache_join-el-b-l-w-be-wel-ll_p1.pkl`
     as a private Kaggle dataset `student-d-models`. This is optional: without it the notebook rebuilds the table, which takes about 1 h more.
   - Open `notebooks/student_d_kaggle.ipynb`. Add Input: `arabizi-clean-v1` and `student-d-models`.
     Set Accelerator GPU (T4 or P100) and Internet On, then Save & Run All.
   - The notebook runs exactly this command:
     ```
     python -u -X utf8 src/word_tagger.py --data $DATA --train_lines 0 --join el,b,l,w,be,wel,ll --pair1 \
            --epochs 2 --patience 1 --batch 128 --word_min_count 20 --name word_tagger_all_v3
     ```
     The other settings are the defaults: lr 1e-3, dropout 0.3, hidden 256, wdim 100, max_out 200,000, seed 42.
     Training is on 3,464,030 sentences, and the best epoch is 2 (dev CER 6.04%).
   - Download `student_d_out/` from the Output tab, then put `word_tagger_all_v3.pt` in `models/`.

3) **Score d_combo_v3.** Run the clean and raw splits as two steps.
   - The first real run also does the slow k-NN search for unseen words: about 15 min (clean) + 19 min (raw).
     It saves the answers in `knn_cache_...p1.pkl`, so later runs take ~8 + ~10 min.
   ```powershell
   & $PY -X utf8 src/d_combo.py --config v3 --split val_clean   # logs d_combo_v3 (clean) to results/experiments.csv
   & $PY -X utf8 src/d_combo.py --config v3 --split val         # logs d_combo_v3 (raw)
   ```
   Each real run appends one row per split to `results/experiments.csv` and writes `results/dev_preds_d_combo_v3*.csv`.
   To check without logging, add `--quick 2000` (writes nothing) or `--out <another folder>`.

**How exact is a rebuild from scratch?**
- The table and the LM are deterministic.
- word2vec is trained with several worker threads, so it is not bit-for-bit repeatable.
- GPU training of the tagger is also not bit-for-bit repeatable.
- So a full rebuild should give scores very close to 5.87% / 7.35%, but not necessarily identical to the last decimal.
- With the saved files in `models/`, the scores are exactly the ones above.

## 3. Inference only (weights already in `models/`)

Required in `models/`:
- `d_candidates_join-el-b-l-w-be-wel-ll_p1.pkl` (+ `knn_cache_...p1.pkl`, optional, saves time);
- `w2v_arabic_all.model` + its 2 `.npy` files;
- `lm3_all.npz`;
- `word_tagger_all_v3.pt`.

It needs ~7 GB of free RAM.

```powershell
& $PY -X utf8 src/d_combo.py --text "ana 3ayza aroo7 el gam3a bokra w ashoof sohaby"
```
Output (real run, 2026-12-15):
```
Franco: ana 3ayza aroo7 el gam3a bokra w ashoof sohaby
Arabic: أنا عايزة أروح الجامعة بكرة وأشوف سها
```
- This took about 2 minutes, mostly loading.
- `el gam3a` became one word, الجامعة, and `w ashoof` became وأشوف (the prefix joins).
- The last word is wrong: `sohaby` is an unseen spelling, so k-NN chose سها, but the right word is صحابي. This is an
  example of error bucket (c).
- The first unseen word builds the k-NN index (~1 min).

From Python, with the same input handling as evaluate.py:
```python
import sys; sys.path.insert(0, "src")
import d_combo
from evaluate import run_model
preds, how = run_model(d_combo.predict, ["ana 3ayza aroo7 el gam3a"])
```

## 4. Hardware, time, versions

- **Laptop:** AMD Ryzen 7 7730U (8 cores / 16 threads), 13.8 GB RAM, Windows 11, no GPU. Everything except tagger
  training runs on CPU.
- **Kaggle:** tagger training on GPU (T4/P100). It uses an estimated 5-8 GB of Kaggle's ~30 GB RAM; the batches are built on the fly.
- **RAM:**
  - d_combo with all models loaded: ~7 GB. Close other heavy programs.
  - LM: 1.35 GB on disk; the table and the k-NN index are the biggest parts in RAM.
- **Python:** 3.12.10. Use the venv `C:\Users\Asma\Desktop\nlp\venv312`, not Python 3.14, where gensim does not install.
- **pip** (versions installed in venv312; these are my parts' libraries, all on the team's requirements.txt list):
  ```
  pip install -r notes/student_d_requirements.txt
  ```
  | library | version | used for |
  |---|---|---|
  | pandas | 3.1.2 | reading the CSVs |
  | numpy | 2.5.5 | the LM, the scores |
  | torch | 2.15.0 (CPU build on the laptop; Kaggle's GPU build there) | the tagger |
  | scikit-learn | 1.9.1 | TF-IDF + k-NN |
  | scipy | 1.18.1 | needed by scikit-learn / gensim |
  | gensim | 4.4.0 | word2vec, fastText (#21) |
  | rapidfuzz | 3.14.7 | metrics.py, pair1 letter similarity |
