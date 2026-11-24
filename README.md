# Arabizi → Egyptian Arabic (NLP Project, Fall 2026)

Input: Franco text (`ana 3ayza aroo7 el gam3a`) → Output: Arabic script (`أنا عايزة أروح الجامعة`).
Ranked by **CER** on a hidden test set (released 1 day before delivery). Also report WER + exact match.
**No external data** (that includes pretrained embeddings trained on other text) → zero grade.

## Repo layout
```
src/preprocess.py     cleaning for Franco + Arabic (flags so we can compare choices)
src/metrics.py        CER / WER / EXACT  <- everyone uses this, no other scorer
src/split.py          the ONE shared train/dev split (seed 42, split by unique sentence)
src/explore.py        data statistics - run first
src/baseline_dict.py  model 0: word dictionary + letter rules (the number to beat)
notebooks/kaggle_starter.ipynb   template for running on Kaggle GPU
results/experiments.csv          every experiment appends one row here
models/               checkpoints (not in git - too big; keep on Kaggle/Drive)
```

## Team rules
1. Never change `split.py` seed or `metrics.py` without telling the team.
2. Each person works in their own file (`src/train_<model>.py`) and their own git branch, then opens a PR.
3. Every run → one row in `results/experiments.csv` (model, notes, CER, WER, EXACT). That table *is* the report.
4. Save dev predictions as `results/dev_preds_<model>.csv` (columns Franco, gold, pred) for error analysis.
5. Each model file must have a `predict(list_of_franco_sentences) -> list_of_arabic` function so the demo and final submission can call any model.

## Who does what (each person trains at least one model)
| Person | Model | Feature representation |
|---|---|---|
| A | Data pipeline, split, metrics, baseline dictionary, final submission script | word-level features (word→word counts) |
| B | Word-by-word char BiLSTM encoder-decoder with attention | one-hot / trainable char embeddings |
| C | Sentence-level char Transformer seq2seq (uses context) | trainable char embeddings + positional |
| D | Char n-gram model (TF-IDF n-grams + nearest neighbour / classifier over candidate words) + word2vec context reranker trained on OUR data; Gradio demo | char n-grams, word embeddings |

## Run locally
```
pip install -r requirements.txt
cp /path/to/dataset.csv data/
cd src
python explore.py --data ../data/dataset.csv --sample 50000
python split.py --data ../data/dataset.csv --out ../data/
python baseline_dict.py --train ../data/train.csv --dev ../data/dev.csv --out ../results/
```

## Kaggle
See `notebooks/kaggle_starter.ipynb`. One person uploads `dataset.csv` as a **private Kaggle Dataset** and adds the others as collaborators.
