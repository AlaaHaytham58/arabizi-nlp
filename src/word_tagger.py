"""
word_tagger.py - Person D: word-level BiLSTM tagger (char-CNN + word embedding) over the shared candidates.

Used by the FINAL system: d_combo.py loads the v3 checkpoint (models/word_tagger_all_v3.pt) with load_tagger()
and adds log P_tagger(candidate) to its Viterbi score (tagger_probs()). Training runs on Kaggle (GPU), see
notebooks/student_d_kaggle.ipynb; locally only small smoke tests.

Model: each Franco word gets ONE Arabic word, chosen from its candidates (src/d_candidates.py):
  Franco word -> [ word embedding (random; fastText trained by us = task #21, no gain) ; char-CNN over its letters ]
              -> BiLSTM over the whole sentence -> score(a) = h . e(a) + b(a) + w_prior * log prior(a)
  = a softmax over the Arabic vocabulary MASKED to the word's candidates.
  - words with ONE candidate skip the model; every word has >= 1 candidate, so every line gets an output
  - prior = smoothed training counts of (Franco word, Arabic word); weight fixed at 1.0 (v2+)
  - e(a), b(a) start at zero: an Arabic word outside the output vocabulary (--max_out) is scored by its prior only

Versions (all in results/experiments.csv):
  v1  word_tagger_50k       learned prior weight + leave-one-out, no joins           (superseded: --learn_prior_weight --loo)
  v2  word_tagger_50k_v2 / word_tagger_all_v2   table join el(,b,l,w), aligned lines only   (superseded)
  v3  word_tagger_all_v3    table join el,b,l,w,be,wel,ll + --pair1 (also off-by-one lines)  <- used by d_combo_v3
Training data: lines of train_clean.csv with the same word count (+ off-by-one lines with --pair1), re-read every
epoch and batched on the fly (--buffer sentences in memory). After every epoch: CER on the first --dev_lines lines of
the fixed val sample; best epoch kept; stop after --patience epochs without improvement.

Inputs:  data/train_clean.csv (+ val_clean.csv / val.csv for scoring), the candidate table (built if missing)
Outputs: models/<name>.pt (weights + vocabularies + settings, not in git), models/knn_cache_*.pkl,
         evaluate.py's files for a real run: results/dev_preds_<name>.csv (+ _raw), rows in experiments.csv

Run from the repo root with the venv python ($PY, PROGRESS_PERSON_D.md rule 7):
  & $PY -X utf8 src/word_tagger.py --train_lines 2000 --epochs 1 --dev_lines 200 --quick 500   # smoke test, writes nothing
  v3 on Kaggle (exact command of notebooks/student_d_kaggle.ipynb, ~3.7 h on a T4/P100):
  !python -u -X utf8 src/word_tagger.py --data $DATA --train_lines 0 --join el,b,l,w,be,wel,ll --pair1           --epochs 2 --patience 1 --batch 128 --word_min_count 20 --name word_tagger_all_v3
"""
# ==========================================================================================
# STUDENT D EXPLANATION NOTES (comments only - no code was changed)
# ==========================================================================================
# MODEL: word-level BiLSTM TAGGER with a char-CNN (task sheet #9, #13, #17, #21).
# PROBLEM IT FIXES: R2's context is shallow (2 words each side, averaged). The BiLSTM reads the
# WHOLE sentence in both directions.
# INPUT : list of Franco sentences.   OUTPUT: list of Arabic sentences.
# ARCHITECTURE for each Franco word:
#   1. word embedding (100 dims, random start)
#   2. char-CNN: letter embeddings (32 dims) -> 1D convolutions 2, 3 and 4 letters wide
#      (64 filters each) -> ReLU -> max pooling over the word = a 192-dim "spelling" vector
#   3. concatenate [word embedding ; char-CNN] = 292 dims -> dropout 0.3
#   4. BiLSTM, hidden 256 each direction -> 512 dims per word (knows left AND right context)
#   5. linear projection to 128 dims = q
#   6. score of each CANDIDATE a:  q . e(a) + b(a) + prior_w * log prior(a)
#      e(a) = learned 128-dim vector of Arabic word a, b(a) = learned bias
#   7. softmax ONLY over that word's own candidates (masked), not over all of Arabic
#   Words with only ONE candidate skip the model.
# TRAINING: cross-entropy (gold = which candidate is the real Arabic word), Adam lr 1e-3,
#   gradient clipping 1.0, dev CER after every epoch on 2,000 val lines, keep the best epoch,
#   early stopping (patience). Full data trained on Kaggle GPU (v3: 2 epochs, 3.7 hours).
#   v3 data: 3,464,030 sentences (2,845,256 aligned + 618,629 off-by-one), 94.3M words, 52.2M parameters.
# VERSIONS + RESULTS (clean 20k CER):
#   v1 50k lines 22.83%  - WORSE than R1. Learned a wrong pattern: الـ -> في swapped 2,416 times.
#      Cause: a separate "el" only gave equal word counts when something ELSE was off by one, so
#      "el" was paired with the NEIGHBOUR word. Leave-one-out + a learned prior weight made it
#      trust the counts less (prior weight 1.0 -> 0.62).
#   v2 50k 18.25% - fixes: glued prefixes, prior weight FIXED at 1.0, no leave-one-out
#   #21 fastText (trained by us on Franco) instead of random embeddings: 18.61% -> no gain,
#      because the char-CNN already reads the spelling
#   v2 full data 7.68% (raw 9.00%) - best WER (20.05%) and EXACT (17.57%) but CER 0.19 worse than R2:
#      when it is wrong it picks a different word, not a 1-letter variant
#   v3 full data 6.33% (raw 7.79%) - same table as d_combo (more prefixes + off-by-one lines)
#   Used in the final d_combo as a score term with weight 1.5.
# OTHER PROBLEMS FIXED: Franco vocab with min count 2 = 1.4M words = 143M embedding parameters
#   -> --word_min_count 20 (188k-251k words, still 88% of training words); RAM -> batches built
#   on the fly from the CSV; Arabic output vocab capped at 200,000 (rarer words use the prior only).
# ==========================================================================================
import argparse
import csv
import math
import os
import random
import time
from collections import Counter

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

import ngram_knn
from baseline_dict import arabic_tokens
from d_candidates import INDEX_MIN_COUNT, KNN_K, MIN_SIM, CandidateTable, align_off_by_one, d_franco_tokens, join_groups
from preprocess import detok

csv.field_size_limit(10**9)

# CONSTANTS: PAD = index 0 (padding), UNK = index 1 (unknown word); MAX_WORD_LEN = letters the
# char-CNN sees; ALPHA = smoothing of the prior; IGNORE = -100 = "no training target here"
# (PyTorch's cross_entropy skips it); NO_CAND = -1e9 = score of an empty candidate slot
# (so softmax gives it ~0); DEVICE = GPU if available (Kaggle), else CPU.
PAD, UNK = 0, 1
MAX_WORD_LEN = 20       # letters per word seen by the char-CNN
ALPHA = 0.5             # smoothing of the prior: (count + ALPHA) / (total + ALPHA * K)
PRIOR_FLOOR = 1e-6      # k-NN / rule candidate scores are floored at this before the log
IGNORE = -100           # target of a word that is not trained on (one candidate / gold missing / None)
NO_CAND = -1e9          # score of an empty candidate slot (masked out of the softmax)
CKPT_FILE = os.environ.get("WORD_TAGGER_CKPT", "models/word_tagger_50k_v2.pt")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------- vocabularies ----------------
# Vocab: maps strings to integer ids and back (itos = list, stoi = dict). Unknown -> UNK.
class Vocab:
    def __init__(self, items=()):
        self.itos = ["<pad>", "<unk>"]
        self.stoi = {}
        for x in items:
            self.add(x)

    def add(self, x):
        if x not in self.stoi:
            self.stoi[x] = len(self.itos)
            self.itos.append(x)

    def get(self, x):
        return self.stoi.get(x, UNK)

    def __len__(self):
        return len(self.itos)


# build_vocabs: THREE vocabularies, all from the candidate table (no extra pass over the data):
#   wv = Franco words seen >= word_min_count times (input words)
#   cv = every letter (input to the char-CNN)
#   ov = the max_out most frequent Arabic candidate words (output words)
def build_vocabs(cand, word_min_count, max_out):
    """All three vocabularies come from the candidate table (no extra pass over the data):
    Franco words (seen >= word_min_count times), their letters, and the max_out most frequent Arabic words."""
    wv = Vocab(w for w, c in cand.freq.items() if c >= word_min_count)
    cv = Vocab(sorted({ch for w in cand.freq for ch in w[:MAX_WORD_LEN]}))
    acount = Counter()
    for w, cl in cand.table.items():
        for a, p in cl:
            acount[a] += p * cand.freq[w]
    ov = Vocab(a for a, _ in acount.most_common(max_out or None))
    return (wv, cv, ov), len(acount)


# ---------------- the model ----------------
# Tagger: the neural network (see the header for the full architecture).
class Tagger(nn.Module):
    def __init__(self, n_words, n_chars, n_out, wdim=100, cdim=32, cfilters=64, widths=(2, 3, 4),
                 hid=256, odim=128, drop=0.3, learn_prior_weight=False):
        super().__init__()
        # layers: wemb = word embedding, cemb = letter embedding, convs = 3 conv filters (2/3/4 letters),
        # lstm = BiLSTM, proj = linear to 128 dims, oemb/obias = vector + bias per ARABIC output word.
        # oemb and obias start at ZERO, so at the start the model = the count prior (a safe starting point).
        # prior_w = weight of the log prior, fixed at 1.0 (learning it hurt in v1).
        self.wemb = nn.Embedding(n_words, wdim, padding_idx=PAD)
        self.cemb = nn.Embedding(n_chars, cdim, padding_idx=PAD)
        self.convs = nn.ModuleList(nn.Conv1d(cdim, cfilters, k) for k in widths)
        self.lstm = nn.LSTM(wdim + cfilters * len(widths), hid, batch_first=True, bidirectional=True)
        self.proj = nn.Linear(2 * hid, odim)
        self.oemb = nn.Embedding(n_out, odim, padding_idx=PAD)   # one vector per Arabic word
        self.obias = nn.Embedding(n_out, 1, padding_idx=PAD)
        nn.init.zeros_(self.oemb.weight)
        nn.init.zeros_(self.obias.weight)
        self.prior_w = nn.Parameter(torch.tensor(1.0), requires_grad=learn_prior_weight)
        self.drop = nn.Dropout(drop)

    # forward: shapes: B = sentences in the batch, T = words per sentence, L = letters per word,
    # K = candidates per word.
    def forward(self, words, chars, lens, cands, prior):
        """words [B,T], chars [B,T,L], lens [B], cands [B,T,K] (0 = no candidate, 1 = word outside the
        output vocabulary), prior [B,T,K]  ->  scores [B,T,K] (NO_CAND where there is no candidate)."""
        B, T, L = chars.shape
        # CHAR-CNN: letters -> embeddings [B*T, 32, L] -> each conv + ReLU -> max over the letters
        # -> 3 x 64 = 192 numbers per word -> reshape back to [B, T, 192]
        c = self.cemb(chars.view(B * T, L)).transpose(1, 2)                     # [BT, cdim, L]
        c = torch.cat([F.relu(conv(c)).max(dim=2).values for conv in self.convs], 1).view(B, T, -1)
        # join word embedding + char-CNN vector, then dropout
        x = self.drop(torch.cat([self.wemb(words), c], -1))
        # BiLSTM over the sentence. pack_padded_sequence makes the LSTM skip the padding at the end of
        # shorter sentences. h = [B, T, 512] (256 forward + 256 backward).
        packed = pack_padded_sequence(x, lens.cpu(), batch_first=True, enforce_sorted=False)
        h, _ = pad_packed_sequence(self.lstm(packed)[0], batch_first=True, total_length=T)
        # project each word to 128 dims (q) so it can be compared with the Arabic word vectors
        q = self.proj(self.drop(h))                                             # [B,T,odim]
        # score of each candidate = dot(q, e(a)) + bias(a) + prior_w * log prior(a).
        # Candidates outside the output vocabulary (UNK) get the prior only.
        known = (cands > UNK).unsqueeze(-1).float()      # <unk> output words: model part = 0, prior only
        scores = ((self.oemb(cands) * known * q.unsqueeze(2)).sum(-1)
                  + (self.obias(cands) * known).squeeze(-1) + self.prior_w * prior)
        # MASK: empty candidate slots get -1e9, so the softmax is only over the real candidates
        return scores.masked_fill(cands == PAD, NO_CAND)


# ---------------- turning sentences into tensors ----------------
# log_prior: the count prior of each candidate, smoothed: (count + 0.5) / (total + 0.5 * K).
# With leave-one-out (v1 only) the current sentence's own pair is subtracted. Unseen words
# (k-NN / rule candidates) use their k-NN score instead.
def log_prior(cand_list, freq, gold=None):
    """log prior of each candidate. Seen words: smoothed counts; with gold given -> leave-one-out."""
    K = len(cand_list)
    if freq:                                   # seen word: counts = p * total
        total = freq
        counts = [round(p * total) for _, p in cand_list]
        if gold is not None:
            counts = [c - (a == gold) for c, (a, _) in zip(counts, cand_list)]
            total -= 1
        return [math.log((max(c, 0) + ALPHA) / (max(total, 0) + ALPHA * K)) for c in counts]
    return [math.log(max(p, PRIOR_FLOOR)) for _, p in cand_list]      # k-NN / rule candidates: their score


# encode: ONE sentence -> plain lists: word ids, letter ids, candidate ids, log priors and the
# TARGET = position of the gold Arabic word in the candidate list (IGNORE if only one candidate
# or the gold word is not among them).
def encode(fw, cands, vocabs, freqs, golds=None, loo=False):
    """One sentence -> a dict of plain lists. golds = Arabic words (training) or None (predict)."""
    wv, cv, ov = vocabs
    item = {"words": [wv.get(w) for w in fw],
            "chars": [[cv.get(ch) for ch in w[:MAX_WORD_LEN]] for w in fw],
            "cands": [], "prior": [], "target": []}
    for i, (w, cl) in enumerate(zip(fw, cands)):
        gold = golds[i] if golds is not None else None
        item["cands"].append([ov.get(a) for a, _ in cl])
        item["prior"].append(log_prior(cl, freqs.get(w), gold if loo else None))
        t = IGNORE                                  # not used in the loss
        if gold is not None and len(cl) > 1:
            for j, (a, _) in enumerate(cl):
                if a == gold:
                    t = j
                    break
        item["target"].append(t)
    return item


# collate: a batch of encoded sentences -> padded tensors on the GPU/CPU.
# L >= 4 because the widest convolution needs at least 4 letters.
def collate(items):
    B = len(items)
    T = max(len(it["words"]) for it in items)
    L = max(4, max(len(c) for it in items for c in it["chars"]))     # >= 4: the widest conv needs 4 letters
    K = max(len(c) for it in items for c in it["cands"])
    words = torch.zeros(B, T, dtype=torch.long)
    chars = torch.zeros(B, T, L, dtype=torch.long)
    cands = torch.zeros(B, T, K, dtype=torch.long)
    prior = torch.zeros(B, T, K)
    target = torch.full((B, T), IGNORE, dtype=torch.long)
    lens = torch.tensor([len(it["words"]) for it in items])
    for b, it in enumerate(items):
        n = len(it["words"])
        words[b, :n] = torch.tensor(it["words"])
        target[b, :n] = torch.tensor(it["target"])
        for t in range(n):
            ch = it["chars"][t]
            chars[b, t, :len(ch)] = torch.tensor(ch)
            k = len(it["cands"][t])
            cands[b, t, :k] = torch.tensor(it["cands"][t])
            prior[b, t, :k] = torch.tensor(it["prior"][t])
    return [x.to(DEVICE) for x in (words, chars, lens, cands, prior, target)]


# ---------------- training data, read on the fly ----------------
# aligned_pairs: reads the train CSV line by line and yields (franco tokens, arabic tokens)
# for equal word counts; with pair1 (v3) also off-by-one lines (the merged words get gold None).
def aligned_pairs(path, max_lines, cand):
    """Yield (franco tokens, arabic tokens) for lines with the same word count, tokenised like the table.
    If the table was built with pair1 (v3), also lines off by ONE word whose letters line up
    (d_candidates.align_off_by_one): the whole Franco line is kept, the two words of a 2 -> 1 merge get gold None
    (no training target), a 1 -> 2 word gets the two-word candidate as gold."""
    n = 0
    pair1 = cand.meta.get("pair1", False)
    with open(path, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if max_lines and n >= max_lines:
                break
            n += 1
            fw, aw = cand.franco_tokens(row["franco"]), arabic_tokens(row["egyptian"])
            if fw and len(fw) == len(aw):
                yield fw, aw
            elif pair1 and fw and abs(len(fw) - len(aw)) == 1:
                golds = align_off_by_one(fw, aw)
                if golds is not None:
                    yield fw, golds


# train_batches: keeps `buffer` sentences in memory, sorts them by LENGTH (less padding = faster),
# cuts them into batches, SHUFFLES the batches, and encodes a batch only when it is used.
# Only one buffer is in memory at a time -> 94M words never need to fit in RAM.
def train_batches(pairs, cand, vocabs, batch_size, buffer, loo, stats):
    """Read `buffer` sentences, sort them by length (less padding), cut into batches, shuffle the batches,
    encode each batch only when it is used. Only one buffer is in memory at a time."""
    def flush(buf):
        random.shuffle(buf)
        buf.sort(key=lambda p: len(p[0]))
        groups = [buf[i:i + batch_size] for i in range(0, len(buf), batch_size)]
        random.shuffle(groups)
        for g in groups:
            # .get: in a pair1 line the two words of a 2 -> 1 merge may be missing from the table (their pair was
            # not counted); they get one dummy candidate = never scored, and their gold is None anyway
            items = [encode(fw, [cand.table.get(w) or [(w, 1.0)] for w in fw], vocabs, cand.freq, aw, loo)
                     for fw, aw in g]
            for it in items:
                stats["sentences"] += 1
                stats["words"] += len(it["words"])
                stats["multi"] += sum(1 for c in it["cands"] if len(c) > 1)
                stats["target"] += sum(1 for t in it["target"] if t >= 0)
            yield items
    buf = []
    for p in pairs:
        buf.append(p)
        if len(buf) >= buffer:
            yield from flush(buf)
            buf = []
    if buf:
        yield from flush(buf)


# ---------------- predicting ----------------
# TaggerPredictor: everything predict() needs (model + vocabularies + candidate table + cache).
class TaggerPredictor:
    """Everything predict() needs: model + vocabularies + candidate table (+ saved k-NN answers)."""

    def __init__(self, model, vocabs, cand, cache_path=None, use_knn=True):
        self.model, self.vocabs, self.cand = model, vocabs, cand
        self.cache_path, self.use_knn = cache_path, use_knn
        self.stats = {}

    # __call__: tokenize -> candidates -> start with every word's top candidate -> run the model only
    # on lines that have a word with >1 candidate -> argmax = chosen candidate. Counts how many
    # words the model changed vs R1's top-1 (for the report). torch.no_grad() = no training here.
    def __call__(self, sentences, batch_size=128):
        t0 = time.time()
        toks = [self.cand.franco_tokens(s) for s in sentences]
        n_cached = len(self.cand._cache)
        found = self.cand.lookup([w for t in toks for w in t], use_knn=self.use_knn)
        t_lookup = time.time() - t0
        if self.cache_path and len(self.cand._cache) > n_cached:
            self.cand.save_cache(self.cache_path)
        out_words = [[found[w][0][0][0] for w in t] for t in toks]      # start with the top candidate
        todo = [i for i, t in enumerate(toks) if any(len(found[w][0]) > 1 for w in t)]
        self.model.eval()
        changed = scored = 0
        with torch.no_grad():
            for start in range(0, len(todo), batch_size):
                idx = todo[start:start + batch_size]
                items = [encode(toks[i], [found[w][0] for w in toks[i]], self.vocabs, self.cand.freq) for i in idx]
                words, chars, lens, cands, prior, _ = collate(items)
                best = self.model(words, chars, lens, cands, prior).argmax(-1).cpu()
                for b, i in enumerate(idx):
                    for t, w in enumerate(toks[i]):
                        cl = found[w][0]
                        if len(cl) > 1:
                            scored += 1
                            j = int(best[b, t])
                            changed += j != 0
                            out_words[i][t] = cl[j][0]
        out = [detok(" ".join(ow)) if ow else s for s, ow in zip(sentences, out_words)]
        n_tok = sum(len(t) for t in toks)
        self.stats = {"lookup_s": t_lookup, "total_s": time.time() - t0, "tokens": n_tok,
                      "scored": scored, "changed": changed}
        return out


_predictor = None


# predict: team-standard interface; loads the checkpoint once.
def predict(sentences):
    """Team standard (README rule 5): list of Franco lines -> list of Arabic lines."""
    global _predictor
    if _predictor is None:
        _predictor = load_predictor(CKPT_FILE)
    return _predictor(list(sentences))


# save_checkpoint: saves weights + vocabularies + settings + which table was used, in one .pt file.
def save_checkpoint(path, model, vocabs, config, cand_path):
    wv, cv, ov = vocabs
    torch.save({"state_dict": model.state_dict(), "config": config, "cand_path": cand_path,
                "words": wv.itos, "chars": cv.itos, "out": ov.itos}, path)


# load_tagger: the reverse: rebuilds the vocabularies and the model and loads the weights (eval mode).
def load_tagger(path):
    """Checkpoint -> (model in eval mode, (word, char, output) vocabularies, checkpoint dict)."""
    ck = torch.load(path, map_location=DEVICE, weights_only=False)
    vocabs = tuple(Vocab(itos[2:]) for itos in (ck["words"], ck["chars"], ck["out"]))
    model = Tagger(len(vocabs[0]), len(vocabs[1]), len(vocabs[2]), **ck["config"]["model"]).to(DEVICE)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    return model, vocabs, ck


# tagger_probs: used by the FINAL system d_combo. Instead of argmax it returns the softmax
# PROBABILITIES of each word's candidates, so d_combo can add log P_tagger to its Viterbi score.
def tagger_probs(tg, cand, toks, found, batch_size=128):
    """tg = (model, vocabs). Softmax over each word's candidates, per line and word (None for words with one
    candidate). Same scores as TaggerPredictor; used by d_combo as its tagger term."""
    import numpy as np
    model, vocabs = tg
    probs = [[None] * len(t) for t in toks]
    todo = [i for i, t in enumerate(toks) if any(len(found[w][0]) > 1 for w in t)]
    with torch.no_grad():
        for start in range(0, len(todo), batch_size):
            idx = todo[start:start + batch_size]
            items = [encode(toks[i], [found[w][0] for w in toks[i]], vocabs, cand.freq) for i in idx]
            words, chars, lens, cands, prior, _ = collate(items)
            p = torch.softmax(model(words, chars, lens, cands, prior), -1).cpu().numpy()
            for b, i in enumerate(idx):
                for t, w in enumerate(toks[i]):
                    k = len(found[w][0])
                    if k > 1:
                        probs[i][t] = p[b, t, :k].astype(np.float32)
            if start % (batch_size * 40) == 0:
                print("  tagger %d / %d lines" % (start, len(todo)))
    return probs


# load_predictor: checkpoint + the candidate table it was trained with + saved k-NN answers.
def load_predictor(path):
    model, vocabs, ck = load_tagger(path)
    cand = ngram_knn.load_or_build(ck["cand_path"])
    cache = ck["cand_path"].replace("d_candidates", "knn_cache")
    n = cand.load_cache(cache)
    print("loaded %s (+ %s saved k-NN answers)" % (path, format(n, ",")))
    return TaggerPredictor(model, vocabs, cand, cache)


# ---------------- fastText (task #21): trained by US on the Franco side of the same train lines ----------------
# make_fasttext: task #21. Trains gensim FastText ourselves on the Franco column (no
# pretrained vectors). fastText builds a word vector from its letter pieces. Result: no gain
# (18.61% vs 18.25% random) because the char-CNN already captures spelling.
def make_fasttext(train_path, max_lines, out_path, dim, join_article):
    from gensim.models import FastText

    class FrancoLines:                     # re-read every gensim epoch: nothing kept in memory
        def __iter__(self):
            n = 0
            with open(train_path, encoding="utf-8", newline="") as f:
                for row in csv.DictReader(f):
                    if max_lines and n >= max_lines:
                        break
                    n += 1
                    t = d_franco_tokens(row["franco"], join_article)
                    if t:
                        yield t
    t0 = time.time()
    ft = FastText(sentences=FrancoLines(), vector_size=dim, window=5, min_count=2, epochs=5,
                  workers=max(1, (os.cpu_count() or 2) - 1))
    ft.save(out_path)
    print("fastText on Franco train lines: %s words, %.0f s -> %s" % (format(len(ft.wv), ","), time.time() - t0, out_path))
    return ft.wv


# ---------------- training ----------------
# main: the TRAINING script (run on Kaggle for full data).
def main():
    ap = argparse.ArgumentParser(description="Task #13: word-level BiLSTM tagger over the shared candidates")
    ap.add_argument("--data", default="data")
    ap.add_argument("--models", default="models")
    ap.add_argument("--out", default="results")
    ap.add_argument("--train_lines", type=int, default=50000, help="0 = all train lines")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--patience", type=int, default=2, help="stop after N epochs without a better dev CER")
    ap.add_argument("--batch", type=int, default=32, help="sentences per batch")
    ap.add_argument("--buffer", type=int, default=50000, help="sentences in memory at once while training")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--wdim", type=int, default=100, help="word embedding size (= fastText size)")
    ap.add_argument("--word_min_count", type=int, default=2, help="rarer Franco words -> <unk> embedding")
    ap.add_argument("--max_out", type=int, default=200000, help="Arabic output vocabulary cap (0 = no cap)")
    ap.add_argument("--no_join_article", action="store_true", help='do NOT glue prefixes to the next word (v1 behaviour)')
    ap.add_argument("--join", default="el", help='prefix groups glued to the next word, e.g. "el,b,l,w"')
    ap.add_argument("--pair1", action="store_true",
                    help="table + training also use lines off by one word whose letters line up (v3)")
    ap.add_argument("--loo", action="store_true", help="leave-one-out prior while training (v1 behaviour)")
    ap.add_argument("--learn_prior_weight", action="store_true", help="learn the prior weight (v1 behaviour)")
    ap.add_argument("--fasttext", default=None, help="path of a gensim FastText model trained by us")
    ap.add_argument("--make_fasttext", action="store_true", help="train fastText on the same Franco lines first")
    ap.add_argument("--dev_lines", type=int, default=2000, help="val lines scored after every epoch")
    ap.add_argument("--quick", type=int, default=0, help="final scoring on N val lines only, writes nothing")
    ap.add_argument("--modes", default="clean,raw")
    ap.add_argument("--name", default=None, help="default word_tagger_<N>k (+ _ft with fastText)")
    ap.add_argument("--notes", default="")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    from evaluate import evaluate, load_sample, run_model
    from metrics import score

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    print("device:", DEVICE)
    os.makedirs(args.models, exist_ok=True)
    train_path = os.path.join(args.data, "train_clean.csv")
    join = [] if args.no_join_article else join_groups(args.join)
    tag = ("all" if not args.train_lines else str(args.train_lines)) + ngram_knn.join_suffix(join)
    T0 = time.time()

    # STEP 1: candidate table from the same training lines (same tokenization)
    # 1. candidate table from the SAME train lines (shared code, d_candidates.py)
    cpath = ngram_knn.table_path(args.models, args.train_lines, join, args.pair1)
    if os.path.exists(cpath):
        cand = CandidateTable.load(cpath)
        print("loaded candidate table", cpath)
    else:
        cand = CandidateTable.fit(train_path, args.train_lines, join=join, pair1=args.pair1)
        cand.save(cpath)
        print("saved candidate table", cpath)
    cand.set_options(knn_k=KNN_K, min_sim=MIN_SIM, index_min_count=INDEX_MIN_COUNT)
    cache_path = cpath.replace("d_candidates", "knn_cache")
    print("saved k-NN answers loaded:", format(cand.load_cache(cache_path), ","))
    m = cand.meta
    print("train lines %s, aligned %s (%.1f%%), joined prefixes: %s" % (
        format(m["lines_read"], ","), format(m["lines_used"], ","), 100 * m["lines_used"] / max(m["lines_read"], 1),
        "/".join(cand.join) or "none"))
    if m.get("pair1"):
        print("  + off-by-one lines (pair1, also used for training): %s (%.1f%%)" % (
            format(m["lines_used_pair1"], ","), 100 * m["lines_used_pair1"] / max(m["lines_read"], 1)))

    # STEP 2: vocabularies
    # 2. vocabularies (from the table: no extra pass over the data)
    vocabs, n_arabic = build_vocabs(cand, args.word_min_count, args.max_out)
    wv, cv, ov = vocabs
    print("vocab: %s Franco words (>= %d times), %s letters, %s Arabic output words (of %s; cap %s)" % (
        format(len(wv), ","), args.word_min_count, format(len(cv), ","), format(len(ov) - 2, ","),
        format(n_arabic, ","), format(args.max_out, ",") if args.max_out else "none"))

    # STEP 3: build the model; optionally copy fastText vectors into the word embedding
    # 3. model (+ optional fastText start for the word embeddings)
    mcfg = {"wdim": args.wdim, "hid": args.hidden, "drop": args.dropout, "learn_prior_weight": args.learn_prior_weight}
    model = Tagger(len(wv), len(cv), len(ov), **mcfg).to(DEVICE)
    ft_txt, ft_path = "random word emb", args.fasttext
    if args.make_fasttext:
        ft_path = os.path.join(args.models, "fasttext_franco_%s.model" % tag)
        make_fasttext(train_path, args.train_lines, ft_path, args.wdim, join)
    if ft_path:
        from gensim.models import FastText
        ftv = FastText.load(ft_path).wv
        with torch.no_grad():
            for i, w in enumerate(wv.itos[2:], start=2):
                model.wemb.weight[i] = torch.tensor(ftv[w])
        ft_txt = "fastText (ours) word emb"
        print("word embeddings start from", ft_path)
    print("model: %s parameters" % format(sum(p.numel() for p in model.parameters()), ","))

    # STEP 4: training loop with dev CER + EARLY STOPPING
    # 4. train, CER on dev lines after every epoch, keep the best, stop early
    franco_dev, gold_dev = load_sample("clean", args.data)
    franco_dev, gold_dev = franco_dev[:args.dev_lines], gold_dev[:args.dev_lines]
    predictor = TaggerPredictor(model, vocabs, cand, cache_path)
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=args.lr)
    name = args.name or "word_tagger_%s%s" % ("all" if not args.train_lines else "%dk" % (args.train_lines // 1000),
                                              "_ft" if ft_path else "")
    ckpt = os.path.join(args.models, name + ".pt")
    config = {"model": mcfg, "train_lines": args.train_lines, "fasttext": ft_path, "join_article": join,
              "pair1": bool(m.get("pair1")), "loo": args.loo, "max_out": args.max_out}
    best_cer, best_ep, bad = None, 0, 0
    for ep in range(1, args.epochs + 1):
        model.train()
        t0, tot, n = time.time(), 0.0, 0
        stats = Counter()
        for group in train_batches(aligned_pairs(train_path, args.train_lines, cand), cand, vocabs,
                                   args.batch, args.buffer, args.loo, stats):
            words, chars, lens, cands, prior, target = collate(group)
            if (target >= 0).sum() == 0:
                continue
            scores = model(words, chars, lens, cands, prior)
            # cross-entropy between the candidate scores and the gold position; IGNORE positions are skipped
            loss = F.cross_entropy(scores.view(-1, scores.shape[-1]), target.view(-1), ignore_index=IGNORE)
            opt.zero_grad()
            loss.backward()
            # gradient clipping at 1.0: stops exploding gradients in the LSTM
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += loss.item()
            n += 1
        t_train = time.time() - t0
        if ep == 1:
            print("train data: %s sentences, %s words; >1 candidate %s (%.1f%%); gold among them %s (%.1f%%)" % (
                format(stats["sentences"], ","), format(stats["words"], ","), format(stats["multi"], ","),
                100 * stats["multi"] / max(stats["words"], 1), format(stats["target"], ","),
                100 * stats["target"] / max(stats["multi"], 1)))
        preds, _ = run_model(predictor, franco_dev)
        res = score(preds, gold_dev)
        st = predictor.stats
        print("epoch %d: loss %.4f | dev %d lines CER %.4f WER %.4f | train %.0f s, dev %.0f s (k-NN lookup %.0f s) "
              "| prior_w %.2f | changed vs top-1 %.1f%%" % (
                  ep, tot / max(n, 1), len(gold_dev), res["CER"], res["WER"], t_train, st["total_s"],
                  st["lookup_s"], model.prior_w.item(), 100 * st["changed"] / max(st["tokens"], 1)))
        # EARLY STOPPING: better dev CER -> save checkpoint; otherwise count a bad epoch and stop after
        # `patience` bad epochs. v2 was best after epoch 1; v3 after epoch 2 (6.05% -> 6.04% dev).
        if best_cer is None or res["CER"] < best_cer:
            best_cer, best_ep, bad = res["CER"], ep, 0
            save_checkpoint(ckpt, model, vocabs, {**config, "best_epoch": ep}, cpath)
        else:
            bad += 1
            if bad >= args.patience:
                print("early stop: no better dev CER for %d epochs" % bad)
                break
    print("best epoch %d (dev CER %.4f) -> %s; training total %.0f s" % (best_ep, best_cer, ckpt, time.time() - T0))

    # STEP 5: reload the BEST checkpoint and score it with the team's evaluate.py (clean + raw)
    # 5. final score with evaluate.py (the best checkpoint)
    global _predictor
    _predictor = load_predictor(ckpt)
    notes = ("#13 BiLSTM tagger: char-CNN + %s, BiLSTM %d, masked softmax over R1 candidates (k-NN k=%d min_sim=%.2f); "
             "%sprior weight %s, %s; out vocab %s; train_clean %s lines (%s aligned%s), best epoch %d of %d (dev %d lines)" % (
                 ft_txt, args.hidden, cand.knn_k, cand.min_sim, "joined %s+word, " % "/".join(cand.join) if cand.join else "",
                 "learned" if args.learn_prior_weight else "fixed 1.0", "leave-one-out" if args.loo else "no LOO",
                 format(len(ov) - 2, ","), format(m["lines_read"], ","), format(m["lines_used"], ","),
                 " + %s off-by-one" % format(m["lines_used_pair1"], ",") if m.get("pair1") else "",
                 best_ep, ep, args.dev_lines))
    if args.notes:
        notes += "; " + args.notes
    if args.quick:
        print("TEST RUN -> nothing written to experiments.csv")
    for mode in args.modes.split(","):
        evaluate(predict, name, notes, (mode,), args.data, args.out, args.quick)
        st = _predictor.stats
        if st:
            print("  [%s] %s words, model chose for %s (%.1f%%), changed vs R1 top-1: %s (%.2f%%); "
                  "time %.0f s (k-NN lookup %.0f s)" % (
                      mode, format(st["tokens"], ","), format(st["scored"], ","), 100 * st["scored"] / max(st["tokens"], 1),
                      format(st["changed"], ","), 100 * st["changed"] / max(st["tokens"], 1), st["total_s"], st["lookup_s"]))
        _predictor.stats = {}


if __name__ == "__main__":
    main()
