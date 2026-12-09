"""
word_tagger.py - Person D, task #13: word-level BiLSTM tagger (char-CNN + word embedding).

Each Franco word gets ONE Arabic word, chosen from its candidates (src/d_candidates.py, shared with R1/R2):

  Franco word -> [ word embedding (random, or fastText trained by US) ; char-CNN over its letters ]
              -> BiLSTM over the whole sentence (so every word "sees" its neighbours)
              -> a score for each of the word's candidates:
                   score(a) = h · e(a) + b(a) + w_prior · log prior(a)
                 = a softmax over the Arabic vocabulary MASKED to the candidates (only the candidates
                   are scored, so it is fast; mathematically the same as masking a full softmax)
  - words with ONE candidate skip the model (nothing to choose); no candidates -> letter rules
    (d_candidates already guarantees at least one candidate, so every line gets an output)
  - prior = how often the Franco word was paired with that Arabic word in training. While TRAINING we use a
    leave-one-out prior (the current word is not counted), otherwise the model would just learn to trust the
    prior, which already "knows" the answer for training words.
  - e(a) and b(a) start at ZERO: an Arabic word the model never trained on is scored by its prior only.

Training data: the first --train_lines lines of train_clean.csv, only lines with the SAME word count on
both sides (rule 11). The candidate table is built from the SAME lines (fair comparison with R1/R2 small tests).
After every epoch: CER on the first --dev_lines lines of the fixed val sample (via evaluate.run_model);
the best epoch is kept.

Run from the repo root with the venv python ($PY, PROGRESS_PERSON_D.md rule 7), PowerShell:
  & $PY -X utf8 src/word_tagger.py --train_lines 2000 --epochs 1 --dev_lines 200 --quick 500   # smoke test, writes nothing
  & $PY -X utf8 src/word_tagger.py                              # v1: 50k lines, scored by evaluate.py + logged
  & $PY -X utf8 src/word_tagger.py --make_fasttext              # same, word embeddings start from fastText (task #21)
  & $PY -X utf8 src/evaluate.py --model word_tagger             # score the saved checkpoint again
     (checkpoint: env WORD_TAGGER_CKPT, default models/word_tagger_50000.pt)
On Kaggle (GPU is used automatically):
  !python src/word_tagger.py --data $DATA --models /kaggle/working/models --out /kaggle/working/results --train_lines 0

Writes
  models/word_tagger_<N>.pt          best checkpoint (weights + vocabularies + settings)       [not in git]
  models/d_candidates_<N>.pkl        candidate table from the same lines (if missing)           [not in git]
  models/knn_cache_<N>.pkl           saved k-NN answers for unseen words (so k-NN runs once per word)
  models/fasttext_franco_<N>.model   only with --make_fasttext
  evaluate.py's files for a real run: results/dev_preds_<name>.csv (+ _raw), rows in experiments.csv
"""
import argparse
import csv
import math
import os
import random
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

import ngram_knn
from baseline_dict import arabic_tokens, franco_tokens
from d_candidates import INDEX_MIN_COUNT, KNN_K, MIN_SIM, CandidateTable
from preprocess import detok

csv.field_size_limit(10**9)

PAD, UNK = 0, 1
MAX_WORD_LEN = 20       # letters per word seen by the char-CNN
ALPHA = 0.5             # smoothing of the prior: (count + ALPHA) / (total + ALPHA * K)
CKPT_FILE = os.environ.get("WORD_TAGGER_CKPT", "models/word_tagger_50000.pt")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------- vocabularies ----------------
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


# ---------------- the model ----------------
class Tagger(nn.Module):
    def __init__(self, n_words, n_chars, n_out, wdim=100, cdim=32, cfilters=64, widths=(2, 3, 4),
                 hid=256, odim=128, drop=0.3):
        super().__init__()
        self.wemb = nn.Embedding(n_words, wdim, padding_idx=PAD)
        self.cemb = nn.Embedding(n_chars, cdim, padding_idx=PAD)
        self.convs = nn.ModuleList(nn.Conv1d(cdim, cfilters, k) for k in widths)
        self.lstm = nn.LSTM(wdim + cfilters * len(widths), hid, batch_first=True, bidirectional=True)
        self.proj = nn.Linear(2 * hid, odim)
        self.oemb = nn.Embedding(n_out, odim, padding_idx=PAD)   # one vector per Arabic word
        self.obias = nn.Embedding(n_out, 1, padding_idx=PAD)
        nn.init.zeros_(self.oemb.weight)
        nn.init.zeros_(self.obias.weight)
        self.prior_w = nn.Parameter(torch.tensor(1.0))
        self.drop = nn.Dropout(drop)

    def forward(self, words, chars, lens, cands, prior):
        """words [B,T], chars [B,T,L], lens [B], cands [B,T,K] (0 = no candidate), prior [B,T,K]
        -> scores [B,T,K] (-1e9 where there is no candidate)."""
        B, T, L = chars.shape
        c = self.cemb(chars.view(B * T, L)).transpose(1, 2)                     # [BT, cdim, L]
        c = torch.cat([F.relu(conv(c)).max(dim=2).values for conv in self.convs], 1).view(B, T, -1)
        x = self.drop(torch.cat([self.wemb(words), c], -1))
        packed = pack_padded_sequence(x, lens.cpu(), batch_first=True, enforce_sorted=False)
        h, _ = pad_packed_sequence(self.lstm(packed)[0], batch_first=True, total_length=T)
        q = self.proj(self.drop(h))                                             # [B,T,odim]
        scores = (self.oemb(cands) * q.unsqueeze(2)).sum(-1) + self.obias(cands).squeeze(-1) \
            + self.prior_w * prior
        return scores.masked_fill(cands == PAD, -1e9)


# ---------------- turning sentences into tensors ----------------
def log_prior(cand_list, freq, gold=None):
    """log prior of each candidate. Seen words: smoothed counts; with gold given -> leave-one-out."""
    K = len(cand_list)
    if freq:                                   # seen word: counts = p * total
        total = freq
        counts = [round(p * total) for _, p in cand_list]
        if gold is not None:
            counts = [c - (a == gold) for c, (a, _) in zip(counts, cand_list)]
            total -= 1
        return [math.log((c + ALPHA) / (total + ALPHA * K)) for c in counts]
    return [math.log(max(p, 1e-6)) for _, p in cand_list]      # k-NN / rule candidates: their score


def encode(fw, cands, vocabs, freqs, golds=None):
    """One sentence -> a dict of plain lists. golds = Arabic words (training) or None (predict)."""
    wv, cv, ov = vocabs
    item = {"words": [wv.get(w) for w in fw],
            "chars": [[cv.get(ch) for ch in w[:MAX_WORD_LEN]] for w in fw],
            "cands": [], "prior": [], "target": []}
    for i, (w, cl) in enumerate(zip(fw, cands)):
        gold = golds[i] if golds is not None else None
        item["cands"].append([ov.get(a) for a, _ in cl])
        item["prior"].append(log_prior(cl, freqs.get(w), gold))
        t = -100                                    # -100 = not used in the loss
        if gold is not None and len(cl) > 1:
            for j, (a, _) in enumerate(cl):
                if a == gold:
                    t = j
                    break
        item["target"].append(t)
    return item


def collate(items):
    B = len(items)
    T = max(len(it["words"]) for it in items)
    L = max(4, max(len(c) for it in items for c in it["chars"]))     # >= 4: the widest conv needs 4 letters
    K = max(len(c) for it in items for c in it["cands"])
    words = torch.zeros(B, T, dtype=torch.long)
    chars = torch.zeros(B, T, L, dtype=torch.long)
    cands = torch.zeros(B, T, K, dtype=torch.long)
    prior = torch.zeros(B, T, K)
    target = torch.full((B, T), -100, dtype=torch.long)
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


def batches(items, size, shuffle):
    order = sorted(range(len(items)), key=lambda i: len(items[i]["words"]))   # similar lengths together
    groups = [order[i:i + size] for i in range(0, len(order), size)]
    if shuffle:
        random.shuffle(groups)
    for g in groups:
        yield [items[i] for i in g]


# ---------------- predicting ----------------
class TaggerPredictor:
    """Everything predict() needs: model + vocabularies + candidate table (+ saved k-NN answers)."""

    def __init__(self, model, vocabs, cand, cache_path=None, use_knn=True):
        self.model, self.vocabs, self.cand = model, vocabs, cand
        self.cache_path, self.use_knn = cache_path, use_knn
        self.stats = {}

    def __call__(self, sentences, batch_size=128):
        t0 = time.time()
        toks = [franco_tokens(s) for s in sentences]
        n_cached = len(self.cand._cache)
        found = self.cand.lookup([w for t in toks for w in t], use_knn=self.use_knn)
        t_lookup = time.time() - t0
        if self.cache_path and len(self.cand._cache) > n_cached:
            self.cand.save_cache(self.cache_path)
        out_words = [[found[w][0][0][0] for w in t] for t in toks]      # start with the top candidate
        todo = [i for i, t in enumerate(toks) if any(len(found[w][0]) > 1 for w in t)]
        items = [encode(toks[i], [found[w][0] for w in toks[i]], self.vocabs, self.cand.freq) for i in todo]
        self.model.eval()
        changed = scored = 0
        with torch.no_grad():
            for start in range(0, len(todo), batch_size):
                idx = todo[start:start + batch_size]
                words, chars, lens, cands, prior, _ = collate(items[start:start + batch_size])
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


def predict(sentences):
    """Team standard (README rule 5): list of Franco lines -> list of Arabic lines."""
    global _predictor
    if _predictor is None:
        _predictor = load_predictor(CKPT_FILE)
    return _predictor(list(sentences))


def save_checkpoint(path, model, vocabs, config, cand_path):
    wv, cv, ov = vocabs
    torch.save({"state_dict": model.state_dict(), "config": config, "cand_path": cand_path,
                "words": wv.itos, "chars": cv.itos, "out": ov.itos}, path)


def load_predictor(path):
    ck = torch.load(path, map_location=DEVICE, weights_only=False)
    vocabs = tuple(Vocab(itos[2:]) for itos in (ck["words"], ck["chars"], ck["out"]))
    model = Tagger(len(vocabs[0]), len(vocabs[1]), len(vocabs[2]), **ck["config"]["model"]).to(DEVICE)
    model.load_state_dict(ck["state_dict"])
    cand = ngram_knn.load_or_build(ck["cand_path"])
    cache = ck["cand_path"].replace("d_candidates", "knn_cache")
    n = cand.load_cache(cache)
    print("loaded %s (+ %s saved k-NN answers)" % (path, format(n, ",")))
    return TaggerPredictor(model, vocabs, cand, cache)


# ---------------- fastText (task #21): trained by US on the Franco side of the same train lines ----------------
def make_fasttext(train_path, max_lines, out_path, dim):
    from gensim.models import FastText
    sents, n = [], 0
    with open(train_path, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if max_lines and n >= max_lines:
                break
            n += 1
            t = franco_tokens(row["franco"])
            if t:
                sents.append(t)
    t0 = time.time()
    ft = FastText(sentences=sents, vector_size=dim, window=5, min_count=2, epochs=5,
                  workers=max(1, (os.cpu_count() or 2) - 1))
    ft.save(out_path)
    print("fastText on Franco of %s lines: %s words, %.0f s -> %s" % (format(n, ","), format(len(ft.wv), ","),
                                                                     time.time() - t0, out_path))
    return ft.wv


# ---------------- training ----------------
def read_aligned(path, max_lines):
    """(franco tokens, arabic tokens) for lines with the same word count."""
    pairs, n = [], 0
    with open(path, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if max_lines and n >= max_lines:
                break
            n += 1
            fw, aw = franco_tokens(row["franco"]), arabic_tokens(row["egyptian"])
            if fw and len(fw) == len(aw):
                pairs.append((fw, aw))
    return pairs, n


def main():
    ap = argparse.ArgumentParser(description="Task #13: word-level BiLSTM tagger over the shared candidates")
    ap.add_argument("--data", default="data")
    ap.add_argument("--models", default="models")
    ap.add_argument("--out", default="results")
    ap.add_argument("--train_lines", type=int, default=50000, help="0 = all train lines")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch", type=int, default=32, help="sentences per batch")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--wdim", type=int, default=100, help="word embedding size (= fastText size)")
    ap.add_argument("--word_min_count", type=int, default=2, help="rarer Franco words -> <unk> embedding")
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
    tag = "all" if not args.train_lines else str(args.train_lines)
    T0 = time.time()

    # 1. candidate table from the SAME train lines (shared code, d_candidates.py)
    cpath = ngram_knn.table_path(args.models, args.train_lines)
    if os.path.exists(cpath):
        cand = CandidateTable.load(cpath)
        print("loaded candidate table", cpath)
    else:
        cand = CandidateTable.fit(train_path, args.train_lines)
        cand.save(cpath)
        print("saved candidate table", cpath)
    cand.set_options(knn_k=KNN_K, min_sim=MIN_SIM, index_min_count=INDEX_MIN_COUNT)
    cache_path = cpath.replace("d_candidates", "knn_cache")
    print("saved k-NN answers loaded:", format(cand.load_cache(cache_path), ","))

    # 2. training sentences + vocabularies
    t0 = time.time()
    pairs, n_read = read_aligned(train_path, args.train_lines)
    from collections import Counter
    wcount = Counter(w for fw, _ in pairs for w in fw)
    wv = Vocab(w for w, c in wcount.items() if c >= args.word_min_count)
    cv = Vocab(sorted({ch for w in wcount for ch in w[:MAX_WORD_LEN]}))
    ov = Vocab(sorted({a for cl in cand.table.values() for a, _ in cl}))
    vocabs = (wv, cv, ov)
    items = [encode(fw, [cand.table[w] for w in fw], vocabs, cand.freq, aw) for fw, aw in pairs]
    n_tok = sum(len(fw) for fw, _ in pairs)
    n_multi = sum(1 for it in items for c in it["cands"] if len(c) > 1)
    n_target = sum(1 for it in items for t in it["target"] if t >= 0)
    print("train: %s lines read, %s aligned sentences (%.1f%%), %s words" % (
        format(n_read, ","), format(len(pairs), ","), 100 * len(pairs) / max(n_read, 1), format(n_tok, ",")))
    print("  words with >1 candidate: %s (%.1f%%); of those, gold is among the candidates: %s (%.1f%%)" % (
        format(n_multi, ","), 100 * n_multi / max(n_tok, 1), format(n_target, ","), 100 * n_target / max(n_multi, 1)))
    print("  vocab: %s Franco words (>= %d times), %s letters, %s Arabic words; prepared in %.0f s" % (
        format(len(wv), ","), args.word_min_count, format(len(cv), ","), format(len(ov), ","), time.time() - t0))

    # 3. model (+ optional fastText start for the word embeddings)
    mcfg = {"wdim": args.wdim, "hid": args.hidden, "drop": args.dropout}
    model = Tagger(len(wv), len(cv), len(ov), **mcfg).to(DEVICE)
    ft_txt = "random word emb"
    ft_path = args.fasttext
    if args.make_fasttext:
        ft_path = os.path.join(args.models, "fasttext_franco_%s.model" % tag)
        make_fasttext(train_path, args.train_lines, ft_path, args.wdim)
    if ft_path:
        from gensim.models import FastText
        ftv = FastText.load(ft_path).wv
        with torch.no_grad():
            for i, w in enumerate(wv.itos[2:], start=2):
                model.wemb.weight[i] = torch.tensor(ftv[w])
        ft_txt = "fastText (ours) word emb"
        print("word embeddings start from", ft_path)
    n_params = sum(p.numel() for p in model.parameters())
    print("model: %s parameters" % format(n_params, ","))

    # 4. train, CER on dev lines after every epoch, keep the best
    franco_dev, gold_dev = load_sample("clean", args.data)
    franco_dev, gold_dev = franco_dev[:args.dev_lines], gold_dev[:args.dev_lines]
    predictor = TaggerPredictor(model, vocabs, cand, cache_path)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    ckpt = os.path.join(args.models, "word_tagger_%s.pt" % tag)
    config = {"model": mcfg, "train_lines": args.train_lines, "fasttext": ft_path}
    best_cer, best_ep = None, 0
    for ep in range(1, args.epochs + 1):
        model.train()
        t0, tot, n = time.time(), 0.0, 0
        for group in batches(items, args.batch, shuffle=True):
            words, chars, lens, cands, prior, target = collate(group)
            if (target >= 0).sum() == 0:
                continue
            scores = model(words, chars, lens, cands, prior)
            loss = F.cross_entropy(scores.view(-1, scores.shape[-1]), target.view(-1), ignore_index=-100)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += loss.item()
            n += 1
        t_train = time.time() - t0
        preds, _ = run_model(predictor, franco_dev)
        res = score(preds, gold_dev)
        st = predictor.stats
        print("epoch %d: loss %.4f | dev %d lines CER %.4f WER %.4f | train %.0f s, dev %.0f s (k-NN lookup %.0f s) | prior_w %.2f"
              % (ep, tot / max(n, 1), len(gold_dev), res["CER"], res["WER"], t_train, st["total_s"],
                 st["lookup_s"], model.prior_w.item()))
        if best_cer is None or res["CER"] < best_cer:
            best_cer, best_ep = res["CER"], ep
            save_checkpoint(ckpt, model, vocabs, {**config, "best_epoch": ep}, cpath)
    print("best epoch %d (dev CER %.4f) -> %s; training total %.0f s" % (best_ep, best_cer, ckpt, time.time() - T0))

    # 5. final score with evaluate.py (the best checkpoint)
    global _predictor
    _predictor = load_predictor(ckpt)
    name = args.name or "word_tagger_%s%s" % ("all" if not args.train_lines else "%dk" % (args.train_lines // 1000),
                                              "_ft" if ft_path else "")
    notes = ("#13 BiLSTM tagger: char-CNN + %s, BiLSTM %d, masked softmax over R1 candidates (k-NN k=%d min_sim=%.2f); "
             "train_clean %s lines (%s aligned), %d epochs, best %d (dev %d lines)" % (
                 ft_txt, args.hidden, cand.knn_k, cand.min_sim, format(n_read, ","), format(len(pairs), ","),
                 args.epochs, best_ep, args.dev_lines))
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
