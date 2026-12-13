"""
char_lm.py - character n-gram language model of EGYPTIAN Arabic, trained on OUR data only
(the egyptian column of train_clean.csv; no external text). Used to rerank beam-search
hypotheses in src/bilstm_attn.py (BILSTM_LM_PATH / BILSTM_LM_WEIGHT).

Model: interpolated absolute discounting (D = 0.75 by default):
    P_n(w | h) = max(c(h w) - D, 0) / c(h)  +  D * N1+(h .) / c(h) * P_{n-1}(w | h')
    P_1(w)     = (c(w) + k) / (N + k V)                        (add-k unigram)
where h' is h without its first character; if the context h was never seen, P_n = P_{n-1}.
Every line is padded with (order-1) <s> at the start and one </s> at the end.

Memory/speed: characters are mapped to 1-byte ids (the 253 most frequent characters; the rest
are <unk>), so an n-gram of order <= 8 packs into one uint64. Counting uses numpy
(np.unique per chunk + merges), scoring uses np.searchsorted: no Python loop over characters.

Train (run from the repo root):
    python -X utf8 src/char_lm.py --train data/train_clean.csv --order 5 --out models/char_lm_5.npz
    python -X utf8 src/char_lm.py --max_lines 200000 ...       # quick test
Use:
    from char_lm import CharNgramLM
    lm = CharNgramLM.load("models/char_lm_5.npz")
    lm.score_text("أنا عايزة أروح الجامعة")        # mean log-prob per character (incl. </s>)
    lm.score_texts(list_of_texts)                    # vectorised, numpy array
"""
import argparse
import os
import time

import numpy as np
import pandas as pd

BOS, EOS, UNK = 0, 1, 2
SPECIALS = ["<s>", "</s>", "<unk>"]
MAX_VOCAB = 256          # ids must fit in one byte
MAX_ORDER = 8            # 8 bytes per uint64 key


def _codepoints(texts):
    return np.frombuffer("".join(texts).encode("utf-32-le", "surrogatepass"), dtype=np.uint32)


def _pack(arr, ends, k):
    """uint64 key of the k characters arr[end-k+1 .. end] for every end in `ends` (last char = lowest byte)."""
    key = np.zeros(len(ends), dtype=np.uint64)
    for j in range(k):
        key = (key << np.uint64(8)) | arr[ends - (k - 1) + j].astype(np.uint64)
    return key


class CharNgramLM:
    def __init__(self, itos, order, discount, add_k, p1, tables):
        self.itos = list(itos)
        self.order, self.discount, self.add_k = int(order), float(discount), float(add_k)
        self.p1 = p1            # (256,) unigram probabilities
        self.tables = tables    # {k: dict(keys, counts, ctx, ctx_tot, ctx_types)} for k = 2..order
        self.lut = np.full(0x110000, UNK, dtype=np.uint8)
        for i, ch in enumerate(self.itos[len(SPECIALS):], len(SPECIALS)):
            self.lut[ord(ch)] = i

    # ---------- shared by training and scoring ----------
    def _flatten(self, texts):
        """All lines in one uint8 array: (order-1) <s>, the characters, </s>.
        Returns (arr, targets = positions of every predicted symbol, line index of each target, n_lines)."""
        n = self.order
        lens = np.fromiter((len(t) for t in texts), dtype=np.int64, count=len(texts))
        ids = self.lut[_codepoints(texts)] if lens.sum() else np.zeros(0, dtype=np.uint8)
        seg = lens + n                                         # (n-1) <s> + chars + </s>
        starts = np.concatenate([[0], np.cumsum(seg)[:-1]]).astype(np.int64)
        arr = np.full(int(seg.sum()), BOS, dtype=np.uint8)
        char_pos = np.repeat(starts + n - 1, lens) + (
            np.arange(len(ids)) - np.repeat(np.concatenate([[0], np.cumsum(lens)[:-1]]), lens))
        arr[char_pos] = ids
        eos_pos = starts + n - 1 + lens
        arr[eos_pos] = EOS
        targets = np.concatenate([char_pos, eos_pos]).astype(np.int64)
        line = np.concatenate([np.repeat(np.arange(len(texts)), lens), np.arange(len(texts))])
        return arr, targets, line, len(texts)

    # ---------- scoring ----------
    def logprob_lines(self, texts):
        """-> (total natural-log probability per line, number of predicted symbols per line)."""
        if not len(texts):
            return np.zeros(0), np.zeros(0)
        arr, targets, line, L = self._flatten(list(texts))
        w = arr[targets]
        p = self.p1[w]
        D = self.discount
        for k in range(2, self.order + 1):
            T = self.tables[k]
            ctx = _pack(arr, targets - 1, k - 1)
            pos = np.minimum(np.searchsorted(T["ctx"], ctx), len(T["ctx"]) - 1)
            seen = T["ctx"][pos] == ctx
            tot = np.where(seen, T["ctx_tot"][pos], 1).astype(np.float64)
            types = np.where(seen, T["ctx_types"][pos], 0).astype(np.float64)
            key = (ctx << np.uint64(8)) | w.astype(np.uint64)
            kp = np.minimum(np.searchsorted(T["keys"], key), len(T["keys"]) - 1)
            c = np.where(T["keys"][kp] == key, T["counts"][kp], 0).astype(np.float64)
            p = np.where(seen, np.maximum(c - D, 0.0) / tot + D * types / tot * p, p)
        total = np.bincount(line, weights=np.log(p), minlength=L)
        n_sym = np.bincount(line, minlength=L)
        return total, n_sym

    def score_texts(self, texts, normalize=True):
        """Log-probability of each text; normalize=True -> mean per symbol (chars + </s>)."""
        total, n_sym = self.logprob_lines(texts)
        return total / np.maximum(n_sym, 1) if normalize else total

    def score_text(self, text, normalize=True):
        return float(self.score_texts([text], normalize)[0])

    def perplexity(self, texts):
        total, n_sym = self.logprob_lines(texts)
        return float(np.exp(-total.sum() / n_sym.sum()))

    # ---------- save / load ----------
    def save(self, path):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        arrays = {"itos": np.array(self.itos), "meta": np.array([self.order, self.discount, self.add_k]),
                  "p1": self.p1}
        for k, T in self.tables.items():
            for name, a in T.items():
                arrays["%s_%d" % (name, k)] = a
        np.savez(path, **arrays)

    @classmethod
    def load(cls, path):
        z = np.load(path, allow_pickle=False)
        order, discount, add_k = z["meta"].tolist()
        tables = {k: {name: z["%s_%d" % (name, k)] for name in ("keys", "counts", "ctx", "ctx_tot", "ctx_types")}
                  for k in range(2, int(order) + 1)}
        return cls([str(s) for s in z["itos"]], int(order), discount, add_k, z["p1"], tables)

    # ---------- training ----------
    @classmethod
    def train(cls, path, order=5, max_lines=0, discount=0.75, add_k=0.5, min_count=1,
              chunk=200000, column="egyptian"):
        if not 1 <= order <= MAX_ORDER:
            raise ValueError("order must be 1..%d" % MAX_ORDER)

        def chunks():
            reader = pd.read_csv(path, keep_default_na=False, dtype=str, usecols=[column],
                                 chunksize=chunk, nrows=max_lines or None)
            for df in reader:
                yield df[column].tolist()

        # pass 1: character vocabulary (the MAX_VOCAB - 3 most frequent characters)
        t0 = time.time()
        freq = np.zeros(0x110000, dtype=np.int64)
        n_lines = 0
        for texts in chunks():
            cps = _codepoints(texts)
            if len(cps):
                freq += np.bincount(cps, minlength=0x110000)
            n_lines += len(texts)
        seen = np.nonzero(freq)[0]
        keep = seen[np.argsort(-freq[seen], kind="stable")][:MAX_VOCAB - len(SPECIALS)]
        itos = SPECIALS + [chr(cp) for cp in keep]
        print("pass 1: %s lines, %d distinct chars, kept %d (+3 specials)  [%.0f s]"
              % (format(n_lines, ","), len(seen), len(keep), time.time() - t0))

        # pass 2: n-gram counts for every order (np.unique per chunk, merged as we go)
        lm = cls(itos, order, discount, add_k, np.zeros(MAX_VOCAB), {})
        parts = {k: [] for k in range(1, order + 1)}

        def merge(ps):
            keys = np.concatenate([p[0] for p in ps])
            cnts = np.concatenate([p[1] for p in ps])
            u, inv = np.unique(keys, return_inverse=True)
            return u, np.bincount(inv, weights=cnts, minlength=len(u)).astype(np.int64)

        done = 0
        for texts in chunks():
            arr, targets, _, _ = lm._flatten(texts)
            for k in range(1, order + 1):
                u, c = np.unique(_pack(arr, targets, k), return_counts=True)
                parts[k].append((u, c.astype(np.int64)))
                if len(parts[k]) >= 8:
                    parts[k] = [merge(parts[k])]
            done += len(texts)
            print("  pass 2: %s / %s lines  [%.0f s]" % (format(done, ","), format(n_lines, ","),
                                                       time.time() - t0), end="\r")
        print()

        # unigram (add-k over every symbol except <s>)
        u, c = merge(parts[1])
        uni = np.zeros(MAX_VOCAB)
        uni[u.astype(np.int64)] = c
        V = len(itos) - 1
        p1 = (uni + add_k) / (uni.sum() + add_k * V)
        p1[BOS] = 0.0
        p1[len(itos):] = 0.0
        lm.p1 = p1

        for k in range(2, order + 1):
            keys, cnts = merge(parts[k])
            parts[k] = None
            ctx = keys >> np.uint64(8)                 # keys are sorted -> contexts are grouped
            cu, first, types = np.unique(ctx, return_index=True, return_counts=True)
            tot = np.add.reduceat(cnts, first)
            if min_count > 1:                          # prune rare n-grams (context stats stay exact)
                big = cnts >= min_count
                keys, cnts = keys[big], cnts[big]
            lm.tables[k] = {"keys": keys, "counts": cnts.astype(np.uint32), "ctx": cu,
                            "ctx_tot": tot.astype(np.uint64), "ctx_types": types.astype(np.uint32)}
            print("  order %d: %s n-grams, %s contexts" % (k, format(len(keys), ","), format(len(cu), ",")))
        print("trained in %.0f s" % (time.time() - t0))
        return lm


def main():
    ap = argparse.ArgumentParser(description="Train a character n-gram LM on the egyptian column.")
    ap.add_argument("--train", default="data/train_clean.csv")
    ap.add_argument("--max_lines", type=int, default=0, help="first N lines; 0 = all")
    ap.add_argument("--order", type=int, default=5)
    ap.add_argument("--discount", type=float, default=0.75, help="absolute discount D")
    ap.add_argument("--add_k", type=float, default=0.5, help="add-k for the unigram")
    ap.add_argument("--min_count", type=int, default=1, help=">1 prunes rarer n-grams (smaller file)")
    ap.add_argument("--chunk", type=int, default=200000)
    ap.add_argument("--val", default=None, help="optional val csv: report per-char perplexity on 5,000 lines")
    ap.add_argument("--out", default="models/char_lm_5.npz")
    args = ap.parse_args()

    lm = CharNgramLM.train(args.train, args.order, args.max_lines, args.discount, args.add_k,
                           args.min_count, args.chunk)
    lm.save(args.out)
    print("saved %s (%.1f MB)" % (args.out, os.path.getsize(args.out) / 1e6))
    if args.val:
        val = pd.read_csv(args.val, keep_default_na=False, dtype=str, usecols=["egyptian"], nrows=5000)
        lm2 = CharNgramLM.load(args.out)
        print("val per-char perplexity (5,000 lines): %.3f" % lm2.perplexity(val["egyptian"].tolist()))


if __name__ == "__main__":
    main()
