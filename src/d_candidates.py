"""
d_candidates.py - the SHARED candidate list of Person D.   (used by R1, R2, the word tagger and d_combo)

Inputs:  data/train_clean.csv (the only training data).   Output: a CandidateTable, saved by its users as
models/d_candidates_<...>.pkl (not in git); saved k-NN answers in models/knn_cache_<...>.pkl.
Final system (d_combo_v3): join el,b,l,w,be,wel,ll + pair1 -> models/d_candidates_join-el-b-l-w-be-wel-ll_p1.pkl

For every Franco word, a short list of Arabic words it could be, with a score:
    "3ayza" -> [("عايزة", 0.81), ("عايزه", 0.15), ("عاوزة", 0.04)]

How the list is made
  1. SEEN words: read the train file one line at a time. Only lines where Franco and Arabic have the
     SAME number of words are used (~30% of lines) -> word i of Franco is paired with word i of Arabic.
     Count the pairs; keep the TOP_K most common Arabic words per Franco word, score = count / total.
     (The top-1 of this list is exactly what baseline_dict.py outputs.)
  2. UNSEEN words (never in the aligned training pairs): compare spellings with TF-IDF character n-grams.
     Every known Franco word (seen >= INDEX_MIN_COUNT times) is turned into a TF-IDF vector of its
     2-4 letter pieces ("3ay", "ayz", ...). The unseen word is turned into the same kind of vector and
     we take its KNN_K nearest known words (cosine similarity). Their Arabic candidates are merged:
         score(arabic) = sum over neighbours with sim >= MIN_SIM of  sim * score_in_neighbour_list
     then normalised so the scores add up to 1.
  3. Still nothing (no neighbour similar enough, or k-NN switched off): the baseline's letter rules
     (rule_translit). A token with digits but no Latin letters (e.g. "2023", "15:30") is copied as-is.
  So EVERY word gets at least one candidate -> every line gets an output (rule 11).

Tokens are made with the baseline's franco_tokens() / arabic_tokens() (imported, not changed):
lower case, 3+ repeated letters squeezed to 2, punctuation as its own token.
Option join (stored in the table, so training and predicting always tokenise the SAME way):
separate Franco prefixes are glued to the next word, "el gam3a" -> "elgam3a", "w el gam3a" -> "welgam3a",
because Arabic writes them as ONE word (الجامعة, والجامعة). Without it, a separate "el" makes the word counts
differ, and the few lines that still have equal counts pair "el" with the wrong Arabic word.
Groups (JOIN_GROUPS): el = el/al/il (+ "-" forms), b = b/bel, l = l/le/lel, w = w/we, f = f/fe/fel;
added after #30: be, wel = wel/wal, ll = ll/lil, k = k/kel, fa, ma, mesh = mesh/msh/mish, ya, 3a = 3a/3al.
(f, k, fa, ma, mesh, ya, 3a were tested and REJECTED; they stay here so the test tables can be rebuilt.)
join_article=True (older option) = join ["el"].
Option pair1: also use lines whose word counts differ by ONE when their letters line up (pair_off_by_one).
Always tokenise Franco with  table.franco_tokens(text)  (not baseline_dict.franco_tokens directly).

This file only builds and stores the list. The models that pick from it: ngram_knn.py (R1), w2v_rerank.py (R2),
word_tagger.py and d_combo.py (final). Runs on CPU only (scikit-learn); no GPU needed, same on Kaggle.
"""
import csv
import os
import pickle
import re
import time
from collections import Counter, defaultdict

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors

from baseline_dict import arabic_tokens, franco_tokens, rule_translit

csv.field_size_limit(10**9)

# ---------------- settings (all can be changed from the command line of ngram_knn.py) ----------------
TOP_K = 5               # Arabic candidates kept per seen Franco word
KNN_K = 5               # nearest known words looked at for an unseen word
MIN_SIM = 0.5           # neighbours less similar than this are ignored
INDEX_MIN_COUNT = 2     # only words seen at least this often go into the k-NN index (removes typos/noise)
NGRAMS = (2, 4)         # character n-gram sizes for TF-IDF

LATIN = re.compile("[a-z]")
DIGIT = re.compile("[0-9]")
PAIR1_MIN_SIM = 0.7     # off-by-one lines are used only if their letters line up at least this well
SIM_CACHE_MAX = 2000000  # letter-rule transliterations kept in memory by _sim (cleared when full)
KNN_CHUNK = 2000        # unseen words per batched k-NN query (keeps memory small)
JOIN_GROUPS = {"el": {"el", "al", "il", "el-", "al-", "il-"},
               "b": {"b", "bel"}, "l": {"l", "le", "lel"}, "w": {"w", "we"}, "f": {"f", "fe", "fel"},
               # added 2026-12-14 after the #30 error analysis (2-1 cases); NEW names, so old tables are unchanged
               "be": {"be"}, "wel": {"wel", "wal"}, "ll": {"ll", "lil"}, "k": {"k", "kel"}, "fa": {"fa"},
               "ma": {"ma"}, "mesh": {"mesh", "msh", "mish"}, "ya": {"ya"}, "3a": {"3a", "3al"}}
ARTICLES = JOIN_GROUPS["el"]


def join_groups(join):
    """True -> ["el"] (old option), False/None -> [], "el,b" or ["el", "b"] -> ["el", "b"] (checked, in order)."""
    if join is True:
        return ["el"]
    if not join:
        return []
    groups = [g.strip() for g in join.split(",")] if isinstance(join, str) else list(join)
    for g in groups:
        if g not in JOIN_GROUPS:
            raise ValueError("unknown join group %r (choose from %s)" % (g, sorted(JOIN_GROUPS)))
    return [g for g in JOIN_GROUPS if g in groups]


def join_prefixes(tokens, groups):
    """Glue a prefix token to the NEXT token, working from the END of the line so prefixes chain:
    ["w", "el", "gam3a", "el", "?"] -> ["welgam3a", "el", "?"]. Only if the next token has a Latin letter
    (not before punctuation / numbers / end of line)."""
    prefixes = set().union(*(JOIN_GROUPS[g] for g in groups)) if groups else set()
    out = []
    for t in reversed(tokens):
        if t in prefixes and out and LATIN.search(out[-1]):
            out[-1] = t + out[-1]
        else:
            out.append(t)
    return out[::-1]


def d_franco_tokens(text, join=False):
    """Baseline Franco tokens, with the prefix groups of `join` glued to the next word."""
    t = franco_tokens(text)
    groups = join_groups(join)
    return join_prefixes(t, groups) if groups else t


def _sim(f, a, _cache={}):
    """Letter similarity of a Franco word and an Arabic word (0-1): the baseline letter rules turn the Franco
    word into Arabic letters, then edit similarity after removing hamza / ة / ى differences."""
    from rapidfuzz.distance import Indel
    if f not in _cache:
        if len(_cache) > SIM_CACHE_MAX:
            _cache.clear()
        _cache[f] = _skeleton(rule_translit(f))
    return Indel.normalized_similarity(_cache[f], _skeleton(a))


_SKEL = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ة": "ه", "ى": "ي", "ـ": None})


def _skeleton(w):
    """Arabic word without hamza / ة / ى / tatweel differences (for _sim)."""
    return w.translate(_SKEL)


def pair_off_by_one(fw, aw):
    """A line whose word counts differ by ONE: find the one place where two Franco words = one Arabic word
    (or one Franco word = two Arabic words) that makes the letters line up best.
    Returns the word pairs [(franco, arabic), ...] or None if the letters do not line up well enough
    (mean similarity < PAIR1_MIN_SIM: probably a loose translation). In the 1 -> 2 case the Franco word gets
    the two Arabic words as ONE candidate ("el7amdellah" -> "الحمد لله"); the 2 -> 1 merged pair is skipped
    (at predict time those are two tokens)."""
    golds = align_off_by_one(fw, aw)
    if golds is None:
        return None
    return [(f, g) for f, g in zip(fw, golds) if g is not None]


def align_off_by_one(fw, aw):
    """Same alignment as pair_off_by_one, but ONE gold Arabic word per Franco word (same length as fw), so a
    sentence model (word_tagger) keeps the whole Franco line: the two Franco words of a 2 -> 1 merge get None
    (= not trained on). Returns None if the line is not off by one or the letters do not line up."""
    n, m = len(fw), len(aw)
    if n == m + 1 and m >= 1:
        s0 = [_sim(fw[i], aw[i]) for i in range(m)]            # before the merge: f_i <-> a_i
        s1 = [_sim(fw[i + 1], aw[i]) for i in range(m)]        # after the merge:  f_i+1 <-> a_i
        best, bk = -1, None
        pre = 0.0
        suf = [0.0] * (m + 1)
        for i in range(m - 1, -1, -1):
            suf[i] = suf[i + 1] + s1[i]
        for k in range(m):
            tot = pre + _sim(fw[k] + fw[k + 1], aw[k]) + suf[k + 1]
            if tot > best:
                best, bk = tot, k
            pre += s0[k]
        if best / m < PAIR1_MIN_SIM:
            return None
        # f_0..f_bk-1 <-> a_0..a_bk-1;  f_bk + f_bk+1 = a_bk (not used);  f_j <-> a_j-1 for j >= bk + 2
        return aw[:bk] + [None, None] + aw[bk + 1:]
    if m == n + 1 and n >= 1:
        s0 = [_sim(fw[i], aw[i]) for i in range(n)]            # before the split: f_i <-> a_i
        s1 = [_sim(fw[i], aw[i + 1]) for i in range(n)]        # after the split:  f_i <-> a_i+1
        best, bk = -1, None
        pre = 0.0
        suf = [0.0] * (n + 1)
        for i in range(n - 1, -1, -1):
            suf[i] = suf[i + 1] + s1[i]
        for k in range(n):
            tot = pre + _sim(fw[k], aw[k] + aw[k + 1]) + suf[k + 1]
            if tot > best:
                best, bk = tot, k
            pre += s0[k]
        if best / n < PAIR1_MIN_SIM:
            return None
        # f_bk <-> "a_bk a_bk+1" (one two-word candidate); f_j <-> a_j+1 after it
        return aw[:bk] + [aw[bk] + " " + aw[bk + 1]] + aw[bk + 2:]
    return None


def count_pairs(path, max_lines=0, join=False, pair1=False):
    """Read the train file ONE LINE AT A TIME and count (franco word, arabic word) pairs
    on lines with the same word count (+ with pair1: lines off by one word, see pair_off_by_one).
    Returns (counts, lines_read, lines_used, lines_used_off_by_one)."""
    counts = defaultdict(Counter)
    lines = used = used1 = 0
    with open(path, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):     # csv module: "NA"/"null" stay text (like keep_default_na=False)
            if max_lines and lines >= max_lines:
                break
            lines += 1
            fw, aw = d_franco_tokens(row["franco"], join), arabic_tokens(row["egyptian"])
            if len(fw) == len(aw):
                used += 1
                for x, y in zip(fw, aw):
                    counts[x][y] += 1
            elif pair1 and abs(len(fw) - len(aw)) == 1:
                pairs = pair_off_by_one(fw, aw)
                if pairs:
                    used1 += 1
                    for x, y in pairs:
                        counts[x][y] += 1
            if lines % 500000 == 0:
                print("  read %s train lines..." % format(lines, ","))
    return counts, lines, used, used1


class CandidateTable:
    """table: franco word -> [(arabic, score), ...] best first.   freq: franco word -> times seen."""

    def __init__(self, table, freq, meta):
        self.table, self.freq, self.meta = table, freq, meta
        self.knn_k, self.min_sim, self.index_min_count, self.ngrams = KNN_K, MIN_SIM, INDEX_MIN_COUNT, NGRAMS
        self._vec = self._nn = self._index_words = None
        self._built = False  # is the k-NN index built for the current settings?
        self._cache = {}     # unseen word -> (candidates, source, neighbours)

    # ---------- learn / save / load ----------
    @classmethod
    def fit(cls, path, max_lines=0, top_k=TOP_K, join_article=False, join=None, pair1=False):
        t0 = time.time()
        groups = join_groups(join if join is not None else join_article)
        counts, lines, used, used1 = count_pairs(path, max_lines, groups, pair1)
        table, freq = {}, {}
        while counts:                         # popitem() frees the big counts as we go (low RAM)
            w, c = counts.popitem()
            total = sum(c.values())
            freq[w] = total
            table[w] = [(a, n / total) for a, n in c.most_common(top_k)]
        meta = {"train": path, "lines_read": lines, "lines_used": used, "top_k": top_k, "join": groups,
                "seconds": round(time.time() - t0)}
        if pair1:
            meta.update(pair1=True, lines_used_pair1=used1, pair1_min_sim=PAIR1_MIN_SIM)
        return cls(table, freq, meta)

    @property
    def join(self):
        """Prefix groups glued in THIS table (older tables: "join_article" True = ["el"], missing = none)."""
        if "join" in self.meta:
            return self.meta["join"]
        return ["el"] if self.meta.get("join_article") else []

    def franco_tokens(self, text):
        """Tokenise a Franco line exactly like the training pairs of THIS table."""
        return d_franco_tokens(text, self.join)

    def save(self, path):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump({"table": self.table, "freq": self.freq, "meta": self.meta}, f,
                        protocol=pickle.HIGHEST_PROTOCOL)

    @classmethod
    def load(cls, path):
        with open(path, "rb") as f:
            d = pickle.load(f)
        return cls(d["table"], d["freq"], d["meta"])

    def set_options(self, knn_k=None, min_sim=None, index_min_count=None, ngrams=None):
        """Change the k-NN settings. Clears the cache (and the index if it depends on the change)."""
        if index_min_count is not None and index_min_count != self.index_min_count:
            self.index_min_count, self._built = index_min_count, False
        if ngrams is not None and tuple(ngrams) != tuple(self.ngrams):
            self.ngrams, self._built = tuple(ngrams), False
        if knn_k is not None:
            self.knn_k, self._built = knn_k, False
        if min_sim is not None:
            self.min_sim = min_sim
        self._cache = {}

    # ---------- k-NN answers saved on disk (the k-NN search is the slow part: ~400 s per 20k val lines) ----------
    def _settings(self):
        return (self.knn_k, self.min_sim, self.index_min_count, tuple(self.ngrams), len(self.table))

    def load_cache(self, path):
        """Load saved k-NN answers. Ignored if they were made with other settings or another table."""
        if not os.path.exists(path):
            return 0
        with open(path, "rb") as f:
            d = pickle.load(f)
        saved, now = d.get("settings"), self._settings()
        if saved == now:
            self._cache.update(d["cache"])
            return len(d["cache"])
        if saved and saved[0] == now[0] and saved[2:] == now[2:]:
            # only min_sim differs: the NEIGHBOURS do not depend on it -> rebuild the answers from them
            # (exactly what lookup() would compute, without the slow search)
            for w, (_, _, neigh) in d["cache"].items():
                self._cache[w] = self._answer(w, neigh)
            print("k-NN cache %s: min_sim %.2f -> %.2f, answers rebuilt from the saved neighbours" % (path, saved[1], now[1]))
            return len(d["cache"])
        print("k-NN cache %s was made with other settings -> not used" % path)
        return 0

    def _answer(self, w, neigh):
        """Candidates of an unseen word from its neighbours (sim >= min_sim), else letter rules."""
        scores = Counter()
        for n, sim in neigh or []:
            if sim >= self.min_sim:
                for a, p in self.table[n]:
                    scores[a] += sim * p
        if scores:
            total = sum(scores.values())
            return [(a, s / total) for a, s in scores.most_common(self.meta["top_k"])], "knn", neigh
        return [(rule_translit(w), 1.0)], "rule", neigh

    def save_cache(self, path):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path + ".tmp", "wb") as f:
            pickle.dump({"settings": self._settings(), "cache": self._cache}, f, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(path + ".tmp", path)

    # ---------- TF-IDF char n-gram index ----------
    def build_index(self):
        t0 = time.time()
        self._built = True
        words = [w for w, c in self.freq.items() if c >= self.index_min_count and LATIN.search(w)]
        self._index_words = words
        if not words:
            self._vec = self._nn = None
            print("k-NN index: EMPTY (no word seen >= %d times)" % self.index_min_count)
            return
        # char_wb: n-grams inside word boundaries (" 3a", "ayz", "za "), so the start/end of a word counts
        self._vec = TfidfVectorizer(analyzer="char_wb", ngram_range=self.ngrams, lowercase=False,
                                    sublinear_tf=True, dtype=np.float32)
        X = self._vec.fit_transform(words)
        self._nn = NearestNeighbors(n_neighbors=min(self.knn_k, len(words)), metric="cosine",
                                    algorithm="brute").fit(X)
        print("k-NN index: %s known Franco words (seen >= %d times), %s n-grams, built in %.0f s"
              % (format(len(words), ","), self.index_min_count, format(X.shape[1], ","), time.time() - t0))

    def neighbours(self, words):
        """For a list of words: {word: [(known_word, similarity), ...] most similar first}."""
        if not self._built:
            self.build_index()
        if not words or self._nn is None:
            return {w: [] for w in words}
        k = min(self.knn_k, len(self._index_words))
        dist, idx = self._nn.kneighbors(self._vec.transform(words), n_neighbors=k)
        return {w: [(self._index_words[j], 1.0 - float(d)) for d, j in zip(drow, irow)]
                for w, drow, irow in zip(words, dist, idx)}

    # ---------- the main function: candidates for many words at once ----------
    def lookup(self, words, use_knn=True):
        """{word: (candidates, source, neighbours)} for every word in `words`.
        source = "seen" | "knn" | "rule" | "copy".  candidates = [(arabic, score), ...] best first."""
        out, todo = {}, []
        for w in set(words):
            if w in self.table:
                out[w] = (self.table[w], "seen", None)
            elif not LATIN.search(w):
                # no Latin letter: numbers are copied, punctuation goes through the rules (? -> ؟)
                if DIGIT.search(w):
                    out[w] = ([(w, 1.0)], "copy", None)
                else:
                    out[w] = ([(rule_translit(w), 1.0)], "rule", None)
            elif not use_knn:
                out[w] = ([(rule_translit(w), 1.0)], "rule", None)
            elif w in self._cache:
                out[w] = self._cache[w]
            else:
                todo.append(w)

        if todo:
            # one batched k-NN query, in chunks so memory stays small
            for start in range(0, len(todo), KNN_CHUNK):
                chunk = todo[start:start + KNN_CHUNK]
                for w, neigh in self.neighbours(chunk).items():
                    res = self._answer(w, neigh)
                    self._cache[w] = res
                    out[w] = res
        return out
