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
# ==========================================================================================
# STUDENT D EXPLANATION NOTES (added as comments only - no code was changed)
# ==========================================================================================
# WHAT THIS FILE IS: the SHARED CANDIDATE TABLE. It is step 1 of EVERY model I built
# (R1 ngram_knn, R2 w2v_rerank, the BiLSTM word_tagger, and the final d_combo).
# INPUT : data/train_clean.csv (columns: franco, egyptian). Our data only, no outside data.
# OUTPUT: a dictionary  Franco word -> up to 5 Arabic words, each with a probability, e.g.
#         "3ayza" -> [("عايزة", 0.81), ("عايزه", 0.15), ("عاوزة", 0.04)]
# WHY: Franco has no fixed spelling, and Arabic has spelling choices (ة/ه, hamza forms).
#      Instead of guessing letter by letter, we LEARN from the data which Arabic words each Franco
#      word was written as. After this step, every model only has to CHOOSE one candidate per word.
# WHERE CANDIDATES COME FROM (the "source" of a word):
#   seen -> the word was in the aligned training pairs: take its counted Arabic words
#   knn  -> unseen word: TF-IDF character n-grams (2-4 letters) + nearest known words (cosine)
#   rule -> nothing similar enough: the baseline's letter-by-letter rules
#   copy -> a number like "2023" is copied as-is
#   On full data: seen 95.69%, knn 4.05%, rule 0.22%, copy 0.04% of val words.
# PROBLEMS FACED + HOW THIS FILE SOLVES THEM:
#   1. Only 28.5% of train lines had the SAME word count on both sides, so few word pairs.
#      Cause: Franco writes prefixes apart ("el gam3a") but Arabic glues them (الجامعة).
#      Fix: glue prefixes el, b, l, w (+ later be, wel, ll) to the next word -> 68-72% usable lines.
#      This was my single biggest gain: R1 12.22% -> 7.59% CER on the clean 20k val sample.
#   2. Lines off by exactly one word were thrown away -> "pair1" finds where the merge/split
#      happened by letter similarity and keeps the line if it lines up (similarity >= 0.7).
#      +15.7% lines used; on a 50k test CER 13.01% -> 12.38%.
#   3. Unseen words (about 5% of val words) -> k-NN over letter pieces instead of letter rules.
# ==========================================================================================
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
# SETTINGS (a TA may point at these):
# TOP_K   = keep at most 5 Arabic candidates per Franco word (more = slower, rarely correct)
# KNN_K   = an unseen word looks at its 5 nearest known words
# MIN_SIM = neighbours with cosine similarity below this are ignored. 0.5 here; the final
#           system d_combo sets 0.6 (tuned: 0.3/0.4/0.5/0.6/0.7 -> 0.6 was best)
# INDEX_MIN_COUNT = only words seen >= 2 times go into the k-NN index (removes typos/noise)
# NGRAMS  = character pieces of 2, 3 and 4 letters (e.g. "3a", "3ay", "3ayz")
# PAIR1_MIN_SIM = an off-by-one line is used only if its letters line up >= 0.7
# KNN_CHUNK = unseen words are searched 2,000 at a time so memory stays small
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
# JOIN_GROUPS = the prefixes we glue to the next word. Each was TESTED one at a time (R1, 50k lines):
#   el + w   -> -2.86 CER points (w = و "and" is always glued in Arabic) - biggest
#   el + l -0.60, el + b -0.23  -> all kept: best set el,b,l,w
#   later (after the error analysis): be -0.31, wel -0.19, ll -0.07 -> kept
#   f/fe/fel -> +4.85 WORSE: في ("in") is a SEPARATE word in Arabic, so gluing breaks lines
#   ma, mesh, ya, 3a also hurt (ما, مش, يا, على are separate words) ; fa, k gave no gain
#   Rejected groups stay in the dict only so old test tables can be rebuilt.
JOIN_GROUPS = {"el": {"el", "al", "il", "el-", "al-", "il-"},
               "b": {"b", "bel"}, "l": {"l", "le", "lel"}, "w": {"w", "we"}, "f": {"f", "fe", "fel"},
               # added 2026-12-14 after the #30 error analysis (2-1 cases); NEW names, so old tables are unchanged
               "be": {"be"}, "wel": {"wel", "wal"}, "ll": {"ll", "lil"}, "k": {"k", "kel"}, "fa": {"fa"},
               "ma": {"ma"}, "mesh": {"mesh", "msh", "mish"}, "ya": {"ya"}, "3a": {"3a", "3al"}}
ARTICLES = JOIN_GROUPS["el"]


# join_groups: turns the option the user passes ("el,b,l,w", True, or nothing) into a
# checked list of group names, in a fixed order. Unknown name -> clear error message.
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


# join_prefixes: the actual GLUING. Example: ["w", "el", "gam3a"]
#   walk BACKWARDS: "gam3a" -> out=["gam3a"]; "el" is a prefix and out[-1] has a Latin letter
#   -> out[-1]="elgam3a"; "w" is a prefix -> "welgam3a" (= والجامعة). Then reverse back.
# Why backwards: so prefixes CHAIN (w + el + word). Why "has a Latin letter": never glue a
# prefix onto punctuation, a number, or the end of the line.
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


# d_franco_tokens: the baseline tokenizer (lower case, 3+ repeated letters -> 2,
# punctuation split off) + prefix gluing. Every model tokenizes through this.
def d_franco_tokens(text, join=False):
    """Baseline Franco tokens, with the prefix groups of `join` glued to the next word."""
    t = franco_tokens(text)
    groups = join_groups(join)
    return join_prefixes(t, groups) if groups else t


# _sim(f, a): how well a Franco word matches an Arabic word, 0..1.
#   1. turn the Franco word into Arabic letters with the baseline's letter rules
#   2. remove unimportant spelling differences from both (_skeleton)
#   3. Indel normalized similarity (rapidfuzz) = 1 - (insertions + deletions) / total length
# The default argument _cache={} is created ONCE, so it acts as a memory cache across calls.
def _sim(f, a, _cache={}):
    """Letter similarity of a Franco word and an Arabic word (0-1): the baseline letter rules turn the Franco
    word into Arabic letters, then edit similarity after removing hamza / ة / ى differences."""
    from rapidfuzz.distance import Indel
    if f not in _cache:
        if len(_cache) > SIM_CACHE_MAX:
            _cache.clear()
        _cache[f] = _skeleton(rule_translit(f))
    return Indel.normalized_similarity(_cache[f], _skeleton(a))


# _SKEL: translation table: أ إ آ -> ا, ة -> ه, ى -> ي, tatweel removed.
_SKEL = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ة": "ه", "ى": "ي", "ـ": None})


def _skeleton(w):
    """Arabic word without hamza / ة / ى / tatweel differences (for _sim)."""
    return w.translate(_SKEL)


# pair_off_by_one: used when COUNTING pairs. Calls align_off_by_one and returns only the
# usable (franco, arabic) pairs, dropping the words that have no partner (None).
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


# align_off_by_one: a line whose word counts differ by exactly ONE.
# CASE n = m + 1 (Franco has one extra word): two neighbouring Franco words = ONE Arabic word.
#   s0[i] = similarity of f_i with a_i      (words BEFORE the merge point line up 1:1)
#   s1[i] = similarity of f_i+1 with a_i    (words AFTER the merge point are shifted by one)
#   For every possible merge position k:
#      total = sum(s0 before k) + sim(f_k + f_k+1, a_k) + sum(s1 after k)
#   "pre" (running prefix sum) and "suf" (suffix sums) make each k cost O(1), so the whole
#   search is O(m) instead of O(m^2). Keep the best k.
#   If the AVERAGE similarity < 0.7 -> return None (probably a loose translation, not a typo).
#   The two merged Franco words get None = no training target.
# CASE m = n + 1 (Arabic has one extra word): one Franco word = TWO Arabic words. Same search;
#   that Franco word gets both Arabic words as ONE candidate: "el7amdellah" -> "الحمد لله".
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


# count_pairs: reads the training CSV ONE LINE AT A TIME (3.9M lines would not fit nicely in
# RAM with pandas). Equal word count -> pair word i with word i and count it. With pair1, also
# off-by-one lines. counts is a dict of Counters: counts["3ayza"]["عايزة"] = how many times.
# The csv module keeps "NA"/"null" as text (same as keep_default_na=False in pandas).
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


# CandidateTable: the table + everything needed to answer "candidates for this word?".
#   table: franco word -> [(arabic, score), ...] best first
#   freq : franco word -> how many times it was seen (used by the tagger's prior)
#   meta : how the table was built (lines read/used, join groups, pair1...)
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
    # fit: BUILD the table. counts.popitem() removes each word from the big counts while
    # building, so memory is freed as we go. score = count / total for that Franco word.
    # Keeps the top_k (5). The top-1 of each list = exactly what the baseline dictionary outputs.
    # Full data, final table: 3,912,417 lines read, 2,845,256 aligned + 618,629 off-by-one.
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

    # franco_tokens: tokenize a NEW line exactly like the training pairs of THIS table
    # (same join groups). If training and predicting tokenized differently, lookups would fail.
    def franco_tokens(self, text):
        """Tokenise a Franco line exactly like the training pairs of THIS table."""
        return d_franco_tokens(text, self.join)

    # save / load: store the table as a pickle file in models/ (not in git; 239 MB final).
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

    # set_options: change k-NN settings; clears the cache and, if needed, the index.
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
    # k-NN ANSWER CACHE. The k-NN search is the slow part (~32 ms per unseen word, ~400 s per
    # 20k lines), so answers are saved to models/knn_cache_*.pkl and reused.
    # _settings = the settings the saved answers depend on.
    def _settings(self):
        return (self.knn_k, self.min_sim, self.index_min_count, tuple(self.ngrams), len(self.table))

    # load_cache: load saved answers only if they were made with the same settings. Smart case:
    # if ONLY min_sim changed, the neighbours are still valid, so answers are rebuilt from them
    # without searching again.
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

    # _answer: candidates for an UNSEEN word from its neighbours:
    #    score(arabic) = SUM over neighbours with sim >= min_sim of  sim * (score in that neighbour's list)
    #    then normalised so the scores add up to 1.
    # No neighbour similar enough -> letter rules (source "rule").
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

    # save_cache: write to a .tmp file, then rename. So a crash never leaves a half-written file.
    def save_cache(self, path):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path + ".tmp", "wb") as f:
            pickle.dump({"settings": self._settings(), "cache": self._cache}, f, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(path + ".tmp", path)

    # ---------- TF-IDF char n-gram index ----------
    # build_index: R1's CORE (the TF-IDF char n-gram k-NN).
    #   words = known Franco words seen >= 2 times that contain a Latin letter (1.4M on full data)
    #   TfidfVectorizer(analyzer="char_wb"): pieces stay inside word boundaries; the word is padded
    #      with spaces so " 3a" (start) and "za " (end) are their own pieces
    #   ngram_range=(2, 4): pieces of 2-4 letters
    #   sublinear_tf=True: tf -> 1 + log(tf), so a repeated piece does not dominate
    #   TF-IDF: a piece found in almost every word (like "a") gets low weight; rare pieces get high weight
    #   NearestNeighbors(metric="cosine", algorithm="brute"): exact search over sparse vectors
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

    # neighbours: for a list of words, the k nearest known words. sklearn returns cosine
    # DISTANCE, so similarity = 1 - distance.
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
    # lookup: THE MAIN FUNCTION every model calls. For each distinct word, in this order:
    #   1. in the table -> its list ("seen")
    #   2. no Latin letter: number -> copy it; punctuation -> letter rules (? -> ؟)
    #   3. k-NN switched off -> letter rules
    #   4. already in the saved cache -> reuse it
    #   5. otherwise -> k-NN, done in ONE batched query (chunks of 2,000)
    # Every word gets at least one candidate, so every line always gets an output (team rule).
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
