"""
CER, WER and exact-match accuracy - the 3 numbers the project asks for.
Everyone on the team must use THIS file so our numbers are comparable.

CER = (total character edits needed) / (total characters in the gold answers)
WER = same idea but counting whole words.
Lower is better for both. Exact match = % of sentences predicted perfectly.

Speed: if the `rapidfuzz` library is installed (pip install rapidfuzz), the edit
distance is computed in C, which is much faster. If not, we fall back to the plain
Python version below. BOTH give exactly the same numbers (checked on 20k val lines).
"""


def edit_distance_python(a, b):
    """Levenshtein distance between two sequences (strings or word lists).
    Plain Python: slow, but needs no library. Kept as a backup and for checking."""
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1,            # deletion
                           cur[j - 1] + 1,         # insertion
                           prev[j - 1] + (ca != cb)))  # substitution
        prev = cur
    return prev[-1]


try:
    from rapidfuzz.distance import Levenshtein as _Levenshtein

    def edit_distance(a, b):
        """Levenshtein distance (fast, rapidfuzz). Works on strings and word lists."""
        return _Levenshtein.distance(a, b)

    ENGINE = "rapidfuzz (fast)"
except ImportError:
    edit_distance = edit_distance_python
    ENGINE = "plain Python (slow) - run: pip install rapidfuzz"


def score(preds, golds):
    assert len(preds) == len(golds), "preds and golds must have the same length"
    char_err = char_tot = word_err = word_tot = exact = 0
    for p, g in zip(preds, golds):
        p, g = str(p).strip(), str(g).strip()
        char_err += edit_distance(p, g)
        char_tot += max(len(g), 1)
        pw, gw = p.split(), g.split()
        word_err += edit_distance(pw, gw)
        word_tot += max(len(gw), 1)
        exact += int(p == g)
    n = max(len(golds), 1)
    return {"CER": char_err / char_tot, "WER": word_err / word_tot, "EXACT": exact / n}


if __name__ == "__main__":
    print("edit distance engine:", ENGINE)
    print(score(["انا عايزة اروح"], ["أنا عايزة أروح"]))
