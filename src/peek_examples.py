"""
Cleaning - Step 0b: LOOK at real examples before deciding the cleaning rules.
Prints a few examples for each question. Nothing is changed or saved.

    python src/peek_examples.py > results/peek.txt

(The '> results/peek.txt' saves the output to a file - open it in VS Code,
because the Windows terminal often shows Arabic letters wrongly.)
"""
import re
import warnings
from collections import Counter

import pandas as pd

warnings.filterwarnings("ignore")
df = pd.read_csv("data/train.csv", nrows=200000)
df["franco"] = df["franco"].astype(str)
df["egyptian"] = df["egyptian"].astype(str)
SHOW = 6  # examples per question


def show(title, mask, cut=150):
    sub = df[mask]
    print("=" * 80)
    print(f"{title}   [{len(sub)} lines]")
    print("=" * 80)
    for fr, eg in zip(sub["franco"].head(SHOW), sub["egyptian"].head(SHOW)):
        print(f"FR: {fr[:cut]}")
        print(f"AR: {eg[:cut]}\n")


# 1. repeated letters: typos or real?
print("=" * 80)
print("1. most common WORDS with a letter repeated 3+ times")
print("=" * 80)
found = Counter(m.group(0) for s in df["franco"] for m in re.finditer(r"\S*([A-Za-z])\1\1\S*", s))
for w, c in found.most_common(25):
    print(f"   {w:25s} {c}")
print()

# 2. diacritics: which ones, and how many per line?
diac = re.compile(r"[ً-ْ]")
names = {"ً": "fathatan ً", "ٌ": "dammatan ٌ", "ٍ": "kasratan ٍ",
         "َ": "fatha َ", "ُ": "damma ُ", "ِ": "kasra ِ",
         "ّ": "shadda ّ", "ْ": "sukun ْ"}
cnt = Counter(c for s in df["egyptian"] for c in diac.findall(s))
total_chars = df["egyptian"].str.len().sum()
print("=" * 80)
print("2. which diacritics appear (and share of ALL Arabic characters)")
print("=" * 80)
for c, k in cnt.most_common():
    print(f"   {names.get(c, c):14s} {k:>8}   ({k / total_chars:.3%} of all characters)")
print(f"   ALL diacritics together: {sum(cnt.values()) / total_chars:.3%} of all characters\n")
show("2b. lines with diacritics", df["egyptian"].str.contains(diac))

# 3. length ratio near our planned cut (0.5 and 2.5)
ratio = df["franco"].str.len() / df["egyptian"].str.len().clip(lower=1)
print("=" * 80)
print("3. how many lines in each ratio range")
print("=" * 80)
bins = [0, 0.33, 0.5, 0.7, 0.9, 1.5, 2.0, 2.5, 3, 100]
print(pd.cut(ratio, bins).value_counts().sort_index().to_string(), "\n")
show("3b. ratio between 0.5 and 0.7 (keep or drop?)", (ratio > 0.5) & (ratio < 0.7))
show("3c. ratio between 2.0 and 2.5 (keep or drop?)", (ratio > 2.0) & (ratio < 2.5))

# 4. tatweel
show("4. lines with tatweel", df["egyptian"].str.contains("ـ"))

# 5. Arabic letters inside Franco
show("5. Arabic letters inside Franco", df["franco"].str.contains(r"[؀-ۿ]"))

# 6. English in Arabic: kept as English?
show("6. Arabic side has English letters", df["egyptian"].str.contains(r"[A-Za-z]"))

# 7. capital letters in Franco but NOT English in Arabic
#    (= capitals just because it starts a sentence or a name written in Arabic)
show("7. Franco has capitals, Arabic has no English",
     df["franco"].str.contains(r"[A-Z]") & ~df["egyptian"].str.contains(r"[A-Za-z]"))

# 8. the digit 3 / 7 / 2 used as a NUMBER, not a letter
show("8. digits standing alone (real numbers?)", df["franco"].str.contains(r"(?<![A-Za-z])[0-9]+(?![A-Za-z])"))

# 9. punctuation: what Franco punctuation becomes in Arabic
pf = Counter(c for s in df["franco"] for c in s if not c.isalnum() and not c.isspace())
pa = Counter(c for s in df["egyptian"] for c in s if not c.isalnum() and not c.isspace())
print("=" * 80)
print("9. punctuation counts")
print("=" * 80)
print("   Franco:", pf.most_common(15))
print("   Arabic:", pa.most_common(15))