"""
Cleaning - Step 0: MEASURE before we clean.
Looks at the first 200,000 line pairs of train.csv and answers the questions
from our cleaning plan. Nothing is changed or saved.

    python src/measure_lines.py
"""
import re
import warnings

warnings.filterwarnings("ignore")  # hide a harmless pandas warning

import pandas as pd

# ---- 1. load a sample (200k lines is enough to see patterns, and safe for RAM)
df = pd.read_csv("data/train.csv", nrows=200000)
df["franco"] = df["franco"].astype(str)
df["egyptian"] = df["egyptian"].astype(str)
n = len(df)
print(f"line pairs checked: {n}\n")


def pct(mask):
    """mask = True/False for every line -> how many % are True"""
    return f"{mask.sum():>7} lines ({mask.mean():.2%})"


# ---- 2. line lengths -> helps us choose the 'too long' limit
f_len = df["franco"].str.len()
e_len = df["egyptian"].str.len()
print("Franco line length (characters):")
for q in [0.50, 0.90, 0.95, 0.99, 1.00]:
    print(f"   {int(q * 100):>3}% of lines are shorter than {int(f_len.quantile(q))}")

# ---- 3. length ratio -> finds pairs that are probably NOT translations
ratio = f_len / e_len.clip(lower=1)
print("\nlength ratio (Franco length / Arabic length):")
print(f"   typical (middle) ratio: {ratio.median():.2f}")
print("   ratio > 3 (Franco much longer):  ", pct(ratio > 3))
print("   ratio < 0.33 (Arabic much longer):", pct(ratio < 0.33))

# ---- 4. questions for the Franco side
print("\nFranco side:")
print("   has capital letters:           ", pct(df["franco"].str.contains(r"[A-Z]")))
print("   has a letter repeated 3+ times:", pct(df["franco"].str.contains(r"(?:([a-z])\1\1)", flags=re.I)))
print("   has Arabic letters inside:     ", pct(df["franco"].str.contains(r"[؀-ۿ]")))
print("   has double spaces:             ", pct(df["franco"].str.contains("  ")))

# ---- 5. questions for the Arabic side
print("\nArabic side:")
print("   has diacritics (tashkeel):     ", pct(df["egyptian"].str.contains(r"[ً-ْ]")))
print("   has tatweel (ـ):               ", pct(df["egyptian"].str.contains("ـ")))
print("   has Latin letters (English):   ", pct(df["egyptian"].str.contains(r"[A-Za-z]")))
print("   has double spaces:             ", pct(df["egyptian"].str.contains("  ")))

# ---- 6. show a few suspicious pairs so we can look with our own eyes
print("\n5 pairs with the most extreme length ratio:")
odd = df.assign(r=ratio).sort_values("r").iloc[[0, 1, -1, -2, -3]]
for fr, eg in zip(odd["franco"], odd["egyptian"]):
    print(f"   FRANCO: {fr[:80]}\n   ARABIC: {eg[:80]}\n")