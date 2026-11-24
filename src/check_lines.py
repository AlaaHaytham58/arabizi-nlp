"""
Check: does each Franco line match one Arabic line?
Reads only the first 20,000 rows, so it is safe for RAM.

    python src/check_lines.py
"""
import pandas as pd

df = pd.read_csv("data/dataset.csv", nrows=20000).dropna(subset=["Franco", "Egyptian"])


def lines(text):
    # split on new lines and drop empty lines
    return [l for l in str(text).split("\n") if l.strip()]


f_lines = df["Franco"].map(lines).map(len)
e_lines = df["Egyptian"].map(lines).map(len)
same = (f_lines == e_lines)

print("rows checked:", len(df))
print(f"rows where Franco and Arabic have the SAME number of lines: {same.mean():.1%}")
print("average lines per row:", round(f_lines.mean(), 1))
print("average characters per row (Franco):", int(df["Franco"].str.len().mean()))
print("longest row (Franco chars):", int(df["Franco"].str.len().max()))

# do the lines look like real pairs? compare their lengths
ratio = df["Franco"].str.len() / df["Egyptian"].str.len()
print(f"rows where Franco is more than 2x longer or shorter than Arabic: {((ratio > 2) | (ratio < 0.5)).mean():.1%}")
