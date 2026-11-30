# eda_noise.py
# Step 4a of Person A: measure the noise BEFORE writing clean.py.
# We test the TA's tips ourselves: for each kind of noise we count
# how many lines have it (percent) and save a few examples.
#
# Run from the repo root:
#   python -X utf8 src/eda_noise.py data/dataset.csv
# Optional: number of docs to sample (default 50000, use 0 for ALL docs):
#   python -X utf8 src/eda_noise.py data/dataset.csv 0
#
# Output (UTF-8, open in VS Code, not the terminal):
#   results/eda_report.txt       -> numbers + 5 examples per group
#   results/eda_examples/*.txt   -> up to 300 examples per group, to read by eye

import csv
import os
import random
import re
import sys
from collections import Counter

csv.field_size_limit(10**9)

# ---------- settings ----------
DATA_PATH = "dataset.csv"
SAMPLE_DOCS = 50000
if len(sys.argv) > 1:
    DATA_PATH = sys.argv[1]
if len(sys.argv) > 2:
    SAMPLE_DOCS = int(sys.argv[2])

SHOW_IN_REPORT = 5
SAVE_PER_GROUP = 300
random.seed(42)

# ---------- character patterns ----------
ARABIC_LETTER = re.compile(r"[ء-يٱ-ۓۺ-ۿ]")
ARABIC_WORD = re.compile(r"^[؀-ۿݐ-ݿﭐ-﷿ﹰ-﻿]+$")
LATIN_LETTER = re.compile(r"[A-Za-z]")
LATIN_WORD = re.compile(r"[A-Za-z]{2,}")
WEST_DIGIT = re.compile(r"[0-9]")
ARABIC_DIGIT = re.compile(r"[٠-٩]")
PERSIAN_DIGIT = re.compile(r"[۰-۹]")
EMOJI = re.compile(
    "[\U0001F300-\U0001FAFF"   # pictures, faces, hands...
    "\U0001F1E6-\U0001F1FF"    # flags
    "☀-➿"            # sun, hearts, check marks...
    "⬀-⯿"            # stars, arrows
    "️‍⃣]"      # emoji glue characters
)
URL = re.compile(r"https?://\S+|www\.\S+")
MENTION = re.compile(r"@\w+")
HASHTAG = re.compile(r"#\w+")
REPEAT3 = re.compile(r"(.)\1\1")
UPPER = re.compile(r"[A-Z]")
DIACRITIC = re.compile(r"[ً-ْ]")
TATWEEL = re.compile(r"ـ")
LAUGH_AR = re.compile(r"ههه")
ONLY_DIGITS = re.compile(r"^[0-9]+$")


# ---------- helpers ----------
def short(text):
    text = text.replace("\n", " ")
    if len(text) > 200:
        text = text[:200] + " ..."
    return text


groups = {}       # group name -> number of lines
examples = {}     # group name -> list of example strings
GROUP_ORDER = []


def hit(name, franco, arabic, note=""):
    if name not in groups:
        groups[name] = 0
        examples[name] = []
        GROUP_ORDER.append(name)
    groups[name] += 1
    if len(examples[name]) < SAVE_PER_GROUP:
        ex = "FR: " + short(franco) + "\nAR: " + short(arabic)
        if note != "":
            ex = ex + "\nNOTE: " + note
        examples[name].append(ex)


# ---------- read the data ----------
print("Reading", DATA_PATH)
docs = []
f = open(DATA_PATH, encoding="utf-8", newline="")
reader = csv.DictReader(f)
for row in reader:
    docs.append((row["Franco"], row["Egyptian"]))
f.close()
print("Docs in file:", len(docs))

if SAMPLE_DOCS > 0 and SAMPLE_DOCS < len(docs):
    docs = random.sample(docs, SAMPLE_DOCS)
print("Docs used:", len(docs))

# ---------- counters ----------
total_lines = 0
docs_line_mismatch = 0
aligned_lines = 0                  # same number of words on both sides
franco_chars = Counter()
arabic_chars = Counter()

# franco token that is only digits -> what is on the Arabic side?
num_tok_total = 0
num_to_west_digits = 0
num_to_arabic_digits = 0
num_to_letters = 0
num_to_other = 0

# Arabic word inside Franco / Latin word inside Arabic (word level)
fr_arabic_words = 0
fr_words_total = 0
ar_latin_words = 0
ar_words_total = 0
ar_latin_same_as_fr = 0            # Latin word in Arabic is copied from Franco

def split_lines(text):
    # MUST be the same as lines() in split.py: cut on \n, strip each line,
    # and DROP empty lines. (Franco often has a blank line between
    # paragraphs while Arabic does not; keeping empty lines made us skip
    # 31% of docs instead of ~11.5%.)
    return [l.strip() for l in text.split("\n") if l.strip()]


for franco_doc, arabic_doc in docs:
    fr_lines = split_lines(franco_doc)
    ar_lines = split_lines(arabic_doc)
    if len(fr_lines) != len(ar_lines) or not fr_lines:
        docs_line_mismatch += 1
        continue

    for i in range(len(fr_lines)):
        fr = fr_lines[i].strip()
        ar = ar_lines[i].strip()
        if fr == "" and ar == "":
            continue
        total_lines += 1

        for ch in fr:
            franco_chars[ch] += 1
        for ch in ar:
            arabic_chars[ch] += 1

        if fr == "" or ar == "":
            hit("empty_one_side", fr, ar)
            continue

        # --- TA tip 2: Arabic letters in Franco ---
        n_ar_in_fr = len(ARABIC_LETTER.findall(fr))
        n_lat_in_fr = len(LATIN_LETTER.findall(fr))
        if n_ar_in_fr > 0:
            if n_ar_in_fr > n_lat_in_fr:
                hit("tip2_franco_MOSTLY_arabic", fr, ar)
            else:
                hit("tip2_franco_has_some_arabic", fr, ar)

        # --- TA tip 3: English in Arabic ---
        n_lat_in_ar = len(LATIN_LETTER.findall(ar))
        n_ar_in_ar = len(ARABIC_LETTER.findall(ar))
        if n_lat_in_ar > 0:
            if n_lat_in_ar > n_ar_in_ar:
                hit("tip3_arabic_MOSTLY_latin", fr, ar)
            else:
                hit("tip3_arabic_has_some_latin", fr, ar)

        # --- TA tip 4: emojis ---
        if EMOJI.search(fr) or EMOJI.search(ar):
            hit("tip4_emoji_any_side", fr, ar)
            if EMOJI.search(fr) and not EMOJI.search(ar):
                hit("tip4_emoji_only_in_franco", fr, ar)
            if EMOJI.search(ar) and not EMOJI.search(fr):
                hit("tip4_emoji_only_in_arabic", fr, ar)

        # --- TA tip 5: digits in the Arabic column ---
        if WEST_DIGIT.search(ar):
            hit("tip5_arabic_has_0-9", fr, ar)
        if ARABIC_DIGIT.search(ar):
            hit("tip5_arabic_has_arabic_digits", fr, ar)
        if PERSIAN_DIGIT.search(ar):
            hit("tip5_arabic_has_persian_digits", fr, ar)
        if ARABIC_DIGIT.search(fr):
            hit("franco_has_arabic_digits", fr, ar)

        # --- other things to discover (tip 6) ---
        if URL.search(fr) or URL.search(ar):
            hit("url", fr, ar)
        if MENTION.search(fr) or MENTION.search(ar):
            hit("mention_@", fr, ar)
        if HASHTAG.search(fr) or HASHTAG.search(ar):
            hit("hashtag_#", fr, ar)
        if REPEAT3.search(fr):
            hit("franco_char_repeated_3+", fr, ar)
        if REPEAT3.search(ar):
            hit("arabic_char_repeated_3+", fr, ar)
        if LAUGH_AR.search(ar):
            hit("arabic_laugh_hhh", fr, ar)
        if UPPER.search(fr):
            hit("franco_has_uppercase", fr, ar)
        if DIACRITIC.search(ar):
            hit("arabic_has_diacritics", fr, ar)
        if TATWEEL.search(ar):
            hit("arabic_has_tatweel", fr, ar)
        if "?" in ar:
            hit("arabic_uses_english_question_mark", fr, ar)
        if "؟" in ar:
            hit("arabic_uses_arabic_question_mark", fr, ar)
        if "," in ar:
            hit("arabic_uses_english_comma", fr, ar)

        # --- word level (only when both sides have the same word count) ---
        fr_words = fr.split()
        ar_words = ar.split()
        fr_words_total += len(fr_words)
        ar_words_total += len(ar_words)
        for w in fr_words:
            if ARABIC_WORD.match(w):
                fr_arabic_words += 1
        for w in ar_words:
            if LATIN_WORD.search(w):
                ar_latin_words += 1
                if w in fr_words:
                    ar_latin_same_as_fr += 1

        if len(fr_words) != len(ar_words):
            hit("word_count_differs", fr, ar,
                str(len(fr_words)) + " vs " + str(len(ar_words)) + " words")
            continue
        aligned_lines += 1

        # Franco token that is ONLY digits: number or Arabizi letter?
        for j in range(len(fr_words)):
            fw = fr_words[j]
            aw = ar_words[j]
            if not ONLY_DIGITS.match(fw):
                continue
            num_tok_total += 1
            if WEST_DIGIT.search(aw):
                num_to_west_digits += 1
            elif ARABIC_DIGIT.search(aw):
                num_to_arabic_digits += 1
            elif ARABIC_LETTER.search(aw):
                num_to_letters += 1
                hit("number_written_as_arabic_WORD", fr, ar, fw + " -> " + aw)
            else:
                num_to_other += 1


# ---------- write the report ----------
os.makedirs("results/eda_examples", exist_ok=True)
out = open("results/eda_report.txt", "w", encoding="utf-8")


def w(line=""):
    out.write(line + "\n")


def pct(a, b):
    if b == 0:
        return "0.00%"
    return "%.2f%%" % (100.0 * a / b)


w("EDA noise report")
w("data: " + DATA_PATH + "   docs used: " + str(len(docs)))
w("docs skipped (line counts differ): " + str(docs_line_mismatch))
w("line pairs checked: " + str(total_lines))
w("lines with SAME word count both sides: " + str(aligned_lines)
  + " (" + pct(aligned_lines, total_lines) + ")")
w()
w("=== Groups (percent of line pairs), biggest first ===")
for name in sorted(GROUP_ORDER, key=lambda g: -groups[g]):
    w("%-36s %9d   %s" % (name, groups[name], pct(groups[name], total_lines)))
w()
w("=== Word level ===")
w("Franco words that are pure Arabic script: %d of %d (%s)"
  % (fr_arabic_words, fr_words_total, pct(fr_arabic_words, fr_words_total)))
w("Arabic-column words with Latin letters:  %d of %d (%s)"
  % (ar_latin_words, ar_words_total, pct(ar_latin_words, ar_words_total)))
w("   ...of those, copied as-is from Franco: %d (%s)"
  % (ar_latin_same_as_fr, pct(ar_latin_same_as_fr, ar_latin_words)))
w()
w("=== Franco tokens made only of digits (aligned lines) ===")
w("total: %d" % num_tok_total)
w("  -> 0-9 digits in Arabic : %d (%s)" % (num_to_west_digits, pct(num_to_west_digits, num_tok_total)))
w("  -> ٠-٩ digits in Arabic : %d (%s)" % (num_to_arabic_digits, pct(num_to_arabic_digits, num_tok_total)))
w("  -> Arabic letters/word  : %d (%s)" % (num_to_letters, pct(num_to_letters, num_tok_total)))
w("  -> other                : %d (%s)" % (num_to_other, pct(num_to_other, num_tok_total)))
w()

w("=== Strange characters in FRANCO (not a-z A-Z 0-9 space) - top 60 ===")
shown = 0
for ch, c in franco_chars.most_common():
    if re.match(r"[a-zA-Z0-9 ]", ch):
        continue
    w("  %r  U+%04X  %d" % (ch, ord(ch), c))
    shown += 1
    if shown == 60:
        break
w()
w("=== Strange characters in ARABIC (not Arabic letters / space) - top 60 ===")
shown = 0
for ch, c in arabic_chars.most_common():
    if ch == " " or ARABIC_LETTER.match(ch):
        continue
    w("  %r  U+%04X  %d" % (ch, ord(ch), c))
    shown += 1
    if shown == 60:
        break
w()

w("=== Examples (first %d per group; more in results/eda_examples/) ===" % SHOW_IN_REPORT)
for name in GROUP_ORDER:
    w()
    w("----- " + name + " -----")
    for ex in examples[name][:SHOW_IN_REPORT]:
        w(ex)
        w()
out.close()

for name in GROUP_ORDER:
    ef = open("results/eda_examples/" + name + ".txt", "w", encoding="utf-8")
    for ex in examples[name]:
        ef.write(ex + "\n\n")
    ef.close()

print("Done. Open results/eda_report.txt")