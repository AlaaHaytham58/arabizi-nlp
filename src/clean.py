"""
clean.py - Step 4 of Person A: apply the FINAL cleaning rules to the split files.

Run from the repo root:
    python -X utf8 src/clean.py          # ALL lines (takes a few minutes)
    python -X utf8 src/clean.py 1000     # TEST RUN: only the first 1000 lines of each split

Reads:   data/train.csv, data/val.csv, data/test.csv          (made by split.py)
Writes:  data/train_clean.csv, data/val_clean.csv, data/test_clean.csv
             same columns as the input: row_id, line_no, franco, egyptian
         results/clean_report.txt       -> how many lines each rule changed / dropped + examples
         results/clean_examples/*.txt   -> up to 200 examples per rule, to read by eye
         results/clean_spotcheck.txt    -> 20 random KEPT pairs (before -> after) to check by eye
The original split files are never changed.

What happens to every line pair, in this order:
  CHANGE the text
    1. nfkc_franco       Franco: NFKC (fancy/full-width letters -> plain letters)
    2. emoji_removed     both: delete emoji characters
    3. digits_franco     Franco: ٠-٩ / ۰-۹ -> 0-9
       digits_arabic     Arabic: ٠-٩ / ۰-۹ -> 0-9   (see DIGITS below)
    4. spaces_fixed      both: strip + collapse many spaces into one
    5. tip3_copied_english
                         an English word that is in the Arabic line AND in the Franco
                         line was copied, not transliterated -> delete it from both sides
  DROP the pair (a dropped pair is counted once, under the FIRST rule that drops it)
    a. empty_side        one side is empty
    b. franco_has_arabic Franco has any Arabic letter
    c. arabic_has_latin  Arabic still has a Latin letter (after step 5)
    d. length_ratio      len(franco) / len(arabic) is outside MIN_RATIO..MAX_RATIO
    e. franco_too_long   (train only) Franco line longer than MAX_FRANCO_LEN_TRAIN
                         AND it could not be split into sentences (see below)
  SPLIT long train lines (long_line_split)
    A train line longer than MAX_FRANCO_LEN_TRAIN is cut into sentences on both sides
    (after . ! ? ؟ … and a space). If both sides have the SAME number of sentences and
    every sentence pair passes the ratio rule and is not too long, we keep the sentence
    pairs as separate rows. Otherwise the line is dropped (rule e).
    Why: long lines are only ~3.7% of train lines but hold ~15% of all the text.
    The pieces keep the row_id and line_no of the long line (so in train_clean.csv
    one row_id + line_no can appear several times, in sentence order).
    Val and test are never split.

NOTE for teammates: read the *_clean.csv files with
    pd.read_csv(path, keep_default_na=False)
otherwise pandas turns lines like "NA" or "null" into empty values.
"""
import csv
import os
import random
import re
import sys
import unicodedata
from collections import Counter

csv.field_size_limit(10**9)

# ---------------- settings ----------------
DIGITS = "western"   # how numbers are written on the ARABIC side:
                     #   "western" -> 0-9  (88% of the digits in our data are written like this)
                     #   "eastern" -> ٠-٩
                     #   "keep"    -> do not touch
                     # Franco digits are ALWAYS made 0-9 (that is what the test input uses).
MIN_RATIO = 0.7
MAX_RATIO = 2.0
MAX_FRANCO_LEN_TRAIN = 600
SPLITS = ["train", "val", "test"]

REPORT_EXAMPLES = 5      # examples per rule inside clean_report.txt
SAVE_EXAMPLES = 200      # examples per rule inside results/clean_examples/
SPOTCHECK = 20           # random kept pairs for the spot check
random.seed(42)

CHANGE_RULES = ["nfkc_franco", "emoji_removed", "digits_franco", "digits_arabic",
                "spaces_fixed", "tip3_copied_english", "long_line_split"]
DROP_RULES = ["empty_side", "franco_has_arabic", "arabic_has_latin",
              "length_ratio", "franco_too_long"]

# ---------------- character patterns ----------------
# Same patterns as eda_noise.py, so the numbers can be compared.
ARABIC_LETTER = re.compile("[ء-يٱ-ۓۺ-ۿ]")
LATIN_LETTER = re.compile("[A-Za-z]")
EMOJI = re.compile(
    "["
    "\U0001F300-\U0001FAFF"   # pictures, faces, hands...
    "\U0001F1E6-\U0001F1FF"   # flags
    "☀-➿"           # sun, hearts, check marks...
    "⬀-⯿"           # stars, arrows
    "️‍⃣"      # invisible emoji "glue" characters
    "]"
)
EDGE_PUNCT = re.compile(r"^\W+|\W+$")   # punctuation at the start / end of a word
SENT_END = re.compile(r"(?<=[.!?؟…])\s+")   # the space(s) right after . ! ? ؟ …

WEST = "0123456789"
EAST = "٠١٢٣٤٥٦٧٨٩"      # Arabic-Indic digits
PERSIAN = "۰۱۲۳۴۵۶۷۸۹"   # Persian digits (look almost the same)
TO_WEST = str.maketrans(EAST + PERSIAN, WEST + WEST)
TO_EAST = str.maketrans(WEST + PERSIAN, EAST + EAST)
if DIGITS == "western":
    ARABIC_DIGIT_TABLE = TO_WEST
elif DIGITS == "eastern":
    ARABIC_DIGIT_TABLE = TO_EAST
else:
    ARABIC_DIGIT_TABLE = None


# ---------------- small helpers ----------------
def fix_spaces(text):
    # split() cuts on ANY run of spaces/tabs, so joining back gives single spaces
    return " ".join(text.split())


def core(word):
    # the word without punctuation around it, lower case: "(Google)," -> "google"
    return EDGE_PUNCT.sub("", word).lower()


def drop_words(words, budget):
    # remove words whose core is in `budget`, at most budget[core] times
    kept = []
    for w in words:
        k = core(w)
        if budget.get(k, 0) > 0:
            budget[k] -= 1
        else:
            kept.append(w)
    return kept


def remove_copied_english(fr, ar):
    """Tip 3. Returns (franco, arabic, number_of_words_removed_from_arabic)."""
    ar_words = ar.split()
    latin_in_ar = Counter(core(w) for w in ar_words if LATIN_LETTER.search(w))
    if not latin_in_ar:
        return fr, ar, 0
    fr_words = fr.split()
    in_fr = Counter(core(w) for w in fr_words)
    # only words that really are in BOTH lines; remove them as many times as
    # they appear in both (so "app" twice in Franco but once in Arabic -> remove once)
    budget = {k: min(n, in_fr[k]) for k, n in latin_in_ar.items() if in_fr[k] > 0}
    if not budget:
        return fr, ar, 0
    removed = sum(budget.values())
    new_ar = drop_words(ar_words, dict(budget))
    new_fr = drop_words(fr_words, dict(budget))
    return " ".join(new_fr), " ".join(new_ar), removed


def clean_franco_input(text):
    """The Franco-side changes only. make_submission.py must use this on the
    Kaggle test input, so the model sees text cleaned the same way as in training.
    (Tip 3 is NOT here: it needs the Arabic line.)"""
    text = unicodedata.normalize("NFKC", text)
    text = EMOJI.sub("", text)
    text = text.translate(TO_WEST)
    return fix_spaces(text)


def clean_pair(fr, ar, split):
    """Clean one line pair.
    Returns (franco, arabic, changes, drop_reason, note, words_removed).
    drop_reason is None when the pair is kept.
    words_removed = how many copied English words tip 3 removed."""
    changes = []

    # 1. NFKC on Franco
    new = unicodedata.normalize("NFKC", fr)
    if new != fr:
        changes.append("nfkc_franco")
        fr = new

    # 2. delete emoji on both sides
    new_fr, new_ar = EMOJI.sub("", fr), EMOJI.sub("", ar)
    if new_fr != fr or new_ar != ar:
        changes.append("emoji_removed")
        fr, ar = new_fr, new_ar

    # 3. digits
    new = fr.translate(TO_WEST)
    if new != fr:
        changes.append("digits_franco")
        fr = new
    if ARABIC_DIGIT_TABLE is not None:
        new = ar.translate(ARABIC_DIGIT_TABLE)
        if new != ar:
            changes.append("digits_arabic")
            ar = new

    # 4. spaces
    new_fr, new_ar = fix_spaces(fr), fix_spaces(ar)
    if new_fr != fr or new_ar != ar:
        changes.append("spaces_fixed")
        fr, ar = new_fr, new_ar

    # 5. tip 3: English words copied into the Arabic column
    note = ""
    fr, ar, removed = remove_copied_english(fr, ar)
    if removed:
        changes.append("tip3_copied_english")
        note = "%d copied word(s) removed" % removed

    # ---- drop checks, in order ----
    if fr == "" or ar == "":
        return fr, ar, changes, "empty_side", note, removed
    if ARABIC_LETTER.search(fr):
        return fr, ar, changes, "franco_has_arabic", note, removed
    if LATIN_LETTER.search(ar):
        left = [w for w in ar.split() if LATIN_LETTER.search(w)]
        return fr, ar, changes, "arabic_has_latin", "Latin left in Arabic: " + " ".join(left[:5]), removed
    ratio = len(fr) / len(ar)
    if ratio < MIN_RATIO or ratio > MAX_RATIO:
        return fr, ar, changes, "length_ratio", "ratio = %.2f" % ratio, removed
    if split == "train" and len(fr) > MAX_FRANCO_LEN_TRAIN:
        return fr, ar, changes, "franco_too_long", "Franco length = %d" % len(fr), removed
    return fr, ar, changes, None, note, removed


def split_long_pair(fr, ar):
    """Cut an (already cleaned) long line pair into sentence pairs.
    Returns a list of (franco_sentence, arabic_sentence),
    or None when it cannot be split safely."""
    fr_sents = SENT_END.split(fr)
    ar_sents = SENT_END.split(ar)
    if len(fr_sents) < 2 or len(fr_sents) != len(ar_sents):
        return None                      # one huge sentence, or counts differ
    for f, a in zip(fr_sents, ar_sents):
        if f == "" or a == "":
            return None
        ratio = len(f) / len(a)
        if ratio < MIN_RATIO or ratio > MAX_RATIO or len(f) > MAX_FRANCO_LEN_TRAIN:
            return None                  # one bad piece -> do not trust the whole split
    return list(zip(fr_sents, ar_sents))


# ---------------- report helpers ----------------
def short(text, n=300):
    return text if len(text) <= n else text[:n] + " ..."


def make_example(split, row_id, line_no, fr0, ar0, fr, ar, note):
    ex = "[%s  doc %s  line %s]\n" % (split, row_id, line_no)
    ex += "BEFORE FR: " + short(fr0) + "\nBEFORE AR: " + short(ar0) + "\n"
    if fr != fr0 or ar != ar0:
        ex += "AFTER  FR: " + short(fr) + "\nAFTER  AR: " + short(ar) + "\n"
    if note:
        ex += "NOTE: " + note + "\n"
    return ex


def make_split_example(split, row_id, line_no, pieces):
    ex = "[%s  doc %s  line %s]  split into %d sentence pairs\n" % (split, row_id, line_no, len(pieces))
    for i, (f, a) in enumerate(pieces, 1):
        ex += "%2d FR: %s\n%2d AR: %s\n" % (i, short(f), i, short(a))
    return ex


def main():
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    os.makedirs("results/clean_examples", exist_ok=True)

    stats = {s: Counter() for s in SPLITS}
    examples = {r: [] for r in CHANGE_RULES + DROP_RULES}
    words_removed = 0
    spot = []          # random sample of kept pairs ("reservoir sampling")
    kept_seen = 0

    for split in SPLITS:
        src = "data/%s.csv" % split
        dst = "data/%s_clean.csv" % split
        print("cleaning", src, "->", dst)
        st = stats[split]
        with open(src, encoding="utf-8", newline="") as fin, \
                open(dst, "w", encoding="utf-8", newline="") as fout:
            reader = csv.DictReader(fin)
            writer = csv.writer(fout)
            writer.writerow(["row_id", "line_no", "franco", "egyptian"])
            for n, row in enumerate(reader):
                if limit and n >= limit:
                    break
                fr0, ar0 = row["franco"], row["egyptian"]
                fr, ar, changes, reason, note, removed = clean_pair(fr0, ar0, split)
                st["lines_in"] += 1
                words_removed += removed

                for c in changes:
                    st[c] += 1
                    if len(examples[c]) < SAVE_EXAMPLES:
                        tip3_note = "%d copied word(s) removed" % removed if c == "tip3_copied_english" else ""
                        examples[c].append(make_example(split, row["row_id"], row["line_no"],
                                                        fr0, ar0, fr, ar, tip3_note))

                # a long train line: try to rescue it by splitting it into sentences
                pieces = [(fr, ar)]
                if reason == "franco_too_long":
                    sentence_pairs = split_long_pair(fr, ar)
                    if sentence_pairs is not None:
                        reason = None                 # rescued, not dropped
                        pieces = sentence_pairs
                        st["long_line_split"] += 1
                        st["split_pieces"] += len(pieces)
                        if len(examples["long_line_split"]) < SAVE_EXAMPLES:
                            examples["long_line_split"].append(
                                make_split_example(split, row["row_id"], row["line_no"], pieces))

                if reason is not None:
                    st[reason] += 1
                    if len(examples[reason]) < SAVE_EXAMPLES:
                        examples[reason].append(make_example(split, row["row_id"], row["line_no"],
                                                             fr0, ar0, fr, ar, note))
                    continue

                st["lines_kept"] += 1
                for i, (pf, pa) in enumerate(pieces):
                    writer.writerow([row["row_id"], row["line_no"], pf, pa])
                    st["rows_out"] += 1

                    # keep a fair random sample of SPOTCHECK written rows
                    kept_seen += 1
                    if len(pieces) == 1:
                        item = make_example(split, row["row_id"], row["line_no"], fr0, ar0, pf, pa, "")
                    else:
                        where = "%s, sentence %d of %d" % (row["line_no"], i + 1, len(pieces))
                        item = make_example(split, row["row_id"], where, pf, pa, pf, pa, "")
                    if len(spot) < SPOTCHECK:
                        spot.append(item)
                    else:
                        j = random.randint(0, kept_seen - 1)
                        if j < SPOTCHECK:
                            spot[j] = item

                if st["lines_in"] % 200000 == 0:
                    print("  %s: %d lines..." % (split, st["lines_in"]), end="\r")
        print("  %s: %d lines in, %d kept, %d rows written"
              % (split, st["lines_in"], st["lines_kept"], st["rows_out"]))

    write_report(limit, stats, examples, words_removed, spot)
    print("Done. Open results/clean_report.txt and results/clean_spotcheck.txt")


def write_report(limit, stats, examples, words_removed, spot):
    total = Counter()
    for s in SPLITS:
        total.update(stats[s])

    def pct(a, b):
        return "%.2f%%" % (100.0 * a / b) if b else "-"

    out = open("results/clean_report.txt", "w", encoding="utf-8")

    def w(line=""):
        out.write(line + "\n")

    w("CLEAN REPORT   " + ("(TEST RUN: first %d lines of each split)" % limit if limit else "(FULL RUN)"))
    w("settings: DIGITS=%s   ratio %.1f-%.1f   max Franco length (train) %d"
      % (DIGITS, MIN_RATIO, MAX_RATIO, MAX_FRANCO_LEN_TRAIN))
    w()
    w("=== Lines before / after ===")
    w("(rows written > lines kept, because a split long line gives several rows)")
    w("%-8s %12s %12s %9s %14s" % ("split", "lines in", "lines kept", "kept", "rows written"))
    for s in SPLITS + ["TOTAL"]:
        st = total if s == "TOTAL" else stats[s]
        w("%-8s %12s %12s %9s %14s" % (s, format(st["lines_in"], ","), format(st["lines_kept"], ","),
                                       pct(st["lines_kept"], st["lines_in"]),
                                       format(st["rows_out"], ",")))
    w()

    def table(title, rules):
        w(title)
        w("%-22s %11s %11s %11s %11s %9s" % ("rule", "train", "val", "test", "total", "% lines"))
        for r in rules:
            w("%-22s %11s %11s %11s %11s %9s" % (
                r, *[format(stats[s][r], ",") for s in SPLITS],
                format(total[r], ","), pct(total[r], total["lines_in"])))
        w()

    table("=== CHANGED (a line can be changed by several rules) ===", CHANGE_RULES)
    w("tip 3: %s copied English words removed from the Arabic side (and the same from Franco)"
      % format(words_removed, ","))
    w("long lines: %s train lines split into %s sentence pairs; %s could not be split and were dropped"
      % (format(total["long_line_split"], ","), format(total["split_pieces"], ","),
         format(total["franco_too_long"], ",")))
    w()
    table("=== DROPPED (each line counted once, under the FIRST rule that drops it) ===", DROP_RULES)

    w("=== Examples (first %d per rule; up to %d in results/clean_examples/) ==="
      % (REPORT_EXAMPLES, SAVE_EXAMPLES))
    for r in CHANGE_RULES + DROP_RULES:
        w()
        w("----- %s -----" % r)
        for ex in examples[r][:REPORT_EXAMPLES]:
            w(ex)
    out.close()

    for r in CHANGE_RULES + DROP_RULES:
        with open("results/clean_examples/%s.txt" % r, "w", encoding="utf-8") as f:
            f.write("\n".join(examples[r]))

    with open("results/clean_spotcheck.txt", "w", encoding="utf-8") as f:
        f.write("%d random KEPT pairs. Check by eye: is AR really the Arabic of FR?\n\n" % len(spot))
        f.write("\n".join(spot))


if __name__ == "__main__":
    main()
