"""
Text cleaning for Franco (Arabizi) input and Egyptian Arabic target.

Rule of thumb: only change things that do NOT change what the model must output.
- NEVER drop the Arabizi numerals (2, 3, 5, 6, 7, 8, 9) - they are letters!
- Do NOT merge alef forms (أ إ آ ا) or ة/ه or ى/ي in the TARGET: the gold test
  answers keep them, so "normalizing" them would make our CER worse.
Every switch below is a flag so we can test it and justify it in the report.
"""
import re
import unicodedata

ARABIC_DIACRITICS = re.compile(r"[ؐ-ًؚ-ٰٟۖ-ۭ]")
TATWEEL = "ـ"
MULTISPACE = re.compile(r"\s+")
# put spaces around punctuation so "keda?" -> "keda ?"
PUNCT = re.compile(r"([?!.,;:\"()\[\]{}؟،])")
REPEATS = re.compile(r"(.)\1{2,}")  # 3+ of the same char


def clean_franco(text, lower=True, split_punct=True, squeeze_repeats=True):
    text = "" if text is None else str(text)
    text = unicodedata.normalize("NFKC", text)
    if lower:
        text = text.lower()                 # "Ana" and "ana" are the same word
    if squeeze_repeats:
        text = REPEATS.sub(r"\1\1", text)   # "7abibiiiii" -> "7abibii"
    if split_punct:
        text = PUNCT.sub(r" \1 ", text)
    return MULTISPACE.sub(" ", text).strip()


def clean_arabic(text, strip_diacritics=True, strip_tatweel=True, split_punct=True):
    text = "" if text is None else str(text)
    text = unicodedata.normalize("NFKC", text)
    if strip_diacritics:
        text = ARABIC_DIACRITICS.sub("", text)
    if strip_tatweel:
        text = text.replace(TATWEEL, "")
    if split_punct:
        text = PUNCT.sub(r" \1 ", text)
    return MULTISPACE.sub(" ", text).strip()


def detok(text):
    """Undo split_punct before writing predictions: 'eh ؟' -> 'eh؟'."""
    return re.sub(r" ([?!.,;:؟،])", r"\1", text)


if __name__ == "__main__":
    print(clean_franco("  Ana 3ayzaaaa  aroo7 el GAM3A?? "))
    print(clean_arabic("أنا عايزةةة أروح الجامعـــة؟"))
