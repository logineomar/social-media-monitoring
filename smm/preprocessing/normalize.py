"""Step 3 - normalization of Arabic and English text.

Arabic has many spellings of the same word (diacritics, alef forms, elongation
with tatweel or repeated letters). Normalizing them makes "أحبُّ" and "احب"
the same token, which matters for keyword counts, topics and duplicate checks.
"""
from __future__ import annotations

import re

ARABIC_DIACRITICS = re.compile("[ؐ-ًؚ-ٰٟۖ-ۭ]")
TATWEEL = "ـ"
ALEF_FORMS = re.compile("[آأإٱ]")       # آ أ إ ٱ -> ا
ARABIC_LETTER = "ء-ي"
ARABIC_ELONGATION = re.compile(f"([{ARABIC_LETTER}])\\1{{2,}}")  # رااائع -> رائع
LATIN_ELONGATION = re.compile(r"([a-zA-Z])\1{2,}")              # soooo -> soo
DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")


def normalize_arabic(text: str) -> str:
    text = ARABIC_DIACRITICS.sub("", text)
    text = text.replace(TATWEEL, "")
    text = ALEF_FORMS.sub("ا", text)
    text = text.replace("ى", "ي")   # ى -> ي
    text = text.replace("ة", "ه")   # ة -> ه
    text = ARABIC_ELONGATION.sub(r"\1", text)
    return text.translate(DIGITS)


def normalize_english(text: str) -> str:
    text = text.lower()
    text = text.replace("’", "'").replace("‘", "'")
    return LATIN_ELONGATION.sub(r"\1\1", text)


def normalize_text(text: str) -> str:
    """Apply both: real posts often mix Arabic and English in one sentence."""
    return normalize_english(normalize_arabic(text))
