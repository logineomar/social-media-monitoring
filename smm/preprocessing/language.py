"""Step 2 - language detection.

* Arabic script  -> detected by character script (reliable even for one word).
* Latin script   -> short texts (< 12 words, e.g. headlines, comments) use a
  stopword-profile method: count common function words of each language.
  langdetect is NOT used here because it is wrong on short headlines full of
  brand names and numbers (it labelled "Almarai Q2 revenue climbs 11% despite
  cost pressures" as French with 100% confidence). Long texts use langdetect.
* Neither script dominates -> "mixed" (common in Gulf social media).
"""
from __future__ import annotations

import re

ARABIC_CHAR = re.compile("[؀-ۿݐ-ݿࢠ-ࣿﭐ-﷿ﹰ-﻿]")
LATIN_CHAR = re.compile(r"[A-Za-zÀ-ɏ]")
PERSIAN_ONLY = re.compile("[پچژگکی]")  # پ چ ژ گ ک ی
LATIN_WORD = re.compile(r"[a-zà-ɏ']+")
LONG_TEXT_WORDS = 12

# Function words per language. Words shared between languages ("in", "a", "die"...) are left out.
PROFILES = {
    "en": set("the and is are was were of to for with this that it its you your my our be have has "
              "not but from by at on as will can they we i he she what how why who after over into "
              "gets gives get new more than about up out".split()),
    "fr": set("le la les des est et une du pour avec dans sur pas qui que sont mais ou vraiment très "
              "nous vous je il elle ce cette au aux".split()),
    "es": set("el los las es y una del para con por muy que pero como está son su sus al lo yo".split()),
    "de": set("der die das ist und nicht mit ein eine den dem auf für sich auch ich wir sie sehr "
              "aber oder wirklich".split()),
    "it": set("il gli della di che non sono una per con anche molto ma come questo nel alla".split()),
    "pt": set("os não uma para com por muito mas como são está seu sua ao do da".split()),
    "id": set("yang dan ini itu dengan untuk tidak dari dalam ada akan saya".split()),
    "tr": set("ve bir bu için ile çok ama gibi daha olan ben".split()),
}

try:
    from langdetect import DetectorFactory, detect_langs
    DetectorFactory.seed = 0          # make results reproducible
except ImportError:                   # pragma: no cover
    detect_langs = None


def _stopword_profile(text: str) -> str:
    words = LATIN_WORD.findall(text.lower())
    scores = {lang: sum(w in sw for w in words) for lang, sw in PROFILES.items()}
    best = max(scores, key=scores.get)
    # Another language must clearly win; otherwise assume English (the project's Latin-script language).
    if best != "en" and scores[best] >= 2 and scores[best] > scores["en"]:
        return best
    return "en"


def detect_language(text: str, threshold: float = 0.6) -> str:
    """Return 'ar', 'en' (or another ISO code), 'mixed' or 'unknown'."""
    if not isinstance(text, str):
        return "unknown"
    n_ar = len(ARABIC_CHAR.findall(text))
    n_lat = len(LATIN_CHAR.findall(text))
    total = n_ar + n_lat
    if total < 2:
        return "unknown"
    if n_ar / total >= threshold:
        return "fa" if PERSIAN_ONLY.search(text) else "ar"
    if n_lat / total < threshold:
        return "mixed"
    if len(text.split()) < LONG_TEXT_WORDS or detect_langs is None:
        return _stopword_profile(text)
    try:
        best = detect_langs(text)[0]
    except Exception:
        return _stopword_profile(text)
    return best.lang if best.prob >= 0.9 else _stopword_profile(text)
