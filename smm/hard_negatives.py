"""Hard negatives for the relevance classifier: texts that use the brand's WORD but are not about
the airline ("Emirates Stadium", "Etihad Rail", "United Arab Emirates", "Qatar National Bank",
"نادي الاتحاد").

The relevance filter only ever sees texts found by airline searches, so it has almost no examples
of these. They are collected ONCE, with searches for the other meanings, and kept in a separate
file (data/labelled/relevance_hard_negatives.csv): never in mentions.csv or brand_metrics.csv.

Labels: found by a non-airline search -> is_relevant = 0 (label_source "query"). Then every row
that the brand's rules would keep, or that contains an airline word (flight, cabin, sponsor,
طيران ...), is checked by reading it; rows that really are about the airline (e.g. "Emirates
renews its Arsenal sponsorship") get is_relevant = 1 (label_source "manual_check").
"""
from __future__ import annotations

import re

from .news_dedup import story_key
from .preprocessing.pipeline import is_relevant, normalize_text, preprocess_one, relevance_text

# brand -> search queries for the OTHER meanings of its name
NEWS_QUERIES = {
    "Emirates": ["Emirates Stadium", "Emirates NBD", "Emirates Draw", "UAE Team Emirates",
                 "Mall of the Emirates", "Emirates Palace", "United Arab Emirates economy",
                 "United Arab Emirates president", "بنك الإمارات دبي الوطني", "دولة الإمارات"],
    "Etihad": ["Etihad Rail", "Etihad Arena", "Etihad Stadium", "Etihad Credit Insurance",
               "Etihad Water and Electricity", "قطارات الاتحاد", "نادي الاتحاد", "ملعب الاتحاد"],
    "Qatar Airways": ["Qatar National Bank", "Qatar Foundation", "Qatar Investment Authority",
                      "Qatar Stars League", "Qatar economy", "بنك قطر الوطني", "مؤسسة قطر",
                      "جهاز قطر للاستثمار"],
}
YOUTUBE_QUERIES = {
    "Emirates": ["Emirates Stadium Arsenal", "UAE Team Emirates"],
    "Etihad": ["Etihad Stadium Manchester City", "نادي الاتحاد"],
    "Qatar Airways": ["Qatar World Cup stadium"],
}
# The word a text must contain to be a HARD negative (it could be confused with the brand).
BRAND_WORDS = {"Emirates": ["emirates", "الامارات", "اماراتي", "الاماراتي", "الاماراتيه"],
               "Etihad": ["etihad", "الاتحاد"],
               "Qatar Airways": ["qatar", "قطر", "القطريه", "القطري"]}
# Words that suggest the text may be about the airline after all: those rows are read by hand.
AIRLINE_WORDS = ["airline", "airlines", "airways", "flight", "flights", "fly", "flying", "cabin",
                 "crew", "a380", "a350", "boeing", "airbus", "sponsor", "sponsorship", "sponsored",
                 "skywards", "lounge", "طيران", "رحلة", "رحلات", "طائرة", "الطائرات", "راعي", "رعاية"]


def _has_word(text_norm: str, words) -> bool:
    return any(re.search(rf"(?<!\w){re.escape(normalize_text(w))}(?!\w)", text_norm) for w in words)


def to_rows(mentions, brand: str, rules: dict) -> list[dict]:
    """Collected Mention objects -> cleaned rows, only those containing the brand word.
    rule_keep says whether the brand's relevance rules would keep the row."""
    rows = []
    for m in mentions:
        rec = m.to_dict() if hasattr(m, "to_dict") else dict(m)
        p = preprocess_one(rec)
        if not p["text_clean"] or not _has_word(p["text_norm"], BRAND_WORDS[brand]):
            continue
        rules_keep = is_relevant(relevance_text(rec), rules.get("must_contain_any"),
                                 rules.get("exclude_if_contains"), rules.get("ignore_phrases"))
        p.update({"brand": brand, "query": rec.get("keyword", ""), "rule_keep": int(rules_keep),
                  "airline_word": _has_word(p["text_norm"], AIRLINE_WORDS),
                  "is_relevant": 0, "label_source": "query", "check_note": ""})
        rows.append(p)
    return rows


def needs_reading(row: dict) -> bool:
    """Rows a person (here: the spot-check) must read before trusting the 0 label."""
    return bool(row["rule_keep"] or row["airline_word"])


def dedupe(rows: list[dict], known_texts: set) -> list[dict]:
    """Drop rows whose text is already in mentions / rejected (known_texts = their text_clean in
    lower case) and repeated news stories (same normalised title)."""
    seen, out = set(known_texts), []
    for r in sorted(rows, key=lambda r: (r.get("created_at") or "", r["id"])):
        key = story_key(r) if r.get("source_type") == "news" else r["text_clean"].lower()
        if r["text_clean"].lower() in seen or key in seen:
            continue
        seen.update({r["text_clean"].lower(), key})
        out.append(r)
    return out
