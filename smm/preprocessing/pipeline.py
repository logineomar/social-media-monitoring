"""The full preprocessing pipeline.

raw mentions
  -> remove duplicate ids
  -> light clean (links, HTML, @users only)       -> text_sentiment (for transformer sentiment models:
                                                     emojis, punctuation, case and all words kept)
  -> clean (links, HTML, @users, emojis)          -> text_clean  (for NER / BERTopic)
  -> detect language                              -> lang
  -> normalize Arabic + English                   -> text_norm   (for topics / keywords)
  -> tokenize, remove stopwords                   -> tokens
  -> drop empty / too short / unwanted languages / too old / not about the brand
  -> remove duplicate texts
"""
from __future__ import annotations

import re

from .cleaning import clean_text
from .dedup import deduplicate
from .language import detect_language
from .normalize import normalize_text
from .tokenize import remove_stopwords, tokenize


def preprocess_one(rec: dict, remove_emoji: bool = True, extra_stopwords: set | None = None) -> dict:
    text_clean = clean_text(rec.get("text", ""), remove_emoji=remove_emoji)
    text_norm = normalize_text(text_clean)
    tokens = tokenize(text_norm)
    return {
        **{k: v for k, v in rec.items() if k != "text"},
        "text_raw": rec.get("text", ""),
        # Transformers bring their own tokenizer and learned from emojis and punctuation
        # ("love it 😍!!!"), so the sentiment column only removes noise that carries no opinion.
        "text_sentiment": clean_text(rec.get("text", ""), remove_emoji=False),
        "text_clean": text_clean,
        "text_norm": text_norm,
        "lang": detect_language(text_clean),
        "tokens": tokens,
        "tokens_nostop": remove_stopwords(tokens, extra_stopwords),
        "n_tokens": len(tokens),
    }


def _has_phrase(text_norm: str, phrase: str) -> bool:
    """Whole-word match: 'emirates post' must not match 'emirates posts record profits'."""
    return re.search(rf"(?<!\w){re.escape(normalize_text(phrase))}(?!\w)", text_norm) is not None


def is_relevant(text_norm: str, must_contain_any=None, exclude_if_contains=None) -> bool:
    """Keyword relevance check on normalized text (so Arabic spelling variants still match)."""
    if exclude_if_contains and any(_has_phrase(text_norm, t) for t in exclude_if_contains):
        return False
    if must_contain_any:
        return any(_has_phrase(text_norm, t) for t in must_contain_any)
    return True


def preprocess_records(records: list[dict], keep_languages=("ar", "en", "mixed"),
                       min_tokens: int = 2, remove_emoji: bool = True,
                       extra_stopwords: set | None = None, min_date: str | None = None,
                       relevance: dict | None = None) -> tuple[list[dict], dict]:
    """Return (processed records, report). report counts every removed record by reason,
    so input = output + sum(removed)."""
    report = {"input": len(records), "removed": {}}

    records, s = deduplicate(records, by_id=True, by_text=False)
    report["removed"]["duplicate_id"] = s["duplicate_id"]

    processed = [preprocess_one(r, remove_emoji, extra_stopwords) for r in records]

    empty = [p for p in processed if not p["text_clean"]]
    processed = [p for p in processed if p["text_clean"]]
    report["removed"]["empty_after_cleaning"] = len(empty)

    short = [p for p in processed if p["n_tokens"] < min_tokens]
    processed = [p for p in processed if p["n_tokens"] >= min_tokens]
    report["removed"]["too_short"] = len(short)

    if keep_languages:
        keep = set(keep_languages)
        dropped_langs: dict[str, int] = {}
        for p in processed:
            if p["lang"] not in keep:
                dropped_langs[p["lang"]] = dropped_langs.get(p["lang"], 0) + 1
        processed = [p for p in processed if p["lang"] in keep]
        report["removed"]["other_language"] = sum(dropped_langs.values())
        report["other_languages_dropped"] = dropped_langs

    if min_date:
        n = len(processed)
        processed = [p for p in processed if not p.get("created_at") or p["created_at"][:10] >= min_date]
        report["removed"]["too_old"] = n - len(processed)

    if relevance:
        must, excl = relevance.get("must_contain_any"), relevance.get("exclude_if_contains")
        # A comment under a video about the brand is about the brand even when it doesn't
        # repeat the name ("best crew ever"), so comments and replies inherit their video's relevance.
        # Videos are judged from the raw records, so a video dropped earlier (e.g. too short)
        # still counts as context for its comments.
        relevant_videos = {r["id"] for r in records if r.get("kind") == "video" and
                           is_relevant(normalize_text(clean_text(r.get("text", ""))), must, excl)}

        def keep(p: dict) -> bool:
            if is_relevant(p["text_norm"], must, excl):
                return True
            # Reviews of the brand's own app are about the brand even without naming it.
            if p.get("kind") == "review":
                return not (excl and any(_has_phrase(p["text_norm"], t) for t in excl))
            parent =(p.get("extra") or {}).get("parent_video_id")
            if p.get("kind") in ("comment", "reply") and parent in relevant_videos:
                return not (excl and any(_has_phrase(p["text_norm"], t) for t in excl))
            return False

        n = len(processed)
        processed = [p for p in processed if keep(p)]
        report["removed"]["not_about_brand"] = n - len(processed)

    processed, s = deduplicate(processed, text_key="text_clean", by_id=False, by_text=True)
    report["removed"]["duplicate_text"] = s["duplicate_text"]

    report["output"] = len(processed)
    return processed, report
