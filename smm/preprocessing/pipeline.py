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


_AT_HANDLE = re.compile(r"@(?=\w)")


def relevance_text(rec: dict) -> str:
    """The text the relevance filter looks at, which keeps two brand signals that cleaning removes:
    - @handles: "get off @qatarairways" names the brand, but cleaning deletes @users;
    - the channel of a YouTube video: the brand's own channel often doesn't repeat its name
      ("A day with us: Cabin crew"). Only for videos: for news the channel is the outlet, and
      "Emirates News Agency" must not make every UAE press release an Emirates mention.
    """
    raw = rec.get("text", rec.get("text_raw", "")) or ""
    text = normalize_text(clean_text(_AT_HANDLE.sub("", raw)))
    if rec.get("kind") == "video" and rec.get("source") == "youtube" and rec.get("channel"):
        text += " " + normalize_text(rec["channel"])
    return text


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
                           is_relevant(relevance_text(r), must, excl)}

        def keep(p: dict) -> bool:
            if is_relevant(relevance_text(p), must, excl):
                return True
            # Reviews of the brand's own app are about the brand even without naming it.
            if p.get("kind") == "review":
                return not (excl and any(_has_phrase(p["text_norm"], t) for t in excl))
            parent = (p.get("extra") or {}).get("parent_video_id")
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


def preprocess_by_brand(records: list[dict], brands: list[dict], **common) -> tuple[list[dict], dict]:
    """Run preprocess_records once per brand, each with its own relevance rules and brand
    stopwords, and combine the results.

    brands: the list from smm.config.brand_configs (the monitored brand first). Records whose
    brand is not configured are processed with the first brand's settings. Duplicates are
    removed within a brand only: a video that mentions two brands ("Emirates vs Qatar Airways")
    counts once for each, which is what share of voice needs. So `id` is unique per brand,
    and (brand, id) is unique overall.
    """
    by_name = {b["brand"]: b for b in brands}
    groups: dict[str, list[dict]] = {}
    for r in records:
        groups.setdefault(r.get("brand") or brands[0]["brand"], []).append(r)

    out: list[dict] = []
    report: dict = {"input": 0, "removed": {}, "other_languages_dropped": {}, "by_brand": {}}
    for name in [b["brand"] for b in brands] + sorted(set(groups) - set(by_name)):
        recs = groups.get(name, [])
        if not recs:
            continue
        b = by_name.get(name, brands[0])
        # The brand name appears in every mention, so it is useless as a topic word.
        stop = {w for k in b.get("brand_stopwords") or [name] for w in normalize_text(k).split()}
        processed, rep = preprocess_records(recs, extra_stopwords=stop, relevance=b.get("relevance"), **common)
        out.extend(processed)
        report["input"] += rep["input"]
        for k, v in rep["removed"].items():
            report["removed"][k] = report["removed"].get(k, 0) + v
        for k, v in rep.get("other_languages_dropped", {}).items():
            report["other_languages_dropped"][k] = report["other_languages_dropped"].get(k, 0) + v
        report["by_brand"][name] = rep["output"]
    report["output"] = len(out)
    return out, report
