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


# What kind of text a row is, the same across sources (kind is per-platform):
#   comment / reply - audience text under a YouTube video (or a Reddit thread)
#   review          - an App Store / Google Play review (has a star rating)
#   news            - a news article (Google News RSS, NewsAPI); mostly headlines only
#   video           - a YouTube video's title + description, written by the uploader, not the audience
#   post            - a Reddit post (Reddit is off, kept for completeness)
SOURCE_TYPES = {"comment": "comment", "reply": "reply", "review": "review",
                "article": "news", "video": "video", "post": "post"}


def source_type(rec: dict) -> str:
    return SOURCE_TYPES.get(rec.get("kind", ""), "other")


def preprocess_one(rec: dict, remove_emoji: bool = True, extra_stopwords: set | None = None) -> dict:
    text_clean = clean_text(rec.get("text", ""), remove_emoji=remove_emoji)
    text_norm = normalize_text(text_clean)
    tokens = tokenize(text_norm)
    return {
        **{k: v for k, v in rec.items() if k != "text"},
        "source_type": source_type(rec),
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


def remove_phrases(text_norm: str, phrases) -> str:
    """Blank out whole-word phrases, e.g. "united arab emirates", before the brand check."""
    for phrase in phrases or ():
        text_norm = re.sub(rf"(?<!\w){re.escape(normalize_text(phrase))}(?!\w)", " ", text_norm)
    return text_norm


def is_relevant(text_norm: str, must_contain_any=None, exclude_if_contains=None,
                ignore_phrases=None) -> bool:
    """Keyword relevance check on normalized text (so Arabic spelling variants still match).

    exclude_if_contains: if one matches, the text is NOT about the brand, whatever else it says.
    ignore_phrases: removed before looking for the brand, so they do not count as a mention
        ("United Arab Emirates" is the country), but a real mention elsewhere still counts.
    """
    text_norm = remove_phrases(text_norm, ignore_phrases)
    if exclude_if_contains and any(_has_phrase(text_norm, t) for t in exclude_if_contains):
        return False
    if must_contain_any:
        return any(_has_phrase(text_norm, t) for t in must_contain_any)
    return True


# Steps of the data funnel, in order. Between them:
#   raw -> after_repeat_collections: the same post collected again (another run or keyword)
#   -> after_quality_filters: empty after cleaning, too short, other language, older than min_date
#   -> after_relevance_filter: not about the brand
#   -> final: repeated texts removed (reposts, syndicated headlines, copy-paste spam)
FUNNEL_STEPS = ["raw", "after_repeat_collections", "after_quality_filters",
                "after_relevance_filter", "final"]


def _count_sources(records: list[dict]) -> dict:
    counts: dict[str, int] = {}
    for r in records:
        counts[r.get("source") or "(none)"] = counts.get(r.get("source") or "(none)", 0) + 1
    return counts


def preprocess_records(records: list[dict], keep_languages=("ar", "en", "mixed"),
                       min_tokens: int = 2, remove_emoji: bool = True,
                       extra_stopwords: set | None = None, min_date: str | None = None,
                       relevance: dict | None = None,
                       rejected: list | None = None) -> tuple[list[dict], dict]:
    """Return (processed records, report). report counts every removed record by reason,
    so input = output + sum(removed).

    Every kept record gets relevance_basis, the reason the relevance filter kept it:
        own_text          its own text names the brand
        brand_app_review  a review of the brand's own app (need not name the brand)
        parent_video      a comment / reply under a video whose text names the brand
        no_rules          no relevance rules configured for this brand
    If a list is passed as `rejected`, the records the relevance filter removed are appended
    to it (with matched_exclusion = True when an exclusion like "emirates stadium" matched):
    they are the negative examples for the GRU relevance classifier."""
    report = {"input": len(records), "removed": {}}
    # The data funnel: rows per source left after each step (raw -> final).
    funnel = {"raw": _count_sources(records)}

    records, s = deduplicate(records, by_id=True, by_text=False)
    report["removed"]["duplicate_id"] = s["duplicate_id"]
    funnel["after_repeat_collections"] = _count_sources(records)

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
    funnel["after_quality_filters"] = _count_sources(processed)

    if relevance:
        must, excl = relevance.get("must_contain_any"), relevance.get("exclude_if_contains")
        ignore = relevance.get("ignore_phrases")
        # A comment under a video about the brand is about the brand even when it doesn't
        # repeat the name ("best crew ever"), so comments and replies inherit their video's relevance.
        # Videos are judged from the raw records, so a video dropped earlier (e.g. too short)
        # still counts as context for its comments.
        relevant_videos = {r["id"] for r in records if r.get("kind") == "video" and
                           is_relevant(relevance_text(r), must, excl, ignore)}

        def excluded(p: dict) -> bool:
            return bool(excl) and any(_has_phrase(p["text_norm"], t) for t in excl)

        def basis(p: dict) -> str:
            """Why the record is kept, or "" if it is not about the brand."""
            if is_relevant(relevance_text(p), must, excl, ignore):
                return "own_text"
            # Reviews of the brand's own app are about the brand even without naming it.
            if p.get("kind") == "review":
                return "" if excluded(p) else "brand_app_review"
            parent = (p.get("extra") or {}).get("parent_video_id")
            if p.get("kind") in ("comment", "reply") and parent in relevant_videos:
                return "" if excluded(p) else "parent_video"
            return ""

        n = len(processed)
        kept = []
        for p in processed:
            p["relevance_basis"] = basis(p)
            if p["relevance_basis"]:
                kept.append(p)
            elif rejected is not None:
                rejected.append({**p, "reject_reason": "not_about_brand", "matched_exclusion": excluded(p)})
        processed = kept
        report["removed"]["not_about_brand"] = n - len(processed)
    else:
        for p in processed:
            p["relevance_basis"] = "no_rules"
    funnel["after_relevance_filter"] = _count_sources(processed)

    processed, s = deduplicate(processed, text_key="text_clean", by_id=False, by_text=True)
    report["removed"]["duplicate_text"] = s["duplicate_text"]
    funnel["final"] = _count_sources(processed)

    report["output"] = len(processed)
    report["funnel"] = funnel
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
    report: dict = {"input": 0, "removed": {}, "other_languages_dropped": {}, "by_brand": {},
                    "funnel": {}}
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
        # funnel[brand][source][step] = rows, easier to read as a table than step -> source
        sources = sorted(rep["funnel"]["raw"])
        report["funnel"][name] = {src: {step: rep["funnel"][step].get(src, 0) for step in FUNNEL_STEPS}
                                  for src in sources}
    report["output"] = len(out)
    return out, report
