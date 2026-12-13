"""Find the same news story collected from both Google News RSS and NewsAPI (task E).

The two sources give different ids and often different text (NewsAPI adds a description,
Google News is the headline only), so the text-duplicate step of preprocessing does not catch
them. Here two articles are the same story when they have the same brand, the same normalised
title and the same publication day (UTC).

Normalised title: outlet suffix removed ("... - Reuters"), Arabic/English normalisation,
lower case, punctuation and spaces removed.

story_key() (title only, no date) is also used by smm/splits.py, so the same story can never be
in both the training and the test split.
"""
from __future__ import annotations

import re
from collections import defaultdict
from datetime import date, timedelta

from .preprocessing import normalize_text

NEWS_SOURCES = ("news_rss", "newsapi")
_NON_WORD = re.compile(r"[\W_]+")
_SUFFIX = re.compile(r"\s+[-|–—]\s+[^-|–—]{2,60}$")    # " - Outlet Name" at the end


def normalise_title(title: str, outlet: str = "") -> str:
    title = (title or "").strip()
    if outlet and title.lower().endswith(outlet.lower()):
        title = _SUFFIX.sub("", title)
    return _NON_WORD.sub("", normalize_text(title))


def story_key(rec: dict) -> str:
    return normalise_title(rec.get("title") or rec.get("text_raw") or "", rec.get("channel", ""))


def find_duplicates(records: list[dict], day_tolerance: int = 0) -> dict:
    """Group news records by (brand, normalised title, day). day_tolerance=1 also joins the same
    title published one day apart (time zones put an evening story on the next UTC day).

    Returns {"articles": n, "cross_source_groups": [...], "within_source_groups": [...]}, where a
    cross-source group has at least one Google News and one NewsAPI article and a within-source
    group has two or more articles from the same source only.
    """
    news = [r for r in records if r.get("source") in NEWS_SOURCES and story_key(r)]
    by_title: dict[tuple, list[dict]] = defaultdict(list)
    for r in news:
        by_title[(r.get("brand"), story_key(r))].append(r)

    cross, within = [], []
    for (brand, key), recs in by_title.items():
        # Split each title's articles into groups of days at most day_tolerance apart.
        recs = sorted(recs, key=lambda r: r.get("created_at") or "")
        groups, current, last_day = [], [], None
        for r in recs:
            day = date.fromisoformat((r.get("created_at") or "1900-01-01")[:10])
            if current and day - last_day > timedelta(days=day_tolerance):
                groups.append(current)
                current = []
            current.append(r)
            last_day = day
        groups.append(current)
        for g in groups:
            if len(g) < 2:
                continue
            item = {"brand": brand, "title": g[0].get("title", ""),
                    "day": (g[0].get("created_at") or "")[:10],
                    "sources": sorted({r["source"] for r in g}), "ids": [r["id"] for r in g]}
            (cross if len(item["sources"]) > 1 else within).append(item)
    return {"articles": len(news), "cross_source_groups": cross, "within_source_groups": within}


def duplicate_report(records: list[dict], examples: int = 10) -> dict:
    """Counts for reports/news_duplicates.json: exact same day, and within one day."""
    out = {"rule": "same brand + same normalised title + same UTC day (and within 1 day)",
           "articles": {s: sum(r.get("source") == s for r in records) for s in NEWS_SOURCES}}
    for name, tol in (("same_day", 0), ("within_1_day", 1)):
        d = find_duplicates(records, day_tolerance=tol)
        out[name] = {
            "cross_source_groups": len(d["cross_source_groups"]),
            "cross_source_articles": sum(len(g["ids"]) for g in d["cross_source_groups"]),
            # articles that would go if only one copy of each story were kept
            "extra_copies": sum(len(g["ids"]) - 1 for g in d["cross_source_groups"]),
            "within_source_groups": len(d["within_source_groups"]),
            "by_brand": {b: sum(g["brand"] == b for g in d["cross_source_groups"])
                         for b in sorted({g["brand"] for g in d["cross_source_groups"]})},
            "examples": d["cross_source_groups"][:examples],
        }
    return out
