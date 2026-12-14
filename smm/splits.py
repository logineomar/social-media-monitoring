"""Leakage-safe train / validation / test splits for the collected mentions.

Leakage = the model sees almost the same text in training and in testing, so the test score is
too optimistic. In this data that happens when:
  - comments and replies of the same video end up in different splits (same topic, same
    people answering each other, often repeated phrases);
  - the same news story comes from Google News and NewsAPI;
  - a video that mentions two brands is in the data once per brand.
So rows are first put into GROUPS, and a whole group always goes to the same split:
  YouTube video, its comments, its replies -> the video id
  news article                             -> the normalised title (smm/news_dedup.story_key)
  app review (or anything else)            -> its own id
  groups that share an identical text      -> merged into one group
The group does not include the brand, so the same video is in the same split for every brand.

Each group's split comes from a SHA-1 hash of the group key (plus a fixed "seed" text), not
from random numbers: it is the same on every computer and every day, and a new day's data
never moves old rows to another split.
"""
from __future__ import annotations

import hashlib
from collections import Counter

from .news_dedup import NEWS_SOURCES, story_key
from .preprocessing import text_fingerprint

SPLIT_SEED = "smm-split-v1"        # changing this text would reshuffle every split
SHARES = {"train": 0.70, "val": 0.15, "test": 0.15}


def split_group(rec: dict) -> str:
    extra = rec.get("extra") or {}
    if rec.get("source") == "youtube":
        if rec.get("kind") == "video":
            return rec["id"]                                    # "youtube_video_<id>"
        if extra.get("parent_video_id"):
            return extra["parent_video_id"]
    if rec.get("source") in NEWS_SOURCES and story_key(rec):
        return "news:" + story_key(rec)
    return rec["id"]


def hash_fraction(key: str, seed: str = SPLIT_SEED) -> float:
    """A number in [0, 1) that depends only on the key: the same key always gives the same number."""
    digest = hashlib.sha1(f"{seed}|{key}".encode("utf-8")).hexdigest()
    return int(digest[:8], 16) / 16 ** 8


def split_for_group(group: str, shares: dict = SHARES, seed: str = SPLIT_SEED) -> str:
    x, edge = hash_fraction(group, seed), 0.0
    for name, share in shares.items():
        edge += share
        if x < edge:
            return name
    return list(shares)[-1]


def _merge_groups_sharing_text(records: list[dict]) -> dict[str, str]:
    """Short texts like "good app" appear for several brands (duplicates are removed within a
    brand only), each copy in its own group. A one-row group (a review, a single article) is
    moved into the group of another copy of its text, so the text cannot be in train AND test.

    Only one-row groups are moved, never a whole video into another video: generic comments
    ("amazing", "thank you") under many videos would otherwise chain thousands of rows into one
    group. A one-row group has one text, so it cannot chain. The anchor is the biggest group with
    that text (ties: the alphabetically first key), so the result does not depend on row order.
    Returns {group: group it is merged into}.
    """
    size = Counter(r["split_group"] for r in records)
    groups_of_text: dict[str, set] = {}
    for r in records:
        if r.get("text_clean"):
            groups_of_text.setdefault(text_fingerprint(r["text_clean"]), set()).add(r["split_group"])

    merged = {g: g for g in size}
    for groups in groups_of_text.values():
        if len(groups) < 2:
            continue
        anchor = min(groups, key=lambda g: (-size[g], g))
        for g in groups:
            if g != anchor and size[g] == 1:
                merged[g] = anchor
    return merged


def assign_splits(records: list[dict], shares: dict = SHARES) -> list[dict]:
    """Add split_group and split to every record (changes the records in place and returns them)."""
    for r in records:
        r["split_group"] = split_group(r)
    merged = _merge_groups_sharing_text(records)
    for r in records:
        r["split_group"] = merged[r["split_group"]]
        r["split"] = split_for_group(r["split_group"], shares)
    _flag_texts_in_earlier_split(records, list(shares))
    return records


def _flag_texts_in_earlier_split(records: list[dict], order: list[str]) -> None:
    """What the merge above cannot fix: generic comments ("thank you", "me too") under two
    different videos that went to different splits. The copy in the later split (train < val <
    test) gets text_in_earlier_split = True, and the model-ready exports leave those rows out
    of val/test. mentions.csv keeps them (they still count for share of voice)."""
    rank = {name: i for i, name in enumerate(order)}
    first: dict[str, int] = {}
    for r in records:
        fp = text_fingerprint(r.get("text_clean") or "")
        first[fp] = min(first.get(fp, len(order)), rank[r["split"]])
    for r in records:
        fp = text_fingerprint(r.get("text_clean") or "")
        r["text_in_earlier_split"] = bool(r.get("text_clean")) and rank[r["split"]] > first[fp]


def check_no_leakage(records: list[dict]) -> dict:
    """Every group in exactly one split, and no text in two splits once the flagged copies
    (text_in_earlier_split) are left out. Returns counts; the first two must be 0."""
    group_splits: dict[str, set] = {}
    text_splits: dict[str, set] = {}
    for r in records:
        group_splits.setdefault(r["split_group"], set()).add(r["split"])
        if r.get("text_clean") and not r.get("text_in_earlier_split"):
            text_splits.setdefault(text_fingerprint(r["text_clean"]), set()).add(r["split"])
    return {"groups_in_two_splits": sum(len(s) > 1 for s in group_splits.values()),
            "texts_in_two_splits": sum(len(s) > 1 for s in text_splits.values()),
            "rows_flagged_text_in_earlier_split": sum(bool(r.get("text_in_earlier_split"))
                                                      for r in records)}


def split_summary(records: list[dict], by: str | None = None) -> dict:
    """Rows per split, optionally per value of another column (e.g. label or lang)."""
    if by is None:
        return dict(Counter(r["split"] for r in records))
    out: dict[str, dict] = {}
    for r in records:
        out.setdefault(str(r.get(by)), Counter())[r["split"]] += 1
    return {k: dict(v) for k, v in sorted(out.items())}
