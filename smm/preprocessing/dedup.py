"""Duplicate removal.

Two levels:
  1. same record id        - the same post collected twice (e.g. two keywords, two runs)
  2. same text fingerprint - reposts, syndicated news headlines, copy-paste spam
The first occurrence (earliest created_at) is kept.
"""
from __future__ import annotations

import hashlib
import re

from .normalize import normalize_text

_NON_WORD = re.compile(r"[\W_]+")


def text_fingerprint(text: str) -> str:
    """Hash of the text ignoring case, punctuation, spacing and Arabic spelling variants."""
    key = _NON_WORD.sub("", normalize_text(text or ""))
    return hashlib.sha1(key.encode("utf-8")).hexdigest()


def deduplicate(records: list[dict], text_key: str = "text", by_id: bool = True,
                by_text: bool = True) -> tuple[list[dict], dict]:
    records = sorted(records, key=lambda r: r.get("created_at") or "9999")
    seen_ids, seen_texts = set(), set()
    kept: list[dict] = []
    stats = {"duplicate_id": 0, "duplicate_text": 0}
    for r in records:
        if by_id:
            rid = (r.get("source"), r.get("id"))
            if rid in seen_ids:
                stats["duplicate_id"] += 1
                continue
            seen_ids.add(rid)
        if by_text:
            fp = text_fingerprint(r.get(text_key, ""))
            if fp in seen_texts:
                stats["duplicate_text"] += 1
                continue
            seen_texts.add(fp)
        kept.append(r)
    return kept, stats
