"""Step 4 - tokenization for Arabic and English (regex based, no model download)."""
from __future__ import annotations

import re

from .stopwords import ALL as STOPWORDS

# A word = letters (any script) optionally joined by an apostrophe (don't, it's),
# or a number. Punctuation and symbols are dropped.
TOKEN_RE = re.compile(r"[^\W\d_]+(?:'[^\W\d_]+)*|\d+(?:[.,]\d+)?")


def tokenize(text: str) -> list[str]:
    if not isinstance(text, str):
        return []
    return TOKEN_RE.findall(text)


def remove_stopwords(tokens: list[str], extra: set[str] | None = None) -> list[str]:
    stop = STOPWORDS | (extra or set())
    return [t for t in tokens if t not in stop and len(t) > 1 and not t[0].isdigit()]
