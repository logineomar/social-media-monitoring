"""Keyword extraction with KeyBERT.

KeyBERT embeds each mention and every candidate word or two-word phrase with the
same multilingual sentence-transformer, and keeps the candidates closest in
meaning to the mention. MMR (maximal marginal relevance) avoids five near-copies
of the same phrase. Per-mention keywords are then aggregated: a phrase's weight is
the sum of its similarity scores across mentions, so it rewards phrases that are
both frequent and central.
"""
from __future__ import annotations

from collections import defaultdict

import pandas as pd


def extract_keywords(docs: list[str], embedder, stop: set[str], top_n: int = 5,
                     diversity: float = 0.5) -> list[list[tuple[str, float]]]:
    from keybert import KeyBERT
    from sklearn.feature_extraction.text import CountVectorizer

    vectorizer = CountVectorizer(ngram_range=(1, 2), stop_words=sorted(stop), lowercase=False,
                                 token_pattern=r"(?u)\b[^\W\d_][\w']+\b")
    kw = KeyBERT(model=embedder)
    out = kw.extract_keywords(docs, vectorizer=vectorizer, top_n=top_n, use_mmr=True, diversity=diversity)
    if docs and out and isinstance(out[0], tuple):  # KeyBERT returns a flat list for one doc
        out = [out]
    return [[(w, round(float(s), 4)) for w, s in k] for k in out]


def aggregate(keywords: list[list[tuple[str, float]]], groups: list | None = None,
              top: int = 15) -> pd.DataFrame:
    """Sum keyword scores across mentions, optionally per group (topic, language, source)."""
    groups = groups if groups is not None else ["all"] * len(keywords)
    score: dict = defaultdict(float)
    docs: dict = defaultdict(int)
    for g, kws in zip(groups, keywords):
        for w, s in kws:
            score[(g, w)] += s
            docs[(g, w)] += 1
    rows = [{"group": g, "keyword": w, "score": round(v, 2), "mentions": docs[(g, w)]}
            for (g, w), v in score.items()]
    if not rows:
        return pd.DataFrame(columns=["group", "keyword", "score", "mentions"])
    d = pd.DataFrame(rows).sort_values(["group", "score"], ascending=[True, False])
    return d.groupby("group", sort=False).head(top).reset_index(drop=True)
