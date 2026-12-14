"""Keyword extraction with KeyBERT.

KeyBERT compares the embedding of each mention with the embeddings of candidate words
and phrases (same multilingual sentence-transformer) and keeps the closest ones. MMR
(maximal marginal relevance) or MaxSum avoid five near-copies of the same phrase.

Candidates per mention:
* English rows: part 1's noun phrases (`pos_noun_phrases`, "finest airline") and nouns
  (`pos_nouns`), so keywords are things people talk about rather than verbs or adjectives.
* Rows without them (all Arabic rows, a few English ones): words and two-word phrases of
  `tokens_nostop`.
Airline names (all three, English and Arabic) are cut out of every candidate:
"emirates economy class" becomes "economy class", and a candidate that is only a name is dropped.

Per-mention keywords are then aggregated: a phrase's weight is the sum of its similarity
scores across mentions, so it rewards phrases that are both frequent and central.
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np
import pandas as pd


def _split(v) -> list[str]:
    if isinstance(v, list):
        return [str(x) for x in v]
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return []
    return [p for p in str(v).split("|") if p.strip()]


def _usable(tokens: list[str], stop: set[str]) -> bool:
    return any(t not in stop and not t.isdigit() and len(t) > 1 for t in tokens)


def phrase_candidates(noun_phrases, nouns, drop: set[str], stop: set[str]) -> list[str]:
    """Noun phrases and nouns of one row, with the words in `drop` (airline names) cut out."""
    out: list[str] = []
    for p in _split(noun_phrases) + _split(nouns):
        toks = [t for t in p.lower().split() if t not in drop]
        if toks and _usable(toks, stop):
            c = " ".join(toks)
            if c not in out:
                out.append(c)
    return out


def ngram_candidates(tokens: list[str], drop: set[str], stop: set[str], n: int = 2) -> list[str]:
    """Words and up to n-word phrases of the tokens left after removing names, stopwords and numbers."""
    toks = [t for t in tokens if t not in drop and t not in stop and not t.isdigit() and len(t) > 1]
    out: list[str] = []
    for size in range(1, n + 1):
        for i in range(len(toks) - size + 1):
            c = " ".join(toks[i:i + size])
            if c not in out:
                out.append(c)
    return out


def build_candidates(df: pd.DataFrame, drop: set[str], stop: set[str]) -> list[list[str]]:
    """Candidates for every row: POS noun phrases + nouns when part 1 has them, else n-grams."""
    nps = df["pos_noun_phrases"] if "pos_noun_phrases" in df else pd.Series([None] * len(df), index=df.index)
    nouns = df["pos_nouns"] if "pos_nouns" in df else pd.Series([None] * len(df), index=df.index)
    out = []
    for np_, nn, toks in zip(nps, nouns, df["tokens_nostop"]):
        c = phrase_candidates(np_, nn, drop, stop)
        out.append(c if c else ngram_candidates(list(toks), drop, stop))
    return out


def extract_keywords(candidates: list[list[str]], doc_embeddings: np.ndarray, embedder, top_n: int = 5,
                     diversity: float = 0.5, method: str = "mmr") -> list[list[tuple[str, float]]]:
    """KeyBERT on precomputed document embeddings, each document limited to its own candidates."""
    from keybert import KeyBERT
    from sklearn.feature_extraction.text import CountVectorizer

    if not any(candidates):
        return [[] for _ in candidates]
    keys = [str(i) for i in range(len(candidates))]
    # The "documents" are row numbers: the analyzer looks up each row's own candidate list,
    # and the text itself is only needed for the embeddings, which are passed in.
    vectorizer = CountVectorizer(analyzer=lambda k: candidates[int(k)])
    kw = KeyBERT(model=embedder)
    out = kw.extract_keywords(keys, vectorizer=vectorizer, top_n=top_n, doc_embeddings=doc_embeddings,
                              use_mmr=method == "mmr", use_maxsum=method == "maxsum", diversity=diversity,
                              nr_candidates=max(2 * top_n, 10))
    if len(keys) == 1:  # KeyBERT returns a flat list for one doc (also when it found nothing)
        out = [out]
    return [[(w, round(float(s), 4)) for w, s in k] for k in out]


def aggregate(keywords: list[list[tuple[str, float]]], groups: list | None = None,
              top: int = 15) -> pd.DataFrame:
    """Sum keyword scores across mentions, optionally per group (brand, topic, language, source)."""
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
