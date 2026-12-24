"""Topic quality scores: coherence (c_v, NPMI) and topic diversity.

c_v (0..1) and NPMI (-1..1) measure whether a topic's top words really occur
together in the mentions; higher is better. Both models (BERTopic and LDA) are
scored against the same reference texts and dictionary, so the numbers are comparable.
Topic diversity is the share of unique words among all topics' top words
(1.0 = no two topics share a word).
"""
from __future__ import annotations


def unigram_words(words: list[str], topn: int = 10) -> list[str]:
    """Split n-gram topic words ("business class") into unigrams, keeping order and dropping repeats."""
    out: list[str] = []
    for w in words:
        for part in w.split():
            if part not in out:
                out.append(part)
    return out[:topn]


def topic_diversity(topics: list[list[str]], topn: int = 10) -> float:
    words = [w for t in topics for w in t[:topn]]
    return round(len(set(words)) / len(words), 3) if words else 0.0


def coherence(topics: list[list[str]], texts: list[list[str]], measure: str = "c_v",
              topn: int = 10) -> tuple[float, list[float]]:
    """Mean and per-topic coherence. Words missing from the reference texts are skipped."""
    from gensim.corpora import Dictionary
    from gensim.models.coherencemodel import CoherenceModel

    dictionary = Dictionary(texts)
    vocab = set(dictionary.token2id)
    cleaned = [[w for w in unigram_words(t, topn * 2) if w in vocab][:topn] for t in topics]
    keep = [t for t in cleaned if len(t) >= 2]
    if not keep:
        return 0.0, []
    cm = CoherenceModel(topics=keep, texts=texts, dictionary=dictionary, coherence=measure,
                        topn=topn, processes=1)  # processes=1: multiprocessing breaks on Windows
    per_topic = [round(float(x), 4) for x in cm.get_coherence_per_topic()]
    return round(sum(per_topic) / len(per_topic), 4), per_topic
