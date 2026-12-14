"""Topic modeling: BERTopic (main model) and LDA (baseline for comparison).

BERTopic setup, and why:
* **Embeddings** come from `text_clean` (full sentences) with a multilingual
  sentence-transformer, which puts Arabic and English mentions with the same
  meaning close together. Short comments ("the crew were amazing") get a
  meaningful vector even when they share no words with each other, which is
  where LDA struggles.
* **Topic words** (c-TF-IDF) come from `tokens_nostop`, so stopwords and the
  brand name never become topic words.
* UMAP (5 dimensions) + HDBSCAN find the clusters; `random_state` makes runs repeatable.
* Two extra word lists per topic: KeyBERT-inspired (most representative words) and
  MMR (more varied words). The default c-TF-IDF words are used for coherence.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from smm.preprocessing import normalize_text
from smm.preprocessing.stopwords import ALL as BASE_STOPWORDS


def topic_stopwords(cfg: dict) -> set[str]:
    """Base stopwords + every airline's brand words (English and Arabic) + extra filler words.

    All three airlines go into one shared topic model. Part 1 removes only a row's OWN brand
    from tokens_nostop, so a Qatar Airways comment can still say "emirates". Removing every
    brand's words makes topics group mentions by theme (crew, seats, food) rather than by
    which airline they name.
    """
    from smm.config import brand_configs

    words = set(BASE_STOPWORDS)
    brand_words = [w for b in brand_configs(cfg) for w in (b.get("brand_stopwords") or [b["brand"]])]
    for w in brand_words + cfg.get("analysis", {}).get("extra_topic_stopwords", []):
        words.update(normalize_text(w).split())
    return words


def topic_texts(df: pd.DataFrame, stop: set[str]) -> list[list[str]]:
    """Tokens used for topic words, LDA and coherence: tokens_nostop minus the extra topic stopwords."""
    return [[t for t in toks if t not in stop] for toks in df["tokens_nostop"]]


def load_embedder(name: str):
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(name, device="cpu")


def embed(embedder, texts: list[str]) -> np.ndarray:
    return embedder.encode(texts, batch_size=64, show_progress_bar=True, normalize_embeddings=True)


def fit_bertopic(texts: list[list[str]], embeddings: np.ndarray, embedder, *,
                 min_topic_size: int = 15, seed: int = 42, outlier_threshold: float = 0.35):
    """Fit BERTopic. Returns (model, topics_before_outlier_reduction, topics).

    HDBSCAN leaves unclear mentions as outliers (topic -1). Outliers whose embedding
    is close enough (cosine similarity >= outlier_threshold) to a topic are then
    moved into it; the rest stay -1.
    """
    from bertopic import BERTopic
    from bertopic.representation import KeyBERTInspired, MaximalMarginalRelevance
    from hdbscan import HDBSCAN
    from sklearn.feature_extraction.text import CountVectorizer
    from umap import UMAP

    docs = [" ".join(t) for t in texts]
    vectorizer = CountVectorizer(tokenizer=str.split, token_pattern=None, lowercase=False,
                                 ngram_range=(1, 2), min_df=2)
    representation = {"KeyBERT": KeyBERTInspired(top_n_words=10, random_state=seed),
                      "MMR": MaximalMarginalRelevance(diversity=0.3, top_n_words=10)}
    model = BERTopic(
        embedding_model=embedder,
        umap_model=UMAP(n_neighbors=15, n_components=5, min_dist=0.0, metric="cosine", random_state=seed),
        hdbscan_model=HDBSCAN(min_cluster_size=min_topic_size, min_samples=5, metric="euclidean",
                              cluster_selection_method="eom", prediction_data=True),
        vectorizer_model=vectorizer,
        representation_model=representation,
        top_n_words=10,
    )
    raw_topics, _ = model.fit_transform(docs, embeddings)
    topics = model.reduce_outliers(docs, raw_topics, strategy="embeddings", embeddings=embeddings,
                                   threshold=outlier_threshold)
    model.update_topics(docs, topics=topics, vectorizer_model=vectorizer, representation_model=representation)
    return model, list(raw_topics), list(topics)


def topic_words(model, topic_id: int, aspect: str = "Main", n: int = 10) -> list[str]:
    words = model.get_topic(topic_id) if aspect == "Main" else model.topic_aspects_[aspect][topic_id]
    return [w for w, _ in words if w][:n]


def topic_label(model, topic_id: int, n: int = 3) -> str:
    if topic_id == -1:
        return "Outliers (no clear topic)"
    words = topic_words(model, topic_id, "KeyBERT", n * 2) or topic_words(model, topic_id, n=n * 2)
    picked: list[str] = []
    for w in words:  # avoid labels like "seat, seats, seat comfort"
        if not any(w in p or p in w for p in picked):
            picked.append(w)
    return f"T{topic_id}: " + ", ".join(picked[:n])


def topic_table(model, df: pd.DataFrame, topics: list[int]) -> pd.DataFrame:
    """One row per topic: size, label, words, and where its mentions come from."""
    d = df.assign(topic=topics)
    rows = []
    for tid, g in d.groupby("topic"):
        rows.append({
            "topic": tid,
            "label": topic_label(model, tid),
            "size": len(g),
            "share_%": round(100 * len(g) / len(d), 1),
            "ctfidf_words": ", ".join(topic_words(model, tid)) if tid != -1 else "",
            "keybert_words": ", ".join(topic_words(model, tid, "KeyBERT")) if tid != -1 else "",
            "ar_%": round(100 * (g["lang"] == "ar").mean(), 1),
            "news_%": round(100 * (g["source"] != "youtube").mean(), 1),
            "mean_likes": round(g.loc[g["kind"].isin(("comment", "reply")), "engagement"].mean(), 1)
            if g["kind"].isin(("comment", "reply")).any() else 0.0,
            "top_channel": g["channel"].value_counts().index[0],
        })
    return pd.DataFrame(rows).sort_values(["topic"]).reset_index(drop=True)


def split_indices(df: pd.DataFrame, test_size: float = 0.2, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """Train / test split of row positions, stratified by source and language, so the
    test set keeps the same mix of YouTube vs news and Arabic vs English."""
    from sklearn.model_selection import train_test_split

    strata = (df["source"].astype(str) + "/" + df["lang"].astype(str)).to_numpy()
    counts = pd.Series(strata).value_counts()
    strata = np.where(pd.Series(strata).map(counts) < 2, "rare", strata)  # strata need 2+ members
    idx = np.arange(len(df))
    train, test = train_test_split(idx, test_size=test_size, random_state=seed, stratify=strata)
    return np.sort(train), np.sort(test)


def held_out_evaluation(texts: list[list[str]], embeddings: np.ndarray, embedder, train: np.ndarray,
                        test: np.ndarray, *, min_topic_size: int, seed: int, lda_ks: list[int] | None = None,
                        outlier_threshold: float = 0.35) -> dict:
    """Fit on the training mentions only, then score the topics on the unseen test mentions.

    Coherence on held-out text shows whether the topic words also co-occur in new
    mentions (topics that generalize) rather than only in the data the model was fitted on.
    For BERTopic, the share of test mentions it cannot place in any topic is also reported.
    """
    from .coherence import coherence, topic_diversity

    tr_texts = [texts[i] for i in train]
    te_texts = [texts[i] for i in test]
    model, _, _ = fit_bertopic(tr_texts, embeddings[train], embedder, min_topic_size=min_topic_size, seed=seed,
                               outlier_threshold=outlier_threshold)
    words = [topic_words(model, t) for t in sorted(model.get_topics()) if t != -1]
    te_docs = [" ".join(t) for t in te_texts]
    raw_test, _ = model.transform(te_docs, embeddings[test])
    # Same outlier step as on the full data, so the two numbers are comparable.
    test_topics = model.reduce_outliers(te_docs, raw_test, strategy="embeddings", embeddings=embeddings[test],
                                        threshold=outlier_threshold)
    out = {"train_size": len(train), "test_size": len(test)}
    out["bertopic"] = {
        "topics": len(words),
        "c_v_train": coherence(words, tr_texts, "c_v")[0],
        "c_v_test": coherence(words, te_texts, "c_v")[0],
        "c_npmi_test": coherence(words, te_texts, "c_npmi")[0],
        "diversity": topic_diversity(words),
        "test_outliers_%": round(100 * float(np.mean(np.array(test_topics) == -1)), 1),
    }
    if lda_ks:  # k is chosen by coherence on the training mentions only, so the test set stays unseen
        scored = [(coherence(lda_topic_words(m), tr_texts, "c_v")[0], k, m)
                  for k, m, _ in fit_lda_sweep(tr_texts, lda_ks, seed=seed)]
        cv_train, k, lda = max(scored, key=lambda x: x[0])
        lw = lda_topic_words(lda)
        out["lda"] = {"topics": k, "c_v_train": cv_train, "c_v_test": coherence(lw, te_texts, "c_v")[0],
                      "c_npmi_test": coherence(lw, te_texts, "c_npmi")[0], "diversity": topic_diversity(lw)}
    return out


def fit_lda_sweep(texts: list[list[str]], ks: list[int], seed: int = 42):
    """Train one LDA model per k and return [(k, model, dictionary)]. Very rare and very
    common words are dropped from the LDA vocabulary (standard LDA practice)."""
    from gensim.corpora import Dictionary
    from gensim.models import LdaModel

    dictionary = Dictionary(texts)
    dictionary.filter_extremes(no_below=3, no_above=0.5)
    corpus = [dictionary.doc2bow(t) for t in texts]
    out = []
    for k in ks:
        lda = LdaModel(corpus, id2word=dictionary, num_topics=k, random_state=seed, passes=15,
                       iterations=200, alpha="auto", eta="auto")
        out.append((k, lda, dictionary))
    return out


def lda_topic_words(lda, n: int = 10) -> list[list[str]]:
    return [[w for w, _ in lda.show_topic(i, n)] for i in range(lda.num_topics)]
