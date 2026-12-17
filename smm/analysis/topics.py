"""Topic modeling: BERTopic (main model) and LDA (baseline for comparison).

BERTopic setup, and why:
* **Embeddings** come from `text_clean` (full sentences) with a multilingual
  sentence-transformer, which puts Arabic and English mentions with the same
  meaning close together. Short comments ("the crew were amazing") get a
  meaningful vector even when they share no words with each other, which is
  where LDA struggles.
* **Topic words** (c-TF-IDF) come from `tokens_nostop`, so stopwords and the
  airline names never become topic words.
* UMAP (5 dimensions) + HDBSCAN find the clusters; `random_state` makes runs repeatable.
* **Number of topics.** HDBSCAN (minimum topic size 15) finds many fine-grained clusters
  (170 on the train split). They are merged to N topics (agglomerative clustering of the
  topic embeddings, deterministic); N is chosen from `nr_topics_options` (30 / 40 / 50) by
  c_v on the val split, like LDA's k (`fit_on_train`, `pick_nr_topics`).
* Two extra word lists per topic: KeyBERT-inspired (most representative words, used for
  the labels) and MMR (more varied words). The default c-TF-IDF words are used for coherence.

Train / val / test: the model is fitted on part 1's `split == "train"` rows only, and val and
test rows are then assigned to its topics (`transform`). Part 1's split keeps a video with all
its comments in one split, so test topics are scored on conversations the model has not seen.
A mention filed under two airlines (same `id`) is one document: it is embedded and fitted once
and its topic is copied to both (brand, id) rows (`unique_docs`).
"""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd

from smm.preprocessing import normalize_text
from smm.preprocessing.stopwords import ALL as BASE_STOPWORDS

OUTLIER_LABEL = "Outliers (no clear topic)"


# ---------------------------------------------------------------- input

def brand_words(cfg: dict) -> set[str]:
    """Every airline's name words (English and Arabic), normalized like the tokens."""
    from smm.config import brand_configs

    words: set[str] = set()
    for b in brand_configs(cfg):
        for w in b.get("brand_stopwords") or [b["brand"]]:
            words.update(normalize_text(w).split())
    return words


def topic_stopwords(cfg: dict) -> set[str]:
    """Base stopwords + every airline's brand words (English and Arabic) + extra filler words.

    All three airlines go into one shared topic model. Part 1 removes only a row's OWN brand
    from tokens_nostop, so a Qatar Airways comment can still say "emirates". Removing every
    brand's words makes topics group mentions by theme (crew, seats, food) rather than by
    which airline they name.
    """
    words = set(BASE_STOPWORDS) | brand_words(cfg)
    for w in cfg.get("analysis", {}).get("extra_topic_stopwords", []):
        words.update(normalize_text(w).split())
    return words


def topic_texts(df: pd.DataFrame, stop: set[str]) -> list[list[str]]:
    """Tokens used for topic words, LDA and coherence: tokens_nostop minus the extra topic stopwords."""
    return [[t for t in toks if t not in stop] for toks in df["tokens_nostop"]]


def unique_docs(df: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    """One document per `id` (its first row) and, for every row of `df`, the position of its document.

    The same id under two airlines is the same text, so it is embedded, fitted and scored once;
    `values[pos]` copies a per-document result back to every (brand, id) row.
    """
    splits = df.groupby("id", sort=False)["split"].nunique(dropna=False)
    if (splits > 1).any():
        bad = splits[splits > 1].index[:5].tolist()
        raise ValueError(f"ids with more than one split across brands: {bad}")
    u = df.drop_duplicates("id").reset_index(drop=True)
    pos = pd.Index(u["id"]).get_indexer(df["id"])
    return u, pos


def reference_mask(u: pd.DataFrame, split: str) -> np.ndarray:
    """Documents of one split, without texts already seen in an earlier split (part 1's flag)."""
    m = u["split"].eq(split).to_numpy()
    if split != "train" and "text_in_earlier_split" in u:
        m = m & ~u["text_in_earlier_split"].astype(bool).to_numpy()  # not &=: pandas may return a read-only view
    return m


# ---------------------------------------------------------------- embeddings

def embedding_key(model_name: str, ids: list[str], texts: list[str]) -> str:
    """Cache key: changes when the model, the documents or any text changes."""
    h = hashlib.sha256(model_name.encode("utf-8"))
    for i, t in zip(ids, texts):
        h.update(f"\x1e{i}\x1f{t}".encode("utf-8"))
    return h.hexdigest()


def load_embedder(name: str):
    import torch
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(name, device="cuda" if torch.cuda.is_available() else "cpu")


def embed(embedder, texts: list[str]) -> np.ndarray:
    return embedder.encode(texts, batch_size=64, show_progress_bar=True, normalize_embeddings=True)


# ---------------------------------------------------------------- BERTopic

def _representation(seed: int):
    from bertopic.representation import KeyBERTInspired, MaximalMarginalRelevance
    return {"KeyBERT": KeyBERTInspired(top_n_words=10, random_state=seed),
            "MMR": MaximalMarginalRelevance(diversity=0.3, top_n_words=10)}


def _vectorizer():
    from sklearn.feature_extraction.text import CountVectorizer
    return CountVectorizer(tokenizer=str.split, token_pattern=None, lowercase=False, ngram_range=(1, 2), min_df=2)


def _cluster(texts: list[list[str]], embeddings: np.ndarray, embedder, *, min_topic_size: int = 15,
             seed: int = 42):
    """UMAP + HDBSCAN + c-TF-IDF on the documents. Returns (model, docs, raw_topics), no merging yet."""
    from bertopic import BERTopic
    from hdbscan import HDBSCAN
    from umap import UMAP

    docs = [" ".join(t) for t in texts]
    model = BERTopic(
        embedding_model=embedder,
        umap_model=UMAP(n_neighbors=15, n_components=5, min_dist=0.0, metric="cosine", random_state=seed),
        hdbscan_model=HDBSCAN(min_cluster_size=min_topic_size, min_samples=5, metric="euclidean",
                              cluster_selection_method="eom", prediction_data=True),
        vectorizer_model=_vectorizer(),
        representation_model=_representation(seed),
        top_n_words=10,
    )
    raw_topics, _ = model.fit_transform(docs, embeddings)
    return model, docs, [int(t) for t in raw_topics]


def n_real_topics(topics) -> int:
    return len(set(int(t) for t in topics) - {-1})


def _finish(model, docs: list[str], embeddings: np.ndarray, *, nr_topics: int | None = None,
            outlier_threshold: float = 0.35, seed: int = 42):
    """Steps after clustering, in this order:

    1. merge to `nr_topics` real topics (BERTopic counts the outlier topic too, hence + 1),
       only if there are more; agglomerative clustering of the topic embeddings, deterministic;
    2. move outliers close enough to a topic into it (cosine >= outlier_threshold);
    3. recompute the topic words and set readable labels.

    `transform` on new documents maps them onto the merged topics (BERTopic keeps the mapping),
    and `assign_topics` applies the same outlier step. Returns (model, raw_topics, topics):
    raw = after merging, before outlier reduction.
    """
    if nr_topics and n_real_topics(model.topics_) > nr_topics:
        model.reduce_topics(docs, nr_topics=nr_topics + 1)
    raw = [int(t) for t in model.topics_]
    topics = model.reduce_outliers(docs, raw, strategy="embeddings", embeddings=embeddings,
                                   threshold=outlier_threshold)
    model.update_topics(docs, topics=topics, vectorizer_model=_vectorizer(), representation_model=_representation(seed))
    model.set_topic_labels({t: topic_label(model, t) for t in model.get_topics()})
    return model, raw, [int(t) for t in topics]


def fit_bertopic(texts: list[list[str]], embeddings: np.ndarray, embedder, *,
                 min_topic_size: int = 15, seed: int = 42, outlier_threshold: float = 0.35,
                 nr_topics: int | None = None):
    """Fit BERTopic. Returns (model, topics_before_outlier_reduction, topics).

    HDBSCAN leaves unclear mentions as outliers (topic -1). With `nr_topics`, the clusters are
    first merged to that many topics. Outliers whose embedding is close enough (cosine
    similarity >= outlier_threshold) to a topic are then moved into it; the rest stay -1.
    Topics get readable labels (`topic_label`).
    """
    model, docs, _ = _cluster(texts, embeddings, embedder, min_topic_size=min_topic_size, seed=seed)
    return _finish(model, docs, embeddings, nr_topics=nr_topics, outlier_threshold=outlier_threshold, seed=seed)


def pick_nr_topics(rows: list[dict]) -> int | None:
    """The N with the highest c_v on val; on a tie the smaller N (fewer topics are easier to read)."""
    if not rows:
        return None
    return min(rows, key=lambda r: (-r["c_v_val"], r["nr_topics"]))["nr_topics"]


def assign_topics(model, texts: list[list[str]], embeddings: np.ndarray,
                  outlier_threshold: float = 0.35) -> tuple[list[int], list[int]]:
    """Topics for documents the model was not fitted on, with the same outlier step as in training."""
    if not len(texts):
        return [], []
    docs = [" ".join(t) for t in texts]
    raw, _ = model.transform(docs, embeddings)
    topics = model.reduce_outliers(docs, raw, strategy="embeddings", embeddings=embeddings,
                                   threshold=outlier_threshold)
    return [int(t) for t in raw], [int(t) for t in topics]


def fit_on_train(texts: list[list[str]], embeddings: np.ndarray, splits: np.ndarray, embedder, *,
                 min_topic_size: int = 15, seed: int = 42, outlier_threshold: float = 0.35,
                 nr_topics_options: list[int] | None = None, val_reference: list[list[str]] | None = None):
    """Fit on the `train` documents, assign every other document.

    With `nr_topics_options` (e.g. [30, 40, 50]) the clusters are merged to each N on a copy of
    the same fitted model, and the N with the best c_v on `val_reference` is kept (like LDA's k;
    test stays unseen). Options not below the number of clusters are skipped.

    Returns (model, raw_topics, topics, sweep, chosen_n): both topic lists aligned with `texts`
    (one entry per unique document); sweep = one dict per N tried; chosen_n = None if no merging.
    """
    from copy import deepcopy

    splits = np.asarray(splits)
    tr = np.flatnonzero(splits == "train")
    rest = np.flatnonzero(splits != "train")
    base, docs, raw0 = _cluster([texts[i] for i in tr], embeddings[tr], embedder,
                                min_topic_size=min_topic_size, seed=seed)
    found = n_real_topics(raw0)
    options = sorted({int(n) for n in (nr_topics_options or []) if int(n) < found})
    sweep: list[dict] = []
    fitted: dict = {}
    if options and val_reference is None:  # nothing to choose with: take the middle option
        options = [options[len(options) // 2]]
    for n in options:  # each N on its own copy of the same clustering
        fitted[n] = _finish(deepcopy(base) if len(options) > 1 else base, docs, embeddings[tr], nr_topics=n,
                            outlier_threshold=outlier_threshold, seed=seed)
        if val_reference is not None:
            m = fitted[n][0]
            s = score_topics([topic_words(m, t) for t in sorted(m.get_topics()) if t != -1], val_reference)
            sweep.append({"nr_topics": n, "topics": s["topics"], "c_v_val": s["c_v"], "c_npmi_val": s["c_npmi"],
                          "diversity": s["diversity"], "clusters_before_merging": found})
    chosen = pick_nr_topics(sweep) if sweep else (options[0] if options else None)
    if chosen is None:
        model, raw_tr, top_tr = _finish(base, docs, embeddings[tr], nr_topics=None,
                                        outlier_threshold=outlier_threshold, seed=seed)
    else:
        model, raw_tr, top_tr = fitted[chosen]
    for r in sweep:
        r["chosen"] = r["nr_topics"] == chosen
    raw_rest, top_rest = assign_topics(model, [texts[i] for i in rest], embeddings[rest], outlier_threshold)
    raw = np.empty(len(texts), dtype=int)
    topics = np.empty(len(texts), dtype=int)
    raw[tr], topics[tr] = raw_tr, top_tr
    raw[rest], topics[rest] = raw_rest, top_rest
    return model, raw.tolist(), topics.tolist(), sweep, chosen


def topic_words(model, topic_id: int, aspect: str = "Main", n: int = 10) -> list[str]:
    words = model.get_topic(topic_id) if aspect == "Main" else model.topic_aspects_[aspect][topic_id]
    return [w for w, _ in words if w][:n]


def topic_label(model, topic_id: int, n: int = 3) -> str:
    if topic_id == -1:
        return OUTLIER_LABEL
    words = topic_words(model, topic_id, "KeyBERT", n * 2) or topic_words(model, topic_id, n=n * 2)
    picked: list[str] = []
    for w in words:  # avoid labels like "seat, seats, seat comfort"
        if not any(w in p or p in w for p in picked):
            picked.append(w)
    return f"T{topic_id}: " + ", ".join(picked[:n])


def topic_table(model, df: pd.DataFrame, topics: list[int]) -> pd.DataFrame:
    """One row per topic: size, label, words, and where its mentions come from.

    `top_video_%` is the share of the topic's rows that sit under its single biggest video:
    a high value means one comment section, not a theme across the audience.
    `reviews_%` = app-store reviews, `news_%` = news articles (the rest is YouTube).
    """
    d = df.assign(topic=topics)
    rows = []
    for tid, g in d.groupby("topic"):
        vids = g["video_id"].value_counts() if "video_id" in g else pd.Series(dtype=int)
        rows.append({
            "topic": tid,
            "label": topic_label(model, tid),
            "size": len(g),
            "share_%": round(100 * len(g) / len(d), 1),
            "train_rows": int((g["split"] == "train").sum()) if "split" in g else len(g),
            "ctfidf_words": ", ".join(topic_words(model, tid)) if tid != -1 else "",
            "keybert_words": ", ".join(topic_words(model, tid, "KeyBERT")) if tid != -1 else "",
            "ar_%": round(100 * (g["lang"] == "ar").mean(), 1),
            "reviews_%": round(100 * (g["kind"] == "review").mean(), 1),
            "news_%": round(100 * (g["kind"] == "article").mean(), 1),
            "top_video": vids.index[0] if len(vids) else "",
            "top_video_%": round(100 * vids.iloc[0] / len(g), 1) if len(vids) else 0.0,
            "mean_likes": round(g.loc[g["kind"].isin(("comment", "reply")), "engagement"].mean(), 1)
            if g["kind"].isin(("comment", "reply")).any() else 0.0,
            "top_channel": g["channel"].value_counts().index[0],
        })
    return pd.DataFrame(rows).sort_values(["topic"]).reset_index(drop=True)


def topic_flags(table: pd.DataFrame, ar_min: float = 80.0, video_min: float = 50.0) -> pd.DataFrame:
    """Topics worth a second look: almost only Arabic (a language cluster rather than a theme) or
    mostly one video's comment section."""
    flags = []
    for _, r in table[table["topic"] != -1].iterrows():
        why = []
        if r["ar_%"] >= ar_min:
            why.append(f"{r['ar_%']}% Arabic")
        if r["top_video_%"] >= video_min:
            why.append(f"{r['top_video_%']}% from one video ({r['top_video']})")
        if why:
            flags.append({"topic": r["topic"], "label": r["label"], "size": r["size"], "flag": "; ".join(why)})
    return pd.DataFrame(flags, columns=["topic", "label", "size", "flag"])


def topics_matching(table: pd.DataFrame, words: set[str]) -> list[int]:
    """Topics whose c-TF-IDF or KeyBERT words contain any of `words` (for sanity checks)."""
    out = []
    for r in table[table["topic"] != -1].itertuples():
        tw = {w for col in (r.ctfidf_words, r.keybert_words) for p in str(col).split(", ") for w in p.split()}
        if tw & words:
            out.append(int(r.topic))
    return out


# ---------------------------------------------------------------- topic share per airline

def topic_share(df: pd.DataFrame) -> pd.DataFrame:
    """For each brand, the % of its rows in each topic. `share_%` includes the outlier topic (-1)
    and sums to 100 per brand; `share_excl_outliers_%` is among the brand's rows that have a topic."""
    n = df.groupby("brand").size()
    n_real = df[df["topic"] != -1].groupby("brand").size().reindex(n.index, fill_value=0)
    g = df.groupby(["brand", "topic", "topic_label"]).size().rename("rows").reset_index()
    g["share_%"] = (100 * g["rows"] / g["brand"].map(n)).round(2)
    real = g["topic"] != -1
    g["share_excl_outliers_%"] = np.where(
        real, (100 * g["rows"] / g["brand"].map(n_real).replace(0, np.nan)).round(2), np.nan)
    return g.sort_values(["brand", "topic"]).reset_index(drop=True)


def share_matrix(share: pd.DataFrame, top: int | None = None) -> pd.DataFrame:
    """Topics (rows, largest first, outliers left out) x brands (columns), values = share_%."""
    real = share[share["topic"] != -1]
    m = real.pivot_table(index="topic_label", columns="brand", values="share_%", fill_value=0.0)
    size = real.groupby("topic_label")["rows"].sum()
    m = m.loc[size.sort_values(ascending=False).index]
    return m.head(top) if top else m


def distinctive_topics(share: pd.DataFrame, min_rows: int = 20, top: int = 5) -> pd.DataFrame:
    """Per brand, the topics where its share is much higher than the other airlines'.

    lift = brand's share / mean share of the other brands (floored at 0.1% so a topic the others
    never mention does not give an infinite lift). Only topics with >= min_rows of the brand's rows.
    """
    real = share[share["topic"] != -1]
    idx = ["topic", "topic_label"]
    s = real.pivot_table(index=idx, columns="brand", values="share_%", fill_value=0.0)
    r = real.pivot_table(index=idx, columns="brand", values="rows", fill_value=0)
    out = []
    for b in s.columns:
        others = s.drop(columns=b).mean(axis=1)
        t = pd.DataFrame({"brand": b, "rows": r[b].astype(int), "share_%": s[b],
                          "others_mean_%": others.round(2), "lift": (s[b] / others.clip(lower=0.1)).round(1)})
        out.append(t[t["rows"] >= min_rows].sort_values("lift", ascending=False).head(top).reset_index())
    cols = ["brand", "topic", "topic_label", "rows", "share_%", "others_mean_%", "lift"]
    return pd.concat(out, ignore_index=True)[cols] if out else pd.DataFrame(columns=cols)


# ---------------------------------------------------------------- evaluation

def score_topics(words: list[list[str]], reference: list[list[str]]) -> dict:
    """c_v, NPMI (against `reference` texts) and diversity of a list of topics' top words."""
    from .coherence import coherence, topic_diversity

    cv, cv_per = coherence(words, reference, "c_v")
    npmi, _ = coherence(words, reference, "c_npmi")
    return {"topics": len(words), "c_v": cv, "c_npmi": npmi, "diversity": topic_diversity(words),
            "c_v_per_topic": cv_per}


def reproducibility(a: list[int], b: list[int]) -> dict:
    """How far two fits on the same data agree: identical assignments and the adjusted Rand index
    (1.0 = the same partition even if topic numbers differ)."""
    from sklearn.metrics import adjusted_rand_score

    a_, b_ = np.asarray(a), np.asarray(b)
    return {"identical_%": round(100 * float(np.mean(a_ == b_)), 2) if len(a_) else 100.0,
            "adjusted_rand_index": round(float(adjusted_rand_score(a_, b_)), 4),
            "topics": [int(len(set(a_) - {-1})), int(len(set(b_) - {-1}))]}


# ---------------------------------------------------------------- LDA baseline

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


def select_lda(train: list[list[str]], val: list[list[str]], ks: list[int], seed: int = 42):
    """Fit LDA for every k on train and pick k by c_v on the val texts (test stays unseen).
    Returns (sweep rows, best k, best model)."""
    rows, models = [], {}
    for k, lda, _ in fit_lda_sweep(train, ks, seed=seed):
        s = score_topics(lda_topic_words(lda), val)
        rows.append({"k": k, "c_v_val": s["c_v"], "c_npmi_val": s["c_npmi"], "diversity": s["diversity"]})
        models[k] = lda
    best = max(rows, key=lambda r: r["c_v_val"])["k"]
    return rows, best, models[best]
