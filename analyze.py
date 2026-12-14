"""Audience and topic analysis of the cleaned mentions (part 2, owner: MT).

Reads data/processed/mentions.jsonl and writes:
    data/processed/mentions_analysis.csv      id + topic, keywords and entities per mention (join on id)
    reports/analysis/analysis_report.md       results, audience insights and recommendations
    reports/analysis/metrics.json             coherence, diversity and other numbers
    reports/analysis/tables/*.csv             every table in the report
    reports/analysis/figures/*.png            charts for the report and slides
    reports/analysis/html/*.html              interactive BERTopic charts
    reports/analysis/validation/*.csv         sheets for the manual topic check and the NER test set

Usage:
    python analyze.py                  # everything (first run downloads ~1.5 GB of models)
    python analyze.py --skip-ner       # faster: no NER
    python analyze.py --skip-lda       # no LDA baseline
    python analyze.py --refresh        # recompute cached embeddings and NER output
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd

from smm.analysis import audience as aud
from smm.analysis import charts
from smm.analysis.data import load_mentions
from smm.analysis.markdown import md_table
from smm.config import ROOT, load_config


def log(msg: str, t0: float) -> None:
    print(f"[{time.time() - t0:6.0f}s] {msg}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(ROOT / "config.json"))
    ap.add_argument("--input", default=str(ROOT / "data" / "processed" / "mentions.jsonl"))
    ap.add_argument("--out", default=str(ROOT / "reports" / "analysis"))
    ap.add_argument("--skip-ner", action="store_true")
    ap.add_argument("--skip-lda", action="store_true")
    ap.add_argument("--refresh", action="store_true", help="recompute cached embeddings and NER")
    ap.add_argument("--new-sheets", action="store_true",
                    help="overwrite the validation sheets (they are never overwritten otherwise)")
    args = ap.parse_args()

    t0 = time.time()
    cfg = load_config(args.config)
    acfg = cfg.get("analysis", {})
    seed = acfg.get("seed", 42)
    random.seed(seed)
    np.random.seed(seed)

    out = Path(args.out)
    tables, figs, html, val = (out / d for d in ("tables", "figures", "html", "validation"))
    for d in (tables, figs, html, val):
        d.mkdir(parents=True, exist_ok=True)
    cache = ROOT / ".cache"
    cache.mkdir(exist_ok=True)

    df = load_mentions(args.input)
    log(f"Loaded {len(df)} mentions", t0)
    metrics: dict = {"mentions": len(df), "seed": seed}
    report: list[str] = []

    # ------------------------------------------------------------------ audience
    src = aud.by_source(df)
    channels = aud.by_channel(df, top=20)
    videos = aud.by_video(df)
    langs = aud.by_language(df)
    skip = acfg.get("exclude_first_hours_after_upload", 48)  # see smm/analysis/audience.py
    hours, weekdays = aud.by_hour(df, skip), aud.by_weekday(df, skip)
    matrix, months = aud.weekday_hour_matrix(df, skip), aud.by_month(df)
    for name, t in [("by_source", src), ("by_channel", channels), ("top_videos", videos),
                    ("by_language", langs), ("comments_by_hour_utc", hours), ("comments_by_weekday", weekdays),
                    ("weekday_hour_utc", matrix), ("mentions_by_month", months)]:
        t.to_csv(tables / f"{name}.csv", encoding="utf-8-sig")
    charts.hbar(channels.set_index("channel")["mentions"].head(12), "Where the brand is discussed",
                "Mentions (videos, comments and articles)", figs / "top_channels.png")
    charts.hour_bars(hours, f"When the audience comments (excluding each video's first {skip} h)",
                     figs / "comments_by_hour.png")
    charts.heatmap(matrix, f"Audience comments by weekday and hour (excluding each video's first {skip} h)",
                   figs / "weekday_hour_heatmap.png")
    charts.lines(months.loc[months.index >= "2025-01"], "Mentions per month", "Mentions",
                 figs / "mentions_per_month.png")
    log("Audience statistics done", t0)

    # ------------------------------------------------------------------ topics
    from smm.analysis import topics as tp
    from smm.analysis.coherence import coherence, topic_diversity

    stop = tp.topic_stopwords(cfg)
    texts = tp.topic_texts(df, stop)
    embedder = tp.load_embedder(acfg["embedding_model"])
    emb_path = cache / "embeddings.npy"
    ids_path = cache / "embeddings_ids.json"
    if (not args.refresh and emb_path.exists() and ids_path.exists()
            and json.loads(ids_path.read_text()) == df["id"].tolist()):
        embeddings = np.load(emb_path)
    else:
        embeddings = tp.embed(embedder, df["text_clean"].fillna("").tolist())
        np.save(emb_path, embeddings)
        ids_path.write_text(json.dumps(df["id"].tolist()))
    log("Embeddings ready", t0)

    model, raw_topics, topics = tp.fit_bertopic(texts, embeddings, embedder,
                                                min_topic_size=acfg.get("min_topic_size", 15), seed=seed)
    df["topic"] = topics
    df["topic_label"] = [tp.topic_label(model, t) for t in topics]
    df["topic_words"] = [", ".join(tp.topic_words(model, t)) if t != -1 else "" for t in topics]
    ttable = tp.topic_table(model, df, topics)
    ttable.to_csv(tables / "topics.csv", index=False, encoding="utf-8-sig")
    real = [t for t in sorted(set(topics)) if t != -1]
    bt_words = [tp.topic_words(model, t) for t in real]
    bt_cv, bt_cv_per = coherence(bt_words, texts, "c_v")
    bt_npmi, _ = coherence(bt_words, texts, "c_npmi")
    metrics["bertopic"] = {
        "topics": len(real), "c_v": bt_cv, "c_npmi": bt_npmi, "diversity": topic_diversity(bt_words),
        "outliers_before_reduction_%": round(100 * float(np.mean(np.array(raw_topics) == -1)), 1),
        "outliers_after_reduction_%": round(100 * float(np.mean(np.array(topics) == -1)), 1),
        "c_v_per_topic": dict(zip(map(str, real), bt_cv_per)),
    }
    log(f"BERTopic: {len(real)} topics, c_v={bt_cv}", t0)
    biggest = ttable[ttable.topic != -1].sort_values("size", ascending=False).head(15)
    charts.hbar(biggest.set_index("label")["size"], f"The 15 largest of {len(real)} topics (BERTopic)",
                "Mentions", figs / "topic_sizes.png")
    for name, fn in [("topics_map", lambda: model.visualize_topics()),
                     ("topic_words", lambda: model.visualize_barchart(top_n_topics=len(real), n_words=8)),
                     ("topic_hierarchy", lambda: model.visualize_hierarchy()),
                     ("documents_map", lambda: model.visualize_documents(
                         df["text_clean"].str.slice(0, 120).tolist(), embeddings=embeddings))]:
        try:
            fn().write_html(html / f"{name}.html")
        except Exception as e:  # small topic counts can break some BERTopic plots
            print(f"  (skipped {name}: {e})")

    if not args.skip_lda:
        lo, hi = acfg.get("lda_topic_range", [5, 20])
        ks = list(range(lo, hi + 1, 3))
        sweep = tp.fit_lda_sweep(texts, ks, seed=seed)
        lda_rows = []
        for k, lda, _ in sweep:
            words = tp.lda_topic_words(lda)
            cv, _ = coherence(words, texts, "c_v")
            npmi, _ = coherence(words, texts, "c_npmi")
            lda_rows.append({"k": k, "c_v": cv, "c_npmi": npmi, "diversity": topic_diversity(words)})
        lda_df = pd.DataFrame(lda_rows)
        lda_df.to_csv(tables / "lda_sweep.csv", index=False)
        best = lda_df.sort_values("c_v", ascending=False).iloc[0]
        best_lda = next(m for k, m, _ in sweep if k == best.k)
        pd.DataFrame({"topic": range(best_lda.num_topics),
                      "words": [", ".join(w) for w in tp.lda_topic_words(best_lda)]}).to_csv(
            tables / "lda_best_topics.csv", index=False, encoding="utf-8-sig")
        metrics["lda"] = {"sweep": lda_rows, "best_k": int(best.k), "c_v": float(best.c_v),
                          "c_npmi": float(best.c_npmi), "diversity": float(best.diversity)}
        charts.coherence_sweep(ks, lda_df["c_v"].tolist(), bt_cv, figs / "coherence_bertopic_vs_lda.png")
        log(f"LDA sweep done, best k={int(best.k)} c_v={best.c_v}", t0)

    # Train/test split: refit both models on 80% of the mentions, score them on the unseen 20%.
    # The topics used in the rest of the report come from the model fitted on all mentions.
    train, test = tp.split_indices(df, acfg.get("test_size", 0.2), seed)
    lo, hi = acfg.get("lda_topic_range", [5, 20])
    metrics["held_out"] = tp.held_out_evaluation(
        texts, embeddings, embedder, train, test, min_topic_size=acfg.get("min_topic_size", 15), seed=seed,
        lda_ks=None if args.skip_lda else list(range(lo, hi + 1, 3)))
    log(f"Held-out evaluation done: {metrics['held_out']}", t0)

    # ------------------------------------------------------------------ keywords
    from smm.analysis.keywords import aggregate, extract_keywords

    kws = extract_keywords(df["text_norm"].fillna("").tolist(), embedder, stop,
                           top_n=acfg.get("keywords_top_n", 5))
    df["keywords"] = [", ".join(w for w, _ in k) for k in kws]
    kw_all = aggregate(kws, top=25)
    kw_lang = aggregate(kws, df["lang"].tolist(), top=15)
    kw_source = aggregate(kws, df["source"].tolist(), top=15)
    kw_topic = aggregate(kws, df["topic_label"].tolist(), top=8)
    for name, t in [("keywords_all", kw_all), ("keywords_by_language", kw_lang),
                    ("keywords_by_source", kw_source), ("keywords_by_topic", kw_topic)]:
        t.to_csv(tables / f"{name}.csv", index=False, encoding="utf-8-sig")
    charts.hbar(kw_all.set_index("keyword")["score"].head(15), "Top keywords (KeyBERT)",
                "Summed relevance score across mentions", figs / "top_keywords.png")
    log("Keywords done", t0)

    # ------------------------------------------------------------------ NER
    ents_table = None
    if not args.skip_ner:
        from smm.analysis import ner

        pred_path = out / "ner_predictions.csv"
        patterns = ner.compile_products(acfg.get("products", {}))
        products = [ner.find_products(t, patterns) for t in df["text_norm"].fillna("")]
        cached = pd.read_csv(pred_path) if pred_path.exists() and not args.refresh else None
        if cached is not None and set(cached["id"]) == set(df["id"]) and "model_entities" in cached:
            m = cached.set_index("id")["model_entities"].to_dict()
            model_ents = [ner.parse_entities(m[i]) for i in df["id"]]
        else:
            pipe = ner.load_ner(acfg["ner_model"])
            model_ents = ner.run_ner(df["text_clean"].fillna("").tolist(), pipe)
        ents = ner.combine(model_ents, products)
        df["entities"] = [ner.to_string(e) for e in ents]
        pd.DataFrame({"id": df["id"], "model_entities": [ner.to_string(e) for e in model_ents],
                      "entities": df["entities"]}).to_csv(pred_path, index=False, encoding="utf-8-sig")
        # The brand itself is in nearly every mention, so it is left out of the counts, as are
        # religious phrases ("God bless", prayers) that the model tags as people.
        brand = cfg["brand"]
        ents_table = ner.top_entities(
            ents, top=15, exclude={*cfg["preprocessing"].get("brand_stopwords", []), *acfg.get("ner_ignore", [])},
            exclude_prefixes=(brand, f"fly {brand}", "طيران الإمارات", "الإمارات للطيران"))
        ents_table.to_csv(tables / "top_entities.csv", index=False, encoding="utf-8-sig")
        charts.entity_panels(ents_table, figs / "top_entities.png")
        metrics["ner"] = {"mentions_with_entity_%": round(100 * float(np.mean([bool(e) for e in ents])), 1),
                          "entities_by_type": pd.Series([t for e in ents for _, t in e]).value_counts().to_dict()}
        log("NER done", t0)

    # ------------------------------------------------------------------ validation sheets
    from smm.analysis.validation import ner_sample, topic_sample

    sheets = {"topic_validation_sheet.csv": lambda: topic_sample(df, acfg.get("topic_validation_per_topic", 5), seed),
              "ner_validation_sheet.csv": lambda: ner_sample(df, acfg.get("ner_validation_sample", 60), seed)}
    for name, make in sheets.items():
        if args.new_sheets or not (val / name).exists():
            make().to_csv(val / name, index=False, encoding="utf-8-sig")
            print(f"  wrote {val / name}")

    # ------------------------------------------------------------------ outputs
    keep = ["id", "source", "kind", "channel", "created_at", "lang", "topic", "topic_label", "keywords"]
    keep += ["entities"] if "entities" in df else []
    df[keep].to_csv(ROOT / "data" / "processed" / "mentions_analysis.csv", index=False, encoding="utf-8-sig")

    topic_eng = aud.engagement_by(df, "topic_label", min_count=15)
    topic_eng = topic_eng[topic_eng.index != "Outliers (no clear topic)"]
    topic_eng.to_csv(tables / "engagement_by_topic.csv", encoding="utf-8-sig")
    topic_by_channel = pd.crosstab(df["channel"], df["topic_label"]).loc[channels["channel"].head(8)]
    topic_by_channel.to_csv(tables / "topics_by_channel.csv", encoding="utf-8-sig")
    recs = aud.recommendations(df, topic_eng, exclude_first_hours=skip)
    metrics["audience"] = {"peak_window_utc": aud.peak_window(hours)[:2],
                           "busiest_weekday": weekdays.idxmax(),
                           "comment_share_%": round(100 * float((df["kind"] == "comment").mean()), 1)}
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False, default=str),
                                      encoding="utf-8")

    b = metrics["bertopic"]
    report += [
        "# Audience and topic analysis\n",
        f"Brand: **{cfg['brand']}**. {len(df)} cleaned mentions "
        f"({df['created_at'].min():%Y-%m-%d} to {df['created_at'].max():%Y-%m-%d}). "
        "Generated by `python analyze.py`; all times are UTC.\n",
        "## 1. Recommendations: where to put content and ads\n",
        "\n".join(f"{i}. {r}" for i, r in enumerate(recs, 1)) + "\n",
        "## 2. Where the audience talks\n", md_table(src),
        "Top channels:\n", md_table(channels.head(12)),
        "![](figures/top_channels.png)\n",
        "Videos whose comment sections hold the most discussion:\n", md_table(videos),
        "Mentions per language:\n", md_table(langs.reset_index()),
        "## 3. When the audience talks\n",
        "![](figures/comments_by_hour.png)\n", "![](figures/weekday_hour_heatmap.png)\n",
        "![](figures/mentions_per_month.png)\n",
        "## 4. Topics (BERTopic)\n",
        f"**{b['topics']} topics**; coherence c_v = **{b['c_v']}**, NPMI = **{b['c_npmi']}**, "
        f"topic diversity = **{b['diversity']}**. "
        f"Outliers: {b['outliers_before_reduction_%']}% after clustering, "
        f"{b['outliers_after_reduction_%']}% after moving close outliers into their nearest topic.\n",
        md_table(ttable.drop(columns=["keybert_words"])),
        "![](figures/topic_sizes.png)\n",
        f"Engagement of audience comments by topic. `popular_%` is the share of comments with "
        f"{aud.POPULAR_LIKES}+ likes; `max_likes` shows when a single viral comment drives the mean:\n",
        md_table(topic_eng.reset_index()),
        "Interactive charts: `html/topics_map.html`, `html/topic_words.html`, `html/topic_hierarchy.html`, "
        "`html/documents_map.html`.\n",
    ]
    if "lda" in metrics:
        lm = metrics["lda"]
        better = "BERTopic" if b["c_v"] >= lm["c_v"] else "LDA"
        report += [
            "### Comparison with LDA\n",
            md_table(pd.DataFrame([
                {"model": "BERTopic", "topics": b["topics"], "c_v": b["c_v"], "c_npmi": b["c_npmi"],
                 "diversity": b["diversity"]},
                {"model": f"LDA (best k={lm['best_k']})", "topics": lm["best_k"], "c_v": lm["c_v"],
                 "c_npmi": lm["c_npmi"], "diversity": lm["diversity"]}])),
            f"Higher c_v: **{better}**; higher NPMI: "
            f"**{'BERTopic' if b['c_npmi'] >= lm['c_npmi'] else 'LDA'}**. The two measures can disagree: c_v "
            "rewards words that appear in similar contexts, while NPMI rewards words that appear in the same "
            "mention. Coherence also ignores what the manual check sees (whether a topic means something "
            "useful), so read it together with the topic table and the manual check. LDA was trained for k = "
            f"{', '.join(str(r['k']) for r in lm['sweep'])}; the best k by c_v is shown.\n",
            "![](figures/coherence_bertopic_vs_lda.png)\n",
        ]
    h = metrics["held_out"]
    rows = [{"model": "BERTopic", **h["bertopic"]}] + ([{"model": "LDA", **h["lda"]}] if "lda" in h else [])
    report += ["### Train/test evaluation\n",
               f"Both models were refitted on a training set of {h['train_size']} mentions (80%, stratified by "
               f"source and language) and scored on {h['test_size']} test mentions they had not seen. "
               "Coherence on the test set checks that the topic words also go together in new mentions. "
               "LDA's number of topics was chosen using the training set only.\n",
               md_table(pd.DataFrame(rows).fillna("")),
               f"{h['bertopic']['test_outliers_%']}% of test mentions could not be placed in any BERTopic topic.\n"]
    report += ["## 5. Keywords (KeyBERT)\n", md_table(kw_all.drop(columns=["group"]).head(20)),
               "![](figures/top_keywords.png)\n",
               "By language:\n", md_table(kw_lang.groupby("group").head(8))]
    if ents_table is not None:
        report += ["## 6. Named entities\n",
                   f"{metrics['ner']['mentions_with_entity_%']}% of mentions contain at least one entity "
                   "(the brand name itself is excluded from the counts below).\n",
                   md_table(ents_table, 60), "![](figures/top_entities.png)\n"]
    report += ["## 7. Evaluation\n",
               "Coherence and diversity are above. The manual checks are scored by `python evaluate.py` "
               "once the sheets in `validation/` are filled in; see `evaluation.md`.\n"]
    (out / "analysis_report.md").write_text("\n".join(report), encoding="utf-8")
    log(f"Done. Report: {out / 'analysis_report.md'}", t0)


if __name__ == "__main__":
    main()
