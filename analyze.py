"""Audience and topic analysis of the cleaned mentions (part 2, owner: MT).

Reads data/processed/mentions.jsonl (3 airlines: Emirates, Qatar Airways, Etihad) and
data/processed/brand_metrics.csv (share of voice), and writes:
    data/processed/mentions_analysis.csv      brand + id + topic, keywords and entities (join on brand, id)
    reports/analysis/audience_report.md       audience part: per brand, share of voice, cross-brand
    reports/analysis/analysis_report.md       results, audience insights and recommendations
    reports/analysis/metrics.json             coherence, diversity and other numbers
    reports/analysis/tables/*.csv             every table in the report
    reports/analysis/figures/*.png            charts for the report and slides
    reports/analysis/html/*.html              interactive BERTopic charts
    reports/analysis/validation/*.csv         sheets for the manual topic check and the NER test set
    reports/analysis/embeddings.npy           cached embeddings (one per id), reused while the texts are unchanged

Every audience table has a `brand` column; charts are made per brand (<name>_<brand>.png).
Topics, keywords and NER use one shared model for all three airlines, without creator
comments and low-content comments, with `brand` kept as a column. BERTopic and LDA are
fitted on part 1's train split; val chooses LDA's k; coherence is reported on test.

Usage:
    python analyze.py --audience-only  # audience tables + share of voice only (fast, no models)
    python analyze.py                  # everything (first run downloads ~1.5 GB of models; use a GPU)
    python analyze.py --repro-check    # + fit BERTopic twice and compare (the Kaggle run: kaggle/run_analysis.ipynb)
    python analyze.py --skip-ner       # no NER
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
from smm.config import ROOT, brand_configs, load_config


def log(msg: str, t0: float) -> None:
    print(f"[{time.time() - t0:6.0f}s] {msg}", flush=True)


def slug(brand: str) -> str:
    return brand.lower().replace(" ", "_")


def audience_part(df: pd.DataFrame, brands: list[str], bm: pd.DataFrame | None, tables: Path, figs: Path,
                  skip: int) -> tuple[list[str], dict]:
    """Audience tables (brand column), per-brand charts, share of voice and recommendations.
    Returns the Markdown section for the reports and the numbers for metrics.json."""
    overview = aud.brand_overview(df, brands, skip)
    sov = aud.share_of_voice(bm) if bm is not None else pd.DataFrame()
    src, channels, videos = aud.by_source(df), aud.by_channel(df, top=20), aud.by_video(df)
    langs, months = aud.by_language(df), aud.by_month(df).reset_index()
    hours = aud.per_brand(aud.by_hour, df, brands, exclude_first_hours=skip)
    weekdays = aud.per_brand(aud.by_weekday, df, brands, exclude_first_hours=skip)
    matrix = aud.per_brand(aud.weekday_hour_matrix, df, brands, exclude_first_hours=skip)
    content = aud.engagement_by_content_type(df, brands)
    for name, t in [("brand_overview", overview), ("share_of_voice", sov), ("by_source", src),
                    ("by_channel", channels), ("top_videos", videos), ("by_language", langs),
                    ("comments_by_hour_utc", hours), ("comments_by_weekday", weekdays),
                    ("weekday_hour_utc", matrix), ("mentions_by_month", months),
                    ("engagement_by_content_type", content)]:
        t.to_csv(tables / f"{name}.csv", index=False, encoding="utf-8-sig")

    md = ["## Overview per airline\n",
          "Audience = YouTube comments and replies, without those written by the video's own channel. "
          "Low-content comments (\"wow\", \"nice video\", prayers) count as activity here but are left "
          f"out of topics and opinions. Timing skips each video's first {skip} h after upload. "
          "Mention counts are capped samples, not share of voice.\n",
          md_table(overview)]
    if not sov.empty:
        md += ["## Share of voice\n",
               "From `brand_metrics.csv` (uncapped): views of the relevant videos in each airline's YouTube "
               "search results, and the number of app ratings, on the latest date with all three airlines "
               "(latest collection run of that day).\n",
               md_table(sov.assign(share=(100 * sov["share"]).round(1)).rename(columns={"share": "share_%"}))]
    md += ["## Cross-airline comparison\n",
           "\n".join(f"- {line}" for line in aud.cross_brand_summary(overview, sov)) + "\n"]
    if not content.empty:
        md += ["## Engagement by content type\n",
               "Two scopes. *audience comments*: comments vs replies written by the audience (creator comments "
               "left out). *all mentions*: every kind of mention. The units differ (likes, \"helpful\" votes on "
               "reviews, none for news), so compare one kind across airlines, not kinds with each other. "
               f"`popular_%` = share with {aud.POPULAR_LIKES}+ likes or votes. Table: "
               "`tables/engagement_by_content_type.csv`.\n",
               md_table(content.sort_values(["scope", "kind", "brand"]), 40)]

    recs = {}
    for b in brands:
        s = slug(b)
        bc = channels[channels["brand"] == b]
        charts.hbar(bc.set_index("channel")["mentions"].head(12), f"Where {b} is discussed",
                    "Mentions (videos, comments, replies, reviews, articles)", figs / f"top_channels_{s}.png")
        charts.hour_bars(aud.by_hour(df, skip, brand=b),
                         f"When the {b} audience comments (excluding each video's first {skip} h)",
                         figs / f"comments_by_hour_{s}.png", utc_offset=aud.HOME_UTC_OFFSET.get(b, 4))
        charts.heatmap(aud.weekday_hour_matrix(df, skip, brand=b),
                       f"{b}: audience comments by weekday and hour (excluding each video's first {skip} h)",
                       figs / f"weekday_hour_heatmap_{s}.png")
        bm_ = aud.by_month(df, brand=b).droplevel("brand")
        series = pd.DataFrame({  # at most 4 lines per chart: comments and replies together
            "audience comments": bm_.get("comment", 0) + bm_.get("reply", 0),
            "app reviews": bm_.get("review", 0), "news": bm_.get("news", 0), "videos": bm_.get("video", 0)},
            index=bm_.index)
        charts.lines(series.loc[series.index >= "2025-01"], f"{b}: mentions per month", "Mentions",
                     figs / f"mentions_per_month_{s}.png")
        recs[b] = aud.recommendations(df, b, exclude_first_hours=skip)
        md += [f"## {b}\n", "Recommendations:\n",
               "\n".join(f"{i}. {r}" for i, r in enumerate(recs[b], 1)) + "\n",
               "Top channels:\n", md_table(bc.drop(columns=["brand"]).head(10)),
               f"![](figures/top_channels_{s}.png)\n",
               "Videos whose comment sections hold the most audience talk:\n",
               md_table(videos[videos["brand"] == b].drop(columns=["brand"])),
               f"![](figures/comments_by_hour_{s}.png)\n", f"![](figures/weekday_hour_heatmap_{s}.png)\n",
               f"![](figures/mentions_per_month_{s}.png)\n"]
    numbers = {"overview": overview.to_dict(orient="records"), "share_of_voice": sov.to_dict(orient="records"),
               "recommendations": recs}
    return md, numbers


# ---------------------------------------------------------------- topic share outputs
# Shared by the full run and `--topic-tables-only`, so both give the same tables, chart and report text.

LEFT_OUT_MD_START = "Topics left out of the distinctive table"
LEFT_OUT_MD_END = "Sanity check, Etihad"


def left_out_table(ttable: pd.DataFrame, acfg: dict, tables: Path) -> pd.DataFrame:
    """Topics kept in topics.csv and the full heatmap but left out of the distinctive table and the
    slide heatmap (single-video topics and the junk in `distinctive_exclude`)."""
    from smm.analysis import topics as tp

    left_out = tp.left_out_topics(ttable, acfg.get("distinctive_exclude", []),
                                  video_min=acfg.get("single_video_min", 40))
    left_out.to_csv(tables / "topics_left_out.csv", index=False, encoding="utf-8-sig")
    return left_out


def distinctive_and_slide(share: pd.DataFrame, ttable: pd.DataFrame, left_ids: set, acfg: dict, brands: list[str],
                          tables: Path, figs: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """distinctive_topics.csv, presentation_topics.csv and the slide heatmap."""
    from smm.analysis import topics as tp

    distinct = tp.distinctive_topics(share, min_rows=acfg.get("distinctive_min_rows", 20), exclude=left_ids)
    distinct.to_csv(tables / "distinctive_topics.csv", index=False, encoding="utf-8-sig")
    pcfg = acfg.get("presentation_topics", {})
    pres = tp.presentation_topics(share, ttable, exclude=left_ids, n=pcfg.get("n", 15),
                                  min_size=pcfg.get("min_size", 100))
    pres.to_csv(tables / "presentation_topics.csv", index=False, encoding="utf-8-sig")
    if not pres.empty:
        charts.topic_share_heatmap(pres.set_index("topic_label")[[b_ for b_ in brands if b_ in pres.columns]],
                                   f"{len(pres)} topics where the airlines differ most (% of each airline's mentions)",
                                   figs / "topic_share_heatmap_presentation.png", row_scale=True)
    return distinct, pres


def topic_share_md(left_out: pd.DataFrame, distinct: pd.DataFrame, pres: pd.DataFrame, acfg: dict) -> list[str]:
    """Report lines from the left-out table to the slide heatmap (starts with LEFT_OUT_MD_START)."""
    pcfg = acfg.get("presentation_topics", {})
    return [
        f"{LEFT_OUT_MD_START} and the slide heatmap (still in `topics.csv` and the full "
        "heatmap): single-video topics and clear junk listed in `config.json` (`distinctive_exclude`):\n",
        md_table(left_out) if not left_out.empty else "(none)\n",
        "Most distinctive topics per airline (lift = the airline's share / mean share of the other two):\n",
        md_table(distinct),
        *([f"Slide version: the {len(pres)} topics where the airlines differ most (size >= "
           f"{pcfg.get('min_size', 100)}, not left out, under 80% Arabic; ranked by (max - min share) / mean "
           "share; `tables/presentation_topics.csv`):\n",
           "![](figures/topic_share_heatmap_presentation.png)\n"] if not pres.empty else []),
    ]


def topic_tables_only(cfg: dict, out: Path) -> None:
    """Redo the left-out table, the distinctive table, presentation_topics.csv and the slide heatmap
    from an earlier run's topics.csv and topic_share_by_brand.csv (pandas only, no model), e.g. after
    adding junk entries to `distinctive_exclude`. metrics.json and analysis_report.md are updated in place."""
    acfg = cfg.get("analysis", {})
    tables, figs = out / "tables", out / "figures"
    ttable = pd.read_csv(tables / "topics.csv", encoding="utf-8-sig")
    share = pd.read_csv(tables / "topic_share_by_brand.csv", encoding="utf-8-sig")
    brands = [b["brand"] for b in brand_configs(cfg)]
    brands += sorted(set(share["brand"]) - set(brands))
    left_out = left_out_table(ttable, acfg, tables)
    distinct, pres = distinctive_and_slide(share, ttable, set(left_out["topic"]), acfg, brands, tables, figs)

    mpath = out / "metrics.json"
    if mpath.exists():
        m = json.loads(mpath.read_text(encoding="utf-8"))
        m.setdefault("bertopic", {})["left_out_of_distinctive"] = left_out.to_dict(orient="records")
        ts = m.setdefault("topic_share", {})
        ts["distinctive"] = distinct.to_dict(orient="records")
        ts["presentation_topics"] = pres.to_dict(orient="records")
        mpath.write_text(json.dumps(m, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    rpath = out / "analysis_report.md"
    if rpath.exists():
        text = rpath.read_text(encoding="utf-8")
        a, b = text.find(LEFT_OUT_MD_START), text.find(LEFT_OUT_MD_END)
        if a < 0 or b < a:
            raise SystemExit(f"{rpath}: topic-share block not found; run the full analysis instead")
        text = text[:a] + "\n".join(topic_share_md(left_out, distinct, pres, acfg)) + "\n" + text[b:]
        rpath.write_text(text, encoding="utf-8")
    print(f"Left out {len(left_out)} topics; distinctive table, presentation_topics.csv and the slide heatmap "
          f"redone in {out}")


# Shared by the full run and `--entity-tables-only`, so both give the same tables, charts and report text.
ENTITIES_MD_START, ENTITIES_MD_END = "## 6. Named entities", "## 7. Evaluation"


def entity_outputs(cfg: dict, ents: list, row_brands: list[str], brands: list[str], tables: Path, figs: Path):
    """Entity counts from the NER output (model entities + products, one list per mention): each
    mention's own airline name (incl. its code and misspellings, e.g. EK, Ethihad) and religious phrases are
    left out, and known mistypes are corrected (ICE, Avios -> product). Writes top_entities.csv,
    top_entities_by_brand.csv and the entity charts; returns (all, per brand, metrics)."""
    from smm.analysis import ner
    acfg = cfg.get("analysis", {})
    ents = ner.retype_entities(ents, acfg.get("entity_type_fixes"))
    own = ner.own_brand_names(brand_configs(cfg), aud.OFFICIAL_CHANNELS, acfg.get("own_airline_names"))
    # Each row's own airline is in nearly every mention, so it is left out of the counts (rival
    # airlines stay: they are competitor mentions), as are religious phrases ("God bless",
    # prayers) that the model tags as people.
    counted = ner.drop_own_brand(ents, row_brands, own)
    ignore = set(acfg.get("ner_ignore", []))
    ents_table = ner.top_entities(counted, top=15, exclude=ignore)
    ents_table.to_csv(tables / "top_entities.csv", index=False, encoding="utf-8-sig")
    charts.entity_panels(ents_table, figs / "top_entities.png",
                         title="Most mentioned entities, all airlines (mentions containing each)")
    ents_brand = ner.top_entities_by_brand(counted, row_brands, top=10, exclude=ignore)
    ents_brand.to_csv(tables / "top_entities_by_brand.csv", index=False, encoding="utf-8-sig")
    for b_ in brands:
        eb = ents_brand[ents_brand["brand"] == b_]
        if not eb.empty:
            charts.entity_panels(eb, figs / f"top_entities_{slug(b_)}.png",
                                 title=f"{b_}: most mentioned entities (own airline name left out)")
    has_ent = pd.Series([bool(e) for e in counted])
    rb = pd.Series(row_brands)
    nm = {"mentions_with_entity_%": round(100 * float(np.mean([bool(e) for e in ents])), 1),
          "mentions_with_entity_%_by_brand_own_name_left_out": (100 * has_ent.groupby(rb).mean()).round(1).to_dict(),
          "entities_by_type": pd.Series([t for e in ents for _, t in e]).value_counts().to_dict(),
          "products_by_brand": {b_: int(sum(any(t == "PRODUCT" for _, t in e)
                                            for e, r in zip(counted, row_brands) if r == b_)) for b_ in brands}}
    return ents_table, ents_brand, nm


def entities_md(nm: dict, ents_table: pd.DataFrame, ents_brand: pd.DataFrame, brands: list[str]) -> list[str]:
    lines = [ENTITIES_MD_START + "\n",
             f"{nm['mentions_with_entity_%']}% of mentions contain at least one entity. In the counts below "
             "each mention's own airline name (and its code and misspellings, e.g. EK, Ethihad) is left out (rival airlines stay: they are "
             "competitor mentions); products are kept. Mentions with an entity after that, per airline: "
             + ", ".join(f"{k} {v}%" for k, v in nm["mentions_with_entity_%_by_brand_own_name_left_out"].items())
             + ".\n",
             "### Per airline\n"]
    for b_ in brands:
        eb = ents_brand[ents_brand["brand"] == b_]
        if not eb.empty:
            lines += [f"**{b_}**\n", md_table(eb.drop(columns=["brand"]), 40),
                      f"![](figures/top_entities_{slug(b_)}.png)\n"]
    return lines + ["### All airlines together\n", md_table(ents_table, 60), "![](figures/top_entities.png)\n"]


def entity_tables_only(cfg: dict, out: Path) -> None:
    """Redo the entity tables, charts, metrics.json["ner"] and the report's entity section from an
    earlier run's ner_predictions.csv (column `entities`: model entities + products), without
    running NER again."""
    from smm.analysis import ner
    tables, figs = out / "tables", out / "figures"
    pred = pd.read_csv(out / "ner_predictions.csv", encoding="utf-8-sig", keep_default_na=False, dtype=str)
    ents = [ner.parse_entities(e) for e in pred["entities"]]
    brands = [b["brand"] for b in brand_configs(cfg)]
    brands += sorted(set(pred["brand"]) - set(brands))
    ents_table, ents_brand, nm = entity_outputs(cfg, ents, pred["brand"].tolist(), brands, tables, figs)
    mpath = out / "metrics.json"
    if mpath.exists():
        m = json.loads(mpath.read_text(encoding="utf-8"))
        m["ner"] = nm
        mpath.write_text(json.dumps(m, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    rpath = out / "analysis_report.md"
    if rpath.exists():
        text = rpath.read_text(encoding="utf-8")
        a, b = text.find(ENTITIES_MD_START), text.find(ENTITIES_MD_END)
        if a < 0 or b < a:
            raise SystemExit(f"{rpath}: entity section not found; run the full analysis instead")
        text = text[:a] + "\n".join(entities_md(nm, ents_table, ents_brand, brands)) + "\n" + text[b:]
        rpath.write_text(text, encoding="utf-8")
    print(f"Entity tables, charts and report section redone from {len(pred)} rows of ner_predictions.csv in {out}")


SENTIMENT_CSV = ROOT / "reputation" / "results" / "mentions_final_sentiment.csv"  # Part 3 (MI), frozen data


def insights_tables(cfg: dict, out: Path, analysis_csv: Path, sentiment_csv: Path | None = SENTIMENT_CSV) -> None:
    """Personas and app-store timing for audience_insights.md, from mentions_analysis.csv (pandas only),
    and sentiment per topic when Part 3's labels exist."""
    from smm.analysis import insights
    tables = out / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(analysis_csv, encoding="utf-8-sig")
    personas = insights.persona_table(df, cfg.get("analysis", {}).get("personas", {}))
    personas.to_csv(tables / "insights_personas.csv", index=False, encoding="utf-8-sig")
    timing = insights.store_timing(df)
    timing.to_csv(tables / "insights_store_timing.csv", index=False, encoding="utf-8-sig")
    print(f"  wrote insights_personas.csv ({len(personas)} rows) and insights_store_timing.csv "
          f"({len(timing)} rows) in {tables}")
    # Sentiment per topic, when Part 3's labels for the same (frozen) mentions are in the repo.
    if sentiment_csv is not None and Path(sentiment_csv).exists():
        sent = pd.read_csv(sentiment_csv, encoding="utf-8-sig", dtype={"id": str}, low_memory=False)
        table, join = insights.sentiment_by_topic(df.astype({"id": str}), sent)
        table.to_csv(tables / "sentiment_by_topic.csv", index=False, encoding="utf-8-sig")
        print(f"  wrote sentiment_by_topic.csv ({len(table)} rows): {join['matched']} of {join['analysis_rows']} "
              f"mentions matched Part 3's labels on (brand, id)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(ROOT / "config.json"))
    ap.add_argument("--input", default=str(ROOT / "data" / "processed" / "mentions.jsonl"))
    ap.add_argument("--out", default=str(ROOT / "reports" / "analysis"))
    ap.add_argument("--audience-only", action="store_true",
                    help="only the audience tables, share of voice and recommendations (no models)")
    ap.add_argument("--metrics", default=str(ROOT / "data" / "processed" / "brand_metrics.csv"))
    ap.add_argument("--skip-ner", action="store_true")
    ap.add_argument("--topic-tables-only", action="store_true",
                    help="only redo the left-out / distinctive / slide-heatmap outputs from an earlier run's CSVs "
                         "(no model; e.g. after editing distinctive_exclude)")
    ap.add_argument("--entity-tables-only", action="store_true",
                    help="only redo the entity tables, charts and report section from ner_predictions.csv (no NER run)")
    ap.add_argument("--insights-tables", action="store_true",
                    help="only write the persona and app-store timing tables for audience_insights.md "
                         "from data/processed/mentions_analysis.csv (no model)")
    ap.add_argument("--skip-lda", action="store_true")
    ap.add_argument("--refresh", action="store_true", help="recompute cached embeddings and NER")
    ap.add_argument("--repro-check", action="store_true",
                    help="fit BERTopic a second time on the same data and report how far the topics agree")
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
    if args.topic_tables_only:
        topic_tables_only(cfg, out)
        return
    if args.entity_tables_only:
        entity_tables_only(cfg, out)
        return
    analysis_csv = ROOT / "data" / "processed" / "mentions_analysis.csv"
    if args.insights_tables:
        insights_tables(cfg, out, analysis_csv)
        return
    tables, figs, html, val = (out / d for d in ("tables", "figures", "html", "validation"))
    for d in (tables, figs, html, val):
        d.mkdir(parents=True, exist_ok=True)

    df = load_mentions(args.input)
    log(f"Loaded {len(df)} mentions", t0)
    metrics: dict = {"mentions": len(df), "seed": seed}
    report: list[str] = []

    # ------------------------------------------------------------------ audience
    brands = [b["brand"] for b in brand_configs(cfg)]
    brands += sorted(set(df["brand"]) - set(brands))
    bm_path = Path(args.metrics)
    bm = pd.read_csv(bm_path, encoding="utf-8-sig", keep_default_na=False) if bm_path.exists() else None
    skip = acfg.get("exclude_first_hours_after_upload", 48)  # see smm/analysis/audience.py
    audience_md, metrics["audience"] = audience_part(df, brands, bm, tables, figs, skip)
    (out / "audience_report.md").write_text(
        "\n".join(["# Audience analysis: Emirates, Qatar Airways and Etihad\n",
                   f"{len(df)} cleaned mentions ({df['created_at'].min():%Y-%m-%d} to "
                   f"{df['created_at'].max():%Y-%m-%d}). Generated by `python analyze.py`; times are UTC "
                   "unless a home-market time is given.\n"] + audience_md), encoding="utf-8")
    log("Audience statistics done", t0)
    if args.audience_only:
        (out / "metrics_audience.json").write_text(
            json.dumps(metrics, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
        log(f"Done (audience only). Report: {out / 'audience_report.md'}", t0)
        return

    # Topics, keywords and NER: one shared model for the three airlines, without creator comments
    # and low-content comments ("wow", "nice video", prayers); brand stays a column.
    all_rows = df
    df = aud.topic_input(all_rows)
    metrics["topic_input"] = {"rows": len(df), "left_out_creator": int(all_rows["is_creator"].sum()),
                              "left_out_low_content": int((all_rows["low_content"] & ~all_rows["is_creator"]).sum()),
                              "by_brand": df["brand"].value_counts().to_dict()}
    log(f"Topic input: {len(df)} of {len(all_rows)} rows", t0)

    # ------------------------------------------------------------------ topics
    from smm.analysis import topics as tp
    from smm.analysis.data import SPLITS
    from smm.preprocessing import normalize_text

    if df["split"].isna().any():
        raise SystemExit(f"{int(df['split'].isna().sum())} topic rows have no train/val/test `split`; "
                         "re-run part 1 (preprocess.py) so mentions.jsonl has the split column.")
    stop = tp.topic_stopwords(cfg)
    names = tp.name_words(cfg)  # airline names, misspellings, codes and hub cities (topics and keywords)
    # One document per id: an id filed under two airlines is embedded, fitted and scored once,
    # and `pos` copies each document's results back to its (brand, id) rows.
    u, pos = tp.unique_docs(df)
    u_texts = tp.topic_texts(u, stop)
    u_split = u["split"].to_numpy()
    train_idx = np.flatnonzero(u_split == "train")
    ref = {s: [u_texts[i] for i in np.flatnonzero(tp.reference_mask(u, s))] for s in SPLITS}
    metrics["split"] = {
        "rows": df["split"].value_counts().to_dict(), "documents": u["split"].value_counts().to_dict(),
        "ids_under_two_brands": int((df.groupby("id")["brand"].nunique() > 1).sum()),
        "text_in_earlier_split_left_out": int(u["text_in_earlier_split"].sum()),
        "scored_documents": {s: len(v) for s, v in ref.items()}}

    embedder = tp.load_embedder(acfg["embedding_model"])
    log(f"Embedding model on {embedder.device}", t0)
    u_clean = u["text_clean"].fillna("").tolist()
    # Embeddings never see the airline names or hub cities: two inputs are tried, names replaced by
    # placeholders ("the airline", "the city") and names deleted (smm/analysis/names.py). Only the
    # embedding input changes: every table, sheet and chart keeps the original text.
    from smm.analysis.names import mask_texts
    # analysis.bertopic_variant fixes input, merge and N (only that embedding input is computed);
    # without it the full grid of analysis.topic_variants is fitted and the selection rule picks one.
    vset = tp.variant_settings(acfg)
    inputs, merges, max_largest = vset["inputs"], vset["merges"], vset["max_largest_pct"]
    embs: dict[str, np.ndarray] = {}
    masked: dict[str, list[str]] = {}
    metrics["embedding_mask"] = {}
    for mode in inputs:
        masked[mode] = mask_texts(u_clean, cfg, mode)
        n_changed = sum(a != b for a, b in zip(u_clean, masked[mode]))
        metrics["embedding_mask"][mode] = {"documents": len(u_clean), "changed": n_changed,
                                           "changed_%": round(100 * n_changed / max(len(u_clean), 1), 1)}
        # Each input has its own cache; the key covers the model, the input name and every text.
        emb_path, key_path = out / f"embeddings_{mode}.npy", out / f"embeddings_{mode}_key.json"
        key = tp.embedding_key(f"{acfg['embedding_model']}|{mode}", u["id"].tolist(), masked[mode])
        old_key = json.loads(key_path.read_text(encoding="utf-8")).get("key") if key_path.exists() else None
        if not args.refresh and emb_path.exists() and old_key == key:
            embs[mode] = np.load(emb_path)
            log(f"Embeddings ({mode}) loaded from cache (texts unchanged)", t0)
        else:
            embs[mode] = tp.embed(embedder, masked[mode])
            np.save(emb_path, embs[mode])
            key_path.write_text(json.dumps({"key": key, "model": acfg["embedding_model"], "documents": len(u),
                                            "input": f"text_clean, airline names and hub cities: {mode}"}),
                                encoding="utf-8")
            log(f"Embeddings ({mode}) computed for {len(u)} documents", t0)
        log(f"Names masked ({mode}) in {n_changed} of {len(u_clean)} documents", t0)
    changed = [i for i, t in enumerate(u_clean) if any(masked[m][i] != t for m in inputs)][:200]
    pd.DataFrame({"id": u["id"].iloc[changed].tolist(), "text": [u_clean[i] for i in changed],
                  **{f"embedded_as_{m}": [masked[m][i] for i in changed] for m in inputs}}).to_csv(
        tables / "embedding_mask_examples.csv", index=False, encoding="utf-8-sig")

    mts, thr = acfg.get("min_topic_size", 15), acfg.get("outlier_threshold", 0.35)
    n_options = vset["nr_topics_options"]
    # Every input x merge x N is fitted on train; the selection rule (fixed in advance, see
    # topics._variant_key) picks one: largest topic <= max_largest % of the train + val rows,
    # then the best val c_v. Test is not used for the choice.
    rows_per_doc = np.bincount(pos, minlength=len(u))
    model, u_raw, u_topics, grid, chosen = tp.fit_variants(
        u_texts, embs, u_split, embedder, merges=merges, min_topic_size=mts, seed=seed, outlier_threshold=thr,
        nr_topics_options=n_options, val_reference=ref["val"], doc_weights=rows_per_doc,
        max_largest_pct=max_largest)
    u_raw, u_topics = np.asarray(u_raw), np.asarray(u_topics)
    embeddings = embs[chosen["input"]]
    n_chosen = chosen["nr_topics"]
    fallback = bool(grid) and not chosen.get("qualifies", True)
    # A fixed variant gets its own one-row file, so it never overwrites a grid run's results.
    pd.DataFrame(grid).to_csv(tables / ("bertopic_variant_fixed.csv" if vset["fixed"] else "bertopic_variant_sweep.csv"),
                              index=False)
    n_sweep = [{k: r[k] for k in ("nr_topics", "topics", "c_v_val", "c_npmi_val", "diversity", "largest_topic_%",
                                  "clusters_before_merging", "chosen")}
               for r in grid if r["input"] == chosen["input"] and r["merge"] == chosen["merge"]]
    pd.DataFrame(n_sweep).to_csv(tables / "bertopic_nr_topics_sweep.csv", index=False)
    log(f"BERTopic variant chosen: {chosen['variant']}, N={n_chosen} "
        f"({chosen.get('clusters_before_merging')} clusters)", t0)
    if fallback:
        log(f"WARNING: no variant has its largest topic <= {max_largest}% of the train + val rows; "
            f"the one with the smallest largest topic was taken ({chosen['largest_topic_%']}%)", t0)
    real = sorted(t for t in model.get_topics() if t != -1)
    labels = {t: tp.topic_label(model, t) for t in [-1] + real}
    words_of = {t: ", ".join(tp.topic_words(model, t)) if t != -1 else "" for t in [-1] + real}
    df["topic"] = u_topics[pos]
    df["topic_label"] = df["topic"].map(labels)
    df["topic_words"] = df["topic"].map(words_of)
    ttable = tp.topic_table(model, df, df["topic"].tolist())
    ttable.to_csv(tables / "topics.csv", index=False, encoding="utf-8-sig")
    video_min = acfg.get("single_video_min", 40)
    flags = tp.topic_flags(ttable, video_min=video_min)
    flags.to_csv(tables / "topic_flags.csv", index=False, encoding="utf-8-sig")
    left_out = left_out_table(ttable, acfg, tables)
    left_ids = set(left_out["topic"])

    # Held-out evaluation: the topic words come from the train documents only; coherence is
    # computed on the test documents (texts already seen in an earlier split left out).
    bt_words = [tp.topic_words(model, t) for t in real]
    bt_test, bt_val, bt_train = (tp.score_topics(bt_words, ref[s]) for s in ("test", "val", "train"))
    # Raw outliers: HDBSCAN's -1 (val/test: transform's -1), before outliers are moved into the nearest topic.
    outliers = {s: {"documents": int((u_split == s).sum()),
                    "before_reduction_%": round(100 * float(np.mean(u_raw[u_split == s] == -1)), 1),
                    "after_reduction_%": round(100 * float(np.mean(u_topics[u_split == s] == -1)), 1)}
                for s in SPLITS if (u_split == s).any()}
    metrics["bertopic"] = {
        "topics": len(real), "fitted_on": "train", "min_topic_size": mts, "outlier_threshold": thr,
        "clusters_before_merging": chosen.get("clusters_before_merging", len(real)),
        "variant": {"input": chosen["input"], "merge": chosen["merge"], "nr_topics": n_chosen,
                    "largest_topic_%_train_val": chosen.get("largest_topic_%"), "fallback": fallback,
                    "fixed_in_config": vset["fixed"], "chosen_from": vset["chosen_from"]},
        "variant_rule": vset["rule"],
        "variant_sweep": grid,
        "nr_topics_options": n_options, "nr_topics_chosen": n_chosen, "nr_topics_chosen_by": "c_v on val",
        "nr_topics_sweep": n_sweep,
        "raw_outliers_%_by_split": {s: o["before_reduction_%"] for s, o in outliers.items()},
        "c_v_test": bt_test["c_v"], "c_npmi_test": bt_test["c_npmi"], "diversity": bt_test["diversity"],
        "c_v_val": bt_val["c_v"], "c_v_train": bt_train["c_v"], "c_npmi_train": bt_train["c_npmi"],
        "outliers_by_split": outliers,
        "outliers_all_rows_%": round(100 * float(np.mean(df["topic"] == -1)), 1),
        "c_v_per_topic_test": dict(zip(map(str, real), bt_test["c_v_per_topic"])),
        "flagged_topics": flags.to_dict(orient="records"),
        "left_out_of_distinctive": left_out.to_dict(orient="records"),
    }
    log(f"BERTopic: {len(real)} topics, test c_v={bt_test['c_v']}, NPMI={bt_test['c_npmi']}", t0)

    if args.repro_check:  # refit the chosen variant on the same train documents; nothing should change
        _, raw2, top2 = tp.fit_bertopic([u_texts[i] for i in train_idx], embeddings[train_idx], embedder,
                                        min_topic_size=mts, seed=seed, outlier_threshold=thr, nr_topics=n_chosen,
                                        use_ctfidf=chosen["merge"] == "ctfidf")
        metrics["reproducibility"] = {"clusters": tp.reproducibility(u_raw[train_idx], raw2),
                                      "after_outlier_reduction": tp.reproducibility(u_topics[train_idx], top2)}
        log(f"Reproducibility: {metrics['reproducibility']}", t0)

    biggest = ttable[ttable.topic != -1].sort_values("size", ascending=False).head(15)
    charts.hbar(biggest.set_index("label")["size"], f"The 15 largest of {len(real)} topics (BERTopic)",
                "Mentions", figs / "topic_sizes.png")
    tr_docs = u["text_clean"].fillna("").str.slice(0, 120).iloc[train_idx].tolist()
    for name, fn in [("topics_map", lambda: model.visualize_topics(custom_labels=True)),
                     ("topic_words", lambda: model.visualize_barchart(top_n_topics=len(real), n_words=8,
                                                                      custom_labels=True)),
                     ("topic_hierarchy", lambda: model.visualize_hierarchy(custom_labels=True)),
                     ("documents_map", lambda: model.visualize_documents(
                         tr_docs, embeddings=embeddings[train_idx], custom_labels=True))]:
        try:
            fn().write_html(html / f"{name}.html")
        except Exception as e:  # small topic counts can break some BERTopic plots
            print(f"  (skipped {name}: {e})")

    # ------------------------------------------------------------------ topic share per airline
    share = tp.topic_share(df)
    share.to_csv(tables / "topic_share_by_brand.csv", index=False, encoding="utf-8-sig")
    tp.share_matrix(share).to_csv(tables / "topic_share_matrix.csv", encoding="utf-8-sig")
    show = None if len(real) <= 50 else 30  # all topics when there are 50 or fewer
    charts.topic_share_heatmap(tp.share_matrix(share, top=show),
                               "Share of each airline's mentions per topic (%, "
                               + (f"all {len(real)} topics)" if show is None else f"{show} largest topics)"),
                               figs / "topic_share_heatmap.png")
    distinct, pres = distinctive_and_slide(share, ttable, left_ids, acfg, brands, tables, figs)
    out_share = share[share["topic"] == -1].set_index("brand")["share_%"].to_dict()
    # Sanity check (not forced): is there a topic about Etihad's Manchester City / Premier League ties?
    city_words = {normalize_text(w) for w in acfg.get("sanity_check_topic_words", [])}
    city = []
    for t in tp.topics_matching(ttable, city_words):
        g = share[share["topic"] == t]
        rows = g.set_index("brand")["rows"]
        city.append({"topic": t, "label": labels[t], "rows": int(rows.sum()),
                     "rows_by_brand": {k: int(v) for k, v in rows.items()},
                     "etihad_%_of_topic": round(100 * float(rows.get("Etihad", 0)) / max(int(rows.sum()), 1), 1)})
    metrics["topic_share"] = {"outliers_%_by_brand": out_share, "distinctive": distinct.to_dict(orient="records"),
                              "presentation_topics": pres.to_dict(orient="records"),
                              "sanity_check_man_city": city}
    log("Topic share per airline done", t0)

    # ------------------------------------------------------------------ LDA baseline
    if not args.skip_lda:
        lo, hi = acfg.get("lda_topic_range", [5, 20])
        ks = list(range(lo, hi + 1, acfg.get("lda_topic_step", 3)))
        sweep, best_k, lda = tp.select_lda([u_texts[i] for i in train_idx], ref["val"], ks, seed=seed)
        pd.DataFrame(sweep).to_csv(tables / "lda_sweep.csv", index=False)
        lw = tp.lda_topic_words(lda)
        lda_test, lda_train = tp.score_topics(lw, ref["test"]), tp.score_topics(lw, ref["train"])
        pd.DataFrame({"topic": range(lda.num_topics), "words": [", ".join(w) for w in lw]}).to_csv(
            tables / "lda_best_topics.csv", index=False, encoding="utf-8-sig")
        metrics["lda"] = {"sweep": sweep, "best_k": int(best_k), "chosen_by": "c_v on val",
                          "c_v_test": lda_test["c_v"], "c_npmi_test": lda_test["c_npmi"],
                          "diversity": lda_test["diversity"], "c_v_train": lda_train["c_v"],
                          "c_npmi_train": lda_train["c_npmi"]}
        charts.coherence_sweep(ks, [r["c_v_val"] for r in sweep], bt_val["c_v"],
                               figs / "coherence_bertopic_vs_lda.png",
                               ylabel="Coherence c_v on val (higher is better)")
        log(f"LDA: best k={best_k} by val c_v; test c_v={lda_test['c_v']}", t0)
        # Fair comparison: LDA with as many topics as BERTopic ended up with (same train tokens).
        k_same = len(real)
        if k_same > 1:
            same = lda if k_same == best_k else tp.fit_lda_sweep([u_texts[i] for i in train_idx], [k_same],
                                                                  seed=seed)[0][1]
            sw = tp.lda_topic_words(same)
            s_test, s_val, s_train = (tp.score_topics(sw, ref[x]) for x in ("test", "val", "train"))
            metrics["lda_same_n"] = {"k": k_same, "c_v_test": s_test["c_v"], "c_npmi_test": s_test["c_npmi"],
                                     "diversity": s_test["diversity"], "c_v_val": s_val["c_v"],
                                     "c_v_train": s_train["c_v"]}
            log(f"LDA at BERTopic's N (k={k_same}): test c_v={s_test['c_v']}", t0)
    b = metrics["bertopic"]
    comparison = [{"model": f"BERTopic (N={b['topics']}, chosen on val)", "topics": b["topics"],
                   "c_v_test": b["c_v_test"], "c_npmi_test": b["c_npmi_test"], "diversity": b["diversity"],
                   "c_v_val": b["c_v_val"], "c_v_train": b["c_v_train"],
                   "raw_outliers_test_%": b["raw_outliers_%_by_split"].get("test")}]
    if "lda" in metrics:
        lm = metrics["lda"]
        best_val = next((r["c_v_val"] for r in lm["sweep"] if r["k"] == lm["best_k"]), None)
        comparison.append({"model": f"LDA (k={lm['best_k']}, chosen on val)", "topics": lm["best_k"],
                           "c_v_test": lm["c_v_test"], "c_npmi_test": lm["c_npmi_test"],
                           "diversity": lm["diversity"], "c_v_val": best_val, "c_v_train": lm["c_v_train"],
                           "raw_outliers_test_%": None})
    if "lda_same_n" in metrics:
        ls = metrics["lda_same_n"]
        comparison.append({"model": f"LDA (k={ls['k']}, same N as BERTopic)", "topics": ls["k"],
                           "c_v_test": ls["c_v_test"], "c_npmi_test": ls["c_npmi_test"],
                           "diversity": ls["diversity"], "c_v_val": ls["c_v_val"], "c_v_train": ls["c_v_train"],
                           "raw_outliers_test_%": None})
    comparison = pd.DataFrame(comparison)
    comparison.to_csv(tables / "model_comparison.csv", index=False)

    # ------------------------------------------------------------------ keywords
    from smm.analysis.keywords import aggregate, build_candidates, extract_keywords

    kw_stop = stop | {w for x in acfg.get("keyword_extra_stopwords", []) for w in normalize_text(x).split()}
    cands = build_candidates(u, names, kw_stop)
    u_kws = extract_keywords(cands, embeddings, embedder, top_n=acfg.get("keywords_top_n", 5),
                             diversity=acfg.get("keyword_diversity", 0.5), method=acfg.get("keyword_method", "mmr"))
    kws = [u_kws[i] for i in pos]  # back to (brand, id) rows
    df["keywords"] = [", ".join(w for w, _ in k) for k in kws]
    kw_all = aggregate(u_kws, top=25)  # one vote per mention, even if it is filed under two airlines
    kw_brand = aggregate(kws, df["brand"].tolist(), top=20)
    kw_lang = aggregate(u_kws, u["lang"].tolist(), top=15)
    kw_source = aggregate(u_kws, u["source"].tolist(), top=15)
    kw_topic = aggregate(u_kws, [labels[t] for t in u_topics], top=8)
    for name, t in [("keywords_all", kw_all), ("keywords_by_brand", kw_brand), ("keywords_by_language", kw_lang),
                    ("keywords_by_source", kw_source), ("keywords_by_topic", kw_topic)]:
        t.to_csv(tables / f"{name}.csv", index=False, encoding="utf-8-sig")
    charts.hbar(kw_all.set_index("keyword")["score"].head(15), "Top keywords, all airlines (KeyBERT)",
                "Summed relevance score across mentions", figs / "top_keywords.png")
    for brand in brands:
        kb = kw_brand[kw_brand["group"] == brand]
        if not kb.empty:
            charts.hbar(kb.set_index("keyword")["score"].head(15), f"Top keywords: {brand} (KeyBERT)",
                        "Summed relevance score across mentions", figs / f"top_keywords_{slug(brand)}.png")
    has_pos = u.get("pos_noun_phrases", pd.Series("", index=u.index)).fillna("").astype(str).str.strip().ne("")
    metrics["keywords"] = {"method": acfg.get("keyword_method", "mmr"), "diversity": acfg.get("keyword_diversity", 0.5),
                           "documents_with_pos_noun_phrases_%": round(100 * float(has_pos.mean()), 1),
                           "documents_without_candidates": int(sum(not c for c in cands))}
    log("Keywords done", t0)

    # ------------------------------------------------------------------ NER
    ents_table = None
    if not args.skip_ner:
        from smm.analysis import ner

        pred_path = out / "ner_predictions.csv"
        patterns = ner.compile_products(acfg.get("products", {}))
        products = [ner.find_products(t, patterns) for t in df["text_norm"].fillna("")]
        cached = pd.read_csv(pred_path, keep_default_na=False) if pred_path.exists() and not args.refresh else None
        if cached is not None and ner.cache_usable(cached, df["id"]):
            # Same id under two brands = same text = same entities, so one row per id is enough.
            m = cached.drop_duplicates("id").set_index("id")["model_entities"].to_dict()
            model_ents = [ner.parse_entities(m[i]) for i in df["id"]]
        else:
            pipe = ner.load_ner(acfg["ner_model"])
            model_ents = ner.run_ner(df["text_clean"].fillna("").tolist(), pipe)
        ents = ner.combine(model_ents, products)
        df["entities"] = [ner.to_string(e) for e in ents]
        pd.DataFrame({"brand": df["brand"], "id": df["id"], "model_entities": [ner.to_string(e) for e in model_ents],
                      "entities": df["entities"], "ner_format": ner.NER_FORMAT}).to_csv(
            pred_path, index=False, encoding="utf-8-sig")
        # Each row's own airline is in nearly every mention, so it is left out of the counts (rival
        # airlines stay: they are competitor mentions), as are religious phrases ("God bless",
        # prayers) that the model tags as people.
        ents_table, ents_brand, metrics["ner"] = entity_outputs(cfg, ents, df["brand"].tolist(), brands, tables, figs)
        log("NER done", t0)

    # ------------------------------------------------------------------ validation sheets
    from smm.analysis.validation import (JUDGMENT_COLUMNS, NER_SHEET_COLUMNS, TOPIC_SHEET_COLUMNS, needs_new_sheet,
                                         ner_sheet, topic_sheet)

    topic_path = val / "topic_validation_sheet.csv"
    # Redrawn when missing, in an old format or still empty (the topics may have changed); a sheet
    # with any judgment filled in is kept unless --new-sheets.
    if args.new_sheets or needs_new_sheet(topic_path, TOPIC_SHEET_COLUMNS, JUDGMENT_COLUMNS):
        topic_sheet(df, acfg.get("validation_per_brand", 20), acfg.get("validation_split", "test"), seed).to_csv(
            topic_path, index=False, encoding="utf-8-sig")
        print(f"  wrote {topic_path}")
    ner_path = val / "ner_validation_sheet.csv"
    if not args.skip_ner and (args.new_sheets or needs_new_sheet(ner_path, NER_SHEET_COLUMNS,
                                                                 ["gold_entities", "notes",
                                                                  "ai_suggested_entities"])):  # same rule
        ner_sheet(df, acfg.get("ner_validation_per_brand", 20), acfg.get("validation_split", "test"), seed).to_csv(
            ner_path, index=False, encoding="utf-8-sig")
        print(f"  wrote {ner_path}")

    # ------------------------------------------------------------------ outputs
    keep = ["brand", "id", "split", "source", "source_type", "kind", "channel", "created_at", "lang", "topic",
            "topic_label", "keywords"]
    keep += ["entities"] if "entities" in df else []
    df[keep].to_csv(analysis_csv, index=False, encoding="utf-8-sig")
    insights_tables(cfg, out, analysis_csv)

    topic_eng = aud.engagement_by(df, "topic_label", min_count=15)
    topic_eng = topic_eng[topic_eng.index.get_level_values("topic_label") != tp.OUTLIER_LABEL]
    topic_eng.to_csv(tables / "engagement_by_topic.csv", encoding="utf-8-sig")
    pd.crosstab([df["brand"], df["channel"]], df["topic_label"]).to_csv(
        tables / "topics_by_channel.csv", encoding="utf-8-sig")
    # Recommendations again, now with each airline's most engaging topic.
    recs = {b_: aud.recommendations(all_rows, b_, topic_eng, exclude_first_hours=skip) for b_ in brands}
    metrics["audience"]["recommendations"] = recs
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False, default=str),
                                      encoding="utf-8")

    sp = metrics["split"]
    out_by = b["outliers_by_split"]
    report += [
        "# Audience and topic analysis\n",
        f"Airlines: **{', '.join(brands)}**. {len(all_rows)} cleaned mentions "
        f"({all_rows['created_at'].min():%Y-%m-%d} to {all_rows['created_at'].max():%Y-%m-%d}); "
        f"{len(df)} go into the topic model (creator and low-content comments left out). "
        "Generated by `python analyze.py`; all times are UTC.\n",
        "## 1. Recommendations: where to put content and ads\n",
        "\n".join(f"### {b_}\n\n" + "\n".join(f"{i}. {r}" for i, r in enumerate(recs[b_], 1)) + "\n"
                  for b_ in brands),
        "## 2-3. Where and when the audience talks\n",
        "Full tables and per-airline charts: `audience_report.md`.\n",
        *audience_md,
        "## 4. Topics (one BERTopic model for the three airlines)\n",
        f"Fitted on part 1's **train** split ({sp['documents'].get('train', 0)} documents; an id filed under two "
        f"airlines counts once: {sp['ids_under_two_brands']} such ids), then val and test mentions were assigned "
        f"to its topics. HDBSCAN found **{b['clusters_before_merging']} clusters**; they were merged to "
        f"**{b['topics']} topics**. Variant chosen: **{b['variant']['input']} names, merge by "
        f"{b['variant']['merge']}, N = {b['nr_topics_chosen']}**.\n",
        "The embeddings never see the airline names, misspellings, codes or hub cities: they were either "
        "replaced by \"the airline\" / \"the city\" (placeholder) or deleted ("
        + ", ".join(f"{m}: {v['changed']} of {v['documents']} documents changed"
                    for m, v in metrics["embedding_mask"].items())
        + "; examples in `tables/embedding_mask_examples.csv`). The same words are left out of the topic "
        "words. All tables show the original text.\n",
        *([f"Variant {b['variant_rule']}. It was chosen after a grid run of every input x merge x N "
           f"(`{b['variant']['chosen_from'] or 'see the methodology doc'}`, methodology section 11): no "
           "variant met the 15% size limit set in advance, and this one has the best val c_v and NPMI; test "
           "was not used. This run's fit of it (`tables/bertopic_variant_fixed.csv`):\n"]
          if b["variant"]["fixed_in_config"] else
          ["Every input x merge (topic embeddings or topic words, c-TF-IDF) x N was fitted on train. Selection "
           f"rule, fixed before the run: {b['variant_rule']} (`tables/bertopic_variant_sweep.csv`):\n"]),
        md_table(pd.DataFrame(b["variant_sweep"]).drop(columns=["variant"], errors="ignore"))
        if b["variant_sweep"] else "(no variants)\n",
        *(["**No variant met the size limit**: the one with the smallest largest topic was taken.\n"]
          if b["variant"]["fallback"] else []),
        "Raw outliers (no topic before moving close outliers into their nearest topic, cosine >= "
        f"{b['outlier_threshold']}) and outliers left after that step: "
        + ", ".join(f"{s} {o['before_reduction_%']}% raw, {o['after_reduction_%']}% after"
                    for s, o in out_by.items()) + ".\n",
        md_table(ttable.drop(columns=["keybert_words"]), 60),
        "![](figures/topic_sizes.png)\n",
    ]
    if not flags.empty:
        report += ["Topics to read with care (mostly one language, or mostly one video's comments):\n",
                   md_table(flags)]
    report += [
        "### Topic share per airline\n",
        "% of each airline's mentions in each topic (all splits). Outliers per airline: "
        + ", ".join(f"{k} {v}%" for k, v in out_share.items()) + ". Full table: `tables/topic_share_by_brand.csv`.\n",
        "![](figures/topic_share_heatmap.png)\n",
        *topic_share_md(left_out, distinct, pres, acfg),
        "Sanity check, Etihad and Manchester City / Premier League: "
        + ("; ".join(f"{c['label']} ({c['rows']} rows, {c['etihad_%_of_topic']}% Etihad)" for c in city)
           if city else "no topic has football words among its top words.") + "\n",
        f"Engagement of audience comments by topic. `popular_%` is the share of comments with "
        f"{aud.POPULAR_LIKES}+ likes; `max_likes` shows when a single viral comment drives the mean:\n",
        md_table(topic_eng.reset_index()),
        "Interactive charts (train documents): `html/topics_map.html`, `html/topic_words.html`, "
        "`html/topic_hierarchy.html`, `html/documents_map.html`.\n",
        "### Held-out evaluation and comparison with LDA\n",
        f"Coherence is computed on the **test** split ({sp['scored_documents'].get('test', 0)} documents, texts "
        "already seen in an earlier split left out), which neither model was fitted on. LDA was fitted on the "
        "same train tokens for k = " + (", ".join(str(r["k"]) for r in metrics["lda"]["sweep"])
                                        if "lda" in metrics else "(skipped)")
        + "; k was chosen by c_v on the **val** split. For a fair comparison LDA is also shown with the same "
        "number of topics as BERTopic. Diversity = share of unique words among all topics' top 10 words.\n",
        md_table(comparison),
        "c_v rewards words that appear in similar contexts, NPMI words that appear in the same mention; they "
        "can disagree. Coherence also ignores whether a topic means something useful, which the manual "
        "check covers.\n",
    ]
    if "lda" in metrics:
        report.append("![](figures/coherence_bertopic_vs_lda.png)\n")
    if "reproducibility" in metrics:
        r_ = metrics["reproducibility"]["after_outlier_reduction"]
        report.append(f"Reproducibility: a second fit with the same seed gives {r_['identical_%']}% identical "
                      f"topic assignments (adjusted Rand index {r_['adjusted_rand_index']}).\n")
    report += ["## 5. Keywords (KeyBERT, MMR)\n",
               "Candidates are part 1's noun phrases and nouns (English) or words and word pairs (Arabic), with "
               "all airline names removed.\n",
               md_table(kw_all.drop(columns=["group"]).head(20)), "![](figures/top_keywords.png)\n",
               "Per airline:\n", md_table(kw_brand.groupby("group").head(10)),
               "By language:\n", md_table(kw_lang.groupby("group").head(8))]
    if ents_table is not None:
        report += entities_md(metrics["ner"], ents_table, ents_brand, brands)
    report += ["## 7. Evaluation\n",
               "Coherence and diversity are above. The manual checks (`validation/topic_validation_sheet.csv` and "
               "`validation/ner_validation_sheet.csv`, 20 test mentions per airline each) are scored by "
               "`python evaluate.py`; see `evaluation.md`.\n"]
    (out / "analysis_report.md").write_text("\n".join(report), encoding="utf-8")
    log(f"Done. Report: {out / 'analysis_report.md'}", t0)


if __name__ == "__main__":
    main()
