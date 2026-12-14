"""Clean, normalize, tokenize and deduplicate all collected mentions.

Reads every file in data/raw/ and writes:
    data/processed/mentions.csv      (open in Excel / pandas)
    data/processed/mentions.jsonl    (tokens kept as lists)
    data/processed/rejected.csv      (rows removed as "not about the brand", for the GRU)
    reports/preprocessing_report.json
    reports/stats.md
    reports/news_duplicates.json
    data/processed/brand_metrics.csv: the top_videos_views_relevant rows (smm/views.py)
"""
from __future__ import annotations

import argparse
import json

import pandas as pd

from smm.config import ROOT, brand_configs, load_config
from smm.preprocessing import deduplicate, preprocess_by_brand
from smm.news_dedup import duplicate_report
from smm.privacy import get_salt, pseudonymise
from smm.schema import check_dates
from smm.splits import assign_splits, check_no_leakage, split_summary
from smm.stats import collection_stats, processed_stats, to_markdown
from smm.storage import load_dir, save_jsonl
from smm.views import relevant_views, write_metric
from smm.low_content import add_low_content


def dedupe_within_brand(records: list[dict]) -> list[dict]:
    """The same rejected text can come from several videos or days: keep it once per brand."""
    out: list[dict] = []
    for brand in dict.fromkeys(r.get("brand") for r in records):
        kept, _ = deduplicate([r for r in records if r.get("brand") == brand], text_key="text_clean",
                              by_id=True, by_text=True)
        out.extend(kept)
    return out


def add_pos_columns(records: list[dict]) -> None:
    """Nouns and noun phrases from the HMM tagger (smm/models/hmm_pos.py) for English rows, for
    topic / aspect analysis. Only if the model has been trained (scripts/run_hmm.py); it needs
    numpy only. Arabic and mixed rows get empty columns (the tagger is English-only)."""
    folder = ROOT / "models" / "hmm_pos"
    if not (folder / "hmm.npz").exists():
        return
    from smm.models.hmm_pos import HMMTagger, pos_columns
    tagger = HMMTagger.load(folder)
    for r in records:
        r.update(pos_columns(tagger, r["text_clean"]) if r.get("lang") == "en"
                 else {"pos_nouns": "", "pos_noun_phrases": ""})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(ROOT / "config.json"))
    ap.add_argument("--input", default=str(ROOT / "data" / "raw"))
    ap.add_argument("--output", default=str(ROOT / "data" / "processed"))
    args = ap.parse_args()

    cfg = load_config(args.config)
    salt = get_salt()   # checked first: stop before the slow work if .env has no AUTHOR_SALT
    pcfg = cfg.get("preprocessing", {})
    raw = load_dir(args.input)
    if not raw:
        raise SystemExit(f"No .jsonl files in {args.input}. Run collect.py first.")

    # Each brand (the monitored brand and its competitors) is cleaned with its own relevance
    # rules and brand stopwords; only the words listed in config are removed (not "airline",
    # "fly" etc. from the search keywords).
    rejected: list[dict] = []        # removed as "not about the brand": negatives for the GRU
    processed, report = preprocess_by_brand(
        raw, brand_configs(cfg), keep_languages=pcfg.get("keep_languages", ["ar", "en", "mixed"]),
        min_tokens=pcfg.get("min_tokens", 2), remove_emoji=pcfg.get("remove_emojis", True),
        min_date=pcfg.get("min_date"), rejected=rejected)

    # Views of each YouTube search's results without the videos rejected for that brand (an Etihad
    # search can return an Emirates video). Uses the brand + video id only, before pseudonymising.
    n_views = write_metric(relevant_views(raw, rejected), f"{args.output}/brand_metrics.csv")

    add_pos_columns(processed)
    # Comments with no opinion about the airline ("nice video", prayers, greetings): kept, but
    # flagged so topic / sentiment analysis can leave them out (smm/low_content.py).
    add_low_content(processed)
    # Real user names stay in data/raw/ only: the shared files get a salted hash instead.
    processed = pseudonymise(processed, salt)
    rejected = pseudonymise(dedupe_within_brand(rejected), salt)
    # Train / val / test for the models: comments stay with their video, a news story with its
    # copies, identical texts together (smm/splits.py). Hash-based, so a row never changes split.
    # Kept and rejected rows are split together, so a video's comments share one split.
    assign_splits(processed + rejected)
    report["splits"] = {"rows": split_summary(processed), "by_source_type": split_summary(processed, "source_type"),
                        "leakage_check": check_no_leakage(processed)}
    save_jsonl(processed, f"{args.output}/mentions.jsonl")
    df = pd.DataFrame(processed)
    for col in ("tokens", "tokens_nostop"):
        df[col] = df[col].str.join(" ")
    df["extra"] = df["extra"].apply(lambda d: json.dumps(d, ensure_ascii=False))
    df.to_csv(f"{args.output}/mentions.csv", index=False, encoding="utf-8-sig")  # BOM: Excel shows Arabic
    rej = pd.DataFrame(rejected)
    if not rej.empty:
        for col in ("tokens", "tokens_nostop"):
            rej[col] = rej[col].str.join(" ")
        rej["extra"] = rej["extra"].apply(lambda d: json.dumps(d, ensure_ascii=False))
    rej.to_csv(f"{args.output}/rejected.csv", index=False, encoding="utf-8-sig")
    report["rejected_saved"] = len(rejected)

    coll, proc = collection_stats(raw), processed_stats(processed)
    # created_at = when it was posted (UTC), collected_at = when we downloaded it.
    coll["date_checks"] = check_dates(raw)
    bad = {s: {k: v for k, v in c.items() if k != "records" and v}
           for s, c in coll["date_checks"].items()}
    bad = {s: c for s, c in bad.items() if c}
    if bad:
        print(f"WARNING: date problems found: {bad}")
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports" / "preprocessing_report.json").write_text(json.dumps(
        {"collection": coll, "preprocessing": report, "processed": proc},
        indent=2, ensure_ascii=False), encoding="utf-8")
    # Task E: the same story from Google News and NewsAPI (different ids and text, so the
    # text-duplicate step doesn't catch it). Reported, not removed; splits keep a story together.
    news_dups = duplicate_report(processed)
    (ROOT / "reports" / "news_duplicates.json").write_text(
        json.dumps(news_dups, indent=2, ensure_ascii=False), encoding="utf-8")
    (ROOT / "reports" / "stats.md").write_text(to_markdown(coll, report, proc), encoding="utf-8")

    print(f"Raw mentions:      {report['input']}")
    for reason, n in report["removed"].items():
        print(f"  removed {reason:<22} {n}")
    print(f"Clean mentions:    {report['output']}")
    print(f"By brand:          {proc['by_brand']}")
    print(f"By source:         {proc['by_source']}")
    print(f"By language:       {proc['by_language']}")
    print(f"Rejected (not about the brand) saved: {len(rejected)} -> rejected.csv")
    print(f"Splits:            {report['splits']['rows']}  leakage: {report['splits']['leakage_check']}")
    print(f"News in both Google News and NewsAPI: {news_dups['same_day']['cross_source_groups']} stories")
    print(f"top_videos_views_relevant: {n_views} searches -> brand_metrics.csv")
    print("Saved data/processed/mentions.csv, reports/stats.md")


if __name__ == "__main__":
    main()
