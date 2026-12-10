"""One-off collection of hard negatives for the GRU relevance classifier (see smm/hard_negatives.py).

    python scripts/collect_hard_negatives.py collect    # network: Google News + a few YouTube searches
    python scripts/collect_hard_negatives.py build      # -> data/labelled/relevance_hard_negatives.csv

collect saves the raw results to data/external/hard_negatives/ (gitignored, NOT data/raw/, so
they never reach mentions.csv or brand_metrics.csv). build cleans them, keeps texts containing
the brand word, removes texts already in mentions/rejected, applies the hand-check decisions in
data/labelled/relevance_hard_negatives_checks.csv, pseudonymises authors and assigns splits.
YouTube quota used by collect: about 600 units of the 10,000 a day.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from smm.collectors.news import collect_google_news  # noqa: E402
from smm.collectors.youtube import collect_youtube  # noqa: E402
from smm.config import ROOT, brand_configs, load_config, load_secrets  # noqa: E402
from smm.hard_negatives import NEWS_QUERIES, YOUTUBE_QUERIES, dedupe, needs_reading, to_rows  # noqa: E402
from smm.privacy import get_salt, pseudonymise  # noqa: E402
from smm.splits import assign_splits  # noqa: E402
from smm.storage import load_jsonl, save_jsonl  # noqa: E402

RAW_DIR = ROOT / "data" / "external" / "hard_negatives"
OUT = ROOT / "data" / "labelled" / "relevance_hard_negatives.csv"
CHECKS = ROOT / "data" / "labelled" / "relevance_hard_negatives_checks.csv"
MAX_NEWS_PER_QUERY = 60
COLUMNS = ["id", "brand", "query", "source", "source_type", "lang", "created_at", "title", "text_raw",
           "text_sentiment", "text_clean", "author_hash", "rule_keep", "airline_word", "is_relevant",
           "label_source", "check_note", "split", "split_group"]


def collect() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    key = load_secrets()["YOUTUBE_API_KEY"]
    for brand, queries in NEWS_QUERIES.items():
        items = []
        for q in queries:
            arabic = any("\u0600" <= ch <= "\u06ff" for ch in q)
            got = collect_google_news(brand, [q], locales=[["ar", "SA"]] if arabic else [["en", "US"]])
            items.extend(got[:MAX_NEWS_PER_QUERY])
        save_jsonl(items, RAW_DIR / f"news_{brand.lower().replace(' ', '_')}.jsonl")
        print(f"news    {brand:<14} {len(items)}")
        if key and YOUTUBE_QUERIES.get(brand):
            vids = collect_youtube(brand, YOUTUBE_QUERIES[brand], key, max_videos_per_keyword=8,
                                   max_comments_per_video=100, include_replies=False,
                                   arabic_locale={"relevanceLanguage": "ar", "regionCode": "SA"})
            save_jsonl(vids, RAW_DIR / f"youtube_{brand.lower().replace(' ', '_')}.jsonl")
            print(f"youtube {brand:<14} {len(vids)}")


def build() -> None:
    cfg = load_config()
    rules = {b["brand"]: b.get("relevance") or {} for b in brand_configs(cfg)}
    min_date = cfg.get("preprocessing", {}).get("min_date") or ""
    read = lambda p: pd.read_csv(p, encoding="utf-8-sig", keep_default_na=False, low_memory=False)  # noqa: E731
    known = set()
    for name in ("mentions.csv", "rejected.csv"):
        known |= set(read(ROOT / "data" / "processed" / name)["text_clean"].str.lower())

    rows = []
    for path in sorted(RAW_DIR.glob("*.jsonl")):
        recs = load_jsonl(path)
        brand = recs[0]["brand"] if recs else None
        if brand:
            rows += to_rows(recs, brand, rules[brand])
    rows = [r for r in rows if r["lang"] in ("ar", "en", "mixed") and r["n_tokens"] >= 2
            and (r.get("created_at") or "")[:10] >= min_date]
    rows = dedupe(rows, known)

    checks = read(CHECKS) if CHECKS.exists() else pd.DataFrame(columns=["id", "is_relevant", "note"])
    decided = {r.id: (int(r.is_relevant), r.note) for r in checks.itertuples()}
    for r in rows:
        if r["id"] in decided:
            r["is_relevant"], r["check_note"] = decided[r["id"]]
            r["label_source"] = "manual_check"
    rows = pseudonymise(rows, get_salt())
    assign_splits(rows)
    df = pd.DataFrame(rows)[COLUMNS].sort_values(["brand", "id"])
    df.to_csv(OUT, index=False, encoding="utf-8-sig")

    unread = [r for r in rows if needs_reading(r) and r["id"] not in decided]
    print(f"Saved {len(df)} rows -> {OUT.relative_to(ROOT)}")
    print(pd.crosstab([df["brand"], df["source_type"]], [df["lang"]]).to_string())
    print(f"is_relevant: {df['is_relevant'].value_counts().to_dict()}  rule_keep=1: {int(df['rule_keep'].sum())}")
    print(f"Rows to read (rule keeps them or airline word) not yet checked: {len(unread)}")
    cols = ["id", "brand", "query", "rule_keep", "text_clean"]
    pd.DataFrame([{c: r[c] for c in cols} for r in unread], columns=cols).to_csv(
        RAW_DIR / "to_check.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["collect", "build"])
    {"collect": collect, "build": build}[ap.parse_args().step]()
