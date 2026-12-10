"""Labelled app-store reviews: a current, bilingual sentiment test set for Part 3 (task A).

Every App Store / Google Play review has a 1-5 star rating, so it can be labelled:
    1-2 stars -> negative,  3 -> neutral,  4-5 -> positive
These are WEAK labels: the stars are the reviewer's own score, but sometimes they do not match
the text (5 stars + "app keeps crashing"), and reviews are about the app as well as the airline.
Skytrax (data/labelled/skytrax_reviews.csv) is English and from 2015; this set adds Arabic and
recent reviews. It uses the same leakage-safe splits as mentions.csv (smm/splits.py).
"""
from __future__ import annotations

import json

import pandas as pd

REVIEW_SOURCES = ("app_store", "google_play")
COLUMNS = ["id", "brand", "source", "country", "date", "lang", "rating", "label", "text_raw",
           "text_sentiment", "text_clean", "app_version", "author_hash", "split"]


def stars_to_label(rating) -> str | None:
    if rating is None or pd.isna(rating) or not 1 <= int(rating) <= 5:
        return None
    rating = int(rating)
    return "negative" if rating <= 2 else "neutral" if rating == 3 else "positive"


def build_app_review_labels(records: list[dict]) -> pd.DataFrame:
    """records: rows of data/processed/mentions.jsonl (already pseudonymised and split).
    Rows whose text is a copy of a text in an earlier split are left out (see smm/splits.py)."""
    rows = []
    for r in records:
        if r.get("source") not in REVIEW_SOURCES or r.get("text_in_earlier_split"):
            continue
        extra = r.get("extra") or {}
        if isinstance(extra, str):
            extra = json.loads(extra)
        label = stars_to_label(extra.get("rating"))
        if label is None:
            continue
        rows.append({"id": r["id"], "brand": r["brand"], "source": r["source"],
                     "country": extra.get("country", ""), "date": r.get("created_at", ""),
                     "lang": r["lang"], "rating": int(extra["rating"]), "label": label,
                     "text_raw": r["text_raw"], "text_sentiment": r["text_sentiment"],
                     "text_clean": r["text_clean"], "app_version": extra.get("app_version", ""),
                     "author_hash": r.get("author_hash", ""), "split": r["split"]})
    return pd.DataFrame(rows, columns=COLUMNS).sort_values("id").reset_index(drop=True)


def label_distribution(df: pd.DataFrame) -> dict:
    """Counts and shares of each label per language, plus per split and per brand."""
    def table(by: str) -> dict:
        counts = df.groupby([by, "label"]).size().unstack(fill_value=0)
        return {str(k): {"n": int(row.sum()), **{lab: int(row[lab]) for lab in counts.columns},
                         **{f"{lab}_share": round(float(row[lab] / row.sum()), 3) for lab in counts.columns}}
                for k, row in counts.iterrows()}
    return {"rows": len(df), "by_language": table("lang"), "by_split": table("split"),
            "by_brand": table("brand"),
            "by_language_and_split": {f"{l}/{s}": int(n) for (l, s), n in df.groupby(["lang", "split"]).size().items()}}
