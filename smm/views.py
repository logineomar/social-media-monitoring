"""YouTube views of each search's results, counting only videos about the brand.

collect.py records `top_videos_views`: the summed views of the ~15 videos one search returned. YouTube
search matches loosely, so an Etihad search can return an Emirates video (e.g. "تجربة طيران الاتحاد"
returned an Emirates first-class video with 1.2 million views), and that video's views were counted
for Etihad. `top_videos_views_relevant` is the same sum without the videos the relevance filter
rejected for that brand. The old metric is kept unchanged, so its time series continues.

Computed by preprocess.py from data/raw/ (every search of every run, including runs before the
old metric existed) and written into data/processed/brand_metrics.csv, replacing earlier rows of
this metric so a rerun never duplicates them. collected_at = when the search ran.
"""
from __future__ import annotations

import csv
from pathlib import Path

import pandas as pd

METRIC = "top_videos_views_relevant"


def relevant_views(raw: list[dict], rejected: list[dict]) -> list[dict]:
    """One row per search (brand, keyword, time of the search) with the summed views of its
    results that were NOT rejected as "not about the brand" for that brand. Videos removed for
    other reasons (language, length, duplicates) still count: they are about the brand."""
    not_about = {(r.get("brand"), r.get("id")) for r in rejected if r.get("kind") == "video"}
    sums: dict[tuple, int] = {}
    for r in raw:
        if r.get("source") != "youtube" or r.get("kind") != "video":
            continue
        key = (r.get("brand"), r.get("keyword"), r.get("collected_at"))
        views = int((r.get("extra") or {}).get("view_count") or 0)
        sums[key] = sums.get(key, 0) + (0 if (r.get("brand"), r.get("id")) in not_about else views)
    return [{"date": ca[:10], "collected_at": ca, "brand": brand, "source": "youtube", "metric": METRIC,
             "detail": kw, "value": value} for (brand, kw, ca), value in sorted(sums.items(), key=str)]


def write_metric(rows: list[dict], path: str | Path) -> int:
    """Replace this metric's rows in brand_metrics.csv (other metrics are left untouched)."""
    path = Path(path)
    if path.exists():
        old = pd.read_csv(path, encoding="utf-8-sig", keep_default_na=False, dtype=str)
        columns = list(old.columns)
        old = old[old["metric"] != METRIC]
    else:
        columns = ["date", "collected_at", "brand", "source", "metric", "detail", "value"]
        old = pd.DataFrame(columns=columns)
    out = pd.concat([old, pd.DataFrame(rows, columns=columns).astype(str)], ignore_index=True)
    out.to_csv(path, index=False, encoding="utf-8-sig", quoting=csv.QUOTE_MINIMAL)
    return len(rows)
