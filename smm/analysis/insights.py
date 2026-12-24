"""Audience personas and app-store timing, from data/processed/mentions_analysis.csv (pandas only).

Feeds reports/analysis/audience_insights.md (written by hand from these tables and the other
committed tables). Rows are the topic input: creator comments and low-content comments are
already removed. **Audience** here = YouTube comments and replies plus app reviews (kinds
comment, reply, review); news articles and video descriptions are not audience.

* persona_table: each persona is a filter on source, topic and language (config.json
  analysis.personas). The personas may overlap (an Arabic comment on a cabin topic counts for
  both); a final "none of the above" row shows what no persona covers.
* store_timing: peak hours and weekdays of app reviews, in each airline's home time zone.
  YouTube timing is NOT computed here: mentions_analysis.csv has no video id, so the 48 h
  upload-burst skip cannot be applied; use brand_overview.csv / comments_by_hour_utc.csv.
"""
from __future__ import annotations

import pandas as pd

from smm.analysis import audience as aud

AUDIENCE_KINDS = ("comment", "reply", "review")
STORE_SOURCES = ("google_play", "app_store")
PLATFORMS = ("youtube", "google_play", "app_store")
REST = "none of the above"


def audience_rows(df: pd.DataFrame) -> pd.DataFrame:
    return df[df["kind"].isin(AUDIENCE_KINDS)]


def persona_mask(df: pd.DataFrame, rule: dict) -> pd.Series:
    """True for rows matching every filter the rule gives (sources, topics, lang)."""
    m = pd.Series(True, index=df.index)
    if rule.get("sources"):
        m &= df["source"].isin(rule["sources"])
    if rule.get("topics"):
        m &= df["topic"].isin(rule["topics"])
    if rule.get("lang"):
        m &= df["lang"].eq(rule["lang"])
    return m


def _top(s: pd.Series, n: int) -> str:
    """'a 40.1%; b 20.0%' for the n most common values (share of the group)."""
    vc = s.value_counts(normalize=True).head(n)
    return "; ".join(f"{k} {100 * v:.1f}%" for k, v in vc.items())


def _top_counts(s: pd.Series, n: int) -> str:
    return "; ".join(f"{k} ({v})" for k, v in s.value_counts().head(n).items())


def persona_table(df: pd.DataFrame, personas: dict, top: int = 3) -> pd.DataFrame:
    """One row per brand x persona: size, share of the brand's audience rows, platform and
    language mix, top topics and top channels. Keys starting with '_' are notes, not personas."""
    a = audience_rows(df)
    rules = {k: v for k, v in personas.items() if not k.startswith("_")}
    rows = []
    for brand, g in a.groupby("brand", sort=False):
        covered = pd.Series(False, index=g.index)
        for name, rule in list(rules.items()) + [(REST, None)]:
            if rule is None:
                m = ~covered
            else:
                m = persona_mask(g, rule)
                covered |= m
            p = g[m]
            row = {"brand": brand, "persona": name, "rows": len(p), "audience_rows": len(g),
                   "share_of_audience_%": round(100 * len(p) / len(g), 1) if len(g) else 0.0}
            for src in PLATFORMS:
                row[f"{src}_%"] = round(100 * float(p["source"].eq(src).mean()), 1) if len(p) else 0.0
            row["arabic_%"] = round(100 * float(p["lang"].eq("ar").mean()), 1) if len(p) else 0.0
            row["top_topics"] = _top(p["topic_label"], top)
            row["top_channels"] = _top_counts(p["channel"], top)
            rows.append(row)
    return pd.DataFrame(rows)


def store_timing(df: pd.DataFrame, offsets: dict | None = None, sources=STORE_SOURCES) -> pd.DataFrame:
    """Peak 3-hour window and weekdays of app reviews per brand and store, in home-market time.

    `countries` gives each store's review share per country: the App Store sample is mostly
    US and UK, so its home-time peak is a Gulf-clock reading of a mostly Western audience."""
    offsets = aud.HOME_UTC_OFFSET if offsets is None else offsets
    a = audience_rows(df)
    a = a[a["source"].isin(sources)].copy()
    t = pd.to_datetime(a["created_at"], utc=True, format="mixed")
    local = t + pd.to_timedelta(a["brand"].map(offsets).fillna(0), unit="h")
    a["local_hour"], a["local_day"] = local.dt.hour, local.dt.day_name()
    rows = []
    for (brand, src), g in a.groupby(["brand", "source"], sort=False):
        start, end, share = aud.peak_window(g["local_hour"].value_counts())
        days = g["local_day"].value_counts().reindex(aud.WEEKDAYS, fill_value=0)
        country = g["channel"].str.extract(r"\((\w+)\)")[0].fillna("?")
        rows.append({
            "brand": brand, "source": src, "rows": len(g),
            "utc_offset": int(offsets.get(brand, 0)),
            "peak_local": f"{start:02d}-{end:02d}", "peak_%": share,
            "busiest_day": days.idxmax(), "quietest_day": days.idxmin(),
            "busiest_vs_quietest": round(days.max() / days.min(), 2) if days.min() else None,
            "countries": _top(country, 5),
        })
    return pd.DataFrame(rows).sort_values(["brand", "source"]).reset_index(drop=True)


SENTIMENTS = ("negative", "neutral", "positive")


def sentiment_by_topic(analysis: pd.DataFrame, sentiment: pd.DataFrame,
                       label_col: str = "final_sentiment") -> tuple[pd.DataFrame, dict]:
    """% negative / neutral / positive per airline and topic, from Part 3's sentiment labels joined
    on (brand, id). Returns (table, join counts). Rows without a label are left out of the shares
    and counted in `unmatched`."""
    s = sentiment[["brand", "id", label_col]].drop_duplicates(["brand", "id"])
    j = analysis.merge(s, on=["brand", "id"], how="left")
    matched = j[j[label_col].isin(SENTIMENTS)]
    counts = matched.groupby(["brand", "topic", "topic_label", label_col]).size().unstack(label_col, fill_value=0)
    counts = counts.reindex(columns=list(SENTIMENTS), fill_value=0)
    rows = counts.sum(axis=1)
    out = pd.concat([rows.rename("rows"), counts.div(rows, axis=0).mul(100).round(1).add_suffix("_%")], axis=1)
    out = out.reset_index().sort_values(["brand", "topic"]).reset_index(drop=True)
    return out, {"analysis_rows": int(len(analysis)), "matched": int(len(matched)),
                 "unmatched": int(len(analysis) - len(matched))}
