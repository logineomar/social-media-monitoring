"""Where and when the audience talks about each airline, and what to do about it.

All functions take the DataFrame from data.load_mentions. The data covers three airlines
(Emirates, Qatar Airways, Etihad), one row per mention per brand, so every table has a
`brand` column (or index level) and every function accepts `brand=` to look at one airline.

**Audience** = YouTube comments and replies, minus those written by the video's own channel
(`is_creator`). News timestamps are when an outlet published, video timestamps are when a
creator uploaded, and app reviews are a separate channel with their own scale (stars,
"helpful" votes), so none of them counts as audience activity here.

`low_content` comments ("wow", "nice video", prayers) are kept for counts and timing (they
are real activity) and left out of topic and opinion analysis (`include_low_content=False`).

Two biases in the data are corrected for, because both were found to change the conclusions:
* **Upload bursts.** Comments pour in during the first day or two after a video is
  posted, so their hours mostly echo the creator's upload time. Timing statistics
  can therefore skip each video's first `exclude_first_hours` hours.
* **Viral comments.** Likes are extremely skewed (one comment can hold 60% of a
  channel's likes), so a mean is misleading and a median is almost always 0 or 1.
  Engagement is compared with `popular_%`: the share of comments with at least
  POPULAR_LIKES likes.

Mention counts are capped samples (a fixed number of videos per search, comments per
video), NOT share of voice. Share of voice comes from brand_metrics.csv: see share_of_voice().
"""
from __future__ import annotations

import pandas as pd

WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
POPULAR_LIKES = 10
AUDIENCE_KINDS = ("comment", "reply")

# The airlines' own YouTube channels. Etihad's channel name differs from the brand name.
OFFICIAL_CHANNELS = {"Emirates": "Emirates", "Qatar Airways": "Qatar Airways", "Etihad": "Etihad Airways"}
# Home-market time zone, used to state peak hours in local time.
HOME_UTC_OFFSET = {"Emirates": 4, "Qatar Airways": 3, "Etihad": 4}
HOME_CITY = {"Emirates": "Dubai", "Qatar Airways": "Doha", "Etihad": "Abu Dhabi"}
SOV_METRICS = ("top_videos_views_relevant", "ratings_count")


# ---------------------------------------------------------------- helpers

def for_brand(df: pd.DataFrame, brand: str | None) -> pd.DataFrame:
    """Rows of one brand, or all rows when brand is None."""
    return df if brand is None else df[df["brand"] == brand]


def _keys(df: pd.DataFrame, *cols: str) -> list[str]:
    """Group-by keys with `brand` first, when the frame has a brand column."""
    return (["brand"] if "brand" in df.columns else []) + list(cols)


def _popular(likes: pd.Series) -> float:
    return round(100 * float((likes >= POPULAR_LIKES).mean()), 1) if len(likes) else 0.0


def official_channel(brand: str) -> str:
    return OFFICIAL_CHANNELS.get(brand, brand)


def is_official(df: pd.DataFrame) -> pd.Series:
    """True for rows on the row's own airline's official YouTube channel."""
    own = df["brand"].map(lambda b: official_channel(b).casefold())
    return df["source"].eq("youtube") & df["channel"].fillna("").str.casefold().eq(own)


def audience_comments(df: pd.DataFrame, brand: str | None = None, include_low_content: bool = True,
                      exclude_first_hours: int = 0) -> pd.DataFrame:
    """Audience comments and replies: no creator comments, optionally no low-content ones,
    and optionally without those written in the first hours after their video's upload."""
    d = for_brand(df, brand)
    c = d[d["kind"].isin(AUDIENCE_KINDS)]
    if "is_creator" in c:
        c = c[~c["is_creator"].astype(bool)]
    if not include_low_content and "low_content" in c:
        c = c[~c["low_content"].astype(bool)]
    if exclude_first_hours and "video_id" in c:
        # A video can be in the data under two brands: keep one upload time per video id.
        videos = df[df["kind"] == "video"].drop_duplicates("id")
        uploads = videos.set_index("id")["created_at"]
        age_h = (c["created_at"] - c["video_id"].map(uploads)).dt.total_seconds() / 3600
        c = c[~(age_h < exclude_first_hours)]  # comments whose video upload time is unknown are kept
    return c


def topic_input(df: pd.DataFrame) -> pd.DataFrame:
    """Rows for topics, keywords and NER: every brand and source, without creator comments
    and without low-content comments. `brand` stays a column so topics can be compared."""
    keep = ~df["is_creator"].astype(bool) & ~df["low_content"].astype(bool)
    return df[keep].reset_index(drop=True)


# ---------------------------------------------------------------- tables (brand column / level)

def by_source(df: pd.DataFrame, brand: str | None = None) -> pd.DataFrame:
    """Mentions per brand, source and source type; share_% is within the brand."""
    d = for_brand(df, brand)
    g = d.groupby(_keys(d, "source", "source_type")).agg(mentions=("id", "size"),
                                                         engagement=("engagement", "sum")).reset_index()
    total = g.groupby(_keys(g))["mentions"].transform("sum") if "brand" in g else g["mentions"].sum()
    g["share_%"] = (100 * g["mentions"] / total).round(1)
    return g.sort_values(_keys(g) + ["mentions"], ascending=[True] * len(_keys(g)) + [False])


def by_channel(df: pd.DataFrame, brand: str | None = None, top: int | None = 15) -> pd.DataFrame:
    """Channels (YouTube channels, news outlets, app stores) per brand, ranked by mentions.

    `audience_comments` counts comments + replies not written by the creator. Comments were
    collected up to a fixed number per video, so this shows where talk happens more than how
    large each audience is. `popular_%` (share of audience comments with 10+ likes) compares
    engagement fairly. `official` marks the airline's own YouTube channel.
    """
    d = for_brand(df, brand)
    keys = _keys(d, "channel", "source")
    g = d.groupby(keys).agg(
        mentions=("id", "size"),
        videos=("video_id", "nunique"),
        ar_share=("lang", lambda s: round(100 * (s == "ar").mean(), 1)),
    )
    a = audience_comments(d).groupby(keys)["engagement"].agg(
        audience_comments="size", total_likes="sum", popular_pct=_popular)
    g = g.join(a).fillna({"audience_comments": 0, "total_likes": 0, "popular_pct": 0.0}).reset_index()
    g = g.rename(columns={"popular_pct": "popular_%"})
    g[["audience_comments", "total_likes"]] = g[["audience_comments", "total_likes"]].astype(int)
    g["official"] = is_official(g) if "brand" in g else False
    g = g.sort_values(_keys(g) + ["mentions", "total_likes"],
                      ascending=[True] * len(_keys(g)) + [False, False])
    if top:
        g = g.groupby(_keys(g), sort=False).head(top) if "brand" in g else g.head(top)
    return g.reset_index(drop=True)


def by_video(df: pd.DataFrame, brand: str | None = None, top: int = 10) -> pd.DataFrame:
    """Per brand, the videos whose comment sections hold the most audience talk."""
    c = audience_comments(df, brand).dropna(subset=["video_id"])
    keys = _keys(c, "video_id", "channel", "title")
    g = c.groupby(keys).agg(audience_comments=("id", "size"), total_likes=("engagement", "sum"),
                            top_comment_likes=("engagement", "max")).reset_index()
    g = g.sort_values(_keys(g) + ["audience_comments", "total_likes"],
                      ascending=[True] * len(_keys(g)) + [False, False])
    return (g.groupby(_keys(g), sort=False).head(top) if "brand" in g else g.head(top)).reset_index(drop=True)


def by_language(df: pd.DataFrame, brand: str | None = None) -> pd.DataFrame:
    """Mentions per brand and language, one column per source type."""
    d = for_brand(df, brand)
    g = d.groupby(_keys(d, "lang", "source_type")).size().unstack(fill_value=0)
    g["total"] = g.sum(axis=1)
    return g.reset_index().sort_values(_keys(d) + ["total"], ascending=[True] * len(_keys(d)) + [False])


def by_hour(df: pd.DataFrame, exclude_first_hours: int = 0, brand: str | None = None) -> pd.Series:
    """Audience comments + replies per hour of the day (UTC), all 24 hours present.
    One brand (or all brands pooled); analyze.py builds the per-brand table."""
    c = audience_comments(df, brand, exclude_first_hours=exclude_first_hours)
    return c["hour"].value_counts().reindex(range(24), fill_value=0).rename("comments").rename_axis("hour")


def by_weekday(df: pd.DataFrame, exclude_first_hours: int = 0, brand: str | None = None) -> pd.Series:
    c = audience_comments(df, brand, exclude_first_hours=exclude_first_hours)
    return c["weekday"].value_counts().reindex(WEEKDAYS, fill_value=0).rename("comments").rename_axis("weekday")


def weekday_hour_matrix(df: pd.DataFrame, exclude_first_hours: int = 0, brand: str | None = None) -> pd.DataFrame:
    c = audience_comments(df, brand, exclude_first_hours=exclude_first_hours)
    m = pd.crosstab(c["weekday"], c["hour"])
    return m.reindex(index=WEEKDAYS, columns=range(24), fill_value=0).rename_axis(index="weekday", columns="hour")


def per_brand(fn, df: pd.DataFrame, brands: list[str], **kw) -> pd.DataFrame:
    """Stack a one-brand table (by_hour, by_weekday, weekday_hour_matrix) for every brand,
    with `brand` as the first column."""
    parts = {b: fn(df, brand=b, **kw) for b in brands}
    out = pd.concat({b: (p.to_frame() if isinstance(p, pd.Series) else p) for b, p in parts.items()},
                    names=["brand"])
    return out.reset_index()


def by_month(df: pd.DataFrame, brand: str | None = None) -> pd.DataFrame:
    """Mentions per brand, month and source type (when each airline was discussed most)."""
    d = for_brand(df, brand)
    return d.groupby(_keys(d, "month", "source_type")).size().unstack(fill_value=0).sort_index()


def engagement_by(df: pd.DataFrame, col: str, min_count: int = 10, brand: str | None = None,
                  include_low_content: bool = True) -> pd.DataFrame:
    """Engagement of audience comments grouped by brand and any column (topic, language...).

    Sorted by `popular_%` within each brand, which one viral comment cannot distort;
    `max_likes` shows when the mean is driven by a single comment.
    """
    c = audience_comments(df, brand, include_low_content=include_low_content)
    g = c.groupby(_keys(c, col))["engagement"].agg(comments="size", popular_pct=_popular, median_likes="median",
                                                    mean_likes="mean", max_likes="max")
    g = g.rename(columns={"popular_pct": "popular_%"})
    g["mean_likes"] = g["mean_likes"].round(1)
    g = g[g["comments"] >= min_count].reset_index()
    g = g.sort_values(_keys(g) + ["popular_%", "comments"], ascending=[True] * len(_keys(g)) + [False, False])
    return g.set_index(_keys(g, col))


# What `engagement` counts for each kind of mention (part 1's data dictionary).
ENGAGEMENT_UNIT = {"video": "likes", "comment": "likes", "reply": "likes", "review": "helpful votes",
                   "article": "none (news has no engagement)"}
CONTENT_TYPE_COLUMNS = ["scope", "brand", "kind", "unit", "rows", "popular_%", "median", "mean", "max"]


def engagement_by_content_type(df: pd.DataFrame, brands: list[str]) -> pd.DataFrame:
    """Engagement by content type (`kind`) per airline, in two scopes:

    * "audience comments": `engagement_by(df, "kind")` per brand, i.e. comments vs replies
      written by the audience (creator comments left out), the same base as the other
      engagement tables;
    * "all mentions": every kind (video, comment, reply, review, article) from all rows.

    The units differ (likes, "helpful" votes, none for news), so compare a kind across
    airlines, not kinds with each other. `popular_%` (share with POPULAR_LIKES+) is only
    given for comments, replies and reviews.
    """
    parts = []
    for b in brands:
        e = engagement_by(df, "kind", min_count=1, brand=b).reset_index()
        if not e.empty:
            parts.append(pd.DataFrame({
                "scope": "audience comments", "brand": b, "kind": e["kind"],
                "unit": e["kind"].map(ENGAGEMENT_UNIT), "rows": e["comments"], "popular_%": e["popular_%"],
                "median": e["median_likes"], "mean": e["mean_likes"], "max": e["max_likes"]}))
        d = for_brand(df, b)
        for kind, g in d.groupby("kind"):
            likes = g["engagement"]
            parts.append(pd.DataFrame([{
                "scope": "all mentions", "brand": b, "kind": kind, "unit": ENGAGEMENT_UNIT.get(kind, ""),
                "rows": len(g),
                "popular_%": _popular(likes) if kind in ("comment", "reply", "review") else float("nan"),
                "median": float(likes.median()), "mean": round(float(likes.mean()), 1),
                "max": int(likes.max())}]))
    if not parts:
        return pd.DataFrame(columns=CONTENT_TYPE_COLUMNS)
    out = pd.concat(parts, ignore_index=True)[CONTENT_TYPE_COLUMNS]
    out["rows"] = out["rows"].astype(int)
    return out


def peak_window(counts: pd.Series, width: int = 3) -> tuple[int, int, float]:
    """The `width`-hour window (wrapping past midnight) with the most activity.

    Returns (start_hour, end_hour_exclusive, share_of_all_activity_%).
    """
    vals = counts.reindex(range(24), fill_value=0).tolist()
    total = sum(vals) or 1
    sums = [sum(vals[(h + i) % 24] for i in range(width)) for h in range(24)]
    start = max(range(24), key=lambda h: sums[h])
    return start, (start + width) % 24, round(100 * sums[start] / total, 1)


def brand_overview(df: pd.DataFrame, brands: list[str], exclude_first_hours: int = 0) -> pd.DataFrame:
    """One row per brand: how much data there is and the headline audience numbers."""
    rows = []
    for b in brands:
        d = for_brand(df, b)
        aud_all = audience_comments(d)
        aud_op = audience_comments(d, include_low_content=False)
        yt = aud_all[aud_all["source"] == "youtube"]
        start, end, share = peak_window(by_hour(d, exclude_first_hours))
        off = HOME_UTC_OFFSET.get(b, 0)
        wd = by_weekday(d, exclude_first_hours)
        rows.append({
            "brand": b,
            "mentions": len(d),
            "audience_comments_replies": len(aud_all),
            "replies": int((aud_all["kind"] == "reply").sum()),
            "creator_rows_left_out": int((d["kind"].isin(AUDIENCE_KINDS) & d["is_creator"]).sum()),
            "low_content": int(aud_all["low_content"].sum()),
            "low_content_%": round(100 * float(aud_all["low_content"].mean()), 1) if len(aud_all) else 0.0,
            "audience_with_opinion": len(aud_op),
            "reviews": int((d["source_type"] == "review").sum()),
            "news": int((d["source_type"] == "news").sum()),
            "official_channel_%": round(100 * float(is_official(yt).mean()), 1) if len(yt) else 0.0,
            "arabic_audience_%": round(100 * float((aud_all["lang"] == "ar").mean()), 1) if len(aud_all) else 0.0,
            "peak_utc": f"{start:02d}-{end:02d}",
            "peak_local": f"{(start + off) % 24:02d}-{(end + off) % 24:02d} (UTC+{off})",
            "busiest_day": wd.idxmax() if wd.sum() else "",
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- share of voice

def share_of_voice(bm: pd.DataFrame, metrics: tuple[str, ...] = SOV_METRICS) -> pd.DataFrame:
    """Share of voice per brand from brand_metrics.csv (uncapped volume numbers).

    For each metric: the latest date on which every brand has a value; on that date, the
    latest collection run per (brand, source, detail), because the collector can run several
    times a day and each run adds a row; then the sum per brand and its share of the total.
    Shares sum to 1 per metric.
    """
    d = bm[bm["metric"].isin(metrics)].copy()
    d["value"] = pd.to_numeric(d["value"], errors="coerce")
    d = d.dropna(subset=["value"])
    d["detail"] = d["detail"].fillna("")
    rows = []
    for metric, m in d.groupby("metric"):
        n_brands = m["brand"].nunique()
        complete = m.groupby("date")["brand"].nunique()
        date = complete[complete == n_brands].index.max()
        day = m[m["date"] == date].sort_values("collected_at")
        last = day.groupby(["brand", "source", "detail"], as_index=False).last()
        per_brand = last.groupby("brand")["value"].sum()
        for brand, value in per_brand.items():
            rows.append({"metric": metric, "date": date, "brand": brand, "value": value,
                         "share": value / per_brand.sum()})
    out = pd.DataFrame(rows, columns=["metric", "date", "brand", "value", "share"])
    return out.sort_values(["metric", "share"], ascending=[True, False]).reset_index(drop=True)


# ---------------------------------------------------------------- recommendations

def recommendations(df: pd.DataFrame, brand: str, topic_engagement: pd.DataFrame | None = None,
                    utc_offset: int | None = None, exclude_first_hours: int = 0) -> list[str]:
    """Plain-language advice for one airline on where and when to post content and ads.

    `utc_offset` states the peak hours in local time (default: the airline's home market).
    """
    d = for_brand(df, brand)
    recs: list[str] = []
    comments = audience_comments(d)
    if comments.empty:
        return [f"No audience comments for {brand}, so no timing or placement advice can be given."]
    off = HOME_UTC_OFFSET.get(brand, 0) if utc_offset is None else utc_offset
    city = HOME_CITY.get(brand, "local time") if utc_offset is None else f"UTC+{off}"

    ch = by_channel(d, top=None)
    ch = ch[(ch["source"] == "youtube") & (ch["audience_comments"] >= 20)]
    if not ch.empty:
        independent = ch[~ch["official"]]
        top = independent.sort_values("audience_comments", ascending=False).head(3)
        if len(top):
            names = ", ".join(f"**{r.channel}**" for r in top.itertuples())
            recs.append(f"The audience discusses {brand} mostly under independent YouTube creators' videos, "
                        f"e.g. {names}. Sponsor or partner with such creators and target in-stream ads at "
                        "their videos. (Comment counts per channel are capped by the collection, so they show "
                        "where talk happens, not exactly how large each audience is.)")
        engaged = ch.sort_values("popular_%", ascending=False).iloc[0]
        recs.append(f"The most engaged {brand} audience is on **{engaged.channel}**: {engaged['popular_%']:g}% "
                    f"of its audience comments get {POPULAR_LIKES}+ likes. A good place to reply to comments "
                    "and seed discussion.")

    yt = comments[comments["source"] == "youtube"]
    if len(yt):
        share = 100 * float(is_official(yt).mean())
        recs.append(f"{share:.0f}% of {brand}'s YouTube audience comments are on its own channel "
                    f"(**{official_channel(brand)}**) and {100 - share:.0f}% on other creators' videos, so "
                    "monitoring only the official channel would miss most of the conversation.")

    start, end, share = peak_window(by_hour(d, exclude_first_hours))
    basis = (f" (measured on comments written more than {exclude_first_hours} hours after their video was "
             "posted, so upload times don't distort it)") if exclude_first_hours else ""
    recs.append(f"{brand}'s audience comments peak between **{start:02d}:00 and {end:02d}:00 UTC** "
                f"({(start + off) % 24:02d}:00-{(end + off) % 24:02d}:00 {city} time), {share}% of comments "
                f"in 3 hours{basis}. Schedule posts and ad bursts to go live just before this window.")
    wd = by_weekday(d, exclude_first_hours)
    spread = wd.max() / max(wd.min(), 1)
    if spread < 1.3:
        top2 = wd.sort_values(ascending=False).index[:2]
        recs.append(f"Activity is spread fairly evenly over the week (busiest day only {100 * (spread - 1):.0f}% "
                    f"above the quietest); {top2[0]} and {top2[1]} are slightly busier.")
    else:
        recs.append(f"The busiest day is **{wd.idxmax()}** ({wd.max()} comments), {100 * (spread - 1):.0f}% "
                    f"above the quietest, {wd.idxmin()}.")

    news = d[d["source_type"] == "news"]
    ar_news = 100 * float((news["lang"] == "ar").mean()) if len(news) else 0.0
    ar_comments = 100 * float((comments["lang"] == "ar").mean())
    recs.append(f"For {brand}, {ar_news:.0f}% of news and {ar_comments:.0f}% of audience comments are in "
                "Arabic. Use Arabic for regional press and Gulf-targeted ads; where the Arabic share of "
                "comments is low, the Arabic-speaking audience is under-represented in the YouTube data.")

    if topic_engagement is not None and not topic_engagement.empty:
        te = topic_engagement
        if "brand" in te.index.names:
            te = te.xs(brand, level="brand") if brand in te.index.get_level_values("brand") else te.iloc[0:0]
        if not te.empty:
            best = te.iloc[0]
            recs.append(f"Comments about **{best.name}** are the most likely to be popular for {brand} "
                        f"({best['popular_%']:g}% get {POPULAR_LIKES}+ likes). Make more content on this theme.")
    return recs


def cross_brand_summary(overview: pd.DataFrame, sov: pd.DataFrame | None = None) -> list[str]:
    """A few sentences comparing the airlines."""
    lines: list[str] = []
    if sov is not None and not sov.empty:
        names = {"top_videos_views_relevant": "YouTube views of relevant search results",
                 "ratings_count": "app ratings"}
        for metric, m in sov.groupby("metric"):
            parts = ", ".join(f"{r.brand} {100 * r.share:.0f}%" for r in m.itertuples())
            lines.append(f"Share of voice by {names.get(metric, metric)} ({m['date'].iloc[0]}): {parts}.")
    if not overview.empty:
        o = overview.set_index("brand")
        lines.append("Official channels carry " + ", ".join(
            f"{b} {o.loc[b, 'official_channel_%']:g}%" for b in o.index) +
            " of each airline's YouTube audience comments; the rest is on independent creators.")
        lines.append("Peak comment hours in each home market: " + ", ".join(
            f"{b} {o.loc[b, 'peak_local']}" for b in o.index) + ".")
        lines.append("Share of audience comments in Arabic: " + ", ".join(
            f"{b} {o.loc[b, 'arabic_audience_%']:g}%" for b in o.index) +
            f". Low-content comments: " + ", ".join(f"{b} {o.loc[b, 'low_content_%']:g}%" for b in o.index) + ".")
        lines.append("Mention counts are capped samples; compare the airlines' reach with share of voice, "
                     "not with the number of rows.")
    return lines
