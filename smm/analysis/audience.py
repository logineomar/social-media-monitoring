"""Where and when the audience talks about the brand, and what to do about it.

All functions take the DataFrame from data.load_mentions. Audience activity
(hours, weekdays, engagement) is measured on YouTube **comments** only: those are
written by the audience, while news timestamps are when an outlet published and
video timestamps are when a creator uploaded.

Two biases in the data are corrected for, because both were found to change the
conclusions:
* **Upload bursts.** Comments pour in during the first day or two after a video is
  posted, so their hours mostly echo the creator's upload time. Timing statistics
  can therefore skip each video's first `exclude_first_hours` hours.
* **Viral comments.** Likes are extremely skewed (one comment can hold 60% of a
  channel's likes), so a mean is misleading and a median is almost always 0 or 1.
  Engagement is compared with `popular_%`: the share of comments with at least
  POPULAR_LIKES likes.
"""
from __future__ import annotations

import pandas as pd

WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
POPULAR_LIKES = 10


def audience_comments(df: pd.DataFrame, exclude_first_hours: int = 0) -> pd.DataFrame:
    """Audience comments; optionally without those written in the first hours after their video's upload."""
    c = df[df["kind"] == "comment"]
    if exclude_first_hours and "video_id" in df:
        uploads = df[df["kind"] == "video"].set_index("id")["created_at"]
        age_h = (c["created_at"] - c["video_id"].map(uploads)).dt.total_seconds() / 3600
        c = c[~(age_h < exclude_first_hours)]  # comments whose video upload time is unknown are kept
    return c


def _popular(likes: pd.Series) -> float:
    return round(100 * float((likes >= POPULAR_LIKES).mean()), 1) if len(likes) else 0.0


def by_source(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby(["source", "kind"]).agg(mentions=("id", "size"), engagement=("engagement", "sum"))
    g["share_%"] = (100 * g["mentions"] / len(df)).round(1)
    return g.reset_index().sort_values("mentions", ascending=False)


def by_channel(df: pd.DataFrame, top: int | None = 15) -> pd.DataFrame:
    """Channels (YouTube channels, news outlets) ranked by how many mentions they hold.

    Note: comments were collected up to a fixed number per video, so `comments`
    reflects how many of a channel's videos were sampled more than its audience size.
    `popular_%` (share of comments with 10+ likes) compares engagement fairly.
    """
    g = df.groupby(["channel", "source"]).agg(
        mentions=("id", "size"),
        comments=("kind", lambda k: int((k == "comment").sum())),
        videos=("video_id", "nunique"),
        total_likes=("engagement", "sum"),
        ar_share=("lang", lambda s: round(100 * (s == "ar").mean(), 1)),
    ).reset_index()
    pop = df[df["kind"] == "comment"].groupby("channel")["engagement"].agg(_popular)
    g["popular_%"] = g["channel"].map(pop).fillna(0.0)
    g = g.sort_values(["mentions", "total_likes"], ascending=False)
    return g.head(top) if top else g


def by_video(df: pd.DataFrame, top: int = 10) -> pd.DataFrame:
    """The videos whose comment sections hold the most brand talk."""
    c = audience_comments(df).dropna(subset=["video_id"])
    g = c.groupby(["video_id", "channel", "title"]).agg(
        comments=("id", "size"), total_likes=("engagement", "sum"), top_comment_likes=("engagement", "max"),
    ).reset_index()
    return g.sort_values(["comments", "total_likes"], ascending=False).head(top)


def by_language(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby(["lang", "source"]).size().unstack(fill_value=0)
    g["total"] = g.sum(axis=1)
    return g.sort_values("total", ascending=False)


def by_hour(df: pd.DataFrame, exclude_first_hours: int = 0) -> pd.Series:
    """Audience comments per hour of the day (UTC), all 24 hours present."""
    c = audience_comments(df, exclude_first_hours)
    return c["hour"].value_counts().reindex(range(24), fill_value=0).rename("comments")


def by_weekday(df: pd.DataFrame, exclude_first_hours: int = 0) -> pd.Series:
    c = audience_comments(df, exclude_first_hours)
    return c["weekday"].value_counts().reindex(WEEKDAYS, fill_value=0).rename("comments")


def weekday_hour_matrix(df: pd.DataFrame, exclude_first_hours: int = 0) -> pd.DataFrame:
    c = audience_comments(df, exclude_first_hours)
    m = pd.crosstab(c["weekday"], c["hour"])
    return m.reindex(index=WEEKDAYS, columns=range(24), fill_value=0)


def by_month(df: pd.DataFrame) -> pd.DataFrame:
    """Mentions per month and kind (shows when the brand was discussed most)."""
    return df.groupby(["month", "kind"]).size().unstack(fill_value=0).sort_index()


def engagement_by(df: pd.DataFrame, col: str, min_count: int = 10) -> pd.DataFrame:
    """Engagement of audience comments grouped by any column (topic, language...).

    Sorted by `popular_%`, which one viral comment cannot distort; `max_likes`
    shows when the mean is driven by a single comment.
    """
    c = audience_comments(df)
    g = c.groupby(col)["engagement"].agg(comments="size", popular_pct=_popular, median_likes="median",
                                         mean_likes="mean", max_likes="max")
    g = g.rename(columns={"popular_pct": "popular_%"})
    g["mean_likes"] = g["mean_likes"].round(1)
    return g[g["comments"] >= min_count].sort_values(["popular_%", "comments"], ascending=False)


def peak_window(counts: pd.Series, width: int = 3) -> tuple[int, int, float]:
    """The `width`-hour window (wrapping past midnight) with the most activity.

    Returns (start_hour, end_hour_exclusive, share_of_all_activity_%).
    """
    vals = counts.reindex(range(24), fill_value=0).tolist()
    total = sum(vals) or 1
    sums = [sum(vals[(h + i) % 24] for i in range(width)) for h in range(24)]
    start = max(range(24), key=lambda h: sums[h])
    return start, (start + width) % 24, round(100 * sums[start] / total, 1)


def recommendations(df: pd.DataFrame, topic_engagement: pd.DataFrame | None = None,
                    utc_offset: int = 4, exclude_first_hours: int = 0) -> list[str]:
    """Turn the statistics into plain-language advice on where and when to post content and ads.

    `utc_offset` converts the peak hours to a local time zone for readability
    (default UTC+4, Dubai, the brand's home market).
    """
    recs: list[str] = []
    comments = audience_comments(df)
    if comments.empty:
        return ["No audience comments in the data, so no timing or placement advice can be given."]

    ch = by_channel(df, top=None)
    ch = ch[ch["comments"] >= 20]
    if not ch.empty:
        independent = ch[ch["channel"].str.casefold() != str(df["brand"].iloc[0]).casefold()]
        top = independent.sort_values("comments", ascending=False).head(3)
        names = ", ".join(f"**{r.channel}**" for r in top.itertuples())
        recs.append(f"The audience discusses the brand mostly under independent YouTube creators' flight reviews, "
                    f"e.g. {names}. Sponsor or partner with such creators and target in-stream ads at their "
                    "review videos. (Comment counts per channel are capped by the collection, so they show where "
                    "talk happens, not exactly how large each audience is.)")
        engaged = ch.sort_values("popular_%", ascending=False).iloc[0]
        recs.append(f"The most engaged audience is on **{engaged.channel}**: {engaged['popular_%']:g}% of its "
                    f"comments get {POPULAR_LIKES}+ likes. A good place to reply to comments and seed discussion.")

    official = comments[comments["channel"].str.casefold() == str(df["brand"].iloc[0]).casefold()]
    if len(official):
        share = 100 * len(official) / len(comments)
        recs.append(f"{share:.0f}% of audience comments are on the brand's own channel and {100 - share:.0f}% on "
                    "independent creators' videos, so monitoring only the official channel would miss most of the "
                    "conversation.")

    hours = by_hour(df, exclude_first_hours)
    start, end, share = peak_window(hours)
    loc = lambda h: (h + utc_offset) % 24  # noqa: E731
    basis = (f" (measured on comments written more than {exclude_first_hours} hours after their video was posted, "
             "so upload times don't distort it)") if exclude_first_hours else ""
    recs.append(f"Audience comments peak between **{start:02d}:00 and {end:02d}:00 UTC** "
                f"({loc(start):02d}:00-{loc(end):02d}:00 UTC+{utc_offset}), {share}% of comments in 3 hours{basis}. "
                "Schedule posts and ad bursts to go live just before this window.")
    wd = by_weekday(df, exclude_first_hours)
    spread = wd.max() / max(wd.min(), 1)
    if spread < 1.3:
        top2 = wd.sort_values(ascending=False).index[:2]
        recs.append(f"Activity is spread fairly evenly over the week (busiest day only {100 * (spread - 1):.0f}% "
                    f"above the quietest); {top2[0]} and {top2[1]} are slightly busier.")
    else:
        recs.append(f"The busiest day is **{wd.idxmax()}** ({wd.max()} comments), {100 * (spread - 1):.0f}% above "
                    f"the quietest, {wd.idxmin()}.")

    lang = df["lang"].value_counts(normalize=True)
    news = df[df["source"] != "youtube"]
    ar_news = 100 * (news["lang"] == "ar").mean() if len(news) else 0
    ar_comments = 100 * (comments["lang"] == "ar").mean()
    recs.append(f"{100 * lang.get('ar', 0):.0f}% of mentions are in Arabic: {ar_news:.0f}% of news but only "
                f"{ar_comments:.0f}% of audience comments. Use Arabic for regional press and Gulf-targeted ads; "
                "the Arabic-speaking audience is under-represented in the YouTube data collected so far.")

    if topic_engagement is not None and not topic_engagement.empty:
        best = topic_engagement.iloc[0]
        recs.append(f"Comments about **{best.name}** are the most likely to be popular "
                    f"({best['popular_%']:g}% get {POPULAR_LIKES}+ likes). Make more content on this theme.")
    return recs
