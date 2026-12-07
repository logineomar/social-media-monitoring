"""The common record format every collector produces.

All sources (Reddit, YouTube, news) are converted to this one shape so the
rest of the pipeline - and the teammates doing topic and sentiment analysis -
never need to know where a mention came from.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def to_iso(value) -> str:
    """Convert a unix timestamp, datetime or struct_time to an ISO-8601 UTC string."""
    if value is None or value == "":
        return ""
    if isinstance(value, (int, float)):
        dt = datetime.fromtimestamp(value, tz=timezone.utc)
    elif isinstance(value, datetime):
        dt = value if value.tzinfo else value.replace(tzinfo=timezone.utc)
    elif hasattr(value, "tm_year"):  # time.struct_time from feedparser (already UTC)
        dt = datetime(*value[:6], tzinfo=timezone.utc)
    elif isinstance(value, str):
        try:
            dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            return value
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
    else:
        return str(value)
    return dt.astimezone(timezone.utc).replace(microsecond=0).isoformat()


@dataclass
class Mention:
    id: str                 # unique within a source, e.g. "reddit_post_abc123"
    source: str             # "reddit" | "youtube" | "news_rss" | "newsapi" | "app_store" | "google_play"
    kind: str               # "post" | "comment" | "reply" | "video" | "article" | "review"
    brand: str              # brand being monitored
    keyword: str            # search keyword that found this mention
    text: str               # raw text (not cleaned)
    title: str = ""
    author: str = ""
    channel: str = ""       # subreddit / YouTube channel / news outlet  -> "where" the audience is
    url: str = ""
    created_at: str = ""    # ISO-8601 UTC, when the mention was posted
    collected_at: str = field(default_factory=utc_now_iso)
    engagement: int = 0     # upvotes / likes, used for audience analysis (videos: likes; views in extra)
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)
