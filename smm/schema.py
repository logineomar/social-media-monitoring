"""The common record format every collector produces.

All sources (Reddit, YouTube, news) are converted to this one shape so the
rest of the pipeline - and the teammates doing topic and sentiment analysis -
never need to know where a mention came from.
"""
from __future__ import annotations

import re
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


_ISO_UTC = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\+00:00$")


def check_dates(records: list[dict]) -> dict:
    """Check the two dates of every record, per source:
    - created_at must be the original posting time, in ISO-8601 UTC ("...+00:00");
    - collected_at must be set separately, and a post cannot be published after we collected it.
    Returns {source: {"records": n, "created_at_empty": n, "created_at_not_utc": n,
    "collected_at_not_utc": n, "created_after_collected": n}}. All counts except "records"
    should be 0; preprocess.py saves this in reports/preprocessing_report.json.
    """
    out: dict[str, dict] = {}
    for r in records:
        c = out.setdefault(r.get("source") or "(none)", {
            "records": 0, "created_at_empty": 0, "created_at_not_utc": 0,
            "collected_at_not_utc": 0, "created_after_collected": 0})
        c["records"] += 1
        created, collected = r.get("created_at") or "", r.get("collected_at") or ""
        if not created:
            c["created_at_empty"] += 1
        elif not _ISO_UTC.match(created):
            c["created_at_not_utc"] += 1
        if not _ISO_UTC.match(collected):
            c["collected_at_not_utc"] += 1
        # Both strings have the same fixed format, so comparing them as text compares the times.
        elif _ISO_UTC.match(created) and created > collected:
            c["created_after_collected"] += 1
    return out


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
