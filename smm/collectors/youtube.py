"""Collect brand mentions from YouTube (videos + comments) with the YouTube Data API v3.

Quota note: the free quota is 10,000 units/day. A search costs 100 units,
a page of comments costs 1 unit, and video statistics cost 1 unit per 50 videos.

Each comment thread also carries up to 5 of its replies (part=snippet,replies) at no
extra cost; they are stored as kind="reply". Comments and replies written by the
video's own channel get extra["is_creator"] = True so they can be left out of
audience opinion.
"""
from __future__ import annotations

import html
import logging
import re

import requests

from ..schema import Mention, to_iso

log = logging.getLogger(__name__)
API = "https://www.googleapis.com/youtube/v3"
_ARABIC = re.compile(r"[\u0600-\u06FF]")


def search_locale(keyword: str, arabic_locale: dict | None) -> dict:
    """Arabic keywords get relevanceLanguage/regionCode so search favours Arabic-speaking audiences."""
    return dict(arabic_locale or {}) if _ARABIC.search(keyword) else {}


def video_to_mention(item: dict, brand: str, keyword: str) -> Mention:
    sn = item["snippet"]
    vid = item["id"]["videoId"] if isinstance(item["id"], dict) else item["id"]
    # search results come HTML-escaped ("World&#39;s"), so unescape before storing
    title = html.unescape(sn.get("title", ""))
    description = html.unescape(sn.get("description", ""))
    return Mention(
        id=f"youtube_video_{vid}",
        source="youtube",
        kind="video",
        brand=brand,
        keyword=keyword,
        title=title,
        text=f"{title}\n{description}".strip(),
        author=sn.get("channelTitle", ""),
        channel=sn.get("channelTitle", ""),
        url=f"https://www.youtube.com/watch?v={vid}",
        created_at=to_iso(sn.get("publishedAt", "")),
        extra={"channel_id": sn.get("channelId", "")},
    )


def add_statistics(video: Mention, stats: dict) -> None:
    """Store a video's reach (views, likes, comment count) from videos.list?part=statistics.
    engagement = likes, the same meaning as for comments."""
    def n(key: str) -> int | None:
        return int(stats[key]) if stats.get(key) not in (None, "") else None
    views, likes, comments = n("viewCount"), n("likeCount"), n("commentCount")
    video.engagement = likes or 0
    video.extra.update({"view_count": views, "like_count": likes, "comment_count": comments})


def _comment_fields(c: dict) -> tuple[str, dict]:
    sn = c["snippet"]
    author_id = (sn.get("authorChannelId") or {}).get("value", "")
    return author_id, sn


def comment_to_mention(thread: dict, video: Mention, brand: str, keyword: str) -> Mention:
    top = thread["snippet"]["topLevelComment"]
    author_id, sn = _comment_fields(top)
    video_channel_id = video.extra.get("channel_id", "")
    return Mention(
        id=f"youtube_comment_{top['id']}",
        source="youtube",
        kind="comment",
        brand=brand,
        keyword=keyword,
        title=video.title,
        text=sn.get("textOriginal") or sn.get("textDisplay", ""),
        author=sn.get("authorDisplayName", ""),
        channel=video.channel,
        url=f"{video.url}&lc={top['id']}",
        created_at=to_iso(sn.get("publishedAt", "")),
        engagement=int(sn.get("likeCount", 0) or 0),
        extra={"parent_video_id": video.id,
               "reply_count": int(thread["snippet"].get("totalReplyCount", 0) or 0),
               "is_creator": bool(author_id and author_id == video_channel_id)},
    )


def reply_to_mention(reply: dict, parent: Mention, video: Mention, brand: str, keyword: str) -> Mention:
    author_id, sn = _comment_fields(reply)
    video_channel_id = video.extra.get("channel_id", "")
    return Mention(
        id=f"youtube_reply_{reply['id']}",
        source="youtube",
        kind="reply",
        brand=brand,
        keyword=keyword,
        title=video.title,
        text=sn.get("textOriginal") or sn.get("textDisplay", ""),
        author=sn.get("authorDisplayName", ""),
        channel=video.channel,
        url=f"{video.url}&lc={reply['id']}",
        created_at=to_iso(sn.get("publishedAt", "")),
        engagement=int(sn.get("likeCount", 0) or 0),
        extra={"parent_video_id": video.id,
               "parent_comment_id": parent.id,
               "is_creator": bool(author_id and author_id == video_channel_id)},
    )


def thread_to_mentions(thread: dict, video: Mention, brand: str, keyword: str) -> list[Mention]:
    """A comment thread -> the top-level comment plus the replies the API included (at most 5)."""
    comment = comment_to_mention(thread, video, brand, keyword)
    replies = (thread.get("replies") or {}).get("comments", [])
    return [comment] + [reply_to_mention(r, comment, video, brand, keyword) for r in replies]


def _get(endpoint: str, params: dict, session: requests.Session) -> dict:
    r = session.get(f"{API}/{endpoint}", params=params, timeout=30)
    r.raise_for_status()
    return r.json()


def collect_youtube(brand: str, keywords: list[str], api_key: str,
                    max_videos_per_keyword: int = 10,
                    max_comments_per_video: int = 100,
                    order: str = "relevance",
                    published_after: str | None = "2025-01-01T00:00:00Z",
                    include_replies: bool = True,
                    arabic_locale: dict | None = None,
                    metrics: list | None = None) -> list[Mention]:
    """metrics, if given, receives one row per keyword with YouTube's estimate of how many
    videos match the search (pageInfo.totalResults): a rough volume signal for share of voice."""
    # order="date" returns videos uploaded minutes ago, which have almost no comments;
    # "relevance" limited to a recent window gives videos with real audience discussion.
    session = requests.Session()
    mentions: list[Mention] = []
    for kw in keywords:
        n_before = len(mentions)
        search = {"part": "snippet", "q": kw, "type": "video", "order": order,
                  "maxResults": min(max_videos_per_keyword, 50), "key": api_key,
                  **search_locale(kw, arabic_locale)}
        if published_after:
            search["publishedAfter"] = published_after
        data = _get("search", search, session)
        if metrics is not None:
            metrics.append({"brand": brand, "source": "youtube", "metric": "search_total_results",
                            "detail": kw, "value": (data.get("pageInfo") or {}).get("totalResults")})
        videos = [video_to_mention(item, brand, kw) for item in data.get("items", [])]

        # Real reach numbers: one call for up to 50 videos (1 quota unit).
        ids = [v.id.removeprefix("youtube_video_") for v in videos]
        if ids:
            try:
                stats = _get("videos", {"part": "statistics", "id": ",".join(ids), "key": api_key}, session)
                by_id = {it["id"]: it.get("statistics", {}) for it in stats.get("items", [])}
                for v, vid in zip(videos, ids):
                    add_statistics(v, by_id.get(vid, {}))
            except requests.HTTPError as e:
                log.warning("YouTube: video statistics failed (%s)", e.response.status_code)
        if metrics is not None:
            # Views of this search's results, from this run: the fair reach comparison between
            # brands (the dataset itself accumulates different videos over different runs).
            metrics.append({"brand": brand, "source": "youtube", "metric": "top_videos_views",
                            "detail": kw, "value": sum(v.extra.get("view_count") or 0 for v in videos)})

        for video in videos:
            mentions.append(video)
            vid = video.id.removeprefix("youtube_video_")
            part = "snippet,replies" if include_replies else "snippet"
            fetched, token = 0, None
            while fetched < max_comments_per_video:
                params = {"part": part, "videoId": vid, "textFormat": "plainText",
                          "order": "relevance", "maxResults": min(100, max_comments_per_video - fetched),
                          "key": api_key}
                if token:
                    params["pageToken"] = token
                try:
                    page = _get("commentThreads", params, session)
                except requests.HTTPError as e:  # comments disabled -> 403
                    log.info("YouTube: no comments for %s (%s)", vid, e.response.status_code)
                    break
                for thread in page.get("items", []):
                    found = thread_to_mentions(thread, video, brand, kw)
                    mentions.extend(found if include_replies else found[:1])
                    fetched += 1
                token = page.get("nextPageToken")
                if not token or not page.get("items"):   # an empty page must not loop forever
                    break
            # Lets the analysis see how much of a video's discussion was sampled.
            video.extra["comments_collected"] = fetched
        log.info("YouTube: keyword %r -> %d mentions", kw, len(mentions) - n_before)
    return mentions
