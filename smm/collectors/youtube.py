"""Collect brand mentions from YouTube (videos + comments) with the YouTube Data API v3.

Quota note: the free quota is 10,000 units/day. A search costs 100 units,
a page of comments costs 1 unit.
"""
from __future__ import annotations

import html
import logging

import requests

from ..schema import Mention, to_iso

log = logging.getLogger(__name__)
API = "https://www.googleapis.com/youtube/v3"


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
    )


def comment_to_mention(thread: dict, video: Mention, brand: str, keyword: str) -> Mention:
    top = thread["snippet"]["topLevelComment"]
    sn = top["snippet"]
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
               "reply_count": int(thread["snippet"].get("totalReplyCount", 0) or 0)},
    )


def _get(endpoint: str, params: dict, session: requests.Session) -> dict:
    r = session.get(f"{API}/{endpoint}", params=params, timeout=30)
    r.raise_for_status()
    return r.json()


def collect_youtube(brand: str, keywords: list[str], api_key: str,
                    max_videos_per_keyword: int = 10,
                    max_comments_per_video: int = 100,
                    order: str = "relevance",
                    published_after: str | None = "2025-01-01T00:00:00Z") -> list[Mention]:
    # order="date" returns videos uploaded minutes ago, which have almost no comments;
    # "relevance" limited to a recent window gives videos with real audience discussion.
    session = requests.Session()
    mentions: list[Mention] = []
    for kw in keywords:
        n_before = len(mentions)
        search = {"part": "snippet", "q": kw, "type": "video", "order": order,
                  "maxResults": min(max_videos_per_keyword, 50), "key": api_key}
        if published_after:
            search["publishedAfter"] = published_after
        data = _get("search", search, session)
        for item in data.get("items", []):
            video = video_to_mention(item, brand, kw)
            mentions.append(video)
            vid = video.id.removeprefix("youtube_video_")
            fetched, token = 0, None
            while fetched < max_comments_per_video:
                params = {"part": "snippet", "videoId": vid, "textFormat": "plainText",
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
                    mentions.append(comment_to_mention(thread, video, brand, kw))
                    fetched += 1
                token = page.get("nextPageToken")
                if not token:
                    break
        log.info("YouTube: keyword %r -> %d mentions", kw, len(mentions) - n_before)
    return mentions
