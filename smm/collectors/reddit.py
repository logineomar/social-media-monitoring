"""Collect brand mentions from Reddit with PRAW (official Reddit API, free)."""
from __future__ import annotations

import logging

from ..schema import Mention, to_iso

log = logging.getLogger(__name__)


def post_to_mention(post, brand: str, keyword: str) -> Mention:
    return Mention(
        id=f"reddit_post_{post.id}",
        source="reddit",
        kind="post",
        brand=brand,
        keyword=keyword,
        title=post.title or "",
        text=f"{post.title or ''}\n{post.selftext or ''}".strip(),
        author=str(post.author) if post.author else "[deleted]",
        channel=f"r/{post.subreddit}",
        url=f"https://www.reddit.com{post.permalink}",
        created_at=to_iso(post.created_utc),
        engagement=int(getattr(post, "score", 0) or 0),
        extra={"num_comments": int(getattr(post, "num_comments", 0) or 0)},
    )


def comment_to_mention(comment, post, brand: str, keyword: str) -> Mention:
    return Mention(
        id=f"reddit_comment_{comment.id}",
        source="reddit",
        kind="comment",
        brand=brand,
        keyword=keyword,
        title=post.title or "",
        text=comment.body or "",
        author=str(comment.author) if comment.author else "[deleted]",
        channel=f"r/{post.subreddit}",
        url=f"https://www.reddit.com{comment.permalink}",
        created_at=to_iso(comment.created_utc),
        engagement=int(getattr(comment, "score", 0) or 0),
        extra={"parent_post_id": f"reddit_post_{post.id}"},
    )


def collect_reddit(brand: str, keywords: list[str], client_id: str, client_secret: str,
                   user_agent: str, subreddit: str = "all", limit_per_keyword: int = 100,
                   time_filter: str = "year", include_comments: bool = True,
                   comments_per_post: int = 20) -> list[Mention]:
    import praw  # imported here so tests do not need Reddit credentials

    reddit = praw.Reddit(client_id=client_id, client_secret=client_secret,
                         user_agent=user_agent, check_for_async=False)
    reddit.read_only = True

    mentions: list[Mention] = []
    for kw in keywords:
        query = f'"{kw}"'  # exact phrase
        n_before = len(mentions)
        for post in reddit.subreddit(subreddit).search(query, sort="new", time_filter=time_filter,
                                                        limit=limit_per_keyword):
            mentions.append(post_to_mention(post, brand, kw))
            if include_comments and comments_per_post > 0:
                try:
                    post.comment_sort = "top"
                    post.comments.replace_more(limit=0)
                    for c in post.comments.list()[:comments_per_post]:
                        mentions.append(comment_to_mention(c, post, brand, kw))
                except Exception as e:  # one bad thread must not stop the run
                    log.warning("Reddit: could not load comments for %s: %s", post.id, e)
        log.info("Reddit: keyword %r -> %d mentions", kw, len(mentions) - n_before)
    return mentions
