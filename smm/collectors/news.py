"""Collect brand mentions from news.

- Google News RSS: free, no API key, supports Arabic and English.
- Any extra RSS feeds (e.g. Arabic news sites): entries are kept only if they mention a keyword.
- NewsAPI (optional): needs a free key; free plan covers roughly the last month.
"""
from __future__ import annotations

import hashlib
import html
import logging
import re
from urllib.parse import quote_plus

import feedparser
import requests

from ..schema import Mention, to_iso

log = logging.getLogger(__name__)
HEADERS = {"User-Agent": "Mozilla/5.0 (brand-monitor student project)"}
_TAG = re.compile(r"<[^>]+>")


def _strip_html(s: str) -> str:
    return re.sub(r"\s+", " ", _TAG.sub(" ", html.unescape(s or ""))).strip()


def _short_hash(s: str) -> str:
    return hashlib.sha1(s.encode("utf-8")).hexdigest()[:16]


def google_news_url(keyword: str, lang: str, country: str) -> str:
    return (f"https://news.google.com/rss/search?q={quote_plus(chr(34) + keyword + chr(34))}"
            f"&hl={lang}&gl={country}&ceid={country}:{lang}")


def parse_feed(xml_text: str, brand: str, keyword: str, source: str = "news_rss",
               require_keyword: bool = False) -> list[Mention]:
    """Turn RSS/Atom XML into Mentions. Separate from fetching so it can be unit-tested."""
    feed = feedparser.parse(xml_text)
    feed_title = feed.feed.get("title", "")
    out: list[Mention] = []
    for e in feed.entries:
        title = _strip_html(e.get("title", ""))
        summary = _strip_html(e.get("summary", ""))
        outlet = (e.get("source") or {}).get("title", "") or feed_title
        # Google News titles look like "Headline - Outlet": drop the outlet suffix.
        if outlet and title.endswith(f" - {outlet}"):
            title = title[: -len(f" - {outlet}")]
        # Google News summaries just repeat the headline + outlet; only add real summaries.
        text = f"{title}. {summary}" if summary and title not in summary else title
        if require_keyword and keyword.lower() not in f"{title} {summary}".lower():
            continue
        link = e.get("link", "")
        out.append(Mention(
            id=f"{source}_{_short_hash(e.get('id') or link or title)}",
            source=source, kind="article", brand=brand, keyword=keyword,
            title=title, text=text, author=e.get("author", ""), channel=outlet, url=link,
            created_at=to_iso(e.get("published_parsed") or e.get("updated_parsed")),
        ))
    return out


def collect_google_news(brand: str, keywords: list[str],
                        locales: list[list[str]] = (("en", "US"), ("ar", "SA"))) -> list[Mention]:
    out: list[Mention] = []
    for kw in keywords:
        for lang, country in locales:
            r = requests.get(google_news_url(kw, lang, country), headers=HEADERS, timeout=30)
            r.raise_for_status()
            items = parse_feed(r.text, brand, kw, source="news_rss")
            log.info("Google News: %r (%s-%s) -> %d articles", kw, lang, country, len(items))
            out.extend(items)
    return out


def collect_rss_feeds(brand: str, keywords: list[str], feed_urls: list[str]) -> list[Mention]:
    out: list[Mention] = []
    for url in feed_urls:
        try:
            r = requests.get(url, headers=HEADERS, timeout=30)
            r.raise_for_status()
        except requests.RequestException as e:
            log.warning("RSS: failed %s: %s", url, e)
            continue
        for kw in keywords:
            out.extend(parse_feed(r.text, brand, kw, source="news_rss", require_keyword=True))
    return out


def article_to_mention(a: dict, brand: str, keyword: str) -> Mention:
    title = a.get("title") or ""
    desc = a.get("description") or ""
    return Mention(
        id=f"newsapi_{_short_hash(a.get('url') or title)}",
        source="newsapi", kind="article", brand=brand, keyword=keyword,
        title=title, text=f"{title}. {desc}".strip(". ") if desc else title,
        author=a.get("author") or "", channel=(a.get("source") or {}).get("name", ""),
        url=a.get("url", ""), created_at=to_iso(a.get("publishedAt", "")),
    )


def collect_newsapi(brand: str, keywords: list[str], api_key: str,
                    languages: list[str] = ("en", "ar"), page_size: int = 100) -> list[Mention]:
    out: list[Mention] = []
    for kw in keywords:
        for lang in languages:
            r = requests.get("https://newsapi.org/v2/everything", timeout=30, params={
                "q": f'"{kw}"', "language": lang, "sortBy": "publishedAt",
                "pageSize": page_size, "apiKey": api_key})
            r.raise_for_status()
            arts = r.json().get("articles", [])
            log.info("NewsAPI: %r (%s) -> %d articles", kw, lang, len(arts))
            out.extend(article_to_mention(a, brand, kw) for a in arts)
    return out
