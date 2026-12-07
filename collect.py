"""Collect brand mentions from every enabled source.

Usage:
    python collect.py                       # all sources in config.json
    python collect.py --sources news reddit # only some sources
    python collect.py --sources app_reviews # App Store + Google Play reviews (no key needed)
"""
from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime

from smm import collectors
from smm.config import ROOT, load_config, load_secrets
from smm.storage import save_jsonl

log = logging.getLogger("collect")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(ROOT / "config.json"))
    ap.add_argument("--sources", nargs="+", choices=["reddit", "youtube", "news", "app_reviews"],
                    default=["reddit", "youtube", "news", "app_reviews"])
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    cfg, keys = load_config(args.config), load_secrets()
    brand, kws = cfg["brand"], cfg["keywords"]
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    summary: dict[str, object] = {}

    def run(name: str, fn, *a, **kw) -> None:
        try:
            mentions = fn(*a, **kw)
        except Exception as e:
            log.error("%s failed: %s", name, e)
            summary[name] = f"error: {e}"
            return
        path = ROOT / "data" / "raw" / f"{name}_{stamp}.jsonl"
        summary[name] = save_jsonl(mentions, path)
        log.info("%s: saved %d mentions -> %s", name, summary[name], path.relative_to(ROOT))

    if "reddit" in args.sources and cfg["reddit"]["enabled"]:
        if keys["REDDIT_CLIENT_ID"] and keys["REDDIT_CLIENT_SECRET"]:
            c = cfg["reddit"]
            run("reddit", collectors.collect_reddit, brand, kws, keys["REDDIT_CLIENT_ID"],
                keys["REDDIT_CLIENT_SECRET"], keys["REDDIT_USER_AGENT"] or "brand-monitor/0.1",
                subreddit=c["subreddit"], limit_per_keyword=c["limit_per_keyword"],
                time_filter=c["time_filter"], include_comments=c["include_comments"],
                comments_per_post=c["comments_per_post"])
        else:
            log.warning("Reddit skipped: REDDIT_CLIENT_ID / REDDIT_CLIENT_SECRET missing in .env")
            summary["reddit"] = "skipped (no keys)"

    if "youtube" in args.sources and cfg["youtube"]["enabled"]:
        if keys["YOUTUBE_API_KEY"]:
            c = cfg["youtube"]
            # extra_keywords are YouTube-only searches (e.g. Arabic review phrases that
            # would return almost nothing as exact-phrase news searches).
            yt_kws = kws + [k for k in c.get("extra_keywords", []) if k not in kws]
            run("youtube", collectors.collect_youtube, brand, yt_kws, keys["YOUTUBE_API_KEY"],
                max_videos_per_keyword=c["max_videos_per_keyword"],
                max_comments_per_video=c["max_comments_per_video"],
                order=c.get("order", "relevance"),
                published_after=c.get("published_after", "2025-01-01T00:00:00Z"),
                include_replies=c.get("include_replies", True),
                arabic_locale=c.get("arabic_locale"))
        else:
            log.warning("YouTube skipped: YOUTUBE_API_KEY missing in .env")
            summary["youtube"] = "skipped (no key)"

    if "news" in args.sources and cfg["news"]["enabled"]:
        c = cfg["news"]
        run("news_rss", collectors.collect_google_news, brand, kws, c["google_news_locales"])
        if c.get("extra_rss_feeds"):
            run("news_feeds", collectors.collect_rss_feeds, brand, kws, c["extra_rss_feeds"])
        if c.get("use_newsapi"):
            if keys["NEWSAPI_KEY"]:
                run("newsapi", collectors.collect_newsapi, brand, kws, keys["NEWSAPI_KEY"],
                    languages=c["newsapi_languages"], page_size=c["newsapi_page_size"])
            else:
                # Google News RSS gives headlines only; NewsAPI adds article descriptions.
                log.warning("NewsAPI skipped: NEWSAPI_KEY missing in .env (news will be Google News headlines only)")
                summary["newsapi"] = "skipped (no key)"

    if "app_reviews" in args.sources and cfg.get("app_reviews", {}).get("enabled"):
        c = cfg["app_reviews"]
        run("app_store", collectors.collect_app_store, brand, c["app_store_id"],
            c["app_store_countries"], pages=c.get("app_store_pages", 10))
        run("google_play", collectors.collect_google_play, brand, c["google_play_id"],
            c["google_play_locales"], count_per_locale=c.get("google_play_count_per_locale", 500))

    print("\nMentions collected per source:")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
