"""Collect mentions of the brand and its competitors from every enabled source.

Usage:
    python collect.py                       # all sources, all brands in config.json
    python collect.py --sources news reddit # only some sources
    python collect.py --sources app_reviews # App Store + Google Play reviews (no key needed)
    python collect.py --brands Emirates     # only some brands

Every brand (the monitored brand and each entry of "competitors") is collected with the
same sources and limits, so the numbers can be compared for share of voice. Daily volume
metrics (store rating totals, YouTube search totals) are appended to
data/processed/brand_metrics.csv.
"""
from __future__ import annotations

import argparse
import json
import logging
import re
from datetime import datetime

from smm import collectors
from smm.config import ROOT, brand_configs, load_config, load_secrets
from smm.redact import install as install_redaction, redact
from smm.schema import utc_now_iso
from smm.storage import append_metrics, save_jsonl

log = logging.getLogger("collect")


def slug(brand: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", brand.lower()).strip("_")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(ROOT / "config.json"))
    ap.add_argument("--sources", nargs="+", choices=["reddit", "youtube", "news", "app_reviews"],
                    default=["reddit", "youtube", "news", "app_reviews"])
    ap.add_argument("--brands", nargs="+", help="only these brands (default: all in config.json)")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    cfg, keys = load_config(args.config), load_secrets()
    # Error messages from requests contain the full URL, key included: hide keys in every log line.
    install_redaction(keys.values())
    brands = [b for b in brand_configs(cfg) if not args.brands or b["brand"] in args.brands]
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    summary: dict[str, object] = {}
    metrics: list[dict] = []

    for b in brands:
        brand, kws, tag = b["brand"], b["keywords"], slug(b["brand"])

        def run(name: str, fn, *a, **kw) -> None:
            key = f"{brand} / {name}"
            try:
                mentions = fn(*a, **kw)
            except Exception as e:
                log.error("%s failed: %s", key, e)
                summary[key] = f"error: {redact(e, keys.values())}"
                return
            path = ROOT / "data" / "raw" / f"{name}_{tag}_{stamp}.jsonl"
            summary[key] = save_jsonl(mentions, path)
            log.info("%s: saved %d mentions -> %s", key, summary[key], path.relative_to(ROOT))

        def run_metrics(name: str, fn, *a) -> None:
            try:
                metrics.extend(fn(*a))
            except Exception as e:
                log.error("%s / %s totals failed: %s", brand, name, e)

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
                summary[f"{brand} / reddit"] = "skipped (no keys)"

        if "youtube" in args.sources and cfg["youtube"]["enabled"]:
            if keys["YOUTUBE_API_KEY"]:
                c = cfg["youtube"]
                # Extra YouTube-only searches (e.g. Arabic review phrases that would return
                # almost nothing as exact-phrase news searches).
                yt_kws = kws + [k for k in b["youtube_extra_keywords"] if k not in kws]
                run("youtube", collectors.collect_youtube, brand, yt_kws, keys["YOUTUBE_API_KEY"],
                    max_videos_per_keyword=c["max_videos_per_keyword"],
                    max_comments_per_video=c["max_comments_per_video"],
                    order=c.get("order", "relevance"),
                    published_after=c.get("published_after", "2025-01-01T00:00:00Z"),
                    include_replies=c.get("include_replies", True),
                    arabic_locale=c.get("arabic_locale"), metrics=metrics)
            else:
                log.warning("YouTube skipped: YOUTUBE_API_KEY missing in .env")
                summary[f"{brand} / youtube"] = "skipped (no key)"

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
                    log.warning("NewsAPI skipped: NEWSAPI_KEY missing in .env "
                                "(news will be Google News headlines only)")
                    summary[f"{brand} / newsapi"] = "skipped (no key)"

        if "app_reviews" in args.sources and cfg.get("app_reviews", {}).get("enabled"):
            c = cfg["app_reviews"]
            if b["app_store_id"]:
                run("app_store", collectors.collect_app_store, brand, b["app_store_id"],
                    c["app_store_countries"], pages=c.get("app_store_pages", 10))
                run_metrics("app_store", collectors.app_store_totals, brand, b["app_store_id"],
                            c["app_store_countries"])
            if b["google_play_id"]:
                run("google_play", collectors.collect_google_play, brand, b["google_play_id"],
                    c["google_play_locales"], count_per_locale=c.get("google_play_count_per_locale", 500))
                run_metrics("google_play", collectors.google_play_totals, brand, b["google_play_id"])

        # Saved after each brand, so a failure later in the run doesn't lose them.
        if metrics:
            n = append_metrics(metrics, ROOT / "data" / "processed" / "brand_metrics.csv", utc_now_iso())
            log.info("%s: saved %d volume metrics -> data/processed/brand_metrics.csv", brand, n)
            metrics.clear()

    print("\nMentions collected per brand and source:")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
