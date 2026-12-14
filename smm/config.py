"""Load config.json and API keys from the .env file."""
from __future__ import annotations

import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Use the operating system's certificate store for HTTPS (fixes SSL errors on
# Windows machines where antivirus / a proxy inspects traffic).
try:
    import truststore
    truststore.inject_into_ssl()
except ImportError:  # pragma: no cover
    pass


def load_config(path: str | Path = ROOT / "config.json") -> dict:
    with Path(path).open(encoding="utf-8") as f:
        return json.load(f)


def load_secrets() -> dict:
    try:
        from dotenv import load_dotenv
        load_dotenv(ROOT / ".env")
    except ImportError:
        pass
    keys = ["REDDIT_CLIENT_ID", "REDDIT_CLIENT_SECRET", "REDDIT_USER_AGENT",
            "YOUTUBE_API_KEY", "NEWSAPI_KEY"]
    return {k: os.getenv(k, "").strip() for k in keys}


def brand_configs(cfg: dict) -> list[dict]:
    """The monitored brand first, then each competitor, all in one shape.

    The main brand's settings live where they always have (brand, keywords,
    youtube.extra_keywords, preprocessing.relevance, preprocessing.brand_stopwords,
    app_reviews ids); each entry of cfg["competitors"] has the same keys itself.
    Every brand is collected and cleaned with the same limits, so their
    numbers can be compared (share of voice).
    """
    pre, apps = cfg.get("preprocessing", {}), cfg.get("app_reviews", {})
    main = {
        "brand": cfg["brand"],
        "keywords": cfg["keywords"],
        "youtube_extra_keywords": cfg.get("youtube", {}).get("extra_keywords", []),
        "relevance": pre.get("relevance"),
        "brand_stopwords": pre.get("brand_stopwords", [cfg["brand"]]),
        "app_store_id": apps.get("app_store_id"),
        "google_play_id": apps.get("google_play_id"),
        "is_competitor": False,
    }
    rivals = [{"youtube_extra_keywords": [], "relevance": None, "brand_stopwords": [c["brand"]],
               "app_store_id": None, "google_play_id": None, **c, "is_competitor": True}
              for c in cfg.get("competitors", [])]
    return [main] + rivals
