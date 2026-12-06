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
