"""Collect reviews of the brand's mobile app from the Apple App Store and Google Play.

Neither needs an API key:
- App Store: Apple's public customer-reviews feed, 50 reviews a page, at most 10 pages per country.
- Google Play: the google-play-scraper library, filtered by language and country.

Every review has a 1-5 star rating (extra["rating"]), which the sentiment part can use as
weak labels: 1-2 stars negative, 3 neutral, 4-5 positive. Reviews are about the app
(booking, check-in, Skywards) as well as the flights themselves.
"""
from __future__ import annotations

import logging
from datetime import datetime, timezone

import requests

from ..schema import Mention, to_iso

log = logging.getLogger(__name__)
HEADERS = {"User-Agent": "Mozilla/5.0 (brand-monitor student project)"}
APPLE_FEED = "https://itunes.apple.com/{country}/rss/customerreviews/page={page}/id={app_id}/sortby=mostrecent/json"


def _label(entry: dict, key: str, default: str = "") -> str:
    return (entry.get(key) or {}).get("label", default)


def apple_entry_to_mention(entry: dict, brand: str, app_id: str, country: str) -> Mention | None:
    """One entry of Apple's review feed -> Mention. Returns None for entries that are not
    reviews (older feeds start with an entry describing the app itself)."""
    rating = _label(entry, "im:rating")
    if not rating:
        return None
    title, content = _label(entry, "title"), _label(entry, "content")
    rid = _label(entry, "id")
    return Mention(
        id=f"app_store_{rid}",
        source="app_store",
        kind="review",
        brand=brand,
        keyword="",
        title=title,
        text=f"{title}\n{content}".strip(),
        author=_label(entry.get("author") or {}, "name"),
        channel=f"App Store ({country.upper()})",
        url=f"https://apps.apple.com/{country}/app/id{app_id}?see-all=reviews",
        created_at=to_iso(_label(entry, "updated")),
        engagement=max(int(_label(entry, "im:voteSum", "0") or 0), 0),   # "helpful" votes
        extra={"rating": int(rating), "app_version": _label(entry, "im:version"), "country": country},
    )


def collect_app_store(brand: str, app_id: str, countries: list[str], pages: int = 10) -> list[Mention]:
    session = requests.Session()
    out: list[Mention] = []
    for country in countries:
        n_before = len(out)
        for page in range(1, min(pages, 10) + 1):
            r = session.get(APPLE_FEED.format(country=country, page=page, app_id=app_id),
                            headers=HEADERS, timeout=30)
            if r.status_code != 200:
                log.warning("App Store %s page %d: HTTP %d", country, page, r.status_code)
                break
            entries = r.json().get("feed", {}).get("entry", [])
            if isinstance(entries, dict):   # a feed with one entry is not wrapped in a list
                entries = [entries]
            found = [m for e in entries if (m := apple_entry_to_mention(e, brand, app_id, country))]
            out.extend(found)
            if len(entries) < 50:
                break
        log.info("App Store: %s -> %d reviews", country, len(out) - n_before)
    return out


def _local_to_utc(value) -> str:
    # google-play-scraper builds dates with datetime.fromtimestamp(), i.e. in the computer's
    # local time without a timezone; to_iso() would read that as UTC.
    if isinstance(value, datetime) and value.tzinfo is None:
        value = value.astimezone(timezone.utc)
    return to_iso(value)


def play_review_to_mention(r: dict, brand: str, app_id: str, lang: str, country: str) -> Mention:
    return Mention(
        id=f"google_play_{r['reviewId']}",
        source="google_play",
        kind="review",
        brand=brand,
        keyword="",
        text=r.get("content") or "",
        author=r.get("userName") or "",
        channel=f"Google Play ({country.upper()})",
        url=f"https://play.google.com/store/apps/details?id={app_id}&reviewId={r['reviewId']}",
        created_at=_local_to_utc(r.get("at")),
        engagement=int(r.get("thumbsUpCount") or 0),
        extra={"rating": int(r.get("score") or 0), "app_version": r.get("appVersion") or "",
               "lang": lang, "country": country, "developer_replied": bool(r.get("replyContent"))},
    )


def collect_google_play(brand: str, app_id: str, locales: list[list[str]],
                        count_per_locale: int = 500) -> list[Mention]:
    from google_play_scraper import Sort, reviews  # imported here so tests don't need it

    out: list[Mention] = []
    for lang, country in locales:
        got, token = [], None
        while len(got) < count_per_locale:
            batch, token = reviews(app_id, lang=lang, country=country, sort=Sort.NEWEST,
                                   count=min(200, count_per_locale - len(got)), continuation_token=token)
            got.extend(batch)
            if not batch or token is None or token.token is None:
                break
        got = got[:count_per_locale]   # the library can return more than asked for
        log.info("Google Play: %s-%s -> %d reviews", lang, country, len(got))
        out.extend(play_review_to_mention(r, brand, app_id, lang, country) for r in got)
    return out


# ---- Store totals (for share of voice) ------------------------------------------------
# Review collection samples the newest reviews; these are the stores' own running totals,
# so they compare brands fairly. One row per brand, metric and day.

def app_store_totals(brand: str, app_id: str, countries: list[str]) -> list[dict]:
    rows = []
    for country in countries:
        r = requests.get("https://itunes.apple.com/lookup", params={"id": app_id, "country": country},
                         headers=HEADERS, timeout=30)
        r.raise_for_status()
        results = r.json().get("results", [])
        if not results:
            continue
        app = results[0]
        rows.append({"brand": brand, "source": "app_store", "metric": "ratings_count",
                     "detail": country, "value": app.get("userRatingCount")})
        rows.append({"brand": brand, "source": "app_store", "metric": "average_rating",
                     "detail": country, "value": app.get("averageUserRating")})
    return rows


def google_play_totals(brand: str, app_id: str) -> list[dict]:
    from google_play_scraper import app as play_app

    d = play_app(app_id, lang="en", country="ae")
    return [{"brand": brand, "source": "google_play", "metric": m, "detail": "", "value": d.get(k)}
            for m, k in (("ratings_count", "ratings"), ("reviews_count", "reviews"),
                         ("average_rating", "score"), ("installs", "realInstalls"))]
