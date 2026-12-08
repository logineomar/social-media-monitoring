"""Competitor collection and share-of-voice support (no network needed)."""
import csv

from smm.collectors import appstores, youtube
from smm.config import brand_configs, load_config
from smm.preprocessing import preprocess_by_brand
from smm.stats import processed_stats, to_markdown, collection_stats
from smm.storage import append_metrics

CFG = {
    "brand": "Emirates", "keywords": ["Emirates airline"],
    "youtube": {"extra_keywords": ["تجربة طيران الإمارات"]},
    "preprocessing": {"brand_stopwords": ["emirates"],
                      "relevance": {"must_contain_any": ["emirates"], "exclude_if_contains": ["emirates stadium"]}},
    "app_reviews": {"app_store_id": "1", "google_play_id": "ek"},
    "competitors": [{"brand": "Etihad", "keywords": ["Etihad Airways"],
                     "relevance": {"must_contain_any": ["etihad"], "exclude_if_contains": ["etihad stadium"]},
                     "brand_stopwords": ["etihad"]}],
}


def test_brand_configs_main_first_and_defaults():
    main, rival = brand_configs(CFG)
    assert main["brand"] == "Emirates" and not main["is_competitor"]
    assert main["youtube_extra_keywords"] == ["تجربة طيران الإمارات"] and main["google_play_id"] == "ek"
    assert rival["brand"] == "Etihad" and rival["is_competitor"]
    assert rival["youtube_extra_keywords"] == [] and rival["app_store_id"] is None


def test_real_config_has_comparable_competitors():
    brands = brand_configs(load_config())
    assert [b["brand"] for b in brands][:1] == ["Emirates"] and len(brands) >= 3
    sizes = {len(b["keywords"]) + len(b["youtube_extra_keywords"]) for b in brands}
    assert len(sizes) == 1, "every brand must get the same number of searches"
    assert all(b["relevance"] and b["app_store_id"] and b["google_play_id"] for b in brands)


def _rec(id_, brand, text, kind="article"):
    return {"id": id_, "source": "news_rss", "kind": kind, "brand": brand, "keyword": "",
            "text": text, "created_at": "2026-11-01T00:00:00+00:00", "extra": {}}


def test_each_brand_uses_its_own_relevance_and_stopwords():
    recs = [_rec("a", "Emirates", "Emirates adds a new route to Lagos"),
            _rec("b", "Emirates", "Etihad adds a new route to Lagos"),          # not about Emirates
            _rec("c", "Etihad", "Etihad adds a new route to Lagos"),
            _rec("d", "Etihad", "Man City win again at the Etihad Stadium")]   # excluded for Etihad
    out, report = preprocess_by_brand(recs, brand_configs(CFG))
    assert sorted((r["brand"], r["id"]) for r in out) == [("Emirates", "a"), ("Etihad", "c")]
    assert report["by_brand"] == {"Emirates": 1, "Etihad": 1}
    assert report["input"] == report["output"] + sum(report["removed"].values())
    etihad = next(r for r in out if r["id"] == "c")
    assert "etihad" not in etihad["tokens_nostop"] and "route" in etihad["tokens_nostop"]


def test_a_mention_of_two_brands_counts_for_both():
    text = "Emirates vs Etihad business class compared"
    out, _ = preprocess_by_brand([_rec("v", "Emirates", text), _rec("v", "Etihad", text)], brand_configs(CFG))
    assert sorted(r["brand"] for r in out) == ["Emirates", "Etihad"]   # not removed as duplicates


def test_stats_per_brand_and_markdown():
    recs = [{"brand": "Emirates", "source": "youtube", "lang": "en", "n_tokens": 3, "tokens_nostop": []},
            {"brand": "Etihad", "source": "youtube", "lang": "ar", "n_tokens": 3, "tokens_nostop": []},
            {"brand": "Etihad", "source": "news_rss", "lang": "ar", "n_tokens": 3, "tokens_nostop": []}]
    p = processed_stats(recs)
    assert p["by_brand_and_source"] == {"Emirates": {"youtube": 1}, "Etihad": {"youtube": 1, "news_rss": 1}}
    md = to_markdown(collection_stats([]), {"output": 3, "removed": {}}, p)
    assert "| Etihad | 1 | 1 | 2 |" in md and "| Emirates | 0 | 1 | 1 |" in md


def test_append_metrics_builds_a_time_series(tmp_path):
    path = tmp_path / "m.csv"
    row = {"brand": "Etihad", "source": "google_play", "metric": "ratings_count", "detail": "", "value": 10}
    append_metrics([row], path, "2026-12-07T21:00:00+00:00")
    append_metrics([{**row, "value": 12}], path, "2026-12-08T21:00:00+00:00")
    with path.open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    assert [(r["date"], r["value"]) for r in rows] == [("2026-12-07", "10"), ("2026-12-08", "12")]


def test_app_store_totals(monkeypatch):
    class R:
        def raise_for_status(self): pass
        def json(self): return {"results": [{"userRatingCount": 32104, "averageUserRating": 4.7}]}
    monkeypatch.setattr(appstores.requests, "get", lambda *a, **k: R())
    rows = appstores.app_store_totals("Etihad", "988860942", ["ae"])
    assert {(r["metric"], r["value"]) for r in rows} == {("ratings_count", 32104), ("average_rating", 4.7)}
    assert all(r["brand"] == "Etihad" and r["detail"] == "ae" for r in rows)


def test_youtube_search_total_results_recorded(monkeypatch):
    def fake(ep, params, session):
        return {"pageInfo": {"totalResults": 12345}, "items": []} if ep == "search" else {"items": []}
    monkeypatch.setattr(youtube, "_get", fake)
    metrics = []
    youtube.collect_youtube("Etihad", ["Etihad Airways"], "k", metrics=metrics)
    assert metrics == [{"brand": "Etihad", "source": "youtube", "metric": "search_total_results",
                        "detail": "Etihad Airways", "value": 12345},
                       {"brand": "Etihad", "source": "youtube", "metric": "top_videos_views",
                        "detail": "Etihad Airways", "value": 0}]


def test_youtube_top_videos_views_sums_the_search_results(monkeypatch):
    def fake(ep, params, session):
        if ep == "search":
            return {"items": [{"id": {"videoId": v}, "snippet": {"title": v}} for v in ("a", "b")]}
        if ep == "videos":
            return {"items": [{"id": "a", "statistics": {"viewCount": "100"}},
                              {"id": "b", "statistics": {"viewCount": "50"}}]}
        return {"items": []}
    monkeypatch.setattr(youtube, "_get", fake)
    metrics = []
    youtube.collect_youtube("Etihad", ["Etihad Airways"], "k", metrics=metrics)
    assert {m["metric"]: m["value"] for m in metrics}["top_videos_views"] == 150


def test_relevance_keeps_brand_handles_and_official_channel_videos():
    from smm.preprocessing.pipeline import relevance_text
    rel = {"must_contain_any": ["qatar airways", "qatarairways"], "exclude_if_contains": []}
    handle = {**_rec("h", "Qatar Airways", "When u don't want to get off @qatarairways", "video"), "source": "youtube"}
    official = {**_rec("o", "Qatar Airways", "A day with us: cabin crew training", "video"),
                "source": "youtube", "channel": "Qatar Airways"}
    news = {**_rec("n", "Emirates", "UAE announces new visa rules"), "channel": "Emirates News Agency"}
    out, _ = preprocess_by_brand([handle, official], [{"brand": "Qatar Airways", "relevance": rel}])
    assert sorted(r["id"] for r in out) == ["h", "o"]
    assert "emirates" not in relevance_text(news)          # a news outlet's name doesn't count
