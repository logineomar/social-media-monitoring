from smm.stats import collection_stats, processed_stats, to_markdown


def test_collection_stats_counts_per_source():
    recs = [{"id": "1", "source": "reddit", "kind": "post", "keyword": "A", "channel": "r/x",
             "created_at": "2026-01-02T00:00:00+00:00"},
            {"id": "2", "source": "reddit", "kind": "comment", "keyword": "A", "channel": "r/x",
             "created_at": "2026-01-01T00:00:00+00:00"},
            {"id": "3", "source": "youtube", "kind": "video", "keyword": "B", "channel": "C",
             "created_at": ""}]
    s = collection_stats(recs)
    assert s["total"] == 3
    assert s["by_source"] == {"reddit": 2, "youtube": 1}
    assert s["date_range"] == ["2026-01-01", "2026-01-02"]
    assert s["unique_ids"] == 3


def test_processed_stats_and_markdown():
    recs = [{"source": "reddit", "lang": "en", "n_tokens": 4, "tokens_nostop": ["milk", "good"]},
            {"source": "news_rss", "lang": "ar", "n_tokens": 2, "tokens_nostop": ["milk"]}]
    p = processed_stats(recs)
    assert p["by_language"] == {"en": 1, "ar": 1} and p["avg_tokens"] == 3.0
    assert p["top_tokens"]["milk"] == 2
    md = to_markdown(collection_stats([]) | {"date_range": None},
                     {"output": 2, "removed": {"duplicate_id": 0}}, p)
    assert "| reddit | 1 |" in md
