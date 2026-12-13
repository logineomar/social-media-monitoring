"""Task E: the same story collected from Google News and NewsAPI."""
from smm.news_dedup import duplicate_report, find_duplicates, normalise_title, story_key


def art(id_, source, title, day, brand="Emirates", channel=""):
    return {"id": id_, "source": source, "brand": brand, "title": title, "channel": channel,
            "created_at": f"{day}T10:00:00+00:00"}


def test_normalise_title():
    assert normalise_title("Emirates Adds A380 Flights!", "") == normalise_title("emirates adds a380 flights", "")
    assert normalise_title("Emirates adds flights - Reuters", "Reuters") == normalise_title("Emirates adds flights")
    # a dash inside the title is kept when it is not the outlet
    assert normalise_title("Dubai - London route grows", "Reuters") == "dubailondonroutegrows"


def test_cross_source_same_day_is_a_duplicate():
    recs = [art("1", "news_rss", "Emirates adds flights", "2026-12-01"),
            art("2", "newsapi", "Emirates Adds Flights!", "2026-12-01"),
            art("3", "newsapi", "Emirates adds flights", "2026-12-01", brand="Etihad"),  # other brand
            art("4", "news_rss", "Something else", "2026-12-01")]
    d = find_duplicates(recs)
    assert [g["ids"] for g in d["cross_source_groups"]] == [["1", "2"]]
    assert d["within_source_groups"] == []


def test_day_tolerance():
    recs = [art("1", "news_rss", "Emirates adds flights", "2026-12-01"),
            art("2", "newsapi", "Emirates adds flights", "2026-12-02")]
    assert find_duplicates(recs, day_tolerance=0)["cross_source_groups"] == []
    assert len(find_duplicates(recs, day_tolerance=1)["cross_source_groups"]) == 1


def test_report_counts_and_ignores_other_sources():
    recs = [art("1", "news_rss", "Emirates adds flights", "2026-12-01"),
            art("2", "newsapi", "Emirates adds flights", "2026-12-01"),
            art("3", "newsapi", "Emirates adds flights", "2026-12-01"),
            {"id": "y", "source": "youtube", "brand": "Emirates", "title": "Emirates adds flights",
             "created_at": "2026-12-01T10:00:00+00:00"}]
    r = duplicate_report(recs)
    assert r["articles"] == {"news_rss": 1, "newsapi": 2}
    assert r["same_day"]["cross_source_groups"] == 1 and r["same_day"]["extra_copies"] == 2
    assert story_key(recs[0]) == story_key(recs[3])
