"""Task D (source_type column) and the data funnel in the preprocessing report."""
from smm.preprocessing import preprocess_by_brand, preprocess_records
from smm.preprocessing.pipeline import FUNNEL_STEPS, source_type
from smm.stats import funnel_table, processed_stats


def rec(id_, text, source="youtube", kind="comment", brand="Emirates", **extra):
    return {"id": id_, "source": source, "kind": kind, "brand": brand, "keyword": "k",
            "text": text, "created_at": "2026-12-01T00:00:00+00:00", "extra": extra}


def test_source_type_for_every_kind():
    assert [source_type({"kind": k}) for k in ("comment", "reply", "review", "article", "video", "post")] == \
        ["comment", "reply", "review", "news", "video", "post"]
    assert source_type({"kind": "something new"}) == "other"


def test_source_type_column_is_added():
    out, _ = preprocess_records([rec("1", "Emirates crew were very kind", kind="reply"),
                                 rec("2", "Emirates adds flights to Dublin", source="newsapi", kind="article")])
    assert {r["id"]: r["source_type"] for r in out} == {"1": "reply", "2": "news"}
    assert processed_stats(out)["by_source_type"] == {"reply": 1, "news": 1}


RAW = [
    rec("1", "Emirates crew were very kind to us"),
    rec("1", "Emirates crew were very kind to us"),                 # repeat collection
    rec("2", "ok"),                                                  # too short (quality filter)
    rec("3", "Emirates Stadium was full of Arsenal fans tonight"),  # not about the brand
    rec("4", "emirates crew were VERY kind to us!!"),                # repeated text
    rec("5", "Emirates app crashed during check in", source="google_play", kind="review"),
]
RELEVANCE = {"must_contain_any": ["emirates"], "exclude_if_contains": ["emirates stadium"]}


def test_funnel_counts_every_step():
    out, report = preprocess_records(RAW, relevance=RELEVANCE)
    f = report["funnel"]
    assert list(f) == FUNNEL_STEPS
    assert f["raw"] == {"youtube": 5, "google_play": 1}
    assert f["after_repeat_collections"]["youtube"] == 4
    assert f["after_quality_filters"]["youtube"] == 3
    assert f["after_relevance_filter"]["youtube"] == 2
    assert f["final"] == {"youtube": 1, "google_play": 1}
    # The funnel agrees with the removal counts and the output.
    assert sum(f["raw"].values()) - sum(f["final"].values()) == sum(report["removed"].values())
    assert sum(f["final"].values()) == len(out)


def test_funnel_per_brand_and_source_and_markdown():
    brands = [{"brand": "Emirates", "relevance": RELEVANCE, "brand_stopwords": ["emirates"]},
              {"brand": "Etihad", "relevance": None, "brand_stopwords": ["etihad"]}]
    raw = RAW + [rec("9", "Etihad lounge in Abu Dhabi is great", brand="Etihad")]
    _, report = preprocess_by_brand(raw, brands)
    f = report["funnel"]
    assert f["Emirates"]["youtube"] == {"raw": 5, "after_repeat_collections": 4, "after_quality_filters": 3,
                                        "after_relevance_filter": 2, "final": 1}
    assert f["Etihad"]["youtube"]["final"] == 1
    md = funnel_table(f)
    assert "| Emirates | youtube | 5 | 4 | 3 | 2 | 1 | 25.0% |" in md
    assert "| **All brands** | **all** | 7 | 6 | 5 | 4 | 3 | 50.0% |" in md
