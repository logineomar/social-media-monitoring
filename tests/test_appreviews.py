"""Task A: app-store reviews labelled from their star rating."""
import pytest

from smm.appreviews import COLUMNS, build_app_review_labels, label_distribution, stars_to_label


@pytest.mark.parametrize("stars,label", [(1, "negative"), (2, "negative"), (3, "neutral"),
                                         (4, "positive"), (5, "positive"), (0, None), (None, None)])
def test_stars_to_label(stars, label):
    assert stars_to_label(stars) == label


def review(id_, stars, lang="en", source="google_play", split="train", flagged=False):
    return {"id": id_, "source": source, "brand": "Emirates", "created_at": "2026-12-01T10:00:00+00:00",
            "lang": lang, "text_raw": "t", "text_sentiment": "t", "text_clean": "t", "author_hash": "ab",
            "split": split, "text_in_earlier_split": flagged,
            "extra": {"rating": stars, "country": "ae", "app_version": "1.0"}}


def test_build_keeps_reviews_only_and_skips_flagged_copies():
    recs = [review("g1", 1), review("a1", 5, lang="ar", source="app_store", split="test"),
            review("g2", 3, split="test", flagged=True),
            {**review("y1", 5), "source": "youtube"}]
    df = build_app_review_labels(recs)
    assert list(df.columns) == COLUMNS
    assert df.set_index("id")["label"].to_dict() == {"a1": "positive", "g1": "negative"}
    assert df.loc[df.id == "a1", "date"].item() == "2026-12-01T10:00:00+00:00"


def test_extra_as_json_text_is_read():
    rec = review("g1", 4)
    rec["extra"] = '{"rating": 4, "country": "ae"}'
    assert build_app_review_labels([rec])["label"].tolist() == ["positive"]


def test_label_distribution_per_language():
    df = build_app_review_labels([review("1", 1), review("2", 5), review("3", 5, lang="ar")])
    d = label_distribution(df)
    assert d["rows"] == 3
    assert d["by_language"]["en"]["negative"] == 1 and d["by_language"]["en"]["positive_share"] == 0.5
    assert d["by_language"]["ar"]["n"] == 1
