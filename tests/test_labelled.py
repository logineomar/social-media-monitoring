"""Skytrax labelled set (no network: built from a small fake table)."""
import pandas as pd

from smm.labelled import prepare_skytrax, rating_to_label, split_for


def _raw():
    rows = []
    for i in range(200):
        rows.append({"airline_name": ["emirates", "qatar-airways", "etihad-airways", "ryanair"][i % 4],
                     "link": f"/review/{i}", "author": f"a{i}", "date": "2015-01-01",
                     "content": f"Flight number {i} was <b>great</b> https://x.y crew 😊",
                     "cabin_flown": "Economy", "author_country": "UK",
                     "overall_rating": (i % 10) + 1, "recommended": int(i % 10 >= 6),
                     "seat_comfort_rating": 3, "cabin_staff_rating": 4, "food_beverages_rating": 2,
                     "inflight_entertainment_rating": 5, "value_money_rating": 3})
    rows.append({**rows[0], "link": "/review/dup"})                 # same text again
    rows.append({**rows[1], "link": "/review/none", "content": "no rating here", "overall_rating": None})
    return pd.DataFrame(rows)


def test_rating_labels():
    assert [rating_to_label(r) for r in (1, 4, 5, 6, 7, 10)] == \
        ["negative", "negative", "neutral", "neutral", "positive", "positive"]
    assert rating_to_label(float("nan")) is None


def test_split_is_fixed_and_about_80_20():
    assert split_for("skytrax_abc") == split_for("skytrax_abc")
    test = sum(split_for(f"id{i}") == "test" for i in range(5000)) / 5000
    assert 0.17 < test < 0.23


def test_prepare_keeps_three_airlines_and_cleans():
    df = prepare_skytrax(_raw())
    assert set(df["brand"]) == {"Emirates", "Qatar Airways", "Etihad"}       # ryanair dropped
    assert len(df) == 150                                                  # duplicate + unrated dropped
    assert df["id"].is_unique and set(df["split"]) == {"train", "test"}
    r = df.iloc[0]
    assert "https" not in r["text_sentiment"] and "😊" in r["text_sentiment"] and "<b>" not in r["text_sentiment"]
    assert "😊" not in r["text_clean"] and r["lang"] == "en"
    assert r["label"] == rating_to_label(r["overall_rating"]) and r["label_binary"] in (0, 1)
    assert prepare_skytrax(_raw())["split"].tolist() == df["split"].tolist()   # same split every run
