"""Run: python test_sentiment_alerts.py   (also works with pytest)"""
import pandas as pd

from sentiment_alerts import apply_threshold, find_alerts, merge_events


def make(day_neg, day_total=20, channels=5, kind="comment", base_neg=2):
    """28 normal days (20 texts, 2 negative) and then one test day (30 June 2026)."""
    rows = []
    for i, day in enumerate(pd.date_range("2026-06-02", "2026-06-30")):
        neg, total = (day_neg, day_total) if i == 28 else (base_neg, 20)
        rows += [{"brand": "Emirates", "kind": kind, "date": day, "neg": j < neg, "channel": f"c{j % channels}",
                  "prob_negative": 0.9 if j < neg else 0.05} for j in range(total)]
    return pd.DataFrame(rows)


def alerts(df):
    return find_alerts(df, "2026-06-30")


def test_threshold():
    d = pd.DataFrame({"predicted_sentiment": ["neutral", "positive", "negative", "neutral"], "prob_negative": [.30, .29, .5, .1]})
    assert apply_threshold(d)["final_sentiment"].tolist() == ["negative", "positive", "negative", "neutral"]


def test_normal_day_gives_nothing():
    assert len(alerts(make(3))) == 0


def test_big_spike_is_high():
    assert alerts(make(14))["level"].tolist() == ["HIGH"]


def test_one_channel_is_not_an_alert():
    assert alerts(make(14, channels=1))["level"].tolist() == ["one channel"]


def test_too_few_texts():
    assert len(alerts(make(8, day_total=8))) == 0


def test_airline_that_is_always_negative():
    assert len(alerts(make(14, base_neg=13))) == 0


def test_reviews_do_not_need_channels():
    d = make(20, channels=1, kind="review"); d.loc[d["date"] >= "2026-06-24", "neg"] = True
    assert set(alerts(d)["level"]) <= {"HIGH", "WATCH"} and len(alerts(d)) == 1


def test_days_in_a_row_are_one_event():
    a = alerts(make(14)); b = a.assign(**{"from": a["from"] + pd.Timedelta(days=1), "to": a["to"] + pd.Timedelta(days=1)})
    c = a.assign(**{"from": a["from"] + pd.Timedelta(days=9), "to": a["to"] + pd.Timedelta(days=9)})
    assert len(merge_events(pd.concat([a, b, c]))) == 2


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f(); print("ok", name)
