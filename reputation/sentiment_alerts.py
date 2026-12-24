"""Reputation alerts (MI). Run: python sentiment_alerts.py --mentions mentions_with_sentiment_final.csv --out results

1. Final label: a text is negative when prob_negative >= 0.30 (chosen on the 150 validation texts), otherwise the model's label.
2. Each airline is watched separately in three groups: social (comments + replies, daily), reviews and news (last 7 days,
   because there are only a few per day).
3. A period is unusual when it has enough texts, at least 5 negatives, a negative share at least 10 points above the
   same airline and group in the 28 days before it, and a one-sided Fisher exact test gives p < 0.01.
4. It becomes an ALERT only if the negatives come from at least 3 channels and no channel wrote more than half of them.
   Otherwise it is listed as "one channel" (a loud video or outlet, not a general problem).
5. HIGH = p < 0.001 and the average negative probability also rose by 10 points. Otherwise WATCH.
"""
import argparse
import json
from pathlib import Path

import pandas as pd
from scipy.stats import fisher_exact

NEG_THRESHOLD = 0.30
START = "2026-06-01"
BASE_DAYS, BASE_MIN = 28, 30
MIN_NEG, MIN_RISE = 5, 0.10
P_WATCH, P_HIGH = 0.01, 0.001
MIN_CHANNELS, MAX_TOP_SHARE = 3, 0.5
GROUPS = {"social": {"kinds": ["comment", "reply"], "days": 1, "min_n": 10},
          "reviews": {"kinds": ["review"], "days": 7, "min_n": 10},
          "news": {"kinds": ["article"], "days": 7, "min_n": 10}}


def apply_threshold(df, threshold=NEG_THRESHOLD):
    df = df.copy()
    df["final_sentiment"] = df["predicted_sentiment"].mask(df["prob_negative"] >= threshold, "negative")
    return df


def prepare(df):
    """Keep texts that can carry an opinion: no video titles, no low_content, no comments by the video's creator."""
    creator = df["extra"].map(lambda e: bool(json.loads(e).get("is_creator", False)) if isinstance(e, str) else False)
    df = df[~df["low_content"].astype(bool) & ~creator].copy()
    df["date"] = pd.to_datetime(df["created_at"], utc=True).dt.tz_localize(None).dt.normalize()
    df["neg"] = df["final_sentiment"].eq("negative")
    return df


def check_period(now, before, group):
    """Compare one period with the 28 days before it. Returns None when nothing unusual happened."""
    n, k, bn, bk = len(now), int(now["neg"].sum()), len(before), int(before["neg"].sum())
    if n < GROUPS[group]["min_n"] or k < MIN_NEG or bn < BASE_MIN:
        return None
    share, base = k / n, bk / bn
    p = fisher_exact([[k, n - k], [bk, bn - bk]], alternative="greater")[1]
    if share - base < MIN_RISE or p >= P_WATCH:
        return None
    top = now.loc[now["neg"], "channel"].fillna("unknown").value_counts()
    prob_rise = now["prob_negative"].mean() - before["prob_negative"].mean()
    # app reviews have no channels: every review is a different customer
    wide = group == "reviews" or (len(top) >= MIN_CHANNELS and top.iloc[0] / k <= MAX_TOP_SHARE)
    level = ("HIGH" if p < P_HIGH and prob_rise >= MIN_RISE else "WATCH") if wide else "one channel"
    return {"level": level, "texts": n, "negatives": k, "negative_share": round(share, 3), "normal_share": round(base, 3),
            "p_value": p, "prob_negative_rise": round(prob_rise, 3), "channels": len(top),
            "top_channel": top.index[0], "top_channel_share": round(top.iloc[0] / k, 2)}


def find_alerts(df, start=START):
    rows = []
    for (brand, group), g in ((b, x) for b in [(b, k) for b in sorted(df["brand"].unique()) for k in GROUPS]
                              for x in [df[(df["brand"] == b[0]) & df["kind"].isin(GROUPS[b[1]]["kinds"])]]):
        span = pd.Timedelta(days=GROUPS[group]["days"])
        for day in pd.date_range(start, df["date"].max()):
            first = day - span + pd.Timedelta(days=1)
            now = g[(g["date"] >= first) & (g["date"] <= day)]
            before = g[(g["date"] >= first - pd.Timedelta(days=BASE_DAYS)) & (g["date"] < first)]
            r = check_period(now, before, group)
            if r:
                rows.append({"brand": brand, "group": group, "from": first, "to": day, **r})
    cols = ["brand", "group", "from", "to", "level", "texts", "negatives", "negative_share", "normal_share", "p_value",
            "prob_negative_rise", "channels", "top_channel", "top_channel_share"]
    return pd.DataFrame(rows, columns=cols)


def merge_events(alerts):
    """Overlapping or back-to-back alerts of the same airline and group are one event; the strongest period describes it."""
    rank = {"HIGH": 0, "WATCH": 1, "one channel": 2}
    events = []
    for _, g in alerts.sort_values("to").groupby(["brand", "group"]):
        block = (g["from"] > g["to"].cummax().shift() + pd.Timedelta(days=1)).cumsum()
        for _, e in g.groupby(block):
            best = e.assign(r=e["level"].map(rank)).sort_values(["r", "p_value"]).iloc[0].drop("r")
            events.append({**best, "event_start": e["from"].min(), "event_end": e["to"].max()})
    out = pd.DataFrame(events, columns=[*alerts.columns, "event_start", "event_end"])
    return out.sort_values(["to", "brand"]).reset_index(drop=True)


def add_examples(events, df, n=3):
    ex = []
    for e in events.rename(columns={"from": "first"}).itertuples():
        g = df[(df["brand"] == e.brand) & df["kind"].isin(GROUPS[e.group]["kinds"]) & df["neg"]
               & (df["date"] >= e.first) & (df["date"] <= e.to)]
        g = g.sort_values(["engagement", "prob_negative"], ascending=False).head(n)
        ex.append(" || ".join(" ".join(str(t).split())[:160] for t in g["text_sentiment"]))
    return events.assign(examples=ex)


def main():
    a = argparse.ArgumentParser(description="Find days when an airline gets unusually many negative texts")
    a.add_argument("--mentions", required=True); a.add_argument("--out", default="results"); a.add_argument("--start", default=START)
    a = a.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    labelled = apply_threshold(pd.read_csv(a.mentions, encoding="utf-8-sig", low_memory=False))
    labelled.to_csv(out / "mentions_final_sentiment.csv", index=False, encoding="utf-8-sig")
    df = prepare(labelled)
    events = add_examples(merge_events(find_alerts(df, a.start)), df)
    events.to_csv(out / "alerts.csv", index=False, encoding="utf-8-sig")
    print(f"{len(df)} texts checked from {a.start}. Events:", events["level"].value_counts().to_dict())


if __name__ == "__main__":
    main()
