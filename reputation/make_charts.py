"""Final charts (MI). Run after sentiment_alerts.py: python make_charts.py"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from sentiment_alerts import prepare

R = "results/"
BRANDS = {"Emirates": "#257de0", "Qatar Airways": "#f47230", "Etihad": "#00b894"}
NEG, NEU, POS, INK, SOFT, GRID = "#ec4647", "#d9d9d9", "#257de0", "#191919", "#666666", "#e6e6e6"
TOPICS = {0: "Airline in general", 1: "App is easy to use", 2: "App in general", 3: "Love / beautiful", 4: "App login and crashes",
          5: "Man City sponsorship", 6: "Emotional reactions", 7: "Religious phrases", 8: "Enjoyed the video", 9: "Premium economy",
          10: "Flights and cancellations", 11: "Food", 12: "Seats", 13: "Customer service", 14: "Business class", 15: "Video reviewers",
          16: "Alcohol", 17: "AI and logo", 18: "Headphones", 19: "Bad experience", 20: "Family", 21: "Music", 22: "Christmas",
          23: "Racing and champions", 24: "Dates and age", 25: "Virtual windows", 26: "Check-in", 27: "Loyalty and partners",
          28: "Currency", 29: "UK chat"}
plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 10, "text.color": INK, "axes.labelcolor": SOFT, "xtick.color": SOFT,
                     "ytick.color": INK, "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlelocation": "left", "axes.titlesize": 11, "axes.titleweight": "bold", "savefig.dpi": 160})


def head(fig, title, sub, top):
    fig.suptitle(title, x=0.01, y=0.985, ha="left", fontsize=14, fontweight="bold")
    fig.text(0.01, top, sub, ha="left", va="top", color=SOFT, fontsize=9.5)


m = pd.read_csv(R + "mentions_final_sentiment.csv", encoding="utf-8-sig", low_memory=False)
d = prepare(m)
opinion = d[d["kind"].isin(["comment", "reply", "review"])]
social = opinion[opinion["kind"] != "review"]
events = pd.read_csv(R + "alerts.csv", encoding="utf-8-sig", parse_dates=["from", "to", "event_start", "event_end"])

# 1. sentiment by airline inside each source
groups = [("YouTube comments and replies", social), ("App reviews", opinion[opinion["kind"] == "review"]), ("News headlines", d[d["kind"] == "article"])]
fig, axes = plt.subplots(3, 1, figsize=(9, 6.6))
rows = []
for ax, (name, g) in zip(axes, groups):
    t = pd.crosstab(g["brand"], g["final_sentiment"], normalize="index").reindex(list(BRANDS)[::-1])[["negative", "neutral", "positive"]] * 100
    n = g["brand"].value_counts()
    rows.append(t.assign(texts=n, source=name))
    left = 0
    for c, col in zip(t.columns, (NEG, NEU, POS)):
        ax.barh(range(3), t[c], left=left, color=col, height=0.6, edgecolor="white", linewidth=2, label=c)
        for y, (v, l) in enumerate(zip(t[c], left if hasattr(left, "__iter__") else [0] * 3)):
            if v >= 5:
                ax.text(l + v / 2, y, f"{v:.0f}%", ha="center", va="center", color=INK if c == "neutral" else "white", fontsize=9.5, fontweight="bold")
        left = t[c] if isinstance(left, int) else left + t[c]
    ax.set_yticks(range(3), [f"{b}  ({n[b]:,})" for b in t.index]); ax.set_xlim(0, 100); ax.set_xticks([]); ax.set_title(name)
    ax.spines[["bottom", "left"]].set_visible(False); ax.tick_params(length=0)
head(fig, "Emirates leads in app reviews; YouTube is much closer", "Share of negative, neutral and positive texts, January 2025 to 13 December 2026. Number of texts in brackets.", 0.94)
fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False)
fig.tight_layout(rect=(0, 0.04, 1, 0.92)); fig.savefig(R + "1_sentiment_by_airline_and_source.png"); plt.close(fig)
pd.concat(rows).round(1).to_csv(R + "1_sentiment_by_airline_and_source.csv")

# 2. negative share per month, YouTube only
mon = social.assign(month=social["date"].dt.to_period("M").dt.to_timestamp()).groupby(["brand", "month"])["neg"].agg(["mean", "size"]).reset_index()
mon.round({"mean": 3}).to_csv(R + "2_negative_share_by_month.csv", index=False)
fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharey=True)
for ax, (b, col) in zip(axes, BRANDS.items()):
    g = mon[(mon["brand"] == b)].set_index("month").reindex(pd.date_range("2025-01-01", "2026-12-01", freq="MS"))
    y = (g["mean"] * 100).where(g["size"] >= 50)
    ax.plot(y.index, y, color=col, lw=2, marker="o", ms=4)
    top = y.idxmax(); ax.annotate(f"{y.max():.0f}%", (top, y.max()), xytext=(0, 7), textcoords="offset points", ha="center", fontweight="bold")
    ax.set_title(b); ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True); ax.set_ylim(0, 60); ax.set_xlim(pd.Timestamp("2024-12-15"), pd.Timestamp("2026-12-20"))
    ax.set_xticks(pd.to_datetime(["2025-01-01", "2025-07-01", "2026-01-01", "2026-07-01", "2026-12-01"]), ["Jan 25", "Jul 25", "Jan 26", "Jul 26", "Dec 26"])
    ax.spines["left"].set_visible(False); ax.tick_params(length=0)
axes[0].set_yticks(range(0, 61, 20), [f"{v}%" for v in range(0, 61, 20)])
head(fig, "Negative YouTube comments by month", "By the month each comment was written. All were collected 7-13 December 2026, so older months are a sample. Months under 50 texts are left out.", 0.91)
fig.tight_layout(rect=(0, 0, 1, 0.86)); fig.savefig(R + "2_negative_share_by_month.png"); plt.close(fig)

# 3. Emirates: negative share by MT's topics
t = pd.read_csv("mt_topics.csv", encoding="utf-8-sig", low_memory=False)[["brand", "id", "topic", "topic_label"]]
j = opinion.merge(t, on=["brand", "id"], how="left", validate="one_to_one")
print("opinions without a topic row:", int(j["topic"].isna().sum()), "of", len(j))
tt = j[j["topic"] >= 0].groupby(["brand", "topic", "topic_label"])["neg"].agg(negatives="sum", texts="size", negative_share="mean").reset_index()
tt["name"] = tt["topic"].map(TOPICS); tt.round(3).to_csv(R + "3_negative_share_by_topic.csv", index=False, encoding="utf-8-sig")
e = tt[(tt["brand"] == "Emirates") & (tt["texts"] >= 50)].sort_values("negative_share").tail(12)
avg = opinion[opinion["brand"] == "Emirates"]["neg"].mean() * 100
fig, ax = plt.subplots(figsize=(9, 5.6))
ax.barh(e["name"], e["negative_share"] * 100, color=NEG, height=0.62)
for y, r in enumerate(e.itertuples()):
    ax.text(r.negative_share * 100 + 1, y, f"{r.negative_share:.0%}", va="center", fontweight="bold", bbox={"fc": "white", "ec": "none", "pad": 1}, zorder=5)
    ax.text(118, y, f"{r.negatives} of {r.texts:,}", va="center", ha="right", color=SOFT)
ax.axvline(avg, color=INK, lw=1, ls=(0, (4, 3))); ax.text(avg + 0.8, len(e) - 0.35, f"Emirates average {avg:.0f}%", color=SOFT, fontsize=9)
ax.set_xlim(0, 118); ax.set_xticks([]); ax.set_ylim(-0.6, len(e) + 0.1); ax.spines[["bottom", "left"]].set_visible(False); ax.tick_params(length=0)
head(fig, "The Emirates app gets the most complaints", "Share of negative texts per topic (comments, replies and app reviews). Topics by Mariam (MT) with at least 50 Emirates texts.", 0.925)
fig.tight_layout(rect=(0, 0, 1, 0.9)); fig.savefig(R + "3_emirates_complaints_by_topic.png"); plt.close(fig)

# 4. alerts timeline
fig, axes = plt.subplots(3, 1, figsize=(11, 7.4), sharex=True, sharey=True)
MARK = {"HIGH": ("#ec4647", "D"), "WATCH": ("#f2a600", "o"), "one channel": ("#9c9c9c", "x")}
for ax, (b, col) in zip(axes, BRANDS.items()):
    g = social[(social["brand"] == b) & (social["date"] >= "2026-05-26")].groupby("date")["neg"].agg(["sum", "size"]).asfreq("D", fill_value=0).rolling(7).sum()
    ax.plot(g.index, (g["sum"] / g["size"] * 100).where(g["size"] >= 10), color=col, lw=2)
    for i, r in enumerate(events[events["brand"] == b].itertuples()):
        c, k = MARK[r.level]
        ax.axvspan(r.event_start - pd.Timedelta(hours=12), r.event_end + pd.Timedelta(hours=12), color=c, alpha=0.18, lw=0)
        ax.plot(r.to, 86, k, color=c, ms=8, mew=2); ax.text(r.to, 103, f"{r.group}: {r.negatives}/{r.texts}", ha="center", va="bottom", fontsize=8.5, color=INK)
    ax.axvline(pd.Timestamp("2026-12-07"), color=SOFT, lw=1.2, ls=":")
    ax.set_title(b, pad=14); ax.set_ylim(0, 116); ax.set_yticks([0, 50, 100], ["0%", "50%", "100%"]); ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False); ax.tick_params(length=0); ax.set_xlim(pd.Timestamp("2026-06-01"), pd.Timestamp("2026-12-18"))
axes[-1].set_xticks(pd.date_range("2026-06-01", "2026-12-01", freq="MS"), ["Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"])
fig.legend([plt.Line2D([], [], marker=k, color=c, ls="", ms=8, mew=2) for c, k in MARK.values()], ["HIGH alert", "WATCH alert", "One channel only (not an alert)"],
           loc="lower center", ncol=3, frameon=False)
head(fig, "Reputation alerts tested on past data, June to December 2026", "Line: negative share of YouTube comments over the last 7 days. Marks: unusual periods (negative / all texts).\nDates are when texts were written. Collection started on 7 December (dotted line), so earlier alerts were found afterwards, not live.", 0.945)
fig.tight_layout(rect=(0, 0.04, 1, 0.905)); fig.savefig(R + "4_alerts_timeline.png"); plt.close(fig)
print(pd.concat(rows).round(1).to_string()); print(e[["name", "negatives", "texts", "negative_share"]].to_string())
print(mon[mon["size"] >= 50].sort_values("mean").groupby("brand").tail(2).to_string())
