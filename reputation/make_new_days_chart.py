"""Chart for the test on new days (MI). Run after sentiment_alerts.py: python make_new_days_chart.py"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from sentiment_alerts import BASE_DAYS, prepare

R, START, END = "results_new_days/", pd.Timestamp("2026-12-14"), pd.Timestamp("2026-12-21")
NEG, REST, INK, SOFT, GRID = "#ec4647", "#d9d9d9", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 10, "text.color": INK, "xtick.color": SOFT, "ytick.color": SOFT,
                     "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
                     "axes.titlelocation": "left", "axes.titlesize": 11, "axes.titleweight": "bold"})

d = prepare(pd.read_csv(R + "mentions_final_sentiment.csv", encoding="utf-8-sig", low_memory=False))
d = d[d["kind"].isin(["comment", "reply"])]
events = pd.read_csv(R + "alerts.csv", encoding="utf-8-sig", parse_dates=["from", "to"])
days = pd.date_range(START, END)
fig, axes = plt.subplots(3, 1, figsize=(10, 7.6), sharex=True, sharey=True)
for ax, brand in zip(axes, ["Emirates", "Qatar Airways", "Etihad"]):
    g = d[d["brand"] == brand]
    t = g.groupby("date")["neg"].agg(["sum", "size"]).reindex(days, fill_value=0)
    normal = g[(g["date"] < START) & (g["date"] >= START - pd.Timedelta(days=BASE_DAYS))]["neg"].mean()
    ax.bar(range(len(days)), t["sum"], color=NEG, width=0.6, label="negative")
    ax.bar(range(len(days)), t["size"] - t["sum"], bottom=t["sum"], color=REST, width=0.6, edgecolor="white", linewidth=1.5, label="neutral or positive")
    for i, r in enumerate(t.rename(columns={"sum": "neg", "size": "n"}).itertuples()):
        if r.n:
            ax.text(i, r.n + 3, f"{r.neg}/{r.n}" + (f" ({r.neg / r.n:.0%})" if r.n >= 10 else ""), ha="center", fontsize=9)
    for e in events[(events["brand"] == brand) & (events["group"] == "social")].itertuples():
        i = (e.to - START).days
        what = f"One channel only, not an alert:\n{e.top_channel_share:.0%} from {e.top_channel}" if e.level == "one channel" else f"{e.level} alert"
        ax.annotate(what, (i - 0.32, e.texts * 0.8), xytext=(i - 1.1, e.texts * 0.8), ha="right", va="center", fontweight="bold",
                    arrowprops={"arrowstyle": "-", "color": SOFT})
    ax.set_title(f"{brand}   (normal level: {normal:.0%} negative)"); ax.set_ylim(0, 150); ax.set_yticks([0, 50, 100])
    ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True); ax.tick_params(length=0)
axes[-1].set_xticks(range(len(days)), [f"{x.day} Dec" for x in days])
real = events["level"].isin(["HIGH", "WATCH"]).sum()
fig.suptitle(f"New days, 14-21 December 2026: {real or 'no'} real alert{'s' if real > 1 else ''}", x=0.01, y=0.985, ha="left", fontsize=14, fontweight="bold")
fig.text(0.01, 0.94, "YouTube comments and replies per day: negative out of all. Percentages are shown for days with 10 or more texts.\n"
         "Normal level = the 28 days before 14 December. News and app reviews had no unusual period.", va="top", color=SOFT, fontsize=9.5)
fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False)
fig.tight_layout(rect=(0, 0.04, 1, 0.89)); fig.savefig(R + "5_new_days.png", dpi=160)
