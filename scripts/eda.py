"""Exploratory data analysis: figures in reports/figures/ and a summary in reports/eda_summary.md (task 7).

    python scripts/eda.py

Figures (PNG, 200 dpi):
    funnel.png                    rows left after each preprocessing step, per brand
    mentions_by_brand_source.png  clean mentions per brand, split by source
    mentions_over_time.png        mentions per week (posting date) per brand + collection days
    language_share.png            Arabic / English / mixed share per brand
    text_length.png               token counts with the chosen max_len marked (3 datasets)
    top_tokens.png                most frequent English words per brand (stopwords removed)
    label_distribution.png        Skytrax labels per split, app-review labels per language
Colours: a fixed categorical order (brand 1-3, sources 1-5) validated for colour-blind
separation; every bar carries its number, and the summary has the same numbers as tables.
Arabic tokens are listed in the summary only: matplotlib cannot shape Arabic script without
extra libraries, so a figure would show the letters disconnected and reversed.
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")                       # draw to files, no window
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from smm.config import ROOT  # noqa: E402
from smm.datasets import model_tokens  # noqa: E402
from smm.stats import FUNNEL_HEADERS  # noqa: E402

FIG = ROOT / "reports" / "figures"
BRANDS = ["Emirates", "Qatar Airways", "Etihad"]
SOURCES = ["youtube", "google_play", "app_store", "news_rss", "newsapi"]
# Reference palette (categorical slots in fixed order), text inks and chart chrome.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
BRAND_COLOR = dict(zip(BRANDS, SERIES))
SOURCE_COLOR = dict(zip(SOURCES, SERIES))
LANG_COLOR = {"en": SERIES[0], "ar": SERIES[1], "mixed": SERIES[2]}
LABEL_COLOR = {"negative": "#ec4647", "neutral": "#c2c2c2", "positive": "#257de0"}   # diverging pair
TEXT, TEXT_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
GAP = {"edgecolor": "white", "linewidth": 1.5}          # surface gap between adjacent fills

plt.rcParams.update({"font.size": 9, "text.color": TEXT, "axes.labelcolor": TEXT_2, "axes.edgecolor": AXIS,
                     "xtick.color": TEXT_2, "ytick.color": TEXT_2, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titlesize": 10, "axes.titleweight": "bold",
                     "axes.titlelocation": "left", "figure.dpi": 100, "savefig.dpi": 200,
                     "savefig.bbox": "tight", "legend.frameon": False})


def read(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, encoding="utf-8-sig", keep_default_na=False, low_memory=False)


def grid(ax, axis="x") -> None:
    ax.grid(axis=axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def save(fig, name: str) -> str:
    fig.savefig(FIG / name, facecolor="white")
    plt.close(fig)
    return name


# ---- figures --------------------------------------------------------------------------------

def fig_funnel(funnel: dict) -> tuple[str, pd.DataFrame]:
    steps = list(FUNNEL_HEADERS)
    table = pd.DataFrame({b: [sum(src[s] for src in funnel[b].values()) for s in steps] for b in BRANDS},
                         index=[FUNNEL_HEADERS[s] for s in steps])
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.2))
    for ax, brand in zip(axes, BRANDS):
        values = table[brand].to_numpy()
        top = values.max()                # own scale per brand: the shape of the drop is what matters
        y = np.arange(len(steps))[::-1]
        ax.barh(y, values, height=0.6, color=BRAND_COLOR[brand])
        for yi, v in zip(y, values):
            ax.text(v + top * 0.02, yi, f"{v:,}", va="center", fontsize=8, color=TEXT)
        ax.set_yticks(y, table.index if ax is axes[0] else [""] * len(y))
        unique = values[1]
        ax.set_title(f"{brand}: {values[-1] / unique:.0%} of unique posts kept", fontsize=9)
        grid(ax)
        ax.set_xlim(0, top * 1.3)
        ax.xaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter("{x:,.0f}"))
        ax.locator_params(axis="x", nbins=4)
    axes[1].set_xlabel("rows")
    fig.suptitle("Data funnel: rows left after each preprocessing step", x=0.01, y=1.05, ha="left",
                 fontweight="bold", fontsize=11)
    fig.text(0.01, -0.06, "Raw records include the same post collected again by later daily runs; "
             "the share kept is measured against unique posts.", fontsize=8, color=TEXT_2)
    return save(fig, "funnel.png"), table


def fig_brand_source(m: pd.DataFrame) -> tuple[str, pd.DataFrame]:
    table = pd.crosstab(m["brand"], m["source"]).reindex(index=BRANDS, columns=SOURCES, fill_value=0)
    fig, ax = plt.subplots(figsize=(9, 2.8))
    left = np.zeros(len(BRANDS))
    y = np.arange(len(BRANDS))[::-1]
    for src in SOURCES:
        vals = table[src].to_numpy()
        ax.barh(y, vals, left=left, height=0.55, color=SOURCE_COLOR[src], label=src, **GAP)
        for yi, l, v in zip(y, left, vals):
            if v > table.to_numpy().sum(axis=1).max() * 0.06:            # label only segments wide enough
                ax.text(l + v / 2, yi, f"{v:,}", ha="center", va="center", fontsize=8, color=TEXT)
        left += vals
    for yi, total in zip(y, left):
        ax.text(total + 80, yi, f"{int(total):,}", va="center", fontsize=8, color=TEXT, fontweight="bold")
    ax.set_yticks(y, BRANDS)
    ax.set_xlabel("clean mentions")
    ax.set_xlim(0, left.max() * 1.1)
    grid(ax)
    ax.legend(ncol=5, loc="upper left", bbox_to_anchor=(0, -0.22), fontsize=8)
    ax.set_title("Clean mentions per brand and source (sampled counts, not share of voice)")
    return save(fig, "mentions_by_brand_source.png"), table


def fig_over_time(m: pd.DataFrame) -> tuple[str, pd.DataFrame]:
    d = m.assign(day=pd.to_datetime(m["created_at"].str[:10]))
    weekly = (d.groupby([pd.Grouper(key="day", freq="W-MON", label="left", closed="left"), "brand"])
              .size().unstack(fill_value=0).reindex(columns=BRANDS, fill_value=0))
    collected = d["collected_at"].str[:10].value_counts().sort_index()
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(11, 3.2), gridspec_kw={"width_ratios": [4, 1]})
    for b in BRANDS:
        ax.plot(weekly.index, weekly[b], color=BRAND_COLOR[b], linewidth=2, label=b)
    ax.set_ylabel("mentions per week (posting date)")
    ax.set_title("Mentions over time by posting date (weekly)")
    ax.legend(loc="upper left", fontsize=8)
    grid(ax, "y")
    ax2.bar(range(len(collected)), collected.to_numpy(), color=SERIES[0], width=0.6)
    for i, v in enumerate(collected.to_numpy()):
        ax2.text(i, v, f"{v:,}", ha="center", va="bottom", fontsize=8)
    ax2.set_xticks(range(len(collected)), [c[5:] for c in collected.index], fontsize=8)
    ax2.set_title("First collected, by day")
    grid(ax2, "y")
    return save(fig, "mentions_over_time.png"), weekly


def fig_language(m: pd.DataFrame) -> tuple[str, pd.DataFrame]:
    share = pd.crosstab(m["brand"], m["lang"], normalize="index").reindex(index=BRANDS, fill_value=0)
    share = share.reindex(columns=[c for c in ("en", "ar", "mixed") if c in share.columns])
    counts = pd.crosstab(m["brand"], m["lang"]).reindex(index=BRANDS, columns=share.columns, fill_value=0)
    fig, ax = plt.subplots(figsize=(9, 2.6))
    y = np.arange(len(BRANDS))[::-1]
    left = np.zeros(len(BRANDS))
    names = {"en": "English", "ar": "Arabic", "mixed": "Mixed"}
    for lang in share.columns:
        vals = share[lang].to_numpy()
        ax.barh(y, vals, left=left, height=0.55, color=LANG_COLOR[lang], label=names[lang], **GAP)
        for yi, l, v in zip(y, left, vals):
            if v > 0.04:
                ax.text(l + v / 2, yi, f"{v:.1%}", ha="center", va="center", fontsize=8)
        left += vals
    ax.set_yticks(y, BRANDS)
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    grid(ax)
    ax.legend(ncol=3, loc="upper left", bbox_to_anchor=(0, -0.2), fontsize=8)
    ax.set_title("Language share of clean mentions per brand")
    return save(fig, "language_share.png"), counts


def fig_lengths(datasets: dict) -> tuple[str, dict]:
    fig, axes = plt.subplots(1, len(datasets), figsize=(11, 3))
    info = {}
    for ax, (name, (df, max_len)) in zip(axes, datasets.items()):
        lengths = df.loc[df["split"] == "train", "text_clean"].map(lambda t: len(model_tokens(t)))
        cap = int(np.percentile(lengths, 99.5))
        ax.hist(lengths.clip(upper=cap), bins=40, color=SERIES[0], **GAP)
        ax.axvline(max_len, color=TEXT, linewidth=1.2, linestyle="--")
        covered = (lengths <= max_len).mean()
        ax.text(max_len, ax.get_ylim()[1] * 0.92, f" max_len = {max_len}\n {covered:.0%} of texts fit",
                fontsize=8, va="top")
        ax.set_title(name)
        ax.set_xlabel("tokens per text (train split)")
        grid(ax, "y")
        info[name] = {"max_len": str(max_len), "share fitting": f"{covered:.1%}",
                      "median": f"{lengths.median():g}", "p95": f"{np.percentile(lengths, 95):.1f}"}
    axes[0].set_ylabel("texts")
    fig.suptitle("Text length and the chosen max_len (95th percentile of train)", x=0.01, y=1.06, ha="left",
                 fontweight="bold", fontsize=11)
    return save(fig, "text_length.png"), info


def fig_top_tokens(m: pd.DataFrame, n: int = 15) -> tuple[str, dict, dict]:
    top_en, top_ar = {}, {}
    fig, axes = plt.subplots(1, 3, figsize=(11, 4))
    for ax, brand in zip(axes, BRANDS):
        sub = m[m["brand"] == brand]
        top_en[brand] = Counter(t for x in sub.loc[sub["lang"] == "en", "tokens_nostop"] for t in x.split()).most_common(n)
        top_ar[brand] = Counter(t for x in sub.loc[sub["lang"] == "ar", "tokens_nostop"] for t in x.split()).most_common(n)
        words, counts = zip(*top_en[brand][::-1])
        ax.barh(range(n), counts, height=0.6, color=BRAND_COLOR[brand])
        for i, c in enumerate(counts):
            ax.text(c, i, f" {c:,}", va="center", fontsize=7)
        ax.set_yticks(range(n), words, fontsize=8)
        ax.set_title(brand)
        ax.set_xlim(0, max(counts) * 1.2)
        grid(ax)
    fig.suptitle("Most frequent English words per brand (stopwords and brand names removed)", x=0.01,
                 ha="left", fontweight="bold", fontsize=11)
    return save(fig, "top_tokens.png"), top_en, top_ar


def _stacked_share(ax, table: pd.DataFrame, title: str) -> None:
    share = table.div(table.sum(axis=1), axis=0)
    y = np.arange(len(share))[::-1]
    left = np.zeros(len(share))
    for lab in ("negative", "neutral", "positive"):
        vals = share[lab].to_numpy()
        ax.barh(y, vals, left=left, height=0.55, color=LABEL_COLOR[lab], label=lab, **GAP)
        for yi, l, v, c in zip(y, left, vals, table[lab].to_numpy()):
            if v > 0.06:
                ax.text(l + v / 2, yi, f"{v:.0%}\n({c})", ha="center", va="center", fontsize=7)
        left += vals
    ax.set_yticks(y, [f"{i} (n={int(t)})" for i, t in zip(share.index, table.sum(axis=1))])
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_title(title)
    grid(ax)


def fig_labels(sky: pd.DataFrame, app: pd.DataFrame) -> tuple[str, pd.DataFrame, pd.DataFrame]:
    s = pd.crosstab(sky["split"], sky["label"]).reindex(["train", "val", "test"])
    a = pd.crosstab(app["lang"], app["label"]).reindex([l for l in ("en", "ar", "mixed") if l in set(app["lang"])])
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 2.8), gridspec_kw={"wspace": 0.35})
    _stacked_share(ax1, s, "Skytrax reviews: label per split")
    _stacked_share(ax2, a, "App-store reviews: label per language")
    ax1.legend(ncol=3, loc="upper left", bbox_to_anchor=(0, -0.2), fontsize=8)
    return save(fig, "label_distribution.png"), s, a


# ---- summary -------------------------------------------------------------------------------

def md_table(df: pd.DataFrame) -> str:
    df = df.copy()
    head = "| " + " | ".join([df.index.name or ""] + [str(c) for c in df.columns]) + " |"
    sep = "|" + "---|" * (len(df.columns) + 1)
    rows = ["| " + " | ".join([str(i)] + [f"{v:,}" if isinstance(v, (int, np.integer)) else str(v) for v in r]) + " |"
            for i, r in zip(df.index, df.to_numpy())]
    return "\n".join([head, sep, *rows]) + "\n"


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    m = read(ROOT / "data" / "processed" / "mentions.csv")
    sky = read(ROOT / "data" / "labelled" / "skytrax_reviews.csv")
    app = read(ROOT / "data" / "labelled" / "appstore_reviews_labelled.csv")
    report = json.loads((ROOT / "reports" / "preprocessing_report.json").read_text(encoding="utf-8"))
    max_len = {n: json.loads((ROOT / "data" / "model_ready" / n / "info.json").read_text())["max_len"]
               for n in ("mentions", "skytrax", "appstore")}

    f1, funnel = fig_funnel(report["preprocessing"]["funnel"])
    f2, brand_source = fig_brand_source(m)
    f3, weekly = fig_over_time(m)
    f4, langs = fig_language(m)
    f5, lengths = fig_lengths({"Mentions": (m, max_len["mentions"]), "Skytrax reviews": (sky, max_len["skytrax"]),
                               "App-store reviews": (app, max_len["appstore"])})
    f6, top_en, top_ar = fig_top_tokens(m)
    f7, sky_labels, app_labels = fig_labels(sky, app)

    st = m["source_type"].value_counts()
    ar_share = (m["lang"] == "ar").groupby(m["brand"]).mean().reindex(BRANDS)
    arabic_text = ", ".join(f"{b} {v:.1%}" for b, v in ar_share.items())
    creators = m["extra"].str.contains('"is_creator": true').sum()
    lines = [
        "# Exploratory data analysis\n",
        f"Generated by `scripts/eda.py` from `data/processed/mentions.csv` ({len(m):,} clean mentions, "
        f"posted {m['created_at'].min()[:10]} to {m['created_at'].max()[:10]}), "
        f"`data/labelled/skytrax_reviews.csv` ({len(sky):,}) and "
        f"`data/labelled/appstore_reviews_labelled.csv` ({len(app):,}). Figures are in `reports/figures/`.\n",
        "## Key observations\n",
        f"- **Source imbalance:** YouTube gives {st.get('comment', 0) + st.get('reply', 0):,} of the "
        f"{len(m):,} rows (comments and replies), app reviews {st.get('review', 0):,}, news only "
        f"{st.get('news', 0):,}. Topic and sentiment results are dominated by YouTube audiences "
        "unless they are reported per source.",
        f"- **Creator comments:** {creators:,} rows are written by the video's own channel "
        "(`is_creator` in `extra`); filter them out when measuring the audience.",
        f"- **Arabic is a minority** in every brand: {arabic_text}. Arabic results will have wide "
        "error margins.",
        "- **Raw counts are samples**, capped per search: do not read the brand bars as share of voice "
        "(use `brand_metrics.csv`).",
        f"- **max_len** (95th percentile of train token counts): mentions {max_len['mentions']}, "
        f"Skytrax {max_len['skytrax']}, app reviews {max_len['appstore']}.",
        "- **Labels are imbalanced:** neutral is ~14% of Skytrax and ~4% of app reviews.\n",
        f"## Data funnel\n\n![funnel](figures/{f1})\n", md_table(funnel.rename_axis("Step")),
        f"## Mentions per brand and source\n\n![brand and source](figures/{f2})\n",
        md_table(brand_source.rename_axis("Brand")),
        "## Mentions per source type\n", md_table(st.rename_axis("Source type").to_frame("rows")),
        f"## Mentions over time\n\n![over time](figures/{f3})\n",
        "Weekly counts by posting date. The collection started on 7 December 2026, so older weeks "
        "only contain what the sources still return (YouTube videos found by relevance, the newest "
        "500 App Store reviews per country, ...): the curve shows what was collected, not how "
        "discussion changed over time. The daily collection builds the real time series from now on.\n",
        md_table(weekly.tail(8).rename_axis("Week starting").rename(index=lambda d: str(d)[:10])),
        f"## Language share\n\n![language](figures/{f4})\n", md_table(langs.rename_axis("Brand")),
        f"## Text length\n\n![length](figures/{f5})\n",
        md_table(pd.DataFrame(lengths).T.rename_axis("Dataset")),
        f"## Top words\n\n![top tokens](figures/{f6})\n",
        "English (figure) and Arabic (below; matplotlib cannot draw Arabic script without extra "
        "libraries) top words per brand, stopwords and brand names removed:\n",
    ]
    for b in BRANDS:
        lines.append(f"- **{b}**, Arabic: " + ", ".join(f"{w} ({c})" for w, c in top_ar[b]))
    lines += ["", f"## Label distribution\n\n![labels](figures/{f7})\n",
              md_table(sky_labels.rename_axis("Skytrax split")), md_table(app_labels.rename_axis("App reviews, language"))]
    (ROOT / "reports" / "eda_summary.md").write_text("\n".join(lines), encoding="utf-8")
    print("Saved", ", ".join([f1, f2, f3, f4, f5, f6, f7]), "and reports/eda_summary.md")


if __name__ == "__main__":
    main()
