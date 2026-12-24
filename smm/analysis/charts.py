"""Matplotlib figures (PNG) for the report and the slides.

One blue for single-series bars, a one-hue blue ramp for the heatmap, fixed
categorical colors for the few multi-series charts, light grid, gray axes.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

BLUE = "#257de0"
SERIES = ["#257de0", "#f47230", "#00b894", "#6a4ce2"]  # validated categorical slots 1, 2, 3, 7
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
BLUES = LinearSegmentedColormap.from_list(
    "blues", ["#f5f9ff", "#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])

# Preferred fonts, first match wins per glyph: Segoe UI + Tahoma (Arabic) on Windows; on Linux
# (Kaggle) neither exists and DejaVu Sans, which matplotlib ships and which covers Arabic, is used.
FONT_PREFERENCE = ["Segoe UI", "Tahoma", "Noto Sans", "Noto Sans Arabic", "DejaVu Sans"]


def available_fonts(preferred: list[str], installed: set[str] | None = None) -> list[str]:
    """The preferred fonts that are installed, in order (always ending with DejaVu Sans), so
    matplotlib does not log "font family not found" for each missing one."""
    if installed is None:
        from matplotlib import font_manager
        installed = {f.name for f in font_manager.fontManager.ttflist}
    out = [f for f in preferred if f in installed]
    return out if "DejaVu Sans" in out else out + ["DejaVu Sans"]


plt.rcParams.update({
    "font.family": available_fonts(FONT_PREFERENCE),
    "font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": MUTED, "xtick.color": MUTED,
    "ytick.color": MUTED, "text.color": TEXT, "axes.titlesize": 12, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "figure.dpi": 150, "savefig.bbox": "tight",
})


def _shape_arabic(s: str) -> str:
    """Matplotlib draws Arabic letters unjoined and left-to-right; fix it when the helpers exist.

    Ligatures are switched off: the reshaper would turn "الله" into one character (U+FDF2) that
    DejaVu Sans lacks (drawn as a box on Kaggle); the joined single letters render everywhere.
    """
    if not any("؀" <= c <= "ۿ" for c in s):
        return s
    try:
        import arabic_reshaper
        from bidi.algorithm import get_display
        reshaper = arabic_reshaper.ArabicReshaper(configuration={"support_ligatures": False})
        return get_display(reshaper.reshape(s))
    except ImportError:
        return s


def _wrap_label(s: str, width: int = 38, lines: int = 2) -> str:
    """A long label on up to `lines` lines instead of cut off ("T14: business class, class business,
    class experience"); only a label longer than that ends with "…". Each line is shaped on its own,
    so Arabic words keep their order within the line."""
    import textwrap

    parts = textwrap.wrap(str(s), width=width) or [""]
    if len(parts) > lines:
        parts = parts[:lines]
        parts[-1] = parts[-1][:width - 1].rstrip(" ,") + "…"
    return "\n".join(_shape_arabic(p) for p in parts)


def _save(fig, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


def hbar(series: pd.Series, title: str, xlabel: str, path: Path, color: str = BLUE) -> Path:
    s = series.iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 0.38 * len(s) + 1.2))
    ax.barh([_shape_arabic(str(i)) for i in s.index], s.values, color=color, height=0.65)
    for y, v in enumerate(s.values):
        ax.text(v, y, f" {v:,.0f}", va="center", fontsize=9, color=MUTED)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.grid(axis="y", visible=False)
    ax.margins(x=0.08)
    return _save(fig, path)


def hour_bars(counts: pd.Series, title: str, path: Path, utc_offset: int = 4) -> Path:
    fig, ax = plt.subplots(figsize=(9, 3.4))
    ax.bar(counts.index, counts.values, color=BLUE, width=0.75)
    ax.set_xticks(range(0, 24, 2))
    ax.set_xticklabels([f"{h:02d}\n{(h + utc_offset) % 24:02d}" for h in range(0, 24, 2)])
    ax.set_xlabel(f"Hour of day (top: UTC, bottom: UTC+{utc_offset} Dubai)")
    ax.set_ylabel("Audience comments")
    ax.set_title(title)
    ax.grid(axis="x", visible=False)
    return _save(fig, path)


def heatmap(matrix: pd.DataFrame, title: str, path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(10, 3.6))
    im = ax.imshow(matrix.values, cmap=BLUES, aspect="auto")
    ax.set_yticks(range(len(matrix.index)), [d[:3] for d in matrix.index])
    ax.set_xticks(range(0, 24, 2), [f"{h:02d}" for h in range(0, 24, 2)])
    ax.set_xlabel("Hour of day (UTC)")
    ax.set_title(title)
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01)
    cb.set_label("Comments", color=MUTED)
    cb.outline.set_visible(False)
    return _save(fig, path)


def topic_share_heatmap(matrix: pd.DataFrame, title: str, path: Path, row_scale: bool = False) -> Path:
    """Topics (rows) x airlines (columns); each cell = % of that airline's mentions in the topic.

    row_scale: colour each row relative to its highest cell (the numbers stay the shares), so one
    large topic does not wash out the others and the leading airline of every topic stands out.
    """
    labels = [_wrap_label(i) for i in matrix.index]
    row = 0.42 if any("\n" in lb for lb in labels) else 0.32   # room for two-line labels
    fig, ax = plt.subplots(figsize=(7.5, row * len(matrix.index) + 1.6))
    colours = matrix.values.astype(float)
    if row_scale and colours.size:
        top = colours.max(axis=1, keepdims=True)
        colours = np.divide(colours, top, out=np.zeros_like(colours), where=top > 0)
    im = ax.imshow(colours, cmap=BLUES, aspect="auto")
    ax.set_yticks(range(len(matrix.index)), labels, fontsize=8)
    ax.set_xticks(range(len(matrix.columns)), list(matrix.columns))
    ax.xaxis.tick_top()
    vmax = float(colours.max()) if colours.size else 0.0
    for y in range(matrix.shape[0]):
        for x in range(matrix.shape[1]):
            v = float(matrix.iat[y, x])
            ax.text(x, y, f"{v:.1f}", ha="center", va="center", fontsize=7,
                    color="white" if colours[y, x] > 0.6 * vmax else TEXT)
    ax.set_title(title, pad=24)
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cb.set_label("colour: share / the topic's highest share" if row_scale else "% of the airline's mentions",
                 color=MUTED)
    cb.outline.set_visible(False)
    return _save(fig, path)


def lines(table: pd.DataFrame, title: str, ylabel: str, path: Path) -> Path:
    """One line per column (at most 4), with a legend and the series name at the line's end."""
    fig, ax = plt.subplots(figsize=(9, 3.6))
    x = range(len(table.index))
    for i, col in enumerate(table.columns[:4]):
        ax.plot(x, table[col].values, color=SERIES[i], linewidth=2, marker="o", markersize=4, label=col)
        ax.annotate(f" {col}", (len(table.index) - 1, table[col].values[-1]), color=TEXT, fontsize=9,
                    va="center")
    step = max(1, len(table.index) // 12)
    ax.set_xticks(list(x)[::step], list(table.index)[::step], rotation=45, ha="right")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(frameon=False, loc="upper left")
    ax.margins(x=0.08)
    return _save(fig, path)


def coherence_sweep(ks: list[int], cv: list[float], bertopic_cv: float, path: Path,
                    xlabel: str = "Number of LDA topics (k)", ylabel: str = "Coherence c_v (higher is better)") -> Path:
    fig, ax = plt.subplots(figsize=(7, 3.4))
    ax.plot(ks, cv, color=BLUE, linewidth=2, marker="o", markersize=6, label="LDA (by number of topics)")
    ax.axhline(bertopic_cv, color=SERIES[1], linewidth=2, linestyle="--", label="BERTopic")
    ax.annotate(f"BERTopic {bertopic_cv:.3f}", (ks[0], bertopic_cv), xytext=(0, 6),
                textcoords="offset points", fontsize=9, color=TEXT)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title("Topic coherence: BERTopic vs LDA")
    ax.legend(frameon=False, loc="lower right")
    return _save(fig, path)


def entity_panels(top: pd.DataFrame, path: Path, n: int = 8,
                  title: str = "Most mentioned entities (mentions containing each)") -> Path:
    """Small multiples: the most mentioned entities of each type, one panel per type."""
    types = [t for t in ["PRODUCT", "LOC", "ORG", "PER"] if t in set(top["type"])]
    if not types:  # nothing to draw (e.g. an airline with no entities)
        return path
    names = {"PRODUCT": "Products & services", "LOC": "Places", "ORG": "Organizations", "PER": "People"}
    fig, axes = plt.subplots(1, len(types), figsize=(3.6 * len(types), 3.8), squeeze=False)
    for ax, t in zip(axes[0], types):
        d = top[top["type"] == t].head(n).iloc[::-1]
        ax.barh([_shape_arabic(e)[:22] for e in d["entity"]], d["mentions"], color=BLUE, height=0.65)
        ax.set_title(names[t], fontsize=11)
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="y", labelsize=8.5)
    fig.suptitle(title, x=0.01, ha="left",
                 fontweight="bold", fontsize=12)
    fig.tight_layout()
    return _save(fig, path)
