"""Task 7: every EDA figure function runs on a tiny hand-made dataset and writes a PNG."""
import importlib.util
from pathlib import Path

import pandas as pd
import pytest

pytest.importorskip("matplotlib")

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "eda.py"
spec = importlib.util.spec_from_file_location("eda", SCRIPT)
eda = importlib.util.module_from_spec(spec)
spec.loader.exec_module(eda)


@pytest.fixture
def out(tmp_path, monkeypatch):
    monkeypatch.setattr(eda, "FIG", tmp_path)
    return tmp_path


def mentions():
    rows = []
    for i, brand in enumerate(eda.BRANDS):
        for j, src in enumerate(eda.SOURCES):
            rows.append({"brand": brand, "source": src, "lang": "ar" if j == 0 else "en",
                         "created_at": f"2026-11-{10 + j:02d}T10:00:00+00:00",
                         "collected_at": f"2026-12-0{7 + (i + j) % 2}T06:00:00+00:00",
                         "text_clean": "great flight and friendly crew " * (j + 1), "split": "train",
                         "tokens_nostop": "great flight friendly crew", "source_type": "comment"})
    return pd.DataFrame(rows)


def labelled():
    return pd.DataFrame({"split": ["train", "val", "test"] * 3, "lang": ["en"] * 6 + ["ar"] * 3,
                         "label": ["negative"] * 3 + ["neutral"] * 3 + ["positive"] * 3,
                         "text_clean": ["ok"] * 9})


def test_funnel_figure_and_table(out):
    steps = list(eda.FUNNEL_HEADERS)
    funnel = {b: {"youtube": dict(zip(steps, [100, 50, 40, 30, 25])),
                  "news_rss": dict(zip(steps, [10, 8, 6, 5, 5]))} for b in eda.BRANDS}
    name, table = eda.fig_funnel(funnel)
    assert (out / name).stat().st_size > 0
    assert table["Emirates"].tolist() == [110, 58, 46, 35, 30]       # summed over sources


def test_mention_figures(out):
    m = mentions()
    for fn in (eda.fig_brand_source, eda.fig_over_time, eda.fig_language):
        name, table = fn(m)
        assert (out / name).exists() and len(table) > 0
    name, table = eda.fig_brand_source(m)
    assert table.loc["Etihad"].sum() == len(eda.SOURCES)


def test_length_tokens_and_labels(out):
    m, lab = mentions(), labelled()
    name, info = eda.fig_lengths({"A": (m, 10), "B": (lab, 1), "C": (lab, 1)})
    assert (out / name).exists() and info["B"]["share fitting"] == "100.0%"
    name, top_en, _ = eda.fig_top_tokens(m, n=3)
    assert (out / name).exists() and top_en["Emirates"][0][1] == 4
    name, sky, app = eda.fig_labels(lab, lab)
    assert (out / name).exists() and sky.to_numpy().sum() == 9


def test_md_table():
    t = eda.md_table(pd.DataFrame({"x": [1200]}, index=pd.Index(["a"], name="k")))
    assert t.splitlines() == ["| k | x |", "|---|---|", "| a | 1,200 |"]
