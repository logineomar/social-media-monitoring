"""Render DataFrames as Markdown tables (no extra dependency)."""
from __future__ import annotations

import pandas as pd


def md_table(df: pd.DataFrame, max_rows: int = 30) -> str:
    d = df.head(max_rows).copy()
    for c in d.columns:
        d[c] = d[c].map(lambda v: f"{v:g}" if isinstance(v, float) else str(v).replace("|", "/").replace("\n", " "))
    head = "| " + " | ".join(map(str, d.columns)) + " |\n|" + "---|" * len(d.columns) + "\n"
    return head + "\n".join("| " + " | ".join(r) + " |" for r in d.values.tolist()) + "\n"
