"""Load the cleaned mentions into a pandas DataFrame ready for analysis."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from smm.storage import load_jsonl


def load_mentions(path: str | Path) -> pd.DataFrame:
    """Read mentions.jsonl (tokens stay lists, `extra` stays a dict) and add time columns.

    Times are UTC, as collected. `video_id` groups YouTube comments with the video
    they were written under, which is the closest thing to a "post" the audience reacts to.
    """
    return prepare(pd.DataFrame(load_jsonl(path)))


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["created_at"] = pd.to_datetime(df["created_at"], utc=True, errors="coerce")
    df["engagement"] = pd.to_numeric(df.get("engagement", 0), errors="coerce").fillna(0).astype(int)
    df["hour"] = df["created_at"].dt.hour
    df["weekday"] = df["created_at"].dt.day_name()
    df["month"] = df["created_at"].dt.strftime("%Y-%m")
    extra = df["extra"] if "extra" in df else pd.Series([{}] * len(df), index=df.index)
    parent = extra.map(lambda e: e.get("parent_video_id") if isinstance(e, dict) else None)
    df["video_id"] = parent.where(parent.notna(), df["id"].where(df["kind"] == "video"))
    for col in ("tokens", "tokens_nostop"):
        if col in df:
            df[col] = df[col].map(lambda t: t if isinstance(t, list) else str(t or "").split())
    return df
