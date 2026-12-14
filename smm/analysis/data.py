"""Load the cleaned mentions into a pandas DataFrame ready for analysis."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from smm.storage import load_jsonl

TRUE_STRINGS = {"true", "1", "yes"}
SPLITS = ("train", "val", "test")


def load_mentions(path: str | Path) -> pd.DataFrame:
    """Read mentions.jsonl (tokens stay lists, `extra` stays a dict) and add analysis columns.

    Times are UTC, as collected. `video_id` groups YouTube comments and replies with the
    video they were written under, which is the closest thing to a "post" the audience reacts to.
    The data has one row per mention **per brand** (Emirates, Qatar Airways, Etihad), so
    `(brand, id)` is the unique key, not `id` alone.
    """
    return prepare(pd.DataFrame(load_jsonl(path)))


def _as_dict(e) -> dict:
    """`extra` is a dict in the JSONL and a JSON string in the CSV."""
    if isinstance(e, dict):
        return e
    if isinstance(e, str) and e.strip():
        try:
            return json.loads(e)
        except ValueError:
            return {}
    return {}


def _as_bool(v) -> bool:
    if isinstance(v, str):
        return v.strip().lower() in TRUE_STRINGS
    return bool(v) if pd.notna(v) else False


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Add the columns the analysis needs:

    hour, weekday, month   from created_at (UTC)
    video_id               the video a comment or reply belongs to (a video is its own group)
    is_creator             written by the video's own channel (chapter lists, "thanks for watching")
    low_content            no opinion about the airline ("wow", "nice video", prayers); False if missing
    parent_comment_id      the comment a reply answers
    rating                 app-review stars (1-5), NaN for other rows
    split                  part 1's train / val / test (grouped by video, story or row), lower-cased;
                           missing column -> NaN (analyze.py then stops with a clear message)
    text_in_earlier_split  same text already in an earlier split: leave out of val/test scores
    """
    df = df.copy()
    df["created_at"] = pd.to_datetime(df["created_at"], utc=True, errors="coerce")
    likes = df["engagement"] if "engagement" in df else pd.Series(0, index=df.index)
    df["engagement"] = pd.to_numeric(likes, errors="coerce").fillna(0).astype(int)
    df["hour"] = df["created_at"].dt.hour
    df["weekday"] = df["created_at"].dt.day_name()
    df["month"] = df["created_at"].dt.strftime("%Y-%m")
    extra = (df["extra"] if "extra" in df else pd.Series([{}] * len(df), index=df.index)).map(_as_dict)
    df["extra"] = extra
    parent = extra.map(lambda e: e.get("parent_video_id"))  # set for comments AND replies
    df["video_id"] = parent.where(parent.notna(), df["id"].where(df["kind"] == "video"))
    df["is_creator"] = extra.map(lambda e: _as_bool(e.get("is_creator", False)))
    df["low_content"] = df["low_content"].map(_as_bool) if "low_content" in df else False
    df["parent_comment_id"] = extra.map(lambda e: e.get("parent_comment_id"))
    df["rating"] = pd.to_numeric(extra.map(lambda e: e.get("rating")), errors="coerce")
    if "split" in df:
        s = df["split"].astype("string").str.strip().str.lower()
        df["split"] = s.where(s.isin(SPLITS)).astype(object)
    else:
        df["split"] = None
    df["text_in_earlier_split"] = (df["text_in_earlier_split"].map(_as_bool)
                                   if "text_in_earlier_split" in df else False)
    for col in ("tokens", "tokens_nostop"):
        if col in df:
            df[col] = df[col].map(lambda t: t if isinstance(t, list) else str(t or "").split())
    return df
