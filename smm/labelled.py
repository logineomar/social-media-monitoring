"""Labelled airline reviews from Skytrax, for training and testing the sentiment model.

Source: the Skytrax User Reviews Dataset (airlinequality.com reviews scraped in August 2015),
https://github.com/quankiquanki/skytrax-reviews-dataset, released as CC0. The reviews are from
2013-2015, so this is an evaluation set, NOT monitoring data: it is kept out of mentions.csv.

Each review has a 1-10 overall rating, a recommended yes/no and 1-5 ratings per aspect
(seat, crew, food, entertainment, value). Labels:
    label    1-4 -> negative, 5-6 -> neutral, 7-10 -> positive   (from overall_rating)
    label_binary  recommended (1 = positive, 0 = negative)
The train/test split comes from a hash of each review's id, so it never changes between runs
or computers, and a review is always in the same split. add_validation_split() then moves a
stratified 15% of the train rows (fixed seed) to "val", for early stopping and tuning; the
360 test rows are never changed.
"""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd

from .preprocessing import clean_text, detect_language

SKYTRAX_URL = ("https://raw.githubusercontent.com/quankiquanki/skytrax-reviews-dataset/"
               "master/data/airline.csv")
# Skytrax airline slug -> brand name used in mentions.csv
AIRLINES = {"emirates": "Emirates", "qatar-airways": "Qatar Airways", "etihad-airways": "Etihad"}
ASPECTS = ["seat_comfort_rating", "cabin_staff_rating", "food_beverages_rating",
           "inflight_entertainment_rating", "value_money_rating"]


def rating_to_label(rating) -> str | None:
    if pd.isna(rating):
        return None
    return "negative" if rating <= 4 else "neutral" if rating <= 6 else "positive"


def split_for(review_id: str, test_share: float = 0.2) -> str:
    bucket = int(hashlib.sha1(review_id.encode("utf-8")).hexdigest()[:8], 16) / 0xFFFFFFFF
    return "test" if bucket < test_share else "train"


def prepare_skytrax(raw: pd.DataFrame, airlines: dict = AIRLINES, test_share: float = 0.2) -> pd.DataFrame:
    df = raw[raw["airline_name"].isin(airlines)].copy()
    df = df[df["overall_rating"].notna() & df["content"].notna()]
    df = df.drop_duplicates(subset="content")
    # "link" is the airline's page, not the review, so this key is really airline + author + date.
    # It is kept as review_group: one person's reviews of the same day (often the outbound and
    # the return flight) share it, and the split is computed from it, so they stay together.
    df["review_group"] = [f"skytrax_{hashlib.sha1(f'{l}|{a}|{d}'.encode('utf-8')).hexdigest()[:12]}"
                          for l, a, d in zip(df["link"], df["author"], df["date"])]
    # id must be unique: rows that share a group get a suffix from their own text. Rows alone in
    # their group keep id == review_group, as in the first version of this file.
    shared = df["review_group"].duplicated(keep=False)
    df["id"] = df["review_group"].where(~shared, df["review_group"] + "_" + df["content"].map(
        lambda t: hashlib.sha1(t.encode("utf-8")).hexdigest()[:6]))
    df["brand"] = df["airline_name"].map(airlines)
    df["text_raw"] = df["content"].str.strip()
    # Same columns as mentions.csv: text_sentiment for transformer models, text_clean for others.
    df["text_sentiment"] = df["text_raw"].map(lambda t: clean_text(t, remove_emoji=False))
    df["text_clean"] = df["text_raw"].map(clean_text)
    df["lang"] = df["text_clean"].map(detect_language)
    df["label"] = df["overall_rating"].map(rating_to_label)
    df["label_binary"] = df["recommended"].astype(int)
    df["split"] = df["review_group"].map(lambda i: split_for(i, test_share))
    cols = (["id", "review_group", "brand", "date", "cabin_flown", "author_country", "text_raw", "text_sentiment",
             "text_clean", "lang", "overall_rating", "label", "recommended", "label_binary"]
            + ASPECTS + ["split"])
    return df[cols].rename(columns={"cabin_flown": "cabin"}).reset_index(drop=True)


VAL_SEED = 42


def add_validation_split(df: pd.DataFrame, val_share: float = 0.15, seed: int = VAL_SEED) -> pd.DataFrame:
    """Move ~val_share of the TRAIN rows to a new "val" split, stratified by the 3-class label
    (each label loses the same share), with a fixed seed. Test rows are never touched, so the
    test set stays exactly the 360 reviews it was before the validation split existed.

    Rows are sorted by id before sampling, so the result depends only on the data and the seed,
    not on the order of the rows in the file.
    """
    df = df.copy()
    group = df["review_group"] if "review_group" in df else df["id"]
    rng = np.random.default_rng(seed)
    # Whole review groups are moved (a group is one person's reviews of one day, usually a single
    # review), labelled by their first review. Sorted, so the input order does not matter.
    train = df[df["split"] == "train"].assign(_group=group).sort_values(["_group", "id"])
    group_label = train.groupby("_group")["label"].first()
    for label in sorted(group_label.unique()):
        groups = group_label.index[group_label == label].to_numpy()
        n_val = int(round(len(groups) * val_share))
        chosen = rng.choice(groups, size=n_val, replace=False)
        df.loc[group.isin(chosen), "split"] = "val"
    return df


def check_splits(df: pd.DataFrame) -> dict:
    """A review must be in exactly one split: no id and no (normalised) text in two splits."""
    from .preprocessing import text_fingerprint

    fp = df["text_clean"].map(text_fingerprint)
    out = {"ids_in_two_splits": int((df.groupby("id")["split"].nunique() > 1).sum()),
           "duplicate_ids": int(df["id"].duplicated().sum()),
           "texts_in_two_splits": int((df.groupby(fp)["split"].nunique() > 1).sum())}
    if "review_group" in df:
        out["groups_in_two_splits"] = int((df.groupby("review_group")["split"].nunique() > 1).sum())
    return out
