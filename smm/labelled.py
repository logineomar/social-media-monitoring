"""Labelled airline reviews from Skytrax, for training and testing the sentiment model.

Source: the Skytrax User Reviews Dataset (airlinequality.com reviews scraped in August 2015),
https://github.com/quankiquanki/skytrax-reviews-dataset, released as CC0. The reviews are from
2013-2015, so this is an evaluation set, NOT monitoring data: it is kept out of mentions.csv.

Each review has a 1-10 overall rating, a recommended yes/no and 1-5 ratings per aspect
(seat, crew, food, entertainment, value). Labels:
    label    1-4 -> negative, 5-6 -> neutral, 7-10 -> positive   (from overall_rating)
    label_binary  recommended (1 = positive, 0 = negative)
The train/test split comes from a hash of each review's id, so it never changes between runs
or computers, and a review is always in the same split.
"""
from __future__ import annotations

import hashlib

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
    df["id"] = [f"skytrax_{hashlib.sha1(f'{l}|{a}|{d}'.encode('utf-8')).hexdigest()[:12]}"
                for l, a, d in zip(df["link"], df["author"], df["date"])]
    df["brand"] = df["airline_name"].map(airlines)
    df["text_raw"] = df["content"].str.strip()
    # Same columns as mentions.csv: text_sentiment for transformer models, text_clean for others.
    df["text_sentiment"] = df["text_raw"].map(lambda t: clean_text(t, remove_emoji=False))
    df["text_clean"] = df["text_raw"].map(clean_text)
    df["lang"] = df["text_clean"].map(detect_language)
    df["label"] = df["overall_rating"].map(rating_to_label)
    df["label_binary"] = df["recommended"].astype(int)
    df["split"] = df["id"].map(lambda i: split_for(i, test_share))
    cols = (["id", "brand", "date", "cabin_flown", "author_country", "text_raw", "text_sentiment",
             "text_clean", "lang", "overall_rating", "label", "recommended", "label_binary"]
            + ASPECTS + ["split"])
    return df[cols].rename(columns={"cabin_flown": "cabin"}).reset_index(drop=True)
