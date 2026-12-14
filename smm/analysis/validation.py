"""Human checks of the models: annotation sheets and the scores computed from them.

1. Topics: a sample of mentions from every topic. The annotator writes y / n in
   `fits_topic` ("does this mention belong to this topic?"). Score = share of y.
2. NER: a random sample of mentions with an empty `gold_entities` column. The
   annotator writes every entity in the format  Dubai | LOC ; Sam Chui | PER
   (types PER, ORG, LOC, PRODUCT) **without looking at the model's output**,
   which is kept in a separate file. Scores = precision, recall and F1, computed
   on exact matches of (entity, type) after normalization.
"""
from __future__ import annotations

import pandas as pd

from .ner import entity_key, parse_entities

YES = {"y", "yes", "1", "true", "نعم"}
NO = {"n", "no", "0", "false", "لا"}


# ---------- topics ----------

def topic_sample(df: pd.DataFrame, per_topic: int = 5, seed: int = 42) -> pd.DataFrame:
    """`df` needs columns id, topic, topic_label, topic_words, text_clean."""
    d = df[df["topic"] != -1]
    s = d.sample(frac=1, random_state=seed).groupby("topic").head(per_topic).sort_values("topic", kind="stable")
    s = s.assign(text=s["text_clean"].str.slice(0, 600), fits_topic="", comment="")
    return s[["id", "topic", "topic_label", "topic_words", "text", "fits_topic", "comment"]].reset_index(drop=True)


def score_topic_sheet(sheet: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    v = sheet["fits_topic"].astype(str).str.strip().str.lower()
    s = sheet.assign(_fit=v.map(lambda x: 1 if x in YES else 0 if x in NO else None)).dropna(subset=["_fit"])
    if s.empty:
        return {"labelled": 0}, pd.DataFrame()
    per = s.groupby(["topic", "topic_label"])["_fit"].agg(labelled="size", fits="sum").reset_index()
    per["precision_%"] = (100 * per["fits"] / per["labelled"]).round(1)
    summary = {"labelled": int(len(s)), "fits": int(s["_fit"].sum()),
               "precision_%": round(100 * s["_fit"].mean(), 1),
               "topics_at_least_80%": int((per["precision_%"] >= 80).sum()), "topics": int(len(per))}
    return summary, per


# ---------- NER ----------

def ner_sample(df: pd.DataFrame, n: int = 60, seed: int = 42) -> pd.DataFrame:
    """Random mentions, stratified so both languages and both sources are present."""
    parts = []
    for _, g in df.groupby(["source", "lang"]):
        k = max(1, round(n * len(g) / len(df)))
        parts.append(g.sample(min(k, len(g)), random_state=seed))
    s = pd.concat(parts).sample(frac=1, random_state=seed).head(n)
    return pd.DataFrame({"id": s["id"].values, "lang": s["lang"].values, "source": s["source"].values,
                         "text": s["text_clean"].values, "gold_entities": "", "comment": ""})


def prf(tp: int, fp: int, fn: int) -> dict:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return {"precision": round(p, 3), "recall": round(r, 3), "f1": round(f, 3), "tp": tp, "fp": fp, "fn": fn}


def score_ner(gold: list[list[tuple[str, str]]], pred: list[list[tuple[str, str]]],
              types: tuple[str, ...] = ("PER", "ORG", "LOC", "PRODUCT")) -> pd.DataFrame:
    """Entity-level micro precision / recall / F1, per type and overall (exact match)."""
    counts = {t: [0, 0, 0] for t in types}
    for g, p in zip(gold, pred):
        gs = {(entity_key(w), t) for w, t in g if t in types}
        ps = {(entity_key(w), t) for w, t in p if t in types}
        for t in types:
            gt = {x for x in gs if x[1] == t}
            pt = {x for x in ps if x[1] == t}
            counts[t][0] += len(gt & pt)
            counts[t][1] += len(pt - gt)
            counts[t][2] += len(gt - pt)
    rows = [{"type": t, **prf(*c)} for t, c in counts.items()]
    total = [sum(c[i] for c in counts.values()) for i in range(3)]
    rows.append({"type": "ALL (micro)", **prf(*total)})
    return pd.DataFrame(rows)


def ner_confusion(gold: list[list[tuple[str, str]]], pred: list[list[tuple[str, str]]],
                  types: tuple[str, ...] = ("PER", "ORG", "LOC", "PRODUCT")) -> pd.DataFrame:
    """Confusion matrix of entity types. Rows = true type, columns = predicted type.

    Entities are paired by their text. A true entity the model did not find is
    counted under the column MISSED; a predicted entity that is not a true entity
    at all is counted in the row NOT AN ENTITY. The diagonal holds the correct ones.
    """
    rows, cols = list(types) + ["NOT AN ENTITY"], list(types) + ["MISSED"]
    m = pd.DataFrame(0, index=rows, columns=cols)
    for g, p in zip(gold, pred):
        gd = {entity_key(w): t for w, t in g if t in types}
        pd_ = {entity_key(w): t for w, t in p if t in types}
        for k, t in gd.items():
            m.loc[t, pd_.get(k, "MISSED")] += 1
        for k, t in pd_.items():
            if k not in gd:
                m.loc["NOT AN ENTITY", t] += 1
    m.index.name = "true \\ predicted"
    return m


def _sheet_pairs(sheet: pd.DataFrame, predictions: pd.DataFrame):
    s = sheet[sheet["gold_entities"].fillna("").astype(str).str.strip() != ""]
    pred = predictions.set_index("id")["entities"].to_dict()
    gold = [[] if g.strip() == "-" else parse_entities(g) for g in s["gold_entities"].astype(str)]
    return gold, [parse_entities(pred.get(i, "")) for i in s["id"]]


def score_ner_sheet(sheet: pd.DataFrame, predictions: pd.DataFrame) -> pd.DataFrame:
    """`sheet`: the filled annotation file; `predictions`: id + entities (model output).
    Rows the annotator marked with a '-' in gold_entities mean "no entities"; empty rows are skipped."""
    return score_ner(*_sheet_pairs(sheet, predictions))


def confusion_from_sheet(sheet: pd.DataFrame, predictions: pd.DataFrame) -> pd.DataFrame:
    return ner_confusion(*_sheet_pairs(sheet, predictions))
