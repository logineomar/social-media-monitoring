"""Human checks of the models: annotation sheets and the scores computed from them.

1. Topics: about 20 test-split mentions per airline, spread over the airline's topics
   in proportion to their size, keyed by (brand, id). The annotator writes yes / no in
   `topic_makes_sense` ("does this mention belong to its assigned topic?"), optionally a
   `better_topic` and `notes`. Score = share of yes, overall and per airline.
2. NER: about 20 test-split mentions per airline, stratified by source and language
   within the airline, keyed by (brand, id), with an empty `gold_entities` column. The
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

TOPIC_SHEET_COLUMNS = ["brand", "id", "split", "topic", "topic_label", "top_words", "text",
                       "topic_makes_sense", "better_topic", "notes"]
JUDGMENT_COLUMNS = ["topic_makes_sense", "better_topic", "notes"]


def needs_new_sheet(path, columns: list[str], judgment_columns: list[str]) -> bool:
    """True if the sheet at `path` is missing, in an older format, or has no judgment filled in
    yet (then it can be redrawn safely, e.g. after the topics changed). A sheet that someone
    has started to fill in is never replaced."""
    from pathlib import Path

    path = Path(path)
    if not path.exists():
        return True
    sheet = pd.read_csv(path, dtype=str, keep_default_na=False)
    if not set(columns) <= set(sheet.columns):
        return True  # older format: a generated column is missing
    # Extra columns (e.g. ai_suggested_entities) are allowed: they never make a sheet "old".
    cols = [c for c in judgment_columns if c in sheet]
    return not cols or not sheet[cols].apply(lambda c: c.str.strip().ne("")).any().any()


def allocate(sizes: pd.Series, n: int) -> pd.Series:
    """Split n sample rows over groups in proportion to their sizes (largest remainder method)."""
    sizes = sizes[sizes > 0]
    n = min(n, int(sizes.sum()))
    if n <= 0 or sizes.empty:
        return pd.Series(0, index=sizes.index, dtype=int)
    quota = sizes * n / sizes.sum()
    base = quota.astype(int)
    rest = (quota - base).sort_values(ascending=False, kind="stable")
    base.loc[rest.index[: n - int(base.sum())]] += 1
    return base.clip(upper=sizes).astype(int)


def topic_sheet(df: pd.DataFrame, per_brand: int = 20, split: str | None = "test", seed: int = 42) -> pd.DataFrame:
    """Manual-check sheet: `per_brand` mentions per airline, spread over the airline's topics in
    proportion to their size (outliers left out), keyed by (brand, id).

    Rows come from `split` (default: test, so the check is on mentions the model was not fitted on)
    and skip texts already seen in an earlier split. An id filed under two airlines is used once.
    `df` needs brand, id, split, topic, topic_label, topic_words, text_clean.
    """
    d = df[df["topic"] != -1]
    if split:
        d = d[d["split"] == split]
    if "text_in_earlier_split" in d:
        d = d[~d["text_in_earlier_split"].astype(bool)]
    used: set = set()
    parts = []
    for brand in pd.unique(d["brand"]):
        g = d[(d["brand"] == brand) & ~d["id"].isin(used)].drop_duplicates("id")
        for topic, k in allocate(g["topic"].value_counts(), per_brand).items():
            if k:
                parts.append(g[g["topic"] == topic].sample(k, random_state=seed))
        used |= set(pd.concat(parts)["id"]) if parts else set()
    if not parts:
        return pd.DataFrame(columns=TOPIC_SHEET_COLUMNS)
    s = pd.concat(parts).sort_values(["brand", "topic", "id"], kind="stable")
    s = s.assign(text=s["text_clean"].fillna("").str.slice(0, 600), top_words=s["topic_words"],
                 **{c: "" for c in JUDGMENT_COLUMNS})
    return s[TOPIC_SHEET_COLUMNS].reset_index(drop=True)


def _yes_no(v) -> float | None:
    x = str(v).strip().lower()
    return 1.0 if x in YES else 0.0 if x in NO else None


def score_topic_sheet(sheet: pd.DataFrame) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    """Share of sensible topic assignments (`topic_makes_sense` yes/no; blanks are not counted).
    Returns (overall summary, per-brand table, per-topic table)."""
    s = sheet.assign(_ok=sheet["topic_makes_sense"].map(_yes_no)).dropna(subset=["_ok"])
    if s.empty:
        return {"labelled": 0, "rows": int(len(sheet))}, pd.DataFrame(), pd.DataFrame()

    def table(keys):
        t = s.groupby(keys)["_ok"].agg(labelled="size", sensible="sum").reset_index()
        t["sensible"] = t["sensible"].astype(int)
        t["sensible_%"] = (100 * t["sensible"] / t["labelled"]).round(1)
        return t

    better = s["better_topic"].fillna("").astype(str).str.strip() if "better_topic" in s else pd.Series(dtype=str)
    summary = {"rows": int(len(sheet)), "labelled": int(len(s)), "sensible": int(s["_ok"].sum()),
               "sensible_%": round(100 * float(s["_ok"].mean()), 1),
               "better_topic_given": int((better != "").sum())}
    return summary, table(["brand"]), table(["topic", "topic_label"])


# ---------- NER ----------

NER_SHEET_COLUMNS = ["brand", "id", "split", "source", "lang", "text", "gold_entities", "notes"]


def ner_sheet(df: pd.DataFrame, per_brand: int = 20, split: str | None = "test", seed: int = 42) -> pd.DataFrame:
    """NER annotation sheet: `per_brand` mentions per airline from `split` (default: test),
    spread over the airline's source x language groups in proportion to their size, keyed by
    (brand, id). Texts already seen in an earlier split are skipped, and an id filed under two
    airlines is used once. `df` needs brand, id, split, source, lang, text_clean."""
    d = df[df["split"] == split] if split else df
    if "text_in_earlier_split" in d:
        d = d[~d["text_in_earlier_split"].astype(bool)]
    used: set = set()
    parts = []
    for brand in pd.unique(d["brand"]):
        g = d[(d["brand"] == brand) & ~d["id"].isin(used)].drop_duplicates("id")
        stratum = g["source"].astype(str) + "/" + g["lang"].astype(str)
        for key, k in allocate(stratum.value_counts(), per_brand).items():
            if k:
                parts.append(g[stratum == key].sample(k, random_state=seed))
        used |= set(pd.concat(parts)["id"]) if parts else set()
    if not parts:
        return pd.DataFrame(columns=NER_SHEET_COLUMNS)
    s = pd.concat(parts).sort_values(["brand", "source", "lang", "id"], kind="stable")
    s = s.assign(text=s["text_clean"].fillna(""), gold_entities="", notes="")
    return s[NER_SHEET_COLUMNS].reset_index(drop=True)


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


GOLD_COLUMN = "gold_entities"
AI_COLUMN = "ai_suggested_entities"  # suggestions to check; never scored


def canonical_products(ents: list[tuple[str, str]], products: dict[str, list[str]] | None):
    """Rename PRODUCT entities to the product list's canonical name ("A380" -> "Airbus A380",
    "Business lounge" -> "Airport Lounge"), as the product matcher names them in the predictions,
    so a correct label is not counted as a miss because of its spelling. A PRODUCT matching no
    alias, or more than one product, keeps its own text."""
    if not products:
        return ents
    from .ner import compile_products, find_products, normalize_text
    patterns = compile_products(products)
    out = []
    for w, t in ents:
        if t == "PRODUCT":
            found = find_products(normalize_text(w), patterns)
            w = found[0] if len(found) == 1 else w
        out.append((w, t))
    return out


def parse_label(value, products: dict[str, list[str]] | None = None) -> list[tuple[str, str]]:
    """One label cell -> entities: '-' means none; products get their canonical names."""
    v = str(value).strip()
    return [] if v == "-" else canonical_products(parse_entities(v), products)


def entity_set(ents: list[tuple[str, str]]) -> set[tuple[str, str]]:
    return {(entity_key(w), t) for w, t in ents}


def _sheet_pairs(sheet: pd.DataFrame, predictions: pd.DataFrame, products: dict | None = None):
    """Gold and predicted entities of the labelled rows, matched on (brand, id) when both
    files have a brand column, else on id. Only `gold_entities` is read from the sheet
    (`ai_suggested_entities` and notes are ignored)."""
    s = sheet[sheet[GOLD_COLUMN].fillna("").astype(str).str.strip() != ""]
    keys = ["brand", "id"] if "brand" in s and "brand" in predictions else ["id"]
    p = predictions.drop_duplicates(keys)
    pred = dict(zip(p[keys].astype(str).agg("\x1f".join, axis=1), p["entities"]))
    wanted = s[keys].astype(str).agg("\x1f".join, axis=1)
    gold = [parse_label(g, products) for g in s[GOLD_COLUMN].astype(str)]
    return gold, [canonical_products(parse_entities(pred.get(k, "")), products) for k in wanted]


def score_ner_sheet(sheet: pd.DataFrame, predictions: pd.DataFrame, products: dict | None = None) -> pd.DataFrame:
    """`sheet`: the filled annotation file; `predictions`: id + entities (model output).
    Rows the annotator marked with a '-' in gold_entities mean "no entities"; empty rows are skipped."""
    return score_ner(*_sheet_pairs(sheet, predictions, products))


def confusion_from_sheet(sheet: pd.DataFrame, predictions: pd.DataFrame, products: dict | None = None) -> pd.DataFrame:
    return ner_confusion(*_sheet_pairs(sheet, predictions, products))


def ai_agreement(sheet: pd.DataFrame, products: dict | None = None) -> dict:
    """How far the human labels moved from the AI suggestions: among rows with gold_entities
    filled in, the number whose entity set (normalized like the scoring) differs from
    ai_suggested_entities. {} when the sheet has no AI column."""
    if AI_COLUMN not in sheet:
        return {}
    s = sheet[sheet[GOLD_COLUMN].fillna("").astype(str).str.strip() != ""]
    differ = sum(entity_set(parse_label(g, products)) != entity_set(parse_label(a, products))
                 for g, a in zip(s[GOLD_COLUMN].astype(str), s[AI_COLUMN].fillna("").astype(str)))
    return {"labelled": int(len(s)), "differ": int(differ), "same": int(len(s) - differ)}


LENGTH_BANDS = [(1, 5), (6, 15), (16, 40), (41, None)]


def sensible_by_length(sheet: pd.DataFrame, bands=LENGTH_BANDS) -> pd.DataFrame:
    """Share of sensible topic assignments per text-length band (words in `text`)."""
    s = sheet.assign(_ok=sheet["topic_makes_sense"].map(_yes_no)).dropna(subset=["_ok"])
    words = s["text"].fillna("").astype(str).str.split().str.len()
    rows = []
    for lo, hi in bands:
        g = s[(words >= lo) & ((words <= hi) if hi else True)]
        rows.append({"words": f"{lo}-{hi}" if hi else f"{lo}+", "labelled": len(g), "sensible": int(g["_ok"].sum()),
                     "sensible_%": round(100 * float(g["_ok"].mean()), 1) if len(g) else None})
    return pd.DataFrame(rows)


def better_topic_counts(sheet: pd.DataFrame) -> pd.DataFrame:
    """Suggested better topics, most frequent first, with the topic's label when the sheet has it."""
    b = sheet.get("better_topic", pd.Series(dtype=str)).fillna("").astype(str).str.strip()
    counts = b[b != ""].value_counts().rename_axis("better_topic").reset_index(name="times")
    labels = dict(zip(sheet["topic"].astype(str), sheet["topic_label"])) if "topic_label" in sheet else {}
    counts["topic_label"] = counts["better_topic"].map(labels).fillna("")
    return counts
