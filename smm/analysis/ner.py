"""Named-entity recognition: people, organizations, places, and the airlines' products.

* **PER / ORG / LOC** come from a multilingual transformer, XLM-RoBERTa fine-tuned
  for NER in 10 languages including Arabic and English
  (`Davlan/xlm-roberta-base-ner-hrl`). It reads `text_clean`, which keeps capital
  letters, an important clue for English NER.
* **PRODUCT** comes from a product list in config.json, covering all three airlines
  (A380, Business Class, Skywards, Qsuite, Privilege Club, Etihad Guest, The Residence...).
  General NER models have no product class, and a product list is the standard,
  transparent way to track the airlines' products and services.

Counts are made per airline (`top_entities_by_brand`), after removing each row's own
airline name (`drop_own_brand`); products are never removed, so "Etihad Guest" stays in
an Etihad mention.
"""
from __future__ import annotations

import re
from collections import Counter

import pandas as pd

from smm.preprocessing import normalize_text

LABELS = {"PER": "PER", "ORG": "ORG", "LOC": "LOC", "B-PER": "PER", "B-ORG": "ORG", "B-LOC": "LOC"}
# Version of the predictions' format in ner_predictions.csv. Predictions with another version are
# not reused from the cache. 2: entity text cut from the input by character offsets (version 1
# used the pipeline's `word`, which transformers 5.x returns without spaces: "QatarAirways").
NER_FORMAT = 2


# ---------- products (rule-based) ----------

def compile_products(products: dict[str, list[str]]) -> list[tuple[re.Pattern, str]]:
    """One whole-word pattern per alias, longest first, matched against normalized text."""
    pairs = [(normalize_text(alias), name) for name, aliases in products.items() for alias in aliases]
    pairs.sort(key=lambda p: len(p[0]), reverse=True)
    return [(re.compile(r"(?<!\w)" + re.escape(a) + r"(?!\w)"), name) for a, name in pairs]


def find_products(text_norm: str, patterns: list[tuple[re.Pattern, str]]) -> list[str]:
    """Product names mentioned in a text. Longer aliases win: "premium economy" is not also "economy"."""
    taken = [False] * len(text_norm)
    found: list[str] = []
    for pat, name in patterns:
        for m in pat.finditer(text_norm):
            if any(taken[m.start():m.end()]):
                continue
            taken[m.start():m.end()] = [True] * (m.end() - m.start())
            if name not in found:
                found.append(name)
    return found


# ---------- transformer NER ----------

def chunk_text(text: str, max_chars: int = 900) -> list[str]:
    """Split long texts at sentence or word boundaries so they fit the model's 512-token limit."""
    text = text or ""
    chunks: list[str] = []
    while len(text) > max_chars:
        cut = max(text.rfind(". ", 0, max_chars), text.rfind("\n", 0, max_chars))
        if cut < max_chars // 2:
            cut = text.rfind(" ", 0, max_chars)
        if cut <= 0:
            cut = max_chars
        chunks.append(text[:cut + 1].strip())
        text = text[cut + 1:]
    if text.strip():
        chunks.append(text.strip())
    return chunks


def clean_entity(word: str) -> str:
    return re.sub(r"\s+", " ", word.replace("▁", " ")).strip(" .,:;!?'\"()-")


def load_ner(model_name: str):
    import torch
    from transformers import pipeline
    # "first": an entity always covers whole words. "simple" can split a word and return
    # fragments such as "Emirat" or "طير" (from طيران) as separate entities.
    return pipeline("token-classification", model=model_name, aggregation_strategy="first",
                    device=0 if torch.cuda.is_available() else -1)  # GPU when there is one


def entity_text(text: str, entity: dict) -> str:
    """The entity as written in the input: text[start:end] when the pipeline gives character
    offsets (keeps the spaces in "Qatar Airways"), else its `word`."""
    start, end = entity.get("start"), entity.get("end")
    if isinstance(start, int) and isinstance(end, int) and 0 <= start < end <= len(text):
        return text[start:end]
    return entity.get("word", "")


def run_ner(texts: list[str], ner, min_score: float = 0.6, batch_size: int = 16) -> list[list[tuple[str, str]]]:
    """[(entity text, type)] per text, deduplicated within each text."""
    pieces, owner = [], []
    for i, t in enumerate(texts):
        for c in chunk_text(t):
            pieces.append(c)
            owner.append(i)
    results: list[list[tuple[str, str]]] = [[] for _ in texts]
    preds = ner(pieces, batch_size=batch_size) if pieces else []
    for piece, i, ents in zip(pieces, owner, preds):
        for e in ents:
            label = LABELS.get(e.get("entity_group", ""))
            word = clean_entity(entity_text(piece, e))
            if label and e["score"] >= min_score and len(word) >= 2 and (word, label) not in results[i]:
                results[i].append((word, label))
    return results


def cache_usable(cached: pd.DataFrame, ids) -> bool:
    """Reuse saved predictions only if they cover exactly these ids and were written in the
    current format (NER_FORMAT); otherwise NER runs again."""
    if "model_entities" not in cached or "ner_format" not in cached or set(cached["id"]) != set(ids):
        return False
    return bool((pd.to_numeric(cached["ner_format"], errors="coerce") == NER_FORMAT).all())


def combine(model_ents: list[list[tuple[str, str]]], products: list[list[str]]) -> list[list[tuple[str, str]]]:
    return [m + [(p, "PRODUCT") for p in ps] for m, ps in zip(model_ents, products)]


def to_string(ents: list[tuple[str, str]]) -> str:
    """Entities as text for the CSV: "Dubai | LOC ; Sam Chui | PER" (also the annotation format)."""
    return " ; ".join(f"{w} | {t}" for w, t in ents)


def parse_entities(s) -> list[tuple[str, str]]:
    if not isinstance(s, str) or not s.strip():
        return []
    out = []
    for part in s.split(";"):
        if "|" in part:
            w, t = part.rsplit("|", 1)
            if w.strip() and t.strip():
                out.append((w.strip(), t.strip().upper()))
    return out


def entity_key(word: str) -> str:
    """Comparison key: case, Arabic spelling variants and a leading "the" are ignored."""
    k = normalize_text(word)
    return k[4:] if k.startswith("the ") else k


def own_brand_names(brand_cfgs: list[dict], official_channels: dict[str, str],
                    extra_names: dict[str, list[str]] | None = None) -> dict[str, tuple[set, tuple]]:
    """Per brand: (exact names, name prefixes) that refer to the airline itself.

    Exact names: its brand stopwords ("qatar", "الاتحاد"), relevance phrases ("طيران الإمارات") and
    `extra_names` (config analysis.own_airline_names: codes "EK", "QR", "EY" and misspellings
    such as "Ethihad").
    Prefixes: the brand and its official channel name, so "Emirates Airlines" and "Etihad Airways"
    are caught too. Keys are normalized like entity_key().
    """
    out = {}
    extra_names = extra_names or {}
    for b in brand_cfgs:
        names = {*(b.get("brand_stopwords") or []), *((b.get("relevance") or {}).get("must_contain_any") or []),
                 *extra_names.get(b["brand"], [])}
        prefixes = (b["brand"], official_channels.get(b["brand"], b["brand"]))
        out[b["brand"]] = ({entity_key(n) for n in names}, tuple(entity_key(p) for p in prefixes))
    return out


def drop_own_brand(ents: list[list[tuple[str, str]]], row_brands: list[str],
                   names: dict[str, tuple[set, tuple]]) -> list[list[tuple[str, str]]]:
    """Remove each row's OWN airline from its entities (it is in nearly every mention), but keep
    the other airlines: "Qatar Airways" in an Emirates comment is a competitor mention.
    Products are kept: "Etihad Guest" starts with the airline's name but is a programme."""
    out = []
    for doc, brand in zip(ents, row_brands):
        exact, prefixes = names.get(brand, (set(), ()))
        out.append([(w, t) for w, t in doc
                    if t == "PRODUCT" or not is_excluded(entity_key(w), exact, prefixes)])
    return out


def retype_entities(ents: list[list[tuple[str, str]]], fixes: dict[str, dict] | None) -> list[list[tuple[str, str]]]:
    """Correct entities the model types wrongly, from config analysis.entity_type_fixes, e.g.
    {"ICE": {"name": "ICE entertainment", "type": "PRODUCT"}}: Emirates' entertainment system is
    tagged as an organisation. Matched on entity_key (case, Arabic spelling, leading "the")."""
    if not fixes:
        return ents
    fx = {entity_key(k): (v.get("name", k), v["type"]) for k, v in fixes.items()}
    out = []
    for doc in ents:
        new, seen = [], set()
        for w, t in doc:
            w, t = fx.get(entity_key(w), (w, t))
            if (entity_key(w), t) not in seen:          # "ICE" + product "ICE entertainment": count once
                seen.add((entity_key(w), t))
                new.append((w, t))
        out.append(new)
    return out


def is_excluded(key: str, exclude: set[str], exclude_prefixes: tuple[str, ...]) -> bool:
    return key in exclude or key.startswith(exclude_prefixes)


def top_entities(ents: list[list[tuple[str, str]]], top: int = 15, exclude: set[str] | None = None,
                 exclude_prefixes: tuple[str, ...] = ()) -> pd.DataFrame:
    """Most mentioned entities per type, counting each mention once. Spelling variants
    are merged and shown with their most common surface form. `exclude` drops exact
    entities (after normalization); `exclude_prefixes` drops every entity starting with
    one of them, e.g. "emirates" drops "Emirates Airlines" and "Emirates Air"."""
    exclude = {entity_key(e) for e in (exclude or set())}
    exclude_prefixes = tuple(entity_key(p) for p in exclude_prefixes)
    counts: Counter = Counter()
    forms: dict = {}
    for doc in ents:
        seen = set()
        for w, t in doc:
            key = (entity_key(w), t)
            if is_excluded(key[0], exclude, exclude_prefixes) or key in seen:
                continue
            seen.add(key)
            counts[key] += 1
            forms.setdefault(key, Counter())[w] += 1
    rows = [{"type": t, "entity": forms[(k, t)].most_common(1)[0][0], "mentions": n}
            for (k, t), n in counts.items()]
    if not rows:
        return pd.DataFrame(columns=["type", "entity", "mentions"])
    d = pd.DataFrame(rows).sort_values(["type", "mentions"], ascending=[True, False])
    return d.groupby("type").head(top).reset_index(drop=True)


def top_entities_by_brand(ents: list[list[tuple[str, str]]], row_brands: list[str], top: int = 10,
                          exclude: set[str] | None = None,
                          exclude_prefixes: tuple[str, ...] = ()) -> pd.DataFrame:
    """`top_entities` for each airline separately: columns brand, type, entity, mentions.
    A mention filed under two airlines counts for both (it is about both)."""
    cols = ["brand", "type", "entity", "mentions"]
    parts = []
    for b in pd.unique(pd.Series(row_brands, dtype=object)):
        docs = [e for e, rb in zip(ents, row_brands) if rb == b]
        t = top_entities(docs, top=top, exclude=exclude, exclude_prefixes=exclude_prefixes)
        if not t.empty:
            parts.append(t.assign(brand=b)[cols])
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=cols)
