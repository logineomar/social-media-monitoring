"""Words that stand for an airline: one place for topics, LDA, keywords and embeddings.

Sources (all normalized like the tokens, `normalize_text`):
* each airline's name and `brand_stopwords` (Part 1's config);
* `analysis.airline_proxies.airline`: misspellings, other spellings, Arabic forms, IATA codes
  ("ethihad", "qater", "الاماراتيه", "ek");
* `analysis.airline_proxies.place`: hub cities and airport codes ("dubai", "abu dhabi", "doha",
  "dxb", "دبي", "الدوحة"), which act as airline names: a "Doha" topic is a Qatar Airways topic;
* `analysis.airline_proxies.glue`: words that are part of a name only next to one
  ("Qatar *Airways*", "*طيران* الإمارات", "الاتحاد *للطيران*"); "British Airways" is left alone;
* `analysis.airline_proxies.keep`: phrases that contain a name but mean something else
  ("qr code", "united arab emirates"); the embeddings keep them as written.

Topics, LDA, coherence and keyword candidates drop the words (`name_words`). Embeddings get
the text with each name replaced by a neutral placeholder (`mask_text`), "Flew Qatar Airways
to Doha" -> "Flew the airline to the city", so the sentence stays natural but clusters no
longer form around which airline or hub is named. The original text is kept everywhere else.
"""
from __future__ import annotations

import re

from smm.preprocessing import normalize_text

AIRLINE, PLACE, GLUE, KEEP = "airline", "place", "glue", "keep"
DEFAULT_PLACEHOLDERS = {AIRLINE: {"en": "the airline", "ar": "شركة الطيران"},
                        PLACE: {"en": "the city", "ar": "المدينة"}}
_WORD = re.compile(r"[\w'’]+")
_JOIN = re.compile(r"[ \t\-]*")          # what may sit between the words of one name ("abu-dhabi")
_ARABIC = re.compile("[\u0600-\u06FF]")
# "my Etihad app" -> "my airline app", not "my the airline app"
_DETERMINER = re.compile(r"\b(the|a|an|my|your|our|their|his|her|its|this|that|these|those)\s+$", re.I)


def _phrase(text: str) -> tuple[str, ...]:
    return tuple(normalize_text(text).replace("’", "'").split())


def proxy_lists(cfg: dict) -> dict:
    """{"airline": {phrase tuples}, "place": {...}, "keep": {...}, "glue": {words}, "placeholders": {...}}."""
    from smm.config import brand_configs

    p = cfg.get("analysis", {}).get("airline_proxies", {})
    airline: set[tuple[str, ...]] = set()
    for b in brand_configs(cfg):
        for w in [b["brand"], *(b.get("brand_stopwords") or [])]:
            airline.add(_phrase(w))
    airline |= {_phrase(w) for w in p.get(AIRLINE, [])}
    place = {_phrase(w) for w in p.get(PLACE, [])}
    glue = {w for x in p.get(GLUE, []) for w in _phrase(x)}
    keep = {_phrase(w) for w in p.get(KEEP, [])}
    holders = {k: {**v, **p.get("placeholders", {}).get(k, {})} for k, v in DEFAULT_PLACEHOLDERS.items()}
    mask_only = {w for x in p.get("mask_only", []) for w in _phrase(x)}
    return {AIRLINE: airline - {()}, PLACE: place - {()}, KEEP: keep - {()}, GLUE: glue, "mask_only": mask_only,
            "placeholders": holders}


def name_words(cfg: dict) -> set[str]:
    """Single words of every airline name and place (not the glue words, not `mask_only` words such as
    "ابو", which is masked inside "أبو ظبي" but is also part of names), plus the possessive and
    plural of each English word ("etihad's", "qatars"). Used as topic stopwords and cut out of
    keyword candidates."""
    lists = proxy_lists(cfg)
    words = {w for ph in lists[AIRLINE] | lists[PLACE] for w in ph} - lists["mask_only"]
    for w in list(words):
        if w.isascii() and w.isalpha():
            words.add(w + "'s")
            if not w.endswith("s"):
                words.add(w + "s")
    return words


class Masker:
    """Replaces airline names and hub cities in a text with placeholders (see module docstring)."""

    def __init__(self, lists: dict):
        self.glue = lists[GLUE]
        # A glue word alone is not a name ("airways" is a brand stopword, but "British Airways" stays).
        self.phrases = {ph: AIRLINE for ph in lists[AIRLINE] if not (len(ph) == 1 and ph[0] in self.glue)}
        self.phrases.update({ph: PLACE for ph in lists[PLACE]})   # a word listed as both is a place
        self.phrases.update({ph: KEEP for ph in lists.get(KEEP, ())})
        self.holders = lists["placeholders"]
        self.longest = max((len(p) for p in self.phrases), default=1)

    def _lookup(self, words: tuple[str, ...]) -> str | None:
        hit = self.phrases.get(words)
        if hit is None and len(words) == 1:   # possessive / plural of an English name
            w = words[0]
            bases = ([w[:-2]] if w.endswith("'s") else []) + ([w[:-1]] if w.endswith("'") else []) \
                + ([w[:-1]] if w.endswith("s") and w.isascii() else [])
            for base in bases:
                hit = self.phrases.get((base,))
                if hit:
                    break
        return hit

    def __call__(self, text: str) -> str:
        if not text:
            return text
        toks = list(_WORD.finditer(text))
        norm = [normalize_text(m.group()).replace("’", "'") for m in toks]
        joined = [i > 0 and _JOIN.fullmatch(text[toks[i - 1].end():toks[i].start()]) is not None
                  for i in range(len(toks))]
        label: list[str | None] = [None] * len(toks)
        i = 0
        while i < len(toks):                  # longest phrase first, words of a phrase must be adjacent
            for n in range(min(self.longest, len(toks) - i), 0, -1):
                if n > 1 and not all(joined[i + 1:i + n]):
                    continue
                hit = self._lookup(tuple(norm[i:i + n]))
                if hit:
                    for k in range(i, i + n):
                        label[k] = hit
                    i += n
                    break
            else:
                if norm[i] in self.glue:
                    label[i] = GLUE
                i += 1
        out, pos, i = [], 0, 0
        while i < len(toks):
            if label[i] in (None, KEEP):
                i += 1
                continue
            j = i
            if label[i] == PLACE:
                while j + 1 < len(toks) and label[j + 1] == PLACE and joined[j + 1]:
                    j += 1
                kind = PLACE
            else:                             # airline names with the glue words around them
                while j + 1 < len(toks) and label[j + 1] in (AIRLINE, GLUE) and joined[j + 1]:
                    j += 1
                if AIRLINE not in label[i:j + 1]:
                    i = j + 1
                    continue
                kind = AIRLINE
            span = text[toks[i].start():toks[j].end()]
            ar = bool(_ARABIC.search(span))
            rep = self.holders[kind]["ar" if ar else "en"]
            if not ar and re.search(r"['’]s?$", toks[j].group(), re.I):
                rep += "'s"
            if not ar and rep.startswith("the ") and _DETERMINER.search(text[pos:toks[i].start()]):
                rep = rep[4:]
            out += [text[pos:toks[i].start()], rep]
            pos = toks[j].end()
            i = j + 1
        out.append(text[pos:])
        return "".join(out)


def mask_texts(texts: list[str], cfg: dict) -> list[str]:
    """`Masker` over many texts (the input of the embeddings)."""
    m = Masker(proxy_lists(cfg))
    return [m(t) for t in texts]
