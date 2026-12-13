"""A supervised Hidden Markov Model part-of-speech tagger, written from scratch (task 4).

Why an HMM for POS tagging: a sentence is a sequence of hidden states (the tags: NOUN, VERB...)
that each emit an observed word. The model has two tables, both counted from a tagged corpus:
    transition  P(tag_i | tag_{i-1})   e.g. after DET a NOUN or ADJ is likely, a VERB is not
    emission    P(word | tag)          e.g. "flight" is far more likely from NOUN than from VERB
The best tag sequence for a sentence is the one maximising
    P(tags, words) = P(t1|<s>) * prod_i P(t_i|t_{i-1}) * prod_i P(w_i|t_i) * P(</s>|t_n)
found exactly by the Viterbi algorithm (dynamic programming) in O(n * T^2) for n words and T tags,
instead of trying all T^n sequences.

Details that make it work on real text:
  - LOG SPACE: a product of hundreds of small probabilities underflows to 0.0 in floating point;
    sums of logarithms do not. Every probability is stored as a log, and products become sums.
  - SMOOTHING: add-k (Lidstone) smoothing on transitions and emissions, so a tag pair or a
    (tag, word-class) pair never seen in training gets a small probability instead of 0 (log -inf).
    k is chosen on the development set.
  - UNKNOWN WORDS: words seen only once in training are replaced by a word class ("<unk-ing>",
    "<unk-cap>", "<unk-num>", ...), so the model learns P(class | tag) from rare words, and a test
    word never seen in training is tagged through its class: "rebooking" -> "<unk-ing>" -> VERB/NOUN.
    Known words are looked up in lower case (Treebank capitalises sentence starts).

Corpus: the Penn Treebank sample shipped with NLTK (Marcus, Santorini & Marcinkiewicz, 1993; 3,914
Wall Street Journal sentences, ~10% of the treebank). Empty elements (-NONE-: "*T*-1", "0") are
removed. Output tags are the 12-tag universal tagset (Petrov, Das & McDonald, 2012). The model
can be trained on the universal tags directly, or on the 45 fine Penn tags with each predicted
tag mapped to universal afterwards: the fine tags keep differences the universal set merges
("he" PRP is followed by a verb, "my" PRP$ by a noun; both are PRON). Which one is used is
decided on the development set (scripts/run_hmm.py).

English only: no Arabic tagged corpus with a compatible licence is available through NLTK, and
Arabic needs morphological segmentation first (one written word = article + noun + pronoun).
"""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

import numpy as np

START, END = "<s>", "</s>"

# Word classes for unknown words, checked in this order (the first match wins).
UNKNOWN_CLASSES = [
    ("<unk-num>", re.compile(r"^[\d.,:/-]*\d[\d.,:/-]*$")),         # 1,000  3.5  12:30  2026-12-01
    ("<unk-hyphen>", re.compile(r"^\w+-\w+")),                      # well-known  A380-800
    ("<unk-ing>", re.compile(r"ing$")),
    ("<unk-ed>", re.compile(r"ed$")),
    ("<unk-ly>", re.compile(r"ly$")),
    ("<unk-tion>", re.compile(r"(tion|sion|ment|ness|ity|ance|ence)$")),
    ("<unk-able>", re.compile(r"(able|ible|ful|ous|ive|ic|al|less)$")),
    ("<unk-er>", re.compile(r"(er|or|ist)$")),
    ("<unk-s>", re.compile(r"s$")),
    ("<unk-punct>", re.compile(r"^[^\w\s]+$")),
]


def unknown_class(word: str) -> str:
    if word[:1].isupper() and not word.isupper():
        return "<unk-cap>"                                           # Emirates, Dubai, Skywards
    if word.isupper() and len(word) > 1 and word.isalpha():
        return "<unk-allcaps>"                                       # UAE, IATA
    lower = word.lower()
    for name, pattern in UNKNOWN_CLASSES:
        if pattern.search(lower):
            return name
    return "<unk>"


class HMMTagger:
    """fit(tagged_sentences) then tag(words). Tagged sentences = lists of (word, tag)."""

    def __init__(self, k_transition: float = 0.1, k_emission: float = 0.001, rare_threshold: int = 1,
                 tag_map: dict | None = None):
        """tag_map: if given, the model is trained on fine tags and each predicted tag is mapped
        afterwards (e.g. Penn Treebank PRP$ -> universal PRON)."""
        self.k_transition = k_transition
        self.k_emission = k_emission
        self.rare_threshold = rare_threshold
        self.tag_map = tag_map

    # ---- training: count and normalise -----------------------------------------------------

    def _observation(self, word: str) -> str:
        """The emission symbol of a word: itself (lower case) if known, else its class."""
        lower = word.lower()
        return lower if lower in self.word_index else unknown_class(word)

    def fit(self, tagged_sentences) -> "HMMTagger":
        word_counts = Counter(w.lower() for sent in tagged_sentences for w, _ in sent)
        known = sorted(w for w, c in word_counts.items() if c > self.rare_threshold)
        classes = ["<unk-cap>", "<unk-allcaps>", "<unk>"] + [name for name, _ in UNKNOWN_CLASSES]
        self.tags = sorted({t for sent in tagged_sentences for _, t in sent})
        self.tag_index = {t: i for i, t in enumerate(self.tags)}
        self.vocab = known + classes
        self.word_index = {w: i for i, w in enumerate(known)}       # classes are not "known" words
        self.symbol_index = {w: i for i, w in enumerate(self.vocab)}
        n_tags, n_symbols = len(self.tags), len(self.vocab)

        # Rows: previous tag (START is row n_tags); columns: next tag (END is column n_tags).
        trans = np.zeros((n_tags + 1, n_tags + 1))
        emit = np.zeros((n_tags, n_symbols))
        for sent in tagged_sentences:
            prev = n_tags                                               # START
            for word, tag in sent:
                t = self.tag_index[tag]
                trans[prev, t] += 1
                emit[t, self.symbol_index[self._observation(word)]] += 1
                prev = t
            trans[prev, n_tags] += 1                                    # -> END

        # Add-k smoothing, then log. Transition rows exclude impossible START->END.
        k = self.k_transition
        self.log_start = np.log((trans[n_tags, :n_tags] + k) / (trans[n_tags, :n_tags].sum() + k * n_tags))
        rows = trans[:n_tags]                                           # from a real tag
        self.log_trans = np.log((rows[:, :n_tags] + k) / (rows.sum(1, keepdims=True) + k * (n_tags + 1)))
        self.log_end = np.log((rows[:, n_tags] + k) / (rows.sum(1) + k * (n_tags + 1)))
        ke = self.k_emission
        self.log_emit = np.log((emit + ke) / (emit.sum(1, keepdims=True) + ke * n_symbols))
        return self

    # ---- decoding: Viterbi in log space -----------------------------------------------------

    def viterbi(self, symbols: list[int]) -> list[int]:
        """Most likely tag indices for a sequence of emission symbol indices."""
        n = len(symbols)
        if n == 0:
            return []
        n_tags = len(self.tags)
        score = np.empty((n, n_tags))                   # best log prob of a path ending in tag j at i
        back = np.zeros((n, n_tags), dtype=int)         # which previous tag that best path came from
        score[0] = self.log_start + self.log_emit[:, symbols[0]]
        for i in range(1, n):
            # candidates[p, j] = best path to previous tag p, then the step p -> j
            candidates = score[i - 1][:, None] + self.log_trans
            back[i] = candidates.argmax(axis=0)
            score[i] = candidates.max(axis=0) + self.log_emit[:, symbols[i]]
        last = int((score[-1] + self.log_end).argmax())
        path = [last]
        for i in range(n - 1, 0, -1):                   # follow the back-pointers from the end
            path.append(int(back[i, path[-1]]))
        return path[::-1]

    def tag(self, words: list[str]) -> list[tuple[str, str]]:
        symbols = [self.symbol_index[self._observation(w)] for w in words]
        tags = [self.tags[i] for i in self.viterbi(symbols)]
        if self.tag_map:
            tags = [self.tag_map.get(t, t) for t in tags]
        return list(zip(words, tags))

    def sequence_log_prob(self, words: list[str], tags: list[str]) -> float:
        """log P(tags, words): used by the tests to check Viterbi against brute force."""
        s = [self.symbol_index[self._observation(w)] for w in words]
        t = [self.tag_index[x] for x in tags]
        lp = self.log_start[t[0]] + self.log_emit[t[0], s[0]]
        for i in range(1, len(t)):
            lp += self.log_trans[t[i - 1], t[i]] + self.log_emit[t[i], s[i]]
        return float(lp + self.log_end[t[-1]])

    # ---- saving (numpy + json only: tagging needs neither NLTK nor torch) -------------------

    def save(self, folder: str | Path) -> None:
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(folder / "hmm.npz", log_start=self.log_start, log_trans=self.log_trans,
                            log_end=self.log_end, log_emit=self.log_emit.astype(np.float32))
        (folder / "hmm.json").write_text(json.dumps({
            "tags": self.tags, "vocab": self.vocab, "n_known": len(self.word_index),
            "k_transition": self.k_transition, "k_emission": self.k_emission,
            "rare_threshold": self.rare_threshold, "tag_map": self.tag_map}, ensure_ascii=False),
            encoding="utf-8")

    @classmethod
    def load(cls, folder: str | Path) -> "HMMTagger":
        folder = Path(folder)
        info = json.loads((folder / "hmm.json").read_text(encoding="utf-8"))
        self = cls(info["k_transition"], info["k_emission"], info["rare_threshold"], info.get("tag_map"))
        self.tags, self.vocab = info["tags"], info["vocab"]
        self.tag_index = {t: i for i, t in enumerate(self.tags)}
        self.word_index = {w: i for i, w in enumerate(self.vocab[:info["n_known"]])}
        self.symbol_index = {w: i for i, w in enumerate(self.vocab)}
        with np.load(folder / "hmm.npz") as z:
            self.log_start, self.log_trans, self.log_end = z["log_start"], z["log_trans"], z["log_end"]
            self.log_emit = z["log_emit"].astype(np.float64)
        return self


# ---- baseline and evaluation ----------------------------------------------------------------

class MostFrequentTagBaseline:
    """Each known word gets the tag it had most often in training; unknown words get the most
    frequent tag overall (NOUN). Ignores context entirely: the HMM must beat this."""

    def fit(self, tagged_sentences) -> "MostFrequentTagBaseline":
        counts: dict[str, Counter] = {}
        for sent in tagged_sentences:
            for w, t in sent:
                counts.setdefault(w.lower(), Counter())[t] += 1
        self.best = {w: c.most_common(1)[0][0] for w, c in counts.items()}
        self.default = Counter(t for sent in tagged_sentences for _, t in sent).most_common(1)[0][0]
        return self

    def tag(self, words: list[str]) -> list[tuple[str, str]]:
        return [(w, self.best.get(w.lower(), self.default)) for w in words]


def evaluate(gold_sentences, predicted_sentences, known_words: set | None = None) -> dict:
    """Token accuracy overall, for known / unknown words, and per gold tag (= recall of that tag),
    plus the most frequent confusions (gold -> predicted)."""
    gold = [t for s in gold_sentences for _, t in s]
    pred = [t for s in predicted_sentences for _, t in s]
    words = [w.lower() for s in gold_sentences for w, _ in s]
    correct = [g == p for g, p in zip(gold, pred)]
    out = {"tokens": len(gold), "accuracy": round(float(np.mean(correct)), 4), "per_tag": {}}
    for tag in sorted(set(gold)):
        idx = [i for i, g in enumerate(gold) if g == tag]
        out["per_tag"][tag] = {"n": len(idx), "accuracy": round(float(np.mean([correct[i] for i in idx])), 4)}
    if known_words is not None:
        for name, flag in (("known_words", True), ("unknown_words", False)):
            idx = [i for i, w in enumerate(words) if (w in known_words) == flag]
            out[name] = {"tokens": len(idx),
                         "accuracy": round(float(np.mean([correct[i] for i in idx])), 4) if idx else None}
    confusions = Counter((g, p) for g, p in zip(gold, pred) if g != p)
    out["top_confusions"] = [{"gold": g, "predicted": p, "count": c} for (g, p), c in confusions.most_common(10)]
    return out


# ---- corpus and split -----------------------------------------------------------------------

def load_treebank_fine() -> list[list[tuple[str, str]]]:
    """The 45 Penn Treebank tags, without the -NONE- empty elements."""
    from nltk.corpus import treebank
    return [[(w, t) for w, t in sent if t != "-NONE-"] for sent in treebank.tagged_sents()]


def universal_map(fine_sentences) -> dict:
    from nltk.tag.mapping import map_tag
    return {t: map_tag("en-ptb", "universal", t) for t in {t for s in fine_sentences for _, t in s}}


def to_universal(fine_sentences, mapping: dict) -> list[list[tuple[str, str]]]:
    return [[(w, mapping[t]) for w, t in s] for s in fine_sentences]


def load_treebank_universal() -> list[list[tuple[str, str]]]:
    fine = load_treebank_fine()
    return to_universal(fine, universal_map(fine))


def unique_sentences(sentences):
    """Drop sentences whose words repeat an earlier sentence (the Treebank sample has 11, e.g.
    "Who 's telling the truth ?"), so the same sentence can never be in both train and test.
    Keyed on the words only, so the fine-tag and universal-tag versions keep the same sentences."""
    seen, out = set(), []
    for s in sentences:
        key = tuple(w for w, _ in s)
        if key not in seen:
            seen.add(key)
            out.append(s)
    return out


def split_sentences(sentences, seed: int = 42, dev: float = 0.1, test: float = 0.1):
    """Remove repeated sentences, shuffle once with a fixed seed, then 80% train / 10% development /
    10% test. Any tagger given the same sentence list gets exactly the same three splits."""
    sentences = unique_sentences(sentences)
    order = np.random.default_rng(seed).permutation(len(sentences))
    n_test, n_dev = int(round(len(sentences) * test)), int(round(len(sentences) * dev))
    pick = lambda idx: [sentences[i] for i in idx]  # noqa: E731
    return pick(order[n_test + n_dev:]), pick(order[n_test:n_test + n_dev]), pick(order[:n_test])


# ---- applying the tagger to mentions: nouns and noun phrases for MT ---------------------------

# Treebank-style tokens: "don't" -> "do" "n't", "Emirates'" -> "Emirates" "'", punctuation apart.
_TOKEN = re.compile(r"[A-Za-z]+(?=n't\b)|n't\b|'(?:s|re|ve|ll|d|m)\b|\d+(?:[.,:/]\d+)*|\w+(?:-\w+)*|[^\w\s]",
                    re.IGNORECASE)


def tokenize_en(text: str) -> list[str]:
    # Phones type curly apostrophes (don’t): make them straight so "n't" splits as in Treebank.
    return _TOKEN.findall((text or "").replace("’", "'").replace("‘", "'"))


def nouns_and_phrases(tagged: list[tuple[str, str]]) -> tuple[list[str], list[str]]:
    """Nouns: every NOUN token (lower case, 2+ letters). Noun phrases: maximal runs of
    ADJ/NOUN/NUM ending in a NOUN with at least two words ("business class", "new a350 seats")."""
    nouns = [w.lower() for w, t in tagged if t == "NOUN" and len(w) > 1 and any(c.isalpha() for c in w)]
    phrases, run = [], []
    for w, t in tagged + [("", "END")]:
        if t in ("ADJ", "NOUN", "NUM"):
            run.append((w.lower(), t))
            continue
        while run and run[-1][1] != "NOUN":                # a phrase must end in a noun
            run.pop()
        if len(run) >= 2:
            phrases.append(" ".join(w for w, _ in run))
        run = []
    return nouns, phrases


def tag_text(tagger: HMMTagger, text: str) -> list[tuple[str, str]]:
    """Tag a social-media text. Treebank sentences almost always end with ".", so the model
    expects the last word to be punctuation; comments often have none ("crew were friendly"
    -> "friendly" tagged "."). A "." is added when missing and removed after tagging."""
    tokens = tokenize_en(text)
    if not tokens:
        return []
    added = tokens[-1] not in {".", "!", "?"}
    tagged = tagger.tag(tokens + ["."] if added else tokens)
    return tagged[:-1] if added else tagged


def pos_columns(tagger: HMMTagger, text: str) -> dict:
    nouns, phrases = nouns_and_phrases(tag_text(tagger, text))
    return {"pos_nouns": "|".join(nouns), "pos_noun_phrases": "|".join(phrases)}
