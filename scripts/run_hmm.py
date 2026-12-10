"""Train, tune and evaluate the HMM POS tagger (task 4), and compare it with NLTK's
HiddenMarkovModelTagger and a most-frequent-tag baseline on the SAME train/test split.

    python scripts/run_hmm.py

Needs: pip install nltk ; python -m nltk.downloader treebank universal_tagset
Saves models/hmm_pos/ (numpy + json: tagging new text needs neither NLTK nor torch) and
reports/hmm_pos_results.json. preprocess.py then adds pos_nouns / pos_noun_phrases to English
mentions when models/hmm_pos/ exists.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from smm.config import ROOT  # noqa: E402
from smm.models import hmm_pos as h  # noqa: E402

GRID = {"tagset": ["universal", "penn_fine_mapped"], "k_transition": [0.01, 0.1, 1.0],
        "k_emission": [0.0001, 0.001, 0.01], "rare_threshold": [1, 2]}


def tag_all(tagger, sentences) -> tuple[list, float]:
    start = time.time()
    out = [tagger.tag([w for w, _ in s]) for s in sentences]
    return out, round(time.time() - start, 2)


def main() -> None:
    fine = h.load_treebank_fine()
    mapping = h.universal_map(fine)
    universal = h.to_universal(fine, mapping)
    # The same seeded permutation for both versions, so the sentences in each split are identical.
    data = {"universal": h.split_sentences(universal), "penn_fine_mapped": h.split_sentences(fine)}
    train, dev, test = data["universal"]                       # gold labels are always universal
    # Checks written to the report: both versions hold the same sentences in each split, and no
    # dev/test sentence is also a training sentence. Every model below is fitted on `train` only
    # (its vocabulary and probabilities); dev is used only to choose settings, test only to score.
    words = lambda sent: tuple(w for w, _ in sent)  # noqa: E731
    train_set = {words(x) for x in train}
    checks = {"duplicate_sentences_removed": len(universal) - len(h.unique_sentences(universal)),
              "same_sentences_for_both_tagsets": all(
                  [words(a) for a in data["universal"][i]] == [words(b) for b in data["penn_fine_mapped"][i]]
                  for i in range(3)),
              "dev_sentences_in_train": sum(words(x) in train_set for x in dev),
              "test_sentences_in_train": sum(words(x) in train_set for x in test),
              "fitted_on": "train only (vocabulary, transition and emission counts, baseline tags); "
                           "dev only for tuning; test only for scoring",
              "known_word": "a test word (lower-cased) that occurs in train; otherwise unknown (OOV)"}
    assert checks["same_sentences_for_both_tagsets"] and not checks["test_sentences_in_train"]
    known = {w.lower() for s in train for w, _ in s}

    def make(tagset, kt, ke, rare):
        tag_map = mapping if tagset == "penn_fine_mapped" else None
        return h.HMMTagger(kt, ke, rare, tag_map).fit(data[tagset][0])

    # 1. Tune the tagset, smoothing and the rare-word threshold on the development set only.
    tuning = []
    for tagset in GRID["tagset"]:
        for kt in GRID["k_transition"]:
            for ke in GRID["k_emission"]:
                for rare in GRID["rare_threshold"]:
                    acc = h.evaluate(dev, tag_all(make(tagset, kt, ke, rare), dev)[0])["accuracy"]
                    tuning.append({"tagset": tagset, "k_transition": kt, "k_emission": ke,
                                   "rare_threshold": rare, "dev_accuracy": acc})
    best = max(tuning, key=lambda r: (r["dev_accuracy"], -r["k_transition"], -r["k_emission"]))
    best_universal = max((r for r in tuning if r["tagset"] == "universal"), key=lambda r: r["dev_accuracy"])
    print(f"best on dev: {best}")
    params = (best["tagset"], best["k_transition"], best["k_emission"], best["rare_threshold"])

    # 2. Final models, all trained on the same train sentences, evaluated on the same test ones.
    results = {}
    start = time.time()
    mine = make(*params)
    fit_time = round(time.time() - start, 2)
    pred, tag_time = tag_all(mine, test)
    results["my_hmm_viterbi"] = {**h.evaluate(test, pred, known), "settings": best,
                                 "train_seconds": fit_time, "tag_seconds": tag_time}
    alt = make("universal", best_universal["k_transition"], best_universal["k_emission"],
               best_universal["rare_threshold"])
    results["my_hmm_viterbi_universal_tags"] = {**h.evaluate(test, tag_all(alt, test)[0], known),
                                                "settings": best_universal}

    # Ablation: the chosen HMM, but every unknown word is one symbol "<unk>" (no word classes).
    original = h.unknown_class
    h.unknown_class = lambda word: "<unk>"
    try:
        results["my_hmm_single_unk_ablation"] = h.evaluate(test, tag_all(make(*params), test)[0], known)
    finally:
        h.unknown_class = original

    from nltk.tag.hmm import HiddenMarkovModelTagger
    start = time.time()
    nltk_hmm = HiddenMarkovModelTagger.train(train)
    nltk_fit = round(time.time() - start, 2)
    pred, nltk_tag = tag_all(nltk_hmm, test)
    results["nltk_hidden_markov_model_tagger"] = {**h.evaluate(test, pred, known), "trained_on": "universal tags",
                                                  "train_seconds": nltk_fit, "tag_seconds": nltk_tag}
    nltk_fine = HiddenMarkovModelTagger.train(data["penn_fine_mapped"][0])
    pred = [[(w, mapping[t]) for w, t in s] for s in tag_all(nltk_fine, test)[0]]
    results["nltk_hidden_markov_model_tagger_fine_mapped"] = {**h.evaluate(test, pred, known),
                                                              "trained_on": "Penn tags, mapped to universal"}

    baseline = h.MostFrequentTagBaseline().fit(train)
    results["most_frequent_tag_baseline"] = h.evaluate(test, tag_all(baseline, test)[0], known)

    mine.save(ROOT / "models" / "hmm_pos")
    examples = ["Emirates cancelled my flight to London and the app crashed during check-in.",
                "The new A350 business class seats on Qatar Airways are amazing!",
                "Etihad's lounge in Abu Dhabi was crowded but the cabin crew were friendly."]
    report = {
        "corpus": {"name": "Penn Treebank sample in NLTK (Wall Street Journal), universal tagset",
                   "citation": ["Marcus, M., Santorini, B. & Marcinkiewicz, M. A. (1993). Building a Large "
                                "Annotated Corpus of English: The Penn Treebank. Computational Linguistics 19(2).",
                                "Petrov, S., Das, D. & McDonald, R. (2012). A Universal Part-of-Speech Tagset. LREC.",
                                "Bird, S., Klein, E. & Loper, E. (2009). Natural Language Processing with Python. "
                                "O'Reilly (NLTK)."],
                   "sentences": len(universal), "tokens": sum(len(s) for s in universal),
                   "removed": "-NONE- empty elements (traces such as *T*-1); repeated sentences before splitting",
                   "output_tags": sorted(set(mapping.values()))},
        "split": {"seed": 42, "rule": "one seeded shuffle of the sentences, then 80/10/10", "train_sentences": len(train), "dev_sentences": len(dev), "test_sentences": len(test),
                  "test_tokens": sum(len(s) for s in test), "checks": checks,
                  "test_unknown_token_share": round(sum(w.lower() not in known for s in test for w, _ in s)
                                                    / sum(len(s) for s in test), 4)},
        "tuning_on_dev": tuning, "chosen": best, "test": results,
        "test_known_vs_unknown": {name: {"all": r["accuracy"], "known": r["known_words"]["accuracy"],
                                         "unknown": r["unknown_words"]["accuracy"]}
                                  for name, r in results.items()},
        "examples": {e: h.tag_text(mine, e) for e in examples},
        "arabic": ("not covered: NLTK has no Arabic tagged corpus, and Arabic words must be segmented "
                   "first (article + noun + pronoun in one written word); Arabic rows get empty POS columns"),
    }
    (ROOT / "reports" / "hmm_pos_results.json").write_text(json.dumps(report, indent=2, ensure_ascii=False),
                                                         encoding="utf-8")
    print(f"test tokens: {report['split']['test_tokens']} (unknown {report['split']['test_unknown_token_share']:.1%})")
    for name, r in results.items():
        print(f"  {name:<34} accuracy {r['accuracy']:.4f}   known {r['known_words']['accuracy']:.4f}   "
              f"unknown {r['unknown_words']['accuracy']:.4f}")
    for e, tagged in report["examples"].items():
        print("  " + " ".join(f"{w}/{t}" for w, t in tagged))


if __name__ == "__main__":
    main()
