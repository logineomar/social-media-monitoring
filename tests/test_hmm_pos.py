"""Task 4: the HMM POS tagger - Viterbi correctness, log space, smoothing, unknown words, and a
comparison with NLTK's HiddenMarkovModelTagger and a most-frequent-tag baseline."""
import itertools
import math

import numpy as np
import pytest

from smm.models.hmm_pos import (HMMTagger, MostFrequentTagBaseline, evaluate, nouns_and_phrases, tag_text,
                                tokenize_en, unknown_class)

TOY = [[("the", "DET"), ("crew", "NOUN"), ("smiled", "VERB")],
       [("the", "DET"), ("flight", "NOUN"), ("left", "VERB")],
       [("a", "DET"), ("seat", "NOUN"), ("broke", "VERB")],
       [("they", "PRON"), ("fly", "VERB"), ("often", "ADV")],
       [("we", "PRON"), ("fly", "VERB"), ("the", "DET"), ("plane", "NOUN")],
       [("the", "DET"), ("fly", "NOUN"), ("buzzed", "VERB")]]


def test_viterbi_finds_the_same_path_as_brute_force():
    m = HMMTagger(0.1, 0.01, rare_threshold=0).fit(TOY)
    for words in (["the", "fly", "left"], ["we", "fly", "the", "crew"], ["a", "plane", "smiled", "often"]):
        best = max(itertools.product(m.tags, repeat=len(words)),
                   key=lambda tags: m.sequence_log_prob(words, list(tags)))
        assert [t for _, t in m.tag(words)] == list(best)


def test_context_decides_ambiguous_word():
    m = HMMTagger(0.1, 0.01, rare_threshold=0).fit(TOY)
    assert m.tag(["we", "fly"])[1][1] == "VERB"
    assert m.tag(["the", "fly", "buzzed"])[1][1] == "NOUN"


def test_log_space_does_not_underflow_on_long_input():
    m = HMMTagger(0.1, 0.01, rare_threshold=0).fit(TOY)
    words = ["the", "crew", "smiled"] * 400                        # 1,200 words
    tagged = m.tag(words)
    assert len(tagged) == 1200 and tagged[:3] == [("the", "DET"), ("crew", "NOUN"), ("smiled", "VERB")]
    assert math.isfinite(m.sequence_log_prob(words, [t for _, t in tagged]))
    assert np.prod(np.exp(m.log_emit[:, 0])) >= 0                  # a plain product would be 0.0


def test_smoothing_gives_unseen_events_a_finite_log_probability():
    m = HMMTagger(0.1, 0.01, rare_threshold=0).fit(TOY)
    assert np.isfinite(m.log_trans).all() and np.isfinite(m.log_emit).all() and np.isfinite(m.log_start).all()
    # rows are probability distributions (transitions include the END column)
    assert np.allclose(np.exp(m.log_trans).sum(1) + np.exp(m.log_end), 1.0)
    assert np.allclose(np.exp(m.log_emit).sum(1), 1.0) and np.isclose(np.exp(m.log_start).sum(), 1.0)


@pytest.mark.parametrize("word,cls", [("Dubai", "<unk-cap>"), ("IATA", "<unk-allcaps>"), ("3,500", "<unk-num>"),
                                      ("rebooking", "<unk-ing>"), ("upgraded", "<unk-ed>"), ("quickly", "<unk-ly>"),
                                      ("cancellation", "<unk-tion>"), ("well-known", "<unk-hyphen>"),
                                      ("lounges", "<unk-s>"), ("zzz", "<unk>")])
def test_unknown_word_classes(word, cls):
    assert unknown_class(word) == cls


def test_unknown_words_are_tagged_through_their_class():
    m = HMMTagger(0.1, 0.01, rare_threshold=1).fit(TOY * 3)      # words seen once -> classes learn
    assert m.tag(["the", "cabinzzz", "left"])[1][1] == "NOUN"     # never seen, context -> NOUN


def test_save_and_load(tmp_path):
    m = HMMTagger(0.1, 0.01, rare_threshold=0, tag_map={"NOUN": "N"}).fit(TOY)
    m.save(tmp_path / "h")
    loaded = HMMTagger.load(tmp_path / "h")
    assert loaded.tag(["the", "fly", "left"]) == m.tag(["the", "fly", "left"]) == \
        [("the", "DET"), ("fly", "N"), ("left", "VERB")]


def test_tokenizer_tag_text_and_noun_phrases():
    assert tokenize_en("Etihad's crew don’t care!") == ["Etihad", "'s", "crew", "do", "n't", "care", "!"]
    nouns, phrases = nouns_and_phrases([("the", "DET"), ("new", "ADJ"), ("business", "NOUN"), ("class", "NOUN"),
                                        ("is", "VERB"), ("great", "ADJ"), ("crew", "NOUN")])
    assert nouns == ["business", "class", "crew"] and phrases == ["new business class", "great crew"]
    m = HMMTagger(0.1, 0.01, rare_threshold=0).fit([s + [(".", ".")] for s in TOY])
    assert [w for w, _ in tag_text(m, "the crew smiled")] == ["the", "crew", "smiled"]   # added "." removed


def test_baseline_and_evaluate():
    b = MostFrequentTagBaseline().fit(TOY)
    assert b.tag(["fly", "unseen"]) == [("fly", "VERB"), ("unseen", "VERB")]   # VERB: 7 of 18 toy tags
    r = evaluate([[("a", "DET"), ("fly", "NOUN")]], [[("a", "DET"), ("fly", "VERB")]], known_words={"a"})
    assert r["accuracy"] == 0.5 and r["per_tag"]["NOUN"]["accuracy"] == 0.0
    assert r["unknown_words"]["accuracy"] == 0.0 and r["top_confusions"][0]["gold"] == "NOUN"


def test_my_viterbi_beats_nltk_hmm_and_baseline_on_the_same_split():
    """Addition B: same train / test sentences for all three taggers (treebank subset, fast)."""
    pytest.importorskip("nltk")
    from smm.models import hmm_pos as h
    try:
        fine = h.load_treebank_fine()
    except LookupError:
        pytest.skip("run: python -m nltk.downloader treebank universal_tagset")
    from nltk.tag.hmm import HiddenMarkovModelTagger
    mapping = h.universal_map(fine)
    train_f, _, test_f = h.split_sentences(fine)
    train_f, test_f = train_f[:1500], test_f[:150]
    train_u, test_u = h.to_universal(train_f, mapping), h.to_universal(test_f, mapping)
    known = {w.lower() for s in train_u for w, _ in s}
    words = [[w for w, _ in s] for s in test_u]
    mine = HMMTagger(1.0, 0.01, 1, tag_map=mapping).fit(train_f)
    nltk_hmm = HiddenMarkovModelTagger.train(train_u)
    base = MostFrequentTagBaseline().fit(train_u)
    acc = {name: evaluate(test_u, [t.tag(w) for w in words], known)["accuracy"]
           for name, t in (("mine", mine), ("nltk", nltk_hmm), ("baseline", base))}
    assert acc["mine"] > acc["nltk"] and acc["mine"] > acc["baseline"]
    assert acc["mine"] > 0.93


def test_unique_sentences_keeps_the_first_copy_and_ignores_tags():
    from smm.models.hmm_pos import split_sentences, unique_sentences
    a = [("who", "PRON"), ("?", ".")]
    sents = [a, [("the", "DET"), ("crew", "NOUN")], [("who", "WP"), ("?", ".")]]   # same words, other tags
    assert unique_sentences(sents) == sents[:2]
    many = [[(f"w{i}", "NOUN")] for i in range(50)] * 2                         # every sentence twice
    train, dev, test = split_sentences(many)
    assert len(train) + len(dev) + len(test) == 50
    assert not {s[0][0] for s in test} & {s[0][0] for s in train}


def test_no_test_sentence_appears_in_training_and_both_tagsets_share_the_split():
    """The real Treebank split used in reports/hmm_pos_results.json."""
    pytest.importorskip("nltk")
    from smm.models import hmm_pos as h
    try:
        fine = h.load_treebank_fine()
    except LookupError:
        pytest.skip("run: python -m nltk.downloader treebank universal_tagset")
    universal = h.to_universal(fine, h.universal_map(fine))
    words = lambda s: tuple(w for w, _ in s)  # noqa: E731
    split_f, split_u = h.split_sentences(fine), h.split_sentences(universal)
    for part_f, part_u in zip(split_f, split_u):                 # identical sentences, in the same order
        assert [words(s) for s in part_f] == [words(s) for s in part_u]
    train, dev, test = split_u
    in_train = {words(s) for s in train}
    assert not any(words(s) in in_train for s in test)
    assert not any(words(s) in in_train for s in dev)
    assert not {words(s) for s in test} & {words(s) for s in dev}
