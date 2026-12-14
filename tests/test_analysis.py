"""Tests for part 2 (audience, keywords, NER helpers, validation scoring). No models needed."""
import pandas as pd
import pytest

from smm.analysis import audience as aud
from smm.analysis.coherence import topic_diversity, unigram_words
from smm.analysis.data import prepare
from smm.analysis.keywords import aggregate
from smm.analysis.ner import (chunk_text, combine, compile_products, find_products, parse_entities,
                              to_string, top_entities)
from smm.analysis.topics import split_indices
from smm.analysis.validation import (ner_confusion, score_ner, score_ner_sheet, score_topic_sheet,
                                    topic_sample)


def _df():
    rows = [
        # id, kind, channel, created_at, likes, lang, parent
        ("v1", "video", "Sam Chui", "2025-03-03T10:00:00+00:00", 0, "en", None),
        ("c1", "comment", "Sam Chui", "2025-03-03T18:10:00+00:00", 10, "en", "v1"),
        ("c2", "comment", "Sam Chui", "2025-03-03T19:20:00+00:00", 2, "en", "v1"),
        ("c3", "comment", "Sam Chui", "2025-03-04T19:40:00+00:00", 4, "ar", "v1"),
        ("c4", "comment", "Emirates", "2025-03-09T03:00:00+00:00", 0, "en", "v2"),
        ("a1", "article", "Reuters", "2025-04-01T07:00:00+00:00", 0, "ar", None),
    ]
    df = pd.DataFrame([{"id": i, "kind": k, "channel": ch, "created_at": t, "engagement": e, "lang": lang,
                        "source": "news_rss" if k == "article" else "youtube", "brand": "Emirates",
                        "title": "t", "extra": {"parent_video_id": p} if p else {},
                        "tokens_nostop": ["a"]} for i, k, ch, t, e, lang, p in rows])
    return prepare(df)


def test_prepare_adds_time_and_video_columns():
    df = _df()
    assert df.loc[df.id == "c1", "hour"].item() == 18
    assert df.loc[df.id == "c1", "weekday"].item() == "Monday"
    assert df.loc[df.id == "v1", "video_id"].item() == "v1"      # a video is its own group
    assert df.loc[df.id == "c2", "video_id"].item() == "v1"      # a comment joins its video
    assert pd.isna(df.loc[df.id == "a1", "video_id"].item())


def test_activity_counts_only_audience_comments():
    df = _df()
    hours = aud.by_hour(df)
    assert len(hours) == 24 and hours.sum() == 4                 # videos and articles excluded
    assert hours[19] == 2
    assert aud.by_weekday(df)["Monday"] == 2
    assert aud.weekday_hour_matrix(df).shape == (7, 24)


def test_by_channel_ranks_and_counts():
    ch = aud.by_channel(_df(), top=None)
    top = ch.iloc[0]
    assert top.channel == "Sam Chui" and top.mentions == 4 and top.comments == 3
    assert top.ar_share == 25.0
    assert top["popular_%"] == 33.3                              # 1 of 3 comments has 10+ likes


def test_timing_can_skip_upload_burst():
    df = _df()             # v1 uploaded 03-03 10:00; c1 (8 h), c2 (9 h), c3 (34 h) are under it
    assert aud.by_hour(df).sum() == 4
    late = aud.by_hour(df, exclude_first_hours=48)
    assert late.sum() == 1 and late[3] == 1                      # only c4 is left: its video's upload is unknown


def test_engagement_uses_popular_share_not_mean():
    df = pd.DataFrame({"kind": "comment", "t": ["viral"] * 10 + ["steady"] * 10,
                       "engagement": [5000] + [0] * 9 + [12] * 5 + [0] * 5})
    e = aud.engagement_by(df, "t", min_count=5)
    assert e.index[0] == "steady"                                # 50% popular beats one viral comment
    assert e.loc["viral", "mean_likes"] > e.loc["steady", "mean_likes"]


def test_peak_window_wraps_past_midnight():
    counts = pd.Series(0, index=range(24))
    counts[23], counts[0], counts[1] = 5, 5, 5
    assert aud.peak_window(counts) == (23, 2, 100.0)


def test_recommendations_mention_peak_and_channel():
    df = pd.concat([_df()] * 10, ignore_index=True)
    recs = aud.recommendations(df)
    text = " ".join(recs)
    assert "Sam Chui" in text and "UTC" in text and "Arabic" in text
    assert any("own channel" in r for r in recs)


def test_recommendations_without_comments():
    df = _df()
    assert "No audience comments" in aud.recommendations(df[df.kind != "comment"])[0]


def test_unigram_words_and_diversity():
    assert unigram_words(["business class", "class", "seat"]) == ["business", "class", "seat"]
    assert topic_diversity([["a", "b"], ["a", "c"]]) == 0.75


def test_keyword_aggregation_sums_scores_per_group():
    kws = [[("crew", 0.5), ("seat", 0.2)], [("crew", 0.4)], [("food", 0.9)]]
    d = aggregate(kws, ["en", "en", "ar"])
    en = d[d.group == "en"]
    assert en.iloc[0].keyword == "crew" and en.iloc[0].score == 0.9 and en.iloc[0].mentions == 2


PRODUCTS = {"Premium Economy": ["premium economy"], "Economy Class": ["economy"],
            "Airbus A380": ["a380"], "Business Class": ["business class", "درجة رجال الأعمال"]}


def test_products_longest_alias_wins():
    pats = compile_products(PRODUCTS)
    assert find_products("premium economy on the a380", pats) == ["Premium Economy", "Airbus A380"]
    assert find_products("economy was fine", pats) == ["Economy Class"]


def test_products_whole_words_and_arabic_normalization():
    pats = compile_products(PRODUCTS)
    assert find_products("economyplus", pats) == []
    assert find_products("الدرجه: درجه رجال الاعمال ممتازه", pats) == ["Business Class"]


def test_chunk_text_respects_limit_and_keeps_words():
    text = ("The crew was great. " * 100).strip()
    chunks = chunk_text(text, max_chars=200)
    assert all(len(c) <= 201 for c in chunks)
    assert " ".join(chunks).split() == text.split()


def test_entity_string_round_trip():
    ents = [("Dubai", "LOC"), ("Sam Chui", "PER")]
    assert parse_entities(to_string(ents)) == ents
    assert parse_entities("dubai | loc ; broken ; | PER") == [("dubai", "LOC")]
    assert combine([[("Dubai", "LOC")]], [["Airbus A380"]]) == [[("Dubai", "LOC"), ("Airbus A380", "PRODUCT")]]


def test_top_entities_merges_variants_and_excludes_brand():
    ents = [[("Dubai", "LOC"), ("Emirates", "ORG")], [("dubai", "LOC"), ("Dubai", "LOC")], [("London", "LOC")]]
    t = top_entities(ents, exclude={"emirates"})
    assert t.iloc[0].entity == "Dubai" and t.iloc[0].mentions == 2    # counted once per mention
    assert "Emirates" not in set(t.entity)


def test_score_ner_precision_recall_f1():
    gold = [[("Dubai", "LOC"), ("Sam Chui", "PER")], [("A380", "PRODUCT")]]
    pred = [[("dubai", "LOC"), ("Sam Chui", "ORG")], [("A380", "PRODUCT"), ("London", "LOC")]]
    s = score_ner(gold, pred).set_index("type")
    assert s.loc["ALL (micro)", "tp"] == 2 and s.loc["ALL (micro)", "fp"] == 2 and s.loc["ALL (micro)", "fn"] == 1
    assert s.loc["ALL (micro)", "precision"] == 0.5
    assert s.loc["ALL (micro)", "recall"] == pytest.approx(0.667, abs=1e-3)
    assert s.loc["PER", "recall"] == 0.0                     # right span, wrong type = miss


def test_score_ner_sheet_skips_empty_and_dash_means_none():
    sheet = pd.DataFrame({"id": ["1", "2", "3"], "gold_entities": ["Dubai | LOC", "-", ""]})
    preds = pd.DataFrame({"id": ["1", "2", "3"], "entities": ["Dubai | LOC", "London | LOC", "Paris | LOC"]})
    s = score_ner_sheet(sheet, preds).set_index("type")
    assert s.loc["ALL (micro)", "tp"] == 1 and s.loc["ALL (micro)", "fp"] == 1    # row 3 not labelled


def test_topic_sample_and_scoring():
    df = pd.DataFrame({"id": list("abcdefg"), "topic": [0, 0, 0, 1, 1, -1, -1],
                       "topic_label": ["T0"] * 3 + ["T1"] * 2 + ["out"] * 2, "topic_words": "w",
                       "text_clean": "text"})
    s = topic_sample(df, per_topic=2)
    assert len(s) == 4 and -1 not in set(s.topic)
    s["fits_topic"] = ["y", "n", "Y", ""]
    summary, per = score_topic_sheet(s)
    assert summary["labelled"] == 3 and summary["precision_%"] == pytest.approx(66.7)


def test_ner_confusion_matrix():
    gold = [[("Dubai", "LOC"), ("Sam Chui", "PER"), ("Skywards", "PRODUCT")]]
    pred = [[("dubai", "LOC"), ("Sam Chui", "ORG"), ("London", "LOC")]]
    m = ner_confusion(gold, pred)
    assert m.loc["LOC", "LOC"] == 1               # correct
    assert m.loc["PER", "ORG"] == 1               # found, wrong type
    assert m.loc["PRODUCT", "MISSED"] == 1        # not found
    assert m.loc["NOT AN ENTITY", "LOC"] == 1     # invented
    assert m.values.sum() == 4


def test_split_is_stratified_and_disjoint():
    df = pd.DataFrame({"source": ["youtube"] * 80 + ["news_rss"] * 20,
                       "lang": (["en"] * 60 + ["ar"] * 20) + (["en"] * 10 + ["ar"] * 10)})
    train, test = split_indices(df, 0.2, seed=1)
    assert len(test) == 20 and not set(train) & set(test) and len(train) + len(test) == 100
    t = df.iloc[test]
    assert (t.source == "news_rss").sum() == 4 and ((t.source == "youtube") & (t.lang == "ar")).sum() == 4


def test_new_arabic_aliases_and_hall_is_not_lounge():
    import json
    from smm.config import ROOT
    products = json.load(open(ROOT / "config.json", encoding="utf-8"))["analysis"]["products"]
    pats = compile_products(products)
    assert find_products("كنت في انتظار صاله المغادره", pats) == []          # departure hall
    assert find_products("اكل لاونج مطار القاهره", pats) == ["Airport Lounge"]
    assert find_products("تستعرض مقعد السياحيه الممتازه الجديد", pats) == ["Premium Economy"]
    assert find_products("تسلم طائرات بوينج 777اكس", pats) == ["Boeing 777"]


def test_top_entities_drops_brand_variants_by_prefix():
    ents = [[("Emirates Airlines", "ORG"), ("Emirates Air", "ORG"), ("United Arab Emirates", "LOC"), ("God", "PER")]]
    t = top_entities(ents, exclude={"god"}, exclude_prefixes=("Emirates",))
    assert list(t.entity) == ["United Arab Emirates"]               # the country stays
