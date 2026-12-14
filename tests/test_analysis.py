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
                        "source_type": {"article": "news"}.get(k, k),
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
    assert top.channel == "Sam Chui" and top.mentions == 4 and top.audience_comments == 3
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
    recs = aud.recommendations(df, "Emirates")
    text = " ".join(recs)
    assert "Sam Chui" in text and "UTC" in text and "Arabic" in text
    assert any("own channel" in r for r in recs)


def test_recommendations_without_comments():
    df = _df()
    assert "No audience comments" in aud.recommendations(df[df.kind != "comment"], "Emirates")[0]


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



# ---------------------------------------------------------------- 3 airlines, replies, creators, low content

def _row(id_, brand, kind="comment", channel="Some Creator", creator=False, low=False, hour=12, likes=0,
         lang="en", parent="v1", source=None):
    extra = {"parent_video_id": parent, "is_creator": creator} if kind in ("comment", "reply") else {}
    if kind == "reply":
        extra["parent_comment_id"] = "c0"
    if kind == "review":
        extra = {"rating": 2}
    return {"id": id_, "brand": brand, "kind": kind, "channel": channel, "engagement": likes, "lang": lang,
            "source": source or {"review": "google_play", "article": "news_rss"}.get(kind, "youtube"),
            "source_type": {"article": "news"}.get(kind, kind), "title": "t", "low_content": low,
            "created_at": f"2025-03-03T{hour:02d}:00:00+00:00", "extra": extra, "tokens_nostop": ["a"]}


def _three_brands():
    rows = [_row("v1", "Emirates", "video", hour=1),
            _row("e1", "Emirates", likes=12), _row("e2", "Emirates", "reply"),
            _row("e3", "Emirates", creator=True), _row("e4", "Emirates", low=True),
            _row("q1", "Qatar Airways", channel="Qatar Airways"), _row("q2", "Qatar Airways"),
            _row("t1", "Etihad", channel="Etihad Airways"), _row("t2", "Etihad", channel="Etihad Airways"),
            _row("t3", "Etihad", "review", channel="Google Play (AE)")]
    return prepare(pd.DataFrame(rows))


def test_prepare_reads_new_columns_from_extra():
    df = _three_brands().set_index("id")
    assert df.loc["e3", "is_creator"] and not df.loc["e1", "is_creator"]
    assert df.loc["e2", "parent_comment_id"] == "c0" and df.loc["e2", "video_id"] == "v1"   # replies join their video
    assert df.loc["t3", "rating"] == 2 and pd.isna(df.loc["e1", "rating"])
    assert df.loc["e4", "low_content"] and not df.loc["e1", "low_content"]


def test_prepare_defaults_when_columns_missing_and_csv_strings():
    df = prepare(pd.DataFrame([{"id": "x", "kind": "comment", "created_at": "2025-01-01T00:00:00+00:00",
                                "extra": '{"parent_video_id": "v", "is_creator": true}'}]))
    assert df.loc[0, "is_creator"] and not df.loc[0, "low_content"] and df.loc[0, "video_id"] == "v"
    df = prepare(pd.DataFrame([{"id": "y", "kind": "comment", "created_at": "2025-01-01T00:00:00+00:00",
                                "low_content": "True"}]))
    assert df.loc[0, "low_content"] and not df.loc[0, "is_creator"]


def test_audience_includes_replies_and_excludes_creators():
    ids = set(aud.audience_comments(_three_brands(), "Emirates")["id"])
    assert ids == {"e1", "e2", "e4"}                       # reply e2 in, creator e3 out, video out


def test_low_content_left_out_only_when_asked():
    df = _three_brands()
    assert "e4" in set(aud.audience_comments(df, "Emirates")["id"])
    assert "e4" not in set(aud.audience_comments(df, "Emirates", include_low_content=False)["id"])
    topic_ids = set(aud.topic_input(df)["id"])
    assert "e3" not in topic_ids and "e4" not in topic_ids and {"q1", "t3", "v1"} <= topic_ids
    assert set(aud.topic_input(df)["brand"]) == {"Emirates", "Qatar Airways", "Etihad"}   # one shared input


def test_tables_are_per_brand():
    df = _three_brands()
    ch = aud.by_channel(df, top=None)
    assert set(ch["brand"]) == {"Emirates", "Qatar Airways", "Etihad"}
    assert ch.set_index(["brand", "channel"]).loc[("Emirates", "Some Creator"), "audience_comments"] == 3
    src = aud.by_source(df)
    assert src.groupby("brand")["share_%"].sum().round().eq(100).all()     # shares within each brand
    assert aud.by_hour(df, brand="Qatar Airways").sum() == 2
    hours = aud.per_brand(aud.by_hour, df, ["Emirates", "Etihad"])
    assert list(hours.columns) == ["brand", "hour", "comments"] and len(hours) == 48
    assert set(aud.by_month(df).index.get_level_values("brand")) == {"Emirates", "Qatar Airways", "Etihad"}
    e = aud.engagement_by(df, "lang", min_count=1)
    assert e.index.names == ["brand", "lang"]
    assert aud.by_language(df, brand="Etihad")["total"].sum() == 3


def test_official_channel_detected_for_etihad():
    df = _three_brands()
    ch = aud.by_channel(df, top=None).set_index(["brand", "channel"])
    assert ch.loc[("Etihad", "Etihad Airways"), "official"]            # channel name differs from brand
    assert ch.loc[("Qatar Airways", "Qatar Airways"), "official"]
    assert not ch.loc[("Emirates", "Some Creator"), "official"]
    assert not ch.loc[("Etihad", "Google Play (AE)"), "official"]      # app store is not a YouTube channel
    ov = aud.brand_overview(df, ["Emirates", "Qatar Airways", "Etihad"]).set_index("brand")
    assert ov.loc["Etihad", "official_channel_%"] == 100.0 and ov.loc["Qatar Airways", "official_channel_%"] == 50.0
    recs = " ".join(aud.recommendations(df, "Etihad"))
    assert "100% of Etihad's YouTube audience comments are on its own channel (**Etihad Airways**)" in recs


def test_overview_counts_replies_creators_and_low_content():
    ov = aud.brand_overview(_three_brands(), ["Emirates"]).iloc[0]
    assert ov.audience_comments_replies == 3 and ov.replies == 1
    assert ov.creator_rows_left_out == 1 and ov.low_content == 1 and ov.audience_with_opinion == 2


def test_upload_time_lookup_survives_video_in_two_brands():
    rows = [_row("v1", "Emirates", "video", hour=1), _row("v1", "Qatar Airways", "video", hour=1),
            _row("c1", "Emirates", hour=2), _row("c2", "Emirates", hour=20)]
    df = prepare(pd.DataFrame(rows))
    assert set(aud.audience_comments(df, exclude_first_hours=5)["id"]) == {"c2"}


def test_share_of_voice_latest_run_and_sums_to_one():
    bm = pd.DataFrame([
        # an older date, and two runs on the latest date: only the latest run counts
        ("2026-12-12", "2026-12-12T10:00", "Emirates", "youtube", "top_videos_views_relevant", "kw", 999),
        ("2026-12-13", "2026-12-13T10:00", "Emirates", "youtube", "top_videos_views_relevant", "kw", 50),
        ("2026-12-13", "2026-12-13T20:00", "Emirates", "youtube", "top_videos_views_relevant", "kw", 60),
        ("2026-12-13", "2026-12-13T20:00", "Qatar Airways", "youtube", "top_videos_views_relevant", "kw", 30),
        ("2026-12-13", "2026-12-13T20:00", "Etihad", "youtube", "top_videos_views_relevant", "kw", 10),
        ("2026-12-13", "2026-12-13T20:00", "Emirates", "app_store", "ratings_count", "ae", 10),
        ("2026-12-13", "2026-12-13T20:00", "Emirates", "google_play", "ratings_count", "", 30),
        ("2026-12-13", "2026-12-13T20:00", "Qatar Airways", "app_store", "ratings_count", "ae", 40),
        ("2026-12-13", "2026-12-13T20:00", "Etihad", "app_store", "ratings_count", "ae", 20),
        ("2026-12-13", "2026-12-13T20:00", "Etihad", "youtube", "search_total_results", "kw", 5),
    ], columns=["date", "collected_at", "brand", "source", "metric", "detail", "value"])
    sov = aud.share_of_voice(bm)
    assert set(sov["metric"]) == {"top_videos_views_relevant", "ratings_count"}      # other metrics ignored
    assert sov.groupby("metric")["share"].sum().round(9).eq(1).all()
    v = sov[sov.metric == "top_videos_views_relevant"].set_index("brand")
    assert v.loc["Emirates", "value"] == 60 and v.loc["Emirates", "share"] == 0.6     # latest run, not 50+60
    r = sov[sov.metric == "ratings_count"].set_index("brand")
    assert r.loc["Emirates", "value"] == 40                                          # app store + google play


def test_share_of_voice_uses_latest_date_with_every_brand():
    bm = pd.DataFrame([
        ("2026-12-12", "t", "Emirates", "app_store", "ratings_count", "ae", 10),
        ("2026-12-12", "t", "Etihad", "app_store", "ratings_count", "ae", 10),
        ("2026-12-13", "t", "Emirates", "app_store", "ratings_count", "ae", 99),       # Etihad missing on 13th
    ], columns=["date", "collected_at", "brand", "source", "metric", "detail", "value"])
    sov = aud.share_of_voice(bm)
    assert set(sov["date"]) == {"2026-12-12"} and sov["share"].tolist() == [0.5, 0.5]


def test_ner_drops_only_the_rows_own_airline():
    from smm.analysis.ner import drop_own_brand, own_brand_names
    cfgs = [{"brand": "Emirates", "brand_stopwords": ["emirates", "الإمارات"],
             "relevance": {"must_contain_any": ["طيران الإمارات"]}},
            {"brand": "Etihad", "brand_stopwords": ["etihad"], "relevance": None}]
    names = own_brand_names(cfgs, aud.OFFICIAL_CHANNELS)
    ents = [[("Emirates Airlines", "ORG"), ("Etihad Airways", "ORG"), ("طيران الإمارات", "ORG"), ("Dubai", "LOC")],
            [("Etihad Airways", "ORG"), ("Emirates", "ORG")]]
    out = drop_own_brand(ents, ["Emirates", "Etihad"], names)
    assert out[0] == [("Etihad Airways", "ORG"), ("Dubai", "LOC")]     # rival kept, own brand gone
    assert out[1] == [("Emirates", "ORG")]


def test_topic_stopwords_cover_all_three_airlines():
    from smm.analysis.topics import topic_stopwords
    from smm.config import load_config
    stop = topic_stopwords(load_config())
    assert {"emirates", "qatar", "etihad", "airways", "القطريه", "الاتحاد"} <= stop
