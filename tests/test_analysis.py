"""Tests for part 2 (audience, topics helpers, keywords, NER helpers, validation scoring).
No models needed: everything runs on small synthetic tables (KeyBERT gets a fake embedder)."""
import numpy as np
import pandas as pd
import pytest

from smm.analysis import audience as aud
from smm.analysis.coherence import topic_diversity, unigram_words
from smm.analysis.data import prepare
from smm.analysis.keywords import aggregate, build_candidates, ngram_candidates, phrase_candidates
from smm.analysis.ner import (chunk_text, combine, compile_products, find_products, parse_entities,
                              to_string, top_entities)
from smm.analysis.topics import (OUTLIER_LABEL, distinctive_topics, embedding_key, reference_mask,
                                 reproducibility, share_matrix, topic_flags, topic_share, topics_matching,
                                 unique_docs)
from smm.analysis.validation import (TOPIC_SHEET_COLUMNS, allocate, ner_confusion, score_ner, score_ner_sheet,
                                    score_topic_sheet, topic_sheet)


def _df(**extra):
    """Six mentions of one airline; `extra` adds raw columns (one value per row) before `prepare`."""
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
    return prepare(df.assign(**extra))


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


def test_ner_confusion_matrix():
    gold = [[("Dubai", "LOC"), ("Sam Chui", "PER"), ("Skywards", "PRODUCT")]]
    pred = [[("dubai", "LOC"), ("Sam Chui", "ORG"), ("London", "LOC")]]
    m = ner_confusion(gold, pred)
    assert m.loc["LOC", "LOC"] == 1               # correct
    assert m.loc["PER", "ORG"] == 1               # found, wrong type
    assert m.loc["PRODUCT", "MISSED"] == 1        # not found
    assert m.loc["NOT AN ENTITY", "LOC"] == 1     # invented
    assert m.values.sum() == 4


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
    # misspellings, codes and hub cities (English and Arabic, normalized) are stopwords too
    assert {"ethihad", "qater", "ek", "dubai", "abu", "dhabi", "doha", "دبي", "ابوظبي", "الدوحه"} <= stop
    assert "ابو" not in stop                                  # only ظبي: ابو is also part of names


def test_name_words_add_variants_places_and_possessives():
    from smm.analysis.topics import name_words
    cfg = {"brand": "Etihad", "keywords": ["etihad"], "preprocessing": {"brand_stopwords": ["etihad"]},
           "analysis": {"airline_proxies": {"airline": ["Ethihad", "القطرية"], "place": ["Abu Dhabi"],
                                            "glue": ["airline"]}}}
    n = name_words(cfg)
    assert {"etihad", "ethihad", "abu", "dhabi", "القطريه"} <= n          # normalized, phrases split
    assert {"etihad's", "etihads", "dhabi's", "dhabis"} <= n              # possessive / plural forms
    assert "القطريهs" not in n                                           # only for English words
    assert "airline" not in n                                            # glue words are not stopwords


def _masker(mode="placeholder", **extra):
    from smm.analysis.names import Masker, proxy_lists
    cfg = {"brand": "Qatar Airways", "keywords": ["qatar"],
           "preprocessing": {"brand_stopwords": ["qatar", "airways", "القطرية"]},
           "competitors": [{"brand": "Emirates", "keywords": ["emirates"], "brand_stopwords": ["emirates", "الإمارات"]}],
           "analysis": {"airline_proxies": {"airline": ["ethihad", "etihad", "الاتحاد"], "place": ["dubai", "abu dhabi", "doha", "الدوحة"],
                                            "glue": ["airline", "airlines", "airways", "طيران", "الخطوط", "الجوية", "للطيران"],
                                            "keep": ["qr code", "united arab emirates"], **extra}}}
    return Masker(proxy_lists(cfg), mode)


@pytest.mark.parametrize("text, expected", [
    ("Flew Qatar Airways to Doha", "Flew the airline to the city"),
    ("Emirates Airline from Abu Dhabi", "the airline from the city"),               # glue + two-word place
    ("I tried Ethihad's lounge", "I tried the airline's lounge"),                   # misspelling + possessive
    ("Emirates' A380", "the airline's A380"),
    ("my Emirates app and the Etihad seats", "my airline app and the airline seats"),  # no "my the airline"
    ("British Airways is fine", "British Airways is fine"),                         # glue alone is not a name
    ("scan the QR code in Dubai", "scan the QR code in the city"),                  # keep phrase
    ("visit the United Arab Emirates", "visit the United Arab Emirates"),
    ("abu-dhabi and DOHA!", "the city and the city!"),
    ("سافرت على الخطوط الجوية القطرية إلى الدوحة", "سافرت على شركة الطيران إلى المدينة"),
    ("طيران الإمارات و الاتحاد للطيران", "شركة الطيران و شركة الطيران"),
    ("", ""),
    ("nothing to change here", "nothing to change here"),
    ("Etihad Airways' new suite", "the airline's new suite"),                     # possessive glue
])
def test_masker_replaces_names_with_placeholders(text, expected):
    assert _masker()(text) == expected


@pytest.mark.parametrize("text, expected", [
    ("Flew Qatar Airways to Doha", "Flew to"),
    ("on Emirates, great seats", "on, great seats"),
    ("سافرت على الخطوط الجوية القطرية إلى الدوحة", "سافرت على إلى"),
    ("British Airways is fine", "British Airways is fine"),
    ("Etihad Airways' new suite", "new suite"),
    ("nothing to change here", "nothing to change here"),
])
def test_masker_deleted_mode(text, expected):
    assert _masker("deleted")(text) == expected


def test_masker_rejects_unknown_mode():
    from smm.analysis.names import Masker, proxy_lists
    from smm.config import load_config
    with pytest.raises(ValueError):
        Masker(proxy_lists(load_config()), mode="blank")


def test_masker_placeholders_from_config():
    m = _masker(placeholders={"airline": {"en": "the carrier"}})
    assert m("on Etihad to Doha") == "on the carrier to the city"


def test_mask_changes_the_embedding_key():
    from smm.analysis.names import mask_texts
    from smm.config import load_config
    texts = ["Flew Emirates to Dubai", "great seats", "efihad crew"]
    masked = mask_texts(texts, load_config())
    deleted = mask_texts(texts, load_config(), mode="deleted")
    assert masked[1] == texts[1] and masked[0] != texts[0]
    assert masked[0] == "Flew the airline to the city" and deleted[0] == "Flew to"
    assert masked[2] == "the airline crew"                                         # "efihad" in the list
    assert embedding_key("m", ["a", "b"], masked) != embedding_key("m", ["a", "b"], texts)
    # each input has its own cache key (analyze.py adds the input name to the model string)
    assert embedding_key("m|placeholder", ["a"], ["x"]) != embedding_key("m|deleted", ["a"], ["x"])


# ---------------------------------------------------------------- part 1's split

def test_prepare_reads_split_and_earlier_split_flag():
    df = _df(split=["train", " TEST", "Val", "bogus", None, "train"],
             text_in_earlier_split=["True", "false", "1", "", None, False])
    assert df["split"].tolist()[:3] == ["train", "test", "val"]
    assert pd.isna(df["split"].iloc[3]) and pd.isna(df["split"].iloc[4])     # unknown or missing -> NaN
    assert df["text_in_earlier_split"].tolist() == [True, False, True, False, False, False]


def test_prepare_without_split_columns():
    df = _df()
    assert df["split"].isna().all()                  # analyze.py stops with a clear message
    assert not df["text_in_earlier_split"].any()


def test_unique_docs_one_document_per_id():
    df = pd.DataFrame({"id": ["a", "b", "a", "c"], "brand": ["Emirates", "Emirates", "Etihad", "Etihad"],
                       "split": ["train", "test", "train", "val"]})
    u, pos = unique_docs(df)
    assert u["id"].tolist() == ["a", "b", "c"]
    assert pos.tolist() == [0, 1, 0, 2]              # both "a" rows point to the same document
    assert u["id"].to_numpy()[pos].tolist() == df["id"].tolist()


def test_unique_docs_rejects_an_id_in_two_splits():
    df = pd.DataFrame({"id": ["a", "a"], "brand": ["Emirates", "Etihad"], "split": ["train", "test"]})
    with pytest.raises(ValueError, match="more than one split"):
        unique_docs(df)


def test_reference_mask_drops_texts_seen_earlier_except_in_train():
    u = pd.DataFrame({"split": ["train", "test", "test", "val"],
                      "text_in_earlier_split": [True, False, True, False]})
    assert reference_mask(u, "train").tolist() == [True, False, False, False]
    assert reference_mask(u, "test").tolist() == [False, True, False, False]
    assert reference_mask(u, "val").tolist() == [False, False, False, True]


def test_embedding_key_changes_with_model_ids_and_texts():
    k = embedding_key("m", ["a", "b"], ["x", "y"])
    assert k == embedding_key("m", ["a", "b"], ["x", "y"])
    assert k != embedding_key("m2", ["a", "b"], ["x", "y"])
    assert k != embedding_key("m", ["a", "c"], ["x", "y"])
    assert k != embedding_key("m", ["a", "b"], ["x", "y!"])
    assert k != embedding_key("m", ["a", "b"], ["xy", ""])      # separators keep the texts apart


# ---------------------------------------------------------------- topic share per airline

def _topic_rows():
    rows = ([("Emirates", 0)] * 3 + [("Emirates", 1)] + [("Emirates", -1)]
            + [("Etihad", 0)] + [("Etihad", 1)] * 4)
    labels = {0: "T0", 1: "T1", -1: OUTLIER_LABEL}
    return pd.DataFrame([{"brand": b, "topic": t, "topic_label": labels[t]} for b, t in rows])


def test_topic_share_sums_to_100_per_brand():
    s = topic_share(_topic_rows())
    assert s.groupby("brand")["share_%"].sum().round(6).eq(100).all()
    e = s[s.brand == "Emirates"].set_index("topic")
    assert e.loc[0, "share_%"] == 60.0 and e.loc[-1, "share_%"] == 20.0
    assert e.loc[0, "share_excl_outliers_%"] == 75.0          # 3 of the 4 Emirates rows with a topic
    assert pd.isna(e.loc[-1, "share_excl_outliers_%"])


def test_share_matrix_largest_topic_first_without_outliers():
    m = share_matrix(topic_share(_topic_rows()))
    assert m.index.tolist() == ["T1", "T0"]                    # T1 has 5 rows, T0 4
    assert m.columns.tolist() == ["Emirates", "Etihad"]
    assert m.loc["T1", "Etihad"] == 80.0
    assert len(share_matrix(topic_share(_topic_rows()), top=1)) == 1


def test_distinctive_topics_lift_and_min_rows():
    d = distinctive_topics(topic_share(_topic_rows()), min_rows=2)
    assert d[["brand", "topic_label"]].values.tolist() == [["Emirates", "T0"], ["Etihad", "T1"]]
    assert d.set_index("brand").loc["Emirates", "lift"] == 3.0    # 60% vs Etihad's 20%
    assert d.set_index("brand").loc["Etihad", "lift"] == 4.0      # 80% vs Emirates' 20%


def test_distinctive_topics_floor_when_others_never_mention_it():
    df = pd.DataFrame({"brand": ["Emirates"] * 2 + ["Etihad"] * 2, "topic": [0, 1, 1, 1],
                       "topic_label": ["T0", "T1", "T1", "T1"]})
    d = distinctive_topics(topic_share(df), min_rows=1)
    assert d.set_index(["brand", "topic"]).loc[("Emirates", 0), "lift"] == 500.0   # 50% / 0.1% floor


def test_topic_flags_arabic_and_single_video():
    table = pd.DataFrame({"topic": [-1, 0, 1, 2], "label": ["out", "a", "b", "c"], "size": [9, 5, 5, 5],
                          "ar_%": [0.0, 90.0, 10.0, 10.0], "top_video": ["", "v1", "v2", "v3"],
                          "top_video_%": [99.0, 10.0, 60.0, 10.0]})
    f = topic_flags(table)
    assert f["topic"].tolist() == [0, 1]                       # outliers never flagged
    assert "Arabic" in f.iloc[0]["flag"] and "v2" in f.iloc[1]["flag"]
    assert topic_flags(table.iloc[[0, 3]]).empty


def _topic_table():
    return pd.DataFrame({
        "topic": [-1, 0, 1, 2, 3, 4], "label": ["out", "T0: login", "T1: lyrics", "T2: one video", "T3: food", "T4: ar"],
        "size": [50, 300, 200, 150, 120, 110], "ar_%": [0.0, 1.0, 5.0, 2.0, 3.0, 90.0],
        "top_video": ["", "", "", "v9", "", ""], "top_video_%": [90.0, 1.0, 5.0, 70.0, 10.0, 5.0],
        "ctfidf_words": ["", "login, app", "never, mate", "cup", "food, meal", "دعاء"],
        "keybert_words": ["", "login app", "never gonna, never let", "", "good food", ""]})


def test_left_out_topics_single_video_and_config_junk():
    from smm.analysis.topics import left_out_topics
    junk = [{"words": ["never", "gonna"], "reason": "song lyrics"}, {"words": ["login", "boarding"], "reason": "x"},
            {"any": ["good food", "simply best"], "reason": "phrase"}, {"any": ["food good"], "reason": "no"}]
    lo = left_out_topics(_topic_table(), junk)
    assert lo["topic"].tolist() == [1, 2, 3]                  # outliers never; "login" alone does not match
    assert lo.set_index("topic").loc[3, "reason"] == "phrase"   # whole phrase "good food"; "food good" is not one
    assert lo.set_index("topic").loc[1, "reason"] == "song lyrics"
    assert "one video" in lo.set_index("topic").loc[2, "reason"]
    assert left_out_topics(_topic_table()).set_index("topic").index.tolist() == [2]


def test_config_junk_entries_and_40_percent_video_cutoff():
    from smm.analysis.topics import left_out_topics
    from smm.config import load_config
    junk = load_config()["analysis"]["distinctive_exclude"]
    t = pd.DataFrame({"topic": [0, 1, 2, 3, 4], "label": list("abcde"), "size": [9] * 5,
                      "ctfidf_words": ["ai, real, cgi", "crying, tears, sad", "ai, app", "seat, food", "best"],
                      "keybert_words": ["ai bro", "", "", "", "best best, best ever"],
                      "top_video_%": [1.0, 1.0, 1.0, 42.0, 1.0]})
    lo = left_out_topics(t, junk).set_index("topic")["reason"]
    assert sorted(lo.index) == [0, 1, 3, 4]              # "ai" without cgi/irl is not junk
    assert "one video" in lo[3]                          # 42% >= the new 40% cut-off



def test_config_junk_entries_for_wife_and_music_topics():
    from smm.analysis.topics import left_out_topics
    from smm.config import load_config
    junk = load_config()["analysis"]["distinctive_exclude"]
    t = pd.DataFrame({"topic": [20, 21, 30], "label": ["T20", "T21", "T30"], "size": [257, 133, 300],
                      "ctfidf_words": ["wife, girl, lucky, cute", "music, zimmer, song, hans", "music, playlist, app"],
                      "keybert_words": ["wife, married, name", "music, song, boarding music, concert", "music app"],
                      "top_video_%": [22.2, 30.8, 5.0]})
    lo = left_out_topics(t, junk).set_index("topic")["reason"]
    assert sorted(lo.index) == [20, 21]                    # a music topic without zimmer / concert stays
    assert "31%" in lo[21] and "wife" in lo[20]


def test_wrap_label_two_lines_instead_of_cut():
    from smm.analysis.charts import _wrap_label
    lab = "T14: business class, class business, class experience"
    w = _wrap_label(lab)
    assert "\n" in w and w.replace("\n", " ") == lab                    # nothing cut off
    assert _wrap_label("T1: food") == "T1: food"
    long = _wrap_label("T9: " + "premium economy, " * 8)
    assert long.count("\n") == 1 and long.endswith("…")

def test_distinctive_topics_skip_excluded():
    d = distinctive_topics(topic_share(_topic_rows()), min_rows=2, exclude={0})
    assert d[["brand", "topic_label"]].values.tolist() == [["Etihad", "T1"]]   # T0 gone; Emirates has 1 T1 row


def _share_for(table_sizes: dict[int, tuple[int, int, int]]) -> pd.DataFrame:
    rows = []
    for t, counts in table_sizes.items():
        for b, k in zip(["Emirates", "Etihad", "Qatar Airways"], counts):
            rows += [{"brand": b, "topic": t, "topic_label": f"T{t}"}] * k
    return topic_share(pd.DataFrame(rows))


def test_presentation_topics_rule():
    from smm.analysis.topics import presentation_topics
    share = _share_for({0: (10, 10, 10), 1: (30, 2, 2), 2: (30, 1, 1), 3: (5, 20, 5), 4: (2, 2, 30), -1: (5, 5, 5)})
    table = _topic_table()
    p = presentation_topics(share, table, exclude={1, 2}, n=10, min_size=100)
    assert 2 not in p["topic"].tolist() and 1 not in p["topic"].tolist()   # excluded (junk, one video)
    assert 4 not in p["topic"].tolist()                                     # 90% Arabic
    assert p["topic"].tolist() == [3, 0]                                    # most different first
    assert p.iloc[0]["spread"] > p.iloc[1]["spread"] > 0
    assert list(p.columns) == ["topic", "topic_label", "size", "spread", "Emirates", "Etihad", "Qatar Airways"]
    assert len(presentation_topics(share, table, n=1)) == 1
    assert presentation_topics(share, table, min_size=1000).empty


def test_topics_matching_looks_inside_phrases():
    table = pd.DataFrame({"topic": [-1, 0, 1, 2], "ctfidf_words": ["city", "premier league, cup", "seat, food", ""],
                          "keybert_words": ["", "", "", "man city fans"]})
    assert topics_matching(table, {"league", "city"}) == [0, 2]   # -1 is never returned


def test_reproducibility_ignores_topic_numbers():
    r = reproducibility([0, 0, 1, 1, -1], [1, 1, 0, 0, -1])
    assert r["identical_%"] == 20.0 and r["adjusted_rand_index"] == 1.0 and r["topics"] == [2, 2]
    assert reproducibility([0, 1, 2], [0, 1, 2])["identical_%"] == 100.0


# ---------------------------------------------------------------- keywords

def test_phrase_candidates_cut_airline_names():
    c = phrase_candidates("emirates economy class|dublin airport|emirates", "economy|the|airport",
                          drop={"emirates"}, stop={"the"})
    assert c == ["economy class", "dublin airport", "economy", "airport"]   # name-only phrase dropped


def test_ngram_candidates_skip_names_stopwords_and_numbers():
    c = ngram_candidates(["great", "emirates", "crew", "2024", "food"], drop={"emirates"}, stop={"great"})
    assert c == ["crew", "food", "crew food"]


def test_build_candidates_falls_back_to_tokens():
    df = pd.DataFrame({"pos_noun_phrases": ["business class|etihad", None, ""],
                       "pos_nouns": ["lounge", np.nan, "etihad"],
                       "tokens_nostop": [["x"], ["طاقم", "الاتحاد", "ممتاز"], ["etihad", "seat"]]})
    c = build_candidates(df, drop={"etihad", "الاتحاد"}, stop=set())
    assert c[0] == ["business class", "lounge"]                 # English: POS phrases
    assert c[1] == ["طاقم", "ممتاز", "طاقم ممتاز"]               # Arabic: no POS, word n-grams
    assert c[2] == ["seat"]                                      # POS only had the name


def _fake_embedder():
    from keybert.backend import BaseEmbedder

    vocab = ["crew", "seat", "food", "lounge"]

    class Fake(BaseEmbedder):  # one dimension per vocabulary word
        def embed(self, documents, verbose=False):
            return np.array([[float(w in str(d).split()) for w in vocab] for d in documents])

    return Fake()


def test_extract_keywords_uses_each_mentions_own_candidates():
    pytest.importorskip("keybert")
    from smm.analysis.keywords import extract_keywords

    cands = [["crew", "food"], ["food", "lounge"], []]
    docs = np.array([[1.0, 0, 0, 0], [0, 0, 1.0, 0], [0, 1.0, 0, 0]])
    out = extract_keywords(cands, docs, _fake_embedder(), top_n=1)
    assert [k[0][0] if k else None for k in out] == ["crew", "food", None]   # "seat" is not a candidate of doc 3
    assert out[0][0][1] == 1.0


def test_extract_keywords_edge_cases():
    pytest.importorskip("keybert")
    from smm.analysis.keywords import extract_keywords

    one = extract_keywords([["seat"]], np.array([[0, 1.0, 0, 0]]), _fake_embedder(), top_n=3)
    assert one == [[("seat", 1.0)]]                              # one mention -> still a list per mention
    assert extract_keywords([[], []], np.zeros((2, 4)), _fake_embedder()) == [[], []]


# ---------------------------------------------------------------- manual topic check

def test_allocate_is_proportional_and_exact():
    a = allocate(pd.Series({"a": 6, "b": 3, "c": 1}), 5)
    assert a.to_dict() == {"a": 3, "b": 2, "c": 0} and a.sum() == 5
    assert allocate(pd.Series({"a": 2}), 5).to_dict() == {"a": 2}    # never more than the group has
    assert allocate(pd.Series({"a": 2, "b": 0}), 0).sum() == 0


def _sheet_input():
    rows = [  # brand, id, split, topic, seen in an earlier split
        *[("Emirates", f"e{i}", "test", 0, False) for i in range(1, 5)],
        ("Emirates", "e5", "test", 1, False), ("Emirates", "s1", "test", 0, False),
        ("Emirates", "e6", "test", -1, False), ("Emirates", "e7", "test", 0, True),
        ("Emirates", "e8", "train", 0, False),
        ("Etihad", "s1", "test", 0, False), ("Etihad", "t1", "test", 1, False),
        ("Etihad", "t2", "test", 1, False), ("Etihad", "t3", "test", 0, False),
        ("Etihad", "t4", "val", 1, False),
    ]
    return pd.DataFrame([{"brand": b, "id": i, "split": s, "topic": t, "topic_label": f"T{t}",
                          "topic_words": "w1, w2", "text_clean": f"text {i}", "text_in_earlier_split": e}
                         for b, i, s, t, e in rows])


def test_topic_sheet_test_split_only_per_brand():
    s = topic_sheet(_sheet_input(), per_brand=3, split="test", seed=1)
    assert s.columns.tolist() == TOPIC_SHEET_COLUMNS
    assert set(s["split"]) == {"test"} and -1 not in set(s["topic"])
    assert not {"e6", "e7", "e8", "t4"} & set(s["id"])           # outlier, seen earlier, train, val
    assert s["id"].is_unique                                     # s1 is used for one airline only
    assert s["brand"].value_counts().to_dict() == {"Emirates": 3, "Etihad": 3}
    assert (s[["topic_makes_sense", "better_topic", "notes"]] == "").all().all()
    assert s.equals(topic_sheet(_sheet_input(), per_brand=3, split="test", seed=1))   # same seed, same sheet


def test_topic_sheet_empty_split():
    s = topic_sheet(_sheet_input(), per_brand=3, split="nope")
    assert s.empty and s.columns.tolist() == TOPIC_SHEET_COLUMNS


def test_score_topic_sheet_counts_only_judged_rows():
    sheet = pd.DataFrame({"brand": ["Emirates", "Emirates", "Etihad", "Etihad"], "topic": [0, 0, 1, 1],
                          "topic_label": ["T0", "T0", "T1", "T1"], "topic_makes_sense": ["yes", "no", "Y", ""],
                          "better_topic": ["", "seats", "", ""]})
    summary, per_brand, per_topic = score_topic_sheet(sheet)
    assert summary == {"rows": 4, "labelled": 3, "sensible": 2, "sensible_%": 66.7, "better_topic_given": 1}
    assert per_brand.set_index("brand")["sensible_%"].to_dict() == {"Emirates": 50.0, "Etihad": 100.0}
    assert per_topic["labelled"].tolist() == [2, 1]
    assert score_topic_sheet(sheet.assign(topic_makes_sense=""))[0] == {"labelled": 0, "rows": 4}


def test_evaluate_sections_handle_old_and_new_formats():
    import evaluate

    assert "old format" in "".join(evaluate.topic_section(pd.DataFrame({"fits_topic": ["y"]})))
    blank = pd.DataFrame({"brand": ["Emirates"], "topic": [0], "topic_label": ["T0"],
                          "topic_makes_sense": [""], "better_topic": [""]})
    assert "Not labelled yet" in "".join(evaluate.topic_section(blank))
    m = {"bertopic": {"topics": 12, "c_v_test": 0.5, "c_npmi_test": 0.05, "diversity": 0.8, "c_v_train": 0.55},
         "lda": {"best_k": 8, "c_v_test": 0.4, "c_npmi_test": 0.01, "diversity": 0.6, "c_v_train": 0.45}}
    text = "\n".join(evaluate.coherence_section(m))
    assert "| BERTopic | 12 | 0.5 |" in text and "| LDA (k=8) | 8 | 0.4 |" in text
    m["bertopic"].update(nr_topics_chosen=12, clusters_before_merging=170, nr_topics_options=[10, 12],
                         **{"raw_outliers_%_by_split": {"train": 37.0, "test": 46.6}})
    m["lda_same_n"] = {"k": 12, "c_v_test": 0.42, "c_npmi_test": 0.0, "diversity": 0.9, "c_v_train": 0.4}
    text = "\n".join(evaluate.coherence_section(m))
    assert "| LDA (k=12, same N as BERTopic) | 12 | 0.42 |" in text
    assert "170 clusters merged to 12 topics" in text and "test 46.6%" in text


# ---------------------------------------------------------------- NER for three airlines

def _product_patterns():
    from smm.config import load_config
    return compile_products(load_config()["analysis"]["products"])


def test_products_cover_qatar_and_etihad():
    from smm.preprocessing import normalize_text
    pats = _product_patterns()

    def found(text):
        return set(find_products(normalize_text(text), pats))

    assert found("Flew the Q-Suite to Doha and earned Avios with Privilege Club") == {"Qsuite", "Avios", "Privilege Club"}
    assert found("QSuites are better than Business Class") == {"Qsuite", "Business Class"}
    assert found("Etihad Guest miles for The Residence and the First Apartment") == {
        "Etihad Guest", "The Residence", "The Apartment"}
    assert found("their business studio seats") == {"Business Studio"}     # not "Business Class"
    assert found("انضممت إلى نادي الامتياز وجربت كيو سويت") == {"Privilege Club", "Qsuite"}
    assert found("my residence is near the airport") == set()               # bare "residence" is not a product


def test_inflight_entertainment_is_not_emirates_ice():
    from smm.preprocessing import normalize_text
    pats = _product_patterns()
    assert find_products(normalize_text("great inflight entertainment on Qatar"), pats) == ["Inflight entertainment"]
    assert find_products(normalize_text("Emirates ICE has 6000 channels"), pats) == ["ICE entertainment"]


def test_own_brand_filter_keeps_products():
    from smm.analysis.ner import drop_own_brand, own_brand_names
    cfgs = [{"brand": "Etihad", "brand_stopwords": ["etihad"], "relevance": None}]
    names = own_brand_names(cfgs, aud.OFFICIAL_CHANNELS)
    ents = [[("Etihad Guest", "PRODUCT"), ("Etihad Airways", "ORG"), ("Qatar Airways", "ORG")]]
    assert drop_own_brand(ents, ["Etihad"], names) == [[("Etihad Guest", "PRODUCT"), ("Qatar Airways", "ORG")]]


def test_run_ner_with_a_fake_model():
    from smm.analysis.ner import run_ner
    calls = []

    def fake(pieces, batch_size=16):  # stands in for the transformers pipeline
        calls.append(list(pieces))
        out = []
        for p in pieces:
            ents = []
            if "Dubai" in p:
                ents += [{"entity_group": "LOC", "word": "Dubai", "score": 0.99},
                         {"entity_group": "LOC", "word": "Dubai", "score": 0.95}]      # duplicate
            if "Sam" in p:
                ents.append({"entity_group": "PER", "word": "▁Sam Chui,", "score": 0.9})
            if "maybe" in p:
                ents.append({"entity_group": "ORG", "word": "maybe", "score": 0.3})     # below min_score
            if "Doha" in p:
                ents.append({"entity_group": "MISC", "word": "Doha", "score": 0.99})    # unknown label
            out.append(ents)
        return out

    long_text = ("word " * 300) + "Sam was here. " + ("more " * 200) + "Dubai"
    res = run_ner(["Sam flew to Dubai", "maybe Doha", "", long_text], fake)
    assert res[0] == [("Dubai", "LOC"), ("Sam Chui", "PER")]        # model order, duplicate and "▁" / "," removed
    assert res[1] == [] and res[2] == []
    assert sorted(res[3]) == [("Dubai", "LOC"), ("Sam Chui", "PER")]     # chunks map back to their text
    assert len(calls) == 1 and len(calls[0]) > 3                          # one batched call; long text chunked


def test_run_ner_without_texts():
    from smm.analysis.ner import run_ner
    assert run_ner([], lambda pieces, batch_size=16: pytest.fail("model called")) == []


def test_top_entities_by_brand():
    from smm.analysis.ner import top_entities_by_brand
    ents = [[("Qsuite", "PRODUCT"), ("Doha", "LOC")], [("qsuite", "PRODUCT")], [("Dubai", "LOC")],
            [("Dubai", "LOC"), ("God", "PER")], [("Abu Dhabi", "LOC")]]
    brands = ["Qatar Airways", "Qatar Airways", "Emirates", "Emirates", "Etihad"]
    t = top_entities_by_brand(ents, brands, exclude={"god"})
    assert t.columns.tolist() == ["brand", "type", "entity", "mentions"]
    q = t[t.brand == "Qatar Airways"].set_index("entity")["mentions"].to_dict()
    assert q == {"Doha": 1, "Qsuite": 2}                                  # variants merged per airline
    assert t[t.brand == "Emirates"]["entity"].tolist() == ["Dubai"] and t[t.brand == "Emirates"].mentions.item() == 2
    assert set(t.brand) == {"Qatar Airways", "Emirates", "Etihad"}
    assert top_entities_by_brand([[], []], ["Etihad", "Etihad"]).empty


def test_entity_panels_per_airline(tmp_path):
    from smm.analysis import charts
    t = pd.DataFrame({"type": ["PRODUCT", "LOC"], "entity": ["Qsuite", "الدوحة"], "mentions": [5, 3]})
    p = charts.entity_panels(t, tmp_path / "top_entities_qatar.png", title="Qatar Airways: entities")
    assert p.exists() and p.stat().st_size > 0
    empty = charts.entity_panels(t.iloc[:0], tmp_path / "none.png")
    assert not empty.exists()                                             # nothing to draw, no file


def test_topic_share_heatmap_row_scale(tmp_path):
    from smm.analysis import charts
    m = pd.DataFrame({"Emirates": [20.0, 0.0, 1.0], "Etihad": [5.0, 0.0, 3.0]}, index=["T0: big", "T1: none", "T2: ar الله"])
    for rs in (False, True):                                              # a row of zeros must not divide by 0
        p = charts.topic_share_heatmap(m, "t", tmp_path / f"h{rs}.png", row_scale=rs)
        assert p.exists() and p.stat().st_size > 0


# ---------------------------------------------------------------- engagement by content type

def test_engagement_by_content_type_two_scopes():
    df = pd.concat([_df(), _df().assign(brand="Etihad", id=lambda d: "e" + d["id"])], ignore_index=True)
    t = aud.engagement_by_content_type(df, ["Emirates", "Etihad", "Qatar Airways"])
    assert t.columns.tolist() == aud.CONTENT_TYPE_COLUMNS
    assert set(t.scope) == {"audience comments", "all mentions"} and set(t.brand) == {"Emirates", "Etihad"}
    allm = t[(t.scope == "all mentions") & (t.brand == "Emirates")].set_index("kind")
    assert set(allm.index) == {"video", "comment", "article"}
    assert allm.loc["comment", "rows"] == 4 and allm.loc["comment", "max"] == 10
    assert allm.loc["comment", "popular_%"] == 25.0 and allm.loc["comment", "mean"] == 4.0
    assert pd.isna(allm.loc["article", "popular_%"]) and allm.loc["article", "unit"].startswith("none")
    aud_rows = t[t.scope == "audience comments"]
    assert set(aud_rows.kind) <= {"comment", "reply"} and (aud_rows.unit == "likes").all()


def test_engagement_by_content_type_empty():
    t = aud.engagement_by_content_type(_df(), ["Qatar Airways"])
    assert t.empty and t.columns.tolist() == aud.CONTENT_TYPE_COLUMNS


# ---------------------------------------------------------------- NER validation sheet

def _ner_input():
    rows = [  # brand, id, split, source, lang, seen in an earlier split
        *[("Emirates", f"e{i}", "test", "youtube", "en", False) for i in range(6)],
        *[("Emirates", f"r{i}", "test", "google_play", "en", False) for i in range(3)],
        ("Emirates", "a1", "test", "news_rss", "ar", False), ("Emirates", "x1", "test", "youtube", "en", True),
        ("Emirates", "t1", "train", "youtube", "en", False), ("Emirates", "s1", "test", "youtube", "en", False),
        ("Qatar Airways", "s1", "test", "youtube", "en", False),
        *[("Qatar Airways", f"q{i}", "test", "app_store", "ar", False) for i in range(4)],
        ("Qatar Airways", "v1", "val", "youtube", "en", False),
    ]
    return pd.DataFrame([{"brand": b, "id": i, "split": s, "source": src, "lang": lg, "text_clean": f"text {i}",
                          "text_in_earlier_split": e} for b, i, s, src, lg, e in rows])


def test_ner_sheet_test_split_per_airline_stratified():
    from smm.analysis.validation import NER_SHEET_COLUMNS, ner_sheet
    s = ner_sheet(_ner_input(), per_brand=5, split="test", seed=3)
    assert s.columns.tolist() == NER_SHEET_COLUMNS
    assert set(s["split"]) == {"test"} and not {"x1", "t1", "v1"} & set(s["id"])
    assert s["id"].is_unique                                              # s1 used for one airline only
    e = s[s.brand == "Emirates"]
    assert len(e) == 5
    assert e["source"].value_counts().to_dict() == {"youtube": 3, "google_play": 1, "news_rss": 1}   # 7/3/1 of 11
    assert len(s[s.brand == "Qatar Airways"]) == 5 - int("s1" in set(e["id"]))
    assert (s[["gold_entities", "notes"]] == "").all().all()
    assert s.equals(ner_sheet(_ner_input(), per_brand=5, split="test", seed=3))


def test_score_ner_sheet_matches_on_brand_and_id():
    sheet = pd.DataFrame({"brand": ["Emirates", "Etihad"], "id": ["x", "x"],
                          "gold_entities": ["Dubai | LOC", "Abu Dhabi | LOC"]})
    preds = pd.DataFrame({"brand": ["Etihad", "Emirates"], "id": ["x", "x"],
                          "entities": ["Abu Dhabi | LOC", "Dubai | LOC"]})
    s = score_ner_sheet(sheet, preds).set_index("type")
    assert s.loc["ALL (micro)", "tp"] == 2 and s.loc["ALL (micro)", "fp"] == 0


# ---------------------------------------------------------------- topic count: merge to N, N chosen on val

class _FakeTopicModel:
    """Stands in for BERTopic: records the calls; merging maps topic t to t % N."""

    def __init__(self, topics):
        self.topics_ = list(topics)
        self.calls = []
        self.labels = None

    def reduce_topics(self, docs, nr_topics, use_ctfidf=False):
        self.calls.append(("reduce_topics", nr_topics))
        self.merged_by = "ctfidf" if use_ctfidf else "embeddings"
        self.topics_ = [t if t == -1 else t % (nr_topics - 1) for t in self.topics_]

    def reduce_outliers(self, docs, topics, strategy, embeddings, threshold):
        self.calls.append(("reduce_outliers", threshold))
        return [0 if t == -1 else t for t in topics]

    def update_topics(self, docs, topics, vectorizer_model, representation_model):
        self.calls.append(("update_topics", None))
        self.topics_ = list(topics)

    def get_topics(self):
        return {t: self.get_topic(t) for t in sorted(set(self.topics_))}

    def get_topic(self, t):
        return [(f"w{t}", 1.0), (f"v{t}", 0.5)]

    @property
    def topic_aspects_(self):
        return {"KeyBERT": {t: self.get_topic(t) for t in set(self.topics_)}}

    def set_topic_labels(self, labels):
        self.calls.append(("set_topic_labels", None))
        self.labels = labels


@pytest.fixture
def no_bertopic(monkeypatch):
    """_finish without importing BERTopic or sklearn representations."""
    from smm.analysis import topics as tp
    monkeypatch.setattr(tp, "_vectorizer", lambda: None)
    monkeypatch.setattr(tp, "_representation", lambda seed: None)
    return tp


def test_pick_nr_topics_best_val_cv_smaller_on_tie():
    from smm.analysis.topics import pick_nr_topics
    rows = [{"nr_topics": 30, "c_v_val": 0.40}, {"nr_topics": 40, "c_v_val": 0.45}, {"nr_topics": 50, "c_v_val": 0.45}]
    assert pick_nr_topics(rows) == 40
    assert pick_nr_topics(rows[:1]) == 30 and pick_nr_topics([]) is None


def test_finish_merges_to_n_plus_outlier_topic_then_reduces_outliers(no_bertopic):
    tp = no_bertopic
    m = _FakeTopicModel([0, 1, 2, 3, 4, -1, 2])
    model, raw, topics = tp._finish(m, ["d"] * 7, np.zeros((7, 2)), nr_topics=3, outlier_threshold=0.4)
    assert [c[0] for c in m.calls] == ["reduce_topics", "reduce_outliers", "update_topics", "set_topic_labels"]
    assert m.calls[0] == ("reduce_topics", 4)            # BERTopic counts -1 as a topic: N + 1
    assert m.calls[1] == ("reduce_outliers", 0.4)
    assert -1 in raw and -1 not in topics                # raw = after merging, before outlier reduction
    assert tp.n_real_topics(raw) == 3 and set(m.labels) == set(topics)


def test_document_topic_vectors_kept_after_update_topics(no_bertopic):
    tp = no_bertopic
    m = _FakeTopicModel([0, 1, -1, 1])
    doc_vectors = np.array([[9.0, 9.0], [1.0, 0.0], [0.0, 1.0]])     # row 0 = outlier topic
    m.topic_embeddings_ = doc_vectors.copy()
    real_update = m.update_topics

    def update_from_words(*a, **k):                                   # BERTopic: rebuilt from topic words
        real_update(*a, **k)
        m.topic_embeddings_ = np.zeros((2, 2))
    m.update_topics = update_from_words
    tp._finish(m, ["d"] * 4, np.zeros((4, 2)))
    assert np.array_equal(m.topic_embeddings_, doc_vectors[1:])       # no outlier left: row 0 dropped
    assert np.array_equal(tp.document_topic_vectors(doc_vectors, True, True), doc_vectors)
    assert np.array_equal(tp.document_topic_vectors(doc_vectors[1:], False, False), doc_vectors[1:])


def test_finish_does_not_merge_when_already_few_topics(no_bertopic):
    tp = no_bertopic
    for n in (None, 5, 10):
        m = _FakeTopicModel([0, 1, 2, 3, 4, -1])
        tp._finish(m, ["d"] * 6, np.zeros((6, 2)), nr_topics=n)
        assert "reduce_topics" not in [c[0] for c in m.calls]


def test_fit_on_train_picks_n_on_val_and_assigns_the_rest(no_bertopic, monkeypatch):
    tp = no_bertopic
    splits = np.array(["train"] * 8 + ["val", "test"])
    texts = [[f"t{i}"] for i in range(10)]
    monkeypatch.setattr(tp, "_cluster", lambda t, e, emb, **kw: (_FakeTopicModel([0, 1, 2, 3, 4, 5, -1, 2]),
                                                                 [" ".join(x) for x in t], [0, 1, 2, 3, 4, 5, -1, 2]))
    cv = {2: 0.50, 3: 0.60, 4: 0.60}                    # 3 and 4 tie: the smaller N wins
    monkeypatch.setattr(tp, "score_topics", lambda words, ref: {"topics": len(words), "c_v": cv[len(words)],
                                                                "c_npmi": 0.0, "diversity": 1.0})
    seen = {}

    def fake_assign(model, t, e, thr):
        seen["n"] = tp.n_real_topics(model.topics_)
        return [-1] * len(t), [0] * len(t)

    monkeypatch.setattr(tp, "assign_topics", fake_assign)
    model, raw, topics, sweep, chosen = tp.fit_on_train(texts, np.zeros((10, 2)), splits, None,
                                                        nr_topics_options=[4, 2, 3, 10], val_reference=[["x"]])
    assert chosen == 3 and seen["n"] == 3                 # val/test assigned with the chosen model
    assert [r["nr_topics"] for r in sweep] == [2, 3, 4]   # 10 >= the 6 clusters found: skipped
    assert [r["chosen"] for r in sweep] == [False, True, False]
    assert all(r["clusters_before_merging"] == 6 for r in sweep)
    assert len(raw) == len(topics) == 10 and raw[8:] == [-1, -1]


def test_largest_topic_pct_counts_rows_and_outliers_in_total():
    from smm.analysis.topics import largest_topic_pct
    assert largest_topic_pct([0, 0, 1, -1]) == 50.0
    assert largest_topic_pct([0, 1, 1, -1], weights=[3, 1, 1, 5]) == 30.0     # topic 0: 3 of 10 rows
    assert largest_topic_pct([-1, -1]) == 0.0 and largest_topic_pct([]) == 0.0


def _grid_row(cv, largest, n=30):
    return {"c_v_val": cv, "largest_topic_%": largest, "nr_topics": n, "topics": n}


def test_pick_variant_rule_size_limit_then_val_cv():
    from smm.analysis.topics import pick_variant
    rows = [_grid_row(0.50, 30.0), _grid_row(0.45, 14.0), _grid_row(0.44, 10.0)]
    assert pick_variant(rows, 15) == 1                  # best c_v among largest <= 15%
    assert pick_variant(rows, None) == 0                # no limit: best c_v
    assert pick_variant([_grid_row(0.5, 40.0), _grid_row(0.4, 20.0), _grid_row(0.6, 25.0)], 15) == 1   # none qualifies: smallest
    assert pick_variant([_grid_row(0.45, 10.0, 50), _grid_row(0.45, 12.0, 30)], 15) == 1          # tie: smaller N
    assert pick_variant([_grid_row(0.45, 10.0), _grid_row(0.45, 12.0)], 15) == 0                  # then grid order
    assert pick_variant([], 15) is None


def test_fit_variants_grid_rule_and_chosen_input(no_bertopic, monkeypatch):
    tp = no_bertopic
    splits = np.array(["train"] * 8 + ["val", "test"])
    texts = [[f"t{i}"] for i in range(10)]
    clustered = []

    def fake_cluster(t, e, emb, **kw):
        clustered.append(float(e[0, 0]))
        return _FakeTopicModel([0, 1, 2, 3, 4, 5, -1, 2]), [" ".join(x) for x in t], [0, 1, 2, 3, 4, 5, -1, 2]
    monkeypatch.setattr(tp, "_cluster", fake_cluster)
    cv = {("embeddings", 2): .6, ("embeddings", 3): .5, ("ctfidf", 2): .4, ("ctfidf", 3): .3}
    monkeypatch.setattr(tp, "score_topics", lambda words, ref: {"topics": len(words), "c_v": 0.0,
                                                                "c_npmi": 0.0, "diversity": 1.0})
    state = {}

    def fake_finish(model, docs, emb, *, nr_topics=None, outlier_threshold=0.35, seed=42, use_ctfidf=False):
        merge = "ctfidf" if use_ctfidf else "embeddings"
        model.tag = (float(emb[0, 0]), merge, nr_topics)
        topics = [0] * 6 + [1, 2] if (float(emb[0, 0]), merge) == (2.0, "ctfidf") else [0] * 8   # one variant splits
        return model, topics, topics
    monkeypatch.setattr(tp, "_finish", fake_finish)
    monkeypatch.setattr(tp, "score_topics", lambda words, ref: {"topics": 3, "c_v": cv[state["key"]],
                                                                "c_npmi": 0.0, "diversity": 1.0})
    real_words = tp.topic_words
    monkeypatch.setattr(tp, "topic_words", lambda m, t, *a, **k: state.update(key=m.tag[1:]) or real_words(m, t))

    def fake_assign(model, t, e, thr):
        state["assigned"] = model.tag
        return [0] * len(t), ([1] * len(t) if model.tag[:2] == (2.0, "ctfidf") else [0] * len(t))
    monkeypatch.setattr(tp, "assign_topics", fake_assign)
    embs = {"placeholder": np.ones((10, 2)), "deleted": np.full((10, 2), 2.0)}
    model, raw, topics, grid, chosen = tp.fit_variants(
        texts, embs, splits, None, merges=["embeddings", "ctfidf"], nr_topics_options=[2, 3],
        val_reference=[["x"]], max_largest_pct=80)
    assert clustered == [1.0, 2.0]                                  # HDBSCAN once per input
    assert [(r["input"], r["merge"], r["nr_topics"]) for r in grid] == [
        (i, m, n) for i in ("placeholder", "deleted") for m in ("embeddings", "ctfidf") for n in (2, 3)]
    assert [r["largest_topic_%"] for r in grid][-2:] == [66.7, 66.7] and grid[0]["largest_topic_%"] == 100.0
    assert (chosen["input"], chosen["merge"], chosen["nr_topics"]) == ("deleted", "ctfidf", 2)  # only one <= 80%
    assert [r["chosen"] for r in grid].count(True) == 1 and grid[6]["chosen"]
    assert state["assigned"] == (2.0, "ctfidf", 2)                  # val/test assigned with the chosen model
    assert len(topics) == 10



def test_variant_settings_fixed_or_grid():
    from smm.analysis.topics import variant_settings
    from smm.config import load_config
    a = load_config()["analysis"]
    v = variant_settings(a)                                         # the project config fixes the variant
    assert v["fixed"] and v["inputs"] == ["deleted"] and v["merges"] == ["embeddings"]
    assert v["nr_topics_options"] == [30] and v["max_largest_pct"] is None
    g = variant_settings({k: x for k, x in a.items() if k != "bertopic_variant"})   # without it: the grid
    assert not g["fixed"] and g["inputs"] == ["placeholder", "deleted"] and g["merges"] == ["embeddings", "ctfidf"]
    assert g["nr_topics_options"] == [30, 40, 50] and g["max_largest_pct"] == 15
    with pytest.raises(ValueError):
        variant_settings({"bertopic_variant": {"input": "deleted", "merge": "embeddings"}})       # no N
    with pytest.raises(ValueError):
        variant_settings({"bertopic_variant": {"input": "deleted", "merge": "words", "nr_topics": 30}})


def test_fit_variants_fixed_variant_fits_only_that_one(no_bertopic, monkeypatch):
    tp = no_bertopic
    splits = np.array(["train"] * 8 + ["val", "test"])
    clustered = []

    def fake_cluster(t, e, emb, **kw):
        clustered.append(float(e[0, 0]))
        return _FakeTopicModel([0, 1, 2, 3, 4, 5, -1, 2]), [" ".join(x) for x in t], [0, 1, 2, 3, 4, 5, -1, 2]
    monkeypatch.setattr(tp, "_cluster", fake_cluster)
    monkeypatch.setattr(tp, "score_topics", lambda words, ref: {"topics": len(words), "c_v": 0.4,
                                                                "c_npmi": -0.2, "diversity": 0.9})
    monkeypatch.setattr(tp, "assign_topics", lambda m, t, e, thr: ([0] * len(t), [0] * len(t)))
    v = tp.variant_settings({"bertopic_variant": {"input": "deleted", "merge": "embeddings", "nr_topics": 3}})
    embs = {"deleted": np.full((10, 2), 2.0)}
    model, raw, topics, grid, chosen = tp.fit_variants(
        [[f"t{i}"] for i in range(10)], embs, splits, None, merges=v["merges"],
        nr_topics_options=v["nr_topics_options"], val_reference=[["x"]], max_largest_pct=v["max_largest_pct"])
    assert clustered == [2.0] and len(grid) == 1                    # one clustering, one fit
    assert (chosen["input"], chosen["merge"], chosen["nr_topics"]) == ("deleted", "embeddings", 3)
    assert chosen["qualifies"] and chosen["chosen"] and model.merged_by == "embeddings"
    assert tp.n_real_topics(model.topics_) == 3 and len(topics) == 10

def test_finish_passes_merge_by_words(no_bertopic):
    tp = no_bertopic
    m = _FakeTopicModel([0, 1, 2, 3, 4, -1, 2])
    tp._finish(m, ["d"] * 7, np.zeros((7, 2)), nr_topics=3, use_ctfidf=True)
    assert m.merged_by == "ctfidf"


def test_fit_on_train_without_val_takes_middle_option(no_bertopic, monkeypatch):
    tp = no_bertopic
    monkeypatch.setattr(tp, "_cluster", lambda t, e, emb, **kw: (_FakeTopicModel(list(range(8))),
                                                                 ["d"] * 8, list(range(8))))
    monkeypatch.setattr(tp, "assign_topics", lambda m, t, e, thr: ([], []))
    _, _, _, sweep, chosen = tp.fit_on_train([["a"]] * 8, np.zeros((8, 2)), np.array(["train"] * 8), None,
                                             nr_topics_options=[2, 4, 6])
    assert sweep == [] and chosen == 4


def test_topic_table_separates_reviews_and_news():
    from smm.analysis.topics import topic_table
    df = pd.DataFrame({"split": "train", "lang": "en", "channel": "c", "engagement": 0, "video_id": None,
                       "kind": ["review", "review", "article", "comment"],
                       "source": ["google_play", "app_store", "news_rss", "youtube"]})
    t = topic_table(_FakeTopicModel([0]), df, [0, 0, 0, 0]).iloc[0]
    assert t["reviews_%"] == 50.0 and t["news_%"] == 25.0


# ---------------------------------------------------------------- NER entity text and cache

def test_entity_text_uses_offsets():
    from smm.analysis.ner import entity_text
    text = "Flew Qatar Airways to Abu Dhabi"
    assert entity_text(text, {"word": "QatarAirways", "start": 5, "end": 18}) == "Qatar Airways"
    assert entity_text(text, {"word": "AbuDhabi"}) == "AbuDhabi"                    # no offsets: word
    assert entity_text(text, {"word": "x", "start": 5, "end": 999}) == "x"           # bad offsets: word


def test_run_ner_keeps_spaces_from_offsets_in_every_chunk():
    from smm.analysis.ner import run_ner

    def fake(pieces, batch_size=16):  # like transformers 5.x: `word` without spaces, offsets per piece
        out = []
        for p in pieces:
            ents = []
            for name, label in (("Qatar Airways", "ORG"), ("طيران الإمارات", "ORG"), ("Tim Clark", "PER")):
                i = p.find(name)
                if i >= 0:
                    ents.append({"entity_group": label, "word": name.replace(" ", ""), "start": i,
                                 "end": i + len(name), "score": 0.9})
            out.append(ents)
        return out

    long_text = ("word " * 300) + "Tim Clark said. " + ("more " * 200) + "Qatar Airways"
    res = run_ner(["I love Qatar Airways and طيران الإمارات", long_text], fake)
    assert res[0] == [("Qatar Airways", "ORG"), ("طيران الإمارات", "ORG")]
    assert sorted(res[1]) == [("Qatar Airways", "ORG"), ("Tim Clark", "PER")]


def test_ner_cache_needs_current_format_and_same_ids():
    from smm.analysis.ner import NER_FORMAT, cache_usable
    c = pd.DataFrame({"brand": "Emirates", "id": ["a", "b"], "model_entities": "", "entities": ""})
    assert not cache_usable(c, ["a", "b"])                                   # old file: no format column
    assert not cache_usable(c.assign(ner_format=NER_FORMAT - 1), ["a", "b"])
    assert cache_usable(c.assign(ner_format=NER_FORMAT), ["b", "a"])
    assert not cache_usable(c.assign(ner_format=NER_FORMAT), ["a", "c"])


# ---------------------------------------------------------------- sheets are redrawn only while empty

def test_needs_new_sheet(tmp_path):
    from smm.analysis.validation import JUDGMENT_COLUMNS, needs_new_sheet
    p = tmp_path / "sheet.csv"
    assert needs_new_sheet(p, TOPIC_SHEET_COLUMNS, JUDGMENT_COLUMNS)                        # missing
    pd.DataFrame({"id": ["1"], "fits_topic": [""]}).to_csv(p, index=False)
    assert needs_new_sheet(p, TOPIC_SHEET_COLUMNS, JUDGMENT_COLUMNS)                        # old format
    empty = pd.DataFrame([{c: "" for c in TOPIC_SHEET_COLUMNS}] * 2).assign(id=["1", "2"], text="t")
    empty.to_csv(p, index=False, encoding="utf-8-sig")
    assert needs_new_sheet(p, TOPIC_SHEET_COLUMNS, JUDGMENT_COLUMNS)                        # nothing judged yet
    empty.assign(notes=["", "  unclear "]).to_csv(p, index=False, encoding="utf-8-sig")
    assert not needs_new_sheet(p, TOPIC_SHEET_COLUMNS, JUDGMENT_COLUMNS)                    # started: kept


# ---------------------------------------------------------------- fonts and Arabic shaping

def test_available_fonts_only_installed_and_dejavu_last():
    from smm.analysis.charts import available_fonts
    pref = ["Segoe UI", "Tahoma", "DejaVu Sans"]
    assert available_fonts(pref, {"DejaVu Sans", "Liberation Sans"}) == ["DejaVu Sans"]      # Kaggle
    assert available_fonts(pref, {"Segoe UI", "Tahoma", "DejaVu Sans"}) == pref              # Windows
    assert available_fonts(["Tahoma"], {"Tahoma"}) == ["Tahoma", "DejaVu Sans"]


def test_arabic_shaping_has_no_allah_ligature():
    pytest.importorskip("arabic_reshaper")
    from smm.analysis.charts import _shape_arabic
    s = _shape_arabic("ماشاء الله")
    assert "\ufdf2" not in s                                          # the glyph DejaVu Sans lacks
    assert any("\ufe70" <= c <= "\ufeff" for c in s)                  # still joined letter forms
    assert _shape_arabic("plain text") == "plain text"


def test_topic_tables_only_redoes_outputs_without_a_model(tmp_path):
    import json

    import analyze
    from smm.config import load_config
    out = tmp_path / "analysis"
    (out / "tables").mkdir(parents=True)
    (out / "figures").mkdir()
    topics = pd.DataFrame({
        "topic": [-1, 0, 1, 2, 3], "label": ["out", "T0: login, app", "T1: wife, married", "T2: food", "T3: seats"],
        "size": [10, 300, 200, 150, 120], "ar_%": [0.0, 1.0, 2.0, 3.0, 4.0], "top_video_%": [1.0, 2.0, 3.0, 4.0, 45.0],
        "ctfidf_words": ["", "login, app", "wife, girl", "food, meal", "seat, legroom"],
        "keybert_words": ["", "login app", "wife, married", "good food", "seats"]})
    topics.to_csv(out / "tables" / "topics.csv", index=False, encoding="utf-8-sig")
    rows = []
    for t, counts in {0: (40, 5, 10), 1: (30, 2, 2), 2: (5, 25, 5), 3: (10, 10, 10), -1: (2, 2, 2)}.items():
        for b, k in zip(["Emirates", "Etihad", "Qatar Airways"], counts):
            rows += [{"brand": b, "topic": t, "topic_label": topics.set_index("topic").loc[t, "label"]}] * k
    from smm.analysis.topics import topic_share
    topic_share(pd.DataFrame(rows)).to_csv(out / "tables" / "topic_share_by_brand.csv", index=False,
                                           encoding="utf-8-sig")
    (out / "metrics.json").write_text(json.dumps({"bertopic": {"topics": 4}, "topic_share": {"x": 1}}), encoding="utf-8")
    (out / "analysis_report.md").write_text("# R\n\nTopics left out of the distinctive table OLD\n\nold table\n\n"
                                            "Sanity check, Etihad and more\n", encoding="utf-8")
    analyze.topic_tables_only(load_config(), out)
    lo = pd.read_csv(out / "tables" / "topics_left_out.csv")
    assert sorted(lo["topic"]) == [1, 3]                           # junk entry + 45% from one video
    d = pd.read_csv(out / "tables" / "distinctive_topics.csv")
    assert not set(d["topic"]) & {1, 3}
    p = pd.read_csv(out / "tables" / "presentation_topics.csv")
    assert set(p["topic"]) <= {0, 2}
    assert (out / "figures" / "topic_share_heatmap_presentation.png").exists()
    m = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    assert m["bertopic"]["topics"] == 4 and m["topic_share"]["x"] == 1           # the rest untouched
    assert [r["topic"] for r in m["bertopic"]["left_out_of_distinctive"]] == [1, 3]
    rep = (out / "analysis_report.md").read_text(encoding="utf-8")
    assert "OLD" not in rep and "old table" not in rep and rep.startswith("# R")
    assert rep.count("Topics left out of the distinctive table") == 1 and "Sanity check, Etihad and more" in rep



def _analysis_rows():
    """Topic-input rows as in mentions_analysis.csv: two airlines, YouTube, stores and news."""
    rows = [
        # brand, source, kind, channel, created_at (UTC), lang, topic
        ("Emirates", "youtube", "comment", "Sam Chui", "2025-03-03T15:00:00+00:00", "en", 12),
        ("Emirates", "youtube", "comment", "Sam Chui", "2025-03-03T15:30:00+00:00", "ar", 12),
        ("Emirates", "youtube", "reply", "Ossy", "2025-03-04T16:00:00+00:00", "ar", 7),
        ("Emirates", "youtube", "comment", "Sky", "2025-03-05T16:00:00+00:00", "en", 5),
        ("Emirates", "google_play", "review", "Google Play (AE)", "2025-03-06T14:10:00+00:00", "en", 1),
        ("Emirates", "google_play", "review", "Google Play (AE)", "2025-03-06T14:50:00+00:00", "en", 1),
        ("Emirates", "app_store", "review", "App Store (US)", "2025-03-06T02:00:00+00:00", "en", 4),
        ("Emirates", "app_store", "review", "App Store (GB)", "2025-03-07T02:30:00+00:00", "en", 4),
        ("Emirates", "news_rss", "article", "Reuters", "2025-03-07T07:00:00+00:00", "en", 0),
        ("Emirates", "youtube", "video", "Sam Chui", "2025-03-01T07:00:00+00:00", "en", 12),
        ("Etihad", "google_play", "review", "Google Play (AE)", "2025-03-03T21:00:00+00:00", "ar", 4),
        ("Etihad", "youtube", "comment", "Lounge Guru", "2025-03-03T21:00:00+00:00", "en", 0),
    ]
    df = pd.DataFrame(rows, columns=["brand", "source", "kind", "channel", "created_at", "lang", "topic"])
    df["topic_label"] = "T" + df["topic"].astype(str)
    return df


PERSONAS = {"_note": "ignored", "enthusiasts": {"sources": ["youtube"], "topics": [12]},
            "app_users": {"sources": ["google_play", "app_store"]}, "arabic": {"lang": "ar"},
            "sports": {"topics": [5]}}


def test_persona_table_shares_platforms_and_rest():
    from smm.analysis.insights import REST, persona_table
    t = persona_table(_analysis_rows(), PERSONAS).set_index(["brand", "persona"])
    assert "_note" not in t.index.get_level_values("persona")
    e = t.loc[("Emirates", "enthusiasts")]
    assert e["audience_rows"] == 8                                   # no news article, no video description
    assert e["rows"] == 2 and e["share_of_audience_%"] == 25.0 and e["youtube_%"] == 100.0
    assert e["arabic_%"] == 50.0 and e["top_channels"] == "Sam Chui (2)"
    a = t.loc[("Emirates", "app_users")]
    assert a["rows"] == 4 and a["google_play_%"] == 50.0 and a["app_store_%"] == 50.0
    assert a["top_topics"] == "T1 50.0%; T4 50.0%"
    assert t.loc[("Emirates", "arabic"), "rows"] == 2                 # overlaps with enthusiasts: allowed
    assert t.loc[("Emirates", REST), "rows"] == 0                     # every row is in some persona
    assert t.loc[("Etihad", REST), "rows"] == 1 and t.loc[("Etihad", "arabic"), "google_play_%"] == 100.0


def test_store_timing_home_time_countries_and_no_youtube():
    from smm.analysis.insights import store_timing
    t = store_timing(_analysis_rows()).set_index(["brand", "source"])
    assert set(t.index.get_level_values("source")) == {"google_play", "app_store"}
    gp = t.loc[("Emirates", "google_play")]
    assert gp["rows"] == 2 and gp["utc_offset"] == 4
    assert gp["peak_local"] in ("16-19", "17-20", "18-21") and gp["peak_%"] == 100.0   # 14 UTC = 18 Dubai
    ap_ = t.loc[("Emirates", "app_store")]
    assert ap_["countries"] == "US 50.0%; GB 50.0%"
    assert ap_["busiest_vs_quietest"] is None or pd.isna(ap_["busiest_vs_quietest"])   # some days have 0
    et = t.loc[("Etihad", "google_play")]
    assert et["busiest_day"] == "Tuesday"                           # Mon 21:00 UTC = Tue 01:00 Abu Dhabi


def test_config_personas_point_at_existing_topic_ids():
    from smm.config import load_config
    p = load_config()["analysis"]["personas"]
    assert {"aviation_enthusiasts", "app_users", "arabic_speakers", "sports_fans"} <= set(p)
    ids = {t for k, r in p.items() if not k.startswith("_") for t in r.get("topics", [])}
    assert ids and all(0 <= t < 30 for t in ids)


def test_insights_tables_writes_both_csvs(tmp_path):
    import analyze
    src = tmp_path / "mentions_analysis.csv"
    _analysis_rows().to_csv(src, index=False, encoding="utf-8-sig")
    analyze.insights_tables({"analysis": {"personas": PERSONAS}}, tmp_path / "out", src, sentiment_csv=None)
    p = pd.read_csv(tmp_path / "out" / "tables" / "insights_personas.csv", encoding="utf-8-sig")
    s = pd.read_csv(tmp_path / "out" / "tables" / "insights_store_timing.csv", encoding="utf-8-sig")
    assert len(p) == 2 * 5 and len(s) == 3


# ---------------------------------------------------------------- manual checks: AI suggestions, report

EVAL_PRODUCTS = {"Airbus A380": ["a380", "airbus 380"], "Airport Lounge": ["lounge"], "Qsuite": ["qsuite", "q suite"]}


def test_needs_new_sheet_allows_extra_columns_and_keeps_started_sheets(tmp_path):
    from smm.analysis.validation import NER_SHEET_COLUMNS, needs_new_sheet
    p = tmp_path / "ner.csv"
    judged = ["gold_entities", "notes", "ai_suggested_entities"]
    base = pd.DataFrame([{c: "" for c in NER_SHEET_COLUMNS}] * 2).assign(id=["1", "2"], text="t")
    base.insert(7, "ai_suggested_entities", ["Dubai | LOC", "-"])
    base.to_csv(p, index=False, encoding="utf-8-sig")
    assert not needs_new_sheet(p, NER_SHEET_COLUMNS, judged)        # extra column + AI suggestions: kept
    base.assign(ai_suggested_entities="", gold_entities=["-", ""]).to_csv(p, index=False, encoding="utf-8-sig")
    assert not needs_new_sheet(p, NER_SHEET_COLUMNS, judged)        # labelling started: kept
    base.drop(columns="text").to_csv(p, index=False, encoding="utf-8-sig")
    assert needs_new_sheet(p, NER_SHEET_COLUMNS, judged)            # a generated column missing: old format


def test_ner_scoring_uses_canonical_product_names_and_only_gold():
    from smm.analysis.validation import score_ner_sheet
    sheet = pd.DataFrame({"brand": ["E", "E"], "id": ["1", "2"],
                          "gold_entities": ["A380 | PRODUCT ; Dubai | LOC", "-"],
                          "ai_suggested_entities": ["Sam | PER", "Paris | LOC"]})
    preds = pd.DataFrame({"brand": ["E", "E"], "id": ["1", "2"],
                          "entities": ["Airbus A380 | PRODUCT ; Dubai | LOC", "Business lounge | PRODUCT"]})
    allrow = score_ner_sheet(sheet, preds, EVAL_PRODUCTS).set_index("type").loc["ALL (micro)"]
    assert (allrow["tp"], allrow["fp"], allrow["fn"]) == (2, 1, 0)   # A380 = Airbus A380; lounge row 2 is an FP
    without = score_ner_sheet(sheet, preds).set_index("type").loc["ALL (micro)"]
    assert without["tp"] == 1                                        # no product list: spelling decides


def test_ai_agreement_counts_rows_changed_by_the_human():
    from smm.analysis.validation import ai_agreement
    sheet = pd.DataFrame({"gold_entities": ["the Dubai | LOC", "q suite | PRODUCT", "-", ""],
                          "ai_suggested_entities": ["dubai | LOC", "Qsuite | PRODUCT ; Doha | LOC", "-", "X | ORG"]})
    assert ai_agreement(sheet, EVAL_PRODUCTS) == {"labelled": 3, "differ": 1, "same": 2}
    assert ai_agreement(sheet.drop(columns="ai_suggested_entities")) == {}


def test_better_topic_counts_with_labels():
    from smm.analysis.validation import better_topic_counts
    sheet = pd.DataFrame({"topic": ["0", "0", "19", "2"], "topic_label": ["T0: a", "T0: a", "T19: bad", "T2: app"],
                          "better_topic": ["19", "19", "", "4"]})
    c = better_topic_counts(sheet)
    assert c.iloc[0].to_dict() == {"better_topic": "19", "times": 2, "topic_label": "T19: bad"}
    assert c.iloc[1]["topic_label"] == ""                            # topic 4 not in the sheet


def test_evaluate_ner_section_and_report_update(tmp_path):
    import evaluate
    s = pd.DataFrame({"brand": ["E", "Q"], "id": ["1", "2"], "gold_entities": ["Dubai | LOC", "-"],
                      "ai_suggested_entities": ["Dubai | LOC", "Doha | LOC"]})
    p = pd.DataFrame({"brand": ["E", "Q"], "id": ["1", "2"], "entities": ["Dubai | LOC", ""]})
    lines = evaluate.ner_section(s, p, None)
    text = "\n".join(lines)
    assert "| E | 1.0 | 1.0 | 1.0 |" in text and "| Q |" in text
    assert "differ from the suggestion in **1 of 2**" in text
    assert evaluate.ner_section(s.assign(gold_entities=""), p, None)[-1].startswith("Not labelled yet")
    rep = tmp_path / "analysis_report.md"
    rep.write_text("# R\n\n## 6. NER\n\nkeep\n\n## 7. Evaluation\n\nold pointer\n", encoding="utf-8")
    assert evaluate.update_report(rep, ["# Evaluation\n", "## Manual check\n", "34 of 60"])
    out = rep.read_text(encoding="utf-8")
    assert "old pointer" not in out and "keep" in out and "### Manual check" in out and "34 of 60" in out
    assert out.count("## 7. Evaluation") == 1
    assert not evaluate.update_report(tmp_path / "missing.md", lines)


def test_sensible_by_length_bands():
    from smm.analysis.validation import sensible_by_length
    sheet = pd.DataFrame({"text": ["good app", "one two three four five six", " ".join(["w"] * 50), "ok", ""],
                          "topic_makes_sense": ["yes", "no", "no", "", "yes"]})
    t = sensible_by_length(sheet).set_index("words")
    assert t.loc["1-5", "labelled"] == 1 and t.loc["1-5", "sensible_%"] == 100.0   # blank judgment not counted
    assert t.loc["6-15", "sensible"] == 0 and t.loc["41+", "labelled"] == 1
    assert t.loc["16-40", "sensible_%"] is None or pd.isna(t.loc["16-40", "sensible_%"])


# ---------------------------------------------------------------- GUI (reputation/app.py): MT's pages

MT_PAGES = ["Topics", "Audience", "Entities", "Personas & recommendations", "Evaluation"]


@pytest.mark.parametrize("page", MT_PAGES)
def test_gui_mt_page_renders_for_every_airline(page):
    """Opens each of MT's pages in the real app (precomputed files only) and switches the airline."""
    pytest.importorskip("streamlit")
    from pathlib import Path

    from streamlit.testing.v1 import AppTest
    app = Path(__file__).resolve().parents[1] / "reputation" / "app.py"
    at = AppTest.from_file(str(app), default_timeout=120).run()
    assert not at.exception, at.exception
    at.sidebar.radio[0].set_value(page).run()
    assert not at.exception, at.exception
    assert not at.warning, [w.value for w in at.warning]            # no missing tables
    radios = [r for r in at.radio if r.label == "Airline"]
    for brand in (["Emirates", "Qatar Airways", "Etihad"] if radios else [None]):
        if brand:
            radios[0].set_value(brand).run()
            assert not at.exception, (brand, at.exception)
        assert len(at.get("vega_lite_chart")) + len(at.dataframe) > 0, (page, brand)


def test_sentiment_by_topic_shares_and_join_counts():
    from smm.analysis.insights import sentiment_by_topic
    a = pd.DataFrame({"brand": ["E", "E", "E", "Q"], "id": ["1", "2", "3", "1"], "topic": [4, 4, 1, 4],
                      "topic_label": ["T4", "T4", "T1", "T4"]})
    s = pd.DataFrame({"brand": ["E", "E", "Q", "Q"], "id": ["1", "2", "1", "9"],
                      "final_sentiment": ["negative", "positive", "negative", "neutral"]})
    t, join = sentiment_by_topic(a, s)
    assert join == {"analysis_rows": 4, "matched": 3, "unmatched": 1}           # E/3 has no label
    e4 = t[(t["brand"] == "E") & (t["topic"] == 4)].iloc[0]
    assert e4["rows"] == 2 and e4["negative_%"] == 50.0 and e4["positive_%"] == 50.0 and e4["neutral_%"] == 0.0
    assert set(t["brand"]) == {"E", "Q"} and len(t) == 2                        # same id under Q kept apart


def test_insights_tables_writes_sentiment_table(tmp_path):
    import analyze
    src, sent = tmp_path / "mentions_analysis.csv", tmp_path / "sent.csv"
    rows = _analysis_rows().assign(id=[str(i) for i in range(12)])
    rows.to_csv(src, index=False, encoding="utf-8-sig")
    rows[["brand", "id"]].assign(final_sentiment="negative").to_csv(sent, index=False, encoding="utf-8-sig")
    analyze.insights_tables({"analysis": {"personas": PERSONAS}}, tmp_path / "out", src, sentiment_csv=sent)
    t = pd.read_csv(tmp_path / "out" / "tables" / "sentiment_by_topic.csv", encoding="utf-8-sig")
    assert t["rows"].sum() == 12 and (t["negative_%"] == 100.0).all()


def test_own_airline_codes_are_dropped_like_the_full_name():
    from smm.analysis.ner import drop_own_brand, own_brand_names
    cfgs = [{"brand": "Emirates", "brand_stopwords": ["emirates"], "relevance": None},
            {"brand": "Qatar Airways", "brand_stopwords": ["qatar"], "relevance": None}]
    names = own_brand_names(cfgs, aud.OFFICIAL_CHANNELS, {"Emirates": ["EK"], "Qatar Airways": ["QR"]})
    ents = [[("EK", "ORG"), ("QR", "ORG"), ("EKO", "ORG")], [("qr", "ORG"), ("EK", "ORG")]]
    out = drop_own_brand(ents, ["Emirates", "Qatar Airways"], names)
    assert out[0] == [("QR", "ORG"), ("EKO", "ORG")]      # own code gone; rival code and a longer word kept
    assert out[1] == [("EK", "ORG")]
    assert own_brand_names(cfgs, aud.OFFICIAL_CHANNELS)["Emirates"][0] == {"emirates"}   # no codes by default


def test_retype_entities_moves_ice_to_products_and_dedupes():
    from smm.analysis.ner import retype_entities
    fixes = {"ICE": {"name": "ICE entertainment", "type": "PRODUCT"}}
    ents = [[("ICE", "ORG"), ("ICE entertainment", "PRODUCT"), ("Dubai", "LOC")], [("ice", "ORG")], []]
    assert retype_entities(ents, fixes) == [[("ICE entertainment", "PRODUCT"), ("Dubai", "LOC")],
                                            [("ICE entertainment", "PRODUCT")], []]
    assert retype_entities(ents, None) is ents


def test_config_has_own_names_and_type_fixes():
    from smm.config import load_config
    a = load_config()["analysis"]
    assert a["own_airline_names"] == {"Emirates": ["EK"], "Qatar Airways": ["QR"], "Etihad": ["EY", "Ethihad", "Ethiad"]}
    assert a["entity_type_fixes"]["ICE"]["type"] == "PRODUCT" and a["entity_type_fixes"]["Avios"]["type"] == "PRODUCT"


def test_entity_tables_only_redoes_tables_from_predictions(tmp_path):
    import json

    import analyze
    from smm.config import load_config
    out = tmp_path / "analysis"
    (out / "tables").mkdir(parents=True)
    (out / "figures").mkdir()
    pred = pd.DataFrame({
        "brand": ["Emirates"] * 3 + ["Qatar Airways"] * 2,
        "id": ["1", "2", "3", "4", "5"],
        "entities": ["EK | ORG ; ICE | ORG ; Dubai | LOC", "Emirates | ORG ; QR | ORG", "ICE | ORG",
                     "QR | ORG ; EK | ORG ; Doha | LOC", ""]})
    pred.to_csv(out / "ner_predictions.csv", index=False, encoding="utf-8-sig")
    (out / "metrics.json").write_text(json.dumps({"bertopic": {"topics": 4}, "ner": {"old": 1}}), encoding="utf-8")
    (out / "analysis_report.md").write_text("# R\n\n## 6. Named entities\n\nold\n\n## 7. Evaluation\n\nkept\n",
                                            encoding="utf-8")
    analyze.entity_tables_only(load_config(), out)
    t = pd.read_csv(out / "tables" / "top_entities_by_brand.csv", encoding="utf-8-sig")
    em = t[t["brand"] == "Emirates"]
    assert "EK" not in set(em["entity"]) and "ICE" not in set(em["entity"])
    assert em.set_index("entity").loc["ICE entertainment", "type"] == "PRODUCT"
    assert em.set_index("entity").loc["ICE entertainment", "mentions"] == 2
    assert "QR" in set(em["entity"])                                   # rival code kept
    qr = t[t["brand"] == "Qatar Airways"]
    assert "QR" not in set(qr["entity"]) and "EK" in set(qr["entity"])
    m = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    assert m["bertopic"] == {"topics": 4} and "old" not in m["ner"]
    rep = (out / "analysis_report.md").read_text(encoding="utf-8")
    assert "old" not in rep and rep.endswith("## 7. Evaluation\n\nkept\n")
    assert (out / "figures" / "top_entities_emirates.png").exists()
