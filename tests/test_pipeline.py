from smm.preprocessing.pipeline import preprocess_records


def rec(id_, text, source="reddit"):
    return {"id": id_, "source": source, "kind": "post", "brand": "Almarai",
            "keyword": "Almarai", "text": text, "created_at": "2026-01-01T00:00:00+00:00",
            "extra": {}}


RAW = [
    rec("1", "Almarai milk is the BEST!!! 😍 https://t.co/abc"),
    rec("1", "Almarai milk is the BEST!!! 😍 https://t.co/abc"),          # duplicate id
    rec("2", "almarai milk is the best"),                                  # duplicate text
    rec("3", "منتجات المراعي ممتازة جداً 👍"),
    rec("4", "😂😂 https://t.co/x"),                                       # empty after cleaning
    rec("5", "ok"),                                                        # too short
    rec("6", "Le service client est vraiment excellent et rapide aujourd'hui"),  # French
    rec("7", "this milk tastes great حليب المراعي حلو", source="youtube"),  # mixed
]


def test_pipeline_counts_add_up():
    out, report = preprocess_records(RAW)
    assert report["input"] == len(RAW)
    assert report["output"] == len(out)
    assert report["input"] == report["output"] + sum(report["removed"].values())


def test_pipeline_removes_each_kind_of_noise():
    _, report = preprocess_records(RAW)
    assert report["removed"] == {"duplicate_id": 1, "empty_after_cleaning": 1, "too_short": 1,
                                 "other_language": 1, "duplicate_text": 1}
    assert report["other_languages_dropped"] == {"fr": 1}


def test_pipeline_output_columns_and_values():
    out, _ = preprocess_records(RAW)
    by_id = {r["id"]: r for r in out}
    assert set(by_id) == {"1", "3", "7"}
    r = by_id["1"]
    assert r["text_raw"].startswith("Almarai milk")
    assert r["text_clean"] == "Almarai milk is the BEST!!!"
    assert r["text_norm"] == "almarai milk is the best!!!"
    assert r["lang"] == "en"
    assert r["tokens"] == ["almarai", "milk", "is", "the", "best"]
    assert r["tokens_nostop"] == ["almarai", "milk", "best"]
    assert by_id["3"]["lang"] == "ar" and by_id["3"]["text_norm"] == "منتجات المراعي ممتازه جدا"
    assert by_id["7"]["lang"] == "mixed"


def test_language_filter_can_be_disabled():
    out, report = preprocess_records(RAW, keep_languages=None)
    assert "fr" in {r["lang"] for r in out}
    assert "other_language" not in report["removed"]


def test_brand_as_extra_stopword():
    out, _ = preprocess_records(RAW, extra_stopwords={"almarai", "المراعي"})
    assert all("almarai" not in r["tokens_nostop"] and "المراعي" not in r["tokens_nostop"] for r in out)


def test_relevance_filter_uses_normalized_text():
    from smm.preprocessing.pipeline import is_relevant
    rel = {"must_contain_any": ["Emirates", "طيران الإمارات"], "exclude_if_contains": ["Team Emirates"]}
    assert is_relevant("emirates adds a380 flights to sydney", **rel)
    assert is_relevant("رئيس طيران الامارات يتحدث عن الارباح", **rel)        # إ vs ا still matches
    assert not is_relevant("uae team emirates wins the stage", **rel)          # excluded phrase
    assert not is_relevant("real madrid unveils new jersey", **rel)            # brand not mentioned


def test_date_and_relevance_filters_in_pipeline():
    recs = [dict(rec("a", "Emirates launches new route to Lisbon"), created_at="2026-03-01T00:00:00+00:00"),
            dict(rec("b", "Emirates opens new lounge in Dubai"), created_at="2016-03-01T00:00:00+00:00"),
            dict(rec("c", "Real Madrid unveils the new home jersey"), created_at="2026-03-01T00:00:00+00:00")]
    out, report = preprocess_records(recs, min_date="2025-01-01",
                                     relevance={"must_contain_any": ["emirates"]})
    assert [r["id"] for r in out] == ["a"]
    assert report["removed"]["too_old"] == 1 and report["removed"]["not_about_brand"] == 1
    assert report["input"] == report["output"] + sum(report["removed"].values())


def test_relevance_exclusions_match_whole_words_only():
    from smm.preprocessing.pipeline import is_relevant
    rel = {"must_contain_any": ["emirates"], "exclude_if_contains": ["emirates post"]}
    assert is_relevant("emirates posts record profits for third year", **rel)   # 'posts' != 'post'
    assert not is_relevant("emirates post launches new stamps", **rel)


def test_comments_inherit_relevance_from_their_video():
    def yt(id_, kind, text, parent=None):
        return {"id": id_, "source": "youtube", "kind": kind, "brand": "Emirates", "keyword": "Emirates",
                "text": text, "created_at": "2026-03-01T00:00:00+00:00",
                "extra": {"parent_video_id": parent} if parent else {}}
    recs = [yt("v1", "video", "Emirates A380 first class review"),
            yt("c1", "comment", "the crew on this flight were so friendly", "v1"),      # kept: video is relevant
            yt("c2", "comment", "go watch team emirates win the tour today", "v1"),     # excluded phrase
            yt("v2", "video", "Real Madrid unveils the new home jersey"),
            yt("c3", "comment", "the crew on that bus were so friendly", "v2"),          # video not relevant
            yt("r1", "reply", "same here, they lost my luggage twice", "v1"),           # replies inherit too
            yt("r2", "reply", "same here, they lost my luggage again", "v2")]
    out, report = preprocess_records(recs, relevance={"must_contain_any": ["emirates"],
                                                      "exclude_if_contains": ["team emirates"]})
    assert sorted(r["id"] for r in out) == ["c1", "r1", "v1"]
    assert report["input"] == report["output"] + sum(report["removed"].values())


def test_sentiment_column_keeps_emojis_punctuation_and_words():
    out, _ = preprocess_records([rec("s1", "@bob NOT good at all!!! 😡 https://t.co/x #fail")])
    r = out[0]
    assert r["text_sentiment"] == "NOT good at all!!! 😡 fail"   # only the link and @user removed
    assert "😡" not in r["text_clean"]


def test_app_reviews_are_relevant_without_naming_the_brand():
    def review(id_, text):
        return {"id": id_, "source": "google_play", "kind": "review", "brand": "Emirates", "keyword": "",
                "text": text, "created_at": "2026-11-01T00:00:00+00:00", "extra": {"rating": 1}}
    recs = [review("r1", "the app keeps crashing at check in"),
            review("r2", "team emirates jersey is great but this app crashes"),   # excluded phrase
            {**review("n1", "the app keeps crashing every day"), "kind": "article"}]  # non-reviews still need the brand
    out, _ = preprocess_records(recs, relevance={"must_contain_any": ["emirates"],
                                                 "exclude_if_contains": ["team emirates"]})
    assert [r["id"] for r in out] == ["r1"]
