from smm.preprocessing.dedup import deduplicate, text_fingerprint


def rec(id_, text, source="reddit", created="2026-01-01T00:00:00+00:00"):
    return {"id": id_, "source": source, "text": text, "created_at": created}


def test_same_id_removed():
    kept, stats = deduplicate([rec("1", "a b"), rec("1", "a b c")], by_text=False)
    assert len(kept) == 1 and stats["duplicate_id"] == 1


def test_same_id_different_source_is_not_duplicate():
    kept, _ = deduplicate([rec("1", "x", "reddit"), rec("1", "y", "youtube")])
    assert len(kept) == 2


def test_same_text_ignoring_case_punctuation_spaces():
    recs = [rec("1", "Almarai milk is GREAT!"), rec("2", "almarai  milk is great"),
            rec("3", "Almarai milk, is great...")]
    kept, stats = deduplicate(recs)
    assert len(kept) == 1 and stats["duplicate_text"] == 2


def test_arabic_spelling_variants_are_duplicates():
    assert text_fingerprint("أحبُّ منتجات المراعى") == text_fingerprint("احب منتجات المراعي")


def test_different_texts_kept():
    kept, stats = deduplicate([rec("1", "good milk"), rec("2", "bad milk")])
    assert len(kept) == 2 and stats == {"duplicate_id": 0, "duplicate_text": 0}


def test_earliest_copy_is_kept():
    recs = [rec("late", "same text", created="2026-05-01T00:00:00+00:00"),
            rec("early", "same text", created="2026-01-01T00:00:00+00:00")]
    kept, _ = deduplicate(recs)
    assert kept[0]["id"] == "early"


def test_no_duplicates_left_after_dedup():
    recs = [rec(str(i % 7), f"text {i % 5}") for i in range(50)]
    kept, stats = deduplicate(recs)
    assert len({(r["source"], r["id"]) for r in kept}) == len(kept)
    assert len({text_fingerprint(r["text"]) for r in kept}) == len(kept)
    assert len(kept) + stats["duplicate_id"] + stats["duplicate_text"] == 50
