"""Leakage-safe splits for the mentions (task 2) and app reviews (task A)."""
from collections import Counter

from smm.splits import (SHARES, assign_splits, check_no_leakage, hash_fraction, split_for_group,
                        split_group)


def m(id_, text, source="youtube", kind="comment", parent=None, brand="Emirates", title=""):
    return {"id": id_, "source": source, "kind": kind, "brand": brand, "title": title, "channel": "",
            "text_clean": text, "extra": {"parent_video_id": parent} if parent else {}}


def test_groups():
    assert split_group(m("youtube_video_A", "t", kind="video")) == "youtube_video_A"
    assert split_group(m("c1", "t", parent="youtube_video_A")) == "youtube_video_A"
    assert split_group(m("r1", "t", kind="reply", parent="youtube_video_A")) == "youtube_video_A"
    assert split_group(m("g1", "t", source="google_play", kind="review")) == "g1"
    a = m("n1", "x", source="news_rss", kind="article", title="Emirates adds flights - Reuters")
    b = m("n2", "y", source="newsapi", kind="article", title="Emirates Adds Flights")
    a["channel"] = "Reuters"
    assert split_group(a) == split_group(b)


def test_hash_split_is_fixed_and_follows_the_shares():
    assert hash_fraction("abc") == hash_fraction("abc") and 0 <= hash_fraction("abc") < 1
    assert split_for_group("youtube_video_A") == split_for_group("youtube_video_A")
    counts = Counter(split_for_group(f"group{i}") for i in range(20000))
    for name, share in SHARES.items():
        assert abs(counts[name] / 20000 - share) < 0.02


def test_comments_stay_with_their_video_and_brands_share_a_split():
    recs = [m("youtube_video_A", "video text", kind="video")]
    recs += [m(f"c{i}", f"comment number {i}", parent="youtube_video_A") for i in range(30)]
    recs += [m("youtube_video_A", "video text", kind="video", brand="Etihad")]   # same video, 2nd brand
    assign_splits(recs)
    assert len({r["split"] for r in recs}) == 1


def test_identical_review_texts_share_a_split_without_chaining_videos():
    recs = [m(f"g{i}", "good app", source="google_play", kind="review", brand=b)
            for i, b in enumerate(["Emirates", "Etihad", "Qatar Airways"] * 20)]
    # two videos sharing a generic comment must NOT be merged into one group
    recs += [m("youtube_video_A", "video A", kind="video"), m("youtube_video_B", "video B", kind="video"),
             m("ca", "thank you", parent="youtube_video_A"), m("cb", "thank you", parent="youtube_video_B")]
    assign_splits(recs)
    assert len({r["split"] for r in recs if r["text_clean"] == "good app"}) == 1
    assert {r["split_group"] for r in recs if r["id"] in ("ca", "cb")} == {"youtube_video_A", "youtube_video_B"}
    assert check_no_leakage(recs)["groups_in_two_splits"] == 0
    assert check_no_leakage(recs)["texts_in_two_splits"] == 0


def test_later_copy_of_a_text_is_flagged():
    # find two video ids that land in different splits
    vids = [f"youtube_video_{i}" for i in range(50)]
    a = next(v for v in vids if split_for_group(v) == "train")
    b = next(v for v in vids if split_for_group(v) == "test")
    recs = [m("ca", "me too", parent=a), m("ca2", "other words", parent=a),
            m("cb", "me too", parent=b), m("cb2", "more words", parent=b)]
    assign_splits(recs)
    flags = {r["id"]: r["text_in_earlier_split"] for r in recs}
    assert flags == {"ca": False, "ca2": False, "cb": True, "cb2": False}
    assert check_no_leakage(recs) == {"groups_in_two_splits": 0, "texts_in_two_splits": 0,
                                      "rows_flagged_text_in_earlier_split": 1}


def test_splits_do_not_depend_on_row_order():
    recs = [m(f"g{i}", t, source="google_play", kind="review") for i, t in
            enumerate(["good app", "bad app", "good app", "nice", "nice", "slow app"])]
    first = {r["id"]: r["split"] for r in assign_splits([dict(r) for r in recs])}
    second = {r["id"]: r["split"] for r in assign_splits([dict(r) for r in reversed(recs)])}
    assert first == second
