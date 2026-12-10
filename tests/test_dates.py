"""Task B: created_at is the original posting time in UTC, and collected_at is stored separately."""
import time
from datetime import datetime, timedelta, timezone

from smm.collectors import news, youtube
from smm.collectors.appstores import _local_to_utc, apple_entry_to_mention, play_review_to_mention
from smm.preprocessing import preprocess_records
from smm.schema import Mention, check_dates, to_iso


# ---- to_iso: every input form ends up as the same UTC string -----------------------------

def test_to_iso_converts_other_timezones_to_utc():
    expected = "2026-12-01T10:00:00+00:00"
    assert to_iso("2026-12-01T10:00:00Z") == expected                       # YouTube, NewsAPI
    assert to_iso("2026-12-01T12:00:00+02:00") == expected                   # offset in the string
    assert to_iso("2026-12-01T03:00:00-07:00") == expected                   # Apple feed (Pacific)
    assert to_iso(datetime(2026, 12, 1, 14, tzinfo=timezone(timedelta(hours=4)))) == expected
    assert to_iso(1796119200) == expected                                   # unix time (Reddit)
    assert to_iso(time.gmtime(1796119200)) == expected                      # feedparser struct_time


def test_to_iso_empty_stays_empty():
    assert to_iso(None) == "" and to_iso("") == ""


def test_google_play_local_time_is_converted_to_utc():
    # google-play-scraper returns datetime.fromtimestamp(ts): local time with no timezone.
    ts = 1796119200
    assert _local_to_utc(datetime.fromtimestamp(ts)) == to_iso(ts) == "2026-12-01T10:00:00+00:00"


# ---- every collector: created_at comes from the post, collected_at is "now" ---------------

def _all_converters():
    video = youtube.video_to_mention({"id": {"videoId": "v1"}, "snippet": {
        "title": "t", "description": "d", "channelTitle": "c", "channelId": "ch",
        "publishedAt": "2025-03-01T10:00:00Z"}}, "Emirates", "k")
    comment_sn = {"textOriginal": "hi", "authorDisplayName": "a",
                  "publishedAt": "2025-03-02T10:00:00Z", "updatedAt": "2026-01-01T00:00:00Z"}
    thread = {"snippet": {"topLevelComment": {"id": "c1", "snippet": comment_sn}, "totalReplyCount": 1},
              "replies": {"comments": [{"id": "r1", "snippet": {**comment_sn,
                                                                "publishedAt": "2025-03-03T10:00:00Z"}}]}}
    comment, reply = youtube.thread_to_mentions(thread, video, "Emirates", "k")
    apple = apple_entry_to_mention({"im:rating": {"label": "5"}, "id": {"label": "1"},
                                    "title": {"label": "t"}, "content": {"label": "c"},
                                    "updated": {"label": "2025-03-04T03:00:00-07:00"}},
                                   "Emirates", "1", "us")
    play = play_review_to_mention({"reviewId": "p1", "content": "c", "score": 4,
                                   "at": datetime.fromtimestamp(1741255200)}, "Emirates", "a", "en", "ae")
    article = news.article_to_mention({"title": "t", "url": "u", "publishedAt": "2025-03-07T10:00:00Z"},
                                      "Emirates", "k")
    return {"video": (video, "2025-03-01T10:00:00+00:00"),
            # publishedAt (first posted), not updatedAt (last edited)
            "comment": (comment, "2025-03-02T10:00:00+00:00"),
            "reply": (reply, "2025-03-03T10:00:00+00:00"),
            "app_store": (apple, "2025-03-04T10:00:00+00:00"),
            "google_play": (play, "2025-03-06T10:00:00+00:00"),
            "newsapi": (article, "2025-03-07T10:00:00+00:00")}


def test_created_at_is_the_posting_time_in_utc_for_every_source():
    for name, (m, expected) in _all_converters().items():
        assert m.created_at == expected, name


def test_collected_at_is_separate_and_is_the_collection_time():
    before = datetime.now(timezone.utc).replace(microsecond=0)
    for name, (m, _) in _all_converters().items():
        collected = datetime.fromisoformat(m.collected_at)
        assert collected >= before and collected != datetime.fromisoformat(m.created_at), name
    assert check_dates([m.to_dict() for m, _ in _all_converters().values()])["youtube"] == {
        "records": 3, "created_at_empty": 0, "created_at_not_utc": 0,
        "collected_at_not_utc": 0, "created_after_collected": 0}


def test_preprocessing_keeps_both_dates_unchanged():
    m = Mention(id="x", source="newsapi", kind="article", brand="Emirates", keyword="k",
                text="Emirates adds new flights to Dublin", created_at="2025-03-07T10:00:00+00:00",
                collected_at="2026-12-08T18:00:00+00:00").to_dict()
    out, _ = preprocess_records([m])
    assert (out[0]["created_at"], out[0]["collected_at"]) == (m["created_at"], m["collected_at"])


# ---- check_dates finds each kind of problem ---------------------------------------------

def test_check_dates_flags_problems():
    ok = "2026-12-01T10:00:00+00:00"
    rows = [{"source": "s", "created_at": ok, "collected_at": ok},
            {"source": "s", "created_at": "", "collected_at": ok},
            {"source": "s", "created_at": "2026-12-01 10:00", "collected_at": ok},
            {"source": "s", "created_at": "2026-12-02T10:00:00+00:00", "collected_at": ok},
            {"source": "s", "created_at": ok, "collected_at": ""}]
    assert check_dates(rows)["s"] == {"records": 5, "created_at_empty": 1, "created_at_not_utc": 1,
                                      "collected_at_not_utc": 1, "created_after_collected": 1}
