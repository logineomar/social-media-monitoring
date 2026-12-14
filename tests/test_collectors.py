"""Collector tests use fake API responses - no network or API keys required."""
from types import SimpleNamespace

from smm.collectors import news, reddit, youtube

GOOGLE_NEWS_XML = """<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0"><channel><title>"Almarai" - Google News</title>
<item>
  <title>Almarai reports record profit - Reuters</title>
  <link>https://news.google.com/articles/abc</link>
  <guid>abc</guid>
  <pubDate>Mon, 30 Nov 2026 10:00:00 GMT</pubDate>
  <description>&lt;a href="x"&gt;Almarai reports record profit&lt;/a&gt;&amp;nbsp;&lt;font&gt;Reuters&lt;/font&gt;</description>
  <source url="https://www.reuters.com">Reuters</source>
</item>
<item>
  <title>المراعي تطلق منتجا جديدا - العربية</title>
  <link>https://news.google.com/articles/def</link>
  <guid>def</guid>
  <pubDate>Tue, 01 Dec 2026 08:30:00 GMT</pubDate>
  <source url="https://www.alarabiya.net">العربية</source>
</item>
</channel></rss>"""


def test_parse_google_news_feed():
    items = news.parse_feed(GOOGLE_NEWS_XML, "Almarai", "Almarai")
    assert len(items) == 2
    a, b = items
    assert a.title == "Almarai reports record profit"      # outlet suffix stripped
    assert a.text == "Almarai reports record profit"       # duplicate summary not appended
    assert a.channel == "Reuters"
    assert a.created_at == "2026-11-30T10:00:00+00:00"
    assert a.source == "news_rss" and a.kind == "article"
    assert b.channel == "العربية" and b.title == "المراعي تطلق منتجا جديدا"
    assert a.id != b.id


def test_parse_feed_keyword_filter():
    assert len(news.parse_feed(GOOGLE_NEWS_XML, "Almarai", "المراعي", require_keyword=True)) == 1


def test_google_news_url_encodes_arabic():
    url = news.google_news_url("المراعي", "ar", "SA")
    assert "hl=ar&gl=SA&ceid=SA:ar" in url and "%D8" in url


def test_newsapi_article():
    m = news.article_to_mention({"title": "T", "description": "D", "url": "u",
                                 "source": {"name": "BBC"}, "publishedAt": "2026-12-01T10:00:00Z"},
                                "B", "k")
    assert (m.text, m.channel, m.created_at) == ("T. D", "BBC", "2026-12-01T10:00:00+00:00")


def _fake_post():
    return SimpleNamespace(id="p1", title="Almarai price increase?", selftext="Anyone noticed?",
                           author="user1", subreddit="saudiarabia", permalink="/r/saudiarabia/p1",
                           created_utc=1764590400, score=42, num_comments=3)


def test_reddit_post_conversion():
    m = reddit.post_to_mention(_fake_post(), "Almarai", "Almarai")
    assert m.id == "reddit_post_p1" and m.channel == "r/saudiarabia"
    assert m.text == "Almarai price increase?\nAnyone noticed?"
    assert m.engagement == 42 and m.created_at == "2025-12-01T12:00:00+00:00"


def test_reddit_comment_conversion_and_deleted_author():
    c = SimpleNamespace(id="c1", body="yes, 2 riyals more", author=None,
                        permalink="/r/saudiarabia/p1/c1", created_utc=1764590500, score=5)
    m = reddit.comment_to_mention(c, _fake_post(), "Almarai", "Almarai")
    assert m.kind == "comment" and m.author == "[deleted]"
    assert m.extra["parent_post_id"] == "reddit_post_p1"


def test_youtube_conversion():
    item = {"id": {"videoId": "v1"}, "snippet": {"title": "Review", "description": "Almarai juice",
                                                 "channelTitle": "FoodChan",
                                                 "publishedAt": "2026-10-01T00:00:00Z"}}
    v = youtube.video_to_mention(item, "Almarai", "Almarai")
    assert v.id == "youtube_video_v1" and v.url.endswith("v=v1") and v.channel == "FoodChan"
    thread = {"snippet": {"totalReplyCount": 2, "topLevelComment": {"id": "c9", "snippet": {
        "textOriginal": "طعمه رائع", "authorDisplayName": "Sara", "likeCount": 7,
        "publishedAt": "2026-10-02T00:00:00Z"}}}}
    c = youtube.comment_to_mention(thread, v, "Almarai", "Almarai")
    assert c.text == "طعمه رائع" and c.engagement == 7 and c.extra["reply_count"] == 2


def test_youtube_titles_are_unescaped():
    item = {"id": {"videoId": "v2"}, "snippet": {"title": "World&#39;s Longest &amp; Best",
                                                 "description": "A &quot;test&quot;",
                                                 "publishedAt": "2026-10-01T00:00:00Z"}}
    v = youtube.video_to_mention(item, "Emirates", "Emirates")
    assert v.title == "World's Longest & Best" and v.text == "World's Longest & Best\nA \"test\""


def _video_with_channel():
    item = {"id": {"videoId": "v1"}, "snippet": {"title": "Review", "description": "Emirates A380",
                                                 "channelTitle": "Nonstop Dan", "channelId": "UCdan",
                                                 "publishedAt": "2026-10-01T00:00:00Z"}}
    return youtube.video_to_mention(item, "Emirates", "Emirates")


def test_youtube_video_statistics():
    v = _video_with_channel()
    youtube.add_statistics(v, {"viewCount": "120000", "likeCount": "3400", "commentCount": "812"})
    assert v.engagement == 3400
    assert v.extra == {"channel_id": "UCdan", "view_count": 120000, "like_count": 3400, "comment_count": 812}


def test_youtube_statistics_hidden_likes():
    v = _video_with_channel()
    youtube.add_statistics(v, {"viewCount": "50"})       # likes hidden by the creator
    assert v.engagement == 0 and v.extra["like_count"] is None and v.extra["view_count"] == 50


def test_youtube_thread_with_replies_and_creator_flag():
    v = _video_with_channel()
    thread = {"snippet": {"totalReplyCount": 2, "topLevelComment": {"id": "c1", "snippet": {
        "textOriginal": "Lost my bag on this route", "authorDisplayName": "@sara",
        "authorChannelId": {"value": "UCsara"}, "likeCount": 4, "publishedAt": "2026-10-02T00:00:00Z"}}},
        "replies": {"comments": [
            {"id": "c1.r1", "snippet": {"textOriginal": "Same thing happened to me", "authorDisplayName": "@ali",
                                        "authorChannelId": {"value": "UCali"}, "likeCount": 1,
                                        "publishedAt": "2026-10-03T00:00:00Z"}},
            {"id": "c1.r2", "snippet": {"textOriginal": "Sorry to hear that!", "authorDisplayName": "@NonstopDan",
                                        "authorChannelId": {"value": "UCdan"},
                                        "publishedAt": "2026-10-03T01:00:00Z"}}]}}
    c, r1, r2 = youtube.thread_to_mentions(thread, v, "Emirates", "Emirates")
    assert c.kind == "comment" and not c.extra["is_creator"]
    assert r1.kind == "reply" and r1.id == "youtube_reply_c1.r1"
    assert r1.extra == {"parent_video_id": "youtube_video_v1", "parent_comment_id": "youtube_comment_c1",
                        "is_creator": False}
    assert r1.created_at == "2026-10-03T00:00:00+00:00" and r1.engagement == 1
    assert r2.extra["is_creator"] and r2.engagement == 0


def test_youtube_thread_without_replies():
    thread = {"snippet": {"topLevelComment": {"id": "c2", "snippet": {"textOriginal": "nice"}}}}
    assert len(youtube.thread_to_mentions(thread, _video_with_channel(), "Emirates", "Emirates")) == 1


def test_youtube_arabic_keywords_get_arabic_locale():
    loc = {"relevanceLanguage": "ar", "regionCode": "AE"}
    assert youtube.search_locale("تجربة طيران الإمارات", loc) == loc
    assert youtube.search_locale("Fly Emirates", loc) == {}
    assert youtube.search_locale("طيران الإمارات", None) == {}


def test_app_store_review_conversion():
    from smm.collectors import appstores
    entry = {"author": {"name": {"label": "Poor16"}}, "updated": {"label": "2026-11-21T10:48:48-07:00"},
             "im:rating": {"label": "1"}, "im:version": {"label": "18.3.1"}, "id": {"label": "148"},
             "title": {"label": "Old version vs new"}, "content": {"label": "Bring back the old app"},
             "im:voteSum": {"label": "3"}}
    m = appstores.apple_entry_to_mention(entry, "Emirates", "935307149", "ae")
    assert m.id == "app_store_148" and m.source == "app_store" and m.kind == "review"
    assert m.text == "Old version vs new\nBring back the old app" and m.channel == "App Store (AE)"
    assert m.created_at == "2026-11-21T17:48:48+00:00" and m.engagement == 3
    assert m.extra == {"rating": 1, "app_version": "18.3.1", "country": "ae"}
    assert appstores.apple_entry_to_mention({"title": {"label": "Emirates"}}, "E", "1", "ae") is None


def test_google_play_review_conversion_uses_utc():
    from datetime import datetime, timezone
    from smm.collectors import appstores
    local = datetime(2026, 12, 5, 12, 47, 6)            # naive local time, as the library returns it
    r = {"reviewId": "abc", "userName": "Stephan", "content": "App keeps crashing!", "score": 1,
         "thumbsUpCount": 2, "appVersion": "17.3.0", "at": local, "replyContent": "Sorry"}
    m = appstores.play_review_to_mention(r, "Emirates", "com.emirates.ek.android", "en", "ae")
    assert m.id == "google_play_abc" and m.channel == "Google Play (AE)" and m.engagement == 2
    assert m.created_at == local.astimezone(timezone.utc).replace(microsecond=0).isoformat()
    assert m.extra == {"rating": 1, "app_version": "17.3.0", "lang": "en", "country": "ae",
                       "developer_replied": True}
