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
