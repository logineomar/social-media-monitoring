import pytest

from smm.preprocessing.cleaning import (clean_text, hashtags_to_words, remove_emojis,
                                        remove_html, remove_urls, remove_user_mentions)


@pytest.mark.parametrize("text", [
    "see https://example.com/a?b=1 now",
    "see http://example.com now",
    "see www.example.com now",
])
def test_remove_urls(text):
    assert clean_text(text) == "see now"


def test_remove_urls_keeps_other_words():
    assert remove_urls("great milk https://t.co/xyz").strip() == "great milk"


@pytest.mark.parametrize("text", [
    "I love it 😍😍", "I love it 👍🏽", "I love it 🇸🇦", "I love it 👨‍👩‍👧", "I love it ❤️", "I love it ⭐",
])
def test_remove_emojis(text):
    assert clean_text(text) == "I love it"


def test_emojis_can_be_kept():
    assert "😍" in clean_text("love 😍", remove_emoji=False)


def test_remove_html_and_entities():
    assert clean_text("<p>Fresh &amp; tasty</p><br/>") == "Fresh & tasty"
    assert remove_html("a<b>bold</b>").split() == ["a", "bold"]


def test_markdown_link_keeps_text():
    assert clean_text("read [the review](https://x.com/r) today") == "read the review today"


def test_user_mentions_and_emails_removed():
    assert clean_text("@john thanks u/mike, mail me at a.b@test.com") == "thanks , mail me at"
    assert remove_user_mentions("hi @user").strip() == "hi"


def test_hashtags_become_words():
    assert hashtags_to_words("#AlmaraiMilk") == "AlmaraiMilk"
    assert clean_text("#حليب_المراعي لذيذ") == "حليب المراعي لذيذ"


def test_arabic_text_preserved():
    assert clean_text("منتجات المراعي ممتازة 😍 https://t.co/x") == "منتجات المراعي ممتازة"


def test_invisible_characters_removed():
    assert clean_text("hel​lo‏ world") == "hello world"


def test_whitespace_collapsed():
    assert clean_text("  a \n\n b\t c  ") == "a b c"


@pytest.mark.parametrize("value", [None, 123, float("nan"), ""])
def test_non_string_or_empty_returns_empty(value):
    assert clean_text(value) == ""


def test_only_noise_becomes_empty():
    assert clean_text("😂😂 https://t.co/a @someone") == ""


def test_case_and_punctuation_kept_for_sentiment():
    assert clean_text("BEST milk ever!!!") == "BEST milk ever!!!"


def test_remove_emojis_function_directly():
    assert remove_emojis("ok🔥").strip() == "ok"
