"""low_content: comments with no opinion about the airline are flagged, not removed."""
import pytest

from smm.low_content import add_low_content, low_content_reason
from smm.preprocessing import normalize_text, tokenize


def reason(text, source_type="comment"):
    norm = normalize_text(text)
    return low_content_reason(norm, tokenize(norm), source_type)


@pytest.mark.parametrize("text,expected", [
    ("Wow amazing!!", "greeting_or_reaction"),
    ("ماشاء الله", "greeting_or_reaction"),
    ("God bless you", "greeting_or_reaction"),
    ("اللهم صل وسلم على نبينا محمد", "prayer"),
    ("Great video Sam, keep the vlogs coming", "about_the_video"),
    ("افضل صانع محتوى في الوطن العربي", "about_the_video"),
    ("Is this real?", "short_reaction"),
    ("the crew were so friendly and the seat was comfy", ""),     # opinion about the airline
    ("nice video but the food looked awful", ""),                 # an aspect word wins
    ("كم مدة الرحلة ؟", ""),                                       # question about the flight
    ("I love Emirates", ""),                                      # names the brand
    ("King of airways", ""),
])
def test_reasons(text, expected):
    assert reason(text) == expected


def test_reviews_and_news_are_never_flagged():
    assert reason("good", "review") == "" and reason("Wow", "news") == ""
    assert reason("good", "reply") == "greeting_or_reaction"
    assert reason("who is that", "reply") == "short_reaction"


def test_add_low_content_sets_both_columns():
    rows = [{"text_norm": "nice video", "tokens": "nice video", "source_type": "comment"},
            {"text_norm": "the lounge was great", "tokens": ["the", "lounge", "was", "great"], "source_type": "reply"}]
    add_low_content(rows)
    assert (rows[0]["low_content"], rows[0]["low_content_reason"]) == (True, "about_the_video")
    assert (rows[1]["low_content"], rows[1]["low_content_reason"]) == (False, "")
