"""Step 1 - cleaning: remove noise that carries no meaning for NLP.

Punctuation and letter case are KEPT here on purpose: the sentiment model
(transformers) uses them ("GREAT!!!" vs "great"). They are removed later,
only for tokens.
"""
from __future__ import annotations

import html
import re
import unicodedata

URL_RE = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
# @username, including YouTube handles with "." or "-" (@Crochet-h1), doubled "@@name" and
# handles glued to a word ("great@name"). Emails are removed before this. The handle must end
# with a letter/digit, so the full stop in "thanks @john." stays.
USER_MENTION_RE = re.compile(r"@+\w(?:[\w.\-]*\w)?")
REDDIT_USER_RE = re.compile(r"(?<!\w)/?u/\w+")
MD_LINK_RE = re.compile(r"\[([^\]]*)\]\([^)]*\)")           # [text](url) -> text
HTML_TAG_RE = re.compile(r"<[^>]+>")
HASHTAG_RE = re.compile(r"#(\w+)")
EMOJI_RE = re.compile(
    "["
    "\U0001F000-\U0001FAFF"   # emoticons, symbols, pictographs, flags, skin tones
    "\U00002600-\U000027BF"   # misc symbols, dingbats
    "\U00002300-\U000023FF"   # technical (watch, hourglass...)
    "\U00002B00-\U00002BFF"   # arrows, stars
    "\U0000FE00-\U0000FE0F"   # variation selectors
    "\U000E0000-\U000E007F"   # tag characters (subdivision flags)
    "‍⃣"            # zero-width joiner, keycap
    "]+"
)
# Invisible formatting characters (zero-width, bidi marks) that break matching.
INVISIBLE_RE = re.compile("[​-‏‪-‮⁦-⁩﻿­]")
WHITESPACE_RE = re.compile(r"\s+")


def remove_urls(text: str) -> str:
    return URL_RE.sub(" ", text)


def remove_emojis(text: str) -> str:
    return EMOJI_RE.sub(" ", text)


def remove_html(text: str) -> str:
    return HTML_TAG_RE.sub(" ", html.unescape(text))


def remove_user_mentions(text: str) -> str:
    return REDDIT_USER_RE.sub(" ", USER_MENTION_RE.sub(" ", text))


def hashtags_to_words(text: str) -> str:
    """#AlmaraiMilk -> AlmaraiMilk, #حليب_المراعي -> حليب المراعي"""
    return HASHTAG_RE.sub(lambda m: m.group(1).replace("_", " "), text)


def normalize_whitespace(text: str) -> str:
    return WHITESPACE_RE.sub(" ", text).strip()


def clean_text(text, remove_emoji: bool = True) -> str:
    if not isinstance(text, str):
        return ""
    text = remove_html(text)
    text = unicodedata.normalize("NFKC", text)   # unify Arabic presentation forms, full-width chars
    text = MD_LINK_RE.sub(r"\1", text)
    text = remove_urls(text)
    text = EMAIL_RE.sub(" ", text)
    text = remove_user_mentions(text)
    text = hashtags_to_words(text)
    if remove_emoji:
        text = remove_emojis(text)
    text = INVISIBLE_RE.sub("", text)
    text = text.replace("&#x200B;", " ")
    return normalize_whitespace(text)
