"""Flag YouTube comments and replies that carry little or no opinion about the airline.

Under the relevance definition (docs/relevance_labelling_guide.md), "nice video bro" under an
Emirates flight review IS relevant: it is audience engagement with content about the airline. It
says nothing about the airline, though, so topic and sentiment analysis (MT, MI) should usually
leave it out. `low_content` marks these rows; nothing is removed.

A comment or reply is low_content when it names no airline aspect and no brand (ASPECT_WORDS) and:
    greeting_or_reaction  every remaining word is a greeting, thanks, praise or reaction word
                          ("wow amazing", "thanks", "ماشاء الله", "first")
    prayer                it starts with a prayer formula ("اللهم ...", "الله يبارك ...")
    about_the_video       it talks about the video / channel / YouTuber ("great video", "love your
                          vlogs", "فيديو رائع", "صانع محتوى")
    short_reaction        it has 3 words or fewer ("is this real?", "who is that")
Emoji-only texts never reach mentions.csv: they are empty after cleaning and removed earlier.
Reviews and news are never flagged (a short review such as "ليس جيدا" still carries an opinion).
Word lists are matched after the project's normalisation (lower case, Arabic ة->ه, ى->ي, أ->ا).
"""
from __future__ import annotations

from smm.preprocessing import normalize_text, tokenize


def _norm_set(words: str) -> frozenset:
    return frozenset(t for w in words.split() for t in tokenize(normalize_text(w)))


ASPECT_WORDS = _norm_set("""
flight flights fly flying flew flown airline airlines plane planes aircraft airbus boeing a380 a350 777
787 seat seats crew cabin class business economy premium lounge food meal meals drink service staff app
booking book booked check baggage luggage bag delay delayed cancelled canceled ticket tickets price
prices fare refund pilot pilots captain attendant attendants hostess stewardess takeoff landing airport
route upgrade miles points skywards privilege guest suite suites qsuite bed wifi entertainment ice
alcohol wine champagne drinks airways bags screen screens emirates qatar etihad
طيران الطيران رحله الرحله رحلات طياره الطياره طائره الطائره مقعد المقعد مقاعد طاقم مضيف مضيفه
مضيفات خدمه الخدمه درجه الدرجه بزنس اكل الاكل وجبه وجبات صاله تطبيق التطبيق حجز تذكره تذاكر
شنطه حقيبه تاخير سعر اسعار الاسعار مطار المطار كابتن طيار الامارات الاماراتي القطريه القطري قطر
الاتحاد كحول شمبانيا مشروبات شاشه الشاشه
""")
REACTION_WORDS = _norm_set("""
hi hello hey first wow nice cool great good amazing awesome beautiful lovely love loved like
thanks thank thx tq you u your bro brother sir guys ok okay lol omg haha yes yeah no wonderful
perfect best super excellent fantastic gorgeous cute congrats congratulations welcome greetings
from hii pls please god bless masha mashallah allah inshallah ameen amen
مرحبا السلام عليكم سلام شكرا شكراً تسلم حلو حلوه روعه رائع رائعه جميل جميله واو ماشاء
ماشاءالله الله سبحان اللهم امين يارب تبارك يعطيك العافيه حبيبي يا اخوي اخي احسنت مبدع
ابداع اول تحيه تحياتي الف مبروك
""")
VIDEO_WORDS = _norm_set("""
video videos vid vids vlog vlogs vlogger channel content creator subscribe subscribed subscriber
subscribers youtube youtuber editing edit camera song music upload uploads episode podcast
فيديو الفيديو فديو الفديو فيديوهات مقطع المقطع مقاطع قناه القناه محتوي المحتوي صانع اشتراك
يوتيوب مونتاج الاغنيه
""")
PRAYER_STARTS = tuple(normalize_text(p) for p in ("اللهم", "الله يبارك", "الله يحفظ", "الله يوفق",
                                                  "الله يرحم", "ربي يحفظ", "بارك الله", "اللهم صل"))
SOURCE_TYPES = ("comment", "reply")


def low_content_reason(text_norm: str, tokens: list[str], source_type: str) -> str:
    """'' if the row has content, else the reason (see the module docstring)."""
    if source_type not in SOURCE_TYPES:
        return ""
    words = [t for t in tokens if any(c.isalpha() for c in t)]
    if any(t in ASPECT_WORDS for t in words):
        return ""
    if words and all(t in REACTION_WORDS for t in words):
        return "greeting_or_reaction"
    if (text_norm or "").strip().startswith(PRAYER_STARTS):
        return "prayer"
    if any(t in VIDEO_WORDS for t in words):
        return "about_the_video"
    if len(words) <= 3:
        return "short_reaction"
    return ""


def add_low_content(records: list[dict]) -> None:
    """Adds low_content (bool) and low_content_reason (str) to every record, in place."""
    for r in records:
        tokens = r.get("tokens") or []
        if isinstance(tokens, str):
            tokens = tokens.split()
        reason = low_content_reason(r.get("text_norm", ""), tokens, r.get("source_type", ""))
        r["low_content"], r["low_content_reason"] = bool(reason), reason
