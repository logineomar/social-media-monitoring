"""The relevance keywords in config.json go through the same Arabic/English normalisation as
the text, so spelling variants match (hamza, taa marbuta, letter case)."""
import pytest

from smm.config import brand_configs, load_config
from smm.preprocessing import clean_text, normalize_text
from smm.preprocessing.pipeline import is_relevant

RULES = {b["brand"]: b["relevance"] for b in brand_configs(load_config())}


def keeps(brand: str, raw_text: str) -> bool:
    r = RULES[brand]
    return is_relevant(normalize_text(clean_text(raw_text)), r.get("must_contain_any"),
                       r.get("exclude_if_contains"), r.get("ignore_phrases"))


@pytest.mark.parametrize("brand,text", [
    ("Emirates", "تجربتي في الطيران الاماراتي"),          # keyword has إ, text has ا (no hamza)
    ("Emirates", "تجربتي في الطيران الإماراتي"),          # same with hamza
    ("Emirates", "اخر مرة اطلع على طيران الاماراتيه"),     # keyword has ة, text has ه
    ("Emirates", "#FlyEmirates to Dubai"),                # hashtag + capitals
    ("Qatar Airways", "طيران قطر يعلن عن رحلات جديدة"),
    ("Qatar Airways", "سافرت على القطريه"),                # ة written as ه
    ("Qatar Airways", "ابحث عن عروض للخطوط الجويه القطريه"),  # "للخطوط" glued, ة -> ه
    ("Qatar Airways", "QATAR BUSINESS CLASS review"),
    ("Etihad", "لا يعكس سمعة خطوط الاتحاد"),
    ("Etihad", "طائره الاتحاد كانت نظيفة"),
])
def test_new_keywords_match_spelling_variants(brand, text):
    assert keeps(brand, text)


@pytest.mark.parametrize("text", [
    "Visit the United Arab Emirates this winter",
    "UNITED ARAB EMIRATES national day",
    "Shopping at Mall of the Emirates",
    "قطاع الطيران الاماراتي يواصل توسعه",                  # ignore phrase without hamza
])
def test_ignore_phrases_are_normalised_too(text):
    assert not keeps("Emirates", text)


def test_ignore_phrase_does_not_hide_a_real_mention():
    assert keeps("Emirates", "Emirates adds flights from the United Arab Emirates to Lisbon")


@pytest.mark.parametrize("brand,phrase", [("Emirates", "مع الإماراتية"), ("Emirates", "على الإماراتية"),
                                          ("Etihad", "رحلات الاتحاد")])
def test_dropped_risky_phrases_are_not_in_config(brand, phrase):
    assert phrase not in RULES[brand]["must_contain_any"]


@pytest.mark.parametrize("text", [
    "التجربة كاملة لدرجة رجال الاعمال. الامارتية. البزنس كلاس",      # common misspelling, no ي
    "الدرجة الأولى حق الإمارتية احسن من القطرية",
    "أكاديمية الإمارات لتدريب الطيارين: من الحلم إلى قمرة القيادة",  # owned by the airline
    "Graduation day at the Emirates Flight Training Academy",
])
def test_added_emirates_phrases(text):
    assert keeps("Emirates", text)


def test_added_phrases_are_emirates_only():
    assert not keeps("Etihad", "الدرجة الأولى حق الإمارتية")
    assert not keeps("Qatar Airways", "أكاديمية الإمارات لتدريب الطيارين")
