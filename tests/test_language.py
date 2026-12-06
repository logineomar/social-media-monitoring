import pytest

from smm.preprocessing.language import detect_language


@pytest.mark.parametrize("text, expected", [
    ("منتجات المراعي ممتازة وأسعارها مناسبة", "ar"),
    ("حلو", "ar"),
    ("The new yogurt from this brand tastes amazing and the price is fair", "en"),
    ("love it", "en"),
    ("Le service client est vraiment excellent et rapide", "fr"),
    ("this milk is good حليب المراعي", "mixed"),
    ("این محصول خیلی خوب است", "fa"),
    ("", "unknown"),
    ("12345 !!!", "unknown"),
    (None, "unknown"),
])
def test_detect_language(text, expected):
    assert detect_language(text) == expected


def test_detection_is_deterministic():
    text = "The delivery was late but the product quality is good"
    assert len({detect_language(text) for _ in range(5)}) == 1


@pytest.mark.parametrize("headline", [
    # Real headlines that langdetect misclassified (as de, fr, et, lt, it) during development.
    "Q Interline Gets Order From Almarai In Middle East",
    "Almarai Q2 revenue climbs 11% despite cost pressures",
    "Saudi Savola Weighs $5.4 Billion Almarai Stake Sale",
    "Almarai Q2 2026: Analyst views, TPs",
    "Saudi dairy company Almarai migrates to Google Cloud",
    "Almarai Q3 Profit SAR 617.789 Million",
])
def test_short_english_headlines_detected_as_english(headline):
    assert detect_language(headline) == "en"


@pytest.mark.parametrize("text, expected", [
    ("El servicio al cliente es muy bueno y rápido", "es"),
    ("Der Kundenservice ist wirklich ausgezeichnet und schnell", "de"),
])
def test_other_short_languages(text, expected):
    assert detect_language(text) == expected


def test_long_english_text_uses_langdetect():
    text = ("I have been buying their milk and juice for years and honestly the quality "
            "has stayed consistent even though the prices went up last month")
    assert detect_language(text) == "en"
