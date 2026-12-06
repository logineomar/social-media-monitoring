from smm.preprocessing.normalize import normalize_arabic, normalize_english, normalize_text


def test_diacritics_removed():
    assert normalize_arabic("مُنْتَجٌ") == "منتج"


def test_tatweel_removed():
    assert normalize_arabic("جمـــيل") == "جميل"


def test_alef_forms_unified():
    assert normalize_arabic("أحمد إسلام آمن ٱلله") == "احمد اسلام امن الله"


def test_alef_maqsura_and_ta_marbuta():
    assert normalize_arabic("مستشفى") == "مستشفي"
    assert normalize_arabic("شركة") == "شركه"


def test_arabic_elongation_reduced():
    assert normalize_arabic("رااااائع") == "رائع"


def test_arabic_digits_converted():
    assert normalize_arabic("٢٠٢٦") == "2026"


def test_same_word_different_spellings_match():
    assert normalize_arabic("أُحِبُّ المراعى") == normalize_arabic("احب المراعي")


def test_english_lowercase_and_elongation():
    assert normalize_english("Soooo GOOOD") == "soo good"
    assert normalize_english("Don’t") == "don't"


def test_normalize_text_handles_mixed_language():
    assert normalize_text("Almarai حليــب Gooood") == "almarai حليب good"


def test_english_untouched_by_arabic_normalizer():
    assert normalize_arabic("Hello World") == "Hello World"
