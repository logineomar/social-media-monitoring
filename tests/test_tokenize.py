from smm.preprocessing.tokenize import remove_stopwords, tokenize


def test_english_tokens_drop_punctuation():
    assert tokenize("great milk, isn't it?!") == ["great", "milk", "isn't", "it"]


def test_arabic_tokens():
    assert tokenize("منتجات المراعي، ممتازة!") == ["منتجات", "المراعي", "ممتازة"]


def test_mixed_and_numbers():
    assert tokenize("almarai حليب 2.5 riyal") == ["almarai", "حليب", "2.5", "riyal"]


def test_empty_and_non_string():
    assert tokenize("") == []
    assert tokenize(None) == []


def test_remove_stopwords_english_and_arabic():
    toks = ["the", "milk", "is", "fresh", "في", "المراعي", "و", "ممتاز", "2026", "a"]
    assert remove_stopwords(toks) == ["milk", "fresh", "المراعي", "ممتاز"]


def test_extra_stopwords():
    assert remove_stopwords(["almarai", "milk"], extra={"almarai"}) == ["milk"]
