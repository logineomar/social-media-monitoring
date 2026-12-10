"""Task 3: vocabulary, encoding, padding and the DataLoader helper."""
import json

import numpy as np
import pandas as pd
import pytest

from smm.datasets import (PAD_ID, UNK_ID, build_dataset, build_vocab, choose_max_len, encode,
                          encode_many, load_split, load_vocab, make_loader, model_tokens, unk_rate)


def test_model_tokens_match_the_pipeline_and_keep_negations():
    assert model_tokens("The crew was NOT friendly!") == ["the", "crew", "was", "not", "friendly"]
    assert model_tokens("") == [] and model_tokens(None) == []


def test_vocab_min_freq_order_and_specials():
    itos = build_vocab([["good", "crew"], ["good", "food"], ["bad", "food", "good"]], min_freq=2)
    assert itos == ["<pad>", "<unk>", "good", "food"]       # by frequency, "crew"/"bad" too rare
    assert build_vocab([["b", "a"], ["a", "b"]], min_freq=1) == ["<pad>", "<unk>", "a", "b"]  # ties: a-z
    assert len(build_vocab([["a", "b", "c"]] * 2, min_freq=1, max_size=3)) == 3


def test_encode_pads_truncates_and_marks_unknown():
    stoi = {"<pad>": 0, "<unk>": 1, "good": 2, "crew": 3}
    assert encode(["good", "crew", "zzz"], stoi, 5) == ([2, 3, UNK_ID, PAD_ID, PAD_ID], 3)
    assert encode(["good", "crew", "good"], stoi, 2) == ([2, 3], 2)          # keeps the first tokens
    assert encode([], stoi, 3) == ([0, 0, 0], 1)                              # never length 0


def test_choose_max_len_is_the_percentile():
    assert choose_max_len(list(range(1, 101)), 95) == 96
    assert choose_max_len([1, 2, 3], 95, minimum=8) == 8


def test_unk_rate_ignores_padding():
    x, lengths = encode_many([["a", "zz"], ["a"]], ["<pad>", "<unk>", "a"], 4)
    assert unk_rate(x, lengths) == pytest.approx(1 / 3)


@pytest.fixture
def folder(tmp_path):
    df = pd.DataFrame({
        "id": [f"r{i}" for i in range(12)],
        "split": ["train"] * 8 + ["val"] * 2 + ["test"] * 2,
        "text_clean": ["great crew great food", "bad seat", "great seat", "bad food bad crew"] * 2
                      + ["great crew", "secret words", "great food", "unseen test words"],
        "text_sentiment": ["x"] * 12,
        "label": ["positive", "negative", "positive", "negative"] * 2 + ["positive", "neutral"] * 2,
        "label_binary": [1, 0, 1, 0] * 2 + [1, 0] * 2, "brand": "Emirates"})
    info = build_dataset(df, tmp_path / "ds", {"label": ("label", ["negative", "neutral", "positive"]),
                                               "label_binary": ("label_binary", None)}, keep_columns=("brand",))
    return tmp_path / "ds", info


def test_build_dataset_uses_train_only_for_vocab(folder):
    path, info = folder
    itos = load_vocab(path / "vocab.json")
    assert "secret" not in itos and "unseen" not in itos           # only in val / test
    assert set(info["splits"]) == {"train", "val", "test"} and info["splits"]["train"]["rows"] == 8
    assert json.loads((path / "info.json").read_text())["vocab_size"] == len(itos)


def test_load_split_and_labels(folder):
    path, info = folder
    test = load_split(path, "test")
    assert test["x"].shape == (2, info["max_len"]) and test["x"].dtype == np.int32
    assert test["ids"].tolist() == ["r10", "r11"]
    assert test["label"].tolist() == [2, 1] and test["label_binary"].tolist() == [1, 0]
    text = pd.read_csv(path / "text.csv", encoding="utf-8-sig")
    assert list(text.columns) == ["id", "split", "brand", "text_sentiment", "text_clean", "label", "label_binary"]


def test_loader_batches_and_reproducible_shuffle(folder):
    path, _ = folder
    train = load_split(path, "train")
    x, lengths, y = next(iter(make_loader(train, label="label", batch_size=4)))
    assert x.shape[0] == 4 and lengths.shape == (4,) and y.shape == (4,)
    order = lambda: [b[2].tolist() for b in make_loader(train, "label", 3, shuffle=True, seed=1)]  # noqa: E731
    first = [b[0].tolist() for b in make_loader(train, "label", 3, shuffle=True, seed=1)]
    again = [b[0].tolist() for b in make_loader(train, "label", 3, shuffle=True, seed=1)]
    assert first == again and order() == order()
