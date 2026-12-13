"""Task 5: GRU relevance classifier (tiny synthetic data, 2 epochs: runs in seconds)."""
import numpy as np
import pandas as pd

from smm.models import gru_relevance as g


def rows(n, label, brand, text, split, source="youtube", origin="x", lang="en"):
    return pd.DataFrame({"id": [f"{origin}{split}{brand}{label}{i}" for i in range(n)], "brand": brand,
                         "source": source, "source_type": "comment", "lang": lang, "split": split,
                         "split_group": [f"grp{origin}{split}{i}" for i in range(n)],
                         "text_clean": [f"{text} {i % 5}" for i in range(n)], "label": label, "origin": origin})


def toy():
    parts = []
    for split, n in (("train", 60), ("val", 12), ("test", 12)):
        parts += [rows(n, 1, "Emirates", "emirates crew were lovely on the flight", split),
                  rows(n, 0, "Emirates", "arsenal won at the emirates stadium tonight", split),
                  rows(n, 1, "Etihad", "etihad business class seat was great", split),
                  rows(n, 0, "Etihad", "manchester city match at the etihad", split)]
    return pd.concat(parts, ignore_index=True)


def test_brand_marker_comes_first():
    assert g.input_tokens("Great crew", "Qatar Airways") == ["<brand_qatar_airways>", "great", "crew"]


def test_build_relevance_data_keeps_own_text_only_and_drops_gold_groups_from_val():
    base = {"source": "youtube", "source_type": "comment", "lang": "en", "text_clean": "some text"}
    mentions = pd.DataFrame([
        {**base, "id": "own", "brand": "Emirates", "split": "train", "split_group": "v1", "relevance_basis": "own_text",
         "text_in_earlier_split": "False"},
        {**base, "id": "inherited", "brand": "Emirates", "split": "train", "split_group": "v1",
         "relevance_basis": "parent_video", "text_in_earlier_split": "False"},
        {**base, "id": "gold_group_row", "brand": "Emirates", "split": "val", "split_group": "v9",
         "relevance_basis": "own_text", "text_in_earlier_split": "False"},
        {**base, "id": "copy", "brand": "Emirates", "split": "test", "split_group": "v5",
         "relevance_basis": "own_text", "text_in_earlier_split": "True"}])
    rejected = pd.DataFrame([{**base, "id": "rej", "brand": "Etihad", "split": "val", "split_group": "v2",
                              "text_in_earlier_split": "False"}])
    hard = pd.DataFrame([{**base, "id": "hn", "brand": "Etihad", "split": "test", "split_group": "n1", "is_relevant": 1}])
    df = g.build_relevance_data(mentions, rejected, hard, gold_key=pd.DataFrame({"split_group": ["v9"]}))
    assert df.set_index("id")["label"].to_dict() == {"own": 1, "rej": 0, "hn": 1}


def test_training_learns_toy_task_and_is_reproducible(tmp_path):
    df = toy()
    cfg = {**g.CONFIG, "max_epochs": 2, "patience": 1}
    model, meta, history = g.train(df, cfg, log=lambda *_: None)
    test = df[df["split"] == "test"]
    pred = g.predict(model, meta, test["text_clean"].tolist(), test["brand"].tolist())
    assert pred.shape == (len(test),) and set(pred) <= {0, 1}
    assert (pred == test["label"].to_numpy()).mean() > 0.9
    _, _, again = g.train(df, cfg, log=lambda *_: None)
    assert [h["train_loss"] for h in history] == [h["train_loss"] for h in again]   # fixed seeds
    g.save_model(model, meta, tmp_path / "m")
    loaded, meta2 = g.load_model(tmp_path / "m")
    assert np.array_equal(g.predict(loaded, meta2, test["text_clean"].tolist(), test["brand"].tolist()), pred)


def test_baselines():
    train = pd.DataFrame({"brand": ["E", "E", "E"], "source": ["news", "news", "yt"], "lang": "en", "label": [0, 0, 1]})
    test = pd.DataFrame({"brand": ["E", "E", "X"], "source": ["news", "yt", "yt"], "lang": "en"})
    assert g.context_baseline(train, test).tolist() == [0, 1, 0]          # unseen group -> overall majority
    kw = g.keyword_baseline(pd.DataFrame({"brand": ["E", "E"], "text_clean": ["Emirates Stadium", "nice seat"]}),
                            {"E": ["emirates"]})
    assert kw.tolist() == [1, 0]
