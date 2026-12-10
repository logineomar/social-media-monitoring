"""Task 6: gold sampling, blind labelling file, metrics written by hand."""
import pandas as pd
import pytest

from smm.gold import KEY_COLUMNS, LABEL_COLUMNS, allocate, make_gold_sample, read_labels
from smm.metrics import accuracy, binary_metrics, confusion


def test_confusion_and_metrics_by_hand():
    y_true = [1, 1, 1, 0, 0, 1]
    y_pred = [1, 0, 1, 1, 0, 1]
    assert confusion(y_true, y_pred) == {"tp": 3, "fp": 1, "fn": 1, "tn": 1}
    m = binary_metrics(y_true, y_pred)
    assert m["precision"] == 0.75 and m["recall"] == 0.75 and m["f1"] == 0.75
    assert m["accuracy"] == round(4 / 6, 4) and m["recall_neg"] == 0.5
    assert binary_metrics([0, 0], [0, 0])["precision"] == 0.0           # no division by zero
    assert accuracy(["a", "b"], ["a", "c"]) == 0.5


def test_allocate_is_proportional_with_a_minimum_and_exact_total():
    sizes = pd.Series({"big": 900, "mid": 90, "tiny": 1})
    k = allocate(sizes, 100, min_per_stratum=2)
    assert k.sum() == 100 and k["tiny"] == 1 and k["mid"] >= 2 and k["big"] > k["mid"]
    assert allocate(pd.Series({"a": 3, "b": 2}), 50).tolist() == [3, 2]   # cannot take more than exists


def _frame(n, split="test", brand="Emirates"):
    return pd.DataFrame({"id": [f"{brand}{split}{i}" for i in range(n)], "brand": brand,
                         "source": ["youtube", "news_rss"] * (n // 2), "source_type": ["comment", "news"] * (n // 2),
                         "lang": "en", "split": split, "title": "Video title", "text_raw": "raw text",
                         "text_clean": "clean text", "relevance_basis": "own_text"})


def test_gold_sample_is_blind_from_one_split_and_reproducible():
    kept = pd.concat([_frame(40), _frame(40, split="train")])
    rejected = pd.concat([_frame(20, brand="Etihad"), _frame(20, split="train", brand="Etihad")])
    to_label, key = make_gold_sample(kept, rejected, n_kept=10, n_rejected=6, seed=1)
    assert list(to_label.columns) == LABEL_COLUMNS and list(key.columns) == KEY_COLUMNS
    assert "rule_keep" not in to_label.columns                       # blind
    assert len(to_label) == 16 and key["rule_keep"].sum() == 10
    assert set(key["split"]) == {"test"}
    assert (to_label["is_relevant"] == "").all()
    assert to_label.loc[to_label["source_type"] == "news", "context_title"].eq("").all()
    again, _ = make_gold_sample(kept.sample(frac=1, random_state=3), rejected, 10, 6, seed=1)
    assert again["gold_id"].tolist() == to_label["gold_id"].tolist()
    assert key.set_index("gold_id")["id"].to_dict() == \
        make_gold_sample(kept.sample(frac=1, random_state=3), rejected, 10, 6, seed=1)[1].set_index("gold_id")["id"].to_dict()


def test_read_labels_keeps_only_0_and_1():
    label_file = pd.DataFrame({"gold_id": ["g1", "g2", "g3", "g4"], "is_relevant": ["1", " 0", "", "maybe"]})
    key = pd.DataFrame({"gold_id": ["g1", "g2", "g3", "g4"], "rule_keep": [1, 1, 0, 0]})
    out = read_labels(label_file, key)
    assert out.set_index("gold_id")["is_relevant"].to_dict() == {"g1": 1, "g2": 0}


def test_pipeline_marks_relevance_basis_and_collects_rejected():
    from smm.preprocessing import preprocess_records

    def rec(id_, text, kind="comment", parent=None):
        return {"id": id_, "source": "youtube", "kind": kind, "brand": "Emirates", "keyword": "k",
                "text": text, "created_at": "2026-12-01T00:00:00+00:00",
                "extra": {"parent_video_id": parent} if parent else {}}
    raw = [rec("youtube_video_A", "Emirates A380 business class review", kind="video"),
           rec("youtube_video_B", "Business class seat review video", kind="video"),
           rec("c1", "Emirates crew were lovely", parent="youtube_video_B"),
           rec("c2", "best seat ever honestly", parent="youtube_video_A"),
           rec("c3", "best food ever honestly", parent="youtube_video_B"),
           rec("c4", "Emirates Stadium is loud tonight", parent="youtube_video_A")]
    rejected = []
    out, _ = preprocess_records(raw, relevance={"must_contain_any": ["emirates"],
                                                "exclude_if_contains": ["emirates stadium"]}, rejected=rejected)
    assert {r["id"]: r["relevance_basis"] for r in out} == {"youtube_video_A": "own_text", "c1": "own_text",
                                                            "c2": "parent_video"}
    assert {r["id"]: r["matched_exclusion"] for r in rejected} == {"youtube_video_B": False, "c3": False, "c4": True}
