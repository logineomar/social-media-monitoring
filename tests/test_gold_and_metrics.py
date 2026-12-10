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


def _frame(n, split="test", brand="Emirates", origin="k"):
    return pd.DataFrame({"id": [f"{origin}{brand}{split}{i}" for i in range(n)], "brand": brand,
                         "source": ["youtube", "news_rss"] * (n // 2), "source_type": ["comment", "news"] * (n // 2),
                         "lang": "en", "split": split, "title": "Video title", "text_raw": "raw text",
                         "text_clean": "clean text", "relevance_basis": "own_text",
                         "split_group": [f"{origin}{brand}{split}g{i % 4}" for i in range(n)]})


def test_gold_sample_two_annotators_blind_from_val_and_test():
    kept = pd.concat([_frame(40), _frame(40, split="val"), _frame(40, split="train")])
    rejected = pd.concat([_frame(20, brand="Etihad", origin="r"), _frame(20, split="train", brand="Etihad", origin="r")])
    hard = _frame(20, split="val", brand="Etihad", origin="h")
    a, b, key = make_gold_sample(kept, rejected, hard, n_kept=12, n_rejected=6, n_hard=4, n_overlap=8, seed=1)
    assert list(a.columns) == LABEL_COLUMNS and list(key.columns) == KEY_COLUMNS
    assert "rule_keep" not in a.columns and "origin" not in a.columns            # blind
    assert len(a) == 22 and key["origin"].value_counts().to_dict() == {"kept": 12, "rejected": 6, "hard_negative": 4}
    assert set(key["split"]) <= {"val", "test"}
    assert set(a["annotator"]) == {"A"} and set(b["annotator"]) == {"B"}
    assert len(b) == 8 and set(b["gold_id"]) <= set(a["gold_id"]) and key["overlap"].sum() == 8
    assert set(key.loc[key["overlap"], "origin"]) == {"kept", "rejected", "hard_negative"}
    assert b["gold_id"].tolist() != a[a["gold_id"].isin(b["gold_id"])]["gold_id"].tolist()   # other order
    assert (a["is_relevant"] == "").all()
    assert a.loc[a["source_type"] == "news", "context_title"].eq("").all()
    again = make_gold_sample(kept.sample(frac=1, random_state=3), rejected, hard, 12, 6, 4, 8, seed=1)
    assert again[2]["id"].tolist() == key["id"].tolist()                       # order-independent


def test_cap_limits_rows_per_video():
    big = _frame(40, origin="k")
    big["split_group"] = "one_video"
    rows = make_gold_sample(big, _frame(10, origin="r"), None, n_kept=30, n_rejected=2, n_hard=0,
                            n_overlap=4, seed=1, max_per_group_kept=5)[2]
    assert (rows["origin"] == "kept").sum() == 5


def test_cohens_kappa_by_hand():
    from smm.metrics import cohens_kappa
    # A: 1 1 1 1 0 0 0 0 0 0 ; B agrees on 8 of 10
    a = [1, 1, 1, 1, 0, 0, 0, 0, 0, 0]
    b = [1, 1, 1, 0, 0, 0, 0, 0, 0, 1]
    k = cohens_kappa(a, b)
    # p_o = 0.8 ; p_e = 0.4*0.4 + 0.6*0.6 = 0.52 ; kappa = 0.28 / 0.48
    assert k["observed_agreement"] == 0.8 and k["chance_agreement"] == 0.52
    assert k["kappa"] == round(0.28 / 0.48, 4)
    assert cohens_kappa([1, 0], [1, 0])["kappa"] == 1.0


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
