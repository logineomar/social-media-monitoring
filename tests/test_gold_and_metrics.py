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


# ---- LLM labels checked by a human ---------------------------------------------------------

from smm.gold import HUMAN_CHECK_COLUMNS, llm_human_agreement, make_human_check, reference_labels  # noqa: E402


def llm_file(n=10):
    return pd.DataFrame({"gold_id": [f"g{i:04d}" for i in range(1, n + 1)], "annotator": "LLM",
                         "brand": "Emirates", "source_type": "comment", "lang": "en", "context_title": "",
                         "text": [f"text {i}" for i in range(n)],
                         "is_relevant": ["1", "0"] * (n // 2 - 1) + ["", "1"], "notes": ""})


def test_human_check_sample_is_fixed_blank_and_skips_unlabelled_rows():
    llm = llm_file(20)
    a, b = make_human_check(llm, n=5, seed=42), make_human_check(llm, n=5, seed=42)
    assert a.equals(b) and list(a.columns) == HUMAN_CHECK_COLUMNS and len(a) == 5
    assert set(a["llm_is_relevant"]) <= {"0", "1"}                       # the blank row is never sampled
    assert (a["human_agrees"] == "").all() and a["gold_id"].is_monotonic_increasing
    assert not make_human_check(llm, n=5, seed=1).equals(a)


def test_reference_uses_llm_labels_and_human_corrections():
    llm = llm_file(6)                       # labels: 1 0 1 0 '' 1
    check = pd.DataFrame({"gold_id": ["g0001", "g0002", "g0003", "g0005"],
                          "llm_is_relevant": ["1", "0", "1", ""],
                          "human_agrees": ["1", "0", "", "1"], "notes": ["", "about the stadium", "", ""]})
    ref = reference_labels(llm, check).set_index("gold_id")
    assert "g0005" not in ref.index                                     # LLM blank: no label
    assert ref.loc["g0001", "is_relevant"] == 1 and ref.loc["g0001", "label_source"] == "llm_confirmed_by_human"
    assert ref.loc["g0002", "is_relevant"] == 1 and ref.loc["g0002", "label_source"] == "human_correction"
    assert ref.loc["g0003", "label_source"] == "llm"                    # human unsure: LLM label stays
    assert ref.loc["g0004", "is_relevant"] == 0
    assert reference_labels(llm)["label_source"].eq("llm").all()


def test_llm_human_agreement_counts_and_kappa():
    check = pd.DataFrame({"gold_id": ["a", "b", "c", "d", "e"], "llm_is_relevant": ["1", "1", "0", "0", "1"],
                          "human_agrees": ["1", "0", "1", "1", ""], "notes": ""})
    r = llm_human_agreement(check)
    assert (r["checked"], r["agree"], r["disagree"], r["unsure_or_blank"]) == (4, 3, 1, 1)
    assert r["agreement_rate"] == 0.75
    # LLM 1 1 0 0 vs human 1 0 0 0: p_o = 0.75, p_e = 0.5*0.25 + 0.5*0.75 = 0.5, kappa = 0.5
    assert r["cohens_kappa_llm_vs_human"]["kappa"] == 0.5
    assert r["disagreements"] == [{"gold_id": "b", "llm": 1, "human": 0, "notes": ""}]


def test_eval_side_by_side_subsets():
    import importlib.util
    from pathlib import Path
    path = Path(__file__).resolve().parent.parent / "scripts" / "eval_relevance.py"
    spec = importlib.util.spec_from_file_location("eval_relevance", path)
    ev = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ev)
    gold = pd.DataFrame({
        "relevance_basis": ["own_text", "own_text", "parent_video", "brand_app_review", "", ""],
        "origin": ["kept", "kept", "kept", "kept", "rejected", "hard_negative"],
        "is_relevant": [1, 0, 1, 1, 1, 0], "rule_keep": [1, 1, 1, 1, 0, 0], "gru_keep": [1, 0, 0, 0, 1, 1]})
    r = ev.side_by_side(gold)
    assert {k: v["rows"] for k, v in r.items()} == {"all_rows": 6, "own_text_only": 2, "judged_on_own_text": 4}
    assert r["own_text_only"]["rule_filter"]["recall"] == 1.0 and r["own_text_only"]["rule_filter"]["precision"] == 0.5
    assert r["judged_on_own_text"]["gru"]["recall"] == 1.0          # finds the relevant rejected row
    assert r["judged_on_own_text"]["rule_filter"]["recall"] == 0.5


def test_mean_std_across_seeds():
    from smm.metrics import mean_std
    out = mean_std([{"f1": 0.9, "acc": 1.0}, {"f1": 0.8, "acc": 1.0}, {"f1": 0.7, "acc": 1.0}])
    assert out["f1"]["mean"] == 0.8 and out["f1"]["std"] == 0.1 and out["f1"]["n"] == 3   # sample std (n - 1)
    assert out["acc"]["std"] == 0.0 and out["acc"]["values"] == [1.0, 1.0, 1.0]
    assert mean_std([{"f1": 0.5}])["f1"]["std"] == 0.0 and mean_std([]) == {}


def test_human_check_excludes_rows_from_earlier_rounds():
    llm = llm_file(20)
    first = make_human_check(llm, n=5, seed=42)
    second = make_human_check(llm, n=5, seed=42, exclude=first["gold_id"])
    assert len(second) == 5 and not set(second["gold_id"]) & set(first["gold_id"])


def test_reference_with_several_rounds_and_relabelled_llm():
    llm = llm_file(6)                       # current labels: 1 0 1 0 '' 1
    # Round 1 was made from older labels: g0001 was then 0 and the human said that was wrong.
    r1 = pd.DataFrame({"gold_id": ["g0001", "g0002"], "llm_is_relevant": ["0", "0"],
                       "human_agrees": ["0", "1"], "notes": ""})
    r2 = pd.DataFrame({"gold_id": ["g0002", "g0004"], "llm_is_relevant": ["0", "0"],
                       "human_agrees": ["0", "1"], "notes": ""})
    ref = reference_labels(llm, [r1, r2]).set_index("gold_id")
    assert ref.loc["g0001", "is_relevant"] == 1          # the human's label is absolute (0 flipped)
    assert ref.loc["g0002", "is_relevant"] == 1          # a later round wins over an earlier one
    assert ref.loc["g0004", "is_relevant"] == 0 and ref.loc["g0003", "label_source"] == "llm"
    assert reference_labels(llm, [None]).equals(reference_labels(llm))
