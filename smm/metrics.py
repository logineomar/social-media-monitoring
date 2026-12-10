"""Evaluation metrics written out by hand (no scikit-learn), so every number can be explained.

For a binary task with positive class 1 ("relevant"):
    TP = predicted 1 and truly 1      FP = predicted 1 but truly 0
    FN = predicted 0 but truly 1      TN = predicted 0 and truly 0
    precision = TP / (TP + FP)   of the rows we kept, how many were really relevant
    recall    = TP / (TP + FN)   of the really relevant rows, how many we kept
    F1        = 2 * precision * recall / (precision + recall)   (their harmonic mean)
    accuracy  = (TP + TN) / all
"""
from __future__ import annotations


def _div(a: float, b: float) -> float:
    return a / b if b else 0.0


def confusion(y_true, y_pred) -> dict:
    pairs = list(zip(y_true, y_pred))
    return {"tp": sum(t == 1 and p == 1 for t, p in pairs), "fp": sum(t == 0 and p == 1 for t, p in pairs),
            "fn": sum(t == 1 and p == 0 for t, p in pairs), "tn": sum(t == 0 and p == 0 for t, p in pairs)}


def binary_metrics(y_true, y_pred) -> dict:
    y_true, y_pred = [int(v) for v in y_true], [int(v) for v in y_pred]
    c = confusion(y_true, y_pred)
    precision = _div(c["tp"], c["tp"] + c["fp"])
    recall = _div(c["tp"], c["tp"] + c["fn"])
    return {"n": len(y_true), "precision": round(precision, 4), "recall": round(recall, 4),
            "f1": round(_div(2 * precision * recall, precision + recall), 4),
            "accuracy": round(_div(c["tp"] + c["tn"], len(y_true)), 4),
            # the same three numbers for the "not relevant" class, to see both sides
            "precision_neg": round(_div(c["tn"], c["tn"] + c["fn"]), 4),
            "recall_neg": round(_div(c["tn"], c["tn"] + c["fp"]), 4),
            "confusion": {"true_1_pred_1": c["tp"], "true_1_pred_0": c["fn"],
                          "true_0_pred_1": c["fp"], "true_0_pred_0": c["tn"]}}


def accuracy(y_true, y_pred) -> float:
    pairs = list(zip(y_true, y_pred))
    return _div(sum(t == p for t, p in pairs), len(pairs))
