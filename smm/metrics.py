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


def cohens_kappa(labels_a, labels_b) -> dict:
    """Agreement between two annotators, corrected for the agreement expected by chance.
        p_o = share of rows where A and B gave the same label (observed agreement)
        p_e = sum over labels of P(A says it) * P(B says it)   (agreement by chance)
        kappa = (p_o - p_e) / (1 - p_e)      1 = perfect, 0 = no better than chance
    Usual reading (Landis & Koch, 1977): 0.61-0.80 substantial, above 0.80 almost perfect."""
    pairs = list(zip(labels_a, labels_b))
    n = len(pairs)
    if not n:
        return {"n": 0, "observed_agreement": 0.0, "chance_agreement": 0.0, "kappa": 0.0}
    p_o = sum(a == b for a, b in pairs) / n
    labels = set(labels_a) | set(labels_b)
    p_e = sum((sum(a == lab for a, _ in pairs) / n) * (sum(b == lab for _, b in pairs) / n) for lab in labels)
    kappa = 1.0 if p_e == 1 else (p_o - p_e) / (1 - p_e)
    return {"n": n, "observed_agreement": round(p_o, 4), "chance_agreement": round(p_e, 4),
            "kappa": round(kappa, 4)}


def mean_std(runs: list[dict]) -> dict:
    """Mean and sample standard deviation (n - 1) of each number across runs (e.g. seeds).

    runs = [{"f1": 0.9, "recall": 0.8}, {"f1": 0.8, "recall": 0.7}] ->
    {"f1": {"mean": 0.85, "std": 0.0707, "n": 2, "values": [0.9, 0.8]}, ...}. One run has std 0.
    """
    out = {}
    for k in (runs[0] if runs else {}):
        vals = [float(r[k]) for r in runs]
        m = sum(vals) / len(vals)
        var = sum((v - m) ** 2 for v in vals) / (len(vals) - 1) if len(vals) > 1 else 0.0
        out[k] = {"mean": round(m, 4), "std": round(var ** 0.5, 4), "n": len(vals), "values": [round(v, 4) for v in vals]}
    return out
