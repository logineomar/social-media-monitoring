"""Measure the relevance filter (rules) and the GRU against the hand labels (task 6).

    python scripts/eval_relevance.py

Reads data/labelled/relevance_gold_TODO.csv (filled in) and relevance_gold_key.csv. Prints
precision / recall / F1 and the confusion matrix of the rule filter and, if the GRU has been
trained (scripts/train_gru.py), of the GRU on the same rows, plus example errors, and saves
reports/relevance_gold_eval.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from smm.config import ROOT  # noqa: E402
from smm.gold import read_labels  # noqa: E402
from smm.metrics import binary_metrics  # noqa: E402

LABELLED = ROOT / "data" / "labelled"


def evaluate(gold: pd.DataFrame, column: str) -> dict:
    out = {"overall": binary_metrics(gold["is_relevant"], gold[column])}
    for by in ("brand", "source_type", "lang"):
        out[f"by_{by}"] = {str(k): binary_metrics(g["is_relevant"], g[column]) for k, g in gold.groupby(by)}
    return out


def errors(gold: pd.DataFrame, column: str, n: int = 8) -> dict:
    cols = ["gold_id", "brand", "source_type", "lang", "text_clean"]
    fp = gold[(gold[column] == 1) & (gold["is_relevant"] == 0)]
    fn = gold[(gold[column] == 0) & (gold["is_relevant"] == 1)]
    return {"false_positives": fp[cols].head(n).to_dict("records"),
            "false_negatives": fn[cols].head(n).to_dict("records")}


def main() -> None:
    read = lambda p: pd.read_csv(p, encoding="utf-8-sig", keep_default_na=False)  # noqa: E731
    gold = read_labels(read(LABELLED / "relevance_gold_TODO.csv"), read(LABELLED / "relevance_gold_key.csv"))
    if gold.empty:
        raise SystemExit("No labels yet: fill in is_relevant (1/0) in data/labelled/relevance_gold_TODO.csv")
    result = {"labelled_rows": len(gold), "truly_relevant": int(gold["is_relevant"].sum()),
              "rule_filter": evaluate(gold, "rule_keep"), "rule_errors": errors(gold, "rule_keep")}

    model_dir = ROOT / "models" / "gru_relevance"
    if (model_dir / "model.pt").exists():
        from smm.models.gru_relevance import load_model, predict
        model, meta = load_model(model_dir)
        gold["gru_keep"] = predict(model, meta, gold["text_clean"].tolist(), gold["brand"].tolist())
        result["gru"] = evaluate(gold, "gru_keep")
        result["gru_errors"] = errors(gold, "gru_keep")
        both = gold["rule_keep"] == gold["gru_keep"]
        result["agreement_rule_vs_gru"] = round(float(both.mean()), 4)
    else:
        print("(GRU not trained yet: only the rule filter is evaluated)")

    (ROOT / "reports" / "relevance_gold_eval.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Labelled rows: {len(gold)}  (truly relevant: {result['truly_relevant']})")
    for name in ("rule_filter", "gru"):
        if name in result:
            m = result[name]["overall"]
            print(f"  {name:<12} precision {m['precision']:.3f}  recall {m['recall']:.3f}  "
                  f"F1 {m['f1']:.3f}  accuracy {m['accuracy']:.3f}  confusion {m['confusion']}")
    print("Saved reports/relevance_gold_eval.json")


if __name__ == "__main__":
    main()
