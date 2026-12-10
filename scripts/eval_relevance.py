"""Measure the relevance filter (rules) and the GRU against the hand labels (task 6).

    python scripts/eval_relevance.py

Reads relevance_gold_TODO_A.csv (the gold labels), relevance_gold_TODO_B.csv (second annotator,
for Cohen's kappa) and relevance_gold_key.csv. Saves reports/relevance_gold_eval.json with:
    - agreement between A and B (Cohen's kappa) and the rows where they disagree
    - precision / recall / F1 / confusion matrix of the rules and, if trained, of the GRU:
      overall, per brand, per source, per source_type, per language and per origin
      (kept / rejected / hard_negative), plus example errors
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from smm.config import ROOT  # noqa: E402
from smm.gold import read_labels  # noqa: E402
from smm.metrics import binary_metrics, cohens_kappa  # noqa: E402

LABELLED = ROOT / "data" / "labelled"
GROUPS = ("brand", "source", "source_type", "lang", "origin")


def read(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, encoding="utf-8-sig", keep_default_na=False)


def evaluate(gold: pd.DataFrame, column: str) -> dict:
    out = {"overall": binary_metrics(gold["is_relevant"], gold[column])}
    for by in GROUPS:
        out[f"by_{by}"] = {str(k): binary_metrics(g["is_relevant"], g[column]) for k, g in gold.groupby(by)}
    return out


def errors(gold: pd.DataFrame, column: str, n: int = 10) -> dict:
    cols = ["gold_id", "brand", "source_type", "lang", "origin", "text_clean"]
    fp = gold[(gold[column] == 1) & (gold["is_relevant"] == 0)]
    fn = gold[(gold[column] == 0) & (gold["is_relevant"] == 1)]
    return {"false_positives": fp[cols].head(n).to_dict("records"),
            "false_negatives": fn[cols].head(n).to_dict("records")}


def agreement(key: pd.DataFrame) -> dict:
    a = read_labels(read(LABELLED / "relevance_gold_TODO_A.csv"), key)[["gold_id", "is_relevant"]]
    b_path = LABELLED / "relevance_gold_TODO_B.csv"
    if not b_path.exists():
        return {"note": "no second annotator file"}
    b = read_labels(read(b_path), key)[["gold_id", "is_relevant"]]
    both = a.merge(b, on="gold_id", suffixes=("_a", "_b"))
    result = cohens_kappa(both["is_relevant_a"].tolist(), both["is_relevant_b"].tolist())
    diff = both[both["is_relevant_a"] != both["is_relevant_b"]].merge(key[["gold_id", "brand", "text_clean"]])
    result["disagreements"] = diff.to_dict("records")
    return result


def main() -> None:
    key = read(LABELLED / "relevance_gold_key.csv")
    gold = read_labels(read(LABELLED / "relevance_gold_TODO_A.csv"), key)
    if gold.empty:
        raise SystemExit("No labels yet: fill in is_relevant (1/0) in data/labelled/relevance_gold_TODO_A.csv")
    result = {"labelled_rows": len(gold), "truly_relevant": int(gold["is_relevant"].sum()),
              "annotator_agreement": agreement(key),
              "rule_filter": evaluate(gold, "rule_keep"), "rule_errors": errors(gold, "rule_keep")}

    model_dir = ROOT / "models" / "gru_relevance"
    if (model_dir / "model.pt").exists():
        from smm.models.gru_relevance import load_model, predict
        model, meta = load_model(model_dir)
        gold["gru_keep"] = predict(model, meta, gold["text_clean"].tolist(), gold["brand"].tolist())
        result["gru"] = evaluate(gold, "gru_keep")
        result["gru_errors"] = errors(gold, "gru_keep")
        result["agreement_rule_vs_gru"] = round(float((gold["rule_keep"] == gold["gru_keep"]).mean()), 4)
    else:
        print("(GRU not trained yet: only the rule filter is evaluated)")

    (ROOT / "reports" / "relevance_gold_eval.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    k = result["annotator_agreement"]
    print(f"Labelled rows: {len(gold)} (truly relevant: {result['truly_relevant']})   "
          f"Cohen's kappa A/B: {k.get('kappa', '-')} on {k.get('n', 0)} rows")
    for name in ("rule_filter", "gru"):
        if name in result:
            m = result[name]["overall"]
            print(f"  {name:<12} precision {m['precision']:.3f}  recall {m['recall']:.3f}  "
                  f"F1 {m['f1']:.3f}  accuracy {m['accuracy']:.3f}  confusion {m['confusion']}")
    print("Saved reports/relevance_gold_eval.json")


if __name__ == "__main__":
    main()
