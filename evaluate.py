"""Score the manual checks of the topic model and NER (run after analyze.py).

1. Open reports/analysis/validation/topic_validation_sheet.csv and write y or n in
   `fits_topic` for each row: does the mention belong to the topic in `topic_label`?
2. Open reports/analysis/validation/ner_validation_sheet.csv and write every entity
   in the text into `gold_entities`, as   Dubai | LOC ; Sam Chui | PER ; A380 | PRODUCT
   (types: PER, ORG, LOC, PRODUCT). Write  -  if the text has no entities.
   Do this without looking at the model's output.
3. Run  python evaluate.py   -> prints the scores and writes reports/analysis/evaluation.md
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from smm.analysis.markdown import md_table
from smm.analysis.validation import confusion_from_sheet, score_ner_sheet, score_topic_sheet
from smm.config import ROOT


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", default=str(ROOT / "reports" / "analysis"))
    args = ap.parse_args()
    d = Path(args.dir)
    lines = ["# Evaluation of the topic model and NER\n"]

    metrics_path = d / "metrics.json"
    if metrics_path.exists():
        m = json.loads(metrics_path.read_text(encoding="utf-8"))
        b = m["bertopic"]
        lines += ["## Topic coherence (automatic)\n",
                  "| Model | Topics | c_v | NPMI | Diversity |\n|---|---|---|---|---|",
                  f"| BERTopic | {b['topics']} | {b['c_v']} | {b['c_npmi']} | {b['diversity']} |"]
        if "lda" in m:
            lm = m["lda"]
            lines.append(f"| LDA (k={lm['best_k']}) | {lm['best_k']} | {lm['c_v']} | {lm['c_npmi']} | {lm['diversity']} |")
        lines.append("")

    sheet = d / "validation" / "topic_validation_sheet.csv"
    if sheet.exists():
        summary, per = score_topic_sheet(pd.read_csv(sheet, dtype=str).fillna(""))
        lines.append("## Manual check of topics\n")
        if summary["labelled"]:
            lines += [f"{summary['fits']} of {summary['labelled']} sampled mentions fit their topic "
                      f"(**{summary['precision_%']}%**). {summary['topics_at_least_80%']} of "
                      f"{summary['topics']} topics reach 80% or more.\n",
                      md_table(per), ""]
        else:
            lines.append("Not labelled yet: fill in `fits_topic` (y/n).\n")

    sheet, preds = d / "validation" / "ner_validation_sheet.csv", d / "ner_predictions.csv"
    if sheet.exists() and preds.exists():
        s = pd.read_csv(sheet, dtype=str).fillna("")
        n = int((s["gold_entities"].str.strip() != "").sum())
        lines.append("## NER against the hand-labelled test set\n")
        if n:
            scores = score_ner_sheet(s, pd.read_csv(preds, dtype=str).fillna(""))
            lines += [f"{n} hand-labelled mentions. Exact match on (entity, type).\n",
                      "| Type | Precision | Recall | F1 | TP | FP | FN |\n|---|---|---|---|---|---|---|"]
            lines += [f"| {r.type} | {r.precision} | {r.recall} | {r.f1} | {r.tp} | {r.fp} | {r.fn} |"
                      for r in scores.itertuples()]
            cm = confusion_from_sheet(s, pd.read_csv(preds, dtype=str).fillna(""))
            lines += ["", "Confusion matrix of entity types (rows: true type, columns: predicted type):
",
                      md_table(cm.reset_index())]
        else:
            lines.append("Not labelled yet: fill in `gold_entities`.\n")

    text = "\n".join(lines)
    (d / "evaluation.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
