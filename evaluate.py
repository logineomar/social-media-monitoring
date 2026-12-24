"""Score the manual checks of the topic model and NER (run after analyze.py).

1. Open reports/analysis/validation/topic_validation_sheet.csv (20 test mentions per airline,
   keyed by brand + id). For each row write yes or no in `topic_makes_sense`: does the mention
   belong to the topic in `topic_label` / `top_words`? If not, you can write a `better_topic`
   (an existing label or your own words) and `notes`. Rows left blank are not counted.
2. Open reports/analysis/validation/ner_validation_sheet.csv (20 test mentions per airline,
   keyed by brand + id) and write every entity in the text into `gold_entities`, as
   Dubai | LOC ; Sam Chui | PER ; Qsuite | PRODUCT   (types: PER, ORG, LOC, PRODUCT).
   Write  -  if the text has no entities. Do this without looking at the model's output
   (ner_predictions.csv); it is matched to your rows on (brand, id).
   If the sheet has an `ai_suggested_entities` column (AI suggestions made from the text only),
   check each row and write the corrected entities into `gold_entities`. Only `gold_entities`
   is scored; the report says in how many rows it differs from the suggestion.
3. Run  python evaluate.py   -> prints the scores, writes reports/analysis/evaluation.md and
   rewrites the "7. Evaluation" section of reports/analysis/analysis_report.md
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from smm.analysis.markdown import md_table
from smm.analysis.validation import (ai_agreement, better_topic_counts, confusion_from_sheet, score_ner_sheet,
                                     score_topic_sheet, sensible_by_length)
from smm.config import ROOT, load_config

REPORT_EVAL_HEADING = "## 7. Evaluation"  # analysis_report.md: this section, to the end, is rewritten


def coherence_section(m: dict) -> list[str]:
    b = m["bertopic"]
    lines = ["## Topic coherence on the test split (automatic)\n",
             "Both models were fitted on the train split; LDA's k was chosen on val.\n",
             "| Model | Topics | c_v (test) | NPMI (test) | Diversity | c_v (train) |\n|---|---|---|---|---|---|",
             f"| BERTopic | {b['topics']} | {b['c_v_test']} | {b['c_npmi_test']} | {b['diversity']} | {b['c_v_train']} |"]
    if "lda" in m:
        lm = m["lda"]
        lines.append(f"| LDA (k={lm['best_k']}) | {lm['best_k']} | {lm['c_v_test']} | {lm['c_npmi_test']} | "
                     f"{lm['diversity']} | {lm['c_v_train']} |")
    if "lda_same_n" in m:
        ls = m["lda_same_n"]
        lines.append(f"| LDA (k={ls['k']}, same N as BERTopic) | {ls['k']} | {ls['c_v_test']} | {ls['c_npmi_test']} | "
                     f"{ls['diversity']} | {ls['c_v_train']} |")
    if b.get("nr_topics_chosen"):
        lines.append(f"\nBERTopic: {b.get('clusters_before_merging')} clusters merged to {b['topics']} topics "
                     f"(N chosen from {b.get('nr_topics_options')} by c_v on val).")
    if b.get("variant"):
        v = b["variant"]
        lines.append(f"Variant: embedding input with names {v['input']}, merge by {v['merge']}; largest topic "
                     f"{v.get('largest_topic_%_train_val')}% of train + val rows (rule: {b.get('variant_rule')})"
                     + (". **No variant met the size limit.**" if v.get("fallback") else "."))
    if b.get("raw_outliers_%_by_split"):
        lines.append("Raw outliers before outlier reduction: "
                     + ", ".join(f"{k} {v}%" for k, v in b["raw_outliers_%_by_split"].items()) + ".")
    return lines + [""]


def topic_section(sheet: pd.DataFrame, raw_outliers_test: float | None = None) -> list[str]:
    lines = ["## Manual check of topic assignments\n"]
    if "topic_makes_sense" not in sheet:
        return lines + ["The sheet is in an old format: run `python analyze.py --new-sheets` to regenerate it.\n"]
    summary, per_brand, per_topic = score_topic_sheet(sheet)
    if not summary["labelled"]:
        return lines + [f"Not labelled yet: fill in `topic_makes_sense` (yes/no) for the {summary['rows']} rows.\n"]
    better = better_topic_counts(sheet)
    top = ""
    if not better.empty:
        b = better.iloc[0]
        top = (f" Most suggested better topic: {b['topic_label'] or 'topic ' + b['better_topic']} "
               f"({b['times']} times).")
    per_topic = per_topic.assign(_n=pd.to_numeric(per_topic["topic"], errors="coerce")).sort_values("_n")
    return lines + [
        f"{summary['sensible']} of {summary['labelled']} judged mentions (of {summary['rows']} in the sheet) sit in a "
        f"topic that makes sense: **{summary['sensible_%']}%**. A better topic was suggested for "
        f"{summary['better_topic_given']}.{top}\n",
        "Per airline:\n", md_table(per_brand), "Per topic:\n", md_table(per_topic.drop(columns="_n")),
        "Suggested better topics:\n", md_table(better) if not better.empty else "none\n",
        "By text length (words in the mention):\n", md_table(sensible_by_length(sheet)),
        "Raw outliers vs the rest: not available. The sheet and mentions_analysis.csv keep only the final "
        "topic, not whether a mention was a raw outlier moved into its nearest topic"
        + (f" ({raw_outliers_test}% of test mentions were)" if raw_outliers_test is not None else "")
        + ", and recovering it would need the fitted model.\n", ""]


def ner_section(s: pd.DataFrame, p: pd.DataFrame, products: dict | None) -> list[str]:
    """Scores only `gold_entities`; `ai_suggested_entities` is used just to count the rows the
    human changed."""
    lines = ["## NER against the hand-labelled test set\n"]
    n = int((s["gold_entities"].str.strip() != "").sum())
    if not n:
        return lines + ["Not labelled yet: fill in `gold_entities`.\n"]
    scores = score_ner_sheet(s, p, products)
    per_brand = [(b, score_ner_sheet(g, p, products).iloc[-1]) for b, g in s.groupby("brand", sort=False)]
    lines += [f"{n} of {len(s)} mentions hand-labelled. Exact match on (entity, type) after normalization; "
              "products are compared by their canonical name in the product list.\n",
              "| Type | Precision | Recall | F1 | TP | FP | FN |\n|---|---|---|---|---|---|---|"]
    lines += [f"| {r.type} | {r.precision} | {r.recall} | {r.f1} | {r.tp} | {r.fp} | {r.fn} |"
              for r in scores.itertuples()]
    lines += ["", "Per airline (micro-averaged over all types):\n",
              "| Airline | Precision | Recall | F1 | TP | FP | FN |\n|---|---|---|---|---|---|---|"]
    lines += [f"| {b} | {r.precision} | {r.recall} | {r.f1} | {r.tp} | {r.fp} | {r.fn} |" for b, r in per_brand]
    lines += ["", "Confusion matrix of entity types (rows: true type, columns: predicted type):\n",
              md_table(confusion_from_sheet(s, p, products).reset_index())]
    agree = ai_agreement(s, products)
    if agree:
        lines.append(f"Gold labels were checked row by row against AI suggestions (`ai_suggested_entities`, not "
                     f"scored): the human labels differ from the suggestion in **{agree['differ']} of "
                     f"{agree['labelled']}** labelled rows.\n")
    return lines


def update_report(report: Path, lines: list[str]) -> bool:
    """Replace the report's evaluation section (from REPORT_EVAL_HEADING to the end) with these
    results, headings one level down. False if the report or the heading is missing."""
    if not report.exists():
        return False
    text = report.read_text(encoding="utf-8")
    at = text.find(REPORT_EVAL_HEADING)
    if at < 0:
        return False
    body = [("#" + x if x.startswith("## ") else x) for x in lines[1:]]  # drop the H1, demote H2 -> H3
    new = (REPORT_EVAL_HEADING + "\n\nScored by `python evaluate.py` (same text as `evaluation.md`).\n\n"
           + "\n".join(body).rstrip() + "\n")
    report.write_text(text[:at] + new, encoding="utf-8")
    return True


def save_topic_tables(sheet: pd.DataFrame, tables: Path) -> dict:
    """The topic check as tables (for the GUI and slides): eval_topic_by_airline.csv,
    eval_topic_by_topic.csv, eval_topic_by_length.csv. Returns the summary numbers."""
    summary, per_brand, per_topic = score_topic_sheet(sheet)
    if not summary["labelled"]:
        return {"topic_check": summary}
    tables.mkdir(parents=True, exist_ok=True)
    per_brand.to_csv(tables / "eval_topic_by_airline.csv", index=False, encoding="utf-8-sig")
    per_topic.to_csv(tables / "eval_topic_by_topic.csv", index=False, encoding="utf-8-sig")
    sensible_by_length(sheet).to_csv(tables / "eval_topic_by_length.csv", index=False, encoding="utf-8-sig")
    better = better_topic_counts(sheet)
    if not better.empty:
        summary["most_suggested_better_topic"] = {k: (int(v) if k == "times" else v)
                                                  for k, v in better.iloc[0].to_dict().items()}
    return {"topic_check": summary}


def save_ner_tables(s: pd.DataFrame, p: pd.DataFrame, products: dict | None, tables: Path) -> dict:
    """NER scores as tables: eval_ner_by_type.csv and eval_ner_by_airline.csv (micro over types)."""
    n = int((s["gold_entities"].str.strip() != "").sum())
    if not n:
        return {"ner": {"labelled": 0}}
    tables.mkdir(parents=True, exist_ok=True)
    by_type = score_ner_sheet(s, p, products)
    by_type.to_csv(tables / "eval_ner_by_type.csv", index=False, encoding="utf-8-sig")
    rows = [{"brand": b, **score_ner_sheet(g, p, products).iloc[-1].drop("type").to_dict()}
            for b, g in s.groupby("brand", sort=False)]
    pd.DataFrame(rows).to_csv(tables / "eval_ner_by_airline.csv", index=False, encoding="utf-8-sig")
    overall = by_type.iloc[-1]
    return {"ner": {"labelled": n, "precision": float(overall["precision"]), "recall": float(overall["recall"]),
                    "f1": float(overall["f1"]), "ai_agreement": ai_agreement(s, products)}}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", default=str(ROOT / "reports" / "analysis"))
    ap.add_argument("--config", default=str(ROOT / "config.json"))
    args = ap.parse_args()
    d = Path(args.dir)
    lines = ["# Evaluation of the topic model and NER\n"]
    summary: dict = {}

    metrics_path = d / "metrics.json"
    if metrics_path.exists():
        m = json.loads(metrics_path.read_text(encoding="utf-8"))
        if "c_v_test" in m.get("bertopic", {}):
            lines += coherence_section(m)
        else:
            lines.append("metrics.json is from an older analyze.py run: re-run analyze.py.\n")

    sheet = d / "validation" / "topic_validation_sheet.csv"
    if sheet.exists():
        raw = m.get("bertopic", {}).get("raw_outliers_%_by_split", {}).get("test") if metrics_path.exists() else None
        topics = pd.read_csv(sheet, dtype=str, keep_default_na=False, encoding="utf-8-sig")
        lines += topic_section(topics, raw)
        summary.update(save_topic_tables(topics, d / "tables"))

    sheet, preds = d / "validation" / "ner_validation_sheet.csv", d / "ner_predictions.csv"
    if sheet.exists() and preds.exists():
        s = pd.read_csv(sheet, dtype=str, encoding="utf-8-sig").fillna("")
        p = pd.read_csv(preds, dtype=str, encoding="utf-8-sig").fillna("")
        products = load_config(args.config).get("analysis", {}).get("products")
        lines += ner_section(s, p, products)
        summary.update(save_ner_tables(s, p, products, d / "tables"))

    text = "\n".join(lines)
    (d / "evaluation.md").write_text(text, encoding="utf-8")
    (d / "tables").mkdir(parents=True, exist_ok=True)
    (d / "tables" / "eval_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(text)
    if update_report(d / "analysis_report.md", lines):
        print(f"\nUpdated the evaluation section of {d / 'analysis_report.md'}")


if __name__ == "__main__":
    main()
