"""Measure the relevance filter (rules) and the GRU against the hand labels (task 6).

    python scripts/eval_relevance.py

Reads, in data/labelled/:
    relevance_gold_LLM.csv          all 300 rows labelled by the LLM assistant (blind), final labels
                                    (relabelled with the clarified guide; first labels in _round1.csv)
    relevance_gold_human_check.csv  50 of the first labels checked by a human (human_agrees 1 / 0 / blank)
    relevance_gold_human_check_round<N>.csv  further check rounds, if any (none was made)
    relevance_gold_key.csv          the rule filter's decision and the row's metadata
The reference label is the LLM's label, replaced by the human's where the human disagreed
(smm.gold.reference_labels). Saves reports/relevance_gold_eval.json with:
    - LLM-human agreement on the checked rows (agreement rate, Cohen's kappa, disagreements)
    - precision / recall / F1 / confusion matrix of the rules and, if trained, of the GRU:
      overall, per brand, per source, per source_type, per language and per origin
      (kept / rejected / hard_negative), plus example errors
    - rules vs GRU side by side on three subsets (SUBSETS below): all rows; the rows kept because
      their own text names the brand (relevance_basis = own_text); and every row judged on its own
      text (own_text + rejected + hard negatives), which is what the GRU was trained to do. The
      GRU never saw rows kept only through their video or as app reviews.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from smm.config import ROOT  # noqa: E402
from smm.gold import llm_human_agreement, reference_labels  # noqa: E402
from smm.metrics import binary_metrics  # noqa: E402

LABELLED = ROOT / "data" / "labelled"
GROUPS = ("brand", "source", "source_type", "lang", "origin")
SUBSETS = {
    "all_rows": lambda g: g.index == g.index,
    "own_text_only": lambda g: g["relevance_basis"] == "own_text",
    "judged_on_own_text": lambda g: (g["relevance_basis"] == "own_text") | g["origin"].isin(["rejected", "hard_negative"]),
}


def side_by_side(gold: pd.DataFrame) -> dict:
    """Rules vs GRU on each subset. On own_text_only the rules kept every row (rule_keep = 1), so
    their recall is 1 by construction and only precision tells them apart."""
    out = {}
    for name, pick in SUBSETS.items():
        part = gold[pick(gold)]
        out[name] = {"rows": len(part), "relevant": int(part["is_relevant"].sum()),
                     "rule_filter": binary_metrics(part["is_relevant"], part["rule_keep"]),
                     "gru": binary_metrics(part["is_relevant"], part["gru_keep"])}
    return out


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


def check_files(labelled: Path = LABELLED) -> dict[int, pd.DataFrame]:
    """{round: check file}: relevance_gold_human_check.csv (round 1), ..._round2.csv, ..."""
    out, r = {}, 1
    while True:
        path = labelled / ("relevance_gold_human_check.csv" if r == 1 else f"relevance_gold_human_check_round{r}.csv")
        if not path.exists():
            return out
        out[r], r = read(path), r + 1


def load_gold(labelled: Path = LABELLED) -> tuple[pd.DataFrame, dict]:
    """The key joined with the reference labels, and the LLM-human agreement of each check round.
    Reference = the current LLM labels, replaced by the human's label wherever a human check (any
    round) disagreed with the LLM label shown in that check."""
    key = read(labelled / "relevance_gold_key.csv")
    llm = read(labelled / "relevance_gold_LLM.csv")
    checks = check_files(labelled)
    ref = reference_labels(llm, list(checks.values()) or None)
    agreement = {f"round_{r}": llm_human_agreement(c) for r, c in checks.items()} or {"note": "no human check file"}
    if len(checks) > 1 and (labelled / "relevance_gold_LLM_round1.csv").exists():
        # How the relabelled (current) LLM labels compare with the human's round-1 labels.
        c1 = checks[1].drop(columns=["llm_is_relevant"]).merge(
            llm[["gold_id", "is_relevant"]].rename(columns={"is_relevant": "current"}), on="gold_id")
        r1 = reference_labels(read(labelled / "relevance_gold_LLM_round1.csv"), checks[1])
        both = c1.merge(r1, on="gold_id")
        both = both[(both["human_agrees"].astype(str).str.strip() != "") & (both["current"].astype(str).str.strip() != "")]
        human, now = both["is_relevant"].astype(int), both["current"].astype(int)
        agreement["current_llm_vs_round_1_human"] = {
            "rows": len(both), "agree": int((human == now).sum()),
            "agreement_rate": round(float((human == now).mean()), 4) if len(both) else None,
            "still_different": both.loc[human != now, "gold_id"].tolist()}
    return key.merge(ref, on="gold_id", how="inner"), agreement


def main() -> None:
    gold, agreement = load_gold()
    if gold.empty:
        raise SystemExit("No labels: data/labelled/relevance_gold_LLM.csv has no 0/1 labels")
    result = {"reference": "LLM labels (blind), replaced by the human's label where a human check disagreed",
              "labelled_rows": len(gold), "truly_relevant": int(gold["is_relevant"].sum()),
              "label_sources": gold["label_source"].value_counts().to_dict(),
              "llm_human_agreement": agreement,
              "rule_filter": evaluate(gold, "rule_keep"), "rule_errors": errors(gold, "rule_keep")}

    model_dir = ROOT / "models" / "gru_relevance"
    if (model_dir / "model.pt").exists():
        from smm.models.gru_relevance import load_model, predict
        model, meta = load_model(model_dir)
        gold["gru_keep"] = predict(model, meta, gold["text_clean"].tolist(), gold["brand"].tolist())
        result["gru"] = evaluate(gold, "gru_keep")
        result["gru_errors"] = errors(gold, "gru_keep")
        result["agreement_rule_vs_gru"] = round(float((gold["rule_keep"] == gold["gru_keep"]).mean()), 4)
        result["rules_vs_gru_by_subset"] = side_by_side(gold)
    else:
        print("(GRU not trained yet: only the rule filter is evaluated)")

    (ROOT / "reports" / "relevance_gold_eval.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Labelled rows: {len(gold)} (relevant: {result['truly_relevant']})   label sources: {result['label_sources']}")
    for name, k in result["llm_human_agreement"].items():
        if "checked" in k:
            kappa = (k.get("cohens_kappa_llm_vs_human") or {}).get("kappa", "-")
            print(f"  {name}: agreement {k['agreement_rate']} on {k['checked']} checked rows, kappa {kappa}, "
                  f"{k['disagree']} corrections")
        elif "agreement_rate" in k:
            print(f"  {name}: {k['agree']} of {k['rows']} ({k['agreement_rate']}); still different: {k['still_different']}")
    for name in ("rule_filter", "gru"):
        if name in result:
            m = result[name]["overall"]
            print(f"  {name:<12} precision {m['precision']:.3f}  recall {m['recall']:.3f}  "
                  f"F1 {m['f1']:.3f}  accuracy {m['accuracy']:.3f}  confusion {m['confusion']}")
    for name, r in result.get("rules_vs_gru_by_subset", {}).items():
        print(f"  {name:<20} n={r['rows']:<4} " + "   ".join(
            f"{m}: P {r[m]['precision']:.3f} R {r[m]['recall']:.3f} F1 {r[m]['f1']:.3f}" for m in ("rule_filter", "gru")))
    print("Saved reports/relevance_gold_eval.json")


if __name__ == "__main__":
    main()
