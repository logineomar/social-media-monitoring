"""Train and evaluate the GRU relevance classifier (task 5). CPU, about a minute.

    python scripts/train_gru.py                 # seeds 42-46
    python scripts/train_gru.py --seeds 42      # one run

One GRU is trained per seed. The first seed's model is saved and described in full; every seed
gives the summary scores, reported as mean +- sample std under "seeds" (single runs of a small
GRU move by a few F1 points between seeds).

Saves models/gru_relevance/ (weights + vocabulary) and reports/gru_relevance_results.json:
  - data: rows per split / label / source, and the check that there is enough data
  - training history (loss, validation F1 per epoch) and the best epoch
  - TEST split, against the rule filter's labels: the GRU, a context-only baseline (majority
    label of brand x source x language, never reads the text) and a keyword baseline (text
    contains "emirates" / "etihad" / "qatar"), each overall and per source, source type,
    language, brand and origin, with confusion matrices and example errors
  - hard negatives of the test split (TRUE labels): GRU vs rule filter, and what each wrongly kept
  - the GOLD set (hand labels), once labelled: GRU vs rule filter, per source
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from smm.config import ROOT  # noqa: E402
from smm.gold import reference_labels  # noqa: E402
from smm.metrics import binary_metrics, mean_std  # noqa: E402
from smm.models import gru_relevance as g  # noqa: E402

MIN_ROWS, MIN_NEGATIVES = 1000, 200
BRAND_WORDS = {"Emirates": ["emirates", "الامارات"], "Etihad": ["etihad", "الاتحاد"],
               "Qatar Airways": ["qatar", "قطر", "القطريه"]}


def read(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, encoding="utf-8-sig", keep_default_na=False, low_memory=False)


def errors(df: pd.DataFrame, col: str, n: int = 10) -> dict:
    cols = ["id", "brand", "source", "lang", "origin", "text_clean"]
    fp = df[(df[col] == 1) & (df["label"] == 0)]
    fn = df[(df[col] == 0) & (df["label"] == 1)]
    trim = lambda d: [{**r, "text_clean": r["text_clean"][:200]} for r in d[cols].head(n).to_dict("records")]  # noqa: E731
    return {"false_positives": trim(fp), "false_negatives": trim(fn)}


# The gold rows the GRU was built for: judged on their own text (see scripts/eval_relevance.py).
def judged_on_own_text(gold: pd.DataFrame) -> pd.Series:
    return (gold["relevance_basis"] == "own_text") | gold["origin"].isin(["rejected", "hard_negative"])


def run_scores(model, meta, test: pd.DataFrame, hard: pd.DataFrame, gold: pd.DataFrame | None) -> dict:
    """The summary numbers of one trained model, for the mean +- std across seeds."""
    t = binary_metrics(test["label"], g.predict(model, meta, test["text_clean"].tolist(), test["brand"].tolist()))
    h = binary_metrics(hard["label"], g.predict(model, meta, hard["text_clean"].tolist(), hard["brand"].tolist()))
    out = {"best_epoch": meta["best_epoch"], "test_precision": t["precision"], "test_recall": t["recall"],
           "test_f1": t["f1"], "hard_negatives_accuracy": h["accuracy"]}
    if gold is not None and len(gold):
        pred = pd.Series(g.predict(model, meta, gold["text_clean"].tolist(), gold["brand"].tolist()), index=gold.index)
        for name, rows in (("gold_all", gold.index == gold.index), ("gold_own_text_judged", judged_on_own_text(gold))):
            m = binary_metrics(gold.loc[rows, "label"], pred[rows])
            out.update({f"{name}_precision": m["precision"], f"{name}_recall": m["recall"], f"{name}_f1": m["f1"]})
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    args = ap.parse_args()
    labelled = ROOT / "data" / "labelled"
    key = read(labelled / "relevance_gold_key.csv") if (labelled / "relevance_gold_key.csv").exists() else None
    df = g.build_relevance_data(read(ROOT / "data" / "processed" / "mentions.csv"),
                                read(ROOT / "data" / "processed" / "rejected.csv"),
                                read(labelled / "relevance_hard_negatives.csv"), key)
    counts = {"rows": len(df), "negatives": int((df["label"] == 0).sum()),
              "by_split_and_label": {f"{s}/{l}": int(n) for (s, l), n in df.groupby(["split", "label"]).size().items()},
              "by_source_and_label": {f"{s}/{l}": int(n) for (s, l), n in df.groupby(["source", "label"]).size().items()},
              "by_origin": df["origin"].value_counts().to_dict()}
    print(f"Own-text rows: {counts['rows']}  negatives: {counts['negatives']}")
    if counts["rows"] < MIN_ROWS or counts["negatives"] < MIN_NEGATIVES:
        raise SystemExit(f"Not enough data (need {MIN_ROWS} rows and {MIN_NEGATIVES} negatives): stopping.")

    model, meta, history = g.train(df, seed=args.seeds[0])
    g.save_model(model, meta, ROOT / "models" / "gru_relevance")

    train_df, test = df[df["split"] == "train"], df[df["split"] == "test"].copy()
    test["gru"] = g.predict(model, meta, test["text_clean"].tolist(), test["brand"].tolist())
    test["context_baseline"] = g.context_baseline(train_df, test)
    test["keyword_baseline"] = g.keyword_baseline(test, BRAND_WORDS)
    result = {
        "task": "is this text about the airline brand? 1 = yes; labels = rule filter on the text itself",
        "config": meta["config"], "seed": meta["seed"], "n_parameters": meta["n_parameters"],
        "vocab_size": len(meta["itos"]), "max_len": meta["max_len"], "best_epoch": meta["best_epoch"],
        "data": counts, "history": history,
        "test_vs_rule_labels": {name: g.breakdown(test, name) for name in ("gru", "context_baseline", "keyword_baseline")},
        "test_errors_gru": errors(test, "gru"),
        "note": ("test labels come from the rule filter, so test scores measure how well the GRU "
                 "reproduces the rules from text alone; the gold section measures the truth"),
    }

    # Hard negatives in the test split have true labels (found by non-airline searches and the
    # risky ones read by hand), so here GRU and rules are compared against the truth.
    hard = read(labelled / "relevance_hard_negatives.csv")
    hard = hard[hard["split"] == "test"].rename(columns={"is_relevant": "label"})
    hard["gru"] = g.predict(model, meta, hard["text_clean"].tolist(), hard["brand"].tolist())
    hard["rule_filter"] = hard["rule_keep"].astype(int)
    hard["origin"] = "hard_negative"
    result["test_hard_negatives_true_labels"] = {
        "rows": len(hard), **{name: g.breakdown(hard, name, by=("brand", "source_type", "lang"))
                              for name in ("gru", "rule_filter")},
        "gru_wrongly_kept": hard.loc[(hard["gru"] == 1) & (hard["label"] == 0), "text_clean"].str[:150].tolist(),
        "rules_wrongly_kept": hard.loc[(hard["rule_filter"] == 1) & (hard["label"] == 0), "text_clean"].str[:150].tolist()}

    gold = None
    if key is not None and (labelled / "relevance_gold_LLM.csv").exists():
        checks = [read(f) for f in sorted(labelled.glob("relevance_gold_human_check*.csv"))]
        ref = reference_labels(read(labelled / "relevance_gold_LLM.csv"), checks or None)
        gold = key.merge(ref, on="gold_id", how="inner")
        if len(gold):
            gold = gold.rename(columns={"is_relevant": "label"})
            gold["gru"] = g.predict(model, meta, gold["text_clean"].tolist(), gold["brand"].tolist())
            gold["rule_filter"] = gold["rule_keep"].astype(int)
            result["gold"] = {"rows": len(gold), **{name: g.breakdown(gold, name, by=("source", "source_type", "lang", "brand", "origin"))
                                                    for name in ("gru", "rule_filter")}}
            result["gold_errors_gru"] = errors(gold.assign(id=gold["gold_id"]), "gru")
    if "gold" not in result:
        result["gold"] = "no gold labels: data/labelled/relevance_gold_LLM.csv is missing"

    runs = [{"seed": args.seeds[0], **run_scores(model, meta, test, hard, gold)}]
    for seed in args.seeds[1:]:
        print(f"\n--- seed {seed} ---")
        m_s, meta_s, _ = g.train(df, seed=seed)
        runs.append({"seed": seed, **run_scores(m_s, meta_s, test, hard, gold)})
    result["seeds"] = {"seeds": args.seeds, "saved_model_seed": args.seeds[0], "per_seed": runs,
                       "mean_std": mean_std([{k: v for k, v in r.items() if k != "seed"} for r in runs])}

    (ROOT / "reports" / "gru_relevance_results.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nTEST (rule labels), {len(test)} rows")
    for name in ("gru", "context_baseline", "keyword_baseline"):
        m = result["test_vs_rule_labels"][name]["overall"]
        print(f"  {name:<17} P {m['precision']:.3f}  R {m['recall']:.3f}  F1 {m['f1']:.3f}  acc {m['accuracy']:.3f}")
    print("  per source (F1: GRU / context / keyword):")
    for src in sorted(test["source"].unique()):
        f = [result["test_vs_rule_labels"][n]["by_source"][src] for n in ("gru", "context_baseline", "keyword_baseline")]
        print(f"    {src:<12} n={f[0]['n']:<5} acc {f[0]['accuracy']:.3f} / {f[1]['accuracy']:.3f} / {f[2]['accuracy']:.3f}"
              f"   F1 {f[0]['f1']:.3f} / {f[1]['f1']:.3f} / {f[2]['f1']:.3f}")
    h = result["test_hard_negatives_true_labels"]
    print(f"HARD NEGATIVES in test ({h['rows']} rows, true labels): accuracy GRU "
          f"{h['gru']['overall']['accuracy']:.3f}  rules {h['rule_filter']['overall']['accuracy']:.3f}  "
          f"(wrongly kept: GRU {len(h['gru_wrongly_kept'])}, rules {len(h['rules_wrongly_kept'])})")
    print(f"\nACROSS SEEDS {args.seeds} (mean +- std):")
    for k, v in result["seeds"]["mean_std"].items():
        print(f"  {k:<32} {v['mean']:.3f} +- {v['std']:.3f}")
    print("Saved models/gru_relevance/ and reports/gru_relevance_results.json")


if __name__ == "__main__":
    main()
