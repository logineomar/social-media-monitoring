"""Clean, normalize, tokenize and deduplicate all collected mentions.

Reads every file in data/raw/ and writes:
    data/processed/mentions.csv      (open in Excel / pandas)
    data/processed/mentions.jsonl    (tokens kept as lists)
    reports/preprocessing_report.json
    reports/stats.md
"""
from __future__ import annotations

import argparse
import json

import pandas as pd

from smm.config import ROOT, brand_configs, load_config
from smm.preprocessing import preprocess_by_brand
from smm.stats import collection_stats, processed_stats, to_markdown
from smm.storage import load_dir, save_jsonl


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(ROOT / "config.json"))
    ap.add_argument("--input", default=str(ROOT / "data" / "raw"))
    ap.add_argument("--output", default=str(ROOT / "data" / "processed"))
    args = ap.parse_args()

    cfg = load_config(args.config)
    pcfg = cfg.get("preprocessing", {})
    raw = load_dir(args.input)
    if not raw:
        raise SystemExit(f"No .jsonl files in {args.input}. Run collect.py first.")

    # Each brand (the monitored brand and its competitors) is cleaned with its own relevance
    # rules and brand stopwords; only the words listed in config are removed (not "airline",
    # "fly" etc. from the search keywords).
    processed, report = preprocess_by_brand(
        raw, brand_configs(cfg), keep_languages=pcfg.get("keep_languages", ["ar", "en", "mixed"]),
        min_tokens=pcfg.get("min_tokens", 2), remove_emoji=pcfg.get("remove_emojis", True),
        min_date=pcfg.get("min_date"))

    save_jsonl(processed, f"{args.output}/mentions.jsonl")
    df = pd.DataFrame(processed)
    for col in ("tokens", "tokens_nostop"):
        df[col] = df[col].str.join(" ")
    df["extra"] = df["extra"].apply(lambda d: json.dumps(d, ensure_ascii=False))
    df.to_csv(f"{args.output}/mentions.csv", index=False, encoding="utf-8-sig")  # BOM: Excel shows Arabic

    coll, proc = collection_stats(raw), processed_stats(processed)
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports" / "preprocessing_report.json").write_text(json.dumps(
        {"collection": coll, "preprocessing": report, "processed": proc},
        indent=2, ensure_ascii=False), encoding="utf-8")
    (ROOT / "reports" / "stats.md").write_text(to_markdown(coll, report, proc), encoding="utf-8")

    print(f"Raw mentions:      {report['input']}")
    for reason, n in report["removed"].items():
        print(f"  removed {reason:<22} {n}")
    print(f"Clean mentions:    {report['output']}")
    print(f"By brand:          {proc['by_brand']}")
    print(f"By source:         {proc['by_source']}")
    print(f"By language:       {proc['by_language']}")
    print("Saved data/processed/mentions.csv, reports/stats.md")


if __name__ == "__main__":
    main()
