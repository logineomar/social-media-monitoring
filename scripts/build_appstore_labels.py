"""Build data/labelled/appstore_reviews_labelled.csv from data/processed/mentions.jsonl.

    python scripts/build_appstore_labels.py

Run preprocess.py first. Also writes reports/appstore_labels.json (label distribution).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # so "smm" can be imported

from smm.appreviews import build_app_review_labels, label_distribution  # noqa: E402
from smm.config import ROOT  # noqa: E402
from smm.storage import load_jsonl  # noqa: E402


def main() -> None:
    df = build_app_review_labels(load_jsonl(ROOT / "data" / "processed" / "mentions.jsonl"))
    out = ROOT / "data" / "labelled" / "appstore_reviews_labelled.csv"
    df.to_csv(out, index=False, encoding="utf-8-sig")
    dist = label_distribution(df)
    (ROOT / "reports" / "appstore_labels.json").write_text(
        json.dumps(dist, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {len(df)} labelled reviews to {out.relative_to(ROOT)}")
    for lang, d in dist["by_language"].items():
        print(f"  {lang:<6} n={d['n']:<5} " + "  ".join(
            f"{lab}={d.get(lab, 0)} ({d.get(lab + '_share', 0):.0%})" for lab in ("negative", "neutral", "positive")))
    print(f"  splits: { {k: v['n'] for k, v in dist['by_split'].items()} }")


if __name__ == "__main__":
    main()
