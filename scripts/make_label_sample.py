"""Sample rows for hand-labelling relevance (task 6).

    python scripts/make_label_sample.py        # 170 kept + 90 rejected + 40 hard negatives, seed 42

Writes, in data/labelled/:
    relevance_gold_TODO_A.csv   300 rows for annotator A (you): fill in is_relevant = 1 or 0
    relevance_gold_TODO_B.csv   100 of the same rows for annotator B (a second person), in a
                                different order, for Cohen's kappa. B must not see A's file.
    relevance_gold_key.csv      the rule's decision for each row: do not open while labelling
How to label: docs/relevance_labelling_guide.md. When done: python scripts/eval_relevance.py
Refuses to overwrite a file that already has labels in it.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from smm.config import ROOT  # noqa: E402
from smm.gold import make_gold_sample  # noqa: E402

LABELLED = ROOT / "data" / "labelled"
FILE_A, FILE_B = LABELLED / "relevance_gold_TODO_A.csv", LABELLED / "relevance_gold_TODO_B.csv"
KEY = LABELLED / "relevance_gold_key.csv"


def read(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, encoding="utf-8-sig", keep_default_na=False, low_memory=False)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", default=str(ROOT / "data"), help="folder with processed/ and labelled/")
    ap.add_argument("--n-kept", type=int, default=170)
    ap.add_argument("--n-rejected", type=int, default=90)
    ap.add_argument("--n-hard", type=int, default=40)
    ap.add_argument("--n-overlap", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--force", action="store_true", help="overwrite even if labels were entered")
    args = ap.parse_args()

    for f in (FILE_A, FILE_B):
        if f.exists() and not args.force and read(f)["is_relevant"].astype(str).str.strip().ne("").any():
            raise SystemExit(f"{f.name} already has labels: not overwritten (use --force to replace it)")

    src = Path(args.source)
    file_a, file_b, key = make_gold_sample(
        read(src / "processed" / "mentions.csv"), read(src / "processed" / "rejected.csv"),
        read(src / "labelled" / "relevance_hard_negatives.csv"),
        args.n_kept, args.n_rejected, args.n_hard, args.n_overlap, args.seed)
    file_a.to_csv(FILE_A, index=False, encoding="utf-8-sig")
    file_b.to_csv(FILE_B, index=False, encoding="utf-8-sig")
    key.to_csv(KEY, index=False, encoding="utf-8-sig")
    print(f"A: {len(file_a)} rows -> {FILE_A.name}   B: {len(file_b)} rows -> {FILE_B.name}   key: {KEY.name}")
    print(pd.crosstab([key["origin"], key["brand"]], [key["source_type"]], margins=True).to_string())
    print(pd.crosstab(key["lang"], key["origin"]).to_string())
    print(pd.crosstab(key["split"], key["overlap"]).to_string())


if __name__ == "__main__":
    main()
