"""Sample rows for hand-labelling relevance (task 6).

    python scripts/make_label_sample.py                 # 300 kept + 200 rejected, seed 42

Writes
    data/labelled/relevance_gold_TODO.csv      the file to fill in: is_relevant = 1 or 0
    data/labelled/relevance_gold_key.csv       the rule's decision for each row (do not open
                                               while labelling: labelling must be blind)
How to label: docs/relevance_labelling_guide.md. When done, run scripts/eval_relevance.py.
Refuses to overwrite a TODO file that already has labels in it.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from smm.config import ROOT  # noqa: E402
from smm.gold import STRATA, make_gold_sample  # noqa: E402

LABELLED = ROOT / "data" / "labelled"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", default=str(ROOT / "data" / "processed"),
                    help="folder with mentions.csv and rejected.csv (or a snapshot's processed/)")
    ap.add_argument("--n-kept", type=int, default=300)
    ap.add_argument("--n-rejected", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--force", action="store_true", help="overwrite even if labels were entered")
    args = ap.parse_args()

    todo, key_path = LABELLED / "relevance_gold_TODO.csv", LABELLED / "relevance_gold_key.csv"
    if todo.exists() and not args.force:
        filled = pd.read_csv(todo, encoding="utf-8-sig", dtype=str, keep_default_na=False)["is_relevant"]
        if filled.str.strip().ne("").any():
            raise SystemExit(f"{todo.name} already has {filled.str.strip().ne('').sum()} labels: "
                             "not overwritten (use --force to replace it)")

    read = lambda name: pd.read_csv(Path(args.source) / name, encoding="utf-8-sig",  # noqa: E731
                                    keep_default_na=False, low_memory=False)
    to_label, key = make_gold_sample(read("mentions.csv"), read("rejected.csv"),
                                     args.n_kept, args.n_rejected, args.seed)
    to_label.to_csv(todo, index=False, encoding="utf-8-sig")
    key.to_csv(key_path, index=False, encoding="utf-8-sig")
    print(f"{len(to_label)} rows to label -> {todo.relative_to(ROOT)}  (key: {key_path.name})")
    print(pd.crosstab([key["brand"], key["source"]], [key["rule_keep"], key["lang"]]).to_string())


if __name__ == "__main__":
    main()
