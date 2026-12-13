"""Sample 50 of the LLM's gold labels for a human to check (task 6, as done).

    python scripts/make_human_check.py          # round 1: 50 rows, seed 42
    python scripts/make_human_check.py --round 2   # 50 other rows (earlier rounds' rows excluded; not used)

Reads data/labelled/relevance_gold_LLM.csv and writes data/labelled/relevance_gold_human_check.csv:
the row, the LLM's label and note, and two empty columns for the human:
    human_agrees   1 = the LLM's label is right, 0 = it is wrong, blank = unsure
    notes          why (optional)
Refuses to overwrite a check file that already has answers in it.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from smm.config import ROOT  # noqa: E402
from smm.gold import make_human_check  # noqa: E402

LABELLED = ROOT / "data" / "labelled"
LLM = LABELLED / "relevance_gold_LLM.csv"


def check_path(round_: int) -> Path:
    return LABELLED / ("relevance_gold_human_check.csv" if round_ == 1 else f"relevance_gold_human_check_round{round_}.csv")


def read(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, encoding="utf-8-sig", keep_default_na=False)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--round", type=int, default=1)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    CHECK = check_path(args.round)
    earlier = [read(check_path(r))["gold_id"] for r in range(1, args.round) if check_path(r).exists()]
    exclude = set(pd.concat(earlier)) if earlier else set()
    if CHECK.exists() and not args.force and read(CHECK)["human_agrees"].astype(str).str.strip().ne("").any():
        raise SystemExit(f"{CHECK.name} already has answers: not overwritten (use --force to replace it)")
    check = make_human_check(read(LLM), args.n, args.seed, exclude=exclude)
    check.to_csv(CHECK, index=False, encoding="utf-8-sig")
    print(f"{len(check)} rows -> {CHECK.name}  (LLM labels: {check['llm_is_relevant'].value_counts().to_dict()})")
    print(check.groupby(["brand", "source_type"]).size().to_string())


if __name__ == "__main__":
    main()
