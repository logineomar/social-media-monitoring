"""Build the labelled Skytrax review set for the sentiment model (see smm/labelled.py).

Usage:
    python prepare_skytrax.py

Downloads the Skytrax airline reviews (once, to data/external/skytrax/), keeps Emirates,
Qatar Airways and Etihad, cleans the text with the project pipeline, adds labels and a fixed
train/val/test split (val = stratified 15% of train, seed 42), and writes data/labelled/skytrax_reviews.csv.
"""
from __future__ import annotations

import pandas as pd
import requests

from smm.config import ROOT
from smm.labelled import SKYTRAX_URL, add_validation_split, check_splits, prepare_skytrax


def main() -> None:
    raw_path = ROOT / "data" / "external" / "skytrax" / "airline.csv"
    if not raw_path.exists():
        raw_path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading {SKYTRAX_URL}")
        r = requests.get(SKYTRAX_URL, timeout=120)
        r.raise_for_status()
        raw_path.write_bytes(r.content)

    df = add_validation_split(prepare_skytrax(pd.read_csv(raw_path)))
    problems = check_splits(df)
    if any(problems.values()):
        raise SystemExit(f"Split problem, nothing saved: {problems}")
    out = ROOT / "data" / "labelled" / "skytrax_reviews.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False, encoding="utf-8-sig")

    print(f"Saved {len(df)} labelled reviews -> {out.relative_to(ROOT)}")
    print(pd.crosstab([df["brand"], df["split"]], df["label"], margins=True).to_string())


if __name__ == "__main__":
    main()
