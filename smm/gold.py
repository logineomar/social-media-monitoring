"""A hand-labelled "gold" set to measure the relevance filter (rules) and the GRU (task 6).

Sampling:
  - only from the TEST split, so the GRU (trained on the train split) has never seen a gold row;
  - kept rows (mentions.csv) and rejected rows (rejected.csv) sampled separately, each
    stratified by brand x source x language: every group gets a share proportional to its size,
    and at least `min_per_stratum` rows (if it has that many), so small groups such as Arabic
    news are not left out;
  - fixed seed, rows shuffled, and the rule's decision NOT in the file to label (blind
    labelling): it goes to a separate key file.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

STRATA = ["brand", "source", "lang"]
LABEL_COLUMNS = ["gold_id", "brand", "source_type", "lang", "context_title", "text", "is_relevant", "notes"]
KEY_COLUMNS = ["gold_id", "id", "brand", "source", "source_type", "lang", "split", "rule_keep",
               "relevance_basis", "matched_exclusion", "text_clean"]


def allocate(sizes: pd.Series, n: int, min_per_stratum: int = 2) -> pd.Series:
    """How many rows to take from each stratum: proportional to its size (largest remainder
    rounding so the total is exactly n), but at least min(min_per_stratum, size)."""
    n = min(n, int(sizes.sum()))
    floor = np.minimum(sizes, min_per_stratum)
    rest = n - int(floor.sum())
    if rest <= 0:                                    # n too small for the minimum: smallest first
        out = pd.Series(0, index=sizes.index)
        for k in sizes.sort_values().index[:n]:
            out[k] = 1
        return out
    room = sizes - floor
    exact = room / room.sum() * rest
    take = np.floor(exact).astype(int)
    left = rest - int(take.sum())
    order = (exact - take).sort_values(ascending=False, kind="stable").index
    for k in order[:left]:
        take[k] += 1
    return (floor + np.minimum(take, room)).astype(int)


def stratified_sample(df: pd.DataFrame, n: int, seed: int, min_per_stratum: int = 2) -> pd.DataFrame:
    df = df.sort_values("id").reset_index(drop=True)          # same result whatever the file order
    sizes = df.groupby(STRATA).size()
    counts = allocate(sizes, n, min_per_stratum)
    rng = np.random.default_rng(seed)
    parts = []
    for key, k in counts.items():
        if k:
            group = df[(df[STRATA] == pd.Series(key, index=STRATA)).all(axis=1)]
            parts.append(group.iloc[np.sort(rng.choice(len(group), size=k, replace=False))])
    return pd.concat(parts, ignore_index=True) if parts else df.head(0)


def make_gold_sample(kept: pd.DataFrame, rejected: pd.DataFrame, n_kept: int = 300,
                     n_rejected: int = 200, seed: int = 42, split: str = "test",
                     min_per_stratum: int = 2) -> tuple[pd.DataFrame, pd.DataFrame]:
    """-> (file to label, key file). Both share gold_id."""
    kept = kept[kept["split"] == split].assign(rule_keep=1, matched_exclusion=False)
    rejected = rejected[rejected["split"] == split].assign(rule_keep=0, relevance_basis="")
    sample = pd.concat([stratified_sample(kept, n_kept, seed, min_per_stratum),
                        stratified_sample(rejected, n_rejected, seed + 1, min_per_stratum)],
                       ignore_index=True)
    sample = sample.sample(frac=1, random_state=seed).reset_index(drop=True)   # mix kept and rejected
    sample["gold_id"] = [f"g{i:04d}" for i in range(1, len(sample) + 1)]
    # Context for the labeller: comments/replies show the video title, news/reviews nothing extra.
    sample["context_title"] = sample["title"].where(sample["source_type"].isin(["comment", "reply"]), "")
    sample["text"] = sample["text_raw"]
    sample["is_relevant"] = ""
    sample["notes"] = ""
    return sample[LABEL_COLUMNS], sample[KEY_COLUMNS]


def read_labels(label_file: pd.DataFrame, key_file: pd.DataFrame) -> pd.DataFrame:
    """Join the filled-in labels with the key. Rows without a 0/1 label are dropped."""
    lab = label_file[["gold_id", "is_relevant"]].copy()
    lab["is_relevant"] = pd.to_numeric(lab["is_relevant"].astype(str).str.strip(), errors="coerce")
    lab = lab[lab["is_relevant"].isin([0, 1])].astype({"is_relevant": int})
    return key_file.merge(lab, on="gold_id", how="inner")
