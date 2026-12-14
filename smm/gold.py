"""A hand-labelled "gold" set to measure the relevance filter (rules) and the GRU (task 6).

Sampling:
  - only from the VAL and TEST splits, so the GRU (trained on the train split) has never seen a
    gold row; gold rows and their video/story groups are also removed from val before early
    stopping (the test split alone has no rejected YouTube comments: they come from 13 videos);
  - kept rows (mentions.csv), rejected rows (rejected.csv) and hard negatives
    (relevance_hard_negatives.csv) sampled separately, each
    stratified by brand x source x language: every group gets a share proportional to its size,
    and at least `min_per_stratum` rows (if it has that many), so small groups such as Arabic
    news are not left out;
  - fixed seed, rows shuffled, and the rule's decision NOT in the files to label (blind
    labelling): it goes to a separate key file;
  - (original plan) two annotators: A labels all rows, B labels 100 of them in a separate file.

Labelling as done (change of plan, 10 Dec 2026): the LLM assistant labelled all 300 rows blind
(relevance_gold_LLM.csv), and a human checked a random sample of 50 of them
(relevance_gold_human_check.csv: human_agrees = 1 / 0 / blank). The reference label is the LLM
label, replaced by the human's label where the human disagreed (reference_labels below).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

STRATA = ["brand", "source", "lang"]
LABEL_COLUMNS = ["gold_id", "annotator", "brand", "source_type", "lang", "context_title", "text",
                 "is_relevant", "notes"]
KEY_COLUMNS = ["gold_id", "origin", "overlap", "id", "split_group", "brand", "source", "source_type",
               "lang", "split", "rule_keep", "relevance_basis", "matched_exclusion", "text_clean"]
HUMAN_CHECK_COLUMNS = ["gold_id", "brand", "source_type", "lang", "context_title", "text",
                       "llm_is_relevant", "llm_notes", "human_agrees", "notes"]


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


def stratified_sample(df: pd.DataFrame, n: int, seed: int, min_per_stratum: int = 2,
                      max_per_group: int | None = None) -> pd.DataFrame:
    """n rows, shared between strata in proportion to their size in the FULL data. If
    max_per_group is given, rows are then drawn from a pool with at most that many rows per
    video / story (split_group); a stratum that is short after capping gives what it has, and
    the gap is filled at random from the rest of the pool."""
    df = df.sort_values("id").reset_index(drop=True)          # same result whatever the file order
    counts = allocate(df.groupby(STRATA).size(), n, min_per_stratum)
    pool = cap_groups(df, max_per_group, seed) if max_per_group else df
    rng = np.random.default_rng(seed)
    parts = []
    for key, k in counts.items():
        group = pool[(pool[STRATA] == pd.Series(key, index=STRATA)).all(axis=1)]
        k = min(int(k), len(group))
        if k:
            parts.append(group.iloc[np.sort(rng.choice(len(group), size=k, replace=False))])
    sample = pd.concat(parts, ignore_index=True) if parts else df.head(0)
    # Top up: strata that were short after capping leave a gap, filled at random from the rest
    # of the capped pool, so the sample still has n rows when the pool has enough.
    rest = pool[~pool["id"].isin(sample["id"])]
    missing = min(n - len(sample), len(rest))
    if missing > 0:
        extra = rest.iloc[np.sort(rng.choice(len(rest), size=missing, replace=False))]
        sample = pd.concat([sample, extra], ignore_index=True)
    return sample


def cap_groups(df: pd.DataFrame, max_per_group: int, seed: int) -> pd.DataFrame:
    """Keep at most max_per_group random rows of each split_group (fixed seed, order-independent)."""
    df = df.sort_values("id").reset_index(drop=True)
    rng = np.random.default_rng(seed)
    keep = []
    for _, idx in df.groupby("split_group", sort=True).indices.items():
        keep.extend(idx if len(idx) <= max_per_group else rng.choice(idx, max_per_group, replace=False))
    return df.loc[sorted(keep)]


def make_gold_sample(kept: pd.DataFrame, rejected: pd.DataFrame, hard: pd.DataFrame | None = None,
                     n_kept: int = 170, n_rejected: int = 90, n_hard: int = 40, n_overlap: int = 100,
                     seed: int = 42, splits: tuple = ("val", "test"), min_per_stratum: int = 2,
                     max_per_group: int = 15, max_per_group_kept: int = 30) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """-> (file for annotator A, file for annotator B, key file), joined by gold_id.

    A labels every sampled row; B labels n_overlap of them (stratified by origin and brand, in
    another order), so Cohen's kappa can be measured. Neither file shows the rule's decision.
    At most max_per_group rows (max_per_group_kept for kept rows, which come from many more
    videos) come from one video / news story (split_group), so one popular video cannot fill the
    sample; a lower cap for kept rows would leave mostly app reviews, the easiest cases.
    """
    kept = kept[kept["split"].isin(splits)].assign(origin="kept", rule_keep=1, matched_exclusion=False)
    rejected = rejected[rejected["split"].isin(splits)].assign(origin="rejected", rule_keep=0,
                                                                relevance_basis="")
    parts = [stratified_sample(kept, n_kept, seed, min_per_stratum, max_per_group_kept),
             stratified_sample(rejected, n_rejected, seed + 1, min_per_stratum, max_per_group)]
    if hard is not None and n_hard:
        hard = hard[hard["split"].isin(splits)].assign(origin="hard_negative", relevance_basis="",
                                                       matched_exclusion=False)
        parts.append(stratified_sample(hard, n_hard, seed + 2, min_per_stratum, max_per_group))
    sample = pd.concat(parts, ignore_index=True)
    sample = sample.sample(frac=1, random_state=seed).reset_index(drop=True)   # mix the origins
    sample["gold_id"] = [f"g{i:04d}" for i in range(1, len(sample) + 1)]
    # Context for the labeller: comments/replies show the video title, news/reviews nothing extra.
    sample["context_title"] = sample["title"].where(sample["source_type"].isin(["comment", "reply"]), "")
    sample["text"] = sample["text_raw"]
    sample["is_relevant"] = ""
    sample["notes"] = ""

    # Overlap for Cohen's kappa: the same share of every origin x brand group.
    rng = np.random.default_rng(seed + 3)
    groups = sample.groupby(["origin", "brand"]).size()
    take = allocate(groups, n_overlap, min_per_stratum=1)
    overlap = []
    for (origin, brand), k in take.items():
        ids = sample.loc[(sample["origin"] == origin) & (sample["brand"] == brand), "gold_id"].to_numpy()
        overlap.extend(rng.choice(ids, size=int(k), replace=False))
    sample["overlap"] = sample["gold_id"].isin(overlap)

    file_a = sample.assign(annotator="A")[LABEL_COLUMNS]
    file_b = (sample[sample["overlap"]].sample(frac=1, random_state=seed + 4)
              .assign(annotator="B")[LABEL_COLUMNS])
    return file_a, file_b, sample[KEY_COLUMNS]


def read_labels(label_file: pd.DataFrame, key_file: pd.DataFrame) -> pd.DataFrame:
    """Join the filled-in labels with the key. Rows without a 0/1 label are dropped."""
    lab = label_file[["gold_id", "is_relevant"]].copy()
    lab["is_relevant"] = pd.to_numeric(lab["is_relevant"].astype(str).str.strip(), errors="coerce")
    lab = lab[lab["is_relevant"].isin([0, 1])].astype({"is_relevant": int})
    return key_file.merge(lab, on="gold_id", how="inner")


# ---- LLM labels checked by a human -----------------------------------------------------------

def _as_label(values: pd.Series) -> pd.Series:
    """'1' / '0' / 1 / 0.0 -> 1 / 0; anything else (blank, 'x') -> NaN."""
    out = pd.to_numeric(values.astype(str).str.strip(), errors="coerce")
    return out.where(out.isin([0, 1]))


def make_human_check(llm: pd.DataFrame, n: int = 50, seed: int = 42, exclude=()) -> pd.DataFrame:
    """A random sample (fixed seed) of n rows the LLM labelled 0 or 1, for a human to check.
    Rows the LLM left blank (could not decide) are not sampled: there is no label to agree with.
    `exclude`: gold_ids already checked in an earlier round, never sampled again."""
    labelled = llm[_as_label(llm["is_relevant"]).notna() & ~llm["gold_id"].isin(set(exclude))]
    rows = labelled.sample(n=min(n, len(labelled)), random_state=seed).sort_values("gold_id")
    out = rows.rename(columns={"is_relevant": "llm_is_relevant", "notes": "llm_notes"})
    return out.assign(human_agrees="", notes="")[HUMAN_CHECK_COLUMNS].reset_index(drop=True)


def _checked(check: pd.DataFrame) -> pd.DataFrame:
    c = check[["gold_id", "llm_is_relevant", "human_agrees", "notes"]].copy()
    c["llm"] = _as_label(c["llm_is_relevant"])
    c["agrees"] = _as_label(c["human_agrees"])
    c = c[c["llm"].notna() & c["agrees"].notna()].astype({"llm": int, "agrees": int})
    c["human"] = np.where(c["agrees"] == 1, c["llm"], 1 - c["llm"])     # binary: disagree = the other label
    return c


def reference_labels(llm: pd.DataFrame, check=None) -> pd.DataFrame:
    """gold_id, is_relevant, label_source. The LLM label, replaced by the human's label on the rows
    the human disagreed with. `check` is one check file or a list of them (one per round); the
    human's label is absolute (the check file's own LLM label, flipped if the human disagreed), so a
    round-1 check still applies after the LLM relabels. label_source: llm / llm_confirmed_by_human / human_correction.
    Rows without a label (LLM blank) are dropped."""
    ref = llm[["gold_id"]].assign(is_relevant=_as_label(llm["is_relevant"]), label_source="llm")
    if isinstance(check, (list, tuple)):          # several check rounds: later rounds win
        check = pd.concat([c for c in check if c is not None], ignore_index=True) if any(
            c is not None for c in check) else None
        if check is not None:
            check = check.drop_duplicates("gold_id", keep="last")
    if check is not None and len(check):
        c = _checked(check).set_index("gold_id")
        human = ref["gold_id"].map(c["human"])
        agrees = ref["gold_id"].map(c["agrees"])
        ref["is_relevant"] = human.where(human.notna(), ref["is_relevant"])
        ref.loc[agrees == 1, "label_source"] = "llm_confirmed_by_human"
        ref.loc[agrees == 0, "label_source"] = "human_correction"
    ref = ref[ref["is_relevant"].notna()]
    return ref.astype({"is_relevant": int}).reset_index(drop=True)


def llm_human_agreement(check: pd.DataFrame) -> dict:
    """On the checked rows: how often the human agreed with the LLM, and Cohen's kappa between
    the LLM's labels and the human's (where disagreeing on a 0/1 label means the other label)."""
    from smm.metrics import cohens_kappa

    total = len(check)
    c = _checked(check)
    result = {"rows_in_check_file": total, "checked": len(c), "unsure_or_blank": total - len(c),
              "agree": int((c["agrees"] == 1).sum()), "disagree": int((c["agrees"] == 0).sum())}
    result["agreement_rate"] = round(result["agree"] / len(c), 4) if len(c) else None
    result["cohens_kappa_llm_vs_human"] = cohens_kappa(c["llm"].tolist(), c["human"].tolist()) if len(c) else None
    result["disagreements"] = c[c["agrees"] == 0][["gold_id", "llm", "human", "notes"]].to_dict("records")
    return result
