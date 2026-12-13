"""Build data/model_ready/ for the RNN / LSTM / GRU models and the Transformers.

    python scripts/build_model_data.py                                   # from data/processed + data/labelled
    python scripts/build_model_data.py --source data/snapshots/2026-12-21   # from a frozen snapshot

For each dataset, data/model_ready/<name>/ gets:
    vocab.json  index -> token, built on the train split only (<pad>=0, <unk>=1, min_freq 2)
    data.npz    per split: <split>_x (n, max_len) int32, <split>_lengths, <split>_ids, labels
    text.csv    plain text + labels + split, for Transformers (they use their own tokenizer)
    info.json   max_len and why, vocab size, rows / unknown-word rate / truncated texts per
                split, and the SHA-256 of the input file
Datasets:
    skytrax   labelled Skytrax reviews: label (3 classes) and label_binary          -> MI
    appstore  labelled app-store reviews (stars), Arabic + English: label (3 classes) -> MI
    mentions  all clean mentions, no labels (copies of a text in an earlier split left out
              of val/test)                                                           -> MT
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from smm.config import ROOT  # noqa: E402
from smm.datasets import LABELS_3, build_dataset  # noqa: E402
from smm.snapshot import sha256_of  # noqa: E402


def read_csv(path: Path) -> pd.DataFrame:
    # keep_default_na=False: a review that says "NA" or "null" stays text, not a missing value
    return pd.read_csv(path, encoding="utf-8-sig", keep_default_na=False, low_memory=False)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", default=str(ROOT / "data"),
                    help="folder with processed/ and labelled/ (data/ or a snapshot)")
    ap.add_argument("--out", default=str(ROOT / "data" / "model_ready"))
    args = ap.parse_args()
    src, out = Path(args.source), Path(args.out)

    jobs = {
        "skytrax": (src / "labelled" / "skytrax_reviews.csv",
                    {"label": ("label", LABELS_3), "label_binary": ("label_binary", None)},
                    ("brand", "lang", "overall_rating"), None),
        "appstore": (src / "labelled" / "appstore_reviews_labelled.csv",
                     {"label": ("label", LABELS_3)}, ("brand", "source", "lang", "rating", "country"), None),
        "mentions": (src / "processed" / "mentions.csv", None,
                     ("brand", "source", "source_type", "lang", "created_at", "split_group",
                      "pos_nouns", "pos_noun_phrases", "low_content", "low_content_reason"),
                     lambda d: d[~d["text_in_earlier_split"].astype(str).eq("True")]),
    }
    for name, (path, labels, keep, row_filter) in jobs.items():
        df = read_csv(path)
        if row_filter is not None:
            df = row_filter(df)
        info = build_dataset(df, out / name, label_columns=labels, keep_columns=keep)
        info["source_file"] = {"path": str(path.relative_to(ROOT) if path.is_relative_to(ROOT) else path),
                               "sha256": sha256_of(path)}
        (out / name / "info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
        print(f"{name:<9} max_len={info['max_len']:<4} vocab={info['vocab_size']:<6} " + "  ".join(
            f"{s}={v['rows']} (unk {v['unk_rate']:.1%}, cut {v['truncated']})" for s, v in info["splits"].items()))


if __name__ == "__main__":
    main()
