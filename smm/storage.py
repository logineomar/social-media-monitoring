"""Read and write mentions as JSON Lines (one JSON object per line, UTF-8)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable


def save_jsonl(records: Iterable, path: str | Path) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", encoding="utf-8") as f:
        for r in records:
            d = r.to_dict() if hasattr(r, "to_dict") else r
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
            n += 1
    return n


def load_jsonl(path: str | Path) -> list[dict]:
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_dir(directory: str | Path) -> list[dict]:
    """Load every *.jsonl file in a directory (sorted by name = by time)."""
    records: list[dict] = []
    for p in sorted(Path(directory).glob("*.jsonl")):
        records.extend(load_jsonl(p))
    return records


METRIC_COLUMNS = ["date", "collected_at", "brand", "source", "metric", "detail", "value"]


def append_metrics(rows: list[dict], path: str | Path, collected_at: str) -> int:
    """Append daily volume metrics (one row per brand/source/metric) to a CSV, so the
    file becomes a time series. Written with a BOM once, so Excel shows Arabic."""
    import csv

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with path.open("a", encoding="utf-8-sig" if new else "utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=METRIC_COLUMNS)
        if new:
            w.writeheader()
        for r in rows:
            w.writerow({"date": collected_at[:10], "collected_at": collected_at,
                        **{k: r.get(k, "") for k in METRIC_COLUMNS[2:]}})
    return len(rows)
