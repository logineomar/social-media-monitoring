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
