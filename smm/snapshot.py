"""Frozen data snapshots (task 1).

data/processed/ changes every night (the scheduled collection), so final experiments must use a
frozen copy: data/snapshots/<YYYY-MM-DD>/ with the same files plus manifest.json:
  - SHA-256 of every file: anyone can check their copy is identical (verify_snapshot)
  - rows and columns of every CSV, and row counts per brand / source / language (mentions)
    or per brand / language / label / split (labelled sets)
  - the git commit the snapshot was taken at, and whether there were uncommitted changes
"""
from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

GITHUB_LIMIT_BYTES = 100 * 1024 * 1024      # GitHub refuses files of 100 MB or more
WARN_BYTES = 90 * 1024 * 1024
COUNT_BY = ["brand", "source", "source_type", "lang", "label", "split"]


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):    # 1 MB at a time: big files fit in memory
            h.update(block)
    return h.hexdigest()


def git_state(root: Path) -> dict:
    def run(*args: str) -> str:
        try:
            return subprocess.run(["git", *args], cwd=root, capture_output=True, text=True,
                                  check=True).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return ""
    return {"commit": run("rev-parse", "HEAD"), "branch": run("rev-parse", "--abbrev-ref", "HEAD"),
            "uncommitted_changes": bool(run("status", "--porcelain"))}


def describe_csv(path: Path) -> dict:
    df = pd.read_csv(path, encoding="utf-8-sig", low_memory=False)
    info = {"rows": len(df), "columns": list(df.columns), "counts": {}}
    for col in COUNT_BY:
        if col in df.columns:
            info["counts"][col] = {str(k): int(v) for k, v in df[col].value_counts(dropna=False).items()}
    if {"brand", "source", "lang"} <= set(df.columns):
        info["counts"]["brand/source/lang"] = {
            "/".join(map(str, k)): int(v) for k, v in df.groupby(["brand", "source", "lang"]).size().items()}
    return info


def freeze(root: Path, out_dir: Path, sources: tuple[str, ...] = ("data/processed", "data/labelled"),
           force: bool = False) -> dict:
    """Copy every file of the source folders into out_dir/<folder name>/ and write
    out_dir/manifest.json. Refuses to overwrite an existing snapshot unless force=True."""
    if out_dir.exists() and any(out_dir.iterdir()) and not force:
        raise FileExistsError(f"{out_dir} already exists: a snapshot is frozen, use --force to replace it")
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = {"created_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
                "git": git_state(root), "files": {}, "too_big_for_github": []}
    for folder in sources:
        for src in sorted((root / folder).glob("*")):
            if not src.is_file() or src.name.startswith("."):
                continue
            rel = f"{Path(folder).name}/{src.name}"
            dst = out_dir / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            entry = {"bytes": dst.stat().st_size, "sha256": sha256_of(dst)}
            if dst.suffix == ".csv":
                entry.update(describe_csv(dst))
            elif dst.suffix == ".jsonl":
                with dst.open(encoding="utf-8") as f:
                    entry["rows"] = sum(1 for line in f if line.strip())
            if entry["bytes"] >= WARN_BYTES:
                manifest["too_big_for_github"].append(rel)
            manifest["files"][rel] = entry
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False),
                                           encoding="utf-8")
    return manifest


def verify_snapshot(snapshot_dir: Path) -> dict:
    """Recompute every hash. Returns {file: "ok" | "changed" | "missing"}."""
    manifest = json.loads((snapshot_dir / "manifest.json").read_text(encoding="utf-8"))
    out = {}
    for rel, entry in manifest["files"].items():
        p = snapshot_dir / rel
        out[rel] = "missing" if not p.exists() else "ok" if sha256_of(p) == entry["sha256"] else "changed"
    return out
