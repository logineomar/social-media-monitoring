"""Freeze data/processed/ and data/labelled/ into data/snapshots/<YYYY-MM-DD>/ with manifest.json.

    python scripts/freeze_snapshot.py                      # today's date (UTC)
    python scripts/freeze_snapshot.py --date 2026-12-21
    python scripts/freeze_snapshot.py --verify data/snapshots/2026-12-21

Run preprocess.py and the label scripts first, and commit the code, so the manifest's git
commit matches the code that made the data. Only the CSVs and manifest.json are committed
(.jsonl copies are gitignored: same data, and they would double the repo size).
"""
from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from smm.config import ROOT  # noqa: E402
from smm.snapshot import freeze, verify_snapshot  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--date", default=datetime.now(timezone.utc).strftime("%Y-%m-%d"))
    ap.add_argument("--out", default=None, help="folder to write to (default data/snapshots/<date>)")
    ap.add_argument("--force", action="store_true", help="replace an existing snapshot")
    ap.add_argument("--verify", default=None, help="check the hashes of an existing snapshot")
    args = ap.parse_args()

    if args.verify:
        result = verify_snapshot(Path(args.verify))
        for rel, status in result.items():
            print(f"  {status:<8} {rel}")
        bad = [r for r, s in result.items() if s != "ok"]
        raise SystemExit(f"{len(bad)} file(s) differ from the manifest" if bad else 0)

    out = Path(args.out) if args.out else ROOT / "data" / "snapshots" / args.date
    m = freeze(ROOT, out, force=args.force)
    print(f"Snapshot {out}  (git {m['git']['commit'][:7]}"
          f"{', UNCOMMITTED CHANGES' if m['git']['uncommitted_changes'] else ''})")
    for rel, e in m["files"].items():
        print(f"  {rel:<45} {e.get('rows', ''):>7} rows  {e['bytes'] / 1e6:6.1f} MB  {e['sha256'][:12]}")
    if m["git"]["uncommitted_changes"]:
        print("WARNING: commit your code first, so the snapshot points at the code that made it.")
    if m["too_big_for_github"]:
        print(f"WARNING: over 90 MB, GitHub refuses 100 MB: {m['too_big_for_github']}")


if __name__ == "__main__":
    main()
