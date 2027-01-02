#!/usr/bin/env python3
# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#     "numpy",
#     "pandas",
#     "tables",
# ]
# ///
"""List training labels that look wrong (exchanged ears, misplaced keypoints, ...).

Reads the label files of the DeepLabCut project; changes nothing. See
``hm2p.pose.label_checks`` for the checks and ``docs/dlc-retraining.md`` for the
labelling guide.

Usage (from the repository root):
    uv run --script scripts/labelling/check_training_labels.py
    uv run --script scripts/labelling/check_training_labels.py --min-failed 2
    uv run --script scripts/labelling/check_training_labels.py --csv label-checks.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from hm2p.pose.label_checks import (  # noqa: E402
    CHECKS,
    check_labels,
    read_label_folder,
    summarise,
)

LABELED_DATA = Path("sourcedata/trackers/dlc/hm2p-retrain-tristan-2026-03-20/labeled-data")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--labeled-data", type=Path, default=LABELED_DATA, help="labeled-data folder")
    ap.add_argument(
        "--min-failed", type=int, default=1, help="list frames that fail this many checks"
    )
    ap.add_argument("--csv", type=Path, help="write the table of all frames to this file")
    args = ap.parse_args(argv)

    table = check_labels(read_label_folder(args.labeled_data))
    print(summarise(table))
    if args.csv is not None:
        table.to_csv(args.csv, index=False)
        print(f"written: {args.csv}")
    for name, rows in table[table["n_failed"] >= args.min_failed].groupby("recording"):
        print(f"\n{name}")
        for _, r in rows.iterrows():
            print(f"  {r['frame']}  {', '.join(c for c in CHECKS if r[c])}")
    return 0 if len(table) else 1


if __name__ == "__main__":
    raise SystemExit(main())
