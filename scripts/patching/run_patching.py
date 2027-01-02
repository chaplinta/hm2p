#!/usr/bin/env python3
"""Run the patching pipeline: metrics of every cell, optionally statistics and PCA.

Folders are set in ``config/patching.yaml``.

Usage:
    python scripts/patching/run_patching.py                       # every cell
    python scripts/patching/run_patching.py --dry-run             # show what would be read
    python scripts/patching/run_patching.py --animal CAA-1116873  # one animal, nothing saved
    python scripts/patching/run_patching.py --stats               # also statistics and PCA
    python scripts/patching/run_patching.py --config path.yaml    # other folders
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from hm2p.patching.config import load_config  # noqa: E402
from hm2p.patching.run import (  # noqa: E402
    cell_folders,
    load_metadata,
    run_pca_analysis,
    run_pipeline,
    run_statistics,
)

DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "config" / "patching.yaml"


def describe(metadata: pd.DataFrame, config) -> str:
    """One line per cell: which of its folders exist."""
    lines = []
    for _, row in metadata.iterrows():
        status = []
        for name, folder in zip(("ephys", "morphology"), cell_folders(row, config), strict=True):
            found = "none" if folder is None else ("found" if folder.is_dir() else "MISSING")
            status.append(f"{name} {found}")
        lines.append(
            f"cell {row['cell_index']:>2}  {row['animal_id']}  {row['cell_type']:<8}  "
            + "  ".join(status)
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    ap.add_argument("--dry-run", action="store_true", help="list the folders and stop")
    ap.add_argument("--animal", help="only this animal_id; prints the metrics, saves nothing")
    ap.add_argument("--stats", action="store_true", help="also run statistics and PCA")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    config = load_config(args.config)
    metadata = load_metadata(config)
    if args.animal:
        metadata = metadata[metadata["animal_id"] == args.animal]
        if metadata.empty:
            print(f"no cells of animal {args.animal}", file=sys.stderr)
            return 1
    if args.dry_run:
        print(describe(metadata, config))
        return 0

    metrics = run_pipeline(config, metadata, save=args.animal is None)
    if args.animal:
        print(metrics.dropna(axis=1, how="all").to_string(index=False))
        return 0
    if args.stats:
        run_statistics(metrics, config)
        run_pca_analysis(metrics, config)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
