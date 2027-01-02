"""Fit the ROI classifier from its training tables, or check the stored model against a refit.

    python scripts/pipeline/fit_roi_classifier.py                 # fit and write the model files
    python scripts/pipeline/fit_roi_classifier.py --check         # refit and compare with the stored model
    python scripts/pipeline/fit_roi_classifier.py --build-table <Dropbox>/hm2p/s2p   # rebuild the table first

Three tables in ``sourcedata/trackers/suite2p/`` hold 26 features and a label
per ROI: ``roi_classifier_training.csv`` (legacy Suite2p runs, legacy labels),
``roi_classifier_training_reviewed.csv`` (run of 2026-12-13, reviewed labels)
and ``roi_classifier_training_reviewed_2026-12-18.csv`` (run of 2026-12-18,
reviewed labels).
``--build-table`` recomputes the first from the legacy folder (read-only);
without it the committed tables are used and no Suite2p files are needed.

The fit is described in :mod:`hm2p.extraction.roi_classifier_fit`.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from hm2p.extraction import roi_classifier_fit as fit  # noqa: E402

MODEL_DIR = REPO / "sourcedata" / "trackers" / "suite2p"
TABLES = [MODEL_DIR / name for name in fit.TABLE_FILES]

log = logging.getLogger("hm2p.fit_roi_classifier")


def build_table(root: Path, table: Path) -> None:
    """Recompute the training table from the legacy Suite2p folder."""
    from hm2p.extraction.roi_training_data import load_all_sessions

    features, labels, sessions = load_all_sessions(root)
    fit.write_training_table(features, labels, sessions, table)
    log.info("wrote %s (%d ROIs, %d sessions)", table, len(labels), len(set(sessions)))


def check(tables: list[Path], model_dir: Path) -> int:
    """Refit from the tables and compare with the stored model; 0 if the labels agree."""
    import numpy as np

    for table in tables:
        if fit.checksum_matches(table) is False:
            print(f"{table} does not have the checksum recorded beside it")
            return 1
    features, labels, _ = fit.read_training_tables(tables)
    stored = fit.load_classifier(model_dir / fit.MODEL_FILE)
    medians_stored = np.load(model_dir / fit.MEDIANS_FILE)
    model, medians = fit.fit_classifier(features, labels)
    diff = fit.compare_probabilities(
        fit.predict_labels(stored, features, medians_stored),
        fit.predict_labels(model, features, medians),
    )
    med = float(np.abs(medians - medians_stored).max())
    print(
        f"refit against stored model on {diff['n']} rows: {diff['labels_differ']} labels differ, "
        f"largest probability difference {diff['max_abs_diff']:.2e}; "
        f"largest median difference {med:.2e}"
    )
    return 0 if diff["labels_differ"] == 0 and med == 0 else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--table", type=Path, nargs="+", default=TABLES)
    ap.add_argument("--model-dir", type=Path, default=MODEL_DIR)
    ap.add_argument("--build-table", type=Path, metavar="LEGACY_S2P_ROOT")
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    if args.build_table:
        build_table(args.build_table, args.table[0])
    if args.check:
        return check(args.table, args.model_dir)
    features, labels, _ = fit.read_training_tables(args.table)
    model, medians = fit.fit_classifier(features, labels)
    meta = fit.save_classifier(model, medians, args.model_dir, labels, table_paths=args.table)
    log.info(
        "fitted on %d ROIs %s; wrote %s",
        meta["n_training_rois"],
        meta["class_counts"],
        args.model_dir / fit.MODEL_FILE,
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
