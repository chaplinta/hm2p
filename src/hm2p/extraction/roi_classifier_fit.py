"""Fit the ROI classifier (soma / dendrite / artefact) from its training table.

The training data are three tables of 26 features and a label per ROI in
``sourcedata/trackers/suite2p/``, so the model can be fitted again without the
Suite2p files:

- ``roi_classifier_training.csv``: the ROIs of the legacy Suite2p runs with
  the labels of the legacy curation: an ROI accepted in the soma run is soma,
  one accepted in the dendrite run is dendrite, the others are artefact
  (:mod:`hm2p.extraction.roi_training_data`).
- ``roi_classifier_training_reviewed.csv``: the 4,347 ROIs of the Suite2p run
  of 2026-12-13 with the labels of the review of 2026-12-16, in which every
  ROI was looked at.
- ``roi_classifier_training_reviewed_2026-12-18.csv``: the 4,561 ROIs of the
  Suite2p run of 2026-12-18 (scan lines brought into line first). An ROI that
  is the same structure as one of the run of 2026-12-13 (mask overlap of 0.5
  or more and trace correlation of 0.9 or more) has that ROI's reviewed
  label; the other 1,366 ROIs were looked at on 2026-12-18.

The rows are examples to learn from. No ROI is looked up by its number when a
run is classified, so a new Suite2p run, with other ROIs, is labelled by the
same model in the same way.

The fit is the one that produced the model of June 2026
(``scripts/save_champion_model.py`` of that time): every row of the table,
missing values replaced by the column medians, sample weights that give the
three classes equal total weight, the hyperparameters found by the search of
June 2026, and a fixed seed. One thread is used so that the result does not
depend on the number of cores.

The model is stored in XGBoost's own format, which later XGBoost versions
read; a pickled model is tied to the library version that wrote it.

References
----------
Chen & Guestrin. 2016. "XGBoost: A Scalable Tree Boosting System."
KDD 2016. doi:10.1145/2939672.2939785. https://github.com/dmlc/xgboost
"""

from __future__ import annotations

import hashlib
import json
import platform
from collections.abc import Sequence
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from hm2p.extraction.soma_features import FEATURE_COLUMNS

FIT_SEED = 42
N_CLASSES = 3
LABEL_NAMES = ("artefact", "soma", "dend")
TABLE_KEYS = ("session", "roi", "label")
TABLE_FILES = (
    "roi_classifier_training.csv",
    "roi_classifier_training_reviewed.csv",
    "roi_classifier_training_reviewed_2026-12-18.csv",
)
MODEL_FILE = "roi_classifier_xgb.ubj"
META_FILE = "roi_classifier_xgb.json"
MEDIANS_FILE = "roi_classifier_medians.npy"
CHECKSUM_SUFFIX = ".sha256"
VERSION_PACKAGES = ("xgboost", "numpy", "scipy", "pandas", "scikit-learn", "scikit-image")

# Hyperparameters found by the search of June 2026 (Optuna, 50 trials, 5-fold
# cross-validation on a random 80 % of the table). The script of the search,
# scripts/train_roi_classifier.py, is in git at the tag pre-step-cleanup-scripts.
BEST_PARAMS: dict[str, Any] = {
    "n_estimators": 245,
    "max_depth": 7,
    "learning_rate": 0.176,
    "min_child_weight": 1,
    "subsample": 0.993,
    "colsample_bytree": 0.851,
    "gamma": 0.868,
    "reg_alpha": 5.04e-6,
    "reg_lambda": 7.70e-8,
}
# Scores of that search on its held-out 20 % (one random split; ROIs of one
# session are on both sides of it, so these are optimistic).
SEARCH_SCORES: dict[str, float] = {
    "test_f1_macro_from_split": 0.826,
    "test_f1_dend_from_split": 0.691,
}


def write_training_table(
    features: pd.DataFrame, labels: np.ndarray, sessions: np.ndarray, path: Path
) -> Path:
    """Write the training table: session, ROI index within the session, label, features."""
    labels = np.asarray(labels)
    sessions = np.asarray(sessions)
    if not (len(features) == len(labels) == len(sessions)):
        raise ValueError("features, labels and sessions differ in length")
    table = features[list(FEATURE_COLUMNS)].reset_index(drop=True).copy()
    roi = pd.Series(sessions).groupby(pd.Series(sessions), sort=False).cumcount().to_numpy()
    table.insert(0, "label", labels.astype(np.int64))
    table.insert(0, "roi", roi)
    table.insert(0, "session", sessions)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # 17 significant digits: every float64 value is read back exactly
    table.to_csv(path, index=False, float_format="%.17g", lineterminator="\n")
    return path


def read_training_table(path: Path) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Features, labels and session ids of the training table.

    Raises
    ------
    ValueError
        If a column is missing or a label is not 0, 1 or 2.
    """
    # round_trip: the default parser can be off by one unit in the last place
    table = pd.read_csv(path, dtype={"session": str}, float_precision="round_trip")
    missing = [c for c in (*TABLE_KEYS, *FEATURE_COLUMNS) if c not in table.columns]
    if missing:
        raise ValueError(f"training table {path} lacks columns: {missing}")
    labels = table["label"].to_numpy(dtype=np.int64)
    if not np.isin(labels, np.arange(N_CLASSES)).all():
        raise ValueError(f"training table {path} has labels outside 0..{N_CLASSES - 1}")
    return table[list(FEATURE_COLUMNS)], labels, table["session"].to_numpy()


def read_training_tables(paths: Sequence[Path]) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Several training tables one below the other (see :func:`read_training_table`)."""
    parts = [read_training_table(p) for p in paths]
    if not parts:
        raise ValueError("no training table given")
    return (
        pd.concat([p[0] for p in parts], ignore_index=True),
        np.concatenate([p[1] for p in parts]),
        np.concatenate([p[2] for p in parts]),
    )


def file_sha256(path: Path) -> str:
    """SHA-256 of a file's bytes (hex)."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_checksum(path: Path) -> Path:
    """Write ``<file>.sha256`` beside *path* (``<hex>  <name>``, as ``shasum`` does)."""
    path = Path(path)
    out = path.with_name(path.name + CHECKSUM_SUFFIX)
    out.write_text(f"{file_sha256(path)}  {path.name}\n")
    return out


def checksum_matches(path: Path) -> bool | None:
    """Whether *path* has the checksum recorded beside it; None without a record."""
    path = Path(path)
    record = path.with_name(path.name + CHECKSUM_SUFFIX)
    if not record.exists():
        return None
    return record.read_text().split()[0] == file_sha256(path)


def balanced_sample_weights(labels: np.ndarray) -> np.ndarray:
    """Weight per row such that every class present has the same total weight.

    ``n_rows / (N_CLASSES * rows of the class)``, as in the fit of June 2026.
    """
    labels = np.asarray(labels, dtype=np.int64)
    counts = np.bincount(labels, minlength=N_CLASSES).astype(np.float64)
    with np.errstate(divide="ignore"):
        per_class = len(labels) / (N_CLASSES * counts)
    return per_class[labels]


def fit_classifier(
    features: pd.DataFrame,
    labels: np.ndarray,
    params: dict[str, Any] | None = None,
    seed: int = FIT_SEED,
) -> tuple[Any, np.ndarray]:
    """Fit the classifier on every row of *features*.

    Returns
    -------
    model : xgboost.XGBClassifier
    medians : (n_features,) float64
        Column medians used for missing values, at fit time and at inference.
    """
    from xgboost import XGBClassifier

    labels = np.asarray(labels, dtype=np.int64)
    x = features[list(FEATURE_COLUMNS)]
    medians = x.median()
    model = XGBClassifier(
        **(BEST_PARAMS if params is None else params),
        objective="multi:softmax",
        num_class=N_CLASSES,
        eval_metric="mlogloss",
        random_state=seed,
        n_jobs=1,
    )
    model.fit(x.fillna(medians).to_numpy(), labels, sample_weight=balanced_sample_weights(labels))
    return model, medians.to_numpy(dtype=np.float64)


def predict_labels(model: Any, features: pd.DataFrame, medians: np.ndarray) -> np.ndarray:
    """Class probabilities ``(n, 3)`` of *model* for a feature table."""
    fill = pd.Series(medians, index=list(FEATURE_COLUMNS))
    x = features[list(FEATURE_COLUMNS)].fillna(fill).to_numpy()
    return np.asarray(model.predict_proba(x), dtype=np.float64)


def compare_probabilities(a: np.ndarray, b: np.ndarray) -> dict[str, float | int]:
    """How far two sets of class probabilities for the same rows differ."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f"shapes differ: {a.shape} and {b.shape}")
    if a.size == 0:
        return {"n": 0, "labels_differ": 0, "max_abs_diff": 0.0}
    return {
        "n": int(a.shape[0]),
        "labels_differ": int((a.argmax(axis=1) != b.argmax(axis=1)).sum()),
        "max_abs_diff": float(np.abs(a - b).max()),
    }


def library_versions() -> dict[str, str]:
    """Versions of the packages the features and the fit depend on."""
    out = {"python": platform.python_version(), "platform": platform.platform()}
    for name in VERSION_PACKAGES:
        try:
            out[name] = version(name)
        except PackageNotFoundError:
            out[name] = "not installed"
    return out


def save_classifier(
    model: Any,
    medians: np.ndarray,
    out_dir: Path,
    labels: np.ndarray,
    table_paths: Sequence[Path] = (),
    params: dict[str, Any] | None = None,
    seed: int = FIT_SEED,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Write the model (XGBoost format), the medians and the metadata; returns the metadata."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    labels = np.asarray(labels, dtype=np.int64)
    counts = np.bincount(labels, minlength=N_CLASSES)
    model.save_model(out_dir / MODEL_FILE)
    for table in table_paths:
        write_checksum(table)
    np.save(out_dir / MEDIANS_FILE, np.asarray(medians, dtype=np.float64))
    meta: dict[str, Any] = {
        "version": "3.0",
        "model_type": "XGBClassifier",
        "model_file": MODEL_FILE,
        "n_features": len(FEATURE_COLUMNS),
        "feature_names": list(FEATURE_COLUMNS),
        "label_names": list(LABEL_NAMES),
        "label_encoding": {name: i for i, name in enumerate(LABEL_NAMES)},
        "n_training_rois": int(len(labels)),
        "class_counts": {name: int(counts[i]) for i, name in enumerate(LABEL_NAMES)},
        "best_params": dict(BEST_PARAMS if params is None else params),
        "fit": {
            "rows": "all rows of the training tables",
            "sample_weights": "n_rows / (3 * rows of the class)",
            "seed": int(seed),
            "threads": 1,
        },
        # the checksum of each table is in a file beside it (write_checksum)
        "training_tables": [Path(t).name for t in table_paths],
        "library_versions": library_versions(),
        **SEARCH_SCORES,
    }
    meta.update(extra or {})
    (out_dir / META_FILE).write_text(json.dumps(meta, indent=2) + "\n")
    return meta


def load_classifier(model_path: Path) -> Any:
    """A classifier saved by :func:`save_classifier`."""
    from xgboost import XGBClassifier

    model = XGBClassifier()
    model.load_model(model_path)
    return model
