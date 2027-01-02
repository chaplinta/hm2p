"""ROI classification inference — apply trained XGBoost model to Suite2p outputs.

Loads the XGBoost model from
``sourcedata/trackers/suite2p/roi_classifier_xgb.ubj`` (fitted from the
training table by ``scripts/pipeline/fit_roi_classifier.py``), extracts the
26-feature set from a session's Suite2p outputs, and writes classification
results back into the Suite2p directory.

Outputs
-------
For each session's ``suite2p/plane0/`` directory:

- ``iscell.npy`` — **overwritten** to match the classifier output.
  Column 0: 1.0 for soma, 0.0 for dendrite and artefact.
  Column 1: P(soma) from the classifier.
  This ensures the Suite2p GUI shows only soma as "cells", consistent
  with downstream analysis.
- ``iscell_suite2p.npy`` — the ``iscell.npy`` Suite2p wrote (the verdict of
  the Suite2p classifier file given to the run), copied once before the
  first overwrite so that it is not lost.

- ``roi_class.npy`` — shape ``(n_rois,)``, dtype int8.
  Values: 0 = artefact, 1 = soma, 2 = dendrite.
  This is the primary classification output used by downstream stages.

- ``roi_class_prob.npy`` — shape ``(n_rois, 3)``, dtype float32.
  Columns: [P(artefact), P(soma), P(dendrite)].
  Probabilities from the XGBoost model, for threshold adjustment.

Integration
-----------
Call :func:`classify_session` after Suite2p extraction (end of Stage 1).
The function is self-contained: it loads the model, extracts features,
classifies, and writes outputs.

References
----------
Chen & Guestrin. 2016. "XGBoost: A Scalable Tree Boosting System."
KDD 2016. doi:10.1145/2939672.2939785.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from hm2p.extraction.roi_flags import frames_to_use
from hm2p.extraction.soma_features import FEATURE_COLUMNS, extract_soma_features

log = logging.getLogger(__name__)

# Default paths relative to repo root.
_REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
MODEL_PATH = _REPO_ROOT / "sourcedata" / "trackers" / "suite2p" / "roi_classifier_xgb.ubj"
META_PATH = _REPO_ROOT / "sourcedata" / "trackers" / "suite2p" / "roi_classifier_xgb.json"
MEDIANS_PATH = _REPO_ROOT / "sourcedata" / "trackers" / "suite2p" / "roi_classifier_medians.npy"

SUITE2P_ISCELL_COPY = "iscell_suite2p.npy"

# Label encoding — must match training script.
LABEL_NAMES = ("artefact", "soma", "dend")


def load_model(
    model_path: Path | None = None,
    medians_path: Path | None = None,
) -> tuple[Any, np.ndarray, dict]:
    """Load the trained XGBoost classifier and associated metadata.

    Parameters
    ----------
    model_path : Path or None
        Path to the model file: XGBoost's own format, or a ``.joblib`` pickle
        (earlier models). Defaults to the repo-relative path.
    medians_path : Path or None
        Path to the NaN-fill medians. Defaults to the repo-relative path.

    Returns
    -------
    model : XGBClassifier
    medians : (n_features,) float64 array for NaN filling
    meta : dict with model metadata
    """
    mp = model_path or MODEL_PATH
    mdp = medians_path or MEDIANS_PATH
    mtp = META_PATH if model_path is None else mp.with_suffix(".json")

    if not mp.exists():
        raise FileNotFoundError(f"ROI classifier model not found at {mp}")

    if mp.suffix == ".joblib":
        model = joblib.load(mp)
    else:
        from hm2p.extraction.roi_classifier_fit import load_classifier

        model = load_classifier(mp)
    medians = np.load(mdp)
    meta = {}
    if mtp.exists():
        with open(mtp) as f:
            meta = json.load(f)

    log.info(
        "Loaded ROI classifier from %s (v%s, %d features)",
        mp,
        meta.get("version", "?"),
        len(medians),
    )
    return model, medians, meta


def classify_session(
    plane_dir: Path,
    fps: float,
    model_path: Path | None = None,
    medians_path: Path | None = None,
    neucoeff: float = 0.7,
) -> dict:
    """Classify all ROIs in a Suite2p session directory.

    Reads stat.npy, F.npy, Fneu.npy from ``plane_dir``, extracts features,
    runs the XGBoost classifier, and writes roi_class.npy, roi_class_prob.npy,
    and overwrites iscell.npy.

    Parameters
    ----------
    plane_dir : Path
        Suite2p plane directory (e.g. ``derivatives/.../suite2p/plane0/``).
    fps : float
        Imaging frame rate (Hz), measured from timestamps.h5. Required: the
        time-based features (autocorrelation half-width, event rate, power
        slope) depend on it, and the training data were computed at the true
        imaging rate (~9.6-9.8 Hz). ``ops["fs"]`` is not used because Stage 1
        runs without timestamps.h5 stored 29.97 Hz there.
    model_path : Path or None
        Override model location.
    medians_path : Path or None
        Override medians location.
    neucoeff : float
        Neuropil subtraction coefficient.

    Returns
    -------
    dict with keys:
        "labels" : (n_rois,) int8 array (0=artefact, 1=soma, 2=dend)
        "probs" : (n_rois, 3) float32 array
        "n_soma" : int
        "n_dend" : int
        "n_artefact" : int
    """
    if fps is None or not np.isfinite(fps) or fps <= 0:
        raise ValueError(f"classify_session needs a positive imaging fps, got {fps!r}")

    # Load Suite2p outputs
    stat = list(np.load(plane_dir / "stat.npy", allow_pickle=True))
    F = np.load(plane_dir / "F.npy").astype(np.float32)
    Fneu = np.load(plane_dir / "Fneu.npy").astype(np.float32)

    n_rois = len(stat)
    if n_rois == 0:
        labels = np.array([], dtype=np.int8)
        probs = np.zeros((0, 3), dtype=np.float32)
        _write_outputs(plane_dir, labels, probs)
        return {"labels": labels, "probs": probs, "n_soma": 0, "n_dend": 0, "n_artefact": 0}

    # Load model
    model, medians, meta = load_model(model_path, medians_path)

    # Extract features
    # Frames that later stages leave out must not decide a label either
    ops_path = plane_dir / "ops.npy"
    ops = np.load(ops_path, allow_pickle=True).item() if ops_path.exists() else None
    good = frames_to_use(ops, F.shape[1], fps)
    features = extract_soma_features(stat, F[:, good], Fneu[:, good], fps=fps, neucoeff=neucoeff)

    # Fill NaN with training medians
    medians_series = pd.Series(medians, index=list(FEATURE_COLUMNS))
    features = features.fillna(medians_series)

    # Predict
    probs = model.predict_proba(features.values).astype(np.float32)
    labels = np.argmax(probs, axis=1).astype(np.int8)

    # Write outputs
    _write_outputs(plane_dir, labels, probs)

    n_soma = int((labels == 1).sum())
    n_dend = int((labels == 2).sum())
    n_artefact = int((labels == 0).sum())

    log.info(
        "Classified %d ROIs in %s: %d soma, %d dend, %d artefact",
        n_rois,
        plane_dir.name,
        n_soma,
        n_dend,
        n_artefact,
    )

    return {
        "labels": labels,
        "probs": probs,
        "n_soma": n_soma,
        "n_dend": n_dend,
        "n_artefact": n_artefact,
    }


def _write_outputs(
    plane_dir: Path,
    labels: np.ndarray,
    probs: np.ndarray,
) -> None:
    """Write classification outputs to the Suite2p plane directory."""
    n_rois = len(labels)

    # Keep what Suite2p wrote (the verdict of its own classifier file) before the
    # first overwrite. Once roi_class.npy exists, iscell.npy is this module's.
    iscell_path, kept = plane_dir / "iscell.npy", plane_dir / SUITE2P_ISCELL_COPY
    if iscell_path.exists() and not kept.exists() and not (plane_dir / "roi_class.npy").exists():
        np.save(kept, np.load(iscell_path))

    # roi_class.npy — primary output
    np.save(plane_dir / "roi_class.npy", labels)

    # roi_class_prob.npy — probabilities for threshold adjustment
    np.save(plane_dir / "roi_class_prob.npy", probs)

    # iscell.npy — overwrite to match classifier (soma = cell)
    iscell = np.zeros((n_rois, 2), dtype=np.float64)
    iscell[:, 0] = (labels == 1).astype(np.float64)  # soma = 1, else 0
    if probs.shape[0] > 0:
        iscell[:, 1] = probs[:, 1]  # P(soma) as probability
    np.save(plane_dir / "iscell.npy", iscell)

    log.info("Wrote roi_class.npy, roi_class_prob.npy, iscell.npy to %s", plane_dir)
