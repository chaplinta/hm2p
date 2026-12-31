"""The four activity signals of a recording, for scripts that repeat an analysis on each.

``spikes``: CASCADE expected spikes per frame. ``dff``: dF/F0 after the FISSA correction.
``events``: 1 in the frames inside a detected calcium transient, else 0. ``onsets`` (on
request): the number of transients that start in a frame. ``deconv``: dF/F0
deconvolved with a non-negative first-order model (``deconv/compute.py``), read from
``results/main-findings/deconv/{exp_id}.npy`` when that file exists. Suite2p's own deconvolution
is switched off in this pipeline, so the synchronised files hold no deconvolved trace.
"""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np

SIGNALS = ("spikes", "dff", "deconv", "events")
POSITIVE = ("spikes", "deconv", "events", "onsets")  # a ratio of means has a meaning


def deconv_path(root: str | Path, exp_id: str) -> Path:
    """Where the deconvolved traces of a recording are kept."""
    return Path(root) / "results" / "main-findings" / "deconv" / f"{exp_id}.npy"


def event_onsets(h: h5py.File) -> np.ndarray:
    """Number of calcium events that start in each frame, for every ROI: (n_rois, n_frames).

    Unlike the frames inside an event, an onset does not last, so activity in one place does
    not carry over into the next through the decay of the indicator.
    """
    n_rois, n_frames = h["transient_masks"].shape
    out = np.zeros((n_rois, n_frames))
    roi = h["transients/roi"][:].astype(int)
    frame = np.round(h["transients/onset_frame"][:]).astype(int)
    ok = (frame >= 0) & (frame < n_frames) & (roi >= 0) & (roi < n_rois)
    np.add.at(out, (roi[ok], frame[ok]), 1.0)
    return out


def load_signals(
    h: h5py.File,
    root: str | Path,
    exp_id: str,
    rois: np.ndarray | None = None,
    onsets: bool = False,
) -> dict[str, np.ndarray]:
    """Signals of an open sync.h5 as ``{name: (n_rois, n_frames) float array}``.

    ``rois`` selects rows (indices or a boolean mask). ``deconv`` is left out when its file
    does not exist. With ``onsets`` the event onsets (:func:`event_onsets`) are added.
    """
    sel = slice(None) if rois is None else np.asarray(rois)
    out = {
        "spikes": h["spikes"][:][sel].astype(float),
        "dff": h["dff"][:][sel].astype(float),
        "events": (h["transient_masks"][:][sel] > 0).astype(float),
    }
    p = deconv_path(root, exp_id)
    if p.exists():
        out["deconv"] = np.load(p)[sel].astype(float)
    out = {k: out[k] for k in SIGNALS if k in out}
    if onsets:
        out["onsets"] = event_onsets(h)[sel]
    return out
