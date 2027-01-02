"""Stage 1 — run Suite2p on raw TIFF stacks.

Wraps ``suite2p.run_s2p()`` to produce the standard plane0/ output directory
containing F.npy, Fneu.npy, iscell.npy, stat.npy, and ops.npy.

Suite2p 1.0+ API: ``run_s2p(db=..., settings=...)``.

Settings
--------
The settings are those of the legacy pipeline: the file
``sourcedata/trackers/suite2p/ops_default.npy`` plus the values that the
legacy code set on top of it (``hm2p-analysis/utils/s2p.py``,
``create_ops_std``; :data:`LEGACY_CODE_OVERRIDES`). The legacy pipeline ran
Suite2p 0.12.0 with a flat ``ops`` dictionary; :func:`legacy_settings` maps
each value to the nested settings of Suite2p 1.1 according to what the value
did in 0.12.0, not by its name (see that function for the cases where the
two differ). This is the profile ``"legacy"`` and the default.

The profile ``"2026-10"`` holds the settings of the runs of October 2026
(Suite2p 1.1.0), which were written by hand and differ from the legacy ones
in the decay time, the registration block size and shift limit, two-step
registration, denoising before detection, the number of binned frames and
the neuropil size. It is kept so that those runs can be repeated.

Detection is activity-based (``sparsery``) in both profiles. Earlier versions
of this module set ``detection.anatomical_only = 2`` and described a Cellpose
anatomical prior; Suite2p 1.1 has no such setting (Cellpose is selected with
``detection.algorithm = "cellpose"``), so that value had no effect and
Cellpose never ran.

Suite2p is an optional dependency (GPU recommended). Install via:
    pip install suite2p
    # or conda install -c conda-forge suite2p

References:
    Pachitariu et al. 2017. "Suite2p: beyond 10,000 neurons with standard
    two-photon microscopy." bioRxiv. doi:10.1101/061507.
    https://github.com/MouseLand/suite2p
"""

from __future__ import annotations

import logging
import shutil
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[3]
LEGACY_OPS_FILE = REPO_ROOT / "sourcedata" / "trackers" / "suite2p" / "ops_default.npy"
LEGACY_CLASSIFIER_FILE = REPO_ROOT / "sourcedata" / "trackers" / "suite2p" / "classifier_soma.npy"

SETTINGS_PROFILES: tuple[str, ...] = ("legacy", "2026-10")
DEFAULT_PROFILE = "legacy"

# Values the legacy code set on top of ops_default.npy for the soma run
# (hm2p-analysis/utils/s2p.py:create_ops_std and hm2p-analysis/proc/proc_s2p.py).
# ``fs`` was set per session there and is set per session here as well.
LEGACY_CODE_OVERRIDES: dict[str, Any] = {
    "tau": 0.7,  # "GCaMP7f tau is 0.7"
    "do_bidiphase": False,
    "preclassify": 0.0,
    "do_registration": True,
    "batch_size": 10000,
    "maxregshift": 0.3,
    "two_step_registration": True,
    "keep_movie_raw": True,
    "reg_tif": True,
    "nonrigid": True,
    "block_size": [32, 32],
    "maxregshiftNR": 5,
    "sparse_mode": True,
    "spatial_scale": 0,
    "denoise": True,
    "connected": True,
    "max_overlap": 0.75,
    "smooth_masks": True,
    "max_iterations": 100,
    "nbinned": 20000,
    "allow_overlap": False,
    "min_neuropil_pixels": 100,
    "use_builtin_classifier": False,
}

# Legacy values that are not carried over, and why.
LEGACY_NOT_APPLIED: dict[str, str] = {
    "spatial_taper": "used only for one-photon registration in 0.12 (1Preg); for two-photon "
    "data the edge taper was 3 * smooth_sigma, which is set instead",
    "1Preg": "one-photon registration, off",
    "spatial_hp_reg": "one-photon registration only",
    "pre_smooth": "one-photon registration only",
    "batch_size": "frames per registration batch: affects speed and memory, not the result",
    "reg_tif": "writes registered TIFFs, an extra output that no stage reads",
    "fs": "set per session from timestamps.h5",
    "spikedetect": "deconvolution is off; Stage 4 infers spikes",
    "delete_bin": "set by this module (the binary is deleted unless a caller keeps it)",
    "use_builtin_classifier": "set together with the classifier file",
}

# Legacy keys with nothing to set in Suite2p 1.1 for this pipeline: paths and file
# handling, second channel, multi-plane and one-photon options, deconvolution
# baseline (deconvolution is off), and keys Suite2p 0.12 did not read for
# two-photon sparse detection.
LEGACY_NO_COUNTERPART: tuple[str, ...] = (
    "align_by_chan", "aspect", "baseline", "bidi_corrected", "bruker", "chan2_thres",
    "combined", "do_registration", "fast_disk", "force_sktiff", "frames_include",
    "functional_chan", "h5py", "h5py_key", "look_one_level_down", "mesoscan", "move_bin",
    "multiplane_parallel", "nchannels", "nplanes", "pad_fft", "prctile_baseline",
    "reg_tif_chan2", "roidetect", "save_NWB", "save_folder", "save_mat", "save_path0",
    "sig_baseline", "spatial_hp", "subfolders", "suite2p_version", "win_baseline",
)  # fmt: skip

# Legacy keys that :func:`legacy_settings` reads.
LEGACY_MAPPED: tuple[str, ...] = (
    "tau", "diameter", "nimg_init", "maxregshift", "do_bidiphase", "bidiphase", "nonrigid",
    "maxregshiftNR", "block_size", "smooth_sigma_time", "smooth_sigma", "th_badframes",
    "snr_thresh", "subpixel", "two_step_registration", "sparse_mode", "denoise", "nbinned",
    "high_pass", "threshold_scaling", "max_overlap", "spatial_hp_detect", "spatial_scale",
    "max_iterations", "connected", "smooth_masks", "preclassify", "neucoeff",
    "inner_neuropil_radius", "min_neuropil_pixels", "allow_overlap", "keep_movie_raw",
)  # fmt: skip

# Settings of the runs of October 2026 (profile "2026-10"), as stored in
# settings.npy of those runs, where they differ from the Suite2p defaults.
OCTOBER_2026_SETTINGS: dict[str, Any] = {
    "diameter": [12.0, 12.0],
    "registration": {
        "nonrigid": True,
        "block_size": (96, 96),
        "batch_size": 100,
        "maxregshift": 0.15,
        "smooth_sigma": 1.15,
        "th_badframes": 1.0,
        "subpixel": 10,
    },
    "detection": {
        "threshold_scaling": 1.0,
        "max_overlap": 0.75,
        "sparsery_settings": {"highpass_neuropil": 25},
    },
    "extraction": {
        "batch_size": 500,
        "neuropil_extract": True,
        "neuropil_coefficient": 0.7,
        "inner_neuropil_radius": 2,
        "min_neuropil_pixels": 350,
        "allow_overlap": False,
    },
    "classification": {"use_builtin_classifier": True},
}

# GCaMP indicator → GCaMP decay time constant (seconds).
# Used to set Suite2p's tau parameter, which affects temporal filtering of
# ROI detection statistics. Mismatched tau biases detection toward slower or
# faster transients. Values from Zhang et al. 2023.
#
# Reference:
#   Zhang et al. 2023. "Fast and sensitive GCaMP calcium indicators for
#   imaging neural populations." Nature 615:884–891.
#   doi:10.1038/s41586-023-05828-9
INDICATOR_TAU: dict[str, float] = {
    "GCaMP6f": 0.4,
    "GCaMP6s": 1.5,
    "GCaMP7f": 1.0,
    "GCaMP8s": 0.7,
    "GCaMP8m": 0.4,
    "GCaMP8f": 0.2,
}

_INDICATOR_TAU_DEFAULT: float = 1.0


def tau_for_indicator(indicator: str) -> float:
    """Return the Suite2p tau decay constant (s) for a GCaMP indicator name.

    Unknown indicators fall back to ``1.0`` s with a logged warning.

    Args:
        indicator: GCaMP indicator name, e.g. ``"GCaMP6f"``.

    Returns:
        Decay time constant in seconds.

    References:
        Zhang et al. 2023. "Fast and sensitive GCaMP calcium indicators for
        imaging neural populations." Nature 615:884–891.
        doi:10.1038/s41586-023-05828-9
    """
    if indicator in INDICATOR_TAU:
        return INDICATOR_TAU[indicator]
    log.warning(
        "Unknown GCaMP indicator %r — using default tau=%.1f s. "
        "Add to INDICATOR_TAU in extraction/run_suite2p.py if this is a new indicator.",
        indicator,
        _INDICATOR_TAU_DEFAULT,
    )
    return _INDICATOR_TAU_DEFAULT


def fps_from_timestamps(timestamps_h5: Path) -> float:
    """Compute imaging frame rate from a Stage 0 timestamps.h5 file.

    Computes ``1 / median(diff(frame_times_imaging))`` from the timestamps
    file.

    There is no fallback value: an earlier version returned 29.97 Hz when the
    file was missing, and the EC2 Stage 1 run then gave Suite2p and the ROI
    classifier 29.97 Hz for ~9.7 Hz imaging. A missing or unreadable file now
    raises, so the caller has to supply the rate.

    Args:
        timestamps_h5: Path to Stage 0 timestamps file.

    Returns:
        Measured imaging frame rate in Hz.

    Raises:
        FileNotFoundError: if ``timestamps_h5`` does not exist.
        ValueError: if ``frame_times_imaging`` is missing or has < 2 entries.
    """
    import numpy as np

    from hm2p.io.hdf5 import read_h5

    if not timestamps_h5.exists():
        raise FileNotFoundError(
            f"timestamps.h5 not found at {timestamps_h5}; run Stage 0 or pass fps explicitly."
        )
    ts = read_h5(timestamps_h5)
    frame_times = ts.get("frame_times_imaging")
    if frame_times is None or len(frame_times) < 2:
        raise ValueError(f"frame_times_imaging missing or has < 2 entries in {timestamps_h5}")
    # Median ISI estimator: ``1 / median(diff(frame_times))``. Avoids the
    # Jensen-inequality bias of ``mean(1 / diff)`` and is robust to single
    # dropped or duplicated frames. Matches ``hm2p.calcium.run`` (single
    # source of truth for fps across Stage 1 and Stage 4).
    fps = float(1.0 / np.median(np.diff(frame_times)))
    log.info(
        "Measured imaging fps=%.4f Hz from %s (%d frames)",
        fps,
        timestamps_h5,
        len(frame_times),
    )
    return fps


def load_legacy_ops(path: Path | None = None) -> dict[str, Any]:
    """The legacy ``ops`` dictionary: the file, then the legacy code's overrides.

    Args:
        path: The ops file; ``sourcedata/trackers/suite2p/ops_default.npy`` of
            the repository when None.

    Raises:
        FileNotFoundError: if the file does not exist. There is no fallback
            to other values.
    """
    import numpy as np

    path = LEGACY_OPS_FILE if path is None else Path(path)
    if not path.exists():
        raise FileNotFoundError(f"legacy Suite2p ops file not found: {path}")
    ops = dict(np.load(path, allow_pickle=True).item())  # noqa: S301 - file of this repository
    ops.update(LEGACY_CODE_OVERRIDES)
    return ops


def legacy_settings(ops: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Suite2p 1.1 settings and db values equivalent to a legacy ``ops`` dictionary.

    Each value is placed where Suite2p 1.1 reads the quantity that the legacy
    key controlled in Suite2p 0.12.0. Keys with the same name and meaning are
    copied. The others:

    - ``nbinned`` -> ``detection.nbins``; ``high_pass`` ->
      ``detection.highpass_time``; ``spatial_hp_detect`` ->
      ``detection.sparsery_settings.highpass_neuropil``; ``neucoeff`` ->
      ``extraction.neuropil_coefficient``.
    - ``sparse_mode`` True -> ``detection.algorithm = "sparsery"`` (False ->
      ``"sourcery"``).
    - ``max_iterations``: sparse detection in 0.12 ran at most ``250 *
      max_iterations`` iterations, one ROI each ->
      ``detection.sparsery_settings.max_ROIs``.
    - ``denoise``: 0.12 denoised the binned movie in blocks of half the
      registration block size -> ``detection.denoise`` and
      ``detection.block_size``.
    - ``spatial_taper`` is not copied: for two-photon data 0.12 tapered the
      edges with ``3 * smooth_sigma``, which is what
      ``registration.spatial_taper`` is set to.
    - ``keep_movie_raw`` is a db value in 1.1; two-step registration needs it.

    Values listed in :data:`LEGACY_NOT_APPLIED` are left out.

    Returns:
        ``(settings, db)``: nested overrides for ``default_settings()`` of
        Suite2p 1.1 and values for its ``db``.

    Raises:
        KeyError: if a key the mapping needs is absent from ``ops``.
    """
    block = [int(v) for v in ops["block_size"]]
    smooth_sigma = float(ops["smooth_sigma"])
    denoise = bool(ops["denoise"])
    detection: dict[str, Any] = {
        "algorithm": "sparsery" if ops["sparse_mode"] else "sourcery",
        "denoise": denoise,
        "nbins": int(ops["nbinned"]),
        "highpass_time": int(ops["high_pass"]),
        "threshold_scaling": float(ops["threshold_scaling"]),
        "max_overlap": float(ops["max_overlap"]),
        "sparsery_settings": {
            "highpass_neuropil": int(ops["spatial_hp_detect"]),
            "spatial_scale": int(ops["spatial_scale"]),
            "max_ROIs": 250 * int(ops["max_iterations"]),
        },
        "sourcery_settings": {
            "connected": bool(ops["connected"]),
            "max_iterations": int(ops["max_iterations"]),
            "smooth_masks": bool(ops["smooth_masks"]),
        },
    }
    if denoise:
        detection["block_size"] = (block[0] // 2, block[1] // 2)
    settings: dict[str, Any] = {
        "tau": float(ops["tau"]),
        "diameter": [float(ops["diameter"]), float(ops["diameter"])],
        "registration": {
            "nimg_init": int(ops["nimg_init"]),
            "maxregshift": float(ops["maxregshift"]),
            "do_bidiphase": bool(ops["do_bidiphase"]),
            "bidiphase": float(ops["bidiphase"]),
            "nonrigid": bool(ops["nonrigid"]),
            "maxregshiftNR": int(ops["maxregshiftNR"]),
            "block_size": (block[0], block[1]),
            "smooth_sigma_time": float(ops["smooth_sigma_time"]),
            "smooth_sigma": smooth_sigma,
            "spatial_taper": 3.0 * smooth_sigma,
            "th_badframes": float(ops["th_badframes"]),
            "snr_thresh": float(ops["snr_thresh"]),
            "subpixel": int(ops["subpixel"]),
            "two_step_registration": bool(ops["two_step_registration"]),
        },
        "detection": detection,
        "classification": {"preclassify": float(ops["preclassify"])},
        "extraction": {
            "neuropil_coefficient": float(ops["neucoeff"]),
            "inner_neuropil_radius": int(ops["inner_neuropil_radius"]),
            "min_neuropil_pixels": int(ops["min_neuropil_pixels"]),
            "allow_overlap": bool(ops["allow_overlap"]),
        },
    }
    db = {"keep_movie_raw": bool(ops["keep_movie_raw"])}
    return settings, db


def profile_db(
    profile: str = DEFAULT_PROFILE, legacy_ops: Mapping[str, Any] | None = None
) -> dict:
    """Values for Suite2p's ``db`` that a settings profile needs (beyond the paths)."""
    _check_profile(profile)
    if profile == "legacy":
        return legacy_settings(load_legacy_ops() if legacy_ops is None else legacy_ops)[1]
    return {}


def _check_profile(profile: str) -> None:
    if profile not in SETTINGS_PROFILES:
        raise ValueError(f"unknown settings profile {profile!r}; one of {SETTINGS_PROFILES}")


def default_settings(
    fps: float = 9.6,
    tau: float | None = None,
    classifier_path: Path | None = None,
    profile: str = DEFAULT_PROFILE,
    legacy_ops: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Suite2p settings for hm2p single-plane GCaMP imaging.

    Starts from Suite2p's defaults, switches deconvolution off (Stage 4
    infers spikes) and deletes the registered binary after the run, then
    applies a profile:

    - ``"legacy"`` (default): the legacy ops file and the legacy code's
      overrides, through :func:`legacy_settings`. The decay time is the
      legacy value (0.7 s) for every session, as in the legacy pipeline. The
      legacy soma classifier file is used if it is in the repository.
    - ``"2026-10"``: the settings of the runs of October 2026
      (:data:`OCTOBER_2026_SETTINGS`), with Suite2p's builtin classifier.

    The ROI classifier of this pipeline replaces Suite2p's cell labels after
    the run in either case (``run_suite2p``).

    Args:
        fps: Imaging frame rate in Hz, from ``fps_from_timestamps()``.
        tau: Decay time in seconds. None takes the profile's value (legacy:
            from the ops; ``"2026-10"``: 1.0).
        classifier_path: Suite2p classifier file; None takes the profile's.
        profile: ``"legacy"`` or ``"2026-10"``.
        legacy_ops: Legacy ops dictionary to use instead of the file (tests).

    Returns:
        Settings for ``suite2p.run_s2p(settings=...)``. Without Suite2p
        installed, only ``fs`` and ``tau``.

    Raises:
        ValueError: for an unknown profile.
        FileNotFoundError: if the legacy ops file is needed and absent.
    """
    _check_profile(profile)
    over: dict[str, Any]
    if profile == "legacy":
        over = legacy_settings(load_legacy_ops() if legacy_ops is None else legacy_ops)[0]
        if classifier_path is None and LEGACY_CLASSIFIER_FILE.exists():
            classifier_path = LEGACY_CLASSIFIER_FILE
    else:
        over = {
            k: (dict(v) if isinstance(v, dict) else v) for k, v in OCTOBER_2026_SETTINGS.items()
        }
        over["tau"] = _INDICATOR_TAU_DEFAULT
    if tau is not None:
        over["tau"] = float(tau)

    try:
        from suite2p import default_settings as s2p_defaults
    except ImportError:
        return {"fs": fps, "tau": over["tau"]}

    settings = s2p_defaults()
    settings["fs"] = fps
    settings["run"]["do_deconvolution"] = False  # CASCADE handles spikes in Stage 4
    settings["io"]["delete_bin"] = True
    _deep_update(settings, over)

    if classifier_path is not None and Path(classifier_path).exists():
        settings["classification"]["classifier_path"] = str(Path(classifier_path).resolve())
        settings["classification"]["use_builtin_classifier"] = False
        log.info("Using Suite2p classifier file: %s", classifier_path)
    else:
        settings["classification"]["use_builtin_classifier"] = True
        log.info("Using Suite2p builtin classifier")
    return settings


# Keep backward-compatible alias
def default_ops(fps: float = 9.6, tau: float | None = None) -> dict[str, Any]:
    """Return default ops dict (backward-compatible alias for default_settings)."""
    return default_settings(fps=fps, tau=tau)


def parse_frame_ranges(text: str | None) -> list[tuple[int, int]]:
    """Frame ranges of the ``bad_2p_frames`` column of ``experiments.csv``.

    The column holds ranges ``first-end`` separated by ``;``, where ``end``
    is one past the last bad frame (``"16840-18000"`` in a session of 18,000
    frames marks frames 16840 to 17999). An empty cell or ``"?"`` gives no
    range.

    Raises:
        ValueError: for text that is not of this form, or a range whose end
            is not above its start.
    """
    out: list[tuple[int, int]] = []
    for part in (text or "").replace(",", ";").split(";"):
        part = part.strip()
        if not part or part == "?":
            continue
        pieces = part.split("-")
        if len(pieces) != 2 or not all(x.strip().isdigit() for x in pieces):
            raise ValueError(f"not a frame range: {part!r}")
        a, b = int(pieces[0]), int(pieces[1])
        if b <= a:
            raise ValueError(f"empty frame range: {part!r}")
        out.append((a, b))
    return out


def write_bad_frames(
    tiff_dir: Path, ranges: Iterable[tuple[int, int]], n_frames: int | None = None
) -> int:
    """Write ``bad_frames.npy`` beside the TIFFs for Suite2p; returns the frame count.

    Suite2p reads that file from the data folder and leaves the frames out
    when it estimates the cropping, makes the second reference image and
    bins the movie for detection, as the legacy pipeline had it do. Nothing
    is written, and a file left there is removed, when there is no bad frame.

    Args:
        tiff_dir: Folder with the session's TIFFs (Suite2p's ``data_path``).
        ranges: ``(first, end)`` pairs, ``end`` exclusive.
        n_frames: Frames in the movie when known; indices at or above it are
            dropped (Suite2p would fail on them).
    """
    import numpy as np

    path = Path(tiff_dir) / "bad_frames.npy"
    parts = [np.arange(a, b) for a, b in ranges]
    idx = np.unique(np.concatenate(parts)) if parts else np.empty(0, dtype=np.int64)
    if n_frames is not None:
        idx = idx[idx < n_frames]
    if idx.size == 0:
        path.unlink(missing_ok=True)
        return 0
    np.save(path, idx.astype(np.int64))
    return int(idx.size)


STAGE1_RECORD = "hm2p_stage1.json"


def write_stage1_record(
    plane0: Path,
    profile: str,
    fps: float,
    tau: float,
    bad_frames: Iterable[tuple[int, int]] | None,
    scan_line_offsets: dict[str, float] | None = None,
) -> Path:
    """Write ``hm2p_stage1.json`` beside the Suite2p outputs.

    It records what this module decided for the run and Suite2p does not
    store in a form that can be given back to it: the settings profile, the
    bad-frame ranges and the scan-line offsets (None: lines not realigned).
    Stage 4 reads it when it registers the movie again.
    """
    import json

    ranges = [[int(a), int(b)] for a, b in (bad_frames or [])]
    record = {
        "profile": profile,
        "fs": float(fps),
        "tau": float(tau),
        "bad_frame_ranges": ranges,
        "scan_line_offsets": scan_line_offsets,
        "legacy_ops_file": LEGACY_OPS_FILE.name if profile == "legacy" else None,
    }
    path = Path(plane0) / STAGE1_RECORD
    path.write_text(json.dumps(record, indent=2))
    return path


def read_stage1_record(plane0: Path) -> dict[str, Any]:
    """The record of :func:`write_stage1_record`, or that of the runs before it existed.

    Outputs without the file were made with the profile ``"2026-10"`` and
    without a bad-frame list.
    """
    import json

    path = Path(plane0) / STAGE1_RECORD
    if not path.exists():
        return {"profile": "2026-10", "bad_frame_ranges": [], "legacy_ops_file": None}
    return dict(json.loads(path.read_text()))


def _patch_sparsedetect_mode_bug() -> None:
    """Patch Suite2p 1.0 bug where scipy.stats.mode returns an ndarray.

    ``estimate_spatial_scale`` calls ``mode(..., keepdims=True)`` which returns
    a numpy array. Downstream code does ``int(3 * 2**scale)`` which fails on
    arrays with more than 0 dimensions. This wraps ``find_best_scale`` to
    ensure ``scale`` is always a Python int.
    """
    try:
        import suite2p.detection.sparsedetect as sd
    except ImportError:
        return

    if getattr(sd.find_best_scale, "_hm2p_patched", False):
        return

    import numpy as np

    _orig = sd.find_best_scale

    def _patched(I, spatial_scale):  # noqa: ANN001, ANN202, E741, N803
        scale, mode = _orig(I, spatial_scale)
        if isinstance(scale, np.ndarray):
            scale = int(scale.item())
        return scale, mode

    _patched._hm2p_patched = True  # type: ignore[attr-defined]
    sd.find_best_scale = _patched


def _deep_update(base: dict, overrides: dict) -> dict:
    """Recursively merge overrides into base dict."""
    for key, val in overrides.items():
        if isinstance(val, dict) and isinstance(base.get(key), dict):
            _deep_update(base[key], val)
        else:
            base[key] = val
    return base


def run_suite2p(
    tiff_dir: Path,
    output_dir: Path,
    ops_overrides: dict[str, Any] | None = None,
    fps: float | None = None,
    timestamps_h5: Path | None = None,
    indicator: str | None = None,
    profile: str = DEFAULT_PROFILE,
    bad_frames: Iterable[tuple[int, int]] | None = None,
    align_scan_lines: bool = False,
) -> Path:
    """Run Suite2p on a directory of TIFF stacks.

    The frame rate comes from ``timestamps_h5`` per session. The other
    settings come from the profile (see :func:`default_settings`): the legacy
    ops file and overrides by default.

    Args:
        tiff_dir: Directory containing raw TIFF imaging files (*_XYT.tif).
        output_dir: Directory where Suite2p output (plane0/) will be written.
            Suite2p creates its own subdirectories under this path.
        ops_overrides: Optional dict of Suite2p settings applied last. Can
            contain nested keys matching the Suite2p 1.1 settings structure.
        fps: Imaging frame rate (Hz). When ``None`` (default), the rate is
            computed from ``timestamps_h5`` via ``fps_from_timestamps()``.
        timestamps_h5: Path to the Stage 0 timestamps file. Ignored when
            ``fps`` is supplied explicitly.
        indicator: GCaMP indicator name, used only by the profile
            ``"2026-10"`` to look up the decay time (``"GCaMP6s"`` when
            None, as in the runs of October 2026). The legacy profile takes
            the decay time from the legacy ops for every session.
        profile: Settings profile, ``"legacy"`` (default) or ``"2026-10"``.
        bad_frames: ``(first, end)`` frame ranges, ``end`` exclusive, from
            the ``bad_2p_frames`` column (:func:`parse_frame_ranges`). They
            are written to ``bad_frames.npy`` in ``tiff_dir`` for Suite2p.
            None leaves the folder as it is.
        align_scan_lines: Bring alternate scan lines back into line before
            Suite2p reads the movie (:mod:`hm2p.extraction.scan_lines`). The
            realigned copy is written under ``output_dir`` and removed after
            the run; the raw files are not changed.

    Returns:
        Path to the suite2p output directory containing plane0/.

    Raises:
        ImportError: If suite2p is not installed.
        FileNotFoundError: If ``tiff_dir`` does not exist or has no TIFFs.
        RuntimeError: If Suite2p fails during processing.
    """
    _check_profile(profile)
    if not tiff_dir.exists():
        raise FileNotFoundError(f"TIFF directory not found: {tiff_dir}")

    tiff_files = sorted(tiff_dir.glob("*.tif")) + sorted(tiff_dir.glob("*.tiff"))
    if not tiff_files:
        raise FileNotFoundError(f"No TIFF files found in {tiff_dir}")

    try:
        import suite2p
    except ImportError as exc:
        raise ImportError(
            "suite2p is not installed. "
            "Install via: pip install suite2p (GPU recommended)\n"
            "See: https://suite2p.readthedocs.io/"
        ) from exc

    # Resolve fps from timestamps.h5 when not explicitly supplied.
    if fps is None:
        if timestamps_h5 is None:
            raise ValueError("run_suite2p needs fps or timestamps_h5 (no default frame rate)")
        fps = fps_from_timestamps(timestamps_h5)

    # The legacy profile carries its own decay time; "2026-10" looks it up.
    tau = None if profile == "legacy" else tau_for_indicator(indicator or "GCaMP6s")

    # Patch Suite2p 1.0 bug: scipy.stats.mode returns an array, not a scalar,
    # causing int() to fail in sparsedetect.sparsery. Fixed upstream in
    # https://github.com/MouseLand/suite2p — remove once suite2p >1.0.0.1.
    _patch_sparsedetect_mode_bug()

    # Build settings (Suite2p 1.0 API)
    settings = default_settings(fps=fps, tau=tau, profile=profile)
    if ops_overrides:
        _deep_update(settings, ops_overrides)

    line_offsets = None
    raw_copy = output_dir / "scan_lines"
    if align_scan_lines:
        from hm2p.extraction.scan_lines import realign_tiff

        if len(tiff_files) != 1:
            # frame numbers, and with them the scan direction, run through one file
            raise ValueError(f"align_scan_lines needs one TIFF, found {len(tiff_files)}")
        line_offsets = realign_tiff(tiff_files[0], raw_copy / tiff_files[0].name)
        tiff_dir = raw_copy

    n_bad = 0
    bad_ranges = None if bad_frames is None else [(int(a), int(b)) for a, b in bad_frames]
    if bad_ranges is not None:
        n_bad = write_bad_frames(tiff_dir, bad_ranges)

    # db dict — input/output paths, and what the profile needs
    db = {
        "data_path": [str(tiff_dir)],
        "save_path0": str(output_dir),
        "nplanes": 1,
        "nchannels": 1,
    }
    db.update(profile_db(profile))
    if not settings.get("run", {}).get("do_registration", 1):
        # With keep_movie_raw Suite2p writes the frames to the raw binary and fills the
        # registered binary during registration. Without registration the registered
        # binary would stay empty and detection would find nothing.
        db["keep_movie_raw"] = False

    output_dir.mkdir(parents=True, exist_ok=True)

    log.info(
        "Running Suite2p (profile=%s, fs=%.4f Hz, tau=%.2f s, %d TIFFs, %d bad frames)...",
        profile,
        fps,
        settings["tau"],
        len(tiff_files),
        n_bad,
    )
    suite2p.run_s2p(db=db, settings=settings)
    if align_scan_lines:
        shutil.rmtree(raw_copy, ignore_errors=True)

    # Suite2p writes output to save_path0/suite2p/plane0/
    suite2p_dir = output_dir / "suite2p"
    plane0 = suite2p_dir / "plane0"

    if not plane0.exists():
        raise RuntimeError(
            f"Suite2p completed but plane0 directory not found at {plane0}. "
            "Check Suite2p logs for errors."
        )

    # Verify required output files
    for name in ("F.npy", "Fneu.npy", "iscell.npy", "stat.npy", "ops.npy"):
        if not (plane0 / name).exists():
            raise RuntimeError(f"Suite2p output file missing: {plane0 / name}")

    write_stage1_record(plane0, profile, fps, settings["tau"], bad_ranges, line_offsets)

    # Compute max projection from the registered binary while it's still on disk.
    # Suite2p only stores meanImg and meanImgE (enhanced mean), not a true max.
    _compute_max_projection(plane0)

    # Run the 3-way ROI classifier (soma/dend/artefact) on the detected ROIs.
    # This overwrites iscell.npy so only soma appear as "cells" in the Suite2p
    # GUI and downstream stages, and writes roi_class.npy + roi_class_prob.npy.
    from hm2p.extraction.roi_classify import classify_session

    # No silent skip: a missing model or a classification error raises, so a
    # session is never passed on without roi_class.npy (the EC2 Stage 1 run of
    # 2026-06 skipped classification here because the model was not found).
    result = classify_session(plane0, fps=fps)
    log.info(
        "ROI classification: %d soma, %d dend, %d artefact",
        result["n_soma"],
        result["n_dend"],
        result["n_artefact"],
    )

    # Flags on the ROIs (doubtful soma, pieces of one cell, units) and the mask of
    # frames to leave out downstream; labels and ROIs are not changed.
    from hm2p.extraction.roi_flags import flag_session

    counts = flag_session(plane0, fps=fps)
    log.info("ROI flags: %s", counts)

    log.info("Suite2p complete. Output: %s", suite2p_dir)
    return suite2p_dir


def _compute_max_projection(plane0: Path) -> None:
    """Compute max projection from Suite2p's registered binary and save to ops.

    Reads data.bin in chunks to avoid loading the entire movie into memory.
    Saves as ops["max_proj"] in ops.npy.
    """
    import numpy as np

    ops_path = plane0 / "ops.npy"
    bin_path = plane0 / "data.bin"

    if not bin_path.exists() or not ops_path.exists():
        log.warning("Cannot compute max projection: missing data.bin or ops.npy")
        return

    try:
        ops = np.load(ops_path, allow_pickle=True).item()
        ly = ops.get("Ly", 0)
        lx = ops.get("Lx", 0)
        if ly == 0 or lx == 0:
            log.warning("Cannot compute max projection: Ly/Lx not in ops")
            return

        # data.bin uses cropped dimensions (yrange/xrange), not full Ly×Lx
        yrange = ops.get("yrange", [0, ly])
        xrange = ops.get("xrange", [0, lx])
        crop_ly = yrange[1] - yrange[0]
        crop_lx = xrange[1] - xrange[0]

        n_frames = ops.get("nframes", 0)
        if n_frames == 0:
            file_size = bin_path.stat().st_size
            n_frames = file_size // (crop_ly * crop_lx * 2)  # int16

        log.info(
            "Computing max projection (%d frames, full %dx%d, crop %dx%d)...",
            n_frames,
            ly,
            lx,
            crop_ly,
            crop_lx,
        )

        # Read in chunks of 1000 frames to limit memory
        chunk_size = 1000
        max_proj_crop = None

        with open(bin_path, "rb") as f:
            for start in range(0, n_frames, chunk_size):
                n_read = min(chunk_size, n_frames - start)
                chunk = np.fromfile(f, dtype=np.int16, count=n_read * crop_ly * crop_lx)
                if chunk.size != n_read * crop_ly * crop_lx:
                    break
                chunk = chunk.reshape(n_read, crop_ly, crop_lx).astype(np.float32)
                chunk_max = chunk.max(axis=0)
                if max_proj_crop is None:
                    max_proj_crop = chunk_max
                else:
                    max_proj_crop = np.maximum(max_proj_crop, chunk_max)

        if max_proj_crop is not None:
            # Embed into full frame (same size as meanImg)
            max_proj = np.zeros((ly, lx), dtype=np.float32)
            max_proj[yrange[0] : yrange[1], xrange[0] : xrange[1]] = max_proj_crop
            ops["max_proj"] = max_proj
            np.save(ops_path, ops)
            log.info("Max projection saved to ops.npy (max_proj key)")

    except Exception as exc:
        log.warning("Failed to compute max projection: %s", exc)
