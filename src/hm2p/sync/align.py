"""Stage 5 — neural–behavioural synchronisation + sync diagnostics.

Resamples behavioural kinematics from camera rate (~100 Hz) to imaging rate
(~30 Hz) by linear interpolation at each imaging frame timestamp. Merges
calcium signals and resampled behaviour into sync.h5. Computes diagnostic
scalars (median/MAD ISI, drift slope, overlap) and classifies each session
into a ``sync_status`` tier (7 codes, first match wins) per
``docs/sync.md`` §3.

Input:  kinematics.h5     (camera rate, N frames)
        ca.h5             (imaging rate, T frames)
        timestamps.h5     (Stage 0 — line clock, light pulses, tdms_diag)
        config/sync.yaml  (thresholds — falls back to packaged defaults)
Output: sync.h5           (imaging rate, T frames — all signals aligned + diag)

For ``OK`` / ``OK_WITH_WARNINGS`` sessions, sync.h5 contains the full
resampled payload plus the sync_diag/ group and JSON-encoded warnings/
failures lists. For ``FAILED_*`` sessions, sync.h5 is a stub: only the
classification + diag attrs are written; downstream Stage 6 refuses to
consume it unless ``include_failed_sync=True`` is passed.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

# Keys in kinematics.h5 that are boolean (use nearest-neighbour resampling)
_BOOL_KEYS: frozenset[str] = frozenset({"light_on", "bad_behav", "active"})

# Keys that are categorical integers (use nearest-neighbour, keep dtype)
_CATEGORICAL_KEYS: frozenset[str] = frozenset({"syllable_id", "move_state"})

# Angles stored wrapped (they jump by 360 degrees); hd_deg is unwrapped and is
# interpolated like any other signal.
_CIRCULAR_KEYS: frozenset[str] = frozenset(
    {"hd_ears", "hd_head_neck", "hd_nose_head", "hd_nose_neck"}
)


def scan_midpoints(frame_end_times: np.ndarray) -> np.ndarray:
    """Middle of the scan of each imaging frame.

    Stage 0 stamps an imaging frame with the time of its last scan line
    (``hm2p.ingest.daq``), so the frame was collected during the frame period
    before its time stamp. Behaviour belongs to the middle of that window, half a
    period (about 52 ms) earlier than the stamp.

    Args:
        frame_end_times: (T,) times of the last line of each frame (s).

    Returns:
        (T,) times half a (median) frame period earlier. Fewer than two frames
        have no period and are returned unchanged.
    """
    t = np.asarray(frame_end_times, dtype=np.float64)
    if t.size < 2:
        return t.copy()
    return t - 0.5 * float(np.median(np.diff(t)))


def resample_angle_to_imaging_rate(
    degrees: np.ndarray, src_times: np.ndarray, dst_times: np.ndarray
) -> np.ndarray:
    """Interpolate a wrapped angle along the shorter way round.

    Linear interpolation of a wrapped angle gives a value on the opposite side
    where the two neighbours lie either side of the jump (359 and 1 give 180).

    Args:
        degrees: (N,) angle in degrees, wrapped to any 360-degree range; NaN where
            missing.
        src_times: (N,) source times (s).
        dst_times: (T,) times to interpolate at (s).

    Returns:
        (T,) angle in [0, 360); NaN where either neighbour is missing.
    """
    a = np.asarray(degrees, dtype=np.float64)
    if a.size < 2:
        return np.mod(resample_to_imaging_rate(a, src_times, dst_times), 360.0)
    right = np.clip(np.searchsorted(src_times, dst_times, side="left"), 1, a.size - 1)
    left = right - 1
    step = src_times[right] - src_times[left]
    w = np.clip((dst_times - src_times[left]) / np.where(step > 0, step, 1.0), 0.0, 1.0)
    turn = np.mod(a[right] - a[left] + 180.0, 360.0) - 180.0
    out = a[left] + w * turn
    # A frame time on a source time takes that value, also beside a gap.
    out = np.where(w == 0.0, a[left], np.where(w == 1.0, a[right], out))
    return np.mod(out, 360.0)


def resample_to_imaging_rate(
    values: np.ndarray,
    src_times: np.ndarray,
    dst_times: np.ndarray,
    method: str = "linear",
) -> np.ndarray:
    """Resample a 1D signal from src_times to dst_times via interpolation.

    Args:
        values: (N,) float array — signal at camera rate.
        src_times: (N,) float64 — source timestamps (seconds).
        dst_times: (T,) float64 — destination timestamps (imaging frame times).
        method: Interpolation method: 'linear' (default) or 'nearest'.

    Returns:
        (T,) float — signal resampled to dst_times.
    """
    if method == "nearest":
        indices = np.searchsorted(src_times, dst_times, side="left")
        indices = np.clip(indices, 0, len(values) - 1)
        return values[indices].astype(float)
    return np.interp(dst_times, src_times, values)


def resample_bool_to_imaging_rate(
    mask: np.ndarray,
    src_times: np.ndarray,
    dst_times: np.ndarray,
) -> np.ndarray:
    """Resample a boolean mask using true nearest-neighbour interpolation.

    Args:
        mask: (N,) bool — boolean signal at camera rate.
        src_times: (N,) float64 — source timestamps.
        dst_times: (T,) float64 — imaging frame timestamps.

    Returns:
        (T,) bool — mask resampled to imaging rate.
    """
    # Find true nearest neighbour (not just next-left).
    # searchsorted("left") gives the first src >= dst, but the previous
    # src might be closer. Compare both and pick the nearer one.
    idx_right = np.searchsorted(src_times, dst_times, side="left")
    idx_right = np.clip(idx_right, 0, len(mask) - 1)
    idx_left = np.clip(idx_right - 1, 0, len(mask) - 1)

    dist_right = np.abs(src_times[idx_right] - dst_times)
    dist_left = np.abs(src_times[idx_left] - dst_times)
    indices = np.where(dist_left <= dist_right, idx_left, idx_right)
    return mask[indices]


# Per-frame reason codes written by stage 3 (hm2p.kinematics.plausibility:
# 0 where the value is reported, otherwise why it is not) and the signal each
# belongs to. They are categories, so they are not interpolated.
_REASON_KEYS: dict[str, str] = {
    "hd_reason": "hd_deg",
    "head_reason": "x_head_mm",
    "body_reason": "x_body_mm",
}


def resample_reason_to_imaging_rate(
    reason: np.ndarray,
    src_times: np.ndarray,
    dst_times: np.ndarray,
    value_missing: np.ndarray | None = None,
) -> np.ndarray:
    """Resample per-frame reason codes so that they match the resampled signal.

    The code of the nearest camera frame is taken. A signal is interpolated
    linearly between the two camera frames either side of an imaging frame,
    so it is missing when either of them is missing, also when the nearer
    one is reported. With *value_missing* the codes are made consistent with
    that: an imaging frame whose signal is missing takes the code of the
    other camera frame when the nearer one is 0, and an imaging frame whose
    signal is present gets 0.

    Args:
        reason: (N,) integer codes at camera rate (0 = reported).
        src_times: (N,) float64 camera timestamps.
        dst_times: (T,) float64 imaging frame timestamps.
        value_missing: (T,) bool, True where the resampled signal is NaN.
            None: nearest-neighbour codes are returned unchanged.

    Returns:
        (T,) codes with the dtype of *reason*.
    """
    reason = np.asarray(reason)
    idx_right = np.clip(np.searchsorted(src_times, dst_times, side="left"), 0, len(reason) - 1)
    idx_left = np.clip(idx_right - 1, 0, len(reason) - 1)
    left_nearer = np.abs(src_times[idx_left] - dst_times) <= np.abs(
        src_times[idx_right] - dst_times
    )
    near = np.where(left_nearer, reason[idx_left], reason[idx_right])
    if value_missing is None:
        return near.astype(reason.dtype)
    far = np.where(left_nearer, reason[idx_right], reason[idx_left])
    missing = np.asarray(value_missing, dtype=bool)
    out = np.where(missing, np.where(near != 0, near, far), 0)
    return out.astype(reason.dtype)


# Provenance attributes copied from kinematics.h5 onto sync.h5 (full *or*
# stub). ``dlc_champion_id`` in particular is required for the staleness
# contract documented in ``docs/dlc-retraining.md``, section "How files
# record the model" — every derivative produced from DLC pose data must be
# stamped with the champion id, and that holds for FAILED_* stubs too.
# Without it, the report parquet cannot distinguish a stale-but-failed
# session from a current-but-failed one.
_KIN_PROVENANCE_KEYS: tuple[str, ...] = (
    "tracker",
    "dlc_model_name",
    "dlc_snapshot",
    "dlc_champion_id",
    "confidence_threshold",
    "orientation_deg",
    "scale_mm_per_px",
    # Stage 3 settings added on 2026-12-04. Their presence on sync.h5 shows
    # that it was made from a kinematics.h5 written after the off-animal
    # keypoint filter, the maze frame fix and the plausibility rules.
    "max_dist_from_centre_mm",
    "sheet_orientation_deg",
    "remaining_turn_deg",
    "maze_inside_frac",
    "plausibility",
    # Added on 2026-12-25 with the corrected frame times, scale and perspective.
    "frame_times_source",
    "camera_height_mm",
    "bad_behav_annotation",
)


def _stub_attrs(
    session_id: str,
    status: str,
    warnings: list[str],
    failures: list[str],
    diag_attrs: dict | None = None,
    provenance_attrs: dict | None = None,
) -> dict:
    """Build the diag-only root attrs for a sync.h5 (stub or full).

    ``provenance_attrs`` carries the kinematics.h5 provenance keys
    (``dlc_champion_id`` etc.) that must be stamped on every sync.h5,
    including FAILED_* stubs, per the staleness contract in
    ``docs/dlc-retraining.md``, section "How files record the model".
    """
    from hm2p.io.hdf5 import SYNC_STATUS_VERSION_CURRENT
    from hm2p.sync.diagnostics import encode_codes_json

    attrs: dict = {
        "session_id": session_id,
        "sync_status": status,
        "sync_status_version": SYNC_STATUS_VERSION_CURRENT,
        "sync_warnings": encode_codes_json(warnings),
        "sync_failures": encode_codes_json(failures),
    }
    if provenance_attrs:
        for k, v in provenance_attrs.items():
            if v is not None:
                attrs[k] = v
    if diag_attrs:
        for k, v in diag_attrs.items():
            attrs[f"sync_diag/{k}"] = v
    return attrs


def _write_stub(
    output_path: Path,
    session_id: str,
    status: str,
    warnings: list[str],
    failures: list[str],
    diag_attrs: dict | None = None,
    provenance_attrs: dict | None = None,
) -> None:
    """Write a stub sync.h5 — diag + provenance attrs only, no resampled signals."""
    from hm2p.io.hdf5 import write_h5

    attrs = _stub_attrs(
        session_id,
        status,
        warnings,
        failures,
        diag_attrs=diag_attrs,
        provenance_attrs=provenance_attrs,
    )
    log.info(
        "sync stub written: session=%s status=%s warnings=%s failures=%s",
        session_id,
        status,
        warnings,
        failures,
    )
    write_h5(output_path, arrays={}, attrs=attrs)


def _align_mask_to_length(mask: np.ndarray, n_frames: int, label: str) -> np.ndarray:
    """Align a boolean mask to ``n_frames``, padding with False / truncating.

    QA issue 2.3 — the previous ``mask[:n_frames]`` form silently
    accepted shorter-than-expected masks (broadcasting in the
    subsequent OR could mask the bug). This helper:

    - Truncates to ``n_frames`` when the mask is longer.
    - Pads with False when the mask is shorter, **and** logs a warning
      so the upstream length mismatch is auditable.
    - Returns a contiguous bool array of exact length ``n_frames``.

    Parameters
    ----------
    mask:
        1-D mask (any dtype castable to bool).
    n_frames:
        Desired output length.
    label:
        Human-readable name used in log messages.
    """
    arr = np.asarray(mask)
    if arr.ndim != 1:
        log.warning(
            "Stage 5: %r expected 1-D mask, got %dD shape %s — flattening before alignment.",
            label,
            arr.ndim,
            arr.shape,
        )
        arr = arr.ravel()
    n = arr.shape[0]
    if n == n_frames:
        return arr.astype(bool, copy=False)
    if n > n_frames:
        log.info(
            "Stage 5: truncating %r from %d to %d frames (length mismatch).",
            label,
            n,
            n_frames,
        )
        return arr[:n_frames].astype(bool, copy=False)
    # n < n_frames: pad with False and warn.
    log.warning(
        "Stage 5: %r is shorter than n_frames (%d < %d) — padding with "
        "False. This indicates a Stage 4 / kinematics inconsistency.",
        label,
        n,
        n_frames,
    )
    pad = np.zeros(n_frames - n, dtype=bool)
    return np.concatenate([arr.astype(bool, copy=False), pad])


def _read_kin_provenance(kinematics_h5: Path) -> dict:
    """Read kinematics.h5 provenance attrs (or empty dict if file is missing).

    Reads the keys listed in :data:`_KIN_PROVENANCE_KEYS`. Missing keys are
    silently omitted from the returned dict. This is called early in
    ``run()`` so that even FAILED_* sessions stamp ``dlc_champion_id`` (and
    related provenance) onto the stub sync.h5 — required by the staleness
    contract in ``docs/dlc-retraining.md``, section "How files record the
    model".
    """
    from hm2p.io.hdf5 import read_attrs

    if not Path(kinematics_h5).exists():
        return {}
    try:
        kin_attrs = read_attrs(kinematics_h5)
    except Exception as exc:  # pragma: no cover — defensive path
        log.warning("Failed to read kinematics.h5 attrs at %s: %s", kinematics_h5, exc)
        return {}
    return {k: kin_attrs[k] for k in _KIN_PROVENANCE_KEYS if k in kin_attrs}


def _build_diagnostics(
    *,
    timestamps_present: bool,
    timestamps_arrays: dict | None,
    timestamps_attrs: dict | None,
    kin: dict | None,
    ca: dict | None,
    ca_attrs: dict | None,
    cfg: dict,
    s2p_off_by_one_fix_applied: int,
    kin_attrs: dict | None = None,
) -> tuple[object, str, list[str], list[str], dict]:
    """Run the diagnostics module against a session's loaded data.

    Returns ``(scalars, status, warnings, failures, diag_attrs)``.
    """
    from hm2p.sync.diagnostics import (
        build_scalars,
        classify,
        scalars_to_diag_attrs,
    )

    cam_times = (timestamps_arrays or {}).get("frame_times_camera") if timestamps_present else None
    img_times = (
        (timestamps_arrays or {}).get("frame_times_imaging") if timestamps_present else None
    )
    line_times = (timestamps_arrays or {}).get("line_clock_times") if timestamps_present else None
    light_on = (timestamps_arrays or {}).get("light_on_times") if timestamps_present else None
    light_off = (timestamps_arrays or {}).get("light_off_times") if timestamps_present else None

    fps_camera = float((timestamps_attrs or {}).get("fps_camera", 100.0))
    fps_imaging = float((timestamps_attrs or {}).get("fps_imaging", 30.0))

    # tdms_diag: peel out the slash-prefixed keys.
    tdms_diag: dict[str, float] = {}
    if timestamps_attrs:
        for k, v in timestamps_attrs.items():
            if isinstance(k, str) and k.startswith("tdms_diag/"):
                key = k[len("tdms_diag/") :]
                try:
                    tdms_diag[key] = float(v)
                except (TypeError, ValueError):
                    continue

    # n_tiff_frames: prefer the original TIFF count Stage 4 stamps onto
    # ca.h5 (``n_tiff_frames`` attr, sourced from Suite2p ops['nframes_init']
    # or ops['nframes']). Falling back to ``ca["dff"].shape[1]`` is a
    # legacy path: ``dff`` width equals Suite2p's post-extraction
    # ``nframes`` and therefore cannot detect frames Suite2p silently
    # dropped during registration. Returning -1 (sentinel) when no
    # source is available preserves the "missing TIFF" warning path.
    n_tiff_frames = -1
    if ca_attrs is not None and "n_tiff_frames" in ca_attrs:
        try:
            n_tiff_frames = int(ca_attrs["n_tiff_frames"])
        except (TypeError, ValueError):
            n_tiff_frames = -1
    if n_tiff_frames < 0 and ca is not None and "dff" in ca:
        # Last-resort fallback for ca.h5 files written before this attr
        # was added. Logged as a warning so we know the stage 4 output
        # needs re-running for full diagnostic fidelity.
        log.warning(
            "ca.h5 missing 'n_tiff_frames' root attr — falling back to "
            "dff.shape[1]; this cannot detect Suite2p frame trims. "
            "Re-run Stage 4 to populate the attr."
        )
        n_tiff_frames = int(ca["dff"].shape[1])

    # Camera frames per pose frame, and whether each pose frame could be given
    # the time of the camera frame it shows. Stage 3 spreads the pose frames
    # evenly ("even") when it could not.
    kin_pose_decimation_ratio = 1.0
    if cam_times is not None and kin is not None and len(kin["frame_times"]):
        kin_pose_decimation_ratio = len(cam_times) / len(kin["frame_times"])
    kin_pose_decimation_uniform = 0 if (kin_attrs or {}).get("frame_times_source") == "even" else 1

    scalars = build_scalars(
        timestamps_present=timestamps_present,
        cam_times=cam_times,
        img_times=img_times,
        line_times=line_times,
        light_on=light_on,
        light_off=light_off,
        fps_camera=fps_camera,
        fps_imaging=fps_imaging,
        n_tiff_frames=n_tiff_frames,
        s2p_off_by_one_fix_applied=s2p_off_by_one_fix_applied,
        kin_pose_decimation_ratio=kin_pose_decimation_ratio,
        kin_pose_decimation_uniform=kin_pose_decimation_uniform,
        tdms_diag=tdms_diag,
        cfg=cfg,
    )
    status, warnings, failures = classify(scalars, cfg=cfg)
    diag_attrs = scalars_to_diag_attrs(scalars)
    return scalars, status, warnings, failures, diag_attrs


def run(
    kinematics_h5: Path,
    ca_h5: Path,
    session_id: str,
    output_path: Path,
    *,
    timestamps_h5: Path | None = None,
    config_path: Path | str | None = None,
) -> None:
    """End-to-end Stage 5: kinematics.h5 + ca.h5 + timestamps.h5 → sync.h5.

    Resamples kinematics from camera rate to the middle of the scan of each
    imaging frame (:func:`scan_midpoints`) by linear interpolation (continuous
    signals), interpolation along the shorter way round (wrapped angles) or
    nearest neighbour (booleans and codes). ``frame_times`` itself keeps the time
    of the last scan line, as in ca.h5 and timestamps.h5.
    Combines with calcium arrays (already at imaging rate). Computes
    sync diagnostics from the timestamps.h5 pulse trains and classifies
    the session into a ``sync_status`` tier per
    ``docs/sync.md`` §3.

    Failure-closed: if ``sync_status`` starts with ``FAILED_``, the
    output sync.h5 is a stub with only the classification + diag attrs
    (no resampled signals). Stage 6 refuses to consume the stub by
    default.

    Args:
        kinematics_h5: Stage 3 kinematics output.
        ca_h5: Stage 4 calcium output.
        session_id: Canonical session identifier.
        output_path: Destination sync.h5 file path.
        timestamps_h5: Stage 0 timestamps file. When ``None``, the path is
            inferred from the kinematics_h5 path (replacing
            ``derivatives/movement/`` with ``derivatives/timestamps/``).
            If the file is missing, sync_status is FAILED_NO_TIMESTAMPS
            and a stub is written.
        config_path: Path to ``config/sync.yaml``; defaults to packaged
            thresholds when missing.
    """
    from hm2p.io.hdf5 import read_attrs, read_h5, validate_kinematics_h5, write_h5
    from hm2p.sync.diagnostics import load_config

    cfg = load_config(config_path)

    # --- Read kinematics provenance early so it is available to FAILED_*
    #     stubs (champion-id staleness contract — see
    #     docs/dlc-retraining.md, section "How files record the model"). Empty
    #     dict if kinematics.h5 absent. ---
    provenance_attrs = _read_kin_provenance(Path(kinematics_h5))

    # --- Resolve timestamps.h5 path ---
    ts_path = timestamps_h5
    if ts_path is None:
        # Convention: derivatives/movement/<sub>/<ses>/kinematics.h5
        #          → derivatives/timestamps/<sub>/<ses>/timestamps.h5
        kin_p = Path(kinematics_h5)
        candidate = (
            kin_p.parent.parent.parent.parent
            / "timestamps"
            / kin_p.parent.parent.name
            / kin_p.parent.name
            / "timestamps.h5"
        )
        ts_path = candidate

    timestamps_present = Path(ts_path).exists() if ts_path is not None else False

    # --- Read inputs (graceful on absence) ---
    kin: dict | None = None
    ca: dict | None = None
    timestamps_arrays: dict | None = None
    timestamps_attrs: dict | None = None
    try:
        if timestamps_present:
            timestamps_arrays = read_h5(ts_path)
            timestamps_attrs = read_attrs(ts_path)
    except Exception as exc:  # pragma: no cover — defensive path
        log.warning("Failed to read timestamps.h5 at %s: %s", ts_path, exc)
        timestamps_present = False

    if Path(kinematics_h5).exists():
        kin = read_h5(kinematics_h5)
    ca_attrs: dict | None = None
    if Path(ca_h5).exists():
        ca = read_h5(ca_h5)
        try:
            ca_attrs = dict(read_attrs(ca_h5))
        except Exception as exc:  # pragma: no cover — defensive
            log.warning("Failed to read ca.h5 attrs at %s: %s", ca_h5, exc)
            ca_attrs = None

    # --- Apply Suite2p off-by-one trim (with explicit logging) ---
    s2p_off_by_one_fix_applied = 0
    if kin is not None and ca is not None:
        src_times = kin["frame_times"]
        dst_times = ca["frame_times"]
        if "dff" in ca:
            n_imaging = ca["dff"].shape[1]
            if len(dst_times) > n_imaging:
                log.info(
                    "Trimmed %d imaging times without a dF/F column (%d columns)",
                    len(dst_times) - n_imaging,
                    n_imaging,
                )
                s2p_off_by_one_fix_applied = int(len(dst_times) == n_imaging + 1)
                dst_times = dst_times[:n_imaging]
            elif int((ca_attrs or {}).get("n_extra_imaging_times", 0)) == 1:
                s2p_off_by_one_fix_applied = 1  # trimmed by stage 4 already
    else:
        src_times = None
        dst_times = None

    # --- Diagnostics + classification ---
    scalars, status, warnings, failures, diag_attrs = _build_diagnostics(
        timestamps_present=timestamps_present,
        timestamps_arrays=timestamps_arrays,
        timestamps_attrs=timestamps_attrs,
        kin=kin,
        ca=ca,
        ca_attrs=ca_attrs,
        cfg=cfg,
        s2p_off_by_one_fix_applied=s2p_off_by_one_fix_applied,
        kin_attrs=provenance_attrs,
    )
    if dst_times is not None and ca is not None and "dff" in ca:
        n_missing = ca["dff"].shape[1] - len(dst_times)
        if n_missing > 0 and not status.startswith("FAILED_"):
            # dF/F columns without a time cannot be aligned.
            status = "FAILED_FRAME_COUNT_MISMATCH"
            failures = [*failures, f"frame_count_mismatch: {n_missing} dF/F columns have no time"]

    # --- Stub path: FAILED_* sessions get only the classification ---
    if status.startswith("FAILED_"):
        _write_stub(
            output_path,
            session_id,
            status,
            warnings,
            failures,
            diag_attrs=diag_attrs,
            provenance_attrs=provenance_attrs,
        )
        return

    # --- Full payload required: resample + write ---
    # If kin / ca are somehow missing here we fall back to a stub.
    if kin is None or ca is None or src_times is None or dst_times is None:
        log.warning("Stage 5: kin or ca missing despite OK status — falling back to stub")
        _write_stub(
            output_path,
            session_id,
            "FAILED_NO_TIMESTAMPS",
            warnings,
            ["no_pulses: kinematics or ca arrays missing"],
            diag_attrs=diag_attrs,
            provenance_attrs=provenance_attrs,
        )
        return

    validate_kinematics_h5(kin)
    datasets: dict[str, np.ndarray] = {}
    imaging_times = dst_times
    dst_times = scan_midpoints(imaging_times)

    # Resample kinematics to imaging rate
    for key, arr in kin.items():
        if key == "frame_times" or key in _REASON_KEYS:
            continue
        if key in _BOOL_KEYS:
            datasets[key] = resample_bool_to_imaging_rate(arr, src_times, dst_times)
        elif key in _CATEGORICAL_KEYS:
            # True nearest-neighbour for integer categories (syllable_id).
            idx_right = np.searchsorted(src_times, dst_times, side="left")
            idx_right = np.clip(idx_right, 0, len(arr) - 1)
            idx_left = np.clip(idx_right - 1, 0, len(arr) - 1)
            dist_right = np.abs(src_times[idx_right] - dst_times)
            dist_left = np.abs(src_times[idx_left] - dst_times)
            indices = np.where(dist_left <= dist_right, idx_left, idx_right)
            datasets[key] = arr[indices]
        elif key == "syllable_prob" and arr.ndim == 2:
            resampled = np.empty((len(dst_times), arr.shape[1]), dtype=np.float32)
            for col in range(arr.shape[1]):
                resampled[:, col] = resample_to_imaging_rate(arr[:, col], src_times, dst_times)
            datasets[key] = resampled
        elif key in _CIRCULAR_KEYS:
            datasets[key] = resample_angle_to_imaging_rate(arr, src_times, dst_times).astype(
                np.float32
            )
        else:
            datasets[key] = resample_to_imaging_rate(arr, src_times, dst_times).astype(np.float32)

    # Reason codes of stage 3: nearest camera frame, made consistent with the
    # resampled signal each belongs to (absent in older kinematics.h5).
    for key, value_key in _REASON_KEYS.items():
        if key not in kin:
            continue
        value = datasets.get(value_key)
        datasets[key] = resample_reason_to_imaging_rate(
            kin[key], src_times, dst_times, None if value is None else ~np.isfinite(value)
        )

    # Copy calcium arrays (already at imaging rate).
    for key, arr in ca.items():
        if key == "frame_times":
            datasets["frame_times"] = imaging_times
        else:
            datasets[key] = arr

    # Build combined bad-frame mask: bad_frames = bad_imaging_frames | bad_behav.
    # QA issue 2.3: defensive ``[:n_frames]`` slicing previously masked
    # length mismatches (bad_imaging shorter than n_frames would silently
    # broadcast or shape-error during the OR). We now align both masks
    # explicitly to ``n_frames`` (truncate when long, pad with False when
    # short) and log a warning so the upstream mismatch is auditable.
    n_frames = len(dst_times)
    datasets["bad_frames"] = _align_mask_to_length(datasets["bad_behav"], n_frames, "bad_behav")
    if "bad_imaging_frames" in datasets:
        datasets["bad_frames"] = datasets["bad_frames"] | _align_mask_to_length(
            datasets["bad_imaging_frames"], n_frames, "bad_imaging_frames"
        )

    # Build root attrs: start from ca.h5, overlay kinematics provenance
    # (read once at the top of run() so the same dict is used for full and
    # stub paths), then sync_status + diag attrs.
    from hm2p.io.hdf5 import SYNC_STATUS_VERSION_CURRENT, validate_sync_h5
    from hm2p.sync.diagnostics import encode_codes_json

    attrs = dict(read_attrs(ca_h5))
    for key, value in provenance_attrs.items():
        if value is not None:
            attrs[key] = value
    attrs["session_id"] = session_id
    attrs["frame_times_reference"] = "last scan line of the frame"
    attrs["behaviour_sampled_at"] = "middle of the scan of the frame"
    attrs["sync_status"] = status
    attrs["sync_status_version"] = SYNC_STATUS_VERSION_CURRENT
    attrs["sync_warnings"] = encode_codes_json(warnings)
    attrs["sync_failures"] = encode_codes_json(failures)
    for k, v in diag_attrs.items():
        attrs[f"sync_diag/{k}"] = v

    validate_sync_h5(datasets, attrs=attrs)
    log.info("sync written: session=%s status=%s n_warnings=%d", session_id, status, len(warnings))
    write_h5(output_path, datasets, attrs=attrs)
