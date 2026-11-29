"""Synchronisation quality summary for one session (stages 0 and 5).

Recomputes, from the pulse times in ``timestamps.h5`` and the arrays in
``kinematics.h5`` and ``sync.h5``, the quantities that decide whether the
behaviour and the imaging are on one time base, independently of the status
that stage 5 stored (:mod:`hm2p.sync.diagnostics`):

- pulse trains: count, interval, largest deviation from the median interval,
  missing and duplicate pulses;
- windows: where imaging starts and ends relative to the camera, and the
  fraction of imaging frames that have camera frames around them;
- frame counts: imaging pulses, TIFF frames and frames in ``sync.h5``; pose
  frames against camera pulses;
- room lights: number of switches, period, and whether the ``light_on`` flag
  stored per imaging frame equals the state recomputed from the pulse times;
- masks: seconds flagged ``bad_behav`` and imaging frames flagged bad, against
  the annotations in ``experiments.csv``;
- a physical cross-check of the imaging time base: the step in the mean
  neuropil fluorescence when the room lights switch, and the lag at which that
  step is largest (0 frames when the imaging frame times and the light times
  agree).

Nothing here changes a file; the functions take arrays and return JSON-ready
dicts.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import numpy.typing as npt

from hm2p.qc.common import bin_reduce, fnum, rounded

POSE_FPS = 30.0  # DLC runs on the overhead video resampled to 30 fps
ISI_BIN_S = 10.0
GAP_FACTOR = 1.5  # an interval above this multiple of the median has a missing pulse
DUP_FACTOR = 0.5  # an interval below this multiple of the median is a duplicate pulse
LAG_MAX_FRAMES = 20
STEP_WIN_S = 2.0  # mean signal this long either side of a light switch
STEP_Z_MIN = 5.0  # light step counts as measurable above this z-score
SYSTEMATIC_WARNINGS = ("cross_start_offset_high",)  # see window_summary


def _bin_max(x: np.ndarray, per_bin: int) -> np.ndarray:
    """Maximum of *x* in consecutive bins of *per_bin* samples (last partial bin kept)."""
    n_bins = int(np.ceil(x.size / per_bin))
    pad = n_bins * per_bin - x.size
    a = np.concatenate([x, np.full(pad, -np.inf)]) if pad else x
    return a.reshape(n_bins, per_bin).max(axis=1)


def _txt(v: Any) -> str:
    return v.decode() if isinstance(v, bytes) else str(v)


def stored_status(attrs: dict) -> dict:
    """Status, warning and failure codes and the ``sync_diag/*`` scalars stored in sync.h5."""

    def codes(key: str) -> list[str]:
        raw = attrs.get(key)
        if raw is None:
            return []
        try:
            out = json.loads(_txt(raw))
        except (TypeError, ValueError):
            return [_txt(raw)]
        return [str(c) for c in out] if isinstance(out, list) else [str(out)]

    diag = {}
    for k, v in attrs.items():
        if str(k).startswith("sync_diag/"):
            try:
                diag[str(k).split("/", 1)[1]] = fnum(float(v), 6)
            except (TypeError, ValueError):
                diag[str(k).split("/", 1)[1]] = None
    status = attrs.get("sync_status")
    return {
        "status": None if status is None else _txt(status),
        "warnings": codes("sync_warnings"),
        "failures": codes("sync_failures"),
        "diag": diag,
    }


def pulse_summary(times: npt.ArrayLike, bin_s: float = ISI_BIN_S) -> dict:
    """Count, duration and interval regularity of one pulse train (times in s).

    ``max_dev_ms`` is the largest absolute difference between an interval and
    the median interval. ``n_gaps`` counts intervals above ``GAP_FACTOR`` times
    the median (a pulse is missing), ``n_duplicates`` those below
    ``DUP_FACTOR`` times the median. ``dev_ms`` is the largest deviation in
    bins of *bin_s* seconds, for plotting.
    """
    t = np.asarray(times, dtype=np.float64).ravel()
    n = int(t.size)
    if n < 3:
        return {
            "n": n,
            "duration_s": None,
            "isi_median_ms": None,
            "max_dev_ms": None,
            "n_gaps": None,
            "n_duplicates": None,
            "rate_hz": None,
            "dev_ms": [],
            "dev_bin_s": bin_s,
        }
    isi = np.diff(t)
    med = float(np.median(isi))
    dev = np.abs(isi - med)
    per = max(1, round(bin_s / med)) if med > 0 else 1
    return {
        "n": n,
        "t0": fnum(t[0], 4),
        "t1": fnum(t[-1], 4),
        "duration_s": fnum(t[-1] - t[0], 3),
        "isi_median_ms": fnum(med * 1e3, 4),
        "rate_hz": fnum(1.0 / med, 4) if med > 0 else None,
        "max_dev_ms": fnum(dev.max() * 1e3, 4),
        "n_gaps": int((isi > GAP_FACTOR * med).sum()),
        "n_duplicates": int((isi < DUP_FACTOR * med).sum()),
        "dev_ms": rounded(_bin_max(dev * 1e3, per), 3),
        "dev_bin_s": fnum(per * med, 3),
    }


def window_summary(cam: npt.ArrayLike, img: npt.ArrayLike) -> dict:
    """Where the imaging window sits inside the camera window.

    ``start_offset_ms``: first imaging frame time minus first camera frame
    time. ``start_offset_frames``: the same in imaging frame periods; the
    imaging frame time is taken at the end of the frame, so one period is
    expected when both were started together. ``cam_after_img_s``: how long the
    camera ran after the last imaging frame. ``covered_frac``: fraction of
    imaging frames whose time lies inside the camera window (stage 5 can only
    interpolate behaviour for those).
    """
    c = np.asarray(cam, dtype=np.float64).ravel()
    i = np.asarray(img, dtype=np.float64).ravel()
    if c.size < 2 or i.size < 2:
        return {
            "start_offset_ms": None,
            "start_offset_frames": None,
            "cam_after_img_s": None,
            "covered_frac": None,
            "overlap_s": None,
        }
    period = float(np.median(np.diff(i)))
    start = float(i[0] - c[0])
    covered = (i >= c[0]) & (i <= c[-1])
    return {
        "start_offset_ms": fnum(start * 1e3, 2),
        "start_offset_frames": fnum(start / period, 3) if period > 0 else None,
        "cam_after_img_s": fnum(c[-1] - i[-1], 3),
        "covered_frac": fnum(covered.mean(), 5),
        "overlap_s": fnum(max(0.0, min(c[-1], i[-1]) - max(c[0], i[0])), 3),
    }


def pose_camera_mismatch(
    n_pose: int | None, n_cam: int, fps_cam: float, pose_fps: float = POSE_FPS
) -> dict:
    """Length of the pose file against the camera pulse train.

    The pose file comes from the video resampled to *pose_fps*; stage 3 spreads
    its frames evenly over the camera pulses. ``end_mismatch_ms`` is the
    difference between the two durations (pose frames / *pose_fps* minus camera
    pulses / *fps_cam*), i.e. the largest timing error this spreading can hide.
    """
    if not n_pose or not n_cam or fps_cam <= 0 or pose_fps <= 0:
        return {"n_pose": n_pose, "n_cam": n_cam, "pose_rate_hz": None, "end_mismatch_ms": None}
    cam_s = n_cam / fps_cam
    return {
        "n_pose": int(n_pose),
        "n_cam": int(n_cam),
        "pose_rate_hz": fnum(n_pose / cam_s, 4),
        "end_mismatch_ms": fnum((n_pose / pose_fps - cam_s) * 1e3, 1),
    }


def light_state_at(
    times: npt.ArrayLike, on_times: npt.ArrayLike, off_times: npt.ArrayLike
) -> np.ndarray:
    """Room-light state at each time, from the switch times.

    The state at *t* is that of the most recent switch at or before *t*. Before
    the first switch the state is the opposite of that switch.
    """
    t = np.asarray(times, dtype=np.float64).ravel()
    on = np.asarray(on_times, dtype=np.float64).ravel()
    off = np.asarray(off_times, dtype=np.float64).ravel()
    ev_t = np.concatenate([on, off])
    ev_s = np.concatenate([np.ones(on.size, dtype=bool), np.zeros(off.size, dtype=bool)])
    if ev_t.size == 0:
        return np.zeros(t.size, dtype=bool)
    order = np.argsort(ev_t, kind="stable")
    ev_t, ev_s = ev_t[order], ev_s[order]
    idx = np.searchsorted(ev_t, t, side="right") - 1
    state = ev_s[np.clip(idx, 0, ev_t.size - 1)]
    state[idx < 0] = not bool(ev_s[0])
    return state


def light_summary(on_times: npt.ArrayLike, off_times: npt.ArrayLike, t0: float, t1: float) -> dict:
    """Switch counts and timing of the room lights; ``n_in_window`` counts switches in [t0, t1]."""
    on = np.sort(np.asarray(on_times, dtype=np.float64).ravel())
    off = np.sort(np.asarray(off_times, dtype=np.float64).ravel())
    ev = np.sort(np.concatenate([on, off]))
    half = np.diff(ev)
    return {
        "n_on": int(on.size),
        "n_off": int(off.size),
        "n_in_window": int(((ev >= t0) & (ev <= t1)).sum()),
        "period_median_s": fnum(np.median(np.diff(on)), 3) if on.size > 1 else None,
        "half_period_median_s": fnum(np.median(half), 3) if half.size else None,
        "half_period_max_dev_s": fnum(np.abs(half - np.median(half)).max(), 3)
        if half.size
        else None,
        "first_switch_s": fnum(ev[0], 3) if ev.size else None,
        "on_times": rounded(on, 3),
        "off_times": rounded(off, 3),
    }


def light_flag_mismatch(
    frame_times: npt.ArrayLike,
    stored: npt.ArrayLike,
    on_times: npt.ArrayLike,
    off_times: npt.ArrayLike,
) -> dict:
    """Stored per-frame ``light_on`` against the state recomputed from the switch times.

    Frames within one frame period of a switch may differ, because stage 5
    takes the nearest camera frame; ``n_far`` counts the frames that differ
    farther than that from any switch and should be 0.
    """
    t = np.asarray(frame_times, dtype=np.float64).ravel()
    s = np.asarray(stored).ravel().astype(bool)
    n = int(min(t.size, s.size))
    if n < 2:
        return {"n_frames": n, "n_mismatch": None, "n_far": None}
    t, s = t[:n], s[:n]
    expect = light_state_at(t, on_times, off_times)
    diff = expect != s
    ev = np.sort(
        np.concatenate([np.asarray(on_times, float).ravel(), np.asarray(off_times, float).ravel()])
    )
    period = float(np.median(np.diff(t)))
    if ev.size:
        j = np.clip(np.searchsorted(ev, t), 1, ev.size - 1) if ev.size > 1 else np.zeros(n, int)
        near = (
            np.minimum(np.abs(t - ev[j]), np.abs(t - ev[j - 1]))
            if ev.size > 1
            else np.abs(t - ev[0])
        )
    else:
        near = np.full(n, np.inf)
    return {
        "n_frames": n,
        "n_mismatch": int(diff.sum()),
        "n_far": int((diff & (near > period)).sum()),
    }


def mask_runs(mask: npt.ArrayLike, times: npt.ArrayLike) -> list[list[float]]:
    """``[start_s, end_s]`` of each run of True in *mask*, on the time base *times*."""
    m = np.asarray(mask).ravel().astype(bool)
    t = np.asarray(times, dtype=np.float64).ravel()
    n = int(min(m.size, t.size))
    if n == 0 or not m[:n].any():
        return []
    d = np.diff(np.concatenate([[0], m[:n].astype(np.int8), [0]]))
    starts, ends = np.flatnonzero(d == 1), np.flatnonzero(d == -1) - 1
    return [
        [float(round(t[a], 3)), float(round(t[b], 3))] for a, b in zip(starts, ends, strict=True)
    ]


def interval_seconds(intervals: list[tuple[float, float]], t0: float, t1: float) -> float:
    """Total length (s) of *intervals* that falls inside ``[t0, t1]``."""
    return float(sum(max(0.0, min(b, t1) - max(a, t0)) for a, b in intervals))


def parse_frame_ranges(raw: Any) -> list[tuple[int, int]] | None:
    """``"16840-18000;..."`` -> ``[(16840, 18000), ...]``; None when not annotated (``?``)."""
    txt = "" if raw is None else str(raw).strip()
    if txt.lower() in ("", "nan", "none"):
        return []
    if txt == "?":
        return None
    out = []
    for seg in txt.split(";"):
        parts = seg.strip().split("-")
        if len(parts) == 2 and parts[0].strip().isdigit() and parts[1].strip().isdigit():
            out.append((int(parts[0]), int(parts[1])))
    return out


def _step_contrast(cs: np.ndarray, idx: np.ndarray, w: int) -> np.ndarray:
    """Mean of the *w* frames after each index minus the mean of the *w* frames up to it.

    *cs* is the cumulative sum of the signal with a leading 0.
    """
    return (cs[idx + 1 + w] - 2.0 * cs[idx + 1] + cs[idx + 1 - w]) / w


def light_step(
    signal: npt.ArrayLike, light: npt.ArrayLike, fps: float, max_lag: int = LAG_MAX_FRAMES
) -> dict:
    """Step in *signal* at the room-light switches and the lag at which it is largest.

    Room light reaches the detector, so the mean neuropil fluorescence steps
    when the lights switch. For each lag from ``-max_lag`` to ``max_lag``
    frames, the step is the mean signal in the ``STEP_WIN_S`` after the
    (shifted) switch minus the mean in the ``STEP_WIN_S`` before it, signed
    (on minus off) and averaged over the switches. ``lag_frames`` is the lag
    with the largest step: 0 when the signal steps on the frame where
    ``light`` changes, positive when it steps later. ``z`` compares that step
    with the same quantity at sham switch times placed away from the real
    ones (mean and SD over the sham offsets); below ``STEP_Z_MIN`` the step is
    too small to time and ``measurable`` is False. ``step_rel`` is the step
    relative to the median signal; ``profile`` is the step at each lag.
    """
    s = np.asarray(signal, dtype=np.float64).ravel()
    li = np.asarray(light).ravel().astype(bool)
    n = int(min(s.size, li.size))
    out: dict[str, Any] = {
        "n_switches": 0,
        "lag_frames": None,
        "lag_ms": None,
        "z": None,
        "measurable": False,
        "step_rel": None,
        "profile": [],
        "lags": [],
    }
    w = max(2, round(STEP_WIN_S * fps)) if fps > 0 else 2
    s, li = s[:n], li[:n]
    dl = np.diff(li.astype(np.int8)).astype(np.float64)
    sw_all = np.flatnonzero(dl != 0)
    if sw_all.size < 2 or not np.isfinite(s).any():
        return out
    med = float(np.nanmedian(s))
    s = np.where(np.isfinite(s), s, med)
    # sham offsets: between 5 windows and 40 % of the switch spacing away from a switch
    spacing = int(np.median(np.diff(sw_all)))
    far = int(0.4 * spacing)
    shams = np.arange(5 * w, far + 1, max(1, w // 2))
    reach = max(max_lag, int(shams.max()) if shams.size else 0) + w + 1
    sw = sw_all[(sw_all >= reach) & (sw_all < n - reach)]
    out["n_switches"] = int(sw.size)
    if sw.size == 0 or shams.size < 4:
        return out
    cs = np.concatenate([[0.0], np.cumsum(s)])
    sign = dl[sw]
    lags = np.arange(-max_lag, max_lag + 1)
    prof = np.array([float(np.mean(_step_contrast(cs, sw + k, w) * sign)) for k in lags])
    null = np.array(
        [
            float(np.mean(_step_contrast(cs, sw + k, w) * sign))
            for k in np.concatenate([-shams, shams])
        ]
    )
    best = int(np.argmax(prof))
    spread = float(np.std(null))
    z = float((prof[best] - np.mean(null)) / spread) if spread > 0 else float("inf")
    out.update(
        lag_frames=int(lags[best]),
        lag_ms=fnum(lags[best] / fps * 1e3, 1) if fps > 0 else None,
        z=fnum(min(z, 1e6), 2),
        measurable=bool(z >= STEP_Z_MIN),
        step_rel=fnum(prof[best] / med) if med else None,
        profile=rounded(prof, 3),
        lags=[int(k) for k in lags],
    )
    return out


def summarise_sync(
    ts: dict,
    ts_attrs: dict,
    sync: dict,
    sync_attrs: dict,
    n_pose: int | None = None,
    kin_times: npt.ArrayLike | None = None,
    bad_behav_sheet_s: float | None = None,
    bad_2p_sheet: list[tuple[int, int]] | None = None,
) -> dict:
    """JSON-ready synchronisation summary of one session.

    Parameters
    ----------
    ts, ts_attrs
        Datasets and attributes of ``timestamps.h5`` (``frame_times_camera``,
        ``frame_times_imaging``, ``light_on_times``, ``light_off_times``).
    sync, sync_attrs
        Datasets of ``sync.h5`` (``frame_times``, ``light_on``, ``bad_behav``,
        ``bad_imaging_frames`` or ``bad_frames``, and ``Fneu_raw`` for the
        light step) and its attributes.
    n_pose
        Frames in the pose file (= frames in ``kinematics.h5``).
    kin_times
        ``kinematics.h5`` frame times.
    bad_behav_sheet_s
        Seconds annotated ``bad_behav_times`` in ``experiments.csv`` that fall
        inside the imaging window; None when the session is not annotated.
    bad_2p_sheet
        ``bad_2p_frames`` ranges from ``experiments.csv``; None when not annotated.
    """
    cam = np.asarray(ts.get("frame_times_camera", []), dtype=np.float64)
    img = np.asarray(ts.get("frame_times_imaging", []), dtype=np.float64)
    on = np.asarray(ts.get("light_on_times", []), dtype=np.float64)
    off = np.asarray(ts.get("light_off_times", []), dtype=np.float64)
    fps_cam = float(ts_attrs.get("fps_camera", 0) or 0)
    ft = np.asarray(sync.get("frame_times", []), dtype=np.float64)
    period = float(np.median(np.diff(ft))) if ft.size > 2 else float("nan")
    fps_img = 1.0 / period if period > 0 else 0.0
    n_tiff = sync_attrs.get("n_tiff_frames")
    out: dict[str, Any] = {
        "stored": stored_status(sync_attrs),
        "camera": pulse_summary(cam),
        "imaging": pulse_summary(img),
        "window": window_summary(cam, img),
        "pose": pose_camera_mismatch(n_pose, int(cam.size), fps_cam),
        "frames": {
            "img_pulses": int(img.size),
            "tiff": None if n_tiff is None else int(n_tiff),
            "sync": int(ft.size),
            "pulses_minus_sync": int(img.size - ft.size),
            "times_equal": bool(
                ft.size > 0 and ft.size <= img.size and np.allclose(ft, img[: ft.size], atol=1e-6)
            ),
        },
        "light": light_summary(on, off, float(img[0]), float(img[-1])) if img.size else None,
    }
    if kin_times is not None and cam.size:
        kt = np.asarray(kin_times, dtype=np.float64)
        out["pose"]["kin_start_ms"] = fnum((kt[0] - cam[0]) * 1e3, 2) if kt.size else None
        out["pose"]["kin_end_ms"] = fnum((kt[-1] - cam[-1]) * 1e3, 2) if kt.size else None
    light = sync.get("light_on")
    out["light_flag"] = light_flag_mismatch(ft, light, on, off) if light is not None else None
    bb = sync.get("bad_behav")
    bi = sync.get("bad_imaging_frames", sync.get("bad_frames"))
    masks: dict[str, Any] = {
        "bad_behav_runs": mask_runs(bb, ft) if bb is not None else [],
        "bad_behav_s": fnum(float(np.sum(bb)) * period, 1)
        if bb is not None and period > 0
        else None,
        "bad_behav_sheet_s": fnum(bad_behav_sheet_s, 1),
        "bad_2p_runs": mask_runs(bi, ft) if bi is not None else [],
        "bad_2p_frames": int(np.sum(bi)) if bi is not None else None,
        "bad_2p_sheet_frames": (
            None if bad_2p_sheet is None else int(sum(max(0, b - a) for a, b in bad_2p_sheet))
        ),
        "bad_2p_sheet_runs": [],
        "bad_2p_sheet_unmasked": None,
    }
    if bad_2p_sheet is not None and ft.size:
        # frame ranges of the sheet as [a, b) on the imaging frames of sync.h5
        annotated = np.zeros(ft.size, dtype=bool)
        for a, b in bad_2p_sheet:
            annotated[max(0, a) : max(0, min(b, ft.size))] = True
        combined = sync.get("bad_frames", bi)
        covered = (
            np.asarray(combined).astype(bool)[: ft.size]
            if combined is not None
            else np.zeros(ft.size, dtype=bool)
        )
        masks["bad_2p_sheet_frames"] = int(annotated.sum())
        masks["bad_2p_sheet_runs"] = mask_runs(annotated, ft)
        masks["bad_2p_sheet_unmasked"] = int((annotated & ~covered).sum())
    out["masks"] = masks
    fneu = sync.get("Fneu_raw")
    if fneu is not None and light is not None and np.asarray(fneu).ndim == 2:
        mean_f = np.nanmean(np.asarray(fneu, dtype=np.float64), axis=0)
        out["light_step"] = light_step(mean_f, light, fps_img)
        per = max(1, round(fps_img)) if fps_img > 0 else 1
        out["neuropil_1s"] = rounded(bin_reduce(mean_f, per, "mean"), 2)
        out["neuropil_bin_s"] = fnum(per * period, 4)
    else:
        out["light_step"] = None
    return out


def overview_row(s: dict) -> dict:
    """The few numbers shown per session in the cross-session table."""
    st, ls = s["stored"], s.get("light_step") or {}
    extra = [w for w in st["warnings"] if w not in SYSTEMATIC_WARNINGS]
    return {
        "status": st["status"],
        "n_failures": len(st["failures"]),
        "n_other_warnings": len(extra),
        "pulses_minus_sync": s["frames"]["pulses_minus_sync"],
        "covered_frac": s["window"]["covered_frac"],
        "start_offset_frames": s["window"]["start_offset_frames"],
        "cam_after_img_s": s["window"]["cam_after_img_s"],
        "pose_end_mismatch_ms": s["pose"]["end_mismatch_ms"],
        "cam_max_dev_ms": s["camera"]["max_dev_ms"],
        "img_max_dev_ms": s["imaging"]["max_dev_ms"],
        "n_gaps": (s["camera"]["n_gaps"] or 0) + (s["imaging"]["n_gaps"] or 0),
        "n_duplicates": (s["camera"]["n_duplicates"] or 0) + (s["imaging"]["n_duplicates"] or 0),
        "light_n_in_window": (s.get("light") or {}).get("n_in_window"),
        "light_half_period_s": (s.get("light") or {}).get("half_period_median_s"),
        "light_flag_far": (s.get("light_flag") or {}).get("n_far"),
        "bad_2p_sheet_unmasked": s["masks"]["bad_2p_sheet_unmasked"],
        "bad_behav_s": s["masks"]["bad_behav_s"],
        "bad_behav_sheet_s": s["masks"]["bad_behav_sheet_s"],
        "light_lag_frames": ls.get("lag_frames") if ls.get("measurable") else None,
        "light_step_z": ls.get("z"),
    }
