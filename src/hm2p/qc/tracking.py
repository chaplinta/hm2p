"""Pose-tracking quality summary for one session.

Works on raw tracker output (pixel coordinates and per-keypoint likelihood,
before any filtering or interpolation), so it measures the tracker, not the
kinematics stage. Anatomical checks reuse :mod:`hm2p.pose.quality`.

DLC 3.x (PyTorch) likelihoods are not calibrated probabilities and typically
sit around 0.1-0.5, so no fixed likelihood cut-off is used to score a
session; the report shows distributions and the per-keypoint 25th
percentile (the cut the kinematics stage applied until 2026-10,
``confidence_threshold = "quantile:0.25"``).

The kinematics stage now applies a fixed cut-off (0.5 by default) and keeps
every keypoint at or above it. A keypoint that is placed on something other
than the mouse with a likelihood above the cut-off therefore reaches stage 3.
:func:`confident_off_animal` counts those frames: likelihood at or above the
cut-off and more than ``OFF_ANIMAL_MM`` from the body-centre keypoint.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
from numpy.lib.stride_tricks import sliding_window_view

from hm2p.pose.quality import (
    body_length_consistency,
    detect_anterior_posterior_violations,
    detect_ear_distance_outliers,
    detect_ear_swaps,
    detect_jumps,
)
from hm2p.qc.common import (
    bin_reduce,
    encode_i16,
    fnum,
    hist,
    quantiles,
    resample_bool,
    rounded,
)
from hm2p.qc.frames import likelihood_rank, max_displacement

BODYPARTS = (
    "nose_tip",
    "left_ear",
    "right_ear",
    "head_midpoint",
    "neck",
    "mid_back",
    "mouse_center",
    "tail_base",
)
HEAD_KEYPOINTS = ("nose_tip", "left_ear", "right_ear", "head_midpoint")
ALIASES = {"implant_base_rear": "head_midpoint", "nose": "nose_tip"}
MAX_SPEED_MM_S = 1500.0  # 150 cm/s; faster frame-to-frame motion is treated as a jump
DEFAULT_JUMP_PX = 50.0
TIMELINE_BIN_S = 10.0
DISP_BIN_S = 2.0
LIGHT_STEP_WIN_S = 20.0  # brightness compared over this long either side of a light switch
CUT_QUANTILE = 0.25
# hm2p.pose.quality compares |x - median| / MAD with z; MAD = 0.6745 sigma for a
# normal distribution, so z = 3 * 1.4826 corresponds to 3 SD (~0.3 % by chance)
OUTLIER_Z_MAD = 3.0 * 1.4826
BODY_MOVING_MM = 5.0  # body-centre span within 1 s above which the mouse counts as moving
# Stage 3 default (hm2p.kinematics.compute.DEFAULT_CONFIDENCE_THRESHOLD); the
# collector passes the value stored in kinematics.h5 when there is one.
POSE_CUTOFF = 0.5
# A keypoint farther than this from the body-centre keypoint is not on the
# mouse: nose to body centre is about 50 mm and tail base to body centre about
# 35 mm in these videos, so 100 mm leaves room for a stretched posture.
OFF_ANIMAL_MM = 100.0
DEFAULT_OFF_ANIMAL_PX = 120.0  # used when the video scale is unknown
OFF_ANIMAL_REF = "mouse_center"
# keypoints that enter the stage 3 head-direction estimates, and those averaged
# into the stage 3 body position (hm2p.kinematics.compute)
HD_KEYPOINTS = ("nose_tip", "left_ear", "right_ear", "head_midpoint", "neck")
POSITION_KEYPOINTS = ("mid_back", "mouse_center", "tail_base")

KeypointData = dict[str, dict[str, npt.NDArray[np.floating]]]


def normalise_names(kp: KeypointData) -> KeypointData:
    """Map legacy keypoint names (``implant_base_rear``, ``nose``) to current ones."""
    out: KeypointData = {}
    for name, d in kp.items():
        new = ALIASES.get(name, name)
        if new not in out:
            out[new] = d
    return out


def keypoints_from_dataset(ds: object) -> KeypointData:
    """Keypoint dict from a movement pose Dataset (dims time, space, keypoints, individuals).

    With several individuals (multi-animal DLC output), each frame takes the
    individual with the highest mean confidence across keypoints.
    """
    pos = ds["position"].transpose("time", "individuals", "keypoints", "space").values  # type: ignore[index]
    conf = ds["confidence"].transpose("time", "individuals", "keypoints").values  # type: ignore[index]
    names = [str(k) for k in ds["keypoints"].values]  # type: ignore[index]
    if pos.shape[1] > 1:
        with np.errstate(all="ignore"):
            best = np.nanargmax(np.nan_to_num(np.nanmean(conf, axis=2), nan=-1.0), axis=1)
    else:
        best = np.zeros(pos.shape[0], dtype=np.int64)
    t = np.arange(pos.shape[0])
    p = pos[t, best]  # (time, keypoints, space)
    c = conf[t, best]  # (time, keypoints)
    return {
        n: {
            "x": p[:, k, 0].astype(np.float64),
            "y": p[:, k, 1].astype(np.float64),
            "likelihood": c[:, k].astype(np.float64),
        }
        for k, n in enumerate(names)
    }


def jump_threshold_px(fps: float, mm_per_px: float | None) -> float:
    """Per-frame displacement (px) above which a keypoint move counts as a jump."""
    if mm_per_px is None or mm_per_px <= 0 or fps <= 0:
        return DEFAULT_JUMP_PX
    return MAX_SPEED_MM_S / fps / mm_per_px


def off_animal_threshold_px(mm_per_px: float | None) -> float:
    """Distance (px) from the body centre beyond which a keypoint is off the mouse."""
    if mm_per_px is None or mm_per_px <= 0:
        return DEFAULT_OFF_ANIMAL_PX
    return OFF_ANIMAL_MM / mm_per_px


def confident_off_animal(
    kp: KeypointData,
    parts: list[str],
    cutoff: float,
    max_dist_px: float,
    ref: str = OFF_ANIMAL_REF,
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Frames where a keypoint passes the likelihood cut-off but is far from the body centre.

    The likelihood cut-off of the kinematics stage keeps every keypoint at or
    above *cutoff*, wherever it is. This marks, per keypoint, the frames in
    which the keypoint is kept although it lies more than *max_dist_px* from
    the reference keypoint *ref* (the body centre, the keypoint with the
    fewest jumps). A frame is scored only when *ref* itself is finite and at
    or above the cut-off; when *ref* is the misplaced keypoint, the other
    keypoints are the ones marked.

    Returns
    -------
    masks
        ``{bodypart: bool (n_frames,)}`` for every keypoint in *parts* except *ref*.
    scored
        ``bool (n_frames,)``: frames in which *ref* was usable.
    """
    rx = np.asarray(kp[ref]["x"], dtype=np.float64)
    ry = np.asarray(kp[ref]["y"], dtype=np.float64)
    rl = np.nan_to_num(np.asarray(kp[ref]["likelihood"], dtype=np.float64), nan=-1.0)
    scored = np.isfinite(rx) & np.isfinite(ry) & (rl >= cutoff)
    masks: dict[str, np.ndarray] = {}
    for b in parts:
        if b == ref:
            continue
        x = np.asarray(kp[b]["x"], dtype=np.float64)
        y = np.asarray(kp[b]["y"], dtype=np.float64)
        lik = np.nan_to_num(np.asarray(kp[b]["likelihood"], dtype=np.float64), nan=-1.0)
        with np.errstate(invalid="ignore"):
            far = np.hypot(x - rx, y - ry) > max_dist_px  # NaN compares False
        masks[b] = scored & far & (lik >= cutoff)
    return masks, scored


def off_animal_summary(
    kp: KeypointData,
    parts: list[str],
    fps: float,
    mm_per_px: float | None = None,
    cutoff: float = POSE_CUTOFF,
    bin_s: float = TIMELINE_BIN_S,
) -> dict | None:
    """JSON-ready summary of :func:`confident_off_animal`; None without the reference keypoint.

    All fractions are of all frames of the session. ``hd_frac`` counts frames
    with at least one head-direction keypoint marked, ``pos_frac`` frames with
    at least one body-position keypoint (other than the reference) marked.
    """
    if OFF_ANIMAL_REF not in parts:
        return None
    has_scale = bool(mm_per_px and mm_per_px > 0)
    max_px = off_animal_threshold_px(mm_per_px)
    masks, scored = confident_off_animal(kp, parts, cutoff, max_px)
    n = scored.size

    def union(names: tuple[str, ...] | list[str]) -> np.ndarray:
        out = np.zeros(n, dtype=bool)
        for b in names:
            if b in masks:
                out |= masks[b]
        return out

    any_off = union(list(masks))
    per_bin = max(1, round(bin_s * fps))
    return {
        "cutoff": fnum(cutoff, 3),
        "ref": OFF_ANIMAL_REF,
        "max_dist": fnum(OFF_ANIMAL_MM if has_scale else max_px, 1),
        "unit": "mm" if has_scale else "px",
        "scored_frac": fnum(scored.mean()) if n else None,
        "per_bp": {b: fnum(m.mean()) if n else None for b, m in masks.items()},
        "any_frac": fnum(any_off.mean()) if n else None,
        "hd_frac": fnum(union(HD_KEYPOINTS).mean()) if n else None,
        "pos_frac": fnum(union(POSITION_KEYPOINTS).mean()) if n else None,
        "timeline": rounded(bin_reduce(any_off.astype(float), per_bin), 4),
    }


def frozen_mask(
    x: npt.NDArray[np.floating],
    y: npt.NDArray[np.floating],
    window: int,
    max_range_px: float = 0.5,
) -> np.ndarray:
    """Frames inside a window of *window* frames where the keypoint spans < *max_range_px*.

    Vectorised equivalent of :func:`hm2p.pose.quality.detect_frozen_keypoint`
    (that function loops over every window, which is slow at 30-100 fps for a
    full session). Windows containing NaN are not counted as frozen.
    """
    n = len(x)
    out = np.zeros(n, dtype=bool)
    if n < window or window < 2:
        return out
    wx = sliding_window_view(np.asarray(x, dtype=np.float64), window)
    wy = sliding_window_view(np.asarray(y, dtype=np.float64), window)
    with np.errstate(invalid="ignore"):
        span = np.hypot(wx.max(axis=1) - wx.min(axis=1), wy.max(axis=1) - wy.min(axis=1))
    starts = np.flatnonzero(span < max_range_px)
    if starts.size:
        # mark [start, start + window) for each frozen window via a difference array
        diff = np.zeros(n + 1, dtype=np.int64)
        np.add.at(diff, starts, 1)
        np.add.at(diff, starts + window, -1)
        out = np.cumsum(diff[:n]) > 0
    return out


def _bp_summary(
    d: dict[str, np.ndarray],
    light: np.ndarray | None,
    jump_px: float,
    frozen_win: int,
    body_moving: np.ndarray | None,
) -> tuple[dict, np.ndarray, np.ndarray]:
    x = np.asarray(d["x"], dtype=np.float64)
    y = np.asarray(d["y"], dtype=np.float64)
    lik = np.asarray(d["likelihood"], dtype=np.float64)
    jumps = detect_jumps(x, y, threshold_px=jump_px)
    frozen = frozen_mask(x, y, frozen_win)
    cut = float(np.nanquantile(lik, CUT_QUANTILE)) if np.isfinite(lik).any() else np.nan
    s = {
        "lik_hist": hist(lik, 0.0, 1.0, 50),
        "lik_q": quantiles(lik),
        "cut_q25": fnum(cut),
        "frac_nan": fnum(np.mean(~np.isfinite(x) | ~np.isfinite(y))),
        "jump_frac": fnum(jumps.mean()) if jumps.size else None,
        # a keypoint that stays put is only suspicious while the body moves
        "frozen_moving_frac": (
            fnum(np.mean(frozen & body_moving))
            if body_moving is not None and frozen.size
            else None
        ),
    }
    if light is not None and light.any() and (~light).any():
        s["lik_median_light"] = fnum(np.nanmedian(lik[light]))
        s["lik_median_dark"] = fnum(np.nanmedian(lik[~light]))
    return s, jumps, lik


def summarise_tracking(
    kp: KeypointData,
    fps: float,
    mm_per_px: float | None = None,
    light_on: npt.ArrayLike | None = None,
    bin_s: float = TIMELINE_BIN_S,
    cutoff: float = POSE_CUTOFF,
) -> dict:
    """JSON-ready tracking-quality summary of one session.

    Parameters
    ----------
    kp
        ``{bodypart: {"x", "y", "likelihood"}}`` raw tracker arrays (pixels).
    fps
        Tracking frame rate (Hz).
    mm_per_px
        Video scale; when None, distances stay in pixels.
    light_on
        Per-frame room-light flag; resampled by index if its length differs.
    bin_s
        Timeline bin width (s).
    cutoff
        Likelihood cut-off the kinematics stage applies to this session.
    """
    kp = normalise_names(kp)
    # Score only the keypoints the pipeline uses; the DLC model also outputs
    # others (e.g. the SuperAnimal tail points), listed but not scored.
    parts = [b for b in BODYPARTS if b in kp] or sorted(kp)
    extra = sorted(set(kp) - set(parts))
    if not parts:
        raise ValueError("no keypoints")
    n = len(np.asarray(kp[parts[0]]["x"]))
    light = None if light_on is None else resample_bool(light_on, n)
    scale = mm_per_px if (mm_per_px and mm_per_px > 0) else 1.0
    unit = "mm" if (mm_per_px and mm_per_px > 0) else "px"
    jump_px = jump_threshold_px(fps, mm_per_px)
    frozen_win = max(2, round(fps))  # 1 s
    body_moving = None
    for c in ("mouse_center", "mid_back", "neck"):
        if c in kp:
            cx = np.asarray(kp[c]["x"], dtype=np.float64)
            cy = np.asarray(kp[c]["y"], dtype=np.float64)
            # body centre spans more than BODY_MOVING_MM within the 1 s window
            body_moving = ~frozen_mask(cx, cy, frozen_win, BODY_MOVING_MM / scale)
            break
    per_bp: dict[str, dict] = {}
    any_jump = np.zeros(n, dtype=bool)
    n_head_low = np.zeros(n, dtype=np.int64)
    lik_series: dict[str, np.ndarray] = {}
    for b in parts:
        s, jumps, lik = _bp_summary(kp[b], light, jump_px, frozen_win, body_moving)
        # frames the kinematics stage discards for this keypoint (NaN counts as below)
        s["below_cut_frac"] = (
            fnum(np.mean(np.nan_to_num(lik, nan=-1.0) < cutoff)) if lik.size else None
        )
        per_bp[b] = s
        any_jump |= jumps
        lik_series[b] = lik
        if b in HEAD_KEYPOINTS and s["cut_q25"] is not None:
            n_head_low += (np.nan_to_num(lik, nan=-1.0) < s["cut_q25"]).astype(np.int64)
    # per-keypoint percentile rank, so keypoints with different likelihood
    # scales contribute equally to the "worst stretches" ranking
    lik_rank = likelihood_rank(kp, parts)

    per_bin = max(1, round(bin_s * fps))
    timeline = {
        "bin_s": bin_s,
        "t_min": rounded(np.arange(int(np.ceil(n / per_bin))) * per_bin / fps / 60.0, 3),
        "lik": {b: rounded(bin_reduce(lik_series[b], per_bin, "median"), 3) for b in parts},
        "jump_frac": rounded(bin_reduce(any_jump.astype(float), per_bin), 4),
        "head_low2_frac": rounded(bin_reduce((n_head_low >= 2).astype(float), per_bin), 4),
    }
    if light is not None:
        timeline["light"] = rounded(bin_reduce(light.astype(float), per_bin), 2)

    rank_bins = bin_reduce(lik_rank, per_bin)
    worst_idx = np.argsort(np.nan_to_num(rank_bins, nan=np.inf))[:8]
    worst = [
        {"t_min": fnum(i * per_bin / fps / 60.0, 2), "rank": fnum(rank_bins[i], 3)}
        for i in sorted(worst_idx.tolist())
    ]

    out: dict = {
        "n_frames": int(n),
        "fps": fnum(fps, 3),
        "duration_min": fnum(n / fps / 60.0, 2),
        "unit": unit,
        "mm_per_px": fnum(mm_per_px, 5),
        "jump_threshold": fnum(jump_px * scale, 2),
        "bodyparts": parts,
        "extra_keypoints": extra,
        "body_moving_frac": fnum(body_moving.mean()) if body_moving is not None else None,
        "per_bp": per_bp,
        "timeline": timeline,
        "worst_bins": worst,
        "any_jump_frac": fnum(any_jump.mean()),
        "head_low2_frac": fnum((n_head_low >= 2).mean()),
        "disp": displacement_trace(kp, parts, max(1, round(DISP_BIN_S * fps)), scale),
        "off_animal": off_animal_summary(kp, parts, fps, mm_per_px, cutoff, bin_s),
    }
    out["disp"]["bin_s"] = DISP_BIN_S
    out.update(_anatomy(kp, scale, light))
    return out


def displacement_trace(kp: KeypointData, parts: list[str], per_bin: int, scale: float) -> dict:
    """Largest frame-to-frame displacement per keypoint in bins of *per_bin* frames.

    Values are in ``px * scale`` (mm when *scale* is the video scale), int16
    encoded (:func:`hm2p.qc.common.encode_i16`); all-NaN bins are NaN. Also
    returns, per bin, the largest displacement over all keypoints.
    """
    if per_bin < 1:
        raise ValueError("per_bin must be >= 1")
    out: dict = {"max": {}}
    overall = None
    for b in parts:
        d, _ = max_displacement(kp, [b])
        m = _bin_max(d * scale, per_bin)
        out["max"][b] = encode_i16(m)
        overall = m if overall is None else np.fmax(overall, m)
    out["any"] = encode_i16(overall if overall is not None else np.array([]))
    return out


def _bin_max(x: np.ndarray, per_bin: int) -> np.ndarray:
    """Max of consecutive bins of *per_bin* samples (last partial bin kept; all-NaN -> NaN)."""
    a = np.asarray(x, dtype=np.float64).ravel()
    n_bins = int(np.ceil(a.size / per_bin))
    a = np.concatenate([a, np.full(n_bins * per_bin - a.size, np.nan)])
    m = a.reshape(n_bins, per_bin)
    ok = np.isfinite(m).any(axis=1)
    res = np.full(n_bins, np.nan)
    res[ok] = np.nanmax(m[ok], axis=1)
    return res


def light_steps(
    t: npt.ArrayLike,
    values: npt.ArrayLike,
    switch_times: npt.ArrayLike,
    win_s: float = LIGHT_STEP_WIN_S,
) -> np.ndarray:
    """Median of *values* in the *win_s* after each switch minus the *win_s* before.

    Comparing just either side of each switch removes the slow drift
    (photobleaching-like decay, auto-exposure) that a whole-session
    light-vs-dark mean picks up. Switches without samples on both sides give NaN.
    """
    t = np.asarray(t, dtype=np.float64)
    v = np.asarray(values, dtype=np.float64)
    out = []
    for s in np.asarray(switch_times, dtype=np.float64).ravel():
        before = v[(t >= s - win_s) & (t < s) & np.isfinite(v)]
        after = v[(t > s) & (t <= s + win_s) & np.isfinite(v)]
        out.append(np.median(after) - np.median(before) if before.size and after.size else np.nan)
    return np.asarray(out, dtype=np.float64)


def summarise_illumination(d: dict, attrs: dict | None = None) -> dict:
    """Video brightness vs room-light state from ``analysis/.../illumination.h5``.

    Parameters
    ----------
    d
        Datasets: ``frame_times`` (s), ``intensities`` (mean frame
        brightness), optional ``contrasts``, ``is_light_on``,
        ``light_on_times`` and ``light_off_times`` (s, from the DAQ).
    attrs
        Root attributes (``sample_every``, ``video_fps``, ``decay_pct``,
        ``tau_min``, ...), passed through when scalar.
    """
    attrs = attrs or {}
    t = np.asarray(d["frame_times"], dtype=np.float64)
    inten = np.asarray(d["intensities"], dtype=np.float64)
    on_t = np.asarray(d.get("light_on_times", []), dtype=np.float64)
    off_t = np.asarray(d.get("light_off_times", []), dtype=np.float64)
    on_steps = light_steps(t, inten, on_t)
    off_steps = light_steps(t, inten, off_t)
    out: dict = {
        "t_s": encode_i16(t),
        "intensity": encode_i16(inten),
        "n_on_switches": int(on_t.size),
        "n_off_switches": int(off_t.size),
        "on_step_median": fnum(np.nanmedian(on_steps), 3) if np.isfinite(on_steps).any() else None,
        "off_step_median": fnum(np.nanmedian(off_steps), 3)
        if np.isfinite(off_steps).any()
        else None,
        "intensity_median": fnum(np.nanmedian(inten), 3) if np.isfinite(inten).any() else None,
        "attrs": {
            k: (fnum(v, 4) if isinstance(v, (float, np.floating)) else int(v))
            for k, v in attrs.items()
            if isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool)
        },
    }
    med = out["intensity_median"]
    steps = np.concatenate([on_steps, -off_steps])
    out["step_rel"] = (
        fnum(np.nanmedian(steps) / med, 4) if med and np.isfinite(steps).any() else None
    )
    if "contrasts" in d:
        out["contrast"] = encode_i16(np.asarray(d["contrasts"], dtype=np.float64))
    if "is_light_on" in d:
        out["light"] = encode_i16(np.asarray(d["is_light_on"], dtype=np.float64))
    return out


def _anatomy(kp: KeypointData, scale: float, light: np.ndarray | None) -> dict:
    """Ear distance, ear swaps, body length and anterior-posterior order checks."""
    res: dict = {}

    def xy(b: str) -> tuple[np.ndarray, np.ndarray]:
        return np.asarray(kp[b]["x"], dtype=np.float64), np.asarray(kp[b]["y"], dtype=np.float64)

    if "left_ear" in kp and "right_ear" in kp:
        lx, ly = xy("left_ear")
        rx, ry = xy("right_ear")
        e = detect_ear_distance_outliers(lx, ly, rx, ry, z_threshold=OUTLIER_Z_MAD)
        dist = e["distance"] * scale
        res["ear"] = {
            "hist": hist(dist, 0.0, 30.0 if scale != 1.0 else 120.0, 60),
            "median": fnum(e["median"] * scale, 3),
            "mad": fnum(e["mad"] * scale, 3),
            "outlier_frac": fnum(np.mean(e["is_outlier"])),
        }
        for a, p in (
            ("nose_tip", "neck"),
            ("nose_tip", "head_midpoint"),
            ("head_midpoint", "neck"),
        ):
            if a in kp and p in kp:
                ax, ay = xy(a)
                px, py = xy(p)
                sw = detect_ear_swaps(lx, ly, rx, ry, ax, ay, px, py)
                res["ear"]["swap_frac"] = fnum(sw["pct_swapped"])
                # detect_ear_swaps takes the majority side as correct, so it cannot see
                # a session labelled left/right the wrong way throughout; the absolute
                # side (compared across sessions in the report) can
                ls = np.asarray(sw["left_sign"], dtype=np.float64)
                ok = np.isfinite(ls) & (ls != 0)
                res["ear"]["left_pos_frac"] = fnum(np.mean(ls[ok] > 0)) if ok.any() else None
                res["ear"]["swap_axis"] = f"{a} → {p}"
                break
    for front in ("mouse_center", "mid_back"):
        if front in kp and "tail_base" in kp:
            fx, fy = xy(front)
            tx, ty = xy("tail_base")
            bl = body_length_consistency(fx, fy, tx, ty, z_threshold=OUTLIER_Z_MAD)
            res["body_len"] = {
                "from": front,
                "hist": hist(bl["length"] * scale, 0.0, 80.0 if scale != 1.0 else 300.0, 60),
                "median": fnum(bl["median"] * scale, 3),
                "mad": fnum(bl["mad"] * scale, 3),
                "outlier_frac": fnum(np.mean(bl["is_outlier"])),
            }
            break
    order = [b for b in ("nose_tip", "head_midpoint", "neck", "mid_back", "tail_base") if b in kp]
    if len(order) >= 3:
        ap = detect_anterior_posterior_violations({b: xy(b) for b in order}, order=order)
        res["ap_order"] = {
            "order": order,
            "frac": fnum(ap["pct_violated"]),
            "per_pair": {k: int(v) for k, v in ap["violations_per_pair"].items()},
        }
    return res


def consistency_summary(
    n_pose: int,
    champion_id: str | None,
    n_kin: int | None = None,
    kin_champion_id: str | None = None,
    video_champion_id: str | None = None,
    dlc_frame_size: tuple[int, int] | None = None,
    dlc_nframes: int | None = None,
) -> dict:
    """Agreement between the pose file and the files derived from it.

    Parameters
    ----------
    n_pose
        Frames in the pose file.
    champion_id
        Current champion model id (``dlc-champion.json``).
    n_kin
        Frames in ``kinematics.h5`` (length of ``frame_times``).
    kin_champion_id
        ``dlc_champion_id`` attribute of ``kinematics.h5``.
    video_champion_id
        ``dlc_champion_id`` in the provenance file of the annotated video
        (``scripts/reports/render_tracking_qc_videos.py``).
    dlc_frame_size
        ``(width, height)`` in pixels of the video DLC ran on, from the DLC
        meta file. Pose coordinates are in these pixels.
    dlc_nframes
        Frame count recorded in the DLC meta file.

    Returns
    -------
    dict
        The inputs, and for each comparison True, False, or None when one side
        is missing: ``frames_match``, ``dlc_nframes_match``, ``kin_champion_ok``,
        ``video_champion_ok``.
    """

    def same(a: object, b: object) -> bool | None:
        return None if a is None or b is None else bool(a == b)

    return {
        "n_pose": int(n_pose),
        "n_kin": None if n_kin is None else int(n_kin),
        "dlc_nframes": None if dlc_nframes is None else int(dlc_nframes),
        "frames_match": same(None if n_kin is None else int(n_kin), int(n_pose)),
        "dlc_nframes_match": same(None if dlc_nframes is None else int(dlc_nframes), int(n_pose)),
        "kin_champion_id": kin_champion_id,
        "kin_champion_ok": same(kin_champion_id, champion_id),
        "video_champion_id": video_champion_id,
        "video_champion_ok": same(video_champion_id, champion_id),
        "dlc_frame_size": None if dlc_frame_size is None else [int(v) for v in dlc_frame_size],
    }


LABEL_ERROR_PX = 20.0  # a keypoint further than this from the hand label counts as misplaced


def heldout_errors(per_frame: list[dict]) -> dict | None:
    """Error on the labelled frames that were left out of the training.

    Parameters
    ----------
    per_frame
        ``per_frame`` of ``_per_bodypart_eval.json`` (written by
        ``scripts/pipeline/run_dlc_retrain.py``): per labelled frame ``session``,
        ``split`` (``"train"`` or ``"test"``) and ``errors``, the distance in
        pixels between the predicted and the labelled place of each keypoint
        (None where there is no label).

    Returns
    -------
    dict or None
        ``n_frames``, ``n_train_frames``, ``n_sessions`` and ``rows``: one row
        for all keypoints and one per keypoint, with the number of points, the
        median and the 95th percentile of the error, and the share above
        :data:`LABEL_ERROR_PX`. None without held-out frames.
    """
    test = [f for f in per_frame if f.get("split") == "test"]
    if not test:
        return None
    err: dict[str, list[float]] = {}
    for f in test:
        for bp, e in (f.get("errors") or {}).items():
            if e is not None and np.isfinite(e):
                err.setdefault(ALIASES.get(bp, bp), []).append(float(e))

    def row(name: str, values: list[float]) -> dict:
        v = np.asarray(values, dtype=np.float64)
        return {
            "bodypart": name,
            "n": int(v.size),
            "median": fnum(np.median(v), 2) if v.size else None,
            "p95": fnum(np.percentile(v, 95), 2) if v.size else None,
            "far_frac": fnum(np.mean(v > LABEL_ERROR_PX)) if v.size else None,
        }

    return {
        "n_frames": len(test),
        "n_train_frames": len(per_frame) - len(test),
        "n_sessions": len({f.get("session") for f in test}),
        "far_px": LABEL_ERROR_PX,
        "rows": [row("all", [e for v in err.values() for e in v])]
        + [row(b, err[b]) for b in BODYPARTS if b in err],
    }


def overview_row(s: dict) -> dict:
    """The few numbers shown per session in the cross-session table."""
    meds = [v["lik_q"]["q50"] for v in s["per_bp"].values() if v["lik_q"]["q50"] is not None]
    lt = [
        (v.get("lik_median_light"), v.get("lik_median_dark"))
        for v in s["per_bp"].values()
        if v.get("lik_median_light") is not None
    ]
    return {
        "median_lik": fnum(np.median(meds)) if meds else None,
        "any_jump_frac": s["any_jump_frac"],
        "off_any_frac": (s.get("off_animal") or {}).get("any_frac"),
        "off_hd_frac": (s.get("off_animal") or {}).get("hd_frac"),
        "off_pos_frac": (s.get("off_animal") or {}).get("pos_frac"),
        "head_low2_frac": s["head_low2_frac"],
        "ear_outlier_frac": s.get("ear", {}).get("outlier_frac"),
        "ear_swap_frac": s.get("ear", {}).get("swap_frac"),
        "ear_left_pos_frac": s.get("ear", {}).get("left_pos_frac"),
        "body_outlier_frac": s.get("body_len", {}).get("outlier_frac"),
        "ap_frac": s.get("ap_order", {}).get("frac"),
        "dark_minus_light_lik": fnum(np.median([d - li for li, d in lt])) if lt else None,
        "illum_step_rel": (s.get("illumination") or {}).get("step_rel"),
    }
