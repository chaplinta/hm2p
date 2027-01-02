"""Measurement error of head direction, lights on against off, and its cost for tuning. Read-only.

Recordings: the 23 of the analysis and the two left out for imaging quality alone (25, 15 mice).
Frames marked ``bad_behav`` are left out everywhere; in the recordings whose sheet entry is "?"
the periods in which the tether held the mouse are not marked (``tether_marked`` is False).

Inputs, all local, at the 30 Hz of the tracked video:
  results/rerun-2026-12-26/kin-flat/<exp_id>.kinematics.h5   stage 3: fused head direction
      ``hd_deg`` and the four estimates it is made from (``hd_ears``, ``hd_nose_head``,
      ``hd_nose_neck``, ``hd_head_neck``), from keypoints after the likelihood cut-off, the
      rejection of keypoints off the animal, the fill of short gaps and a 3-frame median
  results/qc/root-2026-12-28/pose/sub-*/ses-*/*.h5           DeepLabCut output, unfiltered
  results/qc/root-2026-12-28/dlc-champion.json               the model in use; the script stops
      if a kinematics file or a pose file comes from another model
  results/dlc-retrain-2026-12-26/lr5e-5/models/_per_bodypart_eval.json   positions predicted by
      the model in use and the human labels, for the labelled frames of the four recordings
      that were held out of training (written by the training run; nothing is evaluated here)

Measures per recording
  1 Fast component. Circular SD of head direction within windows of 1 s in which the mouse is
    still (``move_state`` 0), median over windows: fused, each estimate, and the ear vector of
    the unfiltered pose. Errors of the network on nearly identical frames are correlated and a
    constant offset does not show, and the head can turn while the body is still, so this is
    neither an upper nor a lower bound of the error.
  2 Agreement of the two estimates fixed to the head, ``hd_ears - hd_nose_head``: circular mean
    and SD; the mean by head direction in the maze frame (36 bins), maze square, speed, movement
    state and lights, relative to the mean of the recording. ``offset_rep_sd_*`` is the SD over
    bins of the part of that offset that repeats between odd and even light cycles: the offset
    that depends on head direction or place and would distort a tuning curve. The estimates
    through the neck hold the posture of the head on the neck and are given apart
    (``*_minus_ears``), not as error.
  3 Gross errors. Share of frames in which the two estimates differ by more than 45, 90 and
    135 deg; episodes of more than 90 deg (number, duration); in them, whether the fused
    direction is reported, which estimate it lies within 45 deg of, and whether it is more
    than 90 deg from its value before the episode (first second of an episode). An exchange of
    the whole head with the tail turns all four estimates and does not show here; for that,
    ``travel_opposite``: share of the frames with the body moving faster than 10 cm/s in which
    the fused direction is more than 135 deg from the direction of travel, the check of the
    movement QC page (``hm2p.qc.movement.axis_agreement``).
  4 Likelihood. Share of frames in which each head keypoint is below the cut-off stage 3 used
    (attribute ``confidence_threshold``), by the same bins and in the first second after each
    switch of the lights against the rest of that light period.
  5 Human labels (once, not per recording): error in pixels per head keypoint on the held-out
    labelled frames, the angular error of the ear vector and of head_midpoint -> nose_tip
    measured on them, and the angular error derived from the pixel error and the distance
    between the two keypoints (``hd_precision_stats.angle_sd_from_point_error``).
  6 Lights on against off for 1 to 4, paired within recording; mean difference with a
    hierarchical bootstrap over mice and then recordings (``cell_level.mean_difference_test``).

Cost for tuning and decoding, on the frames a tuning curve uses (on the spot or travelling)
  ``mvl_factor_tracking``  mean vector length R of the difference between the two head-fixed
      estimates. If all of the difference were error of the direction used, every mean vector
      length would be multiplied by R; if the two estimates err independently and equally, each
      by sqrt(R). ``decode_floor_deg`` is the median size of that difference.
  ``mvl_factor_dff``, ``mvl_factor_spikes``  the same factor for the turn of the head over the
      time course of the signal (``hd_precision_stats.lag_attenuation``), from the measured
      fused direction: dF/F0 as an exponential decay of 0.4 s after firing, the CASCADE spike
      rate as a Gaussian of SD 0.2 s centred on firing (the smoothing of the ground truth of
      model Global_EXC_10Hz_smoothing200ms; Rupprecht et al. 2021). ``*_ahv`` is the same from
      angular head velocity times lag, which assumes that the velocity lasts for the whole lag.

Rupprecht et al. 2021. "A database and deep learning toolbox for noise-optimized, generalized
spike inference from calcium imaging." Nature Neuroscience 24(9):1324-1337.
doi:10.1038/s41593-021-00895-5. Code: https://github.com/HelmchenLabSoftware/Cascade

Output, in results/main-findings/hd_precision/
  recordings.csv   one row per recording, every measure over all usable frames
  per-mouse.csv    mean of the recordings of each mouse
  summary.csv      each measure over recordings: median, quartiles, range
  by-light.csv     one row per recording, measure and movement state, for task "behaviour in
                   darkness". Columns: ``exp_id``, ``animal``, ``celltype``; ``measure`` (names
                   as above; ``agree_*`` and ``gross*`` are of hd_ears - hd_nose_head, ``low_*``
                   the share of frames with a keypoint below the cut-off, ``hd_missing`` the
                   share without a fused direction, ``still_sd_*`` the fast component);
                   ``state``: frames used (all, still, on_the_spot, travelling, moving = on the
                   spot or travelling, fast_travel); ``unit``; ``light`` and ``dark``: the value
                   with the lights on and off; ``n_light``, ``n_dark``: frames (windows for
                   ``still_sd_*``) the two values come from
  light-dark.csv   by-light.csv over recordings: medians, mean difference light - dark with
                   95 % interval and p, mice with a higher value in light and in dark
  by-bin.csv       measures 2 to 4 per recording by head direction, square, speed, state,
                   lights and time after a switch
  after-switch.csv the first second after a switch of the lights against the rest of that
                   light period, over recordings
  offset-map.csv   mean of hd_ears - hd_nose_head by square and head direction (20 frames or
                   more), relative to the mean of the recording
  labels.csv, labels-summary.csv   measure 5

Usage: PYTHONPATH=src results/venv-qc/bin/python scripts/main_findings/hd_precision/compute.py
"""

from __future__ import annotations

import csv
import json
import os
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from hm2p.analysis import egocentric as ego
from hm2p.kinematics.compute import (
    _ear_perpendicular_angle,
    _vector_angle_deg,
    load_pose_dataset,
)
from hm2p.maze.route import fit_maze_affine, frame_squares
from hm2p.maze.topology import build_rose_maze
from hm2p.pose.select import (
    extract_architecture,
    extract_dlc_provenance,
    is_session_current,
    resolve_champion_id,
)
from hm2p.pose.video_frames import source_frames
from hm2p.qc import movement as qc

ROOT = Path(os.environ.get("HM2P_ROOT", str(Path(__file__).resolve().parents[3])))
sys.path.insert(0, str(ROOT / "scripts" / "main_findings"))
import hd_precision_stats as hp  # noqa: E402
from cell_level import mean_difference_test  # noqa: E402

KIN = ROOT / "results" / "rerun-2026-12-26" / "kin-flat"
QC = ROOT / "results" / "qc" / "root-2026-12-28"
EVAL = (
    ROOT / "results" / "dlc-retrain-2026-12-26" / "lr5e-5" / "models" / "_per_bodypart_eval.json"
)
OUT = ROOT / "results" / "main-findings" / "hd_precision"
# excluded from the analysis for imaging quality alone; their behaviour is used here
ALSO = ("20211028_10_22_38_1114356", "20220804_13_52_02_1117646")
HEAD = ("nose_tip", "left_ear", "right_ear", "head_midpoint", "neck")
ESTIMATES = ("ears", "nose_head", "nose_neck", "head_neck")
STATES = ("still", "on_the_spot", "travelling")  # move_state 0, 1, 2
SPEED_EDGES = (1.5, 5.0, 10.0, 20.0)  # cm/s, smoothed head speed
SPEED_LABELS = ("0-1.5", "1.5-5", "5-10", "10-20", ">20")
GROSS = (45, 90, 135)
TAU_DFF_S = 0.4  # decay of dF/F0, median of the counted cell bodies (reports/main-findings)
SIGMA_SPIKES_S = 0.2  # CASCADE: SD of the Gaussian the ground-truth spike rate is smoothed with
CAMERA_FPS = 100  # of the videos the labelled frames are numbered in
MAZE = build_rose_maze()
N_SQ = len(MAZE.cell_list)
KIN_KEYS = (
    "frame_times",
    "bad_behav",
    "light_on",
    "move_state",
    "hd_deg",
    *(f"hd_{e}" for e in ESTIMATES),
    "ahv_deg_s",
    "speed_head_smooth_cm_s",
    "x_head_mm",
    "y_head_mm",
    "x_body_mm",
    "y_body_mm",
    "x_maze",
    "y_maze",
)


def session_folder(exp_id: str) -> str:
    q = exp_id.split("_")
    return f"sub-{q[4]}/ses-{q[0]}T{q[1]}{q[2]}{q[3]}"


def pose_file(exp_id: str, champion: dict) -> Path:
    """The pose file of a recording; stops if it is not from the model in use."""
    files = sorted((QC / "pose" / session_folder(exp_id)).glob("*.h5"))
    if len(files) != 1:
        raise SystemExit(f"{exp_id}: {len(files)} pose files")
    name = files[0].name
    model, snapshot = extract_dlc_provenance(name)
    have = resolve_champion_id(model, extract_architecture(name), snapshot, champion)
    if have != champion["champion_id"]:
        raise SystemExit(f"{name}: not from the model in use ({champion['champion_id']})")
    return files[0]


def share_by(code: np.ndarray, n_bins: int, flag: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Share of the frames of ``mask`` with ``flag``, per bin of ``code``."""
    m = mask & (code >= 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.bincount(code[m], weights=flag[m].astype(float), minlength=n_bins) / np.bincount(
            code[m], minlength=n_bins
        )


def one(exp_id: str, champion: dict) -> tuple[dict, list, list, list]:
    """Every measure of one recording: scalars, by-light rows, by-bin rows, offset-map rows."""
    with h5py.File(KIN / f"{exp_id}.kinematics.h5") as f:
        current, why = is_session_current(dict(f.attrs), champion)
        if not current:
            raise SystemExit(f"{exp_id}: kinematics.h5: {why}")
        k = {name: f[name][:] for name in KIN_KEYS}
        cut = float(f.attrs["confidence_threshold"])
        marked = str(f.attrs.get("bad_behav_annotation", "")) != "unknown"
    t = k["frame_times"].astype(float)
    n = t.size
    fps = (n - 1) / (t[-1] - t[0])
    win = int(round(fps))
    good = ~k["bad_behav"].astype(bool)
    light = k["light_on"].astype(bool)
    state = k["move_state"].astype(int)  # 0 still, 1 on the spot, 2 travelling, 255 unknown
    hd = k["hd_deg"].astype(float)
    reported = np.isfinite(hd)
    est = {e: k[f"hd_{e}"].astype(float) for e in ESTIMATES}

    # ---- unfiltered pose: likelihood, ear vector, distance between the ears
    ds = load_pose_dataset(pose_file(exp_id, champion), "dlc")
    if ds.sizes["time"] != n:
        raise SystemExit(f"{exp_id}: {ds.sizes['time']} pose frames, {n} in kinematics.h5")
    pos, conf = ds.position.isel(individuals=0), ds.confidence.isel(individuals=0)
    xy = {kp: pos.sel(keypoints=kp).transpose("time", "space").values for kp in HEAD}
    low = {kp: ~(conf.sel(keypoints=kp).values >= cut) for kp in HEAD}
    low["any"] = np.any(list(low.values()), axis=0)
    le, re = xy["left_ear"], xy["right_ear"]
    ears_raw = _ear_perpendicular_angle(le[:, 0], le[:, 1], re[:, 0], re[:, 1])
    ear_px = float(np.median(np.hypot(*(le - re).T)[~low["left_ear"] & ~low["right_ear"]]))

    # ---- head direction in the maze frame and maze square, as egocentric.load_behaviour
    fit = fit_maze_affine(k["x_body_mm"], k["y_body_mm"], k["x_maze"], k["y_maze"])
    hx, hy = fit.apply(k["x_head_mm"], k["y_head_mm"])
    lin = np.array([[fit.cx[0], fit.cx[1]], [fit.cy[0], fit.cy[1]]])
    heading = ego.heading_in_frame(ego.hd_to_frame_heading(hd), lin)
    bx, by = k["x_maze"].astype(float), k["y_maze"].astype(float)
    square, _, _ = frame_squares(MAZE, t, hx, hy, bx, by, bad=~good)
    speed = k["speed_head_smooth_cm_s"].astype(float)

    # ---- the two head-fixed estimates against each other
    d = hp.wrap_deg(est["ears"] - est["nose_head"])
    valid = good & np.isfinite(d)
    _, offset = hp.mean_vector(d[valid])
    d0 = hp.wrap_deg(d - offset)
    with np.errstate(invalid="ignore"):
        gross = {thr: np.abs(d0) > thr for thr in GROSS}
    neck = {e: hp.wrap_deg(est[e] - est["ears"]) for e in ("nose_neck", "head_neck")}

    # ---- fused direction against the direction of travel of the body, as the movement QC page
    kk = max(1, round(qc.TRAVEL_WIN_S * fps / 2))
    bdx, bdy = (qc._displacement(k[c].astype(float), kk) for c in ("x_body_mm", "y_body_mm"))
    with np.errstate(invalid="ignore"):
        fast = good & (np.hypot(bdx, bdy) / 10.0 / (2 * kk / fps) > qc.TRAVEL_MIN_CM_S)

    def travel_opposite(mask):
        res = qc.axis_agreement(hd, bdx, bdy, mask & fast)
        return (np.nan if res["frac_opposite"] is None else res["frac_opposite"]), res["n"]

    # ---- turn of the head over the time course of each signal
    moving = good & np.isin(state, (1, 2))
    lag_dff = np.arange(int(round(5 * TAU_DFF_S * fps)) + 1)
    w_dff = np.exp(-lag_dff / (TAU_DFF_S * fps))
    m = int(round(3 * SIGMA_SPIKES_S * fps))
    lag_spk = np.arange(-m, m + 1)
    w_spk = np.exp(-0.5 * (lag_spk / (SIGMA_SPIKES_S * fps)) ** 2)

    # ---- measures as functions of a set of frames, each returning (value, number of frames)
    def share(flag, among=None):
        def fn(mask):
            mm = mask if among is None else mask & among
            return (float(flag[mm].mean()) if mm.any() else np.nan), int(mm.sum())

        return fn

    def spread(diff):
        return lambda mask: (hp.circ_sd_deg(diff[mask]), int(np.isfinite(diff[mask]).sum()))

    def direction(diff):
        return lambda mask: (hp.mean_vector(diff[mask])[1], int(np.isfinite(diff[mask]).sum()))

    track = moving & valid & reported  # frames a tuning curve uses, both estimates present

    def tracking_factor(mask):
        return hp.mean_vector(d0[mask & track])[0], int((mask & track).sum())

    def decode_floor(mask):
        mm = mask & track
        return (float(np.median(np.abs(d0[mm]))) if mm.any() else np.nan), int(mm.sum())

    def lag_factor(lags, weights):
        def fn(mask):
            mm = mask & moving & reported
            return abs(hp.lag_attenuation(hd, mm, lags, weights)[0]), int(mm.sum())

        return fn

    def still_sd(angle):  # median over windows of 1 s of stillness; n is the number of windows
        def fn(mask):
            sd = hp.window_circ_sd(angle, mask & good & (state == 0), win)
            return (float(np.median(sd)) if sd.size else np.nan), int(sd.size)

        return fn

    per_state = {  # computed for all frames and for each movement state
        "agree_sd": ("deg", spread(d)),
        "agree_mean": ("deg", direction(d)),
        **{f"gross{thr}": ("share of frames", share(gross[thr], valid)) for thr in GROSS},
        **{f"low_{kp}": ("share of frames", share(low[kp])) for kp in (*HEAD, "any")},
        "hd_missing": ("share of frames", share(~reported)),
        **{f"{e}_minus_ears_sd": ("deg", spread(neck[e])) for e in neck},
        **{f"{e}_minus_ears_mean": ("deg", direction(neck[e])) for e in neck},
    }
    own_frames = {  # measures with their own set of frames: (state, unit, function)
        "mvl_factor_tracking": ("moving", "factor", tracking_factor),
        "decode_floor_deg": ("moving", "deg", decode_floor),
        "mvl_factor_dff": ("moving", "factor", lag_factor(lag_dff, w_dff)),
        "mvl_factor_spikes": ("moving", "factor", lag_factor(lag_spk, w_spk)),
        "travel_opposite": ("fast_travel", "share of frames", travel_opposite),
    }
    fast_component = {
        f"still_sd_{name}": still_sd(a)
        for name, a in (("fused", hd), *est.items(), ("ears_raw", ears_raw))
    }

    everything = np.ones(n, dtype=bool)
    animal = exp_id.split("_")[-1]
    s = {
        "exp_id": exp_id,
        "animal": animal,
        "tether_marked": marked,
        "fps": fps,
        "minutes": good.sum() / fps / 60.0,
        "likelihood_cutoff": cut,
        "ear_distance_px": ear_px,
        "both_estimates": valid.sum() / good.sum(),
    }
    rows_light = []

    def record(measure, st, unit, fn, mask):
        if st in ("all", "moving", "fast_travel"):
            s[measure] = fn(mask)[0]
        (lv, ln), (dv, dn) = fn(mask & light), fn(mask & ~light)
        rows_light.append(
            dict(exp_id=exp_id, animal=animal, measure=measure, state=st, unit=unit)
            | dict(light=lv, dark=dv, n_light=ln, n_dark=dn)
        )

    state_masks = {"all": good} | {nm: good & (state == i) for i, nm in enumerate(STATES)}
    for st, mask in state_masks.items():
        for measure, (unit, fn) in per_state.items():
            record(measure, st, unit, fn, mask)
    for measure, (st, unit, fn) in own_frames.items():
        record(measure, st, unit, fn, good)
    for measure, fn in fast_component.items():
        s[measure] = fn(everything)[0]
        record(measure, "still", "deg", fn, everything)

    # ---- the two terms of the cost for tuning, and the size of the displacement in time
    s["mvl_factor_tracking_each"] = float(np.sqrt(s["mvl_factor_tracking"]))
    for name, lags, weights in (("dff", lag_dff, w_dff), ("spikes", lag_spk, w_spk)):
        z, hist = hp.lag_attenuation(hd, moving & reported, lags, weights)
        s[f"shift_{name}_deg"] = float(np.degrees(np.angle(z)))
        s[f"turn_{name}_median_deg"] = hp.histogram_quantile(hist, 0.5)
        s[f"turn_{name}_p90_deg"] = hp.histogram_quantile(hist, 0.9)
    omega = np.radians(k["ahv_deg_s"].astype(float)[moving])
    omega = omega[np.isfinite(omega)]
    s["mvl_factor_dff_ahv"] = float(abs(np.mean(1.0 / (1.0 - 1j * omega * TAU_DFF_S))))
    s["mvl_factor_spikes_ahv"] = float(np.mean(np.exp(-0.5 * (omega * SIGMA_SPIKES_S) ** 2)))
    s["ahv_abs_median_deg_s"] = float(np.degrees(np.median(np.abs(omega))))
    s["agree_mad_deg"] = float(np.median(np.abs(d0[valid])))
    s["n_fast_travel"] = travel_opposite(good)[1]

    # ---- episodes of gross disagreement and what the fused direction does in them
    flag = valid & gross[90]
    starts, lengths = hp.run_lengths(flag)
    judged, away = hp.follows_episode(hd, starts, lengths, look_back=win, horizon=win)
    n_flag = max(int(flag.sum()), 1)
    with np.errstate(invalid="ignore"):
        near = {e: np.abs(hp.wrap_deg(hd - est[e])) < 45 for e in ("ears", "nose_head")}
    s |= {
        "n_episodes": starts.size,
        "episodes_per_min": starts.size / s["minutes"],
        "episode_median_s": float(np.median(lengths) / fps) if starts.size else np.nan,
        "episode_p90_s": float(np.percentile(lengths, 90) / fps) if starts.size else np.nan,
        "gross90_in_long_episodes": float(lengths[lengths > win].sum() / n_flag),
        "gross90_fused_reported": float((flag & reported).sum() / n_flag),
        "gross90_fused_with_ears": float((flag & near["ears"]).sum() / n_flag),
        "gross90_fused_with_nose_head": float((flag & near["nose_head"]).sum() / n_flag),
        "episode_frames_judged": int(judged.sum()),
        "fused_away_in_episode": float(away.sum() / max(int(judged.sum()), 1)),
        "fused_away_of_all_frames": float(away.sum() / (good & reported).sum()),
    }

    # ---- by head direction, square, speed, state, lights, time after a switch
    first = np.zeros(n, dtype=bool)
    for sw in np.flatnonzero(np.diff(light.astype(np.int8))) + 1:
        first[sw : sw + win] = True
    h_code = np.where(np.isfinite(heading), np.floor(heading / 10.0) % 36, -1).astype(int)
    sq_code = square.astype(int)
    variables = {
        "heading": (h_code, [str(10 * i + 5) for i in range(36)]),
        "square": (sq_code, [str(i) for i in range(N_SQ)]),  # index into MAZE.cell_list
        "speed": (np.where(np.isfinite(speed), np.digitize(speed, SPEED_EDGES), -1), SPEED_LABELS),
        "state": (np.where(state <= 2, state, -1), STATES),
        "light": (light.astype(int), ("dark", "light")),
        "after_switch": (
            2 * light.astype(int) + (~first).astype(int),
            ("first_s_dark", "rest_dark", "first_s_light", "rest_light"),
        ),
    }
    rows_bin = []
    for var, (code, labels) in variables.items():
        nb = len(labels)
        n_both, mean, sd = hp.binned_offset(d0[valid], code[valid], nb)
        cols = {
            "n_frames": np.bincount(code[good & (code >= 0)], minlength=nb),
            "n_both": n_both.astype(int),
            "offset_mean_deg": mean,
            "offset_sd_deg": sd,
            **{f"gross{thr}": share_by(code, nb, gross[thr], valid) for thr in GROSS},
            **{f"low_{kp}": share_by(code, nb, low[kp], good) for kp in (*HEAD, "any")},
            "hd_missing": share_by(code, nb, ~reported, good),
        }
        rows_bin += [
            dict(exp_id=exp_id, variable=var, bin=lab) | {c: v[i] for c, v in cols.items()}
            for i, lab in enumerate(labels)
        ]
        if var == "heading":  # offset = sum over h of amplitude * cos(h * (heading - peak))
            centre = np.radians(10.0 * np.arange(36) + 5.0)
            for h in (1, 2, 4):
                z = 2.0 * np.mean(mean * np.exp(-1j * h * centre))
                s[f"offset_heading_h{h}_deg"] = float(abs(z))
                s[f"offset_heading_h{h}_peak_deg"] = float(
                    np.degrees(-np.angle(z)) / h % (360 / h)
                )

    # ---- offset that repeats between odd and even light cycles (period 120 s)
    half = np.floor((t - t[0]) / 120.0).astype(int) % 2
    cell = np.where((h_code >= 0) & (sq_code >= 0), sq_code * 36 + h_code, -1)
    for name, code, nb in (
        ("heading", h_code, 36),
        ("square", sq_code, N_SQ),
        ("map", cell, N_SQ * 36),
    ):
        a, b = (
            hp.binned_offset(d0[valid & (half == i)], code[valid & (half == i)], nb)
            for i in (0, 1)
        )
        s[f"offset_rep_sd_{name}"] = hp.repeatable_sd(a[1], b[1], a[0], b[0])
    n_cell, mean_cell, _ = hp.binned_offset(d0[valid], cell[valid], N_SQ * 36)
    rows_map = [
        dict(exp_id=exp_id, square=i // 36, heading=10 * (i % 36) + 5)
        | dict(n_frames=int(n_cell[i]), offset_mean_deg=mean_cell[i])
        for i in np.flatnonzero(n_cell >= 20)
    ]
    return s, rows_light, rows_bin, rows_map


def labels(champion: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Error against the human labels on the held-out frames: per frame, and a summary."""
    snapshot = f"*snapshot_best-{champion['snapshot']}-results.csv"
    if not list((EVAL.parent / "eval").glob(snapshot)):
        raise SystemExit(f"{EVAL.parent}: not the evaluation of snapshot {champion['snapshot']}")
    with open(EVAL) as f:
        test = [fr for fr in json.load(f)["per_frame"] if fr["split"] == "test"]
    light_on: dict[str, tuple[str, np.ndarray]] = {}
    rows = []
    for fr in test:
        ses = fr["session"]
        if ses not in light_on:
            (pose,) = (QC / "pose").glob(f"sub-*/ses-*/{ses}*.h5")
            sub, s = pose.parts[-3], pose.parts[-2]
            exp_id = f"{s[4:12]}_{s[13:15]}_{s[15:17]}_{s[17:19]}_{sub[4:]}"
            pose_file(exp_id, champion)
            with h5py.File(KIN / f"{exp_id}.kinematics.h5") as h:
                light_on[ses] = (exp_id, h["light_on"][:].astype(bool))
        exp_id, lit = light_on[ses]
        frame = int(fr["frame_id"][6:12])
        i = int(np.abs(source_frames(lit.size, CAMERA_FPS) - frame).argmin())

        def pt(which, kp, fr=fr):
            return np.array(fr[which].get(kp) or [np.nan, np.nan], dtype=float)

        g, p = ({kp: pt(w, kp) for kp in HEAD} for w in ("gt", "pred"))

        def ears(q):
            return _ear_perpendicular_angle(*q["left_ear"], *q["right_ear"])

        def nose_head(q):
            return _vector_angle_deg(*q["head_midpoint"], *q["nose_tip"])

        rows.append(
            dict(session=ses, exp_id=exp_id, frame=frame, light=bool(lit[i]))
            | {f"err_px_{kp}": float(np.hypot(*(p[kp] - g[kp]))) for kp in HEAD}
            | dict(
                err_deg_ears=float(hp.wrap_deg(ears(p) - ears(g))),
                err_deg_nose_head=float(hp.wrap_deg(nose_head(p) - nose_head(g))),
                dist_px_ears=float(np.hypot(*(g["left_ear"] - g["right_ear"]))),
                dist_px_nose_head=float(np.hypot(*(g["nose_tip"] - g["head_midpoint"]))),
            )
        )
    tab = pd.DataFrame(rows)
    out = []
    rng = np.random.default_rng(20270101)

    def add(quantity, of, value, n):
        out.append(dict(quantity=quantity, of=of, value=float(value), n=int(n)))

    def rms(kp):
        return np.sqrt((tab[f"err_px_{kp}"].dropna() ** 2).mean())

    for kp in HEAD:
        e = tab[f"err_px_{kp}"].dropna()
        add("pixel error: median (px)", kp, e.median(), e.size)
        add("pixel error: rms (px)", kp, rms(kp), e.size)
    for name, a, b in (
        ("ears", "left_ear", "right_ear"),
        ("nose_head", "nose_tip", "head_midpoint"),
    ):
        e = tab[f"err_deg_{name}"].dropna()
        size = e.abs()
        dist = tab[f"dist_px_{name}"].median()
        # a radial error with median m and the same SD on both axes has rms m / sqrt(ln 2)
        from_median = [tab[f"err_px_{kp}"].median() / np.sqrt(np.log(2.0)) for kp in (a, b)]
        r, mean = hp.mean_vector(e)
        add("distance between the two keypoints: median (px)", name, dist, e.size)
        add("angular error measured: median size (deg)", name, size.median(), e.size)
        add(
            "angular error measured: 1.4826 x median size (deg)",
            name,
            1.4826 * size.median(),
            e.size,
        )
        add("angular error measured: circular SD (deg)", name, hp.circ_sd_deg(e), e.size)
        add("angular error measured: mean (deg)", name, mean, e.size)
        add("angular error measured: factor on mean vector length", name, r, e.size)
        add("angular error measured: share above 45 deg", name, (size > 45).mean(), e.size)
        derived = hp.angle_sd_from_point_error(rms(a), rms(b), dist)
        add("angular SD derived from the rms pixel error (deg)", name, derived, e.size)
        derived = hp.angle_sd_from_point_error(*from_median, dist)
        add("angular SD derived from the median pixel error (deg)", name, derived, e.size)
        for lab, sel in (("lights on", tab.light), ("lights off", ~tab.light)):
            part = tab.loc[sel, f"err_deg_{name}"].dropna().abs()
            add(
                f"angular error measured, {lab}: median size (deg)", name, part.median(), part.size
            )
        lit, where = tab.light.values[e.index], tab.exp_id.values[e.index]

        def on_minus_off(lights, size=size.values):
            return np.median(size[lights]) - np.median(size[~lights])

        null = np.empty(10000)
        for i in range(null.size):
            shuffled = lit.copy()
            for rec in np.unique(where):
                shuffled[where == rec] = rng.permutation(lit[where == rec])
            null[i] = on_minus_off(shuffled)
        obs = on_minus_off(lit)
        add("angular error measured, lights on minus off: median size (deg)", name, obs, e.size)
        p = (1 + (np.abs(null) >= abs(obs) - 1e-12).sum()) / (null.size + 1)
        add("the same: p, lights permuted within recording", name, p, e.size)
    return tab, pd.DataFrame(out)


def paired(a, b, animals, first: str, second: str) -> dict:
    """Mean over recordings of ``a - b``; hierarchical bootstrap over mice, then recordings."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    ok = np.isfinite(a) & np.isfinite(b)
    a, b, animals = a[ok], b[ok], np.asarray(animals)[ok]
    r = mean_difference_test(a, b, animals)
    per_mouse = pd.Series(a - b).groupby(animals).mean()
    return {
        "n_recordings": r["n_cells"],
        "n_mice": r["n_mice"],
        f"{first}_median": float(np.median(a)),
        f"{second}_median": float(np.median(b)),
        "diff_mean": r["est"],
        "lo": r["lo"],
        "hi": r["hi"],
        "p": r["p"],
        f"mice_higher_{first}": int((per_mouse > 0).sum()),
        f"mice_higher_{second}": int((per_mouse < 0).sum()),
    }


def main() -> None:
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    with open(QC / "dlc-champion.json") as f:
        champion = json.load(f)
    with open(ROOT / "metadata" / "imaging" / "animals.csv", newline="") as f:
        celltype = {r["animal_id"]: r["celltype"] for r in csv.DictReader(f)}
    with open(ROOT / "metadata" / "imaging" / "experiments.csv", newline="") as f:
        exps = [
            r["exp_id"] for r in csv.DictReader(f) if r["exclude"] != "1" or r["exp_id"] in ALSO
        ]
    recs, light, bins, maps = [], [], [], []
    for e in sorted(exps):
        s, rl, rb, rm = one(e, champion)
        recs.append(s)
        light += rl
        bins += rb
        maps += rm
        print(f"{e}  {time.time() - t0:5.0f} s", flush=True)

    rec = pd.DataFrame(recs)
    rec.insert(2, "celltype", rec.animal.map(celltype))
    rec.to_csv(OUT / "recordings.csv", index=False)
    num = rec.select_dtypes("number").columns
    mouse = rec.groupby(["animal", "celltype"])[num].mean()
    mouse.insert(0, "n_recordings", rec.groupby(["animal", "celltype"]).size())
    mouse.to_csv(OUT / "per-mouse.csv")
    q = rec[num].quantile([0.5, 0.25, 0.75, 0.0, 1.0]).T
    q.columns = ["median", "q25", "q75", "min", "max"]
    q.insert(0, "n_mice", rec.animal.nunique())
    q.insert(0, "n_recordings", rec[num].notna().sum())
    q.to_csv(OUT / "summary.csv", index_label="measure")

    by = pd.DataFrame(light)
    by.insert(2, "celltype", by.animal.map(celltype))
    by.to_csv(OUT / "by-light.csv", index=False)
    tests = pd.DataFrame(
        dict(measure=measure, state=st, unit=unit)
        | paired(g.light, g.dark, g.animal, "light", "dark")
        for (measure, st, unit), g in by.groupby(["measure", "state", "unit"], sort=False)
    )
    tests.to_csv(OUT / "light-dark.csv", index=False)
    bins = pd.DataFrame(bins)
    bins.to_csv(OUT / "by-bin.csv", index=False)
    pd.DataFrame(maps).to_csv(OUT / "offset-map.csv", index=False)
    # first second after a switch of the lights against the rest of that light period
    switch = bins[bins.variable == "after_switch"]
    after = []
    for col in (
        "low_any",
        *(f"low_{kp}" for kp in HEAD),
        "hd_missing",
        "gross45",
        "offset_sd_deg",
    ):
        w = switch.pivot(index="exp_id", columns="bin", values=col)
        animals = w.index.str.split("_").str[-1]
        for to in ("dark", "light"):
            first, rest = w[f"first_s_{to}"], w[f"rest_{to}"]
            after.append(
                dict(measure=col, switch_to=to) | paired(first, rest, animals, "first_s", "rest")
            )
    after = pd.DataFrame(after)
    after.to_csv(OUT / "after-switch.csv", index=False)
    lab, lab_sum = labels(champion)
    lab.to_csv(OUT / "labels.csv", index=False)
    lab_sum.to_csv(OUT / "labels-summary.csv", index=False)

    pd.set_option("display.width", 220, "display.max_rows", 400, "display.max_columns", 30)
    print(
        f"\n{len(rec)} recordings, {rec.animal.nunique()} mice; tether periods not marked in "
        f"{int((~rec.tether_marked).sum())}"
    )
    print("\nOver recordings\n", q.round(4).to_string())
    print("\nLights on against off\n", tests.round(4).to_string(index=False))
    print("\nFirst second after a switch\n", after.round(4).to_string(index=False))
    print("\nHuman labels, held-out frames\n", lab_sum.round(3).to_string(index=False))
    print(f"\n{time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
