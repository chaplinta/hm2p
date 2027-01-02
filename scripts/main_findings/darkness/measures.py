"""Behaviour with the room lights on and off, beyond the time spent immobile. Local, read-only.

Question: does the removal of visual cues change behaviour beyond the time spent immobile, is
a change a transient at the switch or sustained, and could it come from the tracking?

Recordings: the 23 of the analysis and the two left out for imaging quality alone (25
recordings, 15 mice; not 20221117_13_20_31_1118317). In the recordings whose sheet entry
``bad_behav_times`` is "?" the periods in which the tether held the mouse are not marked
(``tether_unknown``); every result is also given without them.

Inputs, all local
  results/main-findings/sync/sub-*/ses-*/sync.h5        behaviour at the imaging frames
      (``load_behaviour`` of egocentric/compute.py); frames in ``bad_frames`` are left out
  results/main-findings/behaviour/behaviour.json        route, peeks and junction passes of
      behaviour/compute.py (times in seconds from the first camera frame) and the entropy of
      the choice at junctions with the lights on and off
  results/rerun-2026-12-26/kin-flat/<exp_id>.kinematics.h5   time of the first camera frame
  results/main-findings/hd_precision/by-light.csv, after-switch.csv   precision of the
      tracking with the lights on and off (task "tracking and head-direction precision",
      scripts/main_findings/hd_precision/compute.py)

Light periods: the stretch from one switch of the lights to the next, used when it lasts 60 s
within 5 s. The time before the first switch and after the last is not used.

Measures. Each continuous measure is the mean of a value per frame (darkness_stats.py):
  frac_still, frac_spot, frac_travel   share of the usable frames in each ``move_state``
  speed_*      head speed, cm/s (``speed_head_smooth_cm_s``)
  ahv_*        absolute angular head velocity, deg/s
  midline_*    distance of the head from the midline of the corridor, across its axis, in
               maze squares (0 on the midline, 0.5 at a wall); the seven corridor squares
               only, junctions and dead ends left out
  headbody_*   circular variance of the angle of the head on the body about its mean
               direction in the recording: mean of 1 - cos(angle - mean direction)
with * = moving (on the spot or travelling), spot or travel: the frames the mean is taken over.
  headbody_far_moving    share of the moving frames in which that angle is more than 135 deg
               from its mean direction: the head direction or the body axis is reversed. The
               other task found the head direction opposite to the direction of fast travel
               more often in the dark, so these frames are counted apart, and
  headbody_near_moving   is headbody_moving without them
Events, from the route of behaviour/compute.py, per minute with the head in a maze square
(``*_per_min``) and per minute of that time in which the mouse moved (``*_per_moving_min``):
  moves      moves between squares
  peeks      peeks into a neighbouring square
  dead_end   entries of a dead end
choice_entropy: entropy of the arm taken at a junction given the junction and the arm of
entry (``hm2p.maze.route_measures.choice_entropy_bits``), from all passes with the lights on
and all with them off; a minute holds too few passes for it.

Comparison of light with dark. A measure is computed in every light period, and each period
is compared with the mean of the two periods of the other light either side of it
(``darkness_stats.flank_difference``), which removes the decline of activity over a recording.
One value per recording (five or more such periods): the mean of those differences, light
minus dark. Over recordings: mean, with a bootstrap over mice and then recordings
(``cell_level.cell_test``; Saravanan et al. 2020, reference in that module). Penk+ against
Penk-negative CamKII+ mice: one value per mouse, exact permutation over mice
(``mouse_level.stratified_permutation``).

Time course. Bins of 10 s from the switch, 0 to 60 s, after lights off and after lights on;
per recording the mean over the frames of all periods. Three contrasts per recording: the
first 10 s minus the last 30 s of the dark period, the same for the light period, and the
last 30 s in light minus the last 30 s in the dark. The first 10 s are also given in bins of
1 s. Events are pooled over the periods and recordings of each mouse (rate = events / minutes),
and over mice with a bootstrap over mice and then light periods; the entropy of the choice at
junctions is computed from the passes pooled over mice. It has no interval per bin: mice
differ in the arms they prefer, a resample holds fewer different mice than the data, and the
entropy of its pooled passes is lower for that reason alone. The contrasts between bins are
differences within a resample and keep their intervals.

First minute. Every recording begins with 60 s of darkness before the first switch. That
stretch is not a light period here, but the blocks "dark" of behaviour.json and the
comparisons of activity between light and dark on the page count it as dark. The state
shares, speed and event rates in it are given beside those of the later dark periods.

Tracking. In frames in which the mouse is still (``move_state`` 0) the head speed and the
angular head velocity are close to the error of the tracking (an upper limit: the head can
move a little while the mouse is still); so is the variance of the head-on-body angle within
windows of 1 s. From those floors with the lights on and off: the value each measure would
have in the dark if the behaviour were that of the light and only the floor changed
(``darkness_stats.with_other_floor``, ``with_other_jitter``). Beside it the light-minus-dark
difference of three measures of the other task in the same recording.

Output, in results/main-findings/darkness/
  recordings-info.csv   one row per recording
  recordings.csv        one row per recording and measure: light, dark, light minus dark
  periods.csv           one row per recording and light period, every measure
  summary.csv           one row per measure over recordings
  timecourse.csv, timecourse-summary.csv, contrasts.csv
  events-mice.csv, events-summary.csv, events-contrasts.csv, choice-mice.csv
  tracking.csv, tracking-summary.csv, tracking-after-switch.csv
  first-minute.csv, first-minute-summary.csv

Usage: PYTHONPATH=src results/venv-qc/bin/python scripts/main_findings/darkness/measures.py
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
from scipy.stats import spearmanr

from hm2p.analysis.mixed_stats import hierarchical_bootstrap

ROOT = Path(os.environ.get("HM2P_ROOT", str(Path(__file__).resolve().parents[3])))
sys.path.insert(0, str(ROOT / "scripts" / "main_findings"))
sys.path.insert(0, str(ROOT / "scripts" / "main_findings" / "egocentric"))
import darkness_stats as ds  # noqa: E402
from cell_level import cell_test  # noqa: E402
from compute import CELLS, MAZE, load_behaviour  # noqa: E402  (egocentric/compute.py)
from mouse_level import stratified_permutation  # noqa: E402

F = ROOT / "results" / "main-findings"
OUT = F / "darkness"
KIN = ROOT / "results" / "rerun-2026-12-26" / "kin-flat"
HD = F / "hd_precision"
# excluded from the analysis for imaging quality alone; their behaviour is used here
ALSO = ("20211028_10_22_38_1114356", "20220804_13_52_02_1117646")
PERIOD_S, PERIOD_TOL_S = 60.0, 5.0
BIN_S, N_BINS = 10.0, 6
FINE_S, N_FINE = 1.0, 10
LATE = (3, 4, 5)  # bins of the last 30 s
MIN_FRAMES = 20  # frames of a kind in a light period before its mean is used (about 2 s)
MIN_USABLE_S = 30.0  # usable time in a light period for a share of time or a rate
MIN_MOVING_S = 10.0  # moving time in a light period for a rate per minute of movement
MIN_BIN_FRAMES = 30  # frames in a time bin of a recording, all periods together
MIN_PERIODS = 5  # periods with both neighbours before a recording has a difference
MIN_PASSES = 30  # junction passes for an entropy (hm2p.maze.route_measures)
FEW_EVENTS = 5
FIRST = (
    "frac_still",
    "frac_spot",
    "frac_travel",
    "speed_moving",
    "ahv_moving",
    "moves_per_min",
    "peeks_per_min",
    "dead_end_per_min",
)  # measures given for the stretch before the first switch
FAR_DEG = 135.0  # head-on-body angle further than this from its mean direction: reversed
N_BOOT, N_BOOT_COURSE = 10000, 2000

STATES = (("still", 0), ("spot", 1), ("travel", 2))
KINDS = ("moving", "spot", "travel")
EVENTS = ("moves", "peeks", "dead_end")
UNITS = {
    "frac": "share of time",
    "speed": "cm/s",
    "ahv": "deg/s",
    "midline": "maze squares",
    "headbody": "circular variance",
    "moves": "per min",
    "peeks": "per min",
    "dead": "per min",
    "choice": "bits",
}
# the measures named in the plan of the analysis; the others split them by movement state or
# count events per minute of movement
PRIMARY = (
    "frac_still",
    "frac_spot",
    "frac_travel",
    "speed_moving",
    "ahv_moving",
    "midline_moving",
    "headbody_moving",
    "moves_per_min",
    "peeks_per_min",
    "dead_end_per_min",
    "choice_entropy",
)
CONTINUOUS = [
    *(f"frac_{k}" for k, _ in STATES),
    *(f"{m}_{k}" for m in ("speed", "ahv", "midline", "headbody") for k in KINDS),
    "headbody_near_moving",
    "headbody_far_moving",
]
RATES = [f"{e}_{d}" for e in EVENTS for d in ("per_min", "per_moving_min")]
MEASURES = [*CONTINUOUS, *RATES, "choice_entropy"]

TYPES = np.array([MAZE.node_types[c] for c in MAZE.cell_list])
AXIS = np.where(TYPES == "corridor", ds.straight_axis(MAZE.cell_list, MAZE.adj), -1)


def sheet(name: str) -> list[dict]:
    with open(ROOT / "metadata" / "imaging" / name, newline="") as fh:
        return list(csv.DictReader(fh))


ANIMALS = {r["animal_id"]: r["celltype"] for r in sheet("animals.csv")}
SHEET = sorted(
    (
        r
        for r in sheet("experiments.csv")
        if str(r["exclude"]).strip() != "1" or r["exp_id"] in ALSO
    ),
    key=lambda r: r["exp_id"],
)


def mean_of(values) -> float:
    """Mean of the finite values; NaN with none."""
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    return float(v.mean()) if v.size else float("nan")


def rate(count, minutes) -> float:
    """Events per minute; NaN without time."""
    return float(count / minutes) if minutes > 0 else float("nan")


def one(r: dict, beh: dict) -> dict:
    """Every measure of one recording: per light period, per time bin, and the tracking floors."""
    e = r["exp_id"]
    animal = e.split("_")[-1]
    b = load_behaviour(e)
    t, light, st, fps = b["t"], b["light"], b["state"], b["fps"]
    usable = ~b["bad"] & np.isin(st, (0, 1, 2))
    sw = np.flatnonzero(np.diff(light.astype(int))) + 1
    n_p = sw.size
    period, tbin = ds.switch_bins(t, t[sw], BIN_S, N_BINS)
    _, fine = ds.switch_bins(t, t[sw], FINE_S, N_FINE)
    complete = np.zeros(n_p, dtype=bool)
    complete[:-1] = np.abs(np.diff(t[sw]) - PERIOD_S) <= PERIOD_TOL_S
    p_light = light[sw]
    inp = (period >= 0) & complete[np.maximum(period, 0)] & (tbin >= 0)
    code_p = np.where(inp, period, -1)
    code_l = np.where(inp, light.astype(int), -1)
    code_pb = np.where(inp, period * N_BINS + tbin, -1)
    code_b = np.where(inp, light * N_BINS + tbin, -1)
    code_f = np.where(inp & (fine >= 0), light * N_FINE + fine, -1)

    # one value per frame for every continuous measure
    moving = usable & np.isin(st, (1, 2))
    kinds = {"moving": moving, "spot": usable & (st == 1), "travel": usable & (st == 2)}
    hb = b["headbody"]
    centre = np.angle(np.nanmean(np.exp(1j * np.radians(hb[moving]))))
    frame = {f"frac_{k}": np.where(usable, st == c, np.nan) for k, c in STATES}
    values = {
        "speed": b["speed"],
        "ahv": np.abs(b["ahv"]),
        "midline": ds.midline_distance(b["px"], b["py"], b["square"], CELLS, AXIS),
        "headbody": 1.0 - np.cos(np.radians(hb) - centre),
    }
    for k, m in kinds.items():
        for name, v in values.items():
            frame[f"{name}_{k}"] = np.where(m, v, np.nan)
    far = values["headbody"] > 1.0 - np.cos(np.radians(FAR_DEG))  # NaN compares as False
    frame["headbody_near_moving"] = np.where(moving & ~far, values["headbody"], np.nan)
    frame["headbody_far_moving"] = np.where(moving & np.isfinite(hb), far, np.nan)

    per, pooled, n_pooled, course, fine_course = {}, {}, {}, {}, {}
    for m, v in frame.items():
        need = int(MIN_USABLE_S * fps) if m.startswith("frac") else MIN_FRAMES
        per[m] = ds.group_mean(v, code_p, n_p, need)[0]
        pooled[m], n_pooled[m] = ds.group_mean(v, code_l, 2)
        course[m] = ds.group_mean(v, code_b, 2 * N_BINS, MIN_BIN_FRAMES)
        fine_course[m] = ds.group_mean(v, code_f, 2 * N_FINE, MIN_BIN_FRAMES)

    # events of the route, on the clock of the imaging frames
    s = beh["summary"]
    with h5py.File(KIN / f"{e}.kinematics.h5") as h:
        t0 = float(h["frame_times"][0])
    route = {k: np.array(v, dtype=float) for k, v in s["route"].items()}
    dead = TYPES[route["square"].astype(int)] == "dead_end"
    event_t = {
        "moves": route["t_in"][route["start"] == 0] + t0,
        "peeks": np.array(s["peeks"]["t"], dtype=float) + t0,
        "dead_end": route["t_in"][dead & (route["filled"] == 0)] + t0,
    }
    in_maze = usable & (b["square"] >= 0)
    shape = (n_p, N_BINS)
    minutes = {
        "per_min": np.bincount(code_pb[in_maze & inp], minlength=n_p * N_BINS).reshape(shape),
        "per_moving_min": np.bincount(
            code_pb[in_maze & moving & inp], minlength=n_p * N_BINS
        ).reshape(shape),
    }
    minutes = {k: v / fps / 60.0 for k, v in minutes.items()}
    least = {"per_min": MIN_USABLE_S / 60.0, "per_moving_min": MIN_MOVING_S / 60.0}
    counts = {}
    for name, et in event_t.items():
        ep, eb = ds.switch_bins(et, t[sw], BIN_S, N_BINS)
        ok = (ep >= 0) & (eb >= 0)
        ok[ok] = complete[ep[ok]]
        counts[name] = np.bincount(ep[ok] * N_BINS + eb[ok], minlength=n_p * N_BINS).reshape(shape)
        c = counts[name].sum(axis=1)
        for d, mins in minutes.items():
            m, mp = f"{name}_{d}", mins.sum(axis=1)
            with np.errstate(invalid="ignore", divide="ignore"):
                per[m] = np.where(complete & (mp >= least[d]), c / mp, np.nan)
            pooled[m] = np.array(
                [
                    rate(c[complete & (p_light == li)].sum(), mp[complete & (p_light == li)].sum())
                    for li in (False, True)
                ]
            )
            n_pooled[m] = np.array([c[complete & (p_light == li)].sum() for li in (False, True)])

    rows = []
    for m in [*CONTINUOUS, *RATES]:
        d, n = ds.flank_difference(per[m], p_light)
        rows.append(
            {
                "measure": m,
                "light": pooled[m][1],
                "dark": pooled[m][0],
                "diff": d if n >= MIN_PERIODS else np.nan,
                "n_periods": n,
                "n_light": int(n_pooled[m][1]),
                "n_dark": int(n_pooled[m][0]),
            }
        )
    blocks = {k: s["blocks"][k]["measures"] for k in ("light", "dark")}
    h_light, h_dark = (
        np.nan if blocks[k]["choice_entropy_bits"] is None else blocks[k]["choice_entropy_bits"]
        for k in ("light", "dark")
    )
    rows.append(
        {
            "measure": "choice_entropy",
            "light": h_light,
            "dark": h_dark,
            "diff": h_light - h_dark,
            "n_periods": np.nan,
            "n_light": int(blocks["light"]["passes"]),
            "n_dark": int(blocks["dark"]["passes"]),
        }
    )

    use = np.flatnonzero(complete)
    periods = pd.DataFrame(
        {
            "period": use,
            "light": p_light[use].astype(int),
            "t_start": t[sw][use],
            **{m: per[m][use] for m in [*CONTINUOUS, *RATES]},
        }
    )
    pb = np.repeat(use, N_BINS), np.tile(np.arange(N_BINS), use.size)
    events = pd.DataFrame(
        {
            "period": pb[0],
            "light": p_light[pb[0]].astype(int),
            "bin": pb[1],
            **{k: v[pb] for k, v in minutes.items()},
            **{k: v[pb] for k, v in counts.items()},
        }
    )
    ps = s["passes"]
    pp, pbin = ds.switch_bins(np.array(ps["t"], dtype=float) + t0, t[sw], BIN_S, N_BINS)
    ok = (pp >= 0) & (pbin >= 0)
    ok[ok] = complete[pp[ok]]
    passes = pd.DataFrame(
        {
            "period": pp[ok],
            "light": p_light[pp[ok]].astype(int),
            "bin": pbin[ok],
            **{k: np.array(ps[k], dtype=int)[ok] for k in ("junction", "arm_in", "arm_out")},
        }
    )

    # what the measures read in frames in which the mouse is still
    still = usable & (st == 0) & inp
    floors = {}
    for name, li in (("dark", False), ("light", True)):
        m = still & (light == li)
        floors[f"floor_speed_{name}"] = mean_of(b["speed"][m])
        floors[f"floor_ahv_{name}"] = mean_of(np.abs(b["ahv"][m]))
        floors[f"floor_headbody_{name}"], floors[f"n_windows_{name}"] = ds.window_dispersion(
            hb, m & np.isfinite(hb), int(round(fps))
        )

    # the stretch before the first switch, beside the complete dark periods
    before = usable & (t < t[sw[0]])
    first = []
    for m in FIRST:
        if m in frame:
            value = mean_of(frame[m][before])
        else:
            name = m.removesuffix("_per_min")
            n_before = (event_t[name] < t[sw[0]]).sum()
            value = rate(n_before, (in_maze & before).sum() / fps / 60.0)
        first.append({"measure": m, "first": value, "dark": pooled[m][0], "light": pooled[m][1]})
    first_info = {"first_s": float(t[sw[0]] - t[0]), "first_light": bool(light[0])}

    lengths = np.diff(t[sw])[complete[:-1]]
    info = {
        "exp_id": e,
        "animal": animal,
        "celltype": ANIMALS[animal],
        "in_analysis": str(r["exclude"]).strip() != "1",
        "tether_unknown": r["bad_behav_times"].strip() == "?",
        "fps": fps,
        "minutes": (t[-1] - t[0]) / 60.0,
        "switches": n_p,
        "periods": int(complete.sum()),
        "period_s": float(lengths.mean()) if lengths.size else np.nan,
        "usable_min": float((usable & inp).sum() / fps / 60.0),
        "bad_share": float(b["bad"].mean()),
        "mm_per_square": float(np.mean(s["fit"]["mm_per_square"])),
    }
    for df in (periods, events, passes):
        df.insert(0, "animal", animal)
        df.insert(0, "exp_id", e)
    return {
        "info": info,
        "rows": [{**{k: info[k] for k in ID}, **row} for row in rows],
        "periods": periods,
        "events": events,
        "passes": passes,
        "course": course,
        "fine": fine_course,
        "floors": floors,
        "pooled": pooled,
        "first": [{**{k: info[k] for k in ID}, **first_info, **row} for row in first],
    }


ID = ("exp_id", "animal", "celltype", "tether_unknown")


def over_recordings(values, animals, n_boot: int = N_BOOT) -> dict:
    """Mean over recordings, bootstrap over mice and then recordings, and the mice by sign."""
    v, a = np.asarray(values, dtype=float), np.asarray(animals).astype(str)
    ok = np.isfinite(v)
    out = {k: np.nan for k in ("est", "lo", "hi", "p")}
    out.update(n_recordings=int(ok.sum()), n_mice=len(set(a[ok])), mice_above=0, mice_below=0)
    if out["n_mice"] < 2:
        return out
    r = cell_test(v, a, statistic=np.mean, n_boot=n_boot)
    mouse = pd.Series(v[ok]).groupby(a[ok]).mean()
    out.update({k: r[k] for k in ("est", "lo", "hi", "p")})
    out.update(mice_above=int((mouse > 0).sum()), mice_below=int((mouse < 0).sum()))
    return out


def between_celltypes(d: pd.DataFrame) -> dict:
    """One value per mouse, Penk+ against the others: exact permutation over mice."""
    mouse = (
        d.dropna(subset=["diff"])
        .groupby("animal")
        .agg(v=("diff", "mean"), ct=("celltype", "first"))
    )
    r = stratified_permutation(mouse.v, mouse.ct, np.zeros(len(mouse)), "penk")
    return {
        "penk": mean_of(mouse.v[mouse.ct == "penk"]),
        "nonpenk": mean_of(mouse.v[mouse.ct != "penk"]),
        "n_penk": int((mouse.ct == "penk").sum()),
        "n_nonpenk": int((mouse.ct != "penk").sum()),
        "celltype_delta": r["delta"],
        "celltype_p": r["p"],
    }


def pooled_over_mice(values, animals, statistic, n_boot: int = N_BOOT_COURSE) -> dict:
    """A statistic of rows pooled over mice, bootstrap over mice and then rows."""
    r = hierarchical_bootstrap(
        np.asarray(values, dtype=float), np.asarray(animals), statistic=statistic, n_boot=n_boot
    )
    return {"est": r["estimate"], "lo": r["ci_low"], "hi": r["ci_high"], "p": r["p_value"]}


def unit_of(measure: str) -> str:
    if measure == "headbody_far_moving":
        return "share of moving frames"
    return UNITS[measure.split("_")[0]] + (
        " of movement" if measure.endswith("per_moving_min") else ""
    )


if __name__ == "__main__":
    t_start = time.time()
    assert len(SHEET) == 25, len(SHEET)
    OUT.mkdir(parents=True, exist_ok=True)
    with open(F / "behaviour" / "behaviour.json") as fh:
        beh = {x["exp_id"]: x for x in json.load(fh)["entries"]}
    res = []
    for r in SHEET:
        res.append(one(r, beh[r["exp_id"]]))
        i = res[-1]["info"]
        print(f"{i['exp_id']} periods {i['periods']} usable {i['usable_min']:.1f} min", flush=True)
    info = pd.DataFrame([x["info"] for x in res])
    info.to_csv(OUT / "recordings-info.csv", index=False)
    rec = pd.DataFrame([row for x in res for row in x["rows"]])
    rec.to_csv(OUT / "recordings.csv", index=False)
    pd.concat([x["periods"] for x in res]).to_csv(OUT / "periods.csv", index=False)
    animals = info.animal.to_numpy()
    known = ~info.tether_unknown.to_numpy()

    # light against dark, one row per measure
    rows = []
    for m in MEASURES:
        d = rec[rec.measure == m]
        row = {
            "measure": m,
            "unit": unit_of(m),
            "primary": m in PRIMARY,
            "comparison": "all passes" if m == "choice_entropy" else "flanking periods",
            "light_mean": mean_of(d.light),
            "dark_mean": mean_of(d.dark),
            **over_recordings(d["diff"], d.animal),
            **between_celltypes(d),
        }
        k = over_recordings(d["diff"][~d.tether_unknown], d.animal[~d.tether_unknown])
        row.update({f"{key}_tether_known": k[key] for key in ("est", "lo", "hi", "n_recordings")})
        rows.append(row)
    summary = pd.DataFrame(rows)
    summary.to_csv(OUT / "summary.csv", index=False)

    # time course from the switch
    tc, tcs, con = [], [], []
    for width, key, n_bins in ((BIN_S, "course", N_BINS), (FINE_S, "fine", N_FINE)):
        for m in CONTINUOUS:
            val = np.array([x[key][m][0] for x in res]).reshape(len(res), 2, n_bins)
            cnt = np.array([x[key][m][1] for x in res]).reshape(len(res), 2, n_bins)
            for li in (0, 1):
                for j in range(n_bins):
                    tc += [
                        {
                            "width_s": width,
                            "exp_id": e,
                            "measure": m,
                            "light": li,
                            "bin": j,
                            "value": val[i, li, j],
                            "n": int(cnt[i, li, j]),
                        }
                        for i, e in enumerate(info.exp_id)
                    ]
                    if key == "course" or m in PRIMARY:
                        tcs.append(
                            {
                                "width_s": width,
                                "measure": m,
                                "light": li,
                                "bin": j,
                                **over_recordings(val[:, li, j], animals, N_BOOT_COURSE),
                            }
                        )
            if key == "course":
                with np.errstate(invalid="ignore"):
                    late = np.array(
                        [
                            [mean_of(val[i, li, list(LATE)]) for li in (0, 1)]
                            for i in range(len(res))
                        ]
                    )
                for name, v in (
                    ("first 10 s minus last 30 s, lights off", val[:, 0, 0] - late[:, 0]),
                    ("first 10 s minus last 30 s, lights on", val[:, 1, 0] - late[:, 1]),
                    ("last 30 s, lights on minus off", late[:, 1] - late[:, 0]),
                ):
                    con.append(
                        {
                            "measure": m,
                            "unit": unit_of(m),
                            "primary": m in PRIMARY,
                            "contrast": name,
                            **over_recordings(v, animals),
                            **{
                                f"{k}_tether_known": x
                                for k, x in over_recordings(v[known], animals[known]).items()
                                if k in ("est", "lo", "hi")
                            },
                        }
                    )
    pd.DataFrame(tc).to_csv(OUT / "timecourse.csv", index=False)
    pd.DataFrame(tcs).to_csv(OUT / "timecourse-summary.csv", index=False)
    pd.DataFrame(con).to_csv(OUT / "contrasts.csv", index=False)

    # events from the switch, pooled over the light periods of each mouse and over mice
    ev = pd.concat([x["events"] for x in res], ignore_index=True)
    mice = ev.groupby(["animal", "light", "bin"], as_index=False)[
        ["per_min", "per_moving_min", *EVENTS]
    ].sum()
    for e in EVENTS:
        for d in ("per_min", "per_moving_min"):
            mice[f"{e}_{d}"] = mice[e] / mice[d].where(mice[d] > 0)
        mice[f"{e}_few"] = mice[e] < FEW_EVENTS
    mice = mice.rename(columns={"per_min": "minutes", "per_moving_min": "moving_minutes"})
    mice.to_csv(OUT / "events-mice.csv", index=False)
    # one row per light period: events and minutes of the first 10 s and of the last 30 s
    key, cols = ["exp_id", "animal", "period", "light"], [*EVENTS, "per_min", "per_moving_min"]
    p4 = (
        ev[ev.bin == 0]
        .groupby(key)[cols]
        .sum()
        .join(ev[ev.bin.isin(LATE)].groupby(key)[cols].sum(), lsuffix="_first", rsuffix="_late")
        .reset_index()
    )
    on = (p4.light == 1).to_numpy()[:, None]
    evs, evc = [], []
    for e in EVENTS:
        for d in ("per_min", "per_moving_min"):
            for li in (0, 1):
                for j in range(N_BINS):
                    x = ev[(ev.light == li) & (ev.bin == j)]
                    r = pooled_over_mice(x[[e, d]], x.animal, ds.pooled_rate)
                    evs.append(
                        {
                            "event": e,
                            "per": d,
                            "light": li,
                            "bin": j,
                            "events": int(x[e].sum()),
                            "minutes": float(x[d].sum()),
                            "est": r["est"],
                            "lo": r["lo"],
                            "hi": r["hi"],
                        }
                    )
            first, late = [f"{e}_first", f"{d}_first"], [f"{e}_late", f"{d}_late"]
            for name, li in (
                ("first 10 s minus last 30 s, lights off", 0),
                ("first 10 s minus last 30 s, lights on", 1),
            ):
                x = p4[p4.light == li]
                evc.append(
                    {
                        "event": e,
                        "per": d,
                        "contrast": name,
                        **pooled_over_mice(
                            x[first + late], x.animal, ds.pooled_rate_difference, N_BOOT
                        ),
                    }
                )
            both = np.hstack([p4[late].to_numpy() * on, p4[late].to_numpy() * ~on])
            evc.append(
                {
                    "event": e,
                    "per": d,
                    "contrast": "last 30 s, lights on minus off",
                    **pooled_over_mice(both, p4.animal, ds.pooled_rate_difference, N_BOOT),
                }
            )

    # choice at junctions from the switch: entropy of the pooled passes
    ps = pd.concat([x["passes"] for x in res], ignore_index=True)
    triple = ps[["junction", "arm_in", "arm_out"]].drop_duplicates().reset_index(drop=True)
    context = triple.groupby(["junction", "arm_in"]).ngroup().to_numpy()
    ps = ps.merge(triple.reset_index(names="triple"), on=["junction", "arm_in", "arm_out"])
    per_period = ev[ev.bin == 0][["exp_id", "animal", "period", "light"]].reset_index(drop=True)
    ps = ps.merge(per_period.reset_index(names="row"), on=["exp_id", "animal", "period", "light"])
    table = np.zeros((N_BINS, len(per_period), len(triple)))
    np.add.at(table, (ps.bin.to_numpy(), ps.row.to_numpy(), ps.triple.to_numpy()), 1)
    p_animal, p_on = per_period.animal.to_numpy(), per_period.light.to_numpy() == 1

    def entropy(block) -> float:
        return ds.choice_entropy_of_counts(block.sum(axis=0), context, MIN_PASSES)

    def entropy_contrast(n_first: int):
        """Mean entropy of the first ``n_first`` blocks of columns minus that of the others."""

        def statistic(v):
            h = [entropy(x) for x in np.split(v, v.shape[1] // len(triple), axis=1)]
            return float(np.mean(h[:n_first]) - np.mean(h[n_first:]))

        return statistic

    for li in (0, 1):
        sel = p_on == bool(li)
        for j in range(N_BINS):
            evs.append(
                {
                    "event": "choice_entropy",
                    "per": "passes",
                    "light": li,
                    "bin": j,
                    "events": int(table[j][sel].sum()),
                    "minutes": np.nan,
                    "est": entropy(table[j][sel]),
                    "lo": np.nan,
                    "hi": np.nan,
                }
            )
        # the first bin against each of the last three, which hold as many passes as it does
        stack = np.hstack([table[j][sel] for j in (0, *LATE)])
        evc.append(
            {
                "event": "choice_entropy",
                "per": "passes",
                "contrast": f"first 10 s minus last 30 s, lights {'on' if li else 'off'}",
                **pooled_over_mice(stack, p_animal[sel], entropy_contrast(1), N_BOOT_COURSE),
            }
        )
    stack = np.hstack(
        [table[j] * p_on[:, None] for j in LATE] + [table[j] * ~p_on[:, None] for j in LATE]
    )
    evc.append(
        {
            "event": "choice_entropy",
            "per": "passes",
            "contrast": "last 30 s, lights on minus off",
            **pooled_over_mice(stack, p_animal, entropy_contrast(len(LATE)), N_BOOT_COURSE),
        }
    )
    pd.DataFrame(evs).to_csv(OUT / "events-summary.csv", index=False)
    pd.DataFrame(evc).to_csv(OUT / "events-contrasts.csv", index=False)
    cm = []
    for a in sorted(set(p_animal)):
        for li in (0, 1):
            for j in range(N_BINS):
                c = table[j][(p_animal == a) & (p_on == bool(li))].sum(axis=0)
                cm.append(
                    {
                        "animal": a,
                        "light": li,
                        "bin": j,
                        "passes": int(c.sum()),
                        "entropy_bits": ds.choice_entropy_of_counts(c, context, MIN_PASSES),
                    }
                )
    pd.DataFrame(cm).to_csv(OUT / "choice-mice.csv", index=False)

    # the first minute of the recording against the later dark periods
    fm = pd.DataFrame([row for x in res for row in x["first"]])
    fm.to_csv(OUT / "first-minute.csv", index=False)
    pd.DataFrame(
        [
            {
                "measure": m,
                "unit": unit_of(m),
                "first_mean": mean_of(d["first"]),
                "dark_mean": mean_of(d.dark),
                "light_mean": mean_of(d.light),
                **over_recordings(d["first"] - d.dark, d.animal),
            }
            for m, d in fm.groupby("measure", sort=False)
        ]
    ).to_csv(OUT / "first-minute-summary.csv", index=False)

    # the tracking: what the difference of the floors alone would give
    hd = pd.read_csv(HD / "by-light.csv", dtype={"animal": str})
    other = {
        "hd_still_sd_fused": ("still_sd_fused", "still"),
        "hd_agree_sd_travelling": ("agree_sd", "travelling"),
        "hd_low_any_travelling": ("low_any", "travelling"),
    }
    hd_diff = {}
    for name, (measure, state) in other.items():
        x = hd[(hd.measure == measure) & (hd.state == state)].set_index("exp_id")
        hd_diff[name] = (x.light - x.dark).reindex(info.exp_id).to_numpy()
    trk = []
    for m, floor in (
        ("speed_moving", "speed"),
        ("ahv_moving", "ahv"),
        ("headbody_moving", "headbody"),
    ):
        change = ds.with_other_jitter if floor == "headbody" else ds.with_other_floor
        d = rec[rec.measure == m].set_index("exp_id").reindex(info.exp_id)
        for i, x in enumerate(res):
            fl, fd = x["floors"][f"floor_{floor}_light"], x["floors"][f"floor_{floor}_dark"]
            light = x["pooled"][m][1]
            trk.append(
                {
                    **{k: x["info"][k] for k in ID},
                    "measure": m,
                    "light": light,
                    "dark": x["pooled"][m][0],
                    "diff": d["diff"].iloc[i],
                    "floor_light": fl,
                    "floor_dark": fd,
                    "floor_diff": fl - fd,
                    "diff_from_tracking": light - float(change(light, fl, fd)),
                    **{name: v[i] for name, v in hd_diff.items()},
                }
            )
    trk = pd.DataFrame(trk)
    trk.to_csv(OUT / "tracking.csv", index=False)
    trs = []
    for m, d in trk.groupby("measure", sort=False):
        for col in ("diff", "floor_diff", "diff_from_tracking", *other):
            row = {"measure": m, "value": col, **over_recordings(d[col], d.animal)}
            if col in other:  # does the difference in behaviour follow that of the tracking?
                mouse = d.groupby("animal")[["diff", col]].mean().dropna()
                rho = spearmanr(mouse["diff"], mouse[col])
                row.update(
                    rho_with_diff=float(rho.statistic),
                    rho_p=float(rho.pvalue),
                    rho_n_mice=len(mouse),
                )
            trs.append(row)
        trs.append({"measure": m, "value": "floor_light", "est": mean_of(d.floor_light)})
        trs.append({"measure": m, "value": "floor_dark", "est": mean_of(d.floor_dark)})
    pd.DataFrame(trs).to_csv(OUT / "tracking-summary.csv", index=False)
    pd.read_csv(HD / "after-switch.csv").assign(
        source="results/main-findings/hd_precision/after-switch.csv"
    ).to_csv(OUT / "tracking-after-switch.csv", index=False)

    pd.set_option("display.width", 250, "display.max_columns", 30)
    show = [
        "measure",
        "light_mean",
        "dark_mean",
        "est",
        "lo",
        "hi",
        "p",
        "n_recordings",
        "n_mice",
        "mice_above",
        "mice_below",
        "celltype_p",
    ]
    print(summary[show].round(4).to_string(index=False))
    print(
        f"{len(MEASURES)} measures, {len(info)} recordings, {info.animal.nunique()} mice, "
        f"{int(info.tether_unknown.sum())} with the tether periods unknown; "
        f"{time.time() - t_start:.0f} s"
    )
