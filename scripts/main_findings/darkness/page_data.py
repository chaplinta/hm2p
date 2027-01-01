"""The numbers of the comparison of behaviour with the lights on and off, gathered in one file.

Reads only the tables that darkness/measures.py wrote to results/main-findings/darkness/ and
writes results/main-findings/data/darkness.json for the main-findings page, which
darkness/page_section.py turns into the section. It renames and regroups; the only values it
derives are sums, counts and a change of unit (``derived``). Local.

Keys of the file
  measures[name]     light against dark over recordings (summary.csv), with ``recordings`` and
                     ``mice`` (one value each) for the charts
  contrasts[name]    ``early_off``, ``early_on``: first 10 s minus last 30 s of the dark and of
                     the light period; ``late``: last 30 s, lights on minus off
  timecourse[name]   ``s10`` and ``s1`` (bins of 10 s and 1 s): ``dark`` and ``light``, a list
                     over bins of est, lo, hi; ``recordings`` (primary measures, 10 s bins)
  events[name][per]  ``dark`` and ``light`` per 10 s bin, and the three contrasts; name is
                     moves, peeks, dead_end or choice_entropy; per is per_min, per_moving_min
                     or passes
  events_mice, choice_mice   one row per mouse, light and bin
  tracking[name]     per measure that jitter inflates: the observed difference, that of the
                     floors and the one the floors alone give; ``other`` holds the light-minus-
                     dark differences of the tracking task and their rank correlation with the
                     behavioural difference over mice
  tracking_recordings
  tracking_after_switch[measure][light or dark]   the first second after a switch to that
                     light against the rest of the period (table of the tracking task)
  first_minute[name] the 60 s before the first switch against the later dark periods
  derived            ``midline_mm`` (the difference in the distance from the midline in mm),
                     ``moving_share`` (share of the time on the spot or travelling),
                     ``early_off`` (contrasts at the switch to darkness: how many, and how
                     many with an interval that excludes zero), ``celltype_p_min``,
                     ``first_s`` (length of the stretch before the first switch)

Usage: PYTHONPATH=src results/venv-qc/bin/python scripts/main_findings/darkness/page_data.py
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("HM2P_ROOT", str(Path(__file__).resolve().parents[3])))
F = ROOT / "results" / "main-findings"
D = F / "darkness"

LABELS = {
    "frac_still": "time still",
    "frac_spot": "time moving on the spot",
    "frac_travel": "time travelling",
    "speed_moving": "head speed while moving",
    "speed_spot": "head speed on the spot",
    "speed_travel": "head speed while travelling",
    "ahv_moving": "absolute angular head velocity while moving",
    "ahv_spot": "absolute angular head velocity on the spot",
    "ahv_travel": "absolute angular head velocity while travelling",
    "midline_moving": "distance of the head from the corridor midline while moving",
    "midline_spot": "distance from the corridor midline on the spot",
    "midline_travel": "distance from the corridor midline while travelling",
    "headbody_moving": "circular variance of the head-on-body angle while moving",
    "headbody_spot": "circular variance of the head-on-body angle on the spot",
    "headbody_travel": "circular variance of the head-on-body angle while travelling",
    "headbody_near_moving": "the same while moving, without reversed frames",
    "headbody_far_moving": "moving frames with the head-on-body angle reversed (beyond 135 deg)",
    "moves_per_min": "moves between squares per minute",
    "moves_per_moving_min": "moves between squares per minute of movement",
    "peeks_per_min": "peeks per minute",
    "peeks_per_moving_min": "peeks per minute of movement",
    "dead_end_per_min": "dead-end entries per minute",
    "dead_end_per_moving_min": "dead-end entries per minute of movement",
    "choice_entropy": "entropy of the arm taken at a junction",
}
CONTRASTS = {
    "first 10 s minus last 30 s, lights off": "early_off",
    "first 10 s minus last 30 s, lights on": "early_on",
    "last 30 s, lights on minus off": "late",
}
LIGHTS = {0: "dark", 1: "light"}


def num(v, d: int = 5):
    """A value for JSON: floats rounded, None when not finite, other types unchanged."""
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (int, np.integer)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        return round(float(v), d) if np.isfinite(v) else None
    return v


def records(df: pd.DataFrame, drop=()) -> list[dict]:
    return [
        {k: num(v) for k, v in row.items()}
        for row in df.drop(columns=list(drop)).to_dict("records")
    ]


def by_bin(df: pd.DataFrame, cols=("est", "lo", "hi")) -> dict:
    """``dark`` and ``light``: a list over the bins of the columns named."""
    return {
        name: records(df[df.light == li].sort_values("bin")[list(cols)])
        for li, name in LIGHTS.items()
    }


info = pd.read_csv(D / "recordings-info.csv", dtype={"animal": str})
rec = pd.read_csv(D / "recordings.csv", dtype={"animal": str})
summary = pd.read_csv(D / "summary.csv")
course = pd.read_csv(D / "timecourse.csv")
course_summary = pd.read_csv(D / "timecourse-summary.csv")
contrasts = pd.read_csv(D / "contrasts.csv")
ev = pd.read_csv(D / "events-summary.csv")
ev_contrasts = pd.read_csv(D / "events-contrasts.csv")
tracking = pd.read_csv(D / "tracking.csv", dtype={"animal": str})
tracking_summary = pd.read_csv(D / "tracking-summary.csv")
first = pd.read_csv(D / "first-minute-summary.csv")
first_rows = pd.read_csv(D / "first-minute.csv")
after = pd.read_csv(D / "tracking-after-switch.csv").drop(columns="source")
primary = summary.measure[summary.primary].tolist()
mice = info.drop_duplicates("animal")[["animal", "celltype"]]

measures = {}
for row in records(summary):
    d = rec[rec.measure == row["measure"]]
    mouse = d.groupby("animal")[["light", "dark", "diff"]].mean().reset_index()
    measures[row.pop("measure")] = {
        **row,
        "label": LABELS[d.measure.iloc[0]],
        "recordings": records(d[["exp_id", "light", "dark", "diff", "n_periods"]]),
        "mice": records(mouse.merge(mice, on="animal")),
    }

timecourse = {}
for m, d in course_summary.groupby("measure", sort=False):
    timecourse[m] = {f"s{int(w)}": by_bin(x) for w, x in d.groupby("width_s")}
    if m in primary:
        x = course[(course.measure == m) & (course.width_s == 10)]
        timecourse[m]["recordings"] = records(x[["exp_id", "light", "bin", "value"]])

events = {}
for (e, per), d in ev.groupby(["event", "per"], sort=False):
    c = ev_contrasts[(ev_contrasts.event == e) & (ev_contrasts.per == per)]
    events.setdefault(e, {})[per] = {
        **by_bin(d, ("est", "lo", "hi", "events", "minutes")),
        **{CONTRASTS[r["contrast"]]: r for r in records(c, ("event", "per"))},
    }

tracked = {}
for m, d in tracking_summary.groupby("measure", sort=False):
    rows = {r.pop("value"): r for r in records(d, ("measure",))}
    tracked[m] = {
        **{k: rows[k] for k in ("diff", "floor_diff", "diff_from_tracking")},
        "floor_light": rows["floor_light"]["est"],
        "floor_dark": rows["floor_dark"]["est"],
        "other": {k: v for k, v in rows.items() if k.startswith("hd_")},
    }

by_name = summary.set_index("measure")
midline, squares = by_name.loc["midline_moving"], float(info.mm_per_square.mean())
early_off = pd.concat(
    [
        contrasts[contrasts.contrast.map(CONTRASTS) == "early_off"][["lo", "hi"]],
        ev_contrasts[ev_contrasts.contrast.map(CONTRASTS) == "early_off"][["lo", "hi"]],
    ]
)
derived = dict(
    midline_mm={k: num(midline[k] * squares, 3) for k in ("est", "lo", "hi")},
    moving_share={
        k: num(by_name.loc["frac_spot", f"{k}_mean"] + by_name.loc["frac_travel", f"{k}_mean"])
        for k in ("light", "dark")
    },
    early_off=dict(
        n=int(len(early_off)),
        excluding_zero=int(((early_off.lo > 0) | (early_off.hi < 0)).sum()),
    ),
    celltype_p_min=num(summary.celltype_p.min()),
    first_s=num(first_rows.first_s.median(), 1),
)

out = dict(
    n_recordings=int(len(info)),
    n_mice=int(info.animal.nunique()),
    n_penk=int((mice.celltype == "penk").sum()),
    n_nonpenk=int((mice.celltype != "penk").sum()),
    n_tether_unknown=int(info.tether_unknown.sum()),
    n_outside_analysis=int((~info.in_analysis).sum()),
    n_measures=int(len(summary)),
    n_primary=len(primary),
    primary=primary,
    periods=dict(
        total=int(info.periods.sum()),
        median=num(info.periods.median()),
        least=int(info.periods.min()),
        most=int(info.periods.max()),
    ),
    mm_per_square=num(info.mm_per_square.mean(), 2),
    recordings=records(info),
    measures=measures,
    contrasts={
        m: {CONTRASTS[r["contrast"]]: r for r in records(d, ("measure",))}
        for m, d in contrasts.groupby("measure", sort=False)
    },
    timecourse=timecourse,
    events=events,
    events_mice=records(pd.read_csv(D / "events-mice.csv", dtype={"animal": str})),
    choice_mice=records(pd.read_csv(D / "choice-mice.csv", dtype={"animal": str})),
    tracking=tracked,
    tracking_recordings=records(tracking),
    tracking_after_switch={
        m: {r.pop("switch_to"): r for r in records(d, ("measure",))}
        for m, d in after.groupby("measure", sort=False)
    },
    derived=derived,
    first_minute={r.pop("measure"): r for r in records(first)},
)
(F / "data").mkdir(exist_ok=True)
with open(F / "data" / "darkness.json", "w") as fh:
    json.dump(out, fh, allow_nan=False)
print(f"{out['n_measures']} measures, {out['n_recordings']} recordings, {out['n_mice']} mice")
