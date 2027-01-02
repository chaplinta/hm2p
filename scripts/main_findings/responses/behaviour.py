"""Behaviour alone: distributions of speed and turning, bouts, occupancy and syllable use.

For the 25 recordings of the comparisons of behaviour (the 23 of the analysis and the two left
out for the imaging alone), with the lights on and off. The dark stretch before the first switch
is left out of "off": in it the mouse is still for 8.5 % of the time against 41.5 % later
(``darkness/``). It is given on its own in the measures of occupancy.

  speed, ahv   share of the moving time in bins of smoothed head speed and absolute angular head
               velocity
  bouts        number per minute and median and mean duration (s) of stays in one movement
               state (still, on the spot, travelling); a stay belongs to the light it began in,
               and those cut by a switch of the lights or by a bad frame are left out
  occupancy    share of the time in each of the squares of the maze, and in the right three
               columns: all time, moving time, still time, by period
  syllables    share of the time in every syllable of 1 % or more

Writes behaviour.csv (long: recording, measure, condition, value) to
results/main-findings/responses. Local, a few seconds.

Usage: PYTHONPATH=src python scripts/main_findings/responses/behaviour.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from conditions import syllables_at, used_syllables  # noqa: E402
from recording import OUT, animals, recordings, sync_path  # noqa: E402
from responses_stats import runs  # noqa: E402

LEFT_OUT = "20221117_13_20_31_1118317"  # the mouse stayed on one side of the maze
SPEED_EDGES = (0, 1.5, 3, 5, 8, 12, 16, np.inf)
AHV_EDGES = (0, 10, 25, 50, 100, 200, np.inf)
STATES = ("still", "spot", "travel")


def one(e: str, syl: list[int]) -> list[dict]:
    a = e.split("_")[-1]
    with h5py.File(sync_path(e)) as h:
        t = h["frame_times"][:].astype(float)
        good = ~h["bad_behav"][:].astype(bool)
        light = h["light_on"][:].astype(bool)
        state = h["move_state"][:].astype(int)
        speed = h["speed_head_smooth_cm_s"][:].astype(float)
        ahv = np.abs(h["ahv_deg_s"][:].astype(float))
        xm, ym = h["x_maze"][:].astype(float), h["y_maze"][:].astype(float)
    good &= state != 255
    first = np.arange(t.size) < np.argmax(light)
    cond = {"on": good & light, "off": good & ~light & ~first, "first": good & first}
    dt = np.median(np.diff(t))
    s = syllables_at(e, t)
    base = {"exp_id": e, "animal": a, "celltype": animals()[a]["celltype"]}
    out: list[dict] = []

    def add(measure, c, v):
        out.append(dict(base, measure=measure, condition=c, value=float(v)))

    sq = np.where(
        np.isfinite(xm) & np.isfinite(ym),
        np.clip(np.floor(np.nan_to_num(xm)), 0, 6) * 5
        + np.clip(np.floor(np.nan_to_num(ym)), 0, 4),
        -1,
    ).astype(int)
    for c, m in cond.items():
        mv = m & (state > 0)
        for name, v, ed in (("speed", speed, SPEED_EDGES), ("ahv", ahv, AHV_EDGES)):
            u = mv & np.isfinite(v)
            n = np.histogram(v[u], ed)[0]
            for j, k in enumerate(n):
                add(f"{name}_bin{j}", c, k / max(1, u.sum()))
            for q in (25, 50, 75, 95):
                add(f"{name}_q{q}", c, np.percentile(v[u], q) if u.any() else np.nan)
        for k in range(3):
            add(f"share_{STATES[k]}", c, (state[m] == k).mean() if m.any() else np.nan)
        on_maze = m & (sq >= 0)
        for lab, u in (
            ("all", on_maze),
            ("moving", on_maze & mv),
            ("still", on_maze & (state == 0)),
        ):
            add(f"right_{lab}", c, (sq[u] >= 20).mean() if u.sum() > 100 else np.nan)
        n = np.bincount(sq[on_maze], minlength=35)
        for j in range(35):
            add(f"square{j}", c, n[j] / max(1, n.sum()))
        u = m & (s >= 0)
        for k in syl:
            add(f"syllable{k}", c, (s[u] == k).mean() if u.any() else np.nan)
    switch = np.r_[False, light[1:] != light[:-1]]
    for k, name in enumerate(STATES):
        st, en = runs((state == k) & good)
        whole = np.array(
            [i > 0 and j < t.size and good[i - 1] and good[j] and not switch[i : j + 1].any()
             for i, j in zip(st, en, strict=True)], bool
        )  # fmt: skip
        dur = (en - st) * dt
        for c in ("on", "off"):
            u = whole & cond[c][st]
            add(f"bouts_{name}", c, u.sum() / (cond[c].sum() * dt / 60))
            add(f"bout_median_{name}", c, np.median(dur[u]) if u.sum() >= 10 else np.nan)
            add(f"bout_mean_{name}", c, dur[u].mean() if u.sum() >= 10 else np.nan)
    return out


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    syl = used_syllables()
    rows = [
        r
        for rec in recordings(excluded=True)
        if rec["exp_id"] != LEFT_OUT
        for r in one(rec["exp_id"], syl)
    ]
    d = pd.DataFrame(rows)
    d.to_csv(OUT / "behaviour.csv", index=False)
    print(d.exp_id.nunique(), "recordings,", d.measure.nunique(), "measures")
