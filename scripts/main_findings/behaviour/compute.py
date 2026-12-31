"""Behaviour of every recording from the kinematics of 2026-12-27: route, junction passes, movement states, speed, over the minutes."""

import csv
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import numpy as np

from hm2p.qc.behaviour import (
    across_recordings,
    exposure_order,
    maze_layout,
    summarise_behaviour,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from stage_paths import stage_root  # noqa: E402

ROOT = os.environ.get("HM2P_ROOT", str(Path(__file__).resolve().parents[3]))
OUT = f"{ROOT}/results/main-findings/behaviour"
AN = {r["animal_id"]: r for r in csv.DictReader(open(f"{ROOT}/metadata/animals.csv", newline=""))}
EX = sorted(
    csv.DictReader(open(f"{ROOT}/metadata/experiments.csv", newline="")), key=lambda r: r["exp_id"]
)


def f(v, n=3):
    return None if v is None or not np.isfinite(v) else round(float(v), n)


def one(r):
    e = r["exp_id"]
    with h5py.File(stage_root() / "kin-flat" / f"{e}.kinematics.h5") as h:
        kin = {k: h[k][:] for k in h if isinstance(h[k], h5py.Dataset)}
        at = dict(h.attrs)
    s = summarise_behaviour(kin, at)
    t = kin["frame_times"].astype(float)
    t = t - t[0]
    st = kin["move_state"]
    bad = kin["bad_behav"].astype(bool)
    li = kin["light_on"].astype(bool)
    ok = ~bad & (st != 255)
    sp = kin["speed_head_smooth_cm_s"].astype(float)
    ahv = np.abs(kin["ahv_deg_s"].astype(float))
    mins = []
    for m in range(int(np.ceil(min(t[-1], 3700) / 60))):
        g = ok & (t >= 60 * m) & (t < 60 * (m + 1))
        n = g.sum()
        mins.append(
            None
            if n < 300
            else dict(
                m=m,
                light=f(li[g].mean(), 2),
                still=f((st[g] == 0).mean()),
                spot=f((st[g] == 1).mean()),
                travel=f((st[g] == 2).mean()),
                speed=f(np.nanmean(sp[g]), 2),
            )
        )
    states = {}
    for nm, lm in (("all", np.ones(len(t), bool)), ("light", li), ("dark", ~li)):
        g = ok & lm
        states[nm] = dict(
            still=f((st[g] == 0).mean(), 4),
            spot=f((st[g] == 1).mean(), 4),
            travel=f((st[g] == 2).mean(), 4),
            speed_moving=f(np.nanmedian(sp[g & (st > 0)]), 3),
            ahv_moving=f(np.nanmedian(ahv[g & (st > 0)]), 2),
            dist_m=f(np.nansum(sp[g]) / 100 / 30, 1),
            minutes=f(g.sum() / 1800, 2),
        )
    s["states"], s["minutes"] = states, mins
    s["sheet"] = dict(fibre=r["fibre"], lens=r.get("lens"))
    return dict(
        exp_id=e,
        animal=e.split("_")[-1],
        exclude=int(r["exclude"]),
        primary=int(r["primary_exp"]),
        celltype=AN[e.split("_")[-1]]["celltype"],
        fibre=r["fibre"],
        bad_note=r["bad_behav_times"],
        summary=s,
    )


if __name__ == "__main__":
    with ProcessPoolExecutor(4) as p:
        E = list(p.map(one, EX))
    order = exposure_order([e["exp_id"] for e in E])
    for e in E:
        e["order"] = order[e["exp_id"]]
    a = across_recordings(E)
    json.dump(dict(entries=E, across=a, layout=maze_layout()), open(f"{OUT}/behaviour.json", "w"))
    print("recordings", len(E), "units", len(a["units"]))
    for c in a["comparisons"]:
        for x in c["rows"]:
            if x["p"] is not None and x["measure"] in (
                "moves_per_min",
                "peeks_per_min",
                "back_share",
                "straight_share_from_bar",
                "time_right",
                "pass_paused_share",
                "occupancy_entropy_bits",
                "left_share_from_stem",
                "least_recent_share",
                "choice_entropy_bits",
            ):
                print(
                    c["key"],
                    x["measure"],
                    x["median_first"],
                    x["median_second"],
                    f"{x['n_higher']}/{x['n']}",
                    x["p"],
                )
