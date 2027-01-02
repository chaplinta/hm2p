"""Per counted soma: tuning of stage 6 (events and CASCADE rates), maps for display in maze units, path and event positions; per-recording tables."""

import csv
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import numpy as np

from hm2p.analysis.tuning import compute_place_rate_map

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from roi_groups import read_groups  # noqa: E402

R = os.environ.get("HM2P_ROOT", str(Path(__file__).resolve().parents[3])) + "/"
F = R + "results/main-findings/"
AN = {r["animal_id"]: r for r in csv.DictReader(open(R + "metadata/imaging/animals.csv", newline=""))}
EX = sorted(
    [
        r
        for r in csv.DictReader(open(R + "metadata/imaging/experiments.csv", newline=""))
        if r["exclude"] != "1"
    ],
    key=lambda r: r["exp_id"],
)
EDGES = (np.linspace(0, 7, 21), np.linspace(0, 5, 15))  # 25 mm bins


def ri(a, n=0):
    return [
        None if not np.isfinite(x) else (int(x) if n == 0 else round(float(x), n))
        for x in np.asarray(a, float)
    ]


def one(r):
    e = r["exp_id"]
    q = e.split("_")
    rel = f"sub-{q[4]}/ses-{q[0]}T{q[1]}{q[2]}{q[3]}"
    try:
        s = h5py.File(F + f"sync/{rel}/sync.h5")
    except OSError:
        return e, None, []
    with s, h5py.File(R + f"results/rerun-2026-12-26/analysis/{rel}/analysis.h5") as h:
        t, k = s["roi_types"][:], s["roi_keep"][:].astype(bool)
        assert np.array_equal(t, h["roi_types"][:]) and np.array_equal(
            k, h["roi_keep"][:].astype(bool)
        )
        group = read_groups(s)
        sel = np.flatnonzero(group == "soma")
        fps = float(s.attrs["fps_imaging"])
        ft = s["frame_times"][:]
        bad = s["bad_frames"][:].astype(bool)
        li = s["light_on"][:].astype(bool)
        sp = s["speed_cm_s"][:]
        x, y = s["x_maze"][:].astype(float), s["y_maze"][:].astype(float)
        hd = s["hd_deg"][:].astype(float)
        mv = (sp >= 2.5) & ~bad & np.isfinite(x) & np.isfinite(y)
        tr = {
            n: s["transients/" + n][:]
            for n in ("roi", "onset_frame", "amplitude", "half_decay_s", "width_s", "rise_s")
        }
        spk = s["spikes"][:][sel].astype(float) * fps
        tmask = s["transient_masks"][:][sel] > 0
        step = max(1, int(round(fps / 3)))
        ix = np.arange(0, len(ft), step)
        ok = ~bad[ix] & np.isfinite(x[ix]) & np.isfinite(y[ix])
        path = [
            None if not o else [int(round(100 * a)), int(round(100 * b)), int(c)]
            for o, a, b, c in zip(ok, x[ix], y[ix], li[ix])
        ]
        rec = dict(
            exp_id=e,
            animal=q[4],
            type=AN[q[4]]["celltype"],
            fibre=r["fibre"],
            primary=int(r["primary_exp"]),
            n_soma=len(sel),
            n_dend=int((group == "dendrite").sum()),
            n_art=int((t == 2).sum()),
            minutes=round(float((~bad).sum() / fps / 60), 1),
            moving_min=round(float(mv.sum() / fps / 60), 1),
            path=path,
        )
        P = {
            (g, v, c): h[f"{g}/{v}/{c}/p_value"][:][sel]
            for g in ("events", "spikes")
            for v in ("hd", "place")
            for c in ("all", "light", "dark")
        }
        C = {
            (g, c): h[f"{g}/hd/{c}/tuning_curves"][:][sel]
            for g in ("events", "spikes")
            for c in ("all", "light", "dark")
        }
        pdv = {
            c: h[f"events/hd/{c}/preferred_direction"][:][sel] for c in ("all", "light", "dark")
        }
        mvl = {c: h[f"events/hd/{c}/mvl"][:][sel] for c in ("all", "light", "dark")}
        out = []
        for j, i in enumerate(sel):
            on = tr["onset_frame"][tr["roi"] == i].astype(int)
            on = on[(on >= 0) & (on < len(ft))]
            ev60 = 100.0 * tmask[j]
            m = {}  # per cent of time inside a calcium event
            for c, lm in (("all", np.ones(len(ft), bool)), ("light", li), ("dark", ~li)):
                for g, sig in (("events", ev60), ("spikes", spk[j])):
                    mp = compute_place_rate_map(
                        sig,
                        x,
                        y,
                        mv & lm,
                        bin_size=0.35,
                        smoothing_sigma=1.2,
                        min_occupancy_s=0.5,
                        fps=fps,
                        bin_edges=EDGES,
                    )[0]
                    m[g, c] = mp
            top = {
                g: max(
                    np.nanmax(m[g, "light"]) if np.isfinite(m[g, "light"]).any() else 0,
                    np.nanmax(m[g, "dark"]) if np.isfinite(m[g, "dark"]).any() else 0,
                    np.nanmax(m[g, "all"]) if np.isfinite(m[g, "all"]).any() else 0,
                )
                for g in ("events", "spikes")
            }
            enc = lambda a, tp: "".join(
                "zz" if not np.isfinite(v) else f"{int(round(99 * v / tp)) if tp > 0 else 0:02d}"
                for v in a.ravel()
            )  # noqa: E731
            u = on[~bad[on]]
            good = ~bad
            mn = spk[j][good].mean()
            d = dict(
                exp=e,
                animal=q[4],
                type=rec["type"],
                fibre=r["fibre"],
                primary=rec["primary"],
                roi=int(i),
                n_events=int(len(u)),
                n_moving=int(mv[u].sum()),
                ev_per_min=round(float(len(u) / (good.sum() / fps / 60)), 2),
                rate=round(float(mn), 4),
                mvl=ri([mvl[c][j] for c in mvl], 3),
                pd=ri([pdv[c][j] for c in pdv], 1),
                p={
                    f"{g}_{v}": ri([P[g, v, c][j] for c in ("all", "light", "dark")], 4)
                    for g in ("events", "spikes")
                    for v in ("hd", "place")
                },
                hd={
                    g: {
                        c: ri(C[g, c][j] * (100 if g == "events" else fps), 2)
                        for c in ("all", "light", "dark")
                    }
                    for g in ("events", "spikes")
                },
                map={
                    g: {c: enc(m[g, c], top[g]) for c in ("all", "light", "dark")}
                    for g in ("events", "spikes")
                },
                top={g: round(float(top[g]), 3) for g in top},
                ev=[
                    [
                        int(round(100 * x[o])),
                        int(round(100 * y[o])),
                        int(li[o]),
                        int(mv[o]),
                        int(round(hd[o])) % 360 if np.isfinite(hd[o]) else -1,
                    ]
                    for o in u
                    if np.isfinite(x[o]) and np.isfinite(y[o])
                ],
            )
            a = tr["roi"] == i
            inn = a & ~bad[np.clip(tr["onset_frame"].astype(int), 0, len(ft) - 1)]
            d.update(
                amp=ri([np.median(tr["amplitude"][inn])], 3)[0] if inn.any() else None,
                width=ri([np.nanmedian(tr["width_s"][inn])], 3)[0] if inn.any() else None,
                decay=ri([np.nanmedian(tr["half_decay_s"][inn])], 3)[0] if inn.any() else None,
            )
            out.append(d)
        return e, rec, out


if __name__ == "__main__":
    with ProcessPoolExecutor(6) as p:
        res = list(p.map(one, EX))
    miss = [e for e, a, _ in res if a is None]
    recs = [a for _, a, _ in res if a]
    cells = [c for _, _, o in res for c in o]
    json.dump(
        dict(recs=recs, cells=cells),
        open(F + "data/cells.json", "w"),
        separators=(",", ":"),
        allow_nan=False,
    )
    print("missing", miss, "| recordings", len(recs), "cells", len(cells))
    import os

    print(round(os.path.getsize(F + "data/cells.json") / 1e6, 1), "MB")
    c = cells[0]
    print(
        {k: v for k, v in c.items() if k not in ("map", "hd", "ev")},
        c["hd"]["events"]["all"][:8],
        c["map"]["events"]["all"][:60],
    )
    print(
        "median events per cell",
        np.median([c["n_events"] for c in cells]),
        "moving",
        np.median([c["n_moving"] for c in cells]),
    )
