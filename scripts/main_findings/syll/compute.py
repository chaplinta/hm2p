"""Syllables of the fit of 2026-12-27/28: durations, use, use by movement state and by lights. 30 frames per second."""

import csv
import json
import os
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from stage_paths import stage_root  # noqa: E402

R = os.environ.get("HM2P_ROOT", str(Path(__file__).resolve().parents[3])) + "/"
N = str(stage_root()) + "/"
F = R + "results/main-findings/"
AN = {
    r["animal_id"]: r["celltype"]
    for r in csv.DictReader(open(R + "metadata/animals.csv", newline=""))
}
rows = []
trans = np.zeros((100, 100))
perses = {}
for r in sorted(
    csv.DictReader(open(R + "metadata/experiments.csv", newline="")), key=lambda r: r["exp_id"]
):
    e = r["exp_id"]
    q = e.split("_")
    s = np.load(N + f"syllables/sub-{q[4]}/ses-{q[0]}T{q[1]}{q[2]}{q[3]}/syllables.npz")[
        "syllable_id"
    ]
    with h5py.File(N + f"kin-flat/{e}.kinematics.h5") as h:
        n = h["frame_times"].shape[0]
        li = h["light_on"][:].astype(bool)
        bad = h["bad_behav"][:].astype(bool)
        st = h["move_state"][:]
        ahv = h["ahv_deg_s"][:]
        sp = h["speed_head_smooth_cm_s"][:]
    assert len(s) == n, (e, len(s), n)
    ch = np.r_[0, np.flatnonzero(np.diff(s)) + 1, n]
    a, b = ch[:-1], ch[1:]
    ok = (s[a] >= 0) & ~bad[a]
    d = (b - a) / 30
    perses[e] = dict(
        s=s,
        li=li,
        ok=(s >= 0) & ~bad,
        st=st,
        ahv=ahv,
        sp=sp,
        starts=a[ok],
        dur=d[ok],
        unit=q[4] + " " + r["fibre"],
        excl=r["exclude"] == "1",
        type=AN[q[4]],
        fibre=r["fibre"],
    )
    u = np.bincount(s[(s >= 0) & ~bad], minlength=100) / max(1, ((s >= 0) & ~bad).sum())
    p = u[u > 0]
    rows.append(
        dict(
            exp=e,
            unset=round(100 * np.mean(s < 0), 2),
            n_bouts=int(ok.sum()),
            median_s=round(float(np.median(d[ok])), 3),
            short=round(100 * np.mean(d[ok] < 0.1), 1),
            n_used=int((u > 0.005).sum()),
            top1=round(100 * u.max(), 1),
            eff=round(float(2 ** -(p * np.log2(p)).sum()), 1),
        )
    )
t = pd.DataFrame(rows)
print(t.to_string())
allu = np.concatenate([v["s"][v["ok"]] for v in perses.values()])
U = np.bincount(allu, minlength=100) / len(allu)
order = np.argsort(-U)
print(
    "over 1 %:",
    int((U > 0.01).sum()),
    "| over 0.5 %:",
    int((U > 0.005).sum()),
    "| 90 % of time in",
    int(np.searchsorted(np.cumsum(U[order]), 0.9)) + 1,
    "| median of medians",
    t.median_s.median(),
)
top = [int(k) for k in order if U[k] > 0.005]
un = {}
for v in perses.values():
    if v["excl"]:
        continue
    un.setdefault(v["unit"], []).append(v)
out = []
for k in top:
    L, D, durs, spd, ah, share = [], [], [], [], [], np.zeros(3)
    for vs in un.values():
        L.append(np.mean([np.mean(v["s"][v["ok"] & v["li"]] == k) for v in vs]))
        D.append(np.mean([np.mean(v["s"][v["ok"] & ~v["li"]] == k) for v in vs]))
    for v in perses.values():
        m = v["ok"] & (v["s"] == k)
        durs.append(v["dur"][v["s"][v["starts"]] == k])
        spd.append(v["sp"][m])
        ah.append(v["ahv"][m])
        share += [np.sum(v["st"][m] == c) for c in range(3)]
    L, D = np.array(L), np.array(D)
    dd = np.concatenate(durs)
    out.append(
        dict(
            id=k,
            use=round(100 * float(U[k]), 2),
            dur=round(float(np.median(dd)), 2),
            speed=round(float(np.nanmedian(np.concatenate(spd))), 1),
            turn=round(float(np.nanmedian(np.concatenate(ah))), 0),
            state=[round(float(x), 3) for x in share / share.sum()],
            light=round(100 * float(np.median(L)), 2),
            dark=round(100 * float(np.median(D)), 2),
            n_dark_higher=int((D > L).sum()),
            n=len(L),
            p=float(wilcoxon(L, D).pvalue),
        )
    )
p = np.array([o["p"] for o in out])
o_ = np.argsort(p)
q_ = np.empty(len(p))
q_[o_] = np.minimum.accumulate((p[o_] * len(p) / np.arange(1, len(p) + 1))[::-1])[::-1]
for o, x in zip(out, q_):
    o["q"] = round(float(x), 4)
    o["p"] = round(o["p"], 5)
print(pd.DataFrame(out).to_string())
json.dump(dict(sessions=rows, syll=out, n_units=len(un)), open(F + "data/syll.json", "w"))
