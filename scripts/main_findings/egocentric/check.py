"""Check of egocentric/compute.py against a direct, slow computation on one recording.

For a few ROIs of one recording the maps and measures are recomputed frame by frame with
``hm2p.analysis.egocentric.egocentric_boundary_ratemap`` and ordinary least squares on the
frames, and compared with the values that compute.py obtains from its matrix products.

Usage: PYTHONPATH=src python scripts/main_findings/egocentric/check.py [recording index] [signal]
"""

from __future__ import annotations

import sys

import h5py
import numpy as np

import compute as C
from hm2p.analysis import egocentric as ego

i = int(sys.argv[1]) if len(sys.argv) > 1 else 7
signal = sys.argv[2] if len(sys.argv) > 2 else "spikes"
exp_id = C.SHEET[i]["exp_id"]
beh = C.load_behaviour(exp_id)
with h5py.File(C.sync_path(exp_id)) as f:
    rt, keep = f["roi_types"][:], f["roi_keep"][:]
    sel = C.counted_cells(rt, keep, types=(C.SOMA, C.DEND)) | (rt == C.ARTEFACT)
    rois = np.flatnonzero(sel & (C.read_groups(f) != "same_cell"))  # as in compute.py
    sig_all = C.load_signals(f, C.ROOT, exp_id, rois)[signal]
n = beh["t"].size
d = C.build_design(beh, n, np.isfinite(sig_all).all(axis=0))
pos, m = d["pos"], d["m"]
sig = np.ascontiguousarray(sig_all[:, pos].T, dtype=np.float32)
mean = sig.mean(axis=0).astype(float)
s = C.level_sums(d["big"] @ sig, d, mean)
vals = C.measures(s, d)
r_pred = C.predicted_map_corr(s, d, mean)

# the same frames, variable by variable
hdg, sq = beh["heading"][pos], beh["square"][pos]
px, py = beh["px"][pos], beh["py"][pos]
light = beh["light"][pos]
parity = (np.floor((beh["t"][pos] - beh["t"][0]) / 120.0).astype(int)) % 2
col = C.CELLS[sq][:, 0]
quad = np.round(hdg / 90.0).astype(int) % 4
masks = {
    "all": np.ones(m, bool),
    "odd": parity == 1,
    "even": parity == 0,
    "light": light,
    "dark": ~light,
    "light_odd": light & (parity == 1),
    "light_even": light & (parity == 0),
    "dark_odd": ~light & (parity == 1),
    "dark_even": ~light & (parity == 0),
    "left": col <= 2,
    "right": col >= 4,
    "axis_x": quad % 2 == 0,
    "axis_y": quad % 2 == 1,
    "fwd": quad < 2,
    "rev": quad >= 2,
}
trav = beh["state"][pos] == 2
sp = beh["speed"][pos].copy()
sp[~np.isfinite(sp)] = np.nanmedian(sp)  # as in compute.build_design
fifth = np.zeros(m, int)
for sel in (trav, ~trav):
    fifth[sel] = np.digitize(sp[sel], np.quantile(sp[sel], [0.2, 0.4, 0.6, 0.8]))
grp = C.compress((trav.astype(int) * 5 + fifth) * 2 + light)
ahv = beh["ahv"][pos]
turn = np.where(np.isfinite(ahv), np.digitize(ahv, [-120.0, -30.0, 30.0, 120.0]), 2)
phd = C.compress(sq.astype(int) * 8 + np.floor(((hdg + 22.5) % 360.0) / 45.0).astype(int) % 8)


def onehot(c):
    return (c[:, None] == np.arange(c.max() + 1)[None, :]).astype(float)


hb = beh["headbody"][pos]
hb5 = np.where(np.isfinite(hb), np.digitize(hb, [-30.0, -10.0, 10.0, 30.0]), 2)
acc = beh["accel"][pos]
acc3 = np.where(np.isfinite(acc), np.digitize(acc, np.nanquantile(acc, [1 / 3, 2 / 3])), 1)
tblock = C.compress(np.floor((beh["t"][pos] - beh["t"][0]) / 300.0).astype(int))
X_b = np.column_stack([onehot(grp), onehot(turn)])
X_b2 = np.column_stack([X_b, onehot(hb5), onehot(acc3), onehot(tblock)])
X_c = np.column_stack([X_b2, onehot(phd)])


def resid(y, x, rows):
    out = np.full(y.size, np.nan)
    beta, *_ = np.linalg.lstsq(x[rows], y[rows], rcond=None)
    out[rows] = y[rows] - x[rows] @ beta
    return out


def rmap(y, mask):
    return ego.egocentric_boundary_ratemap(
        y, px, py, hdg, C.WALLS, mask & np.isfinite(y), n_angle_bins=C.N_ANG
    )["ratemap"]


def mrs(mp):
    w = np.where(np.isfinite(mp), np.clip(mp, 0.0, None), 0.0).sum(axis=1)
    return np.abs((w * np.exp(1j * np.deg2rad(C.ANGLES))).sum()) / w.sum()


def corr(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    return np.corrcoef(a[ok], b[ok])[0, 1] if ok.sum() >= C.MIN_BINS else np.nan


rng = np.random.default_rng(0)
worst = 0.0
for r in rng.choice(rois.size, size=6, replace=False):
    y = sig[:, r].astype(float)
    got, want = {}, {}
    yb = resid(y, X_b, np.ones(m, bool)) + y.mean()
    yb2 = resid(y, X_b2, np.ones(m, bool)) + y.mean()
    for lev, yy in (("A", y), ("B", yb), ("B2", yb2)):
        mp = {k: rmap(yy, v) for k, v in masks.items()}
        for name, key in C.MRL_MAPS.items():
            want[f"{name}_{lev}"] = ego.ebc_score(mp[key], C.ANGLES, C.DIST_CENTRES)["mrl"]
            want[f"{name.replace('mrl', 'mrs')}_{lev}"] = mrs(mp[key])
        for name, lst in C.PAIRS.items():
            want[f"{name}_{lev}"] = np.mean(
                [corr(mp[a], mp[b][::-1] if mirror else mp[b]) for a, b, mirror in lst]
            )
        np.testing.assert_allclose(
            C.ratemap(s[lev][C.MI["all"]][:, [r]], d["occ"][C.MI["all"]])[0],
            mp["all"],
            rtol=1e-3,
            atol=1e-5,
        )
    # level C: the fit within each half
    yc = np.where(parity == 1, resid(y, X_c, parity == 1), resid(y, X_c, parity == 0)) + y.mean()
    want["r_half_C"] = corr(rmap(yc, masks["odd"]), rmap(yc, masks["even"]))
    if not y[parity == 1].any() or not y[parity == 0].any():
        want["r_half_C"] = np.nan  # no activity in one half: the residual map is flat
    want["mrl_C"] = ego.ebc_score(rmap(yc, masks["all"]), C.ANGLES, C.DIST_CENTRES)["mrl"]
    want["mrs_C"] = mrs(rmap(yc, masks["all"]))
    # prediction of one half from the square x head direction means of the other
    rs = []
    for tr, te in ((0, 1), (1, 0)):
        a, b = parity == tr, parity == te
        means = np.full(phd.max() + 1, yb[a].mean())
        cnt = np.bincount(phd[a], minlength=means.size)
        means[cnt > 0] = (
            np.bincount(phd[a], weights=yb[a], minlength=means.size) / np.maximum(cnt, 1)
        )[cnt > 0]
        rs.append(corr(rmap(means[phd], b), rmap(yb, b)))
    want["r_pred_B"] = np.mean(rs)
    got = {k: float(v[r]) for k, v in vals.items()}
    got["r_pred_B"] = float(r_pred[r])
    for k in want:
        diff = abs(got[k] - want[k]) if np.isfinite(want[k]) or np.isfinite(got[k]) else 0.0
        worst = max(worst, diff)
        flag = "" if diff < 2e-3 else "   <-- differs"
        print(f"roi {rois[r]:4d} {k:14s} matrix {got[k]:+.5f} direct {want[k]:+.5f}{flag}")
print(f"{exp_id} {signal}: largest difference {worst:.2e}")
