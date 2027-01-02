"""Egocentric boundary maps of cell bodies, dendrites and rejected ROIs. Local, read-only.

For every ROI of the 23 recordings in the analysis (counted cell bodies, counted dendrites and the
ROIs the classifier rejected, which serve as the control) and for each activity signal
(``scripts/main_findings/signals.py``), the mean activity is mapped against the bearing (24 bins of
15 deg, relative to head direction) and distance (12 bins of 0.25 maze squares, to 3 squares) of
the maze walls seen from the head: the egocentric boundary map of
``hm2p.analysis.egocentric`` (Alexander et al. 2020; Hinman et al. 2019; references in that
module). Bearing 0 is straight ahead and +90 deg is the animal's right.

Frames used: not in ``bad_frames``, mouse on the spot or travelling (``move_state`` 1 or 2), head
in a maze square, head direction known.

Levels of the signal
  A  as it is
  B  after an additive least-squares fit of movement (on the spot or travelling x fifths of head
     speed x light) and turning speed (5 bins) is taken out, the mean of the signal added back
  B2 as B with the angle of the head on the body (5 bins), speeding up or slowing down (thirds)
     and the time in the recording (blocks of 5 min) also in the fit
  C  as B2 with square x head direction (8 bins of 45 deg) also in the fit; the fit is made
     separately in each half of the recording, so that the halves stay independent

Measures (levels A, B and B2 unless stated)
  mrl          mean resultant length of the map (``egocentric.ebc_score``: resultant of the
               largest value at each bearing), all frames, and lights on and off separately
  mrs          resultant length over all bins of the map: each bin of the map, negative values
               set to 0, is a weight at its bearing; the length of the weighted mean vector
  r_half       correlation over map bins between the maps of the odd and even light cycles
               (one cycle = one minute dark and one minute light); also at level C, with mrl
               and mrs
  r_ld         map with the lights on against map with the lights off
  r_within     map of one light condition, odd cycles against even cycles (mean of the two
               lights; r_half_light and r_half_dark are the two terms)
  r_cross      lights on in odd cycles against lights off in even cycles and the reverse (mean);
               same amount of data as r_within
  r_side       left half of the maze (columns 0 to 2) against the mirror-image right half
               (columns 4 to 6)
  r_axis       heading along the maze x axis against heading along the y axis
  r_sense      heading towards +x or +y against heading towards -x or -y
  r_mirror     as r_sense with the second map mirrored left to right
  r_pred (B)   the map of one half against the map predicted for that half by the mean activity
               in each square x head direction bin of the other half (no null)

Every measure with a null is recomputed for K circular shifts of the signal among the frames used
(at least 20 s; time-shift null as in ``egocentric.ebc_significance``); the fits of levels B and C
are repeated on every shifted copy. p = (1 + number of shifts at or above the observed value) /
(K + 1). Calibration: cell bodies and dendrites are also run against the behaviour of another
animal's recording (frame i of one with frame i of the other).

The correlation between two maps is the product-moment correlation over the bins with at least
five frames in both; it is used as a similarity measure and is tested only against the shifts.

Implementation: for one shift, the summed activity in every map bin of every subset of frames is
one sparse matrix product. The fitted values of levels B and C are linear in the signal, so their
sums per map bin follow from the sums of the signal per group and constant count matrices.

Usage: PYTHONPATH=src python scripts/main_findings/egocentric/compute.py [n_workers]
           [--signals spikes,dff,events,deconv] [--k 500] [--only i j ...]
Output: results/main-findings/egocentric/parts/{signal}/{exp_id}.pkl, then merged to
rois_{signal}.csv, maps_{signal}.npz and recordings.csv. A recording and signal with a part file
is not recomputed.
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import csv  # noqa: E402
import pickle  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from multiprocessing import Pool  # noqa: E402
from pathlib import Path  # noqa: E402

import h5py  # noqa: E402
import numpy as np  # noqa: E402
from scipy import sparse  # noqa: E402

from hm2p.analysis import egocentric as ego  # noqa: E402
from hm2p.analysis.cells import ARTEFACT, DEND, SOMA, counted_cells  # noqa: E402
from hm2p.maze.route import fit_maze_affine, frame_squares  # noqa: E402
from hm2p.maze.topology import build_rose_maze  # noqa: E402

ROOT = Path(os.environ.get("HM2P_ROOT", str(Path(__file__).resolve().parents[3])))
sys.path.insert(0, str(ROOT / "scripts" / "main_findings"))
from roi_groups import read_groups  # noqa: E402
from signals import SIGNALS, deconv_path, load_signals  # noqa: E402

OUT = ROOT / "results" / "main-findings" / "egocentric"
MAZE = build_rose_maze()
CELLS = np.array(MAZE.cell_list)
WALLS = ego.maze_wall_segments(MAZE)
N_ANG = 24
ANGLES = ego.ebc_angle_centres(N_ANG)
EDGES = ego.default_dist_edges()
N_DIST = EDGES.size - 1
DIST_CENTRES = (EDGES[:-1] + EDGES[1:]) / 2.0
N_BIN = N_ANG * N_DIST
MIN_OCC = 5  # frames; bins below are left out, as in egocentric.egocentric_boundary_ratemap
MIN_BINS = 20  # bins two maps must share for a correlation
MIN_SHIFT_S = 20.0
MIN_FRAMES = 1000
EPS = 1e-3
MISMATCH_STEP = 5  # behaviour of the recording five places on in the list (always another animal)
KIND = {SOMA: "soma", DEND: "dendrite", ARTEFACT: "control"}
SEED = 20261230

# Subsets of frames. A frame belongs to one cell of light (2) x cycle parity (2) x side of the
# maze (left, centre, right) x heading quadrant (+x, +y, -x, -y); every map is a sum of cells.
N_PART = 2 * 2 * 3 * 4
MAPS = (
    "all",
    "odd",
    "even",
    "light",
    "dark",
    "light_odd",
    "light_even",
    "dark_odd",
    "dark_even",
    "left",
    "right",
    "axis_x",
    "axis_y",
    "fwd",
    "rev",
)
MI = {m: i for i, m in enumerate(MAPS)}


def _part_weights() -> np.ndarray:
    """(maps, cells) 0/1 matrix: which cells of the partition make up each map."""
    w = np.zeros((len(MAPS), N_PART))
    for light in range(2):
        for parity in range(2):
            for side in range(3):
                for quad in range(4):
                    c = ((light * 2 + parity) * 3 + side) * 4 + quad
                    on = {
                        "all": True,
                        "odd": parity == 1,
                        "even": parity == 0,
                        "light": light == 1,
                        "dark": light == 0,
                        "light_odd": light == 1 and parity == 1,
                        "light_even": light == 1 and parity == 0,
                        "dark_odd": light == 0 and parity == 1,
                        "dark_even": light == 0 and parity == 0,
                        "left": side == 0,
                        "right": side == 2,
                        "axis_x": quad % 2 == 0,
                        "axis_y": quad % 2 == 1,
                        "fwd": quad < 2,
                        "rev": quad >= 2,
                    }
                    for m, flag in on.items():
                        w[MI[m], c] = float(flag)
    return w


W_AGG = _part_weights()
# correlations between maps: name -> list of (map a, map b, mirror b); the mean over the list
PAIRS = {
    "r_half": [("odd", "even", False)],
    "r_ld": [("light", "dark", False)],
    "r_half_light": [("light_odd", "light_even", False)],
    "r_half_dark": [("dark_odd", "dark_even", False)],
    "r_within": [("light_odd", "light_even", False), ("dark_odd", "dark_even", False)],
    "r_cross": [("light_odd", "dark_even", False), ("light_even", "dark_odd", False)],
    "r_side": [("left", "right", False)],
    "r_axis": [("axis_x", "axis_y", False)],
    "r_sense": [("fwd", "rev", False)],
    "r_mirror": [("fwd", "rev", True)],
}
MRL_MAPS = {"mrl": "all", "mrl_light": "light", "mrl_dark": "dark"}
MIRROR = (np.arange(N_ANG)[::-1, None] * N_DIST + np.arange(N_DIST)[None, :]).ravel()
EXPI = np.exp(1j * np.deg2rad(ANGLES))


def compress(codes: np.ndarray) -> np.ndarray:
    """Codes renumbered 0..n-1."""
    _, inv = np.unique(codes, return_inverse=True)
    return inv.astype(np.int64)


def sync_path(exp_id: str) -> Path:
    animal = exp_id.split("_")[-1]
    ses = f"ses-{exp_id[:8]}T{exp_id[9:11]}{exp_id[12:14]}{exp_id[15:17]}"
    return ROOT / "results" / "main-findings" / "sync" / f"sub-{animal}" / ses / "sync.h5"


def load_behaviour(exp_id: str) -> dict:
    """Behaviour of one recording at the imaging frames, head position in maze units."""
    with h5py.File(sync_path(exp_id)) as f:

        def g(k):
            return f[k][:].astype(float)

        t = g("frame_times")
        bad = f["bad_frames"][:].astype(bool)
        bx, by = g("x_maze"), g("y_maze")
        fit = fit_maze_affine(g("x_body_mm"), g("y_body_mm"), bx, by)
        hx, hy = fit.apply(g("x_head_mm"), g("y_head_mm"))
        lin = np.array([[fit.cx[0], fit.cx[1]], [fit.cy[0], fit.cy[1]]])
        if np.linalg.det(lin) <= 0:
            # a mirrored maze frame would swap left and right in the map
            raise ValueError(f"{exp_id}: maze frame is mirrored relative to the image")
        heading = ego.heading_in_frame(ego.hd_to_frame_heading(g("hd_deg")), lin)
        square, _, _ = frame_squares(MAZE, t, hx, hy, bx, by, bad=bad)
        speed = g("speed_head_smooth_cm_s")
        out = {
            "headbody": ego.head_body_angle(heading, hx, hy, bx, by),
            "accel": np.gradient(speed, t),
            "exp_id": exp_id,
            "fps": float(f.attrs["fps_imaging"]),
            "t": t,
            "bad": bad,
            "square": square,
            "heading": heading,
            "state": f["move_state"][:],
            "speed": speed,
            "ahv": g("ahv_deg_s"),
            "light": f["light_on"][:].astype(bool),
        }
    c = CELLS[np.maximum(square, 0)]
    out["px"] = np.clip(hx, c[:, 0] + EPS, c[:, 0] + 1 - EPS)
    out["py"] = np.clip(hy, c[:, 1] + EPS, c[:, 1] + 1 - EPS)
    out["used"] = ~bad & (square >= 0) & np.isfinite(heading) & np.isin(out["state"], (1, 2))
    return out


def pinv_sym(gram: np.ndarray) -> np.ndarray:
    """Pseudo-inverse of a symmetric count matrix.

    The one-hot blocks of the fit each sum to one, so the matrix has exact null directions;
    eigenvalues below 1e-9 of the largest are treated as zero.
    """
    w, v = np.linalg.eigh(gram)
    keep = w > 1e-9 * w.max()
    return (v[:, keep] / w[keep]) @ v[:, keep].T


def _onehot(codes: np.ndarray, n: int) -> sparse.csr_matrix:
    m = codes.size
    return sparse.csr_matrix((np.ones(m), (codes, np.arange(m))), shape=(n, m))


def build_design(b: dict, n: int, ok_extra: np.ndarray | None = None) -> dict:
    """Bins, subsets and fit matrices for the first ``n`` frames of a recording's behaviour."""
    used = b["used"][:n].copy()
    if ok_extra is not None:
        used &= ok_extra[:n]
    pos = np.flatnonzero(used)
    m = pos.size
    hdg = b["heading"][pos]
    sq = b["square"][pos]
    light = b["light"][pos].astype(np.int64)
    rays = ego.ray_wall_distances(b["px"][pos], b["py"][pos], hdg, WALLS, ANGLES)
    flat = ego._ebc_bins(rays, np.ones(m, dtype=bool), EDGES)  # (m, 24), -1 beyond 3 squares
    parity = (np.floor((b["t"][pos] - b["t"][0]) / 120.0).astype(np.int64)) % 2
    col = CELLS[sq][:, 0]
    side = np.where(col <= 2, 0, np.where(col >= 4, 2, 1))
    quad = np.round(hdg / 90.0).astype(np.int64) % 4
    part = ((light * 2 + parity) * 3 + side) * 4 + quad
    keep = flat >= 0
    frames = np.broadcast_to(np.arange(m)[:, None], flat.shape)
    rows = part[:, None] * N_BIN + flat
    e_mat = sparse.csr_matrix(
        (np.ones(int(keep.sum())), (rows[keep], frames[keep])), shape=(N_PART * N_BIN, m)
    )
    # movement x light groups and turning bins
    trav = b["state"][pos] == 2
    sp = b["speed"][pos].copy()
    sp[~np.isfinite(sp)] = np.nanmedian(sp)
    fifth = np.zeros(m, dtype=np.int64)
    for sel in (trav, ~trav):
        if sel.sum() > 50:
            fifth[sel] = np.digitize(sp[sel], np.quantile(sp[sel], [0.2, 0.4, 0.6, 0.8]))
    grp = compress((trav.astype(np.int64) * 5 + fifth) * 2 + light)
    ahv = b["ahv"][pos]
    turn = np.where(np.isfinite(ahv), np.digitize(ahv, [-120.0, -30.0, 30.0, 120.0]), 2)
    hb = b["headbody"][pos]
    hb5 = np.where(np.isfinite(hb), np.digitize(hb, [-30.0, -10.0, 10.0, 30.0]), 2)
    acc = b["accel"][pos]
    acc3 = np.where(np.isfinite(acc), np.digitize(acc, np.nanquantile(acc, [1 / 3, 2 / 3])), 1)
    tblock = compress(np.floor((b["t"][pos] - b["t"][0]) / 300.0).astype(np.int64))
    hd8 = np.floor(((hdg + 22.5) % 360.0) / 45.0).astype(np.int64) % 8
    phd = compress(sq.astype(np.int64) * 8 + hd8)
    n_g, n_t, n_p = int(grp.max()) + 1, int(tblock.max()) + 1, int(phd.max()) + 1
    nz = n_g + 5  # rows of level B
    nz2 = nz + 5 + 3 + n_t  # rows of level B2
    nzc = nz2 + n_p  # rows of level C
    zc = sparse.vstack(
        [
            _onehot(grp, n_g),
            _onehot(turn, 5),
            _onehot(hb5, 5),
            _onehot(acc3, 3),
            _onehot(tblock, n_t),
            _onehot(phd, n_p),
        ]
    ).tocsr()
    # the same rows split by cycle parity, for the fits made within one half
    zr, zf = zc.nonzero()
    zc_par = sparse.csr_matrix((np.ones(zr.size), (parity[zf] * nzc + zr, zf)), shape=(2 * nzc, m))
    big = sparse.vstack([e_mat, zc_par]).tocsr().astype(np.float32)

    occ_part = np.asarray(e_mat.sum(axis=1)).ravel().reshape(N_PART, N_BIN)
    counts = np.asarray((e_mat @ zc.T).todense()).reshape(N_PART, N_BIN, nzc)
    occ = W_AGG @ occ_part  # (maps, bins)
    cz = np.tensordot(W_AGG, counts[:, :, :nz2], axes=(1, 0))  # (maps, bins, nz2)
    gram_all = np.asarray((zc[:nz2] @ zc[:nz2].T).todense())
    wz = pinv_sym(gram_all[:nz, :nz])
    wz2 = pinv_sym(gram_all)
    half = {}
    for h, name in ((0, "even"), (1, "odd")):
        zh = zc[:, np.flatnonzero(parity == h)]
        gram = np.asarray((zh @ zh.T).todense())
        cells_h = [
            c for c in range(N_PART) if (c // 12) % 2 == h
        ]  # part = ((light*2+parity)*3+side)*4+quad
        half[h] = {
            "map": MI[name],
            "gram": gram,
            "w": pinv_sym(gram),
            "c": counts[cells_h].sum(axis=0),  # (bins, nzc) counts within this half
        }
    # how much of the map bins a square x head direction partition accounts for
    # (share of the variance over frames of the 0/1 membership of every map bin that lies between
    # the bins of the partition, summed over map bins)
    cp = half[0]["c"][:, nz2:] + half[1]["c"][:, nz2:]
    n_p_frames = np.bincount(phd, minlength=n_p).astype(float)
    occ_all = occ[MI["all"]]
    between = (cp * cp / n_p_frames[None, :]).sum(axis=1) - occ_all**2 / m
    total = occ_all - occ_all**2 / m
    valid = {i: occ[i] >= MIN_OCC for i in range(len(MAPS))}
    pairs = {}
    for name, lst in PAIRS.items():
        pairs[name] = []
        for a, bb, mirror in lst:
            ia, ib = MI[a], MI[bb]
            vb = valid[ib][MIRROR] if mirror else valid[ib]
            v = np.flatnonzero(valid[ia] & vb)
            jb = MIRROR[v] if mirror else v
            pairs[name].append((ia, ib, v, jb, 1.0 / occ[ia][v], 1.0 / occ[ib][jb]))
    return {
        "n": int(n),
        "pos": pos,
        "m": m,
        "big": big,
        "occ": occ,
        "cz": cz,
        "wz": wz,
        "wz2": wz2,
        "nz": nz,
        "nz2": nz2,
        "nzc": nzc,
        "half": half,
        "pairs": pairs,
        "valid": valid,
        "minutes": m / b["fps"] / 60.0,
        "placehd_r2": float(between.sum() / total.sum()),
        "n_placehd_bins": n_p,
        "light_frac": float(light.mean()),
        "side_frac": [float((side == s).mean()) for s in range(3)],
        "quad_frac": [float((quad == q).mean()) for q in range(4)],
    }


def col_corr(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Correlation of each column of x with the same column of y."""
    if x.shape[0] < MIN_BINS:
        return np.full(x.shape[1], np.nan)
    x = x - x.mean(axis=0)
    y = y - y.mean(axis=0)
    den = np.sqrt((x * x).sum(axis=0) * (y * y).sum(axis=0))
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(den > 0, (x * y).sum(axis=0) / den, np.nan)


def mrl_columns(sums: np.ndarray, occ: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Two resultant lengths for every column of sums (bins, rois).

    First: ``egocentric.ebc_score``, the resultant of the largest value at each bearing.
    Second: the resultant over all bins of the map (negative values set to 0).
    """
    nan = np.full(sums.shape[1], np.nan)
    valid = (occ >= MIN_OCC).reshape(N_ANG, N_DIST)
    has = valid.any(axis=1)
    if not has.any():
        return nan, nan
    with np.errstate(divide="ignore", invalid="ignore"):
        rm = (sums / occ[:, None]).reshape(N_ANG, N_DIST, -1)
    w = np.clip(np.where(valid[:, :, None], rm, -np.inf)[has].max(axis=1), 0.0, None)
    tot = w.sum(axis=0)
    res = np.abs((w * EXPI[has][:, None]).sum(axis=0))
    w2 = np.where(valid[:, :, None], np.clip(rm, 0.0, None), 0.0).sum(axis=1)  # (bearings, rois)
    tot2 = w2.sum(axis=0)
    res2 = np.abs((w2 * EXPI[:, None]).sum(axis=0))
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(tot > 0, res / tot, np.nan), np.where(tot2 > 0, res2 / tot2, np.nan)


def level_sums(y: np.ndarray, d: dict, mean: np.ndarray) -> dict:
    """Summed signal per map bin at levels A, B, B2 and C from one product ``big @ signal``."""
    n_r = y.shape[1]
    d_part = y[: N_PART * N_BIN].reshape(N_PART, N_BIN, n_r)
    zcs = y[N_PART * N_BIN :].reshape(2, d["nzc"], n_r).astype(np.float64)
    a = np.tensordot(W_AGG, d_part, axes=(1, 0))  # (maps, bins, rois)
    nz, nz2 = d["nz"], d["nz2"]
    zs = zcs[:, :nz2].sum(axis=0)
    back = d["occ"][:, :, None] * mean[None, None, :]
    beta = d["wz"] @ zs[:nz]
    b = a - d["cz"][:, :, :nz] @ beta + back
    b2 = a - d["cz"] @ (d["wz2"] @ zs) + back
    c, c0 = {}, {}
    for h, hh in d["half"].items():
        # c0: residual only. A half without any activity gives exactly 0 here, so that its
        # correlation is undefined and not the correlation of rounding errors.
        c0[h] = a[hh["map"]] - hh["c"] @ (hh["w"] @ zcs[h])
        c[h] = c0[h] + d["occ"][hh["map"]][:, None] * mean[None, :]
    return {"A": a, "B": b, "B2": b2, "C": c, "C0": c0, "zcs": zcs, "beta": beta}


def measures(s: dict, d: dict) -> dict:
    """Every measure with a null, for all ROIs: {name: (rois,)}."""
    out = {}
    for lev in ("A", "B", "B2"):
        x = s[lev]
        for name, mp in MRL_MAPS.items():
            out[f"{name}_{lev}"], out[f"{name.replace('mrl', 'mrs')}_{lev}"] = mrl_columns(
                x[MI[mp]], d["occ"][MI[mp]]
            )
        for name, lst in d["pairs"].items():
            r = [
                col_corr(x[ia][v] * oa[:, None], x[ib][jb] * ob[:, None])
                for ia, ib, v, jb, oa, ob in lst
            ]
            out[f"{name}_{lev}"] = np.mean(r, axis=0)
    ia, ib, v, jb, oa, ob = d["pairs"]["r_half"][0]
    out["r_half_C"] = col_corr(s["C0"][1][v] * oa[:, None], s["C0"][0][jb] * ob[:, None])
    out["mrl_C"], out["mrs_C"] = mrl_columns(s["C"][0] + s["C"][1], d["occ"][MI["all"]])
    return out


def predicted_map_corr(s: dict, d: dict, mean: np.ndarray) -> np.ndarray:
    """Map of one half against the map predicted from square x head direction in the other.

    The level B signal is averaged in every square x head direction bin of the training half;
    each frame of the test half is given the mean of its bin (the mean of the training half for
    a bin it did not visit), and the predicted map is the map of those values.
    """
    nz, nz2 = d["nz"], d["nz2"]
    rs = []
    for tr, te in ((0, 1), (1, 0)):
        gram = d["half"][tr]["gram"]
        cnt = np.diag(gram)[nz2:]
        psum = s["zcs"][tr][nz2:] - gram[nz2:, :nz] @ s["beta"] + cnt[:, None] * mean[None, :]
        with np.errstate(divide="ignore", invalid="ignore"):
            mp = np.where(cnt[:, None] > 0, psum / cnt[:, None], psum.sum(axis=0) / cnt.sum())
        pred = d["half"][te]["c"][:, nz2:] @ mp
        it = d["half"][te]["map"]
        v = np.flatnonzero(d["valid"][it])
        o = 1.0 / d["occ"][it][v]
        rs.append(col_corr(pred[v] * o[:, None], s["B"][it][v] * o[:, None]))
    return np.mean(rs, axis=0)


def ratemap(sums: np.ndarray, occ: np.ndarray) -> np.ndarray:
    """(rois, angle, distance) maps from (bins, rois) sums; NaN below the occupancy limit."""
    with np.errstate(divide="ignore", invalid="ignore"):
        rm = sums / occ[:, None]
    rm[occ < MIN_OCC] = np.nan
    return np.ascontiguousarray(rm.T).reshape(-1, N_ANG, N_DIST)


def run_null(sig: np.ndarray, d: dict, fps: float, k: int, rng, full: bool) -> dict:
    """Observed measures, shift nulls and (with ``full``) the observed maps of all ROIs.

    sig: (frames used, rois) float32.
    """
    m, n_r = sig.shape
    mean = sig.mean(axis=0).astype(np.float64)
    offsets = ego._shift_offsets(m, k, int(round(MIN_SHIFT_S * fps)), rng)
    null: dict[str, np.ndarray] = {}
    extra: dict = {}
    for j, off in enumerate(np.concatenate([[0], offsets])):
        shifted = sig if j == 0 else np.roll(sig, int(off), axis=0)
        s = level_sums(d["big"] @ shifted, d, mean)
        vals = measures(s, d)
        if j == 0:
            null = {name: np.full((k + 1, n_r), np.nan) for name in vals}
            if full:
                extra["r_pred_B"] = predicted_map_corr(s, d, mean)
                for lev in ("A", "B"):
                    for mp in ("all", "odd", "even", "light", "dark"):
                        extra[f"map_{lev}_{mp}"] = ratemap(s[lev][MI[mp]], d["occ"][MI[mp]])
        for name, v in vals.items():
            null[name][j] = v
    out = {"extra": extra}
    for name, arr in null.items():
        obs, nl = arr[0], arr[1:]
        ok = np.isfinite(nl)
        n_ok = ok.sum(axis=0)
        with np.errstate(invalid="ignore", divide="ignore"):
            ge = (np.where(ok, nl, -np.inf) >= obs[None, :]).sum(axis=0)
            p = np.where(np.isfinite(obs) & (n_ok > 0), (1 + ge) / (n_ok + 1), np.nan)
            mu = np.where(n_ok > 0, np.nansum(nl, axis=0) / np.maximum(n_ok, 1), np.nan)
            sd = np.sqrt(
                np.where(
                    n_ok > 1,
                    np.nansum((nl - mu[None, :]) ** 2, axis=0) / np.maximum(n_ok - 1, 1),
                    np.nan,
                )
            )
        out[name] = {"obs": obs, "null": mu, "sd": sd, "p": p}
    return out


def preferred(maps: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``egocentric.ebc_score`` of every map: mean resultant length, bearing and distance."""
    sc = [ego.ebc_score(mp, ANGLES, DIST_CENTRES) for mp in maps]
    return (
        np.array([x["mrl"] for x in sc]),
        np.array([x["preferred_angle"] for x in sc]),
        np.array([x["preferred_distance"] for x in sc]),
    )


def run(task):
    i, signals, k, out = task
    t0 = time.time()
    exp_id = SHEET[i]["exp_id"]
    todo = [s for s in signals if not (out / "parts" / s / f"{exp_id}.pkl").exists()]
    if "deconv" in todo and not deconv_path(ROOT, exp_id).exists():
        todo.remove("deconv")
    if not todo:
        return exp_id, []
    beh = load_behaviour(exp_id)
    with h5py.File(sync_path(exp_id)) as f:
        rt, keep = f["roi_types"][:], f["roi_keep"][:]
        sel = counted_cells(rt, keep, types=(SOMA, DEND)) | (rt == ARTEFACT)
        sel &= read_groups(f) != "same_cell"  # one ROI per cell (roi_groups.py)
        rois = np.flatnonzero(sel)
        sigs = load_signals(f, ROOT, exp_id, rois)
        tr_roi = f["transients/roi"][:].astype(np.int64)
        onset = np.nan_to_num(f["transients/onset_frame"][:].astype(float), nan=0.0)
        tr_on = np.clip(np.round(onset).astype(np.int64), 0, beh["t"].size - 1)
    kinds = rt[rois]
    n = beh["t"].size
    finite = np.ones(n, dtype=bool)
    for name in sorted(set(todo) | {"spikes", "dff"}):
        finite &= np.isfinite(sigs[name]).all(axis=0)
    d = build_design(beh, n, finite)
    if d["m"] < MIN_FRAMES:
        print(f"{exp_id}: {d['m']} frames, skipped", flush=True)
        return exp_id, []
    used = np.zeros(n, dtype=bool)
    used[d["pos"]] = True
    ev_used = np.bincount(tr_roi[used[tr_on]], minlength=rt.size)[rois]
    ev_all = np.bincount(tr_roi, minlength=rt.size)[rois]
    # another animal's behaviour, for cell bodies and dendrites
    other_id = SHEET[(i + MISMATCH_STEP) % len(SHEET)]["exp_id"]
    assert other_id.split("_")[-1] != exp_id.split("_")[-1]
    other = load_behaviour(other_id)
    n_mm = min(n, other["t"].size)
    d_mm = build_design(other, n_mm, (finite & ~beh["bad"])[:n_mm])
    is_cell = kinds != ARTEFACT
    info = {
        "exp_id": exp_id,
        "animal": exp_id.split("_")[-1],
        "fibre": SHEET[i]["fibre"],
        "celltype": ANIMALS.get(exp_id.split("_")[-1]),
        "n_frames": n,
        "n_used": d["m"],
        "used_min": round(d["minutes"], 2),
        "placehd_r2": d["placehd_r2"],
        "n_placehd_bins": d["n_placehd_bins"],
        "light_frac": d["light_frac"],
        "side_left": d["side_frac"][0],
        "side_centre": d["side_frac"][1],
        "side_right": d["side_frac"][2],
        "axis_x_frac": d["quad_frac"][0] + d["quad_frac"][2],
        "fwd_frac": d["quad_frac"][0] + d["quad_frac"][1],
        "n_soma": int((kinds == SOMA).sum()),
        "n_dendrite": int((kinds == DEND).sum()),
        "n_control": int((kinds == ARTEFACT).sum()),
        "mismatch_with": other_id,
        "mismatch_used_min": round(d_mm["minutes"], 2),
        "k": k,
    }
    done = []
    for name in todo:
        rng = np.random.default_rng([SEED, i])  # the same shifts for every signal
        sig = np.ascontiguousarray(sigs[name][:, d["pos"]].T, dtype=np.float32)
        res = run_null(sig, d, beh["fps"], k, rng, full=True)
        ex = res.pop("extra")
        # the vectorised score must reproduce the tested library function
        for lev in ("A", "B"):
            lib_mrl, ang, dist = preferred(ex[f"map_{lev}_all"])
            np.testing.assert_allclose(lib_mrl, res[f"mrl_{lev}"]["obs"], rtol=1e-4, atol=1e-6)
            ex[f"pref_angle_{lev}"], ex[f"pref_dist_{lev}"] = ang, dist
        for mp in ("odd", "even", "light", "dark"):
            _, ex[f"pref_angle_B_{mp}"], ex[f"pref_dist_B_{mp}"] = preferred(ex[f"map_B_{mp}"])
        rng_mm = np.random.default_rng([SEED, i, 1])
        sig_mm = np.ascontiguousarray(sigs[name][is_cell][:, d_mm["pos"]].T, dtype=np.float32)
        res_mm = (
            run_null(sig_mm, d_mm, other["fps"], k, rng_mm, full=False) if is_cell.any() else {}
        )
        res_mm.pop("extra", None)
        cell_idx = np.cumsum(is_cell) - 1
        rows = []
        var = sig.var(axis=0)
        for r in range(rois.size):
            row = {
                "exp_id": exp_id,
                "animal": info["animal"],
                "fibre": info["fibre"],
                "celltype": info["celltype"],
                "roi": int(rois[r]),
                "kind": KIND[int(kinds[r])],
                "signal": name,
                "n_used": d["m"],
                "used_min": info["used_min"],
                "events_used": int(ev_used[r]),
                "events_all": int(ev_all[r]),
                "mean_signal": float(sig[:, r].mean()),
                "tested": bool(var[r] > 0),
            }
            for stat, v in res.items():
                for key in ("obs", "null", "sd", "p"):
                    row[f"{stat}_{key}"] = float(v[key][r])
            row["r_pred_B"] = float(ex["r_pred_B"][r])
            for key in ex:
                if key.startswith("pref_"):
                    row[key] = float(ex[key][r])
            if is_cell[r]:
                for stat, v in res_mm.items():
                    row[f"mm_{stat}_obs"] = float(v["obs"][cell_idx[r]])
                    row[f"mm_{stat}_p"] = float(v["p"][cell_idx[r]])
            rows.append(row)
        part = {
            "info": info,
            "rows": rows,
            "maps": {
                key: ex[key].astype(np.float32)
                for key in (
                    "map_A_all",
                    "map_B_all",
                    "map_B_odd",
                    "map_B_even",
                    "map_B_light",
                    "map_B_dark",
                )
            },
            "occ_all": d["occ"][MI["all"]].reshape(N_ANG, N_DIST),
        }
        (out / "parts" / name).mkdir(parents=True, exist_ok=True)
        tmp = out / "parts" / name / f"{exp_id}.tmp"
        with open(tmp, "wb") as fh:
            pickle.dump(part, fh)
        tmp.rename(out / "parts" / name / f"{exp_id}.pkl")
        done.append(name)
    print(
        f"{exp_id} rois {rois.size} (soma {info['n_soma']}, dendrite {info['n_dendrite']}, "
        f"control {info['n_control']}) used {d['minutes']:.1f} min, signals {done}, "
        f"{time.time() - t0:.0f} s",
        flush=True,
    )
    return exp_id, done


def collect(signals, out: Path) -> None:
    """Merge the per-recording parts into one table and one map file per signal."""
    infos = {}
    for name in signals:
        files = sorted((out / "parts" / name).glob("*.pkl"))
        if not files:
            continue
        rows, maps, occ = [], {}, {}
        for p in files:
            part = pickle.load(open(p, "rb"))
            infos[part["info"]["exp_id"]] = part["info"]
            rows += part["rows"]
            for key, v in part["maps"].items():
                maps.setdefault(key, []).append(v)
            occ[part["info"]["exp_id"]] = part["occ_all"]
        keys = []
        for row in rows:
            for key in row:
                if key not in keys:
                    keys.append(key)
        with open(out / f"rois_{name}.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
        np.savez_compressed(
            out / f"maps_{name}.npz",
            exp_id=np.array([r["exp_id"] for r in rows]),
            roi=np.array([r["roi"] for r in rows]),
            kind=np.array([r["kind"] for r in rows]),
            angle_centres=ANGLES,
            dist_centres=DIST_CENTRES,
            occ_exp_id=np.array(list(occ)),
            occ=np.array(list(occ.values())),
            **{key: np.concatenate(v) for key, v in maps.items()},
        )
        print(f"{name}: {len(rows)} ROIs of {len(files)} recordings")
    if infos:
        keys = list(next(iter(infos.values())))
        with open(out / "recordings.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=keys)
            w.writeheader()
            w.writerows(infos[e] for e in sorted(infos))


ANIMALS = {
    r["animal_id"]: r["celltype"]
    for r in csv.DictReader(open(ROOT / "metadata" / "imaging" / "animals.csv", newline=""))
}
SHEET = sorted(
    (
        r
        for r in csv.DictReader(open(ROOT / "metadata" / "imaging" / "experiments.csv", newline=""))
        if str(r["exclude"]).strip() != "1"
    ),
    key=lambda r: r["exp_id"],
)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("workers", nargs="?", type=int, default=2)
    ap.add_argument("--signals", default=",".join(SIGNALS))
    ap.add_argument("--k", type=int, default=500)
    ap.add_argument("--only", nargs="*", type=int, default=[])
    ap.add_argument("--collect-only", action="store_true")
    ap.add_argument("--tag", default="", help="write to a subfolder (trial runs)")
    args = ap.parse_args()
    signals = [s for s in args.signals.split(",") if s]
    out = OUT / args.tag if args.tag else OUT
    out.mkdir(parents=True, exist_ok=True)
    if not args.collect_only:
        todo = args.only or list(range(len(SHEET)))
        tasks = [(i, signals, args.k, out) for i in todo]
        with Pool(min(args.workers, 2)) as pool:
            for _ in pool.imap_unordered(run, tasks, chunksize=1):
                pass
    collect(signals, out)
