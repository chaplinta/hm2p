"""Neighbours through a wall: cross-validated similarity of activity between maze squares, per ROI.

Question: is the activity of an ROI in two maze squares alike according to the straight-line
distance between the squares or according to the distance along the corridors? This script
computes, for every ROI of every recording, the products from which any pair-of-squares measure
can be formed afterwards (``summarise.py``).

Frames. Travelling (``move_state == 2``), not in ``bad_frames``, head, body centre, head direction
and speed known. The square is that of the head point (the body centre rarely reaches the end
square of a dead end). Frames in which the square of the head and the square of the body centre
are more than one step apart along the corridors are left out (a head held over a wall).

Cross-validation across time. The light cycles (1 min each) are grouped in blocks of two (one lit,
one dark) and the blocks are assigned alternately to halves A and B; frames within ``GAP_S`` of a
block boundary are dropped. For the lit-only and dark-only conditions the same halves are used, so
the two halves are always separated by at least one cycle of the other light. The map of an ROI
(mean activity per square) is computed in A and in B. For squares i and j the cross-half product
of the centred maps, ``G_ij = (a_i b_j + a_j b_i) / 2``, has as its expectation the product of the
true (noise-free) centred map values, because the two factors never come from the same block; a
square visited seconds after its neighbour therefore gains nothing from slow drift or calcium
decay. ``G_ii`` estimates the squared true deviation of square i (signal variance), and
``d_ij = G_ii + G_jj - 2 G_ij`` is the cross-validated squared difference (Nili et al. 2014;
Walther et al. 2016), computed here per ROI and not whitened. Two block phases are averaged.

Activity. Each signal is z-scored per ROI over the frames used, so differences are in units of
the ROI's own SD over frames (for dF/F0 a ratio would have no meaning). Variants:
  raw   the z-scored signal
  beh   the mean for head direction (12 bins) x head speed (quartiles) taken out
  beh2  as beh, then the mean for turning taken out: change of head direction over the ``TURN_S``
        seconds before the frame (fifths) x over the ``TURN_S`` seconds after it (fifths)
  hp    the signal minus its running mean over +-``HP_S`` s (slow drift taken out) before z-scoring

Null. The activity of all ROIs is shifted in time within the frames used (circular, at least
``MIN_SHIFT_S``), and everything is recomputed, ``N_SHIFT`` times (variants raw and beh); the same
shifts for every signal.

Outputs in results/main-findings/neighbours/pairs/: ``{exp_id}__{signal}.npz`` (products per ROI,
the half maps themselves, null sums per ROI group, split-half map correlation),
``{exp_id}__pairs_{cond}.csv`` (pairs of
squares with distances and behaviour controls, from ``hm2p.analysis.maze_geometry``) and
``{exp_id}__rois.csv``.

Nili H, Wingfield C, Walther A, Su L, Marslen-Wilson W, Kriegeskorte N. 2014. "A toolbox for
representational similarity analysis." PLoS Comput Biol 10:e1003553.
doi:10.1371/journal.pcbi.1003553
Walther A, Nili H, Ejaz N, Alink A, Kriegeskorte N, Diedrichsen J. 2016. "Reliability of
dissimilarity measures for multi-voxel pattern analysis." NeuroImage 137:188-200.
doi:10.1016/j.neuroimage.2015.12.012

Usage: PYTHONPATH=src python scripts/main_findings/neighbours/compute.py [n_workers] [signal ...]
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import sys  # noqa: E402
import time  # noqa: E402
from multiprocessing import Pool  # noqa: E402
from pathlib import Path  # noqa: E402

import h5py  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import sparse, stats  # noqa: E402

ROOT = Path(os.environ.get("HM2P_ROOT", str(Path(__file__).resolve().parents[3])))
sys.path.insert(0, str(ROOT / "scripts" / "main_findings"))

from roi_groups import read_groups  # noqa: E402
from signals import SIGNALS, load_signals  # noqa: E402

from hm2p.analysis import maze_geometry as mg  # noqa: E402
from hm2p.maze.discretize import discretize_position_fast  # noqa: E402
from hm2p.maze.topology import build_rose_maze  # noqa: E402

OUT = ROOT / "results" / "main-findings" / "neighbours" / "pairs"
SYNC = ROOT / "results" / "main-findings" / "sync"
MAZE = build_rose_maze()
NSQ = len(MAZE.cell_list)
IU = np.triu_indices(NSQ)  # pairs i <= j: the diagonal holds G_ii
CONDS = ("all", "light", "dark")
VARIANTS = ("raw", "beh", "beh2", "hp")
NULL_VARIANTS = ("raw", "beh")
GROUPS = ("soma", "dend", "ctrl")
N_OFF = 2
GAP_S = 5.0
MIN_FRAMES = 15
N_SHIFT = 200
MIN_SHIFT_S = 30.0
HP_S = 60.0
N_HD, N_SPEED = 12, 4
TURN_S, N_TURN = 2.0, 5
PROFILE_BIN_S = 60.0
SEED = 20261230


def sync_path(exp_id: str) -> Path:
    q = exp_id.split("_")
    return SYNC / f"sub-{q[-1]}" / f"ses-{q[0]}T{q[1]}{q[2]}{q[3]}" / "sync.h5"


def block_halves(t: np.ndarray, light: np.ndarray, phase: int, gap_s: float) -> np.ndarray:
    """Half (0, 1; -1 = dropped) per frame from blocks of two light cycles, see module docstring."""
    cyc = np.cumsum(np.r_[0, np.abs(np.diff(light.astype(np.int8)))])
    half = ((cyc + phase) // 2) % 2
    edge = np.flatnonzero(np.diff(half) != 0)
    if edge.size:
        tb = (t[edge] + t[edge + 1]) / 2
        near = np.abs(t[:, None] - tb[None, :]).min(axis=1) < gap_s
        half = np.where(near, -1, half)
    return half.astype(np.int64)


def running_mean(x: np.ndarray, ok: np.ndarray, w: int) -> np.ndarray:
    """Mean of each row of ``x`` over the frames flagged ``ok`` within ``w`` frames either side."""
    n = x.shape[1]
    cs = np.concatenate(
        [np.zeros((x.shape[0], 1)), np.cumsum(np.where(ok, x, 0.0), axis=1)], axis=1
    )
    cn = np.concatenate([[0], np.cumsum(ok)])
    lo, hi = np.clip(np.arange(n) - w, 0, n), np.clip(np.arange(n) + w + 1, 0, n)
    return (cs[:, hi] - cs[:, lo]) / np.maximum(cn[hi] - cn[lo], 1)


def zscore_cols(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Columns of ``x`` (frames x ROIs) z-scored; constant columns become 0 and are flagged False."""
    sd = x.std(axis=0)
    ok = sd > 0
    return np.where(ok, (x - x.mean(axis=0)) / np.where(ok, sd, 1.0), 0.0), ok


def indicator(codes: np.ndarray, n: int, use: np.ndarray) -> sparse.csr_matrix:
    """Sparse (n x frames) matrix with a 1 at (codes[f], f) for the frames in ``use``."""
    f = np.flatnonzero(use)
    return sparse.csr_matrix((np.ones(f.size), (codes[f], f)), shape=(n, codes.size))


def remove_bin_means(x: np.ndarray, ind: sparse.csr_matrix, n: np.ndarray, bins: np.ndarray):
    """``x`` (frames x ROIs) minus the mean of its behaviour bin."""
    return x - (np.asarray(ind @ x) / np.maximum(n, 1)[:, None])[bins]


def half_maps(ind: sparse.csr_matrix, counts: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Mean of ``x`` per (phase, condition, half, square): shape (N_OFF, 3, 2, NSQ, n_roi)."""
    m = np.asarray(ind @ x) / np.maximum(counts, 1)[:, None]
    return m.reshape(N_OFF, len(CONDS), 2, NSQ, x.shape[1])


def pair_products(m: np.ndarray, keep: np.ndarray, same_half: bool = False) -> np.ndarray:
    """Products of centred maps per ROI for all pairs of squares (``IU`` order), NaN if not kept.

    ``m``: (N_OFF, 2, NSQ, n_roi) maps of one condition. Cross-half products by default; with
    ``same_half`` the two factors come from the same half (not cross-validated, for comparison).
    """
    k = np.flatnonzero(keep)
    n_roi = m.shape[-1]
    acc = np.zeros((n_roi, k.size, k.size))
    for o in range(m.shape[0]):
        a, b = m[o, 0][k], m[o, 1][k]
        a, b = a - a.mean(axis=0), b - b.mean(axis=0)
        if same_half:
            acc += 0.5 * (np.einsum("ir,jr->rij", a, a) + np.einsum("ir,jr->rij", b, b))
        else:
            p = np.einsum("ir,jr->rij", a, b)
            acc += 0.5 * (p + p.transpose(0, 2, 1))
    full = np.full((n_roi, NSQ, NSQ), np.nan)
    full[:, k[:, None], k[None, :]] = acc / m.shape[0]
    return full[:, IU[0], IU[1]]


def split_half_rho(m: np.ndarray, keep: np.ndarray) -> np.ndarray:
    """Spearman correlation over squares between the maps of the two halves, per ROI."""
    k = np.flatnonzero(keep)
    out = np.zeros(m.shape[-1])
    for o in range(m.shape[0]):
        ra = stats.rankdata(m[o, 0][k], axis=0)
        rb = stats.rankdata(m[o, 1][k], axis=0)
        ra, rb = ra - ra.mean(axis=0), rb - rb.mean(axis=0)
        den = np.sqrt((ra**2).sum(axis=0) * (rb**2).sum(axis=0))
        with np.errstate(invalid="ignore", divide="ignore"):
            out += np.where(den > 0, (ra * rb).sum(axis=0) / den, np.nan)
    return out / m.shape[0]


def run_recording(args: tuple[str, str, int, tuple[str, ...]]) -> str:
    exp_id, fibre, index, wanted = args
    t0 = time.time()
    with h5py.File(sync_path(exp_id)) as h:
        typ = h["roi_types"][:]
        keep_roi = h["roi_keep"][:].astype(bool)
        grp = np.where(
            typ == 2, 2, np.where(keep_roi & (typ == 0), 0, np.where(keep_roi & (typ == 1), 1, -1))
        )
        grp[read_groups(h) == "same_cell"] = -1  # one ROI per cell (roi_groups.py)
        rois = np.flatnonzero(grp >= 0)
        grp = grp[rois]
        beh = {
            k: h[k][:]
            for k in (
                "frame_times",
                "x_maze",
                "y_maze",
                "bp_head_midpoint_x_maze",
                "bp_head_midpoint_y_maze",
                "hd_deg",
                "light_on",
                "bad_frames",
                "move_state",
                "speed_head_smooth_cm_s",
            )
        }
        sig = load_signals(h, ROOT, exp_id, rois)
    sig = {k: v for k, v in sig.items() if k in wanted}
    t = beh["frame_times"].astype(float)
    n = t.size
    fps = 1.0 / np.median(np.diff(t))
    bad = beh["bad_frames"].astype(bool)
    light = beh["light_on"].astype(bool)
    hx, hy = (
        beh["bp_head_midpoint_x_maze"].astype(float),
        beh["bp_head_midpoint_y_maze"].astype(float),
    )
    bx, by = beh["x_maze"].astype(float), beh["y_maze"].astype(float)
    hd, speed = beh["hd_deg"].astype(float), beh["speed_head_smooth_cm_s"].astype(float)
    known = (
        np.isfinite(hx)
        & np.isfinite(hy)
        & np.isfinite(bx)
        & np.isfinite(by)
        & np.isfinite(hd)
        & np.isfinite(speed)
    )
    sq_head = discretize_position_fast(hx, hy, MAZE).astype(np.int64)
    sq_body = discretize_position_fast(bx, by, MAZE).astype(np.int64)
    use = ~bad & (beh["move_state"] == 2) & known
    use &= MAZE.dist[np.maximum(sq_head, 0), np.maximum(sq_body, 0)] <= 1
    fr = np.flatnonzero(use)  # the frames used, in time order
    nT = fr.size
    sq = sq_head[fr]

    # (phase, condition, half, square) of every frame used
    blocks = []
    counts = np.zeros((N_OFF, len(CONDS), 2, NSQ), dtype=np.int64)
    for o in range(N_OFF):
        half = block_halves(t, light, o, GAP_S)[fr]
        for c, cond in enumerate(CONDS):
            in_cond = (
                np.ones(nT, bool)
                if cond == "all"
                else (light[fr] if cond == "light" else ~light[fr])
            )
            ok = (half >= 0) & in_cond
            code = ((o * len(CONDS) + c) * 2 + np.maximum(half, 0)) * NSQ + sq
            blocks.append(indicator(code, N_OFF * len(CONDS) * 2 * NSQ, ok))
            for hf in (0, 1):
                counts[o, c, hf] = np.bincount(sq[ok & (half == hf)], minlength=NSQ)
    ind = sum(blocks[1:], blocks[0]).tocsr()
    enough = (counts >= MIN_FRAMES).all(axis=(0, 2))  # (cond, square)
    kept = {"all": enough[0], "light": enough[1] & enough[2], "dark": enough[1] & enough[2]}

    # behaviour bins: head direction x head speed
    hd_bin = np.clip((hd[fr] % 360 // (360 / N_HD)).astype(int), 0, N_HD - 1)
    sp_edges = np.quantile(speed[fr], np.linspace(0, 1, N_SPEED + 1)[1:-1])
    bins = hd_bin * N_SPEED + np.searchsorted(sp_edges, speed[fr])
    bin_ind = indicator(bins, N_HD * N_SPEED, np.ones(nT, bool))
    bin_n = np.bincount(bins, minlength=N_HD * N_SPEED).astype(float)
    # turning: change of head direction over the TURN_S seconds before and after each frame
    hdu = np.unwrap(np.deg2rad(pd.Series(hd).ffill().bfill().to_numpy()))
    k_turn = int(round(TURN_S * fps))
    past = np.r_[np.zeros(k_turn), hdu[k_turn:] - hdu[:-k_turn]][fr]
    ahead = np.r_[hdu[k_turn:] - hdu[:-k_turn], np.zeros(k_turn)][fr]
    q = np.linspace(0, 1, N_TURN + 1)[1:-1]
    tbins = np.searchsorted(np.quantile(past, q), past) * N_TURN + np.searchsorted(
        np.quantile(ahead, q), ahead
    )
    turn_ind = indicator(tbins, N_TURN * N_TURN, np.ones(nT, bool))
    turn_n = np.bincount(tbins, minlength=N_TURN * N_TURN).astype(float)

    def variant_of(zraw: np.ndarray, zhp: np.ndarray, v: str) -> np.ndarray:
        if v == "raw":
            return zraw
        if v == "hp":
            return zhp
        x = remove_bin_means(zraw, bin_ind, bin_n, bins)
        return remove_bin_means(x, turn_ind, turn_n, tbins) if v == "beh2" else x

    # pairs of squares with distances and behaviour controls, per condition
    OUT.mkdir(parents=True, exist_ok=True)
    for cond in CONDS:
        states = np.full(n, -1, dtype=np.int64)
        in_cond = (
            np.ones(nT, bool) if cond == "all" else (light[fr] if cond == "light" else ~light[fr])
        )
        states[fr[in_cond]] = sq[in_cond]
        kk = np.flatnonzero(kept[cond])
        if kk.size < 2:
            continue
        desc = mg.state_descriptors(states, kk, hd, speed, fps, PROFILE_BIN_S)
        pairs = mg.pair_table(desc, MAZE, directed=False)
        pairs["n_i"] = desc["n_frames"].to_numpy()[pairs["i"]]
        pairs["n_j"] = desc["n_frames"].to_numpy()[pairs["j"]]
        pairs.to_csv(OUT / f"{exp_id}__pairs_{cond}.csv", index=False)
    pd.DataFrame(
        {
            "exp_id": exp_id,
            "animal": exp_id.split("_")[-1],
            "fibre": fibre,
            "roi": rois,
            "group": np.array(GROUPS)[grp],
        }
    ).to_csv(OUT / f"{exp_id}__rois.csv", index=False)

    rng = np.random.default_rng(SEED + index)
    min_shift = int(round(MIN_SHIFT_S * fps))
    shifts = rng.integers(min_shift, nT - min_shift, size=N_SHIFT)
    w_hp = int(round(HP_S * fps))
    npair = IU[0].size
    for name, x in sig.items():
        z = {}
        z["raw"], active = zscore_cols(np.ascontiguousarray(x[:, fr].T))
        z["hp"], _ = zscore_cols(np.ascontiguousarray((x - running_mean(x, ~bad, w_hp))[:, fr].T))
        res: dict[str, np.ndarray] = {
            "active": active,
            "kept": np.stack([kept[c] for c in CONDS]),
            "counts": counts,
            "shifts": shifts,
            "n_frames": np.array(nT),
            "mean_travelling": x[:, fr].mean(axis=1),
        }
        for v in VARIANTS:
            m = half_maps(ind, counts.ravel().astype(float), variant_of(z["raw"], z["hp"], v))
            res[f"M_{v}"] = m.astype(np.float32)
            for c, cond in enumerate(CONDS):
                g = pair_products(m[:, c], kept[cond])
                g[~active] = np.nan
                res[f"G_{v}_{cond}"] = g.astype(np.float32)
                rho = split_half_rho(m[:, c], kept[cond])
                rho[~active] = np.nan
                res[f"rel_{v}_{cond}"] = rho.astype(np.float32)
            if v == "raw":
                g = pair_products(m[:, 0], kept["all"], same_half=True)
                g[~active] = np.nan
                res["Gsame_raw_all"] = g.astype(np.float32)
        null = {
            (v, cond): np.zeros((N_SHIFT, len(GROUPS), npair), np.float32)
            for v in NULL_VARIANTS
            for cond in CONDS
        }
        null_roi = {v: np.zeros((grp.size, npair)) for v in NULL_VARIANTS}
        for k, s in enumerate(shifts):
            zr = np.roll(z["raw"], int(s), axis=0)
            for v in NULL_VARIANTS:
                m = half_maps(ind, counts.ravel().astype(float), variant_of(zr, zr, v))
                for c, cond in enumerate(CONDS):
                    g = pair_products(m[:, c], kept[cond])
                    for gi in range(len(GROUPS)):
                        null[(v, cond)][k, gi] = g[(grp == gi) & active].sum(axis=0)
                    if cond == "all":
                        null_roi[v] += g
        for (v, cond), a in null.items():
            res[f"null_{v}_{cond}"] = a
        for v in NULL_VARIANTS:
            a = null_roi[v] / N_SHIFT
            a[~active] = np.nan
            res[f"nullroi_{v}_all"] = a.astype(np.float32)
        np.savez(OUT / f"{exp_id}__{name}.npz", **res)
    msg = f"{exp_id} frames {nT} rois {grp.size} squares kept {int(kept['all'].sum())}/{int(kept['light'].sum())} {time.time() - t0:.0f}s"
    print(msg, flush=True)
    return msg


def main() -> None:
    n_workers = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    wanted = tuple(sys.argv[2:]) or SIGNALS
    exps = pd.read_csv(ROOT / "metadata" / "imaging" / "experiments.csv")
    exps = exps[exps.exclude != 1].reset_index(drop=True)
    jobs = [(e.exp_id, e.fibre, i, wanted) for i, e in exps.iterrows()]
    if n_workers > 1:
        with Pool(n_workers) as pool:
            list(pool.imap_unordered(run_recording, jobs))
    else:
        for j in jobs:
            run_recording(j)


if __name__ == "__main__":
    main()
