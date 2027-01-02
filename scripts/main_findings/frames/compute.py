"""Reference frame of direction tuning in the rose maze: room, maze or body.

Local, read-only. Inputs: sync.h5 of every recording that is not excluded, the deconvolved
traces where they exist, camera-rate kinematics (for the junction passes). Outputs, under
``results/main-findings/frames``: ``scores.csv`` (one row per ROI, signal and condition),
``harmonics.csv`` (head-direction harmonics per ROI and signal), ``arms.csv`` (activity in the
eight dead-end arms of the corner modules), ``behaviour.csv`` and ``cross.csv`` (per
recording), and ``null/{exp_id}.npz`` (scores of every time shift). ``summarise.py`` reads them;
``signed.py`` gives the direction of the preferences.

Frames of the analysis
----------------------
Only frames that are not bad, with the mouse moving (movement state on the spot or travelling),
the head in a maze square and the head facing along a corridor through that square. Each frame
has three labels:

* room: the compass quadrant the head faces (east, south, west, north; 90 degrees wide);
* maze: whether that facing direction leads towards the centre of the maze or away from it
  along the path (``root_out`` of ``hm2p.analysis.conjunctive_frame.state_labels``; the centre
  is the graph centroid, the central T-junction);
* body: the head turn being made, from angular head velocity (left or right; threshold
  ``TURN_DEG_S``). Frames without a turn have no body label. ``turn3`` is the same with "no
  turn" as a third label; it also scores for an ROI that is more active during any turn than
  without one, which is not a direction.

Score
-----
The target is the same for every frame: the mean activity of an ROI in each bin (square, facing
quadrant, turn) minus the ROI's mean over the bins of that square, weighted by the frames in a
bin. For a held-out square, each frame predicts the target from the ROI's tuning to that frame's
label in the squares at least ``MIN_DIST`` moves away (closer squares share calcium transients
with the held-out square): the frame-weighted mean deviation per label. The score is the
frame-weighted correlation between prediction and target over all bins of all squares. It is a
leave-one-location-out score in the sense of ``conjunctive_frame.lolo_score``, extended from two
labels to several and from a sign to a value; its expectation is zero for an ROI without tuning.

Reference frames without meaning: the maze labels with towards and away exchanged in a random
half of the squares (``N_SCRAMBLE`` patterns). They keep everything of the maze frame except the
agreement of the polarity between squares.

A second body frame uses the route: frames inside a pass through a T-junction (not paused, not
filled in, ``WIN_S`` either side), labelled by the turn of the path (``route``: left or right;
``route3``: left, right or straight; ``hm2p.maze.junctions``), predicted for a held-out junction
from the other junctions.

The same comparison with the tested functions of ``conjunctive_frame`` as they are (preference
between the two opposite directions of a corridor, sign prediction from the other locations
without a minimum distance) is stored in the ``lib_*`` columns, once with the direction of
travel and once with the facing direction: ``allo`` is the room frame, ``root`` the maze frame.

Null: the activity is shifted circularly against the behaviour by at least ``MIN_SHIFT_S``
within the frames that are not bad (``N_SHIFT`` shifts).

Cross-talk from the behaviour alone: the same scores for the behavioural indicators themselves
(1 in the frames facing east, and so on for every label of every frame). They show what a signal
that follows one frame exactly scores in the other two, given where the mouse looked and turned.

Two-direction tuning
--------------------
Amplitudes of the first four Fourier components of the head-direction tuning curve (10 degree
bins, moving frames), against the same time shifts. Because corridors are axis-aligned, an ROI
with place tuning and no direction tuning has a tuning curve with two or four peaks; the curve
predicted from the place map and the head directions sampled in each square is therefore
subtracted and the amplitudes of the remainder are reported as well.

Two-direction head-direction cells: Jacob P-Y, Casali G, Spieser L, Page H, Overington D,
Jeffery K. 2017. "An independent, landmark-dominated head-direction signal in dysgranular
retrosplenial cortex." Nature Neuroscience 20:173-175. doi:10.1038/nn.4465
Tuning curve predicted from place and sampling: Muller RU, Bostock E, Taube JS, Kubie JL. 1994.
"On the directional firing properties of hippocampal place cells." Journal of Neuroscience
14:7235-7251. doi:10.1523/JNEUROSCI.14-12-07235.1994
"""

from __future__ import annotations

import csv
import os
import sys
import time
import warnings
from multiprocessing import Pool
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy import sparse

from hm2p.analysis import conjunctive_frame as cf
from hm2p.maze.junctions import junction_arms
from hm2p.maze.route_measures import analyse_session
from hm2p.maze.topology import build_rose_maze

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from roi_groups import read_groups  # noqa: E402
from signals import load_signals  # noqa: E402

ROOT = os.environ.get("HM2P_ROOT", str(Path(__file__).resolve().parents[3]))
# HM2P_FRAMES_TAG writes a variant to a subfolder; used for the check with another MIN_DIST
OUT = Path(ROOT) / "results" / "main-findings" / "frames" / os.environ.get("HM2P_FRAMES_TAG", "")
KIN_KEYS = (
    "frame_times",
    "x_head_mm",
    "y_head_mm",
    "x_body_mm",
    "y_body_mm",
    "x_maze",
    "y_maze",
    "light_on",
    "bad_behav",
    "move_state",
    "hd_deg",
)
TURN_DEG_S = 45.0
# squares closer than this to the held-out square are not used to predict it
MIN_DIST = int(os.environ.get("HM2P_FRAMES_MIN_DIST", "3"))
MIN_BIN = 5  # frames a bin needs
MIN_LOC = 40  # frames a square needs, in at least two bins
N_SHIFT = int(os.environ.get("HM2P_FRAMES_N_SHIFT", "100"))
MIN_SHIFT_S = 30.0
N_SCRAMBLE = 20
WIN_S = 0.3
N_HD = 36
CONDS = ("all", "light", "dark", "half0", "half1", "travel")
NULL_CONDS = ("all", "light", "dark", "half0", "half1")
NAMED = ("room", "maze", "body", "turn3")
KEYS = (*NAMED, "route", "route3")
NB = 12  # bins per square: facing quadrant x turn
TURNS = ("left", "right", "straight")
SEED = 20261230

MAZE = build_rose_maze()
LABELS = cf.state_labels(MAZE)
NL = MAZE.n_cells
TRAIN = MAZE.dist >= MIN_DIST
JUNCTIONS = [MAZE.cell_to_idx[c] for c in sorted(junction_arms(MAZE))]
# the eight dead-end arms of the corner modules: (square, west or east arm, top or bottom, left or right)
ARMS = [
    ((0, 0), -1, -1, -1),
    ((2, 0), 1, -1, -1),
    ((4, 0), -1, -1, 1),
    ((6, 0), 1, -1, 1),
    ((0, 4), -1, 1, -1),
    ((2, 4), 1, 1, -1),
    ((4, 4), -1, 1, 1),
    ((6, 4), 1, 1, 1),
]


def facing_quadrant(hd_deg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Facing angle in maze coordinates and its quadrant (0 east, 1 south, 2 west, 3 north).

    ``hd_deg`` of the synchronised files is 0 when the head points to -x and 90 when it points
    to +y of the maze coordinates (y down the image), so the facing vector is
    (-cos hd, sin hd). ``hd_map_R`` of behaviour.csv checks this against the neck-to-nose
    vector of every recording.
    """
    r = np.radians(hd_deg)
    ang = np.degrees(np.arctan2(np.sin(r), -np.cos(r)))
    q = np.full(hd_deg.shape, -1, dtype=np.int64)
    ok = np.isfinite(ang)
    q[ok] = np.round(ang[ok] / 90.0).astype(np.int64) % 4
    return ang, q


def squares(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Index into ``MAZE.cell_list`` of the square holding each position (-1 outside)."""
    out = np.full(x.shape, -1, dtype=np.int64)
    ok = np.isfinite(x) & np.isfinite(y)
    cx, cy = np.floor(x[ok]).astype(int), np.floor(y[ok]).astype(int)
    out[ok] = [MAZE.cell_to_idx.get(c, -1) for c in zip(cx.tolist(), cy.tolist(), strict=True)]
    return out


def frame_categories(rng: np.random.Generator) -> dict[str, np.ndarray]:
    """Label of every bin (square, facing quadrant x turn) under each frame; -1 = no label."""
    q = np.repeat(np.arange(4), 3)
    turn = np.tile(np.arange(3), 4)
    maze = LABELS.root_out[:, q]  # (squares, 12): 0 towards the centre, 1 away, -1 across
    lr = np.array([0, -1, 1])[turn]  # left 0, right 1, no turn unlabelled
    cats = {
        "room": np.where(maze >= 0, q[None, :], -1),
        "maze": maze.copy(),
        "body": np.where(maze >= 0, lr[None, :], -1),
        "turn3": np.where(maze >= 0, turn[None, :], -1),
    }
    for k in range(N_SCRAMBLE):
        flip = rng.integers(0, 2, NL)
        while flip.min() == flip.max():
            flip = rng.integers(0, 2, NL)
        cats[f"scr{k:02d}"] = np.where(maze >= 0, maze ^ flip[:, None], -1)
    return cats


def usable(n: np.ndarray) -> np.ndarray:
    """Frames per bin with the bins and squares that have too few frames set to zero."""
    w = np.where(n >= MIN_BIN, n, 0.0)
    ok = (w.sum(axis=1) >= MIN_LOC) & ((w > 0).sum(axis=1) >= 2)
    return w * ok[:, None]


def lolo_scores(
    sums: np.ndarray, n: np.ndarray, cats: dict[str, np.ndarray], train: np.ndarray
) -> tuple[dict[str, np.ndarray], dict[str, int]]:
    """Leave-one-location-out score of every frame in ``cats`` for every ROI.

    Parameters
    ----------
    sums : (rois, squares, bins) summed activity per bin.
    n : (squares, bins) frames per bin.
    cats : per frame, (squares, bins) label of each bin (-1 none).
    train : (squares, squares) bool, row = held-out square, True where a square may predict it.

    Returns
    -------
    Scores per frame, (rois,), NaN where nothing could be predicted; bins scored per frame.
    """
    w0 = usable(n)
    with np.errstate(invalid="ignore", divide="ignore"):
        rate = np.where(w0 > 0, sums / n, 0.0)
    out, nbins = {}, {}
    for name, cat in cats.items():
        w = w0 * (cat >= 0)
        k = int(cat.max()) + 1
        wl = w.sum(axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            mu = np.where(wl > 0, (rate * w).sum(axis=2) / wl, 0.0)
        d = np.where(w > 0, rate - mu[:, :, None], 0.0)
        hot = (cat[:, :, None] == np.arange(k)) * w[:, :, None]  # (squares, bins, labels)
        num = np.einsum("lm,cmk->clk", train.astype(float), np.einsum("clb,lbk->clk", d, hot))
        den = train.astype(float) @ hot.sum(axis=1)  # (squares, labels)
        with np.errstate(invalid="ignore", divide="ignore"):
            tune = num / den
        idx = np.clip(cat, 0, k - 1)
        pred = np.take_along_axis(tune, np.broadcast_to(idx, d.shape), axis=2)
        v = (w > 0) & (np.take_along_axis(den, idx, axis=1) > 0)
        v &= v.sum(axis=1, keepdims=True) >= 2
        wv = w * v
        tot = wv.sum(axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            pm = np.where(tot > 0, (np.where(v, pred, 0.0) * wv).sum(axis=2) / tot, 0.0)
            dm = np.where(tot > 0, (d * wv).sum(axis=2) / tot, 0.0)
        p = np.where(v, pred - pm[:, :, None], 0.0)
        dd = np.where(v, d - dm[:, :, None], 0.0)
        sxy = (wv * p * dd).sum(axis=(1, 2))
        sxx = (wv * p * p).sum(axis=(1, 2))
        syy = (wv * dd * dd).sum(axis=(1, 2))
        with np.errstate(invalid="ignore", divide="ignore"):
            out[name] = np.where((sxx > 0) & (syy > 0), sxy / np.sqrt(sxx * syy), np.nan)
        nbins[name] = int(v.sum())
    return out, nbins


def harmonics(curve: np.ndarray) -> np.ndarray:
    """(rois, 4) amplitudes of Fourier components 1 to 4 of tuning curves (rois, bins)."""
    f = np.fft.rfft(curve, axis=1) / curve.shape[1]
    return 2.0 * np.abs(f[:, 1:5])


def hd_curves(
    s_hd: np.ndarray, s_pl: np.ndarray, n_lh: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Head-direction tuning curve and the curve left after the place prediction is removed.

    ``s_hd`` (rois, hd bins) and ``s_pl`` (rois, squares) are summed activity, ``n_lh``
    (squares, hd bins) frames. Head-direction bins without frames take the ROI's mean.
    """
    n_h, n_l = n_lh.sum(axis=0), n_lh.sum(axis=1)
    mean = s_hd.sum(axis=1, keepdims=True) / n_h.sum()
    with np.errstate(invalid="ignore", divide="ignore"):
        obs = np.where(n_h > 0, s_hd / n_h, mean)
        place = np.where(n_l > 0, s_pl / n_l, 0.0)
        pred = np.where(n_h > 0, (place @ n_lh) / n_h, mean)
    return obs, obs - pred


def summarise_null(obs: np.ndarray, null: np.ndarray) -> tuple[np.ndarray, ...]:
    """Mean and SD of the shifted values and the one-sided p of the observed value."""
    with np.errstate(invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        m, sd = np.nanmean(null, axis=0), np.nanstd(null, axis=0)
        p = (1 + np.nansum(null >= obs[None], axis=0)) / (1 + np.isfinite(null).sum(axis=0))
    return m, sd, np.where(np.isfinite(obs), p, np.nan)


def run(row: dict) -> dict:
    """Everything for one recording."""
    t0 = time.time()
    e = row["exp_id"]
    animal = e.split("_")[-1]
    ses = f"ses-{e[:8]}T{e[9:11]}{e[12:14]}{e[15:17]}"
    rng = np.random.default_rng(SEED)
    cats = frame_categories(rng)
    with h5py.File(f"{ROOT}/results/rerun-2026-12-26/kin-flat/{e}.kinematics.h5") as f:
        kin = {k: f[k][:] for k in KIN_KEYS}
    passes = analyse_session(kin).passes
    with h5py.File(f"{ROOT}/results/main-findings/sync/sub-{animal}/{ses}/sync.h5") as f:
        fps = float(f.attrs["fps_imaging"])
        ft = f["frame_times"][:].astype(float)
        bad = f["bad_frames"][:].astype(bool)
        state = f["move_state"][:]
        light = f["light_on"][:].astype(bool)
        hd = f["hd_deg"][:].astype(float)
        ahv = f["ahv_deg_s"][:].astype(float)
        speed = f["speed_head_smooth_cm_s"][:].astype(float)
        hx = f["bp_head_midpoint_x_maze"][:].astype(float)
        hy = f["bp_head_midpoint_y_maze"][:].astype(float)
        nose = np.stack([f["bp_nose_tip_x_maze"][:], f["bp_nose_tip_y_maze"][:]]).astype(float)
        neck = np.stack([f["bp_neck_x_maze"][:], f["bp_neck_y_maze"][:]]).astype(float)
        types, keep = f["roi_types"][:], f["roi_keep"][:].astype(bool)
        same_cell = read_groups(f) == "same_cell"
        sig = load_signals(f, ROOT, e)
        onset = np.zeros(sig["spikes"].shape)
        of = np.floor(f["transients/onset_frame"][:]).astype(int)
        ok = (of >= 0) & (of < ft.size)
        np.add.at(onset, (f["transients/roi"][:][ok], of[ok]), 1.0)
    sig["onsets"] = onset
    n_roi, n_all = sig["spikes"].shape
    kind = np.where(
        types == 2, "control", np.where(~keep, "dropped", np.where(types == 0, "soma", "dendrite"))
    )
    kind[same_cell] = "dropped"  # one ROI per cell (roi_groups.py)

    # ---- labels of every frame
    ang, quad = facing_quadrant(hd)
    sq = squares(hx, hy)
    moving = ~bad & np.isin(state, (1, 2))
    turn = np.where(ahv > TURN_DEG_S, 0, np.where(ahv < -TURN_DEG_S, 2, 1))
    mz = np.full(n_all, -1, dtype=np.int64)
    okf = moving & (sq >= 0) & (quad >= 0) & np.isfinite(ahv)
    mz[okf] = LABELS.root_out[sq[okf], quad[okf]]
    target = okf & (mz >= 0)
    main_bin = np.where(target, sq * NB + quad * 3 + turn, -1)
    par = cf.epoch_parity(light)
    masks = {
        "all": np.ones(n_all, dtype=bool),
        "light": light,
        "dark": ~light,
        "half0": par == 0,
        "half1": par == 1,
        "travel": state == 2,
    }
    # route turn: frames inside a pass through a junction
    route_bin = np.full(n_all, -1, dtype=np.int64)
    use = passes[
        ~passes["filled"].astype(bool)
        & ~passes["paused"].astype(bool)
        & passes["choice"].isin(TURNS)
    ]
    for j, c, a, b in zip(use["junction"], use["choice"], use["t_in"], use["t_out"], strict=True):
        i0, i1 = np.searchsorted(ft, [a - WIN_S, b + WIN_S])
        route_bin[i0:i1] = JUNCTIONS.index(int(j)) * 3 + TURNS.index(c)
    route_bin[~moving] = -1
    hd_bin = np.full(n_all, -1, dtype=np.int64)
    okh = moving & (sq >= 0) & (quad >= 0)
    hd_bin[okh] = np.floor(ang[okh] / 10.0).astype(np.int64) % N_HD
    pl_bin = np.where(hd_bin >= 0, sq, -1)

    # ---- labels for the functions of conjunctive_frame: (square, axis) and positive direction
    td = cf.travel_direction(hx, hy, sq, MAZE, fps)
    face = np.where((quad >= 0) & (sq >= 0), quad, -1)
    face[face >= 0] = np.where(LABELS.allowed[sq[face >= 0], face[face >= 0]], face[face >= 0], -1)
    lib_signs = {k: v for k, v in cf.frame_signs(MAZE).items() if k in ("allo", "root")}
    lib_labels = {
        "travel": cf.axis_locations(sq, td, moving),
        "facing": cf.axis_locations(sq, face, moving),
    }

    # ---- one sparse matrix from good frames to every bin of every condition
    good = np.flatnonzero(~bad)
    n_good = good.size
    blocks, col0 = {}, 0
    rows_i, cols_i = [], []

    def add(name: str, bins: np.ndarray, size: int, mask: np.ndarray) -> None:
        nonlocal col0
        b = np.where(mask, bins, -1)[good]
        r = np.flatnonzero(b >= 0)
        rows_i.append(r)
        cols_i.append(col0 + b[r])
        blocks[name] = (col0, size)
        col0 += size

    for c, m in masks.items():
        add(f"main/{c}", main_bin, NL * NB, m)
        add(f"route/{c}", route_bin, len(JUNCTIONS) * 3, m)
    add("hd", hd_bin, N_HD, masks["all"])
    add("place", pl_bin, NL, masks["all"])
    r_i, c_i = np.concatenate(rows_i), np.concatenate(cols_i)
    mat = sparse.csr_matrix(
        (np.ones(r_i.size, dtype=np.float32), (r_i, c_i)), shape=(n_good, col0)
    )
    counts = np.asarray(mat.sum(axis=0)).ravel()
    n_lh = np.zeros((NL, N_HD))
    okh = (hd_bin >= 0) & ~bad
    np.add.at(n_lh, (sq[okh], hd_bin[okh]), 1.0)

    def block(v: np.ndarray, name: str) -> np.ndarray:
        a, size = blocks[name]
        return v[..., a : a + size]

    route_train = (MAZE.dist >= MIN_DIST)[np.ix_(JUNCTIONS, JUNCTIONS)]
    route_cat = {
        "route": np.tile(np.array([0, 1, -1]), (len(JUNCTIONS), 1)),
        "route3": np.tile(np.arange(3), (len(JUNCTIONS), 1)),
    }
    named = {k: cats[k] for k in NAMED}

    def all_scores(tot: np.ndarray, conds: tuple[str, ...], scramble: bool = True) -> dict:
        res = {}
        for c in conds:
            s, nb = lolo_scores(
                block(tot, f"main/{c}").reshape(-1, NL, NB),
                block(counts, f"main/{c}").reshape(NL, NB),
                cats if scramble else named,
                TRAIN,
            )
            r, nr = lolo_scores(
                block(tot, f"route/{c}").reshape(-1, len(JUNCTIONS), 3),
                block(counts, f"route/{c}").reshape(len(JUNCTIONS), 3),
                route_cat,
                route_train,
            )
            res[c] = {k: s[k] for k in NAMED}
            res[c].update(route=r["route"], route3=r["route3"])
            res[c].update(n_bins=nb["room"], n_bins_body=nb["body"], n_bins_route=nr["route"])
            if scramble:
                scr = np.stack([s[f"scr{k:02d}"] for k in range(N_SCRAMBLE)])
                with np.errstate(invalid="ignore"), warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    res[c].update(scr_mean=np.nanmean(scr, axis=0), scr_sd=np.nanstd(scr, axis=0))
        return res

    # speed and movement state removed: mean of each stratum subtracted (observed data only)
    spd_t = np.full(n_all, -1, dtype=np.int64)
    for st in (1, 2):
        spd_t = np.where(state == st, cf.tertiles(speed, ~bad & (state == st)), spd_t)
    strata = np.where(moving & (spd_t >= 0), (state.astype(np.int64) - 1) * 3 + spd_t, -1)[good]

    shifts = rng.integers(int(MIN_SHIFT_S * fps), n_good - int(MIN_SHIFT_S * fps), size=N_SHIFT)
    base = np.arange(n_good)
    score_rows, harm_rows, arm_rows, nulls = [], [], [], {}
    n_onsets = block(np.asarray(mat.T @ onset[:, good].T).T, "hd").sum(axis=1)
    for name, full in sig.items():
        if full.shape != (n_roi, n_all):
            raise ValueError(f"{e}: signal {name} has shape {full.shape}")
        s = np.ascontiguousarray(
            np.nan_to_num(full[:, good]).T.astype(np.float32)
        )  # (frames, rois)
        tot = np.asarray(mat.T @ s).T.astype(float)  # (rois, columns)
        obs = all_scores(tot, CONDS)
        lib = {}
        for tag, (loc, lab) in lib_labels.items():
            fs = cf.frame_scores(full, loc, lab, lib_signs, 0, rng)
            for fr in ("allo", "root"):
                lib[f"lib_{fr}_{tag}"] = fs.loc[fs["frame"] == fr, "score"].to_numpy()
            lib[f"lib_n_loc_{tag}"] = int(fs["n_loc"].iloc[0])
        resid = cf.residualise(s.T.astype(float), strata)
        obs["resid"] = all_scores(np.asarray(mat.T @ resid.T).T, ("all",))["all"]
        c_obs, c_res = hd_curves(block(tot, "hd"), block(tot, "place"), n_lh)
        h_obs, h_res = harmonics(c_obs), harmonics(c_res)
        keys = KEYS
        null = {c: {k: np.full((N_SHIFT, n_roi), np.nan) for k in keys} for c in NULL_CONDS}
        hn = np.zeros((N_SHIFT, n_roi, 4))
        hrn = np.zeros((N_SHIFT, n_roi, 4))
        for i, sh in enumerate(shifts):
            tn = np.asarray(mat[(base + sh) % n_good].T @ s).T.astype(float)
            sc = all_scores(tn, NULL_CONDS, scramble=False)
            for c in NULL_CONDS:
                for k in keys:
                    null[c][k][i] = sc[c][k]
            a, b = hd_curves(block(tn, "hd"), block(tn, "place"), n_lh)
            hn[i], hrn[i] = harmonics(a), harmonics(b)
        for c, res in obs.items():
            d = {
                "exp_id": e,
                "animal": animal,
                "roi": np.arange(n_roi),
                "kind": kind,
                "signal": name,
                "cond": c,
                "n_bins": res["n_bins"],
                "n_bins_body": res["n_bins_body"],
                "n_bins_route": res["n_bins_route"],
            }
            for k in (*keys, "scr_mean", "scr_sd"):
                d[k] = res[k]
            if c == "all":
                for k, v in lib.items():
                    d[k] = v
            for k in keys:
                if c in NULL_CONDS:
                    d[f"{k}_null"], d[f"{k}_null_sd"], d[f"{k}_p"] = summarise_null(
                        res[k], null[c][k]
                    )
            score_rows.append(pd.DataFrame(d))
        for c in NULL_CONDS:
            for k in keys:
                nulls[f"{name}/{c}/{k}"] = null[c][k].astype(np.float32)
        d = {"exp_id": e, "animal": animal, "roi": np.arange(n_roi), "kind": kind, "signal": name}
        d["mean"] = block(tot, "hd").sum(axis=1) / max(block(counts, "hd").sum(), 1)
        d["n_onsets_moving"] = n_onsets
        for j in range(4):
            for tag, o, nl in (("a", h_obs, hn), ("r", h_res, hrn)):
                m, sd, p = summarise_null(o[:, j], nl[:, :, j])
                d[f"{tag}{j + 1}"], d[f"{tag}{j + 1}_null"] = o[:, j], m
                d[f"{tag}{j + 1}_null_sd"], d[f"{tag}{j + 1}_p"] = sd, p
        harm_rows.append(pd.DataFrame(d))
        # dead-end arms of the corner modules: activity while facing the end wall
        mt, mc = block(tot, "main/all").reshape(-1, NL, NB), block(counts, "main/all")
        mc = mc.reshape(NL, NB)
        arm_sum, arm_n = np.zeros((n_roi, 8)), np.zeros(8)
        for a_i, (c, side, _tb, _lr) in enumerate(ARMS):
            l, q = MAZE.cell_to_idx[c], (0 if side > 0 else 2)
            arm_sum[:, a_i] = mt[:, l, q * 3 : q * 3 + 3].sum(axis=1)
            arm_n[a_i] = mc[l, q * 3 : q * 3 + 3].sum()
        d = {"exp_id": e, "animal": animal, "roi": np.arange(n_roi), "kind": kind, "signal": name}
        d["min_frames"] = arm_n.min()
        with np.errstate(invalid="ignore", divide="ignore"):
            for a_i in range(8):
                d[f"arm{a_i}"] = arm_sum[:, a_i] / arm_n[a_i]
        arm_rows.append(pd.DataFrame(d))

    # ---- behaviour of the recording, and the cross-talk of the frames from the behaviour alone
    tg = target[good]
    ind = {}
    for q, nm in enumerate("ESWN"):
        ind[f"room/{nm}"] = (quad[good] == q) & tg
    ind["maze/in"], ind["maze/out"] = (mz[good] == 0) & tg, (mz[good] == 1) & tg
    for t, nm in enumerate(("left", "none", "right")):
        ind[f"body/{nm}"] = (turn[good] == t) & tg
    b = np.stack(list(ind.values())).astype(np.float32).T
    ind_full = {}
    for k, v_ in ind.items():
        a_ = np.zeros(n_all)
        a_[good] = v_
        ind_full[k] = a_
    ct = all_scores(np.asarray(mat.T @ b).T.astype(float), ("all", "light", "dark"))
    for c in ct:
        for tag, (loc, lab) in lib_labels.items():
            m_c = masks[c]
            fs = cf.frame_scores(
                np.stack([v_ for v_ in ind_full.values()]).astype(float),
                np.where(m_c, loc, -1),
                np.where(m_c, lab, -1),
                lib_signs,
                0,
                rng,
            )
            for fr in ("allo", "root"):
                ct[c][f"lib_{fr}_{tag}"] = fs.loc[fs["frame"] == fr, "score"].to_numpy()
    cross = pd.DataFrame(
        [
            {
                "exp_id": e,
                "animal": animal,
                "cond": c,
                "indicator": k,
                **{
                    f: float(ct[c][f][i])
                    for f in (
                        *KEYS,
                        "scr_mean",
                        "lib_allo_travel",
                        "lib_root_travel",
                        "lib_allo_facing",
                        "lib_root_facing",
                    )
                },
            }
            for c in ct
            for i, k in enumerate(ind)
        ]
    )
    fx, fy = -np.cos(np.radians(hd)), np.sin(np.radians(hd))
    bx, by = nose - neck
    okb = ~bad & np.isfinite(bx) & np.isfinite(hd) & (np.hypot(bx, by) > 0.05)
    z = np.mean(np.exp(1j * np.arctan2(fx * by - fy * bx, fx * bx + fy * by)[okb]))
    dh = np.gradient(hd) * fps
    oka = ~bad & np.isfinite(dh) & np.isfinite(ahv)
    tq, tm, tt = quad[target], mz[target], turn[target]

    def cramers_v(a: np.ndarray, b_: np.ndarray) -> float:
        tab = np.zeros((int(a.max()) + 1, int(b_.max()) + 1))
        np.add.at(tab, (a, b_), 1.0)
        tab = tab[tab.sum(axis=1) > 0][:, tab.sum(axis=0) > 0]
        ex = tab.sum(axis=1, keepdims=True) * tab.sum(axis=0, keepdims=True) / tab.sum()
        chi = ((tab - ex) ** 2 / ex).sum()
        return float(np.sqrt(chi / tab.sum() / max(min(tab.shape) - 1, 1)))

    usable_n = usable(block(counts, "main/all").reshape(NL, NB))
    beh = {
        "exp_id": e,
        "animal": animal,
        "fps": fps,
        "n_good": n_good,
        "n_moving": int(moving.sum()),
        "n_target": int(target.sum()),
        "n_target_light": int((target & light).sum()),
        "n_target_dark": int((target & ~light).sum()),
        "n_squares": int((usable_n.sum(axis=1) > 0).sum()),
        "n_bins": int((usable_n > 0).sum()),
        "n_squares_two_facings": int(
            ((usable_n.reshape(NL, 4, 3).sum(axis=2) > 0).sum(axis=1) >= 2).sum()
        ),
        "n_route_frames": int((route_bin >= 0).sum()),
        "n_passes": int(len(use)),
        "share_away": float((tm == 1).mean()),
        "share_left_of_turns": float((tt == 0).sum() / max(((tt == 0) | (tt == 2)).sum(), 1)),
        "share_turning": float((tt != 1).mean()),
        "speed_towards": float(np.nanmedian(speed[target & (mz == 0)])),
        "speed_away": float(np.nanmedian(speed[target & (mz == 1)])),
        "speed_left": float(np.nanmedian(speed[target & (turn == 0)])),
        "speed_right": float(np.nanmedian(speed[target & (turn == 2)])),
        "v_room_maze": cramers_v(tq, tm),
        "v_room_body": cramers_v(tq, tt),
        "v_maze_body": cramers_v(tm, tt),
        "hd_map_R": float(np.abs(z)),
        "hd_map_offset_deg": float(np.degrees(np.angle(z))),
        "ahv_dhd_spearman": float(pd.Series(dh[oka]).corr(pd.Series(ahv[oka]), method="spearman")),
        "signals": " ".join(sig),
        "n_soma": int((kind == "soma").sum()),
        "n_dendrite": int((kind == "dendrite").sum()),
        "n_control": int((kind == "control").sum()),
    }
    print(
        e, f"{time.time() - t0:.0f}s", "rois", n_roi, "target frames", beh["n_target"], flush=True
    )
    return {
        "exp_id": e,
        "scores": pd.concat(score_rows, ignore_index=True),
        "harmonics": pd.concat(harm_rows, ignore_index=True),
        "arms": pd.concat(arm_rows, ignore_index=True),
        "cross": cross,
        "behaviour": beh,
        "nulls": nulls,
        "kind": kind,
    }


def main() -> None:
    sheet = sorted(
        (
            r
            for r in csv.DictReader(open(f"{ROOT}/metadata/imaging/experiments.csv", newline=""))
            if r["exclude"] != "1"
        ),
        key=lambda r: r["exp_id"],
    )
    if len(sys.argv) > 1:
        sheet = [r for r in sheet if r["exp_id"] in sys.argv[1:]]
    (OUT / "null").mkdir(parents=True, exist_ok=True)
    with Pool(2) as pool:
        res = pool.map(run, sheet, chunksize=1)
    tag = "" if len(sys.argv) == 1 else "-test"
    for k in ("scores", "harmonics", "arms", "cross"):
        pd.concat([r[k] for r in res], ignore_index=True).to_csv(
            OUT / f"{k}{tag}.csv", index=False
        )
    pd.DataFrame([r["behaviour"] for r in res]).to_csv(OUT / f"behaviour{tag}.csv", index=False)
    for r in res:
        np.savez_compressed(OUT / "null" / f"{r['exp_id']}.npz", kind=r["kind"], **r["nulls"])
    print("written", len(res), "recordings")


if __name__ == "__main__":
    main()
