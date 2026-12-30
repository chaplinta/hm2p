"""Is the left-or-right turn preference of an ROI explained by movement of the image?

Two forms of the preference are tested: activity in dead ends reached by a left turn minus that in
dead ends reached by a right turn (summarise.py of this folder), and activity during head turns to
the left minus to the right (angular head velocity beyond TURN_DEG_S while moving, as in
frames/compute.py). Both are split-half measures: halves are alternating blocks of two light
cycles, in two phases.

Movement of the image is taken from the registration of Suite2p (ops.npy of the run whose raw
traces are those of sync.h5): the rigid shift of each frame in x and y, the correlation of the
frame with the reference image, and the shifts of the 88 patches of the non-rigid step. Depth
is not measured in these recordings; a change of focus enters only through the correlation with
the reference image.

1. Does the image sit elsewhere during left and right turns? Difference of the mean shift and of
   the correlation between the two kinds of frame, in units of their standard deviation over the
   recording, against the same difference with the turn labels shifted in time.
2. Does the preference survive removing movement? Each trace is regressed on the rigid shifts,
   their squares and product, the correlation with the reference and the first N_PC principal
   components of the non-rigid shifts, at lags of -1, 0 and 1 frame. The preference and its
   repeatability across ROIs within a recording (rank correlation between halves) are computed
   before and after. Over ROIs, the same repeatability is the mean product of the two halves'
   ranks (standardised within recording), with the bootstrap of cell_level.py.
3. Signs of an optical origin: rank correlation of the preference with the position of the ROI
   in the image; similarity of the preference of a cell body to that of its N_NEAR nearest ROIs,
   against positions shuffled; similarity to the preference of its own raw neuropil trace,
   against the neuropil of another cell; and the time course of dF/F0 around head turns, signed
   by the preference in the other half, beside that of the image shifts. A change of brightness
   caused by movement follows the turn without delay; a calcium transient lags and outlasts it.

Rejected ROIs are split in three, because those with cell-like calcium events are probably cells
and do not belong in a control: "cell-like" (event signal-to-noise of MIN_SNR or more, decay
within TAU_S, MIN_EVENTS or more events in the recording), "no event" (no calcium event detected
at all, the control proper), and the others.

Outputs in results/main-findings/neighbours: brain-movement-recordings.csv, brain-movement-rois.csv,
brain-movement-timing.csv, and a printed summary. Local.
"""

from __future__ import annotations

import csv
import sys

import h5py
import numpy as np
import pandas as pd
from compute import GAP_S, MAZE, ROOT, block_halves, sync_path
from scipy.stats import rankdata
from summarise import TURN

sys.path.insert(0, str(ROOT / "scripts" / "main_findings"))
from cell_level import cell_test  # noqa: E402
from signals import load_signals  # noqa: E402

from hm2p.maze.discretize import discretize_position_fast  # noqa: E402

S2P = ROOT / "results" / "stage1" / "full-2026-12-18"
OUT = ROOT / "results" / "main-findings" / "neighbours"
USED = ("spikes", "dff", "events")
TURN_DEG_S, SPEED_CM_S = 45.0, 2.5
MIN_FRAMES, MIN_TURN_FRAMES, MIN_ROIS = 15, 50, 8
N_SHIFT, MIN_SHIFT_S, N_PERM = 200, 30.0, 200
N_PC, REG_LAGS, N_NEAR = 5, (-1, 0, 1), 3
LAGS = np.arange(-20, 31)  # frames, about -2 to +3 s
KINDS = {
    "soma": "cell bodies",
    "dendrite": "dendrites",
    "rejected_cell_like": "rejected, cell-like",
    "rejected_other": "rejected, other",
    "rejected_no_event": "rejected, no event",
}
MIN_SNR, TAU_S, MIN_EVENTS = 3.0, (0.2, 4.0), 5  # a rejected ROI with cell-like calcium events
rng = np.random.default_rng(20261231)


def rank_corr(a, b) -> float:
    """Spearman rank correlation over the entries finite in both; NaN if too few or constant."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < MIN_ROIS:
        return np.nan
    ra, rb = rankdata(a[ok]), rankdata(b[ok])
    if np.ptp(ra) == 0 or np.ptp(rb) == 0:
        return np.nan
    return float(np.corrcoef(ra, rb)[0, 1])


def zscore(x, axis=0):
    sd = x.std(axis=axis, keepdims=True)
    return (x - x.mean(axis=axis, keepdims=True)) / np.where(sd > 0, sd, 1.0)


def movement_regressors(ops: dict) -> tuple[np.ndarray, np.ndarray]:
    """(frames x 3) rigid x, y and correlation with the reference; and the full regressor set."""
    x, y, c = (np.asarray(ops[k], float) for k in ("xoff", "yoff", "corrXY"))
    basic = np.column_stack([x, y, c])
    patches = np.column_stack(
        [
            np.asarray(ops["xoff1"], float) - x[:, None],
            np.asarray(ops["yoff1"], float) - y[:, None],
        ]
    )
    patches = patches - patches.mean(0)
    u, s, _ = np.linalg.svd(patches, full_matrices=False)
    pcs = u[:, :N_PC] * s[:N_PC]
    zx, zy = zscore(x), zscore(y)
    terms = np.column_stack([zx, zy, zx**2, zy**2, zx * zy, zscore(c), zscore(pcs)])
    lagged = np.column_stack([np.roll(terms, lag, axis=0) for lag in REG_LAGS])
    return basic, zscore(lagged)


def residualise(x: np.ndarray, z: np.ndarray, good: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Rows of x with the part explained by the regressors removed, and the share explained."""
    design = np.column_stack([np.ones(z.shape[0]), z])
    beta, *_ = np.linalg.lstsq(design[good], x[:, good].T, rcond=None)
    fitted = (design @ beta).T
    resid = x - fitted + x[:, good].mean(1, keepdims=True)
    var = x[:, good].var(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        r2 = 1 - (x[:, good] - fitted[:, good]).var(1) / var
    return resid, np.where(var > 0, r2, np.nan)


def label_difference(basic: np.ndarray, lab: np.ndarray, good: np.ndarray, fps: float) -> dict:
    """Mean shift and correlation in +1 frames minus -1 frames, in SD units, with a time-shift null."""
    z = zscore(basic[good]) if good.sum() > 1 else basic[good]
    full = np.zeros_like(basic)
    full[good] = z

    def diff(labels):
        a, b = labels == 1, labels == -1
        return full[a].mean(0) - full[b].mean(0) if a.sum() and b.sum() else np.full(3, np.nan)

    obs = diff(lab)
    n = lab.size
    lo = int(MIN_SHIFT_S * fps)
    null = np.array([diff(np.roll(lab, s)) for s in rng.integers(lo, n - lo, N_SHIFT)])
    out = {}
    for k, name in enumerate(("x", "y", "corr")):
        out[f"d_{name}"] = float(obs[k])
        out[f"z_{name}"] = float(
            (abs(obs[k]) - np.abs(null[:, k]).mean()) / np.abs(null[:, k]).std()
        )
        out[f"p_{name}"] = float((1 + (np.abs(null[:, k]) >= abs(obs[k])).sum()) / (N_SHIFT + 1))
    out["shift_px"] = float(
        np.hypot(obs[0] * basic[good, 0].std(), obs[1] * basic[good, 1].std())
    )  # size of the difference of position in pixels
    return out


def dead_end_index(x, sq, use, halves) -> np.ndarray:
    """(rois, phases, 2): mean over left-turn dead ends minus right-turn dead ends, per half."""
    n_phase = len(halves)
    counts = np.array(
        [[np.bincount(sq[use & (h == k)], minlength=TURN.size) for k in (0, 1)] for h in halves]
    )
    kept = (counts >= MIN_FRAMES).all(axis=(0, 1)) & (TURN != 0)
    left, right = np.flatnonzero(kept & (TURN == -1)), np.flatnonzero(kept & (TURN == 1))
    out = np.full((x.shape[0], n_phase, 2), np.nan)
    if left.size < 2 or right.size < 2:
        return out
    for p, h in enumerate(halves):
        for k in (0, 1):
            f = use & (h == k)
            means = {s: x[:, f & (sq == s)].mean(1) for s in np.r_[left, right]}
            out[:, p, k] = np.mean([means[s] for s in left], 0) - np.mean(
                [means[s] for s in right], 0
            )
    return out


def head_turn_index(x, lab, halves) -> np.ndarray:
    """(rois, phases, 2): mean during left head turns minus right head turns, per half."""
    out = np.full((x.shape[0], len(halves), 2), np.nan)
    for p, h in enumerate(halves):
        for k in (0, 1):
            a, b = (lab == 1) & (h == k), (lab == -1) & (h == k)
            if min(a.sum(), b.sum()) >= MIN_TURN_FRAMES:
                out[:, p, k] = x[:, a].mean(1) - x[:, b].mean(1)
    return out


def repeatability(idx: np.ndarray) -> float:
    """Rank correlation across ROIs between the two halves, mean over the phases."""
    r = [rank_corr(idx[:, p, 0], idx[:, p, 1]) for p in range(idx.shape[1])]
    return float(np.nanmean(r)) if np.isfinite(r).any() else np.nan


def rank_product(idx: np.ndarray) -> np.ndarray:
    """Per ROI, product of the standardised ranks of the two halves, mean over the phases."""
    out = []
    for p in range(idx.shape[1]):
        a, b = idx[:, p, 0], idx[:, p, 1]
        ok = np.isfinite(a) & np.isfinite(b)
        v = np.full(idx.shape[0], np.nan)
        if ok.sum() >= MIN_ROIS:
            v[ok] = zscore(rankdata(a[ok])) * zscore(rankdata(b[ok]))
        out.append(v)
    return np.nanmean(out, axis=0)


def neighbour_similarity(
    index: np.ndarray, xy: np.ndarray, target: np.ndarray
) -> tuple[float, float]:
    """Rank correlation of the index of target ROIs with the mean of their nearest ROIs; z."""
    ok = np.isfinite(index)
    if (ok & target).sum() < MIN_ROIS or ok.sum() < MIN_ROIS + N_NEAR:
        return np.nan, np.nan
    pos, val, tgt = xy[ok], index[ok], target[ok]
    d = np.linalg.norm(pos[:, None] - pos[None, :], axis=2)
    np.fill_diagonal(d, np.inf)
    near = np.argsort(d, axis=1)[:, :N_NEAR]

    def stat(v):
        return rank_corr(v[tgt], v[near].mean(1)[tgt])

    obs = stat(val)
    null = np.array([stat(rng.permutation(val)) for _ in range(N_PERM)])
    return obs, float((obs - np.nanmean(null)) / np.nanstd(null))


def lagged(sign_series: np.ndarray, z: np.ndarray, frames: np.ndarray) -> np.ndarray:
    """(rows of z, lags): mean over the frames of sign(t) * z(t + lag)."""
    n = z.shape[1]
    t = np.flatnonzero(frames & (sign_series != 0))
    out = np.full((z.shape[0], LAGS.size), np.nan)
    for k, lag in enumerate(LAGS):
        tt = t[(t + lag >= 0) & (t + lag < n)]
        if tt.size:
            out[:, k] = (z[:, tt + lag] * sign_series[tt][None, :]).mean(1)
    return out


def one(rec: dict) -> tuple[dict, pd.DataFrame, pd.DataFrame] | None:
    e = rec["exp_id"]
    q = e.split("_")
    plane = S2P / f"sub-{q[-1]}" / f"ses-{q[0]}T{q[1]}{q[2]}{q[3]}" / "suite2p" / "plane0"
    ops = np.load(plane / "ops.npy", allow_pickle=True).item()
    stat = np.load(plane / "stat.npy", allow_pickle=True)
    with h5py.File(sync_path(e)) as h:
        raw = h["F_raw"][:]
        stored = np.load(plane / "F.npy", mmap_mode="r")
        if stored.shape != raw.shape or not np.allclose(stored[:3, :2000], raw[:3, :2000]):
            print(e, "the stored registration is not that of sync.h5: left out", flush=True)
            return None
        ty, keep = h["roi_types"][:], h["roi_keep"][:].astype(bool)
        snr, tau = h["roi_qc/snr_event"][:], h["roi_qc/decay_tau_s"][:]
        n_events = h["transients_roi/count"][:]
        cell_like = (
            (snr >= MIN_SNR) & (tau >= TAU_S[0]) & (tau <= TAU_S[1]) & (n_events >= MIN_EVENTS)
        )
        rejected = np.where(
            cell_like,
            "rejected_cell_like",
            np.where(n_events == 0, "rejected_no_event", "rejected_other"),
        )
        kind = np.where(
            (ty == 0) & keep,
            "soma",
            np.where((ty == 1) & keep, "dendrite", np.where(ty == 2, rejected, "")),
        )
        rois = np.flatnonzero(kind != "")
        kind = kind[rois]
        t = h["frame_times"][:].astype(float)
        light = h["light_on"][:].astype(bool)
        bad = h["bad_frames"][:].astype(bool)
        state = h["move_state"][:]
        speed = h["speed_cm_s"][:].astype(float)
        ahv = h["ahv_deg_s"][:].astype(float)
        hd = h["hd_deg"][:].astype(float)
        hx, hy = (h[f"bp_head_midpoint_{a}_maze"][:].astype(float) for a in "xy")
        bx, by = h["x_maze"][:].astype(float), h["y_maze"][:].astype(float)
        sig = {k: v for k, v in load_signals(h, ROOT, e, rois).items() if k in USED}
        neuropil = h["Fneu_raw"][:][rois[kind == "soma"]].astype(float)
    fps = 1.0 / np.median(np.diff(t))
    good = ~bad
    xy = np.array([[s["med"][1], s["med"][0]] for s in stat], float)[rois]
    basic, reg = movement_regressors(ops)
    known = np.isfinite(hx) & np.isfinite(hy) & np.isfinite(bx) & np.isfinite(by) & np.isfinite(hd)
    sq_head = discretize_position_fast(hx, hy, MAZE).astype(np.int64)
    sq_body = discretize_position_fast(bx, by, MAZE).astype(np.int64)
    use = good & (state == 2) & known
    use &= MAZE.dist[np.maximum(sq_head, 0), np.maximum(sq_body, 0)] <= 1
    sq = np.maximum(sq_head, 0)
    lab_de = np.where(use & (TURN[sq] == -1), 1, np.where(use & (TURN[sq] == 1), -1, 0))
    moving = good & (speed >= SPEED_CM_S) & np.isfinite(ahv)
    lab_ht = np.where(
        moving & (ahv > TURN_DEG_S), 1, np.where(moving & (ahv < -TURN_DEG_S), -1, 0)
    )
    halves = [block_halves(t, light, p, GAP_S) for p in (0, 1)]
    row = dict(
        exp_id=e,
        animal=q[-1],
        fps=fps,
        shift_sd_x=float(basic[good, 0].std()),
        shift_sd_y=float(basic[good, 1].std()),
    )
    for name, lab in (("dead_end", lab_de), ("head_turn", lab_ht)):
        row.update({f"{name}_{k}": v for k, v in label_difference(basic, lab, good, fps).items()})
        row[f"{name}_frames"] = int((lab != 0).sum())
    table = pd.DataFrame(dict(exp_id=e, animal=q[-1], roi=rois, kind=kind, x=xy[:, 0], y=xy[:, 1]))
    for s, x in sig.items():
        clean, r2 = residualise(x, reg, good)
        table[f"r2_{s}"] = r2
        for variant, data in (("before", x), ("after", clean)):
            for name, idx in (
                ("dead_end", dead_end_index(data, sq, use, halves)),
                ("head_turn", head_turn_index(data, lab_ht, halves)),
            ):
                table[f"{s}_{name}_{variant}"] = np.nanmean(idx, axis=(1, 2))
                prod = np.full(len(rois), np.nan)
                for kd in KINDS:
                    m = kind == kd
                    row[f"rho_{s}_{name}_{variant}_{kd}"] = repeatability(idx[m])
                    prod[m] = rank_product(idx[m])
                table[f"prod_{s}_{name}_{variant}"] = prod
    soma = kind == "soma"
    # ---- signs of an optical origin
    for name in ("dead_end", "head_turn"):
        for s in sig:
            v = table[f"{s}_{name}_before"].to_numpy()
            row[f"pos_x_{s}_{name}"] = rank_corr(v[soma], xy[soma, 0])
            row[f"pos_y_{s}_{name}"] = rank_corr(v[soma], xy[soma, 1])
            row[f"near_{s}_{name}"], row[f"near_z_{s}_{name}"] = neighbour_similarity(v, xy, soma)
    if soma.sum() >= MIN_ROIS:
        zn = zscore(neuropil, axis=1)
        for name, idx in (
            ("dead_end", dead_end_index(zn, sq, use, halves)),
            ("head_turn", head_turn_index(zn, lab_ht, halves)),
        ):
            own = np.nanmean(idx, axis=(1, 2))
            for s in sig:
                v = table.loc[soma, f"{s}_{name}_before"].to_numpy()
                obs = rank_corr(v, own)
                null = np.array([rank_corr(v, rng.permutation(own)) for _ in range(N_PERM)])
                row[f"npil_{s}_{name}"] = obs
                row[f"npil_z_{s}_{name}"] = float((obs - np.nanmean(null)) / np.nanstd(null))
    # ---- time course around head turns: dF/F0 signed by the preference in the other half
    timing = []
    if "dff" in sig:
        z = zscore(np.where(good[None, :], sig["dff"], 0.0), axis=1)
        zb = zscore(np.where(good[:, None], basic, 0.0)).T
        h0 = halves[0]
        pref = head_turn_index(sig["dff"], lab_ht, [h0])[:, 0, :]  # (rois, half)
        pref_b = head_turn_index(basic.T, lab_ht, [h0])[:, 0, :]
        curves = {kd: [] for kd in KINDS}
        image = []
        for test, train in ((1, 0), (0, 1)):
            c = lagged(lab_ht.astype(float), z, moving & (h0 == test))
            signed = c * np.sign(pref[:, train])[:, None]
            for kd in KINDS:
                curves[kd].append(np.nanmean(signed[kind == kd], axis=0))
            cb = lagged(lab_ht.astype(float), zb, moving & (h0 == test))
            image.append(cb * np.sign(pref_b[:, train])[:, None])
        for kd in KINDS:
            timing.append(
                pd.DataFrame(
                    dict(
                        exp_id=e,
                        animal=q[-1],
                        what=kd,
                        lag=LAGS,
                        value=np.nanmean(curves[kd], axis=0),
                    )
                )
            )
        image = np.nanmean(image, axis=0)
        for k, name in enumerate(("image x", "image y", "image correlation")):
            timing.append(
                pd.DataFrame(dict(exp_id=e, animal=q[-1], what=name, lag=LAGS, value=image[k]))
            )
    print(e, len(rois), "ROIs", flush=True)
    return row, table, (pd.concat(timing) if timing else pd.DataFrame())


def main() -> None:
    recs = [
        r
        for r in csv.DictReader(open(ROOT / "metadata" / "experiments.csv", newline=""))
        if r["exclude"] != "1"
    ]
    res = [r for r in (one(rec) for rec in recs) if r is not None]
    rows = pd.DataFrame([r[0] for r in res])
    rois = pd.concat([r[1] for r in res], ignore_index=True)
    timing = pd.concat([r[2] for r in res], ignore_index=True)
    rows.to_csv(OUT / "brain-movement-recordings.csv", index=False)
    rois.to_csv(OUT / "brain-movement-rois.csv", index=False)
    timing.to_csv(OUT / "brain-movement-timing.csv", index=False)

    print(f"\n{len(rows)} recordings, {rows.animal.nunique()} mice")
    print("\n1. Position of the image in left against right turns (SD of the recording; pixels)")
    for name in ("head_turn", "dead_end"):
        print(
            f"  {name:9s} |difference| x {rows[f'{name}_d_x'].abs().median():.2f} SD, y {rows[f'{name}_d_y'].abs().median():.2f} SD, "
            f"correlation with the reference {rows[f'{name}_d_corr'].abs().median():.2f} SD; median {rows[f'{name}_shift_px'].median():.2f} px "
            f"(largest {rows[f'{name}_shift_px'].max():.2f}); recordings beyond the time-shift null at p < 0.05: "
            f"x {int((rows[f'{name}_p_x'] < 0.05).sum())}, y {int((rows[f'{name}_p_y'] < 0.05).sum())}, "
            f"correlation {int((rows[f'{name}_p_corr'] < 0.05).sum())} of {len(rows)}"
        )
    print("\n2. Repeatability of the preference before and after removing movement")
    print(
        "   (median over recordings of the rank correlation between halves; over ROIs: mean rank product, 95 % interval)"
    )
    for name in ("dead_end", "head_turn"):
        for s in USED:
            for kd, lab in KINDS.items():
                parts = []
                for variant in ("before", "after"):
                    r = rows[f"rho_{s}_{name}_{variant}_{kd}"].dropna()
                    x = rois[(rois.kind == kd) & rois[f"prod_{s}_{name}_{variant}"].notna()]
                    b = cell_test(
                        x[f"prod_{s}_{name}_{variant}"], x.animal, statistic=np.mean, n_boot=4000
                    )
                    parts.append(
                        f"{variant} {r.median():.2f} ({int((r > 0).sum())}/{len(r)} recordings positive); "
                        f"over ROIs {b['est']:.2f} ({b['lo']:.2f} to {b['hi']:.2f})"
                    )
                r2 = rois.loc[rois.kind == kd, f"r2_{s}"].median()
                print(
                    f"  {name:9s} {s:6s} {lab:13s} "
                    + " | ".join(parts)
                    + f" | movement explains {100 * r2:.1f} % of the trace (median)"
                )
    print("\n3. Signs of an optical origin, cell bodies (median over recordings)")
    for name in ("dead_end", "head_turn"):
        for s in USED:
            print(
                f"  {name:9s} {s:6s} with position in the image: |rho| x {rows[f'pos_x_{s}_{name}'].abs().median():.2f}, "
                f"y {rows[f'pos_y_{s}_{name}'].abs().median():.2f}; with the {N_NEAR} nearest ROIs {rows[f'near_{s}_{name}'].median():.2f} "
                f"(z {rows[f'near_z_{s}_{name}'].median():.1f}); with its own raw neuropil {rows[f'npil_{s}_{name}'].median():.2f} "
                f"(z {rows[f'npil_z_{s}_{name}'].median():.1f})"
            )
    print(
        "\n   Time course around head turns (mean over recordings; lag in s at 9.7 frames per s)"
    )
    for what, g in timing.groupby("what"):
        curve = g.groupby("lag").value.mean()
        pos = curve.clip(lower=0)
        centre = (
            float((pos.index.to_numpy() * pos.to_numpy()).sum() / pos.sum() / 9.7)
            if pos.sum() > 0
            else np.nan
        )
        at = " ".join(
            f"{lag / 9.7:+.1f} s {curve.loc[lag]:+.3f}," for lag in (-10, -5, 0, 2, 5, 10, 20)
        )
        print(
            f"   {what:17s} peak {curve.max():+.3f} at {curve.idxmax() / 9.7:+.1f} s; centre of the positive part {centre:+.2f} s; {at}"
        )


if __name__ == "__main__":
    main()
