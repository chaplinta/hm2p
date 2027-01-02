"""Are the preferred head directions of the ROIs spread evenly, or drawn to the maze axes?

The corridors of the rose maze run along two axes, so the head of the mouse points along them
most of the time and directions in between are sampled thinly. A tuning curve divided by the
time spent at each direction corrects for this on average, but with few calcium events the
thinly sampled bins are noisy, and the preferred direction of an ROI without tuning need not
be uniform. This script gives the distribution that is observed and the one that the sampling
alone produces.

Per ROI and signal (calcium events, spike rate): tuning curve over head direction in ``N_BINS``
bins, frames at ``SPEED_CM_S`` or faster as in stage 6, bins with fewer than ``MIN_BIN_FRAMES``
frames left out; the preferred direction is the angle of the mean vector of the curve and its
strength the length of that vector.

Null. The activity is shifted against the behaviour by every whole number of frames from
``MIN_SHIFT_S`` on, circularly; the mean vector of every shift comes from three circular
cross-correlations. This gives, per ROI: a p value for the vector length; the preferred
directions of all shifts ("sampling"); and those of the shifts whose vector is among the
longest 5 % of that ROI ("false positive": what a tuning test selects when there is no tuning).
``N_DRAW`` directions of each kind are kept per ROI.

Measures over ROIs: the share of preferred directions within 22.5 degrees of a maze axis (50 %
if spread evenly), the mean of cos(4 x direction) (0 if spread evenly, 1 if all on the axes,
-1 if all on the diagonals), and the share nearest each of the four axis directions. The
observed value is compared with ``N_DRAW`` data sets in which every ROI has one null direction.

Tuned ROIs are those of the stage 6 test on the same signal (tuning/pvalues.csv) and, as a
check, those with p < 0.05 for the vector length here.

Outputs in results/main-findings/tuning: preferred-direction.csv (one row per ROI and signal),
preferred-direction-summary.csv, heading-occupancy.csv; and a printed summary. Local.
"""

from __future__ import annotations

import csv
import os
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("HM2P_ROOT", str(Path(__file__).resolve().parents[3])))
sys.path.insert(0, str(ROOT / "scripts" / "main_findings"))
from cell_level import cell_test  # noqa: E402
from roi_groups import read_groups  # noqa: E402
from signals import load_signals  # noqa: E402

F = ROOT / "results" / "main-findings"
OUT = F / "tuning"
USED = ("events", "spikes")
GROUPS = ("soma", "dendrite", "control")
N_BINS, MIN_BIN_FRAMES, SPEED_CM_S = 36, 20, 2.5
MIN_SHIFT_S, N_DRAW = 60.0, 1000
rng = np.random.default_rng(20261231)


def correlate(fx: np.ndarray, kernel: np.ndarray, n: int) -> np.ndarray:
    """Sum over frames of x[t + k] * kernel[t] for every circular shift k, from the FFT of x."""
    return np.fft.irfft(fx * np.conj(np.fft.rfft(kernel))[None, :], n=n, axis=1)


def mean_vectors(x: np.ndarray, hd: np.ndarray, frames: np.ndarray) -> tuple[np.ndarray, int]:
    """Mean vector of the occupancy-normalised tuning curve of each row, for every shift.

    Returns a complex array (rois, frames), column k for the activity taken k frames later
    than the behaviour (column 0: as recorded), and the number of bins left out as too thin.
    """
    n = hd.size
    b = np.clip((np.nan_to_num(hd) % 360 // (360 / N_BINS)).astype(int), 0, N_BINS - 1)
    occ = np.bincount(b[frames], minlength=N_BINS)
    kept = occ >= MIN_BIN_FRAMES
    w = np.zeros(n)
    w[frames] = np.where(kept[b[frames]], 1.0 / np.maximum(occ[b[frames]], 1), 0.0)
    theta = (b + 0.5) * 2 * np.pi / N_BINS
    fx = np.fft.rfft(x, axis=1)
    total = correlate(fx, w, n)
    with np.errstate(invalid="ignore", divide="ignore"):
        mv = (correlate(fx, w * np.cos(theta), n) + 1j * correlate(fx, w * np.sin(theta), n)) / (
            np.where(total > 1e-12, total, np.nan)
        )
    return mv, int((~kept).sum())


def axis_stats(deg: np.ndarray) -> dict:
    """Share within 22.5 deg of an axis, mean cos(4 x), and share nearest each axis direction."""
    deg = np.asarray(deg, dtype=float)
    deg = deg[np.isfinite(deg)]
    c4 = np.cos(4 * np.radians(deg))
    nearest = (np.round(deg / 90.0).astype(int) % 4) * 90
    out = dict(n=int(deg.size), on_axis=float((c4 > 0).mean()), c4=float(c4.mean()))
    out.update({f"near_{a}": float((nearest == a).mean()) for a in (0, 90, 180, 270)})
    return out


rows, occupancy = [], []
draws: dict[str, list[np.ndarray]] = {"sampling": [], "false_positive": []}
for rec in csv.DictReader(open(ROOT / "metadata" / "imaging" / "experiments.csv", newline="")):
    if rec["exclude"] == "1":
        continue
    e = rec["exp_id"]
    q = e.split("_")
    with h5py.File(F / "sync" / f"sub-{q[4]}" / f"ses-{q[0]}T{q[1]}{q[2]}{q[3]}" / "sync.h5") as h:
        kind = read_groups(h)
        rois = np.flatnonzero(np.isin(kind, GROUPS))
        t = h["frame_times"][:].astype(float)
        bad = h["bad_frames"][:].astype(bool)
        speed = h["speed_cm_s"][:].astype(float)
        hd = h["hd_deg"][:].astype(float)
        xm, ym = h["x_maze"][:].astype(float), h["y_maze"][:].astype(float)
        sig = {k: v for k, v in load_signals(h, ROOT, e, rois).items() if k in USED}
    n = hd.size
    fps = 1.0 / np.median(np.diff(t))
    frames = (speed >= SPEED_CM_S) & ~bad & np.isfinite(hd)
    lo = int(round(MIN_SHIFT_S * fps))
    # heading against the direction of travel, to name the axes
    step = slice(0, n - 10)
    dx, dy = xm[10:] - xm[:-10], ym[10:] - ym[:-10]
    east = frames[step] & (dx > 0.3) & (np.abs(dy) < 0.1)
    north = frames[step] & (dy > 0.3) & (np.abs(dx) < 0.1)
    occ = np.bincount((hd[frames] % 360 // 10).astype(int), minlength=36)
    occupancy.append(
        dict(
            exp_id=e,
            frames=int(frames.sum()),
            hd_when_x_rises=float(
                np.degrees(np.angle(np.exp(1j * np.radians(hd[step][east])).mean())) % 360
            )
            if east.sum() > 20
            else np.nan,
            hd_when_y_rises=float(
                np.degrees(np.angle(np.exp(1j * np.radians(hd[step][north])).mean())) % 360
            )
            if north.sum() > 20
            else np.nan,
            **{f"occ_{10 * k}": int(v) for k, v in enumerate(occ)},
        )
    )
    for s, x in sig.items():
        mv, thin = mean_vectors(x, hd, frames)
        obs, null = mv[:, 0], mv[:, lo : n - lo + 1]
        length = np.abs(null)
        with np.errstate(invalid="ignore"):
            p = (1 + (length >= np.abs(obs)[:, None]).sum(1)) / (1 + np.isfinite(length).sum(1))
            top = length >= np.nanquantile(length, 0.95, axis=1)[:, None]
        ok = np.isfinite(obs) & (np.isfinite(length).sum(1) > 100)
        samp = np.full((len(rois), N_DRAW), np.nan)
        fpos = samp.copy()
        for i in np.flatnonzero(ok):
            cand = np.flatnonzero(np.isfinite(length[i]))
            samp[i] = np.degrees(np.angle(null[i, rng.choice(cand, N_DRAW)])) % 360
            cand = np.flatnonzero(top[i])
            fpos[i] = np.degrees(np.angle(null[i, rng.choice(cand, N_DRAW)])) % 360
        draws["sampling"].append(samp)
        draws["false_positive"].append(fpos)
        rows.append(
            pd.DataFrame(
                dict(
                    exp=e,
                    animal=q[4],
                    roi=rois,
                    group=kind[rois],
                    signal=s,
                    pref_deg=np.where(ok, np.degrees(np.angle(obs)) % 360, np.nan),
                    length=np.where(ok, np.abs(obs), np.nan),
                    p_length=np.where(ok, p, np.nan),
                    thin_bins=thin,
                )
            )
        )
d = pd.concat(rows, ignore_index=True)
samp = np.concatenate(draws["sampling"])
fpos = np.concatenate(draws["false_positive"])
pv = pd.read_csv(OUT / "pvalues.csv")
d = d.merge(pv[["exp", "roi", "events_hd_all", "spikes_hd_all"]], on=["exp", "roi"], how="left")
d["p_stage6"] = np.where(d.signal == "events", d.events_hd_all, d.spikes_hd_all)
d = d.drop(columns=["events_hd_all", "spikes_hd_all"])
d.to_csv(OUT / "preferred-direction.csv", index=False)
occ = pd.DataFrame(occupancy)
occ.to_csv(OUT / "heading-occupancy.csv", index=False)

# ---- where the head points
cols = [f"occ_{10 * k}" for k in range(36)]
share = occ[cols].sum() / occ[cols].sum().sum()
centre = np.arange(36) * 10 + 5
on_axis = np.cos(4 * np.radians(centre)) > 0
print(
    f"{len(occ)} recordings; frames at {SPEED_CM_S} cm/s or faster, median {int(occ.frames.median())}"
)
print(
    f"head direction when x rises: {occ.hd_when_x_rises.median():.0f} deg; when y rises: "
    f"{occ.hd_when_y_rises.median():.0f} deg (medians over recordings)"
)
print(
    f"share of those frames with the head within 22.5 deg of a maze axis: {100 * share[on_axis].sum():.1f} % "
    f"(50 % if even); most sampled 10 deg bin {100 * share.max():.1f} %, least {100 * share.min():.1f} % (2.8 % if even)"
)
print(
    "share per 30 deg, from 0:",
    " ".join(f"{100 * share.to_numpy().reshape(12, 3).sum(1)[k]:.1f}" for k in range(12)),
)
print(
    f"bins of 10 deg left out as too thin, per recording: median {int(d.groupby('exp').thin_bins.first().median())}, most {int(d.thin_bins.max())}"
)

# ---- preferred directions
out = []
for s in USED:
    for group in GROUPS:
        for label, pick in (
            ("tuned, stage 6 test", lambda x: x.p_stage6 < 0.05),
            ("tuned, vector length", lambda x: x.p_length < 0.05),
            ("all", lambda x: x.pref_deg.notna()),
        ):
            m = ((d.signal == s) & (d.group == group) & pick(d) & d.pref_deg.notna()).to_numpy()
            if m.sum() < 15:
                continue
            a = axis_stats(d.pref_deg[m])
            null_draws = samp[m] if label == "all" else fpos[m]
            null = pd.DataFrame([axis_stats(null_draws[:, j]) for j in range(N_DRAW)])
            c4 = np.cos(4 * np.radians(d.pref_deg[m].to_numpy()))
            t = cell_test(c4, d.animal[m].to_numpy(), statistic=np.mean, n_boot=2000)
            out.append(
                dict(
                    signal=s,
                    group=group,
                    cells=label,
                    **a,
                    c4_lo=t["lo"],
                    c4_hi=t["hi"],
                    n_mice=t["n_mice"],
                    null_on_axis=float(null.on_axis.mean()),
                    null_c4=float(null.c4.mean()),
                    null_c4_lo=float(null.c4.quantile(0.025)),
                    null_c4_hi=float(null.c4.quantile(0.975)),
                    p_against_null=float(
                        (
                            1
                            + (
                                np.abs(null.c4 - null.c4.mean()) >= abs(a["c4"] - null.c4.mean())
                            ).sum()
                        )
                        / (1 + N_DRAW)
                    ),
                    **{
                        f"null_near_{k}": float(null[f"near_{k}"].mean())
                        for k in (0, 90, 180, 270)
                    },
                )
            )
res = pd.DataFrame(out)
res.to_csv(OUT / "preferred-direction-summary.csv", index=False)
for r in res.itertuples():
    print(
        f"{r.signal:6s} {r.group:8s} {r.cells:20s} n {r.n:4d}: within 22.5 deg of an axis {100 * r.on_axis:4.1f} % "
        f"(null {100 * r.null_on_axis:4.1f} %); cos4 {r.c4:+.2f} ({r.c4_lo:+.2f} to {r.c4_hi:+.2f}), null {r.null_c4:+.2f} "
        f"({r.null_c4_lo:+.2f} to {r.null_c4_hi:+.2f}), p {r.p_against_null:.3f}; nearest 0/90/180/270: "
        f"{100 * r.near_0:.0f}/{100 * r.near_90:.0f}/{100 * r.near_180:.0f}/{100 * r.near_270:.0f} %"
        f" (null {100 * r.null_near_0:.0f}/{100 * r.null_near_90:.0f}/{100 * r.null_near_180:.0f}/{100 * r.null_near_270:.0f})"
    )
