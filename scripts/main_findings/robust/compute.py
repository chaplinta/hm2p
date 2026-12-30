"""Per ROI: the measures behind the main findings, for each activity signal.

Signals: CASCADE spikes, dF/F0, deconvolved dF/F0 and calcium events (signals.py). ROIs: counted
cell bodies, counted dendrites, and ROIs labelled artefact (the control), with a flag for the
ROIs that pass the signal thresholds of stage 4 (event SNR, decay, neuropil correlation, share of
time in events; hm2p.calcium.qc.flag_roi_qc without the bleaching criterion).

Three tables in results/main-findings/robust:

activity.csv, one row per ROI and signal: mean activity with the lights on and off, still, moving
(on the spot or travelling), on the spot, travelling, and light and dark within still and within
moving. Spikes, deconvolved and events are divided by the ROI's own mean; dF/F0 is left in its
own units, because it has no meaningful zero, and "sd" (the standard deviation of the signal over
the usable frames) is kept so that a difference can be given in units of it.

maps.csv, one row per ROI, signal and variable (maze square, head direction): similarity of maps
made from separate light cycles. The light cycles of each condition are split into odd and even
ones, which gives four maps from equal shares of the recording, interleaved in time. "within" is
the mean rank correlation of the two maps of the same light condition, "across" that of the four
pairs of one lit and one dark map, over the bins with enough frames in all four. If the maps did
not depend on the light, the two would be equal.

tuning.csv, one row per ROI: the stage 6 tests (hm2p.analysis.significance; 2,000 time shifts)
for the deconvolved signal; the same tests on the event signal repeated here as a check of the
copy; and the event tests with the number of events held fixed. "thin": N_THIN events while
moving, drawn at random, N_DRAWS times, for ROIs that have that many; the value is the share of
draws with p < 0.05. "ld": lights on and off each thinned to the smaller of their two event
counts (at least MIN_LD), likewise.

Frames marked bad are left out throughout. Local.
"""

import csv
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import rankdata

from hm2p.analysis.significance import hd_tuning_significance, place_tuning_significance
from hm2p.analysis.tuning import frames_with_hd, place_bin_edges
from hm2p.calcium.qc import flag_roi_qc

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from signals import POSITIVE, load_signals  # noqa: E402

R = os.environ.get("HM2P_ROOT", str(Path(__file__).resolve().parents[3])) + "/"
F = R + "results/main-findings/"
OUT = F + "robust/"
MIN_FRAMES = 300  # about 30 s in a condition before a mean is reported
MIN_BIN_FRAMES = 10  # about 1 s in a bin of a map, in each of the four maps
MIN_BINS = 6
N_SHUFFLES = 2000
N_THIN, N_DRAWS, MIN_LD = 15, 5, 8
SPEED_CM_S = 2.5  # as in stage 6
AN = {
    r["animal_id"]: r["celltype"]
    for r in csv.DictReader(open(R + "metadata/animals.csv", newline=""))
}


def rank_corr(a, b):
    """Spearman rank correlation of two vectors; NaN when either is constant."""
    ra, rb = rankdata(a), rankdata(b)
    if np.ptp(ra) == 0 or np.ptp(rb) == 0:
        return np.nan
    return float(np.corrcoef(ra, rb)[0, 1])


def bin_means(x, bins, n_bins, frames):
    """Mean of each row of x in each bin over the given frames, and the frames per bin."""
    idx = np.flatnonzero(frames)
    onehot = sparse.csr_matrix(
        (np.ones(idx.size), (np.arange(idx.size), bins[idx])), shape=(idx.size, n_bins)
    )
    count = np.asarray(onehot.sum(axis=0)).ravel()
    with np.errstate(invalid="ignore", divide="ignore"):
        return (onehot.T @ x[:, idx].T).T / count, count


def within_across(maps, counts):
    """Map similarity within and across light conditions for every ROI.

    maps: (4, n_rois, n_bins) in the order lit odd, lit even, dark odd, dark even cycles.
    Returns within, across (n_rois each) and the number of bins used.
    """
    ok = (counts >= MIN_BIN_FRAMES).all(axis=0)
    n = maps.shape[1]
    if ok.sum() < MIN_BINS:
        return np.full(n, np.nan), np.full(n, np.nan), int(ok.sum())
    m = maps[:, :, ok]
    w, a = np.full(n, np.nan), np.full(n, np.nan)
    for i in range(n):
        w[i] = np.mean([rank_corr(m[0, i], m[1, i]), rank_corr(m[2, i], m[3, i])])
        a[i] = np.mean([rank_corr(m[p, i], m[q, i]) for p in (0, 1) for q in (2, 3)])
    return w, a, int(ok.sum())


def runs(mask):
    """Start and end (exclusive) of each run of True in a boolean vector."""
    d = np.diff(np.r_[0, mask.astype(np.int8), 0])
    return np.flatnonzero(d == 1), np.flatnonzero(d == -1)


def keep_runs(n_frames, starts, ends, chosen):
    """A 0/1 signal with only the chosen runs."""
    out = np.zeros(n_frames)
    for s, e in zip(starts[chosen], ends[chosen], strict=True):
        out[s:e] = 1.0
    return out


def one(r):
    e = r["exp_id"]
    q = e.split("_")
    with h5py.File(F + f"sync/sub-{q[4]}/ses-{q[0]}T{q[1]}{q[2]}{q[3]}/sync.h5") as h:
        fps = float(h.attrs["fps_imaging"])
        ty, keep = h["roi_types"][:], h["roi_keep"][:].astype(bool)
        qc = {
            "roi_qc/" + k: h["roi_qc/" + k][:]
            for k in (
                "snr_event",
                "decay_tau_s",
                "fneu_dff_corr",
                "bleach_slope",
                "active_fraction",
            )
        }
        light = h["light_on"][:].astype(bool)
        bad = h["bad_frames"][:].astype(bool)
        state = h["move_state"][:]
        speed = h["speed_cm_s"][:].astype(float)
        hd = h["hd_deg"][:].astype(float)
        xm, ym = h["x_maze"][:].astype(float), h["y_maze"][:].astype(float)
        x_cm, y_cm = h["x_mm"][:].astype(float) / 10, h["y_mm"][:].astype(float) / 10
        kind = np.where(
            (ty == 0) & keep,
            "soma",
            np.where((ty == 1) & keep, "dendrite", np.where(ty == 2, "artefact", "")),
        )
        rois = np.flatnonzero(kind != "")
        sig = load_signals(h, R, e, rois)
    n = len(light)
    passes = ~flag_roi_qc(qc, bleach_max_loss=-np.inf)[rois]
    base = dict(
        exp_id=e, unit=f"{q[4]}-{r['fibre']}", animal=q[4], celltype=AN[q[4]], fibre=r["fibre"]
    )
    ident = pd.DataFrame(dict(base, kind=kind[rois], roi=rois, active=passes))
    good = ~bad
    still, moving = (state == 0) & good, np.isin(state, (1, 2)) & good
    cond = dict(
        light=light & good,
        dark=~light & good,
        still=still,
        move=moving,
        spot=(state == 1) & good,
        travel=(state == 2) & good,
        light_still=light & still,
        dark_still=~light & still,
        light_move=light & moving,
        dark_move=~light & moving,
    )
    # ---- activity
    act = []
    for name, x in sig.items():
        own = x[:, good].mean(1)
        scale = np.where(own > 0, own, np.nan) if name in POSITIVE else np.ones(len(own))
        d = ident.assign(signal=name, mean=own, sd=x[:, good].std(1))
        for c, f in cond.items():
            d[c] = x[:, f].mean(1) / scale if f.sum() > MIN_FRAMES else np.nan
        act.append(d)
    # ---- maps from separate light cycles
    cyc = np.cumsum(np.r_[0, np.abs(np.diff(light.astype(np.int8)))])
    order = np.zeros(cyc.max() + 1, int)  # index of each cycle among the cycles of its condition
    for lit in (True, False):
        own_cycles = np.unique(cyc[light == lit])
        order[own_cycles] = np.arange(len(own_cycles))
    parity = order[cyc] % 2
    travel = cond["travel"] & np.isfinite(xm) & np.isfinite(ym) & np.isfinite(hd)
    sq = np.clip(np.floor(np.nan_to_num(xm)).astype(int), 0, 6) * 5 + np.clip(
        np.floor(np.nan_to_num(ym)).astype(int), 0, 4
    )
    hb = np.clip((np.nan_to_num(hd) % 360 // 30).astype(int), 0, 11)
    groups = [travel & (light == lit) & (parity == p) for lit in (True, False) for p in (0, 1)]
    maps = []
    for name, x in sig.items():
        for var, (b, nb) in (("square", (sq, 35)), ("hd", (hb, 12))):
            mc = [bin_means(x, b, nb, g) for g in groups]
            w, a, nbin = within_across(np.stack([m for m, _ in mc]), np.stack([c for _, c in mc]))
            maps.append(ident.assign(signal=name, var=var, within=w, across=a, n_bins=nbin))
    # ---- tuning tests
    mv = (speed >= SPEED_CM_S) & good
    masks = {"all": mv, "light": mv & light, "dark": mv & ~light}
    hmask = {c: frames_with_hd(hd, m) for c, m in masks.items()}
    edges = place_bin_edges(x_cm, y_cm, mv, 2.5)

    def tests(s, c, rng):
        ph = hd_tuning_significance(s, hd, hmask[c], n_shuffles=N_SHUFFLES, rng=rng)["p_value"]
        pp = place_tuning_significance(
            s,
            x_cm,
            y_cm,
            masks[c],
            n_shuffles=N_SHUFFLES,
            bin_size=2.5,
            smoothing_sigma=1.2,
            min_occupancy_s=0.5,
            fps=fps,
            rng=rng,
            bin_edges=edges,
        )["p_value"]
        return ph, pp

    tun = []
    for j, i in enumerate(rois):
        rng = np.random.default_rng(20261230 + int(i))
        row = dict(roi=int(i))
        if "deconv" in sig:
            for c in masks:
                row[f"deconv_hd_{c}"], row[f"deconv_place_{c}"] = tests(sig["deconv"][j], c, rng)
        ev = sig["events"][j]
        row["check_events_hd_all"], row["check_events_place_all"] = tests(ev, "all", rng)
        st, en = runs(ev > 0)
        on = {c: np.flatnonzero(m[st]) for c, m in masks.items()}  # runs that start in the mask
        row["n_moving"], row["n_light"], row["n_dark"] = (
            len(on[c]) for c in ("all", "light", "dark")
        )
        if len(on["all"]) >= N_THIN:
            p = np.array(
                [
                    tests(
                        keep_runs(n, st, en, rng.choice(on["all"], N_THIN, replace=False)),
                        "all",
                        rng,
                    )
                    for _ in range(N_DRAWS)
                ]
            )
            row["thin_hd"], row["thin_place"] = (p < 0.05).mean(0)
        k = min(len(on["light"]), len(on["dark"]))
        row["n_ld"] = k
        if k >= MIN_LD:
            for c in ("light", "dark"):
                p = np.array(
                    [
                        tests(keep_runs(n, st, en, rng.choice(on[c], k, replace=False)), c, rng)
                        for _ in range(N_DRAWS)
                    ]
                )
                row[f"ld_hd_{c}"], row[f"ld_place_{c}"] = (p < 0.05).mean(0)
        tun.append(row)
    tun = ident.merge(pd.DataFrame(tun), on="roi")
    print(e, len(rois), "ROIs", list(sig), flush=True)
    return pd.concat(act), pd.concat(maps), tun


if __name__ == "__main__":
    ex = [
        r
        for r in csv.DictReader(open(R + "metadata/experiments.csv", newline=""))
        if r["exclude"] != "1"
    ]
    os.makedirs(OUT, exist_ok=True)
    with ProcessPoolExecutor(3) as p:
        res = list(p.map(one, ex))
    for k, name in enumerate(("activity", "maps", "tuning")):
        pd.concat([r[k] for r in res], ignore_index=True).to_csv(OUT + name + ".csv", index=False)
    print("written", OUT)
