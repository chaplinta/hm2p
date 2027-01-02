"""Every soma ROI against every dendrite ROI of its recording: do their calcium transients
start together?

One row per pair of a counted soma and a counted dendrite ROI of the same recording (the 23
recordings in the analysis). Transients are those of ``hm2p.calcium.transients`` in ``sync.h5``
whose onset is on a frame that is not marked bad. Per pair (``somadend_stats.coincidence``):

  n_soma, n_dend       transients of each ROI
  n_joint              onsets paired one to one within WINDOW_S
  frac_soma, frac_dend share of the transients of each ROI that are paired
  jaccard              paired over all transients of the two, a pair counted once
  expected, z, p       soma transients with a dendrite transient within WINDOW_S, against the
                       same count with the dendrite onsets redrawn inside windows of JITTER_S
                       (N_SURR surrogates)
  lag_median_s, lag_iqr_s  dendrite onset minus soma onset over the paired transients
  amp_rho              rank correlation of the sizes of the paired transients (10 or more)
  dist_px, gap_px      distance between the ROI centres, and the smallest distance between a
                       pixel of one and a pixel of the other, in pixels of the image (size in
                       ``population/pixel-size.csv``)
  same_unit            the two share a unit of the stage 1 flags (correlation of their traces
                       in 1 s bins of 0.7 or more, ``hm2p.extraction.roi_flags``)
  hd_p_soma, hd_p_dend p of head-direction tuning of each ROI in stage 6 (calcium events)
  ..._h0, ..._h1       n_soma, n_dend, n_joint, frac_soma, frac_dend, jaccard and p from the
                       transients of alternate stretches of BLOCK_S alone, so that pairs can
                       be chosen in one half of a recording and measured in the other

With ``HM2P_SOMADEND_REJECTED=1`` the rejected ROIs with cell-like calcium events
(``roi_groups.py``) are tested as candidate dendrites too (column ``dend_group``).

Output: results/main-findings/somadend/pairs.csv. Local files only. events.py reads it.

Usage: PYTHONPATH=src python scripts/main_findings/somadend/pairs.py [workers]
"""

from __future__ import annotations

import csv
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from roi_groups import read_groups  # noqa: E402
from somadend_stats import (  # noqa: E402
    JITTER_S,
    N_SURR,
    WINDOW_S,
    coincidence,
    interval_jitter,
    match_events,
)

from hm2p.extraction.roi_flags import FLAGS_FILE  # noqa: E402

ROOT = Path(os.environ.get("HM2P_ROOT", str(Path(__file__).resolve().parents[3])))
F = ROOT / "results" / "main-findings"
OUT = F / "somadend"
S2P = ROOT / "results" / "stage1" / "full-2026-12-18"
ANALYSIS = ROOT / "results" / "rerun-2026-12-26" / "analysis"
BLOCK_S = 120.0  # one cycle of the room lights; alternate cycles form the two halves
MIN_TESTED = 5  # transients per ROI below which a pair is not tested at all
MIN_AMP_PAIRS = 10
SEED = 20270101
CANDIDATES = ("dendrite",) + (
    ("rejected_cell_like",) if os.environ.get("HM2P_SOMADEND_REJECTED") == "1" else ()
)


def recordings(excluded: bool = False) -> list[dict]:
    """The recordings in the analysis, or all 26 with ``excluded``; with the cell type."""
    with open(ROOT / "metadata" / "imaging" / "animals.csv", newline="") as f:
        celltype = {r["animal_id"]: r["celltype"] for r in csv.DictReader(f)}
    with open(ROOT / "metadata" / "imaging" / "experiments.csv", newline="") as f:
        rows = [r for r in csv.DictReader(f) if excluded or r["exclude"] != "1"]
    for r in rows:
        q = r["exp_id"].split("_")
        r["animal"] = q[-1]
        r["celltype"] = celltype[q[-1]]
        r["rel"] = f"sub-{q[-1]}/ses-{q[0]}T{q[1]}{q[2]}{q[3]}"
    return sorted(rows, key=lambda r: r["exp_id"])


def read_events(h: h5py.File) -> pd.DataFrame:
    """Transients of an open sync.h5 whose onset is on a frame that is not marked bad.

    Sorted by ROI and onset time. ``frame`` is the onset frame as an index, ``half`` 0 or 1
    for alternate stretches of BLOCK_S.
    """
    bad = h["bad_frames"][:].astype(bool)
    ev = pd.DataFrame(
        {k: h[f"transients/{k}"][:] for k in ("roi", "onset_time", "onset_frame", "amplitude")}
    )
    ev = ev[np.isfinite(ev.onset_time) & np.isfinite(ev.onset_frame)]
    ev["roi"] = ev.roi.astype(int)
    ev["frame"] = np.clip(np.round(ev.onset_frame).astype(int), 0, bad.size - 1)
    ev = ev[~bad[ev.frame.to_numpy()]].sort_values(["roi", "onset_time"]).reset_index(drop=True)
    ev["half"] = (np.floor(ev.onset_time / BLOCK_S) % 2).astype(int)
    return ev


def suite2p_stat(rec: dict, raw_head: np.ndarray) -> tuple[np.ndarray, Path]:
    """``stat.npy`` of the Suite2p run whose traces are in the sync.h5 of a recording."""
    plane = S2P / rec["rel"] / "suite2p" / "plane0"
    if not np.allclose(np.load(plane / "F.npy", mmap_mode="r")[:3, :2000], raw_head):
        raise ValueError(f"{rec['exp_id']}: the stored Suite2p run is not that of sync.h5")
    return np.load(plane / "stat.npy", allow_pickle=True), plane


def one(args: tuple[int, dict]) -> pd.DataFrame | None:
    number, rec = args
    with h5py.File(F / "sync" / rec["rel"] / "sync.h5") as h:
        groups = read_groups(h, one_per_cell=False)  # all of them: this is the question
        ev = read_events(h)
        raw_head = h["F_raw"][:3, :2000]
    soma = np.flatnonzero(groups == "soma")
    dend = np.flatnonzero(np.isin(groups, CANDIDATES))
    if soma.size == 0 or dend.size == 0:
        return None
    stat, plane = suite2p_stat(rec, raw_head)
    unit = np.load(plane / FLAGS_FILE)["unit"]
    with h5py.File(ANALYSIS / rec["rel"] / "analysis.h5") as a:
        hd_p = a["events/hd/all/p_value"][:]
    by_roi = {int(r): g for r, g in ev.groupby("roi")}
    empty = ev.iloc[:0]
    pix = {int(r): np.column_stack([stat[r]["ypix"], stat[r]["xpix"]]) for r in (*soma, *dend)}
    rng = np.random.default_rng(SEED + number)
    rows = []
    for d in dend:
        ed = by_roi.get(int(d), empty)
        if len(ed) < MIN_TESTED:
            continue
        td, half_d = ed.onset_time.to_numpy(), ed.half.to_numpy()
        surr = {"": interval_jitter(td, JITTER_S, N_SURR, rng)}
        for k in (0, 1):
            surr[f"_h{k}"] = interval_jitter(td[half_d == k], JITTER_S, N_SURR, rng)
        for s in soma:
            es = by_roi.get(int(s), empty)
            if len(es) < MIN_TESTED:
                continue
            ts, half_s = es.onset_time.to_numpy(), es.half.to_numpy()
            c = coincidence(ts, td, WINDOW_S, surr[""])
            row = dict(
                exp_id=rec["exp_id"],
                animal=rec["animal"],
                celltype=rec["celltype"],
                soma=int(s),
                dend=int(d),
                dend_group=str(groups[d]),
                n_soma=c["n_a"],
                n_dend=c["n_b"],
                n_joint=c["n_joint"],
                frac_soma=c["frac_a"],
                frac_dend=c["frac_b"],
                jaccard=c["jaccard"],
                expected=c["expected"],
                z=c["z"],
                p=c["p"],
                lag_median_s=c["lag_median"],
                lag_iqr_s=c["lag_iqr"],
                amp_rho=np.nan,
                dist_px=float(np.hypot(*(np.subtract(stat[s]["med"], stat[d]["med"])))),
                gap_px=float(cdist(pix[int(s)], pix[int(d)]).min()),
                same_unit=bool(unit[s] >= 0 and unit[s] == unit[d]),
                hd_p_soma=float(hd_p[s]),
                hd_p_dend=float(hd_p[d]),
            )
            if c["n_joint"] >= MIN_AMP_PAIRS:
                ia, ib = match_events(ts, td, WINDOW_S)
                row["amp_rho"] = float(
                    spearmanr(es.amplitude.to_numpy()[ia], ed.amplitude.to_numpy()[ib])[0]
                )
            for k in (0, 1):
                h_ = coincidence(ts[half_s == k], td[half_d == k], WINDOW_S, surr[f"_h{k}"])
                row.update(
                    {
                        f"n_soma_h{k}": h_["n_a"],
                        f"n_dend_h{k}": h_["n_b"],
                        f"n_joint_h{k}": h_["n_joint"],
                        f"frac_soma_h{k}": h_["frac_a"],
                        f"frac_dend_h{k}": h_["frac_b"],
                        f"jaccard_h{k}": h_["jaccard"],
                        f"p_h{k}": h_["p"],
                    }
                )
            rows.append(row)
    print(rec["exp_id"], "soma", soma.size, "dendrites", dend.size, "pairs", len(rows), flush=True)
    return pd.DataFrame(rows) if rows else None


if __name__ == "__main__":
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    OUT.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(workers) as pool:
        parts = [p for p in pool.map(one, list(enumerate(recordings()))) if p is not None]
    table = pd.concat(parts, ignore_index=True)
    table.to_csv(OUT / "pairs.csv", index=False)
    print(
        f"{len(table)} pairs in {table.exp_id.nunique()} recordings of "
        f"{table.animal.nunique()} mice -> {OUT / 'pairs.csv'}"
    )
    for name in ("frac_soma", "frac_dend", "jaccard", "z"):
        q = np.nanpercentile(table[name], [50, 90, 99, 99.9, 100])
        print(
            f"{name:10s} median {q[0]:.3f}  90th {q[1]:.3f}  99th {q[2]:.3f}  "
            f"99.9th {q[3]:.3f}  largest {q[4]:.3f}"
        )
