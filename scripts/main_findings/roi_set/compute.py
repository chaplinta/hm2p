"""The ROIs of the analysis: one per cell. Also lists the somata that are probably one soma twice.

In each of the 26 recordings every pair of counted somata, counted dendrites and rejected ROIs
with cell-like calcium events is compared (``roi_set_stats.py``, where the criteria are):
coincidence of their transients, correlation of their dF/F0, overlap and distance of their
outlines. Of the ROIs that may be one cell one stays: soma before dendrite before rejected ROI.

``roi_groups.read_groups`` reads ``rois.csv`` and gives the label ``same_cell`` to the ROIs that
do not stay, so every script that takes its ROIs from there uses this set. Run this after
``build_sync.py`` and before every analysis of activity. The analysis of soma-dendrite pairs
(``somadend/``) does not use the set.

Writes to results/main-findings/roi-set:

  rois.csv        a row per ROI: recording, kind, whether it ``stays``, the ROI that stays for its
                  cell (``stays_roi``), its transients and their signal-to-noise
  pairs.csv       the pairs with a sign of one cell, and every pair of somata: n_a, n_b, n_joint,
                  share (of the ROI with fewer transients), expected and p (interval jitter,
                  tested from a share of SHARE_TESTED), corr, overlap, dist_um, gap_px, alike, link
  sweep.csv       the same selection with other values of MIN_SHARE, beside the share of somata
                  that meet the criteria with a soma more than FAR_UM away, which is another cell

and results/main-findings/data/roi_set.json, the numbers for the page (recordings in the
analysis only). Local files only.

Usage: PYTHONPATH=src python scripts/main_findings/roi_set/compute.py [workers]
"""

from __future__ import annotations

import csv
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "somadend"))
import roi_set_stats as rs  # noqa: E402
from pairs import F, read_events, recordings, suite2p_stat  # noqa: E402
from roi_groups import read_groups  # noqa: E402
from somadend_stats import JITTER_S, N_SURR, WINDOW_S, coincidence, interval_jitter  # noqa: E402

from hm2p.extraction.roi_flags import trace_correlation  # noqa: E402

OUT = F / "roi-set"
SHARE_TESTED = 0.3  # smallest share of coincident transients that is tested and stored
CORR_STORED = 0.5
SWEEP = (0.3, 0.4, 0.5, 0.6, 0.7)
SEED = 20270102


def pixel_size() -> dict[str, tuple[float, float]]:
    """Size of a pixel of each recording in micrometres, (y, x)."""
    path = Path(__file__).resolve().parents[1] / "population" / "pixel-size.csv"
    with open(path, newline="") as f:
        return {r["exp_id"]: (float(r["y_um"]), float(r["x_um"])) for r in csv.DictReader(f)}


def one(args: tuple[int, dict, tuple[float, float]]) -> tuple[pd.DataFrame, pd.DataFrame]:
    number, rec, um = args
    with h5py.File(F / "sync" / rec["rel"] / "sync.h5") as h:
        groups = read_groups(h, one_per_cell=False)
        rois = np.flatnonzero(np.isin(groups, rs.KINDS))
        ev = read_events(h)
        fps = float(h.attrs["fps_imaging"])
        good = ~h["bad_frames"][:].astype(bool)
        dff = h["dff"][:][rois].astype(float)
        snr = h["roi_qc/snr_event"][:][rois].astype(float)
        p_soma = h["roi_qc/p_soma"][:][rois].astype(float)
        raw_head = h["F_raw"][:3, :2000]
    stat, _ = suite2p_stat(rec, raw_head)
    pix = [np.column_stack([stat[r]["ypix"], stat[r]["xpix"]]).astype(np.int64) for r in rois]
    centre = np.array([stat[r]["med"] for r in rois], dtype=float).reshape(-1, 2) * um
    overlap = rs.pixel_overlap([q[:, 0] * 100_000 + q[:, 1] for q in pix])
    corr = trace_correlation(dff[:, good & np.isfinite(dff).all(axis=0)], fps)
    onsets = {int(r): g.onset_time.to_numpy() for r, g in ev.groupby("roi")}
    times = [onsets.get(int(r), np.zeros(0)) for r in rois]
    kind = groups[rois]
    rng = np.random.default_rng(SEED + number)
    rows = []
    for i, j in combinations(range(rois.size), 2):
        few, many = (i, j) if times[i].size <= times[j].size else (j, i)
        c = coincidence(times[few], times[many], WINDOW_S)
        share, two_somata = c["frac_a"], kind[i] == kind[j] == "soma"
        tested = c["n_joint"] >= rs.MIN_JOINT and share >= SHARE_TESTED
        if not (tested or two_somata or corr[i, j] >= CORR_STORED or overlap[i, j] > 0):
            continue
        if tested:
            surr = interval_jitter(times[many], JITTER_S, N_SURR, rng)
            c = coincidence(times[few], times[many], WINDOW_S, surr)
        rows.append(
            dict(
                exp_id=rec["exp_id"],
                animal=rec["animal"],
                exclude=int(rec["exclude"] == "1"),
                roi_a=int(rois[i]),
                roi_b=int(rois[j]),
                kind_a=kind[i],
                kind_b=kind[j],
                n_a=times[i].size,
                n_b=times[j].size,
                n_joint=c["n_joint"],
                share=share,
                expected=c.get("expected", np.nan),
                p=c.get("p", np.nan),
                corr=corr[i, j],
                overlap=overlap[i, j],
                dist_um=float(np.hypot(*(centre[i] - centre[j]))),
                gap_px=float(cdist(pix[i], pix[j]).min()),
            )
        )
    table = pd.DataFrame(
        dict(
            exp_id=rec["exp_id"],
            animal=rec["animal"],
            celltype=rec["celltype"],
            exclude=int(rec["exclude"] == "1"),
            rel=rec["rel"],
            roi=rois,
            kind=kind,
            n_events=[t.size for t in times],
            snr_event=snr,
            p_soma=p_soma,
        )
    )
    print(rec["exp_id"], rois.size, "ROIs,", len(rows), "pairs kept", flush=True)
    return table, pd.DataFrame(rows)


def select(rois: pd.DataFrame, pairs: pd.DataFrame, min_share: float = rs.MIN_SHARE):
    """``alike`` and ``link`` of every pair, and for every ROI the ROI that stays for its cell."""
    alike = rs.may_be_one_cell(
        pairs.share, pairs.n_joint, pairs.p, pairs["corr"], pairs.overlap, min_share
    )
    two = (pairs.kind_a == "soma") & (pairs.kind_b == "soma")
    link = rs.links(alike, two, pairs.dist_um)
    stays = pd.Series(index=rois.index, dtype=int)
    for e, r in rois.groupby("exp_id"):
        at = {int(v): i for i, v in enumerate(r.roi)}
        q = pairs[link & (pairs.exp_id == e).to_numpy()]
        rank = rs.rank_rois(r.kind, r.p_soma, r.snr_event)
        best = rs.one_per_cell(rank, q.roi_a.map(at), q.roi_b.map(at))
        stays[r.index] = r.roi.to_numpy()[best]
    return alike, link, stays.astype(int)


def sweep(rois: pd.DataFrame, pairs: pd.DataFrame) -> pd.DataFrame:
    """The selection with every value of SWEEP, in the recordings of the analysis."""
    rois, pairs = rois[rois.exclude == 0], pairs[pairs.exclude == 0]
    somata = rois[rois.kind == "soma"]
    far = (pairs.kind_a == "soma") & (pairs.kind_b == "soma") & (pairs.dist_um > rs.FAR_UM)
    rows = []
    for s in SWEEP:
        alike, _, stays = select(rois, pairs, s)
        q = pairs[alike & far.to_numpy()]
        kept = rois[stays == rois.roi]
        rows.append(
            dict(
                min_share=s,
                **{k: int((kept.kind == k).sum()) for k in rs.KINDS},
                total=len(kept),
                somata_alike_with_a_far_soma=rs.matched_share(
                    somata.exp_id + ":" + somata.roi.astype(str),
                    q.exp_id + ":" + q.roi_a.astype(str),
                    q.exp_id + ":" + q.roi_b.astype(str),
                ),
            )
        )
    return pd.DataFrame(rows)


def report(rois: pd.DataFrame, pairs: pd.DataFrame) -> dict:
    """Numbers of the recordings in the analysis, for the page and the README."""
    r, q = rois[rois.exclude == 0], pairs[pairs.exclude == 0]
    kind_of = r.set_index(["exp_id", "roi"]).kind
    gone = r[~r.stays]
    into = kind_of.loc[list(zip(gone.exp_id, gone.stays_roi, strict=True))].to_numpy()
    two = q[(q.kind_a == "soma") & (q.kind_b == "soma")]
    return {
        "recordings": int(r.exp_id.nunique()),
        "mice": int(r.animal.nunique()),
        "before": {k: int((r.kind == k).sum()) for k in rs.KINDS},
        "stays": {k: int((r.stays & (r.kind == k)).sum()) for k in rs.KINDS},
        "goes_into": {
            k: {m: int(((gone.kind == k).to_numpy() & (into == m)).sum()) for m in rs.KINDS}
            for k in rs.KINDS
        },
        "soma_pairs": {
            "all": len(two),
            "within_soma_um": int((two.dist_um <= rs.SOMA_UM).sum()),
            "one_soma": int(two.link.sum()),
            "alike_further_apart": int((two.alike & ~two.link).sum()),
        },
        "criteria": {
            "window_s": WINDOW_S,
            "min_share": rs.MIN_SHARE,
            "min_joint": rs.MIN_JOINT,
            "min_corr": rs.MIN_CORR,
            "min_overlap": rs.MIN_OVERLAP,
            "soma_um": rs.SOMA_UM,
        },
    }


if __name__ == "__main__":
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    OUT.mkdir(parents=True, exist_ok=True)
    um = pixel_size()
    jobs = [(i, r, um[r["exp_id"]]) for i, r in enumerate(recordings(excluded=True))]
    with ProcessPoolExecutor(workers) as pool:
        parts = list(pool.map(one, jobs))
    rois = pd.concat([p[0] for p in parts], ignore_index=True)
    pairs = pd.concat([p[1] for p in parts], ignore_index=True)
    pairs["alike"], pairs["link"], rois["stays_roi"] = select(rois, pairs)
    rois["stays"] = rois.stays_roi == rois.roi
    rois.to_csv(OUT / "rois.csv", index=False)
    pairs.to_csv(OUT / "pairs.csv", index=False)
    table = sweep(rois, pairs)
    table.to_csv(OUT / "sweep.csv", index=False)
    out = report(rois, pairs)
    (F / "data").mkdir(exist_ok=True)
    (F / "data" / "roi_set.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    print("\nOther values of the share of coincident transients:")
    print(table.to_string(index=False))
    print("\nROIs per recording, before and after:")
    print(rois.groupby("exp_id").stays.agg(["size", "sum"]).T.to_string())
    near = (pairs.kind_a == "soma") & (pairs.kind_b == "soma")
    near &= pairs.alike | (pairs.dist_um <= rs.SOMA_UM)
    print("\nPairs of somata that are alike, or close enough to be one:")
    print(pairs[near].drop(columns=["animal", "kind_a", "kind_b"]).round(3).to_string(index=False))
