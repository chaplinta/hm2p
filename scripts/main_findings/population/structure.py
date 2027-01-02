"""Population structure of the cell bodies: how activity is shared between the simultaneously
imaged cell bodies, in total and beyond what the encoding model explains.

Input: results/main-findings/population/residuals-<exp_id>.npz (population/residuals.py): the
estimated spike rate (CASCADE) and its held-out prediction by the full strict encoding model,
for the counted cell bodies and the control ROIs, in the frames the model used.

Bins. Stretches of ten frames (1.02 to 1.04 s) with at least half their frames used; the bins
are joined end to end. A bin is lit, or moving (movement state 1 or 2), by the majority of its
frames.

Series, per cell and on ranks (``population_stats``): "total", the ranks of the rate, and
"residual", the ranks of the rate with the ranks of the held-out prediction regressed out. A
correlation is the mean product of two series: for "total" the Spearman correlation, for
"residual" the residual correlation after the model. It is not a noise correlation: what the
model lacks (movement of the image in depth, behaviour that is not in the model) stays in it.

Pairs. Cell bodies whose centres are at least 30 pixels apart, as in encoding/shared.py (15 µm
along x, 21 µm along y; half of that in the two recordings of 1114356 made at twice the zoom,
which have one and two cell bodies). That keeps overlapping ROIs out, not neuropil or
out-of-focus signal shared over a longer distance, so the control ROIs are analysed in the
same way and at the same distances.

Measures.
  1, 2  correlation of every pair, total and residual; per recording the median over pairs,
        against the median after one series of each pair is shifted in time (``K_SHIFT``
        circular shifts of at least 60 s that do not keep the phase of the lights).
  3     mean correlation by distance between the centres (µm, from the pixel size in x and in
        y), with a null from exchanging the identities of the cells (``N_SHUFFLE`` times).
  4     in up to ``N_SUB`` random sets of ``N_MATCH`` cell bodies (each two at least 30
        pixels apart), so that recordings with different numbers of cells can be compared.
        Nine and not ten: of the 19 recordings with ten or more cell bodies, 11 have ten that
        are all 30 pixels apart and 17 have nine (the cell bodies lie within about 180 x 120
        of the 224 x 160 pixels of the image, 112 x 113 µm). Per set: the participation
        ratio of the eigenvalues of the correlation matrix, the number of eigenvalues above
        those of ``K_SETS`` copies in which every cell is shifted on its own, and the number
        of shared dimensions at which the prediction of a left-out cell in left-out time
        stops improving (the four folds of the encoding model; the same for one shifted copy
        of each set as its null, columns ``..._shifted``). References in
        ``population_stats.py``.
  5     in the same sets: bins in which more cells have the onset of a calcium event
        than the 99th percentile of the same shifted copies.
Each is computed over all bins and, for the cell bodies, within the bins with the lights on,
the lights off, the mouse still and the mouse moving, with the series ranked again and the
shifts made within those bins. A condition needs ``MIN_BINS`` bins. Nine cells cannot all be
60 s apart in the bins of one condition, so for 4 and 5 the smallest shift between two cells
is the number of bins divided by three times the number of cells, at most 60 s (column
``min_shift``); a condition in which that is under ``MIN_SHIFT_SET`` bins is left out.

Relation to earlier measures. ``celltype_stats.coupling`` (celltype/basic.py) is the rank
correlation of a cell with the mean of all other cell bodies; the median over pairs given here
per cell is its pairwise counterpart, restricted to cells 30 pixels away. ``peer_unique`` of
encoding/shared.py is what all other cells together add to the prediction of a cell beyond the
behaviour; the residual correlation is that shared activity pair by pair, which gives its
dependence on distance and the number of dimensions it has.

Outputs in results/main-findings/population:
  recordings.csv   one row per recording, group of ROIs, series and condition (measures 1 to 3)
  pairs.csv        one row per pair of ROIs, all bins. ``r_plain`` is the Spearman correlation
                   of rate minus prediction, kept as a record of why it is not used
  distance.csv     one row per recording, group, series and bin of distance
  cells.csv        one row per cell body (``exp_id``, ``animal``, ``celltype``, ``roi``):
                   median correlation with the cell bodies at least 30 pixels away, total
                   and residual, over all of them and (``..._matched``) within the sets
  dimension.csv    one row per recording, series and condition (measure 4)
  events.csv       one row per recording and condition (measure 5)
  event-counts.csv share of bins by number of active cells, observed and shifted, all bins
  components-<exp_id>.npz   for the analysis of timescales (branch feat/timescales), for
                   recordings with three or more cell bodies, all bins:
                     rois                                   ROI index in sync.h5
                     loadings_total, loadings_residual      (cells, 3) first three eigenvectors
                                                            of the correlation matrix, unit
                                                            length, sum of loadings positive
                     eigenvalues_total, eigenvalues_residual  all eigenvalues, largest first
                     course_total, course_residual          (bins, 3) series @ loadings
                     bin_t                                  time of each bin (s); bins are not
                                                            contiguous

Usage: PYTHONPATH=src python scripts/main_findings/population/structure.py [workers] [exp_id ...]
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import csv  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402
from collections import defaultdict  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(os.environ.get("HM2P_ROOT", str(Path(__file__).resolve().parents[3])))
sys.path.insert(0, str(ROOT / "scripts" / "main_findings"))
sys.path.insert(0, str(ROOT / "scripts" / "main_findings" / "celltype"))
from basic import binned  # noqa: E402
from population_stats import (  # noqa: E402
    allowed_shifts,
    distance_profile,
    first_peak,
    holdout_scores,
    independent_shifts,
    n_above_null,
    participation_ratio,
    population_events,
    rank_residual,
    rank_z,
    roll_rows,
    shift_corr,
    spaced_subsample,
)

from hm2p.analysis.coupling import pairwise_distances_um  # noqa: E402

OUT = ROOT / "results" / "main-findings" / "population"
MIN_PX = 30.0
EDGES_UM = (15.0, 30.0, 45.0, 60.0, 80.0, 160.0)  # the image is 112 x 113 µm
MIN_SHIFT, TOL_S = 60, 5.0  # bins (about 1 s each); seconds of light phase
K_SHIFT, N_SHUFFLE = 200, 1000
N_MATCH, N_SUB, K_SETS = 9, 20, 200
MIN_SHIFT_SET = 10  # bins: smallest shift between two cells of a set
RANKS = (1, 2, 3, 4, 5)
MIN_BINS = 200
SEED = 20270101
TABLES = ("recordings", "pairs", "distance", "cells", "dimension", "events", "event-counts")


def load_bins(exp_id: str) -> tuple[dict, dict]:
    """The stored arrays of a recording and everything in 1 s bins (rows: cells or ROIs)."""
    d = dict(np.load(OUT / f"residuals-{exp_id}.npz"))
    k = max(1, int(round(float(d["fps"]))))
    frames, n = d["frames"], int(d["n_frames"])
    good = np.zeros(n, dtype=bool)
    good[frames] = True

    def to_bins(v: np.ndarray) -> np.ndarray:  # (frames used, columns) -> (columns, bins)
        full = np.zeros((v.shape[1], n))
        full[:, frames] = v.T
        if not v.shape[1]:
            return np.zeros((0, n // k))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # bins without a used frame
            return binned(full, good, k)

    meta = to_bins(np.column_stack([d["t"], d["light"], d["state"] > 0, d["fold"]]).astype(float))
    keep = np.isfinite(meta[0]) & (meta[3] == np.round(meta[3]))
    b = dict(
        t=meta[0][keep],
        light=meta[1][keep],
        moving=meta[2][keep],
        fold=meta[3][keep].astype(int),
        bin_s=k / float(d["fps"]),
    )
    for name, key in (
        ("y", "observed"),
        ("mu", "predicted"),
        ("yc", "control_observed"),
        ("muc", "control_predicted"),
        ("onsets", "onsets"),
    ):
        b[name] = to_bins(d[key].astype(float))[:, keep]
    b["phase"] = (b["t"] - float(d["cycle_start_s"])) % float(d["period_s"])
    return d, b


def series(y: np.ndarray, mu: np.ndarray, m: np.ndarray) -> dict:
    """The two series of every cell within the bins ``m``."""
    return {"total": rank_z(y[:, m]), "residual": rank_residual(y[:, m], mu[:, m])}


def pairs_part(exp_id, d, b, masks, rng, out) -> None:
    """Measures 1 to 3 for the cell bodies and the control ROIs, and the components."""
    period = float(d["period_s"])
    groups = {
        "soma": (b["y"], b["mu"], d["rois"], d["xy_px"]),
        "control": (b["yc"], b["muc"], d["control_rois"], d["control_xy_px"]),
    }
    for cond, m in masks.items():
        if m.sum() < MIN_BINS:
            continue
        ok = allowed_shifts(b["phase"][m], period, MIN_SHIFT, TOL_S)
        shifts = rng.choice(np.flatnonzero(ok), min(K_SHIFT, int(ok.sum())), replace=False)
        for group, (y, mu, rois, xy) in groups.items():
            if rois.size < 2 or (group == "control" and cond != "all"):
                continue
            dist_px = pairwise_distances_um(xy, 1.0)
            dist_um = pairwise_distances_um(xy * d["um_per_px"], 1.0)
            i, j = np.triu_indices(rois.size, 1)
            far = dist_px[i, j] >= MIN_PX
            columns, kept = {}, {}
            for sig, z in series(y, mu, m).items():
                c = z @ z.T / z.shape[1]
                r, null = c[i, j], shift_corr(z, shifts)[:, i, j]
                row = dict(
                    exp_id=exp_id,
                    group=group,
                    signal=sig,
                    condition=cond,
                    cells=rois.size,
                    pairs=int(far.sum()),
                    bins=int(m.sum()),
                    zero_share=float((y[:, m] == 0).mean()),
                )
                if far.any():
                    null_median = np.median(null[:, far], axis=1)
                    row.update(
                        r_median=float(np.median(r[far])),
                        r_mean=float(r[far].mean()),
                        r_q25=float(np.percentile(r[far], 25)),
                        r_q75=float(np.percentile(r[far], 75)),
                        null_median=float(null_median.mean()),
                        null_lo=float(np.percentile(null_median, 2.5)),
                        null_hi=float(np.percentile(null_median, 97.5)),
                        p=float(
                            (1 + (null_median >= np.median(r[far])).sum()) / (1 + len(shifts))
                        ),
                    )
                if cond == "all":
                    columns[f"r_{sig}"] = r
                    columns[f"null_{sig}"] = null.mean(axis=0)
                    columns[f"null_sd_{sig}"] = null.std(axis=0)
                    prof = distance_profile(
                        c, np.where(dist_px >= MIN_PX, dist_um, np.nan), EDGES_UM, N_SHUFFLE, rng
                    )
                    if np.isfinite(prof["rho"]):
                        beyond = np.abs(prof["null_rho"]) >= abs(prof["rho"])
                        row.update(
                            rho_distance=prof["rho"],
                            p_distance=float((1 + beyond.sum()) / (1 + N_SHUFFLE)),
                        )
                    key = dict(exp_id=exp_id, group=group, signal=sig)
                    out["distance"].append(
                        dict(
                            **key,
                            um_from=0.0,
                            um_to=np.nan,
                            under_30_px=True,
                            pairs=int((~far).sum()),
                            r_mean=float(r[~far].mean()) if (~far).any() else np.nan,
                        )
                    )
                    for q in range(len(EDGES_UM) - 1):
                        nm = prof["null_mean"][:, q]
                        some = np.isfinite(nm).any()
                        out["distance"].append(
                            dict(
                                **key,
                                um_from=EDGES_UM[q],
                                um_to=EDGES_UM[q + 1],
                                under_30_px=False,
                                pairs=int(prof["n"][q]),
                                r_mean=prof["mean"][q],
                                null_mean=float(np.nanmean(nm)) if some else np.nan,
                                null_lo=float(np.nanpercentile(nm, 2.5)) if some else np.nan,
                                null_hi=float(np.nanpercentile(nm, 97.5)) if some else np.nan,
                            )
                        )
                    kept[sig] = (c, z)
                out["recordings"].append(row)
            if cond != "all":
                continue
            plain = rank_z(y - mu)
            out["pairs"].append(
                pd.DataFrame(
                    dict(
                        exp_id=exp_id,
                        group=group,
                        roi_i=rois[i],
                        roi_j=rois[j],
                        dist_px=dist_px[i, j],
                        dist_um=dist_um[i, j],
                        far=far,
                        **columns,
                        r_plain=(plain @ plain.T / plain.shape[1])[i, j],
                    )
                )
            )
            if group != "soma":
                continue
            apart = dist_px >= MIN_PX
            cell = dict(exp_id=exp_id, roi=rois, others=apart.sum(axis=1))
            saved = dict(rois=rois, bin_t=b["t"])
            for sig, (c, z) in kept.items():
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)  # a cell without others
                    cell[f"median_{sig}"] = np.nanmedian(np.where(apart, c, np.nan), axis=1)
                w, v = np.linalg.eigh(c)
                v = v[:, ::-1][:, :3]
                v = v * np.where(v.sum(axis=0) < 0, -1.0, 1.0)
                saved[f"loadings_{sig}"] = v
                saved[f"eigenvalues_{sig}"] = w[::-1]
                saved[f"course_{sig}"] = z.T @ v
            out["cells"].append(pd.DataFrame(cell))
            if rois.size >= 3:
                np.savez_compressed(OUT / f"components-{exp_id}.npz", **saved)


def matched_part(exp_id, d, b, masks, rng, out) -> None:
    """Measures 4 and 5 in sets of ``N_MATCH`` cell bodies, and the median correlation of a
    cell with the nine others of its set."""
    rois = d["rois"]
    dist_px = pairwise_distances_um(d["xy_px"], 1.0) if rois.size else np.zeros((0, 0))
    subs = {}
    for _ in range(N_SUB if rois.size > N_MATCH else 1):
        s = spaced_subsample(dist_px, N_MATCH, MIN_PX, rng) if rois.size >= N_MATCH else None
        if s is not None:
            subs[tuple(s)] = s
    subs = list(subs.values())
    if not subs:
        return
    off = ~np.eye(N_MATCH, dtype=bool)
    per_cell = {sig: defaultdict(list) for sig in ("total", "residual")}
    for cond, m in masks.items():
        nb = int(m.sum())
        min_shift = min(MIN_SHIFT, nb // (3 * N_MATCH))
        if nb < MIN_BINS or min_shift < MIN_SHIFT_SET:
            continue
        ok = allowed_shifts(b["phase"][m], float(d["period_s"]), min_shift, TOL_S)
        z = series(b["y"], b["mu"], m)
        active = b["onsets"][:, m] > 0
        acc = defaultdict(list)
        try:
            for sub in subs:
                sets = np.array([independent_shifts(N_MATCH, ok, rng) for _ in range(K_SETS)])
                for sig in ("total", "residual"):
                    zs = z[sig][sub]
                    c = zs @ zs.T / nb
                    eig = np.linalg.eigvalsh(c)[::-1]
                    null = np.array(
                        [
                            np.linalg.eigvalsh(np.cov(roll_rows(zs, s), bias=True))[::-1]
                            for s in sets
                        ]
                    )
                    acc[sig, "pr"].append(participation_ratio(eig))
                    acc[sig, "pr_null"].append(np.mean([participation_ratio(e) for e in null]))
                    acc[sig, "eig1"].append(eig[0])
                    acc[sig, "eig1_null95"].append(np.percentile(null[:, 0], 95))
                    acc[sig, "dims_shift"].append(n_above_null(eig, null))
                    if cond == "all":
                        scores = holdout_scores(zs, b["fold"][m], RANKS)
                        acc[sig, "scores"].append(scores)
                        acc[sig, "dims_holdout"].append(first_peak(scores))
                        shifted = holdout_scores(roll_rows(zs, sets[0]), b["fold"][m], RANKS)
                        acc[sig, "score_1_shifted"].append(shifted[0])
                        acc[sig, "dims_holdout_shifted"].append(first_peak(shifted))
                        with_others = np.median(c[off].reshape(N_MATCH, -1), axis=1)
                        for cell, v in zip(sub, with_others, strict=True):
                            per_cell[sig][int(cell)].append(v)
                ev = population_events(active[sub], sets)
                acc["ev", "share"].append(ev["event"].mean())
                acc["ev", "null_share"].append(ev["null_share"].mean())
                acc["ev", "threshold"].append(ev["threshold"])
                acc["ev", "active"].append(active[sub].mean())
                if ev["event"].any():
                    acc["ev", "size"].append(ev["count"][ev["event"]].mean())
                if cond == "all":
                    grid = np.arange(N_MATCH + 2)
                    acc["ev", "hist"].append(np.histogram(ev["count"], grid)[0] / nb)
                    acc["ev", "null_hist"].append(
                        np.histogram(ev["null_count"], grid)[0] / ev["null_count"].size
                    )
        except ValueError as err:  # no set of shifts in the bins of this condition
            print(f"{exp_id} {cond}: {err}", flush=True)
            continue
        key = dict(
            exp_id=exp_id,
            condition=cond,
            cells=rois.size,
            set_size=N_MATCH,
            sets=len(subs),
            bins=nb,
        )
        for sig in ("total", "residual"):
            row = dict(**key, signal=sig, min_shift=min_shift)
            for name in (
                "pr",
                "pr_null",
                "eig1",
                "eig1_null95",
                "dims_shift",
                "dims_holdout",
                "dims_holdout_shifted",
                "score_1_shifted",
            ):
                if acc[sig, name]:
                    row[name] = float(np.mean(acc[sig, name]))
            if acc[sig, "scores"]:
                for k, v in zip(RANKS, np.mean(acc[sig, "scores"], axis=0), strict=True):
                    row[f"score_{k}"] = float(v)
            out["dimension"].append(row)
        per_min = 60.0 / b["bin_s"]
        out["events"].append(
            dict(
                **key,
                min_shift=min_shift,
                threshold=float(np.mean(acc["ev", "threshold"])),
                active_share=float(np.mean(acc["ev", "active"])),
                event_share=float(np.mean(acc["ev", "share"])),
                null_share=float(np.mean(acc["ev", "null_share"])),
                events_per_min=float(np.mean(acc["ev", "share"]) * per_min),
                null_per_min=float(np.mean(acc["ev", "null_share"]) * per_min),
                cells_in_event=float(np.mean(acc["ev", "size"])) if acc["ev", "size"] else np.nan,
            )
        )
        if cond == "all":
            out["event-counts"].append(
                pd.DataFrame(
                    dict(
                        exp_id=exp_id,
                        active_cells=np.arange(N_MATCH + 1),
                        share_of_bins=np.mean(acc["ev", "hist"], axis=0),
                        share_shifted=np.mean(acc["ev", "null_hist"], axis=0),
                    )
                )
            )
    if per_cell["total"]:
        cells = sorted(per_cell["total"])
        out["matched"].append(
            pd.DataFrame(
                dict(
                    exp_id=exp_id,
                    roi=rois[cells],
                    sets=[len(per_cell["total"][c]) for c in cells],
                    median_total_matched=[np.mean(per_cell["total"][c]) for c in cells],
                    median_residual_matched=[np.mean(per_cell["residual"][c]) for c in cells],
                )
            )
        )


def one(job: tuple[int, str]) -> dict | None:
    index, exp_id = job
    t0 = time.time()
    try:
        d, b = load_bins(exp_id)
        rng = np.random.default_rng([SEED, index])
        masks = {
            "all": np.ones(b["t"].size, dtype=bool),
            "light": b["light"] > 0.5,
            "dark": b["light"] < 0.5,
            "still": b["moving"] < 0.5,
            "moving": b["moving"] > 0.5,
        }
        out = defaultdict(list)
        pairs_part(exp_id, d, b, masks, rng, out)
        matched_part(exp_id, d, b, masks, rng, out)
    except Exception as err:  # one recording must not stop the others
        print(f"FAILED {exp_id}: {type(err).__name__}: {err}", flush=True)
        return None
    print(
        f"{exp_id}: {d['rois'].size} cell bodies, {d['control_rois'].size} control ROIs, "
        f"{b['t'].size} bins, {time.time() - t0:.0f} s",
        flush=True,
    )
    return dict(out)


def main() -> None:
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    every = [
        r["exp_id"]
        for r in csv.DictReader(open(ROOT / "metadata" / "imaging" / "experiments.csv", newline=""))
        if r["exclude"] != "1"
    ]
    celltype = {
        r["animal_id"]: r["celltype"]
        for r in csv.DictReader(open(ROOT / "metadata" / "imaging" / "animals.csv", newline=""))
    }
    jobs = [(i, e) for i, e in enumerate(every) if not sys.argv[2:] or e in sys.argv[2:]]
    with ProcessPoolExecutor(workers) as pool:
        res = [r for r in pool.map(one, jobs) if r is not None]
    tag = "" if len(jobs) == len(every) else "some-"

    def table(name: str) -> pd.DataFrame:
        parts = [x for r in res for x in r.get(name, [])]
        if parts and isinstance(parts[0], dict):
            return pd.DataFrame(parts)
        return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()

    for name in TABLES:
        t = table(name)
        if name == "cells" and len(t):
            if len(table("matched")):
                t = t.merge(table("matched"), on=["exp_id", "roi"], how="left")
            t.insert(1, "animal", t.exp_id.str.split("_").str[-1])
            t.insert(2, "celltype", t.animal.map(celltype))
        t.to_csv(OUT / f"{tag}{name}.csv", index=False)
    print(f"{len(res)} of {len(jobs)} recordings", flush=True)


if __name__ == "__main__":
    main()
