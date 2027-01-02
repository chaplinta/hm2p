"""Two extensions of the encoding model of the cell bodies: the activity of the other cells as a
predictor, and tuning shapes that the cells share.

1. Other cells. The activity of a cell is predicted, on held-out blocks of time, from
     beh    drift and the behavioural regressors of the strict design (encoding/pilot.py)
     peer   drift and the activity of the other cell bodies of the recording in the same frame
     both   all of these
   The other cells are those whose centre is at least ``MIN_PEER_PX`` pixels away (a cell body
   has a radius of about 8 pixels), so that light scattered from a neighbour does not count;
   a cell needs ``MIN_PEERS`` of them. Their activity enters as ``log(1 + activity / mean)``
   (``encoding_stats.peer_regressors``). ``both`` against ``beh`` is what the other cells add
   to the behaviour: activity shared between cells that none of the measured variables
   explains. ``both`` against ``peer`` is what the behaviour adds to the other cells. Each is
   tested per cell with the signed-rank test over blocks of held-out time of encoding/cells.py
   (``encoding_stats.block_gains``, ``signed_rank_p``). The share of the variance and of the
   deviance of held-out activity is given for each model. Activity that cells share can come
   from common input, from behaviour that was not measured, and from anything that changes
   the brightness of the whole image together.

   Check (``data`` = "other"): the cell bodies of another mouse are predicted, frame for frame,
   from the behaviour and the cell bodies of this recording. The two mice share only the
   schedule of the lights, so what the cells of one add to the prediction of the other, beyond
   the behaviour and the lights as a regressor, is what the common light schedule alone
   produces.

2. Shared shapes. The behavioural model is fitted to every cell with the same columns in every
   recording. For each fold, the coefficients of all cells of all recordings, fitted without
   that fold, are reduced to the ``K`` patterns they share most
   (``encoding_stats.shared_shapes``), and every cell is fitted again with those ``K``
   patterns as its only behavioural regressors, so that a cell is described by ``K`` weights
   on shapes learned from all cells (ridge strength chosen per recording from ``RANK_ALPHAS`` by
   the mean held-out gain, as for the separate models). The held-out fold is then predicted. If a few shared
   shapes predict as well as the separate model of each cell, the cells differ in how much
   they follow each shape, not in the shapes.

Outputs in results/main-findings/encoding: ``shared-rois.csv`` (part 1, one row per cell body,
signal and data), ``shared-rank.csv`` (part 2, one row per cell body, signal and K),
``shared-shapes-{signal}.npz`` (the shapes from the mean of the folds, and the columns of each
group of regressors), ``shared-recordings.csv``. Jobs are saved under ``shared-parts/``. Local.

Usage: PYTHONPATH=src python scripts/main_findings/encoding/shared.py [workers] [exp_id ...]
"""

from __future__ import annotations

import csv
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cells import partners  # noqa: E402
from pilot import (  # noqa: E402  (sets the thread limits and the module path first)
    AN,
    FIBRE,
    OUT,
    ROOT,
    USED,
    VARIABLES,
    columns,
    design,
    sync_path,
)

import h5py  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from encoding_stats import (  # noqa: E402
    bits_per_unit,
    block_gains,
    cv_predict,
    explained_variance,
    fit_poisson_ridge,
    light_blocks,
    peer_regressors,
    poisson_deviance,
    poisson_loglik,
    shared_shapes,
    signed_rank_p,
)
from roi_groups import read_groups  # noqa: E402
from scipy import sparse  # noqa: E402
from signals import load_signals  # noqa: E402

ALL = VARIABLES["strict"]
S2P = ROOT / "results" / "stage1" / "full-2026-12-18"
PARTS = OUT / "shared-parts"
DEFAULT_ALPHA = {"spikes": 1e-3, "events": 1e-2}
MIN_PEER_PX, MIN_PEERS = 30.0, 3
BINS_S = (0.0, 1.0, 5.0, 30.0)
RANKS = (1, 2, 3, 5, 8, 12, 20)
RANK_ALPHAS = (1e-4, 1e-3, 1e-2, 1e-1)  # ridge strengths tried for the weights on the shapes


def chosen_alpha() -> dict:
    """Ridge strength of the strict design per recording and signal, from the run on all frames."""
    path = OUT / "all-recordings.csv"
    if not path.exists():
        return {}
    r = pd.read_csv(path)
    r = r[r.design == "strict"]
    return {(e, s): float(a) for e, s, a in zip(r.exp_id, r.signal, r.alpha, strict=True)}


def centres(exp_id: str, rois: np.ndarray, raw_head: np.ndarray) -> np.ndarray:
    """Centre of each ROI in the image (x, y), from the Suite2p run whose traces are in sync.h5."""
    q = exp_id.split("_")
    plane = S2P / f"sub-{q[-1]}" / f"ses-{q[0]}T{q[1]}{q[2]}{q[3]}" / "suite2p" / "plane0"
    stored = np.load(plane / "F.npy", mmap_mode="r")
    if not np.allclose(stored[:3, :2000], raw_head):
        raise ValueError(f"{exp_id}: the stored Suite2p run is not that of sync.h5")
    stat = np.load(plane / "stat.npy", allow_pickle=True)
    return np.array([[stat[i]["med"][1], stat[i]["med"][0]] for i in rois], dtype=float)


def load(exp_id: str, signal: str):
    """Regressors with the same columns in every recording, activity of the cell bodies, extras."""
    x, cols, idx, fold = design(exp_id, "strict", min_column=0)
    x = sparse.csr_matrix(x)
    with h5py.File(sync_path(exp_id)) as h:
        kind = read_groups(h)
        rois = np.flatnonzero(kind == "soma")
        fps = float(1.0 / np.median(np.diff(h["frame_times"][:])))
        block = light_blocks(h["light_on"][:])[idx]
        y_all = np.maximum(np.nan_to_num(load_signals(h, ROOT, exp_id, rois)[signal]), 0.0)
        raw_head = h["F_raw"][:3, :2000]
    return x, cols, idx, fold, block, rois, fps, y_all, raw_head


def peers_models(x, full, drift, y, peers, near, fold, alpha, fits_beh):
    """Held-out log rate of every cell from the other cells, and from behaviour and other cells."""
    n, n_roi = y.shape
    eta_peer, eta_both = np.full((n, n_roi), np.nan), np.full((n, n_roi), np.nan)
    xd, xf = x[:, drift].toarray(), x[:, full].tocsr()
    for i in range(n_roi):
        sel = np.flatnonzero(~near[i])
        if sel.size < MIN_PEERS:
            continue
        p = peers[:, sel]
        eta_peer[:, i] = cv_predict(np.column_stack([xd, p]), y[:, [i]], fold, alpha)[0][:, 0]
        start = [(b[[i]], np.vstack([w[:, [i]], np.zeros((sel.size, 1))])) for b, w in fits_beh]
        eta_both[:, i] = cv_predict(
            sparse.hstack([xf, sparse.csr_matrix(p)], format="csr"),
            y[:, [i]],
            fold,
            alpha,
            start=start,
        )[0][:, 0]
    return eta_peer, eta_both


def compare(target, x, cols, fold, block, peers, near, alpha) -> tuple[dict, dict, list]:
    """The three models of a set of target cells: gains with p values, held-out log rates, fits."""
    full, drift = columns(cols, ALL), columns(cols, ())
    activity = target.sum(axis=0)
    eta_beh, fits = cv_predict(x[:, full], target, fold, alpha)
    eta_null, _ = cv_predict(x[:, drift], target, fold, alpha)
    eta_peer, eta_both = peers_models(x, full, drift, target, peers, near, fold, alpha, fits)
    has = np.isfinite(eta_both).all(axis=0)
    eta = {"null": eta_null, "beh": eta_beh, "peer": eta_peer, "both": eta_both}
    eta = {k: np.where(np.isfinite(e), e, 0.0) for k, e in eta.items()}
    ll = {k: poisson_loglik(target, e) for k, e in eta.items()}
    row = dict(activity=activity)
    for name, a, b in (
        ("beh", "beh", "null"),
        ("peer", "peer", "null"),
        ("both", "both", "null"),
        ("peer_unique", "both", "beh"),
        ("beh_unique", "both", "peer"),
    ):
        ok = has if name != "beh" else np.ones(has.size, bool)
        p = signed_rank_p(block_gains(target, eta[a], eta[b], block))
        row[f"gain_{name}"] = np.where(ok, bits_per_unit(ll[a], ll[b], activity), np.nan)
        row[f"p_{name}"] = np.where(ok, p, np.nan)
    eta = {k: np.where(has[None, :] | (k in ("null", "beh")), e, np.nan) for k, e in eta.items()}
    return row, eta, fits


def stage_a(args: tuple[tuple[str, str, str], dict]) -> dict | None:
    """Part 1 for one recording and signal; saves the table and the coefficients of the folds."""
    (exp_id, signal, other), alphas = args
    part = PARTS / f"{exp_id}-{signal}"
    if part.with_suffix(".csv").exists() and part.with_suffix(".npz").exists():
        return pd.read_csv(part.with_suffix(".info.csv")).iloc[0].to_dict()
    try:
        t0 = time.time()
        alpha = alphas.get((exp_id, signal), DEFAULT_ALPHA[signal])
        x, cols, idx, fold, block, rois, fps, y_all, raw_head = load(exp_id, signal)
        y = y_all[:, idx].T
        full, drift = columns(cols, ALL), columns(cols, ())
        beh = np.setdiff1d(full, drift)
        xy = centres(exp_id, rois, raw_head)
        near = np.linalg.norm(xy[:, None] - xy[None, :], axis=2) < MIN_PEER_PX
        peers = peer_regressors(y)
        animal = exp_id.split("_")[-1]
        base = dict(
            exp_id=exp_id,
            animal=animal,
            celltype=AN[animal],
            fibre=FIBRE[exp_id],
            signal=signal,
            alpha=alpha,
        )
        # ---- the cells of the recording
        row, eta, fits = compare(y, x, cols, fold, block, peers, near, alpha)
        coefs = np.stack([w[np.searchsorted(full, beh)] for _, w in fits])
        eta_mean, _ = cv_predict(np.zeros((x.shape[0], 0)), y, fold, alpha)
        d_mean = poisson_deviance(y, eta_mean)
        for name in ("beh", "peer", "both"):
            e = eta[name]
            ok = np.isfinite(e).all(axis=0)
            e0 = np.where(ok[None, :], np.nan_to_num(e), 0.0)
            with np.errstate(invalid="ignore", divide="ignore"):
                dev = 1 - poisson_deviance(y, e0) / d_mean
            row[f"dev_{name}"] = np.where(ok & (d_mean > 0), dev, np.nan)
            for sec in BINS_S:
                k = max(1, int(round(sec * fps)))
                row[f"ev_{name}_{sec:g}"] = np.where(
                    ok, explained_variance(y, np.exp(e0), k), np.nan
                )
        tables = [
            pd.DataFrame(
                dict(
                    **base,
                    roi=rois,
                    data="real",
                    activity_from=exp_id,
                    n_peers=(~near).sum(axis=1),
                    **row,
                )
            )
        ]
        # ---- check: the cell bodies of another mouse predicted from this recording
        with h5py.File(sync_path(other)) as h:
            other_rois = np.flatnonzero(read_groups(h) == "soma")
            other_all = np.maximum(
                np.nan_to_num(load_signals(h, ROOT, other, other_rois)[signal]), 0.0
            )
        ok = idx < other_all.shape[1]
        row, _, _ = compare(
            other_all[:, idx[ok]].T,
            x[ok],
            cols,
            fold[ok],
            block[ok],
            peers[ok],
            np.zeros((other_rois.size, rois.size), bool),
            alpha,
        )
        tables.append(
            pd.DataFrame(
                dict(
                    **base,
                    roi=other_rois,
                    data="other",
                    activity_from=other,
                    n_peers=rois.size,
                    **row,
                )
            )
        )
        PARTS.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            part.with_suffix(".npz"),
            coefs=coefs,
            rois=rois,
            activity=y.sum(axis=0),
            **{f"cols_{v}": np.searchsorted(beh, cols[v]) for v in ALL},
        )
        info = dict(
            exp_id=exp_id,
            signal=signal,
            alpha=alpha,
            fps=round(fps, 3),
            frames=int(x.shape[0]),
            blocks=int(np.unique(block).size),
            rois=int(rois.size),
            with_peers=int(((~near).sum(axis=1) >= MIN_PEERS).sum()),
            behaviour_columns=int(beh.size),
            other=other,
            seconds=round(time.time() - t0, 1),
        )
        pd.DataFrame([info]).to_csv(part.with_suffix(".info.csv"), index=False)
        pd.concat(tables, ignore_index=True).to_csv(part.with_suffix(".csv"), index=False)
        print(info, flush=True)
        return info
    except Exception as err:  # one recording must not stop the others
        print(f"FAILED {exp_id} {signal}: {type(err).__name__}: {err}", flush=True)
        return None


def stage_c(args: tuple[tuple[str, str], dict]) -> pd.DataFrame | None:
    """Part 2 for one recording and signal: every cell fitted with K shared shapes.

    The gain is taken over the same drift-only model as in part 1 (same ridge strength), so that
    the two can be compared cell by cell.
    """
    (exp_id, signal), alphas = args
    try:
        shapes = np.load(OUT / f"shared-shapes-{signal}.npz")["by_fold"]  # (folds, columns, K)
        x, cols, idx, fold, _, rois, fps, y_all, _ = load(exp_id, signal)
        y = y_all[:, idx].T
        full, drift = columns(cols, ALL), columns(cols, ())
        xb, xd = x[:, np.setdiff1d(full, drift)].tocsr(), x[:, drift].toarray()
        activity = y.sum(axis=0)
        eta_null, _ = cv_predict(xd, y, fold, alphas.get((exp_id, signal), DEFAULT_ALPHA[signal]))
        ll_null = poisson_loglik(y, eta_null)
        k5 = max(1, int(round(5.0 * fps)))
        out = []
        for rank in RANKS:
            best = None
            for alpha in RANK_ALPHAS:  # chosen as for the separate models: mean held-out gain
                eta = np.full(y.shape, np.nan)
                for k in range(shapes.shape[0]):
                    z = np.column_stack([xd, xb @ shapes[k][:, :rank]])
                    train, test = fold != k, fold == k
                    b, w, _ = fit_poisson_ridge(z[train], y[train], alpha)
                    eta[test] = b[None, :] + z[test] @ w
                gain = bits_per_unit(poisson_loglik(y, eta), ll_null, activity)
                score = float(np.nanmean(gain))
                if best is None or score > best[0]:
                    best = (score, alpha, gain, eta)
            _, alpha, gain, eta = best
            out.append(
                pd.DataFrame(
                    dict(
                        exp_id=exp_id,
                        animal=exp_id.split("_")[-1],
                        roi=rois,
                        signal=signal,
                        rank=rank,
                        alpha=alpha,
                        gain=gain,
                        ev_5=explained_variance(y, np.exp(eta), k5),
                    )
                )
            )
        return pd.concat(out, ignore_index=True)
    except Exception as err:
        print(f"FAILED rank {exp_id} {signal}: {type(err).__name__}: {err}", flush=True)
        return None


def main() -> None:
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    exps = tuple(sys.argv[2:]) or tuple(
        r["exp_id"]
        for r in csv.DictReader(open(ROOT / "metadata" / "imaging" / "experiments.csv", newline=""))
        if r["exclude"] != "1"
    )
    alphas = chosen_alpha()
    every = tuple(
        r["exp_id"]
        for r in csv.DictReader(open(ROOT / "metadata" / "imaging" / "experiments.csv", newline=""))
        if r["exclude"] != "1"
    )
    other = partners(every)
    jobs = [(e, s) for e in exps for s in USED]
    with ProcessPoolExecutor(workers) as pool:
        infos = [
            i
            for i in pool.map(stage_a, [((e, s, other[e]), alphas) for e, s in jobs])
            if i is not None
        ]
    done = [(i["exp_id"], i["signal"]) for i in infos]
    pd.DataFrame(infos).to_csv(OUT / "shared-recordings.csv", index=False)
    pd.concat(
        [pd.read_csv(PARTS / f"{e}-{s}.csv", dtype={"animal": str}) for e, s in done],
        ignore_index=True,
    ).to_csv(OUT / "shared-rois.csv", index=False)
    # ---- the shapes the cells share, per fold from the fits without that fold
    for s in USED:
        parts = [np.load(PARTS / f"{e}-{sig}.npz") for e, sig in done if sig == s]
        coefs = np.concatenate([p["coefs"] for p in parts], axis=2)  # (folds, columns, cells)
        by_fold = np.stack([shared_shapes(c, max(RANKS))[0] for c in coefs])
        mean_shapes, values = shared_shapes(coefs.mean(axis=0), max(RANKS))
        np.savez_compressed(
            OUT / f"shared-shapes-{s}.npz",
            by_fold=by_fold,
            shapes=mean_shapes,
            singular_values=values,
            n_cells=coefs.shape[2],
            **{k: parts[0][k] for k in parts[0].files if k.startswith("cols_")},
        )
    with ProcessPoolExecutor(workers) as pool:
        ranks = [r for r in pool.map(stage_c, [(j, alphas) for j in done]) if r is not None]
    pd.concat(ranks, ignore_index=True).to_csv(OUT / "shared-rank.csv", index=False)
    print(f"{len(done)} of {len(jobs)} jobs; {len(ranks)} with shared shapes", flush=True)


if __name__ == "__main__":
    main()
