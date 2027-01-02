"""The encoding model of every cell body: which variables improve the prediction on held-out
time, how much of the activity the model accounts for, and the light test.

The strict design of encoding/pilot.py and the ridge strength that run chose per recording and
signal. Counted cell bodies only: every cell is tested on its own held-out activity, and no
other group of ROIs serves as a reference.

Test. A model is fitted without one fold and predicts that fold. The gain of model a over
model b in held-out log-likelihood is summed within each block of two light cycles (about
fifteen per recording) and tested per cell with a one-sided Wilcoxon signed-rank test across
the blocks (``encoding_stats.block_gains``, ``signed_rank_p``), as in the nested-model
comparison of Hardcastle et al. 2017 (reference in ``encoding_stats.py``):

  full          all groups of regressors against drift alone
  beh           all groups against drift and the lights: what the behaviour adds to the lights
  unique_<v>    the full model against the full model without group v

A first version tested the alignment of the activity with the prediction against circular
shifts of the activity. On activity paired with the behaviour of another mouse it passed about
10 % of the cells at p < 0.05, because activity and prediction both vary more with the lights
on and early in a session and a shift breaks that; the test over blocks does not assume an
even spread over the recording.

Check of the test (``data`` = "other"). The model of a recording is fitted to the activity of
the cell bodies of another mouse, frame for frame. The two mice share only the schedule of
the lights, so ``beh`` and every group but the lights should pass in 5 % of the cells or
fewer; the lights, and with them ``full``, should still pass.

How much is accounted for, on held-out frames, for the full model and for drift alone:
  dev_*     share of the Poisson deviance of a constant rate that the model removes
  ev_*_<k>  share of the variance of the activity averaged over k frames (1 frame, 1 s, 5 s,
            30 s). Activity in single frames is mostly unpredictable; averaged over seconds it
            shows how much of the slower course of the activity follows the behaviour.

Light test.
  within   the model fitted and tested on the frames with the lights on alone, and off alone:
           ``unique_<v>_light`` and ``unique_<v>_dark`` with their p values. A variable that
           needs vision adds nothing in the dark.
  between  to the model of all frames (which has the lights as a regressor) a second set of the
           regressors of one group is added that is non-zero only with the lights on, so that
           the curve of the group may differ between light and dark: ``inter_<v>`` with its p
           value. Zero when the curve is the same in both conditions.
Mice are more active with the lights on, so a test in the light has more events to work with.

Outputs in results/main-findings/encoding: ``cells-rois.csv`` (one row per cell body, signal and
data) and ``cells-recordings.csv``; each job is saved under ``cells-parts/``. Local, read-only.

Usage: PYTHONPATH=src python scripts/main_findings/encoding/cells.py [workers] [exp_id ...]
"""

from __future__ import annotations

import csv
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pilot import (  # noqa: E402  (sets the thread limits and the module path first)
    AN,
    FIBRE,
    MIN_COLUMN,
    OUT,
    ROOT,
    USED,
    VARIABLES,
    columns,
    design,
    sub_start,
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
    light_blocks,
    poisson_deviance,
    poisson_loglik,
    signed_rank_p,
)
from roi_groups import read_groups  # noqa: E402
from scipy import sparse  # noqa: E402
from signals import load_signals  # noqa: E402

ALL = VARIABLES["strict"]
TESTED = tuple(v for v in ALL if v != "light")
DEFAULT_ALPHA = {"spikes": 1e-3, "events": 1e-2}
BINS_S = (0.0, 1.0, 5.0, 30.0)  # 0: single frames
PARTS = OUT / "cells-parts"


def chosen_alpha() -> dict:
    """Ridge strength of the strict design per recording and signal, from the run on all frames."""
    path = OUT / "all-recordings.csv"
    if not path.exists():
        return {}
    r = pd.read_csv(path)
    r = r[r.design == "strict"]
    return {(e, s): float(a) for e, s, a in zip(r.exp_id, r.signal, r.alpha, strict=True)}


def gains(x, y, fold, block, cols, variables, alpha, tag="") -> tuple[dict, np.ndarray]:
    """Held-out gain of the full model and of each group when it comes last, with p values.

    Returns the values per ROI (keys end in ``tag``) and the held-out log rate of the full model.
    """
    activity = y.sum(axis=0)
    full, null = columns(cols, variables), columns(cols, ())
    eta_full, fits = cv_predict(x[:, full], y, fold, alpha)
    eta_null, _ = cv_predict(x[:, null], y, fold, alpha)
    ll_full = poisson_loglik(y, eta_full)
    out = {
        f"activity{tag}": activity,
        f"gain_full{tag}": bits_per_unit(ll_full, poisson_loglik(y, eta_null), activity),
        f"p_full{tag}": signed_rank_p(block_gains(y, eta_full, eta_null, block)),
    }
    if "light" in variables:
        eta, _ = cv_predict(x[:, columns(cols, ["light"])], y, fold, alpha)
        out[f"gain_beh{tag}"] = bits_per_unit(ll_full, poisson_loglik(y, eta), activity)
        out[f"p_beh{tag}"] = signed_rank_p(block_gains(y, eta_full, eta, block))
    for v in variables:
        keep = columns(cols, [u for u in variables if u != v])
        eta, _ = cv_predict(x[:, keep], y, fold, alpha, start=sub_start(fits, full, keep))
        out[f"unique_{v}{tag}"] = bits_per_unit(ll_full, poisson_loglik(y, eta), activity)
        out[f"p_{v}{tag}"] = signed_rank_p(block_gains(y, eta_full, eta, block))
    out["_eta_null"], out["_fits"] = eta_null, fits
    return out, eta_full


def soma_activity(exp_id: str, signal: str) -> tuple[np.ndarray, np.ndarray]:
    """ROI numbers and activity (rois, frames) of the cell bodies of a recording."""
    with h5py.File(sync_path(exp_id)) as h:
        rois = np.flatnonzero(read_groups(h) == "soma")
        return rois, np.maximum(np.nan_to_num(load_signals(h, ROOT, exp_id, rois)[signal]), 0.0)


def part_path(job: tuple[str, str, str], ext: str) -> Path:
    return PARTS / f"{job[0]}-{job[1]}.{ext}"


def one(job: tuple[str, str, str], alphas: dict) -> tuple[pd.DataFrame, dict]:
    exp_id, signal, other = job
    t0 = time.time()
    alpha = alphas.get((exp_id, signal), DEFAULT_ALPHA[signal])
    x, cols, idx, fold = design(exp_id, "strict")
    x = sparse.csr_matrix(x)
    lit = np.asarray(x[:, cols["light"]].todense()).ravel() > 0
    with h5py.File(sync_path(exp_id)) as h:
        fps = float(1.0 / np.median(np.diff(h["frame_times"][:])))
        block = light_blocks(h["light_on"][:])[idx]
    rois, y_all = soma_activity(exp_id, signal)
    y = y_all[:, idx].T
    animal = exp_id.split("_")[-1]
    base = dict(
        exp_id=exp_id,
        animal=animal,
        celltype=AN[animal],
        fibre=FIBRE[exp_id],
        signal=signal,
        alpha=alpha,
    )
    # ---- all frames
    row, eta_full = gains(x, y, fold, block, cols, ALL, alpha)
    eta_null, fits = row.pop("_eta_null"), row.pop("_fits")
    eta_mean, _ = cv_predict(np.zeros((x.shape[0], 0)), y, fold, alpha)
    d_mean = poisson_deviance(y, eta_mean)
    with np.errstate(invalid="ignore", divide="ignore"):
        row["dev_full"] = np.where(d_mean > 0, 1 - poisson_deviance(y, eta_full) / d_mean, np.nan)
        row["dev_drift"] = np.where(d_mean > 0, 1 - poisson_deviance(y, eta_null) / d_mean, np.nan)
    for sec in BINS_S:
        k = max(1, int(round(sec * fps)))
        row[f"ev_full_{sec:g}"] = explained_variance(y, np.exp(eta_full), k)
        row[f"ev_drift_{sec:g}"] = explained_variance(y, np.exp(eta_null), k)
    # ---- within one light condition
    for cond, m in (("light", lit), ("dark", ~lit)):
        r, _ = gains(x[m], y[m], fold[m], block[m], cols, TESTED, alpha, f"_{cond}")
        r.pop("_eta_null"), r.pop("_fits")
        row.update(r)
    # ---- between the conditions: a second curve for the lit frames
    full = columns(cols, ALL)
    xb = x[:, full].tocsr()
    ll_full = poisson_loglik(y, eta_full)
    activity = y.sum(axis=0)
    for v in TESTED:
        extra = x[:, cols[v]].multiply(lit[:, None].astype(float)).tocsc()
        extra = extra[:, np.asarray((extra != 0).sum(axis=0)).ravel() >= MIN_COLUMN]
        start = [(b, np.vstack([w, np.zeros((extra.shape[1], w.shape[1]))])) for b, w in fits]
        eta, _ = cv_predict(sparse.hstack([xb, extra], format="csr"), y, fold, alpha, start=start)
        row[f"inter_{v}"] = bits_per_unit(poisson_loglik(y, eta), ll_full, activity)
        row[f"p_inter_{v}"] = signed_rank_p(block_gains(y, eta, eta_full, block))
    tables = [pd.DataFrame(dict(**base, roi=rois, data="real", activity_from=exp_id, **row))]
    # ---- check of the test: the activity of another mouse, frame for frame
    other_rois, other_all = soma_activity(other, signal)
    ok = idx < other_all.shape[1]
    r, _ = gains(x[ok], other_all[:, idx[ok]].T, fold[ok], block[ok], cols, ALL, alpha)
    r.pop("_eta_null"), r.pop("_fits")
    tables.append(
        pd.DataFrame(dict(**base, roi=other_rois, data="other", activity_from=other, **r))
    )
    table = pd.concat(tables, ignore_index=True)
    info = dict(
        exp_id=exp_id,
        signal=signal,
        alpha=alpha,
        fps=round(fps, 3),
        frames=int(x.shape[0]),
        frames_light=int(lit.sum()),
        blocks=int(np.unique(block).size),
        rois=int(rois.size),
        other=other,
        other_rois=int(other_rois.size),
        other_frames=int(ok.sum()),
        seconds=round(time.time() - t0, 1),
    )
    PARTS.mkdir(parents=True, exist_ok=True)
    table.to_csv(part_path(job, "csv"), index=False)
    pd.DataFrame([info]).to_csv(part_path(job, "info.csv"), index=False)
    print(info, flush=True)
    return table, info


def run(args: tuple[tuple[str, str, str], dict]) -> tuple[pd.DataFrame, dict] | None:
    """One job, read from its saved result if there is one; None if it fails."""
    job, alphas = args
    if part_path(job, "csv").exists() and part_path(job, "info.csv").exists():
        info = pd.read_csv(part_path(job, "info.csv")).iloc[0].to_dict()
        return pd.read_csv(part_path(job, "csv"), dtype={"animal": str}), info
    try:
        return one(job, alphas)
    except Exception as err:  # one recording must not stop the others
        print(f"FAILED {job}: {type(err).__name__}: {err}", flush=True)
        return None


def partners(exps: tuple[str, ...]) -> dict:
    """For each recording, the next one in the list that is of another mouse."""
    out = {}
    for i, e in enumerate(exps):
        later = [exps[(i + k) % len(exps)] for k in range(1, len(exps))]
        out[e] = next(o for o in later if o.split("_")[-1] != e.split("_")[-1])
    return out


def main() -> None:
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    every = tuple(
        r["exp_id"]
        for r in csv.DictReader(open(ROOT / "metadata" / "imaging" / "experiments.csv", newline=""))
        if r["exclude"] != "1"
    )
    exps = tuple(sys.argv[2:]) or every
    other = partners(every)
    alphas = chosen_alpha()
    jobs = [((e, s, other[e]), alphas) for e in exps for s in USED]
    if workers > 1:
        with ProcessPoolExecutor(workers) as pool:
            res = list(pool.map(run, jobs))
    else:
        res = [run(j) for j in jobs]
    res = [r for r in res if r is not None]
    name = "cells" if exps == every else "cells-some"
    pd.concat([r[0] for r in res], ignore_index=True).to_csv(OUT / f"{name}-rois.csv", index=False)
    pd.DataFrame([r[1] for r in res]).to_csv(OUT / f"{name}-recordings.csv", index=False)
    print(f"{len(res)} of {len(jobs)} jobs", flush=True)


if __name__ == "__main__":
    main()
