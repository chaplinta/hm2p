"""Encoding-model pilot: what does the activity of an ROI depend on, with the rest held?

One Poisson model per ROI predicts its activity in every imaging frame from six groups of
regressors at once, so that a variable is credited only with what the others cannot explain:

  turn     signed turning speed of the head over about 0.4 s (positive: to the left)
  heading  head direction in the frame of the maze
  place    the maze square of the head
  walls    distance to the nearest wall straight ahead, to either side and behind
  speed    speed of the head, and the movement state (still, on the spot, travelling)
  light    room lights on or off

Each continuous variable enters through a few overlapping bumps (``hm2p.analysis.encoding``), so
the shape of its curve is not assumed. A slow drift over the recording is in every model and is
not scored. The fit is a ridge-penalised Poisson regression (``encoding_stats.fit_poisson_ridge``);
one ridge strength per recording and signal is chosen from ``ALPHAS`` by the held-out
log-likelihood of the full model over the cell bodies.

Scoring. The recording is cut into blocks of two light cycles, assigned in turn to ``N_FOLDS``
folds; frames within ``GAP_S`` of a block boundary are left out. A model is fitted without one
fold and its log-likelihood is taken on that fold, for every fold. Per ROI, in bits per unit of
activity (expected spike, or frame inside a calcium event):

  gain_full    full model against drift alone
  unique_<v>   full model against the full model without v: what v adds when it comes last
  alone_<v>    drift and v against drift alone: what v explains on its own

Check. The same procedure on activity shifted against the behaviour by half the frames used
(``data`` = "shifted") gives the values to expect when nothing is encoded.

Two designs. "square": place is the maze square. "strict": place is a quarter of a maze square,
and a seventh group ``conj`` holds one regressor for every maze square and compass quadrant of
the heading. The distance to a wall is a function of where the head is and which way it faces,
so in the first design the walls can stand in for position within a square and for a
preference for a heading in one place; in the strict design both are given to the model
directly, and what the walls still add is what follows the layout of the walls across the
maze. ``alone_<v>`` is computed in the first design only.

The comparison of nested models on held-out data follows Hardcastle et al. 2017. "A
Multiplexed, Heterogeneous, and Adaptive Code for Navigation in Medial Entorhinal Cortex."
Neuron 94:375-387. doi:10.1016/j.neuron.2017.03.025

ROIs: counted cell bodies and control ROIs (``roi_groups.py``). Frames: not bad, head in a maze
square, head direction and movement state known; frames in which the mouse is still are kept,
with the movement state as a regressor. Pilot on four recordings, one per fibre type and cell
type. Local, read-only.

Outputs in results/main-findings/encoding: ``pilot-rois.csv`` (one row per ROI, signal, design
and data), ``pilot-recordings.csv`` (``all-...`` for the run on every recording), and ``coef-{exp_id}-{signal}-{design}.npz`` (the full model
fitted to all folds, with the columns of each group).

Usage: PYTHONPATH=src python scripts/main_findings/encoding/pilot.py [workers] [exp_id ... | all]

Without recordings the four of the pilot are run and the tables are named ``pilot-...``; with
``all``, every recording of the analysis, named ``all-...``. Each job (recording, signal, design)
is saved under ``parts/`` when it finishes and is read from there by a later run.
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "2")

import csv  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

import h5py  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import sparse  # noqa: E402

ROOT = Path(os.environ.get("HM2P_ROOT", str(Path(__file__).resolve().parents[3])))
sys.path.insert(0, str(ROOT / "scripts" / "main_findings"))
sys.path.insert(0, str(ROOT / "scripts" / "main_findings" / "egocentric"))
from compute import CELLS, MAZE, WALLS, load_behaviour, sync_path  # noqa: E402
from encoding_stats import (  # noqa: E402
    bits_per_unit,
    block_folds,
    cv_loglik,
    fit_poisson_ridge,
)
from roi_groups import read_groups  # noqa: E402
from signals import load_signals  # noqa: E402
from turning_stats import turning_speed  # noqa: E402

from hm2p.analysis import egocentric as ego  # noqa: E402
from hm2p.analysis.encoding import circular_basis, linear_basis, onehot_basis  # noqa: E402

OUT = ROOT / "results" / "main-findings" / "encoding"
RECORDINGS = (
    "20220411_16_45_08_1116663",  # Penk+, SFB
    "20221004_10_42_58_1118023",  # Penk+, TFB
    "20220531_11_06_13_1117217",  # Penk-negative CamKII+, SFB
    "20221115_13_27_42_1118213",  # Penk-negative CamKII+, TFB
)
USED = ("spikes", "events")
GROUPS = ("soma", "control")
VARIABLES = {
    "square": ("turn", "heading", "place", "walls", "speed", "light"),
    "strict": ("turn", "heading", "place", "conj", "walls", "speed", "light"),
}
N_FOLDS, GAP_S = 4, 5.0
ALPHAS = (1e-4, 1e-3, 1e-2, 1e-1)
MIN_COLUMN = 20.0  # a regressor that is non-zero in fewer frames than this is left out
K_TURN, TURN_MAX = 2, 200.0  # frames either side; deg/s
RAYS = (0.0, 90.0, 180.0, 270.0)  # relative to the heading
WALL_MAX, SPEED_MAX = 3.0, 30.0  # maze squares; cm/s
DRIFT_S = 300.0  # one drift bump per five minutes
AN = {
    r["animal_id"]: r["celltype"]
    for r in csv.DictReader(open(ROOT / "metadata" / "imaging" / "animals.csv", newline=""))
}
FIBRE = {
    r["exp_id"]: r["fibre"]
    for r in csv.DictReader(open(ROOT / "metadata" / "imaging" / "experiments.csv", newline=""))
}


def design(
    exp_id: str, variant: str, min_column: float = MIN_COLUMN
) -> tuple[sparse.csr_matrix | np.ndarray, dict, np.ndarray, np.ndarray]:
    """Regressors of a recording: matrix (frames used, columns), columns per group, frames, fold.

    A regressor that is non-zero in fewer than ``min_column`` frames is left out; with 0 every
    recording gets the same columns.
    """
    b = load_behaviour(exp_id)
    with h5py.File(sync_path(exp_id)) as h:
        hd = h["hd_deg"][:].astype(float)
    t = b["t"]
    turn = turning_speed(hd, t, K_TURN)
    fold = block_folds(t, b["light"], N_FOLDS, GAP_S)
    use = (
        ~b["bad"]
        & (b["square"] >= 0)
        & np.isfinite(b["heading"])
        & np.isfinite(turn)
        & np.isfinite(b["speed"])
        & np.isin(b["state"], (0, 1, 2))
        & (fold >= 0)
    )
    idx = np.flatnonzero(use)
    rays = ego.ray_wall_distances(b["px"][idx], b["py"][idx], b["heading"][idx], WALLS, RAYS)
    rays = np.where(np.isfinite(rays), np.minimum(rays, WALL_MAX), WALL_MAX)
    n_drift = max(3, int(round((t[-1] - t[0]) / DRIFT_S)) + 1)
    blocks = {
        "drift": linear_basis(t[idx], n_drift, (float(t[0]), float(t[-1]))),
        "turn": linear_basis(np.clip(turn[idx], -TURN_MAX, TURN_MAX), 7, (-TURN_MAX, TURN_MAX)),
        "heading": circular_basis(b["heading"][idx], 8),
        "place": onehot_basis(b["square"][idx], len(MAZE.cell_list)),
        "conj": None,
        "walls": np.column_stack(
            [linear_basis(rays[:, k], 4, (0.0, WALL_MAX)) for k in range(len(RAYS))]
        ),
        "speed": np.column_stack(
            [
                linear_basis(
                    np.log1p(np.clip(b["speed"][idx], 0, SPEED_MAX)), 5, (0.0, np.log1p(SPEED_MAX))
                ),
                onehot_basis(b["state"][idx].astype(int), 3),
            ]
        ),
        "light": b["light"][idx].astype(float)[:, None],
    }
    if variant == "strict":
        sq = b["square"][idx].astype(np.int64)
        quarter = (b["px"][idx] - CELLS[sq, 0] >= 0.5) + 2 * (b["py"][idx] - CELLS[sq, 1] >= 0.5)
        quadrant = np.floor(((b["heading"][idx] + 45.0) % 360.0) / 90.0).astype(np.int64) % 4
        blocks["place"] = onehot_basis(sq * 4 + quarter, 4 * len(MAZE.cell_list))
        blocks["conj"] = onehot_basis(sq * 4 + quadrant, 4 * len(MAZE.cell_list))
    cols, start, kept = {}, 0, []
    for name, m in blocks.items():
        if m is None:
            continue
        m = m[:, (m != 0).sum(axis=0) >= min_column]
        cols[name] = np.arange(start, start + m.shape[1])
        start += m.shape[1]
        kept.append(m)
    x = np.column_stack(kept)
    # with a few hundred mostly empty columns the sparse fit is the faster one
    return (sparse.csr_matrix(x) if x.shape[1] > 120 else x), cols, idx, fold[idx]


def columns(cols: dict, names) -> np.ndarray:
    """Columns of the drift and of the named groups, in the order of the design matrix."""
    return np.sort(np.concatenate([cols["drift"], *[cols[n] for n in names]]))


def sub_start(fits: list, full: np.ndarray, keep: np.ndarray) -> list:
    """Fits of the full model cut down to the columns ``keep``, as a start for a smaller model."""
    pos = np.searchsorted(full, keep)
    return [(b, w[pos]) for b, w in fits]


def one(job: tuple[str, str, str]) -> tuple[pd.DataFrame, dict]:
    exp_id, signal, variant = job
    variables = VARIABLES[variant]
    t0 = time.time()
    x, cols, idx, fold = design(exp_id, variant)
    with h5py.File(sync_path(exp_id)) as h:
        kind = read_groups(h)
        rois = np.flatnonzero(np.isin(kind, GROUPS))
        y_all = load_signals(h, ROOT, exp_id, rois)[signal][:, idx].T  # (frames, rois)
    y_all = np.maximum(np.nan_to_num(y_all), 0.0)
    soma = kind[rois] == "soma"
    full = columns(cols, variables)
    null = columns(cols, ())
    # ---- ridge strength: held-out log-likelihood of the full model over the cell bodies
    tried = {}
    for alpha in ALPHAS:
        ll, fits = cv_loglik(x[:, full], y_all, fold, alpha)
        tried[alpha] = (ll, fits, float(np.nanmean(bits_per_unit(ll, 0.0, y_all.sum(0))[soma])))
    alpha = max(tried, key=lambda a: tried[a][2])
    out = []
    for data in ("real", "shifted"):
        y = y_all if data == "real" else np.roll(y_all, y_all.shape[0] // 2, axis=0)
        activity = y.sum(axis=0)
        if data == "real":
            ll_full, fits_full = tried[alpha][:2]
        else:
            ll_full, fits_full = cv_loglik(x[:, full], y, fold, alpha)
        ll_null, _ = cv_loglik(x[:, null], y, fold, alpha)
        row = dict(
            ll_null=ll_null, ll_full=ll_full, gain_full=bits_per_unit(ll_full, ll_null, activity)
        )
        for v in variables:
            keep = columns(cols, [u for u in variables if u != v])
            ll, _ = cv_loglik(x[:, keep], y, fold, alpha, start=sub_start(fits_full, full, keep))
            row[f"unique_{v}"] = bits_per_unit(ll_full, ll, activity)
            if data == "real" and variant == "square":
                ll, _ = cv_loglik(x[:, columns(cols, [v])], y, fold, alpha)
                row[f"alone_{v}"] = bits_per_unit(ll, ll_null, activity)
        out.append(
            pd.DataFrame(
                dict(
                    exp_id=exp_id,
                    animal=exp_id.split("_")[-1],
                    celltype=AN[exp_id.split("_")[-1]],
                    fibre=FIBRE[exp_id],
                    roi=rois,
                    group=kind[rois],
                    signal=signal,
                    design=variant,
                    data=data,
                    alpha=alpha,
                    frames=x.shape[0],
                    activity=activity,
                    **row,
                )
            )
        )
    # ---- the full model on all folds, for the curves
    b, w, ok = fit_poisson_ridge(x[:, full], y_all, alpha)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        OUT / f"coef-{exp_id}-{signal}-{variant}.npz",
        intercept=b,
        coef=w,
        converged=ok,
        rois=rois,
        group=kind[rois],
        **{f"cols_{k}": np.searchsorted(full, v) for k, v in cols.items()},
    )
    info = dict(
        exp_id=exp_id,
        signal=signal,
        design=variant,
        alpha=alpha,
        frames=int(x.shape[0]),
        columns=int(full.size),
        rois=int(rois.size),
        soma=int(soma.sum()),
        seconds=round(time.time() - t0, 1),
        **{f"mean_bits_alpha_{a}": tried[a][2] for a in ALPHAS},
        **{f"fold_{k}": int((fold == k).sum()) for k in range(N_FOLDS)},
    )
    table = pd.concat(out, ignore_index=True)
    (OUT / "parts").mkdir(parents=True, exist_ok=True)
    table.to_csv(part_path(job, "csv"), index=False)
    pd.DataFrame([info]).to_csv(part_path(job, "info.csv"), index=False)
    print(info, flush=True)
    return table, info


def part_path(job: tuple[str, str, str], ext: str) -> Path:
    """Where the result of one job is kept, so that a long run can be taken up again."""
    return OUT / "parts" / f"{job[0]}-{job[1]}-{job[2]}.{ext}"


def run(job: tuple[str, str, str]) -> tuple[pd.DataFrame, dict] | None:
    """One job, read from its saved result if there is one; None if it fails."""
    if part_path(job, "csv").exists() and part_path(job, "info.csv").exists():
        info = pd.read_csv(part_path(job, "info.csv")).iloc[0].to_dict()
        return pd.read_csv(part_path(job, "csv"), dtype={"animal": str}), info
    try:
        return one(job)
    except Exception as err:  # one recording must not stop the others
        print(f"FAILED {job}: {type(err).__name__}: {err}", flush=True)
        return None


def main() -> None:
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    exps, name = tuple(sys.argv[2:]) or RECORDINGS, "pilot"
    if exps == ("all",):
        name = "all"
        exps = tuple(
            r["exp_id"]
            for r in csv.DictReader(open(ROOT / "metadata" / "imaging" / "experiments.csv", newline=""))
            if r["exclude"] != "1"
        )
    jobs = [(e, s, v) for v in VARIABLES for e in exps for s in USED]
    OUT.mkdir(parents=True, exist_ok=True)
    if workers > 1:
        with ProcessPoolExecutor(workers) as pool:
            res = list(pool.map(run, jobs))
    else:
        res = [run(j) for j in jobs]
    res = [r for r in res if r is not None]
    pd.concat([r[0] for r in res], ignore_index=True).to_csv(OUT / f"{name}-rois.csv", index=False)
    pd.DataFrame([r[1] for r in res]).to_csv(OUT / f"{name}-recordings.csv", index=False)
    print(f"{len(res)} of {len(jobs)} jobs", flush=True)


if __name__ == "__main__":
    main()
