"""Head direction decoded from all ROIs of a recording at once (first look, not on the page).

ROIs: counted cell bodies, counted dendrites and the rejected ROIs with cell-like calcium events
(``roi_groups.py``), together. Head direction: the heading of the head in the frame of the maze.
Frames: not bad, head in a maze square, heading and movement state known. Folds: blocks of two
light cycles assigned in turn to ``N_FOLDS`` folds, frames within ``GAP_S`` of a block boundary
left out (``encoding_stats.block_folds``). The decoders are those of ``decoding_stats.py``.

Headline decoder: Bayesian, CASCADE spike rate summed over a window of ``K0`` frames (about
1 s) centred on the frame, flat prior, 36 bins of 10 degrees. Beside it a ridge regression onto
the cosine and sine of the heading, its penalty chosen within the training folds. Both are
repeated for other windows and signals. In the Bayesian decoder the scale of an ROI is its
weight; ``stored`` uses the spike rate as stored, ``unit`` divides every ROI by its mean (equal
weights).

Aim 1, accuracy (``analysis`` = "scan", "prior", "class", "size", "shift", "other"):
  median absolute error over the held-out frames, also by light and by movement state
  shift   the heading (and the position label) shifted in time against the activity
  other   the ROIs of a recording of another mouse, frame for frame, against this heading
  prior   the heading decoded from the quarter of the maze square the head is in, without
          activity; and the Bayesian decoder with that distribution as its prior, the weight
          of the likelihood against the prior chosen within the training folds
          (``decoding_stats.nested_gain_decode``), so that it shows what the activity adds to
          the position of the head
  class   each kind of ROI alone, and the control ROIs (rejected, without cell-like events)
  size    random subsets of the ROIs
Aim 2, light against dark ("light"): decoders fitted on the frames of one light condition, with
  the same number of training frames, tested on the held-out frames of both. ``within``: every
  ROI is first divided by its mean in the light condition of the frame (Bayesian) or
  standardised within it (ridge), so that the change of the fluorescence with the room lights
  is not part of the comparison; ``raw``: as stored. The decoded heading of every frame is
  kept, for the course of the error after a switch of the lights (summarise.py).
Aim 3, how the decoding is carried ("drop", "weights", "maze"):
  drop    the ROIs that contribute most removed, against as many removed at random
  weights share of the summed contribution held by the tenth of the ROIs that contribute most
  maze    decoders fitted in the west or the east part of the maze, tested in both

References without activity ("occupancy"): the most frequent heading of the training frames for
every frame. "moving": the headline analyses again with the decoders fitted and tested only on
the frames in which the mouse moves on the spot or travels, because a mouse at rest faces one
way and the activity is lower at rest.

Outputs in results/main-findings/decoding: ``sessions.csv`` (one row per recording, analysis and
setting), ``info.csv``, ``frames-{exp_id}.npz`` (per frame: heading, decoded headings, masks) and
``parts/`` (the table of each recording, reused by a later run). Local, read-only.

Usage: PYTHONPATH=src python scripts/main_findings/decoding/decode.py [workers]
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import csv  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

import h5py  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(os.environ.get("HM2P_ROOT", str(Path(__file__).resolve().parents[3])))
sys.path.insert(0, str(ROOT / "scripts" / "main_findings"))
sys.path.insert(0, str(ROOT / "scripts" / "main_findings" / "egocentric"))
import decoding_stats as ds  # noqa: E402
from compute import CELLS, load_behaviour, sync_path  # noqa: E402
from encoding_stats import block_folds  # noqa: E402
from roi_groups import read_groups  # noqa: E402
from signals import load_signals  # noqa: E402

OUT = ROOT / "results" / "main-findings" / "decoding"
N_FOLDS, GAP_S = 4, 5.0
N_BINS = 36
WINDOWS = (1, 3, 5, 10, 20, 40)  # frames; about 0.1 to 4 s
K0 = 10
ALPHAS = (1e-3, 1e-2, 1e-1, 1.0, 10.0)
CELL_GROUPS = ("soma", "dendrite", "rejected_cell_like")
SIZES = (5, 10, 18, 20, 40, 80, 120)
N_SHIFT, N_SHIFT_LINEAR, N_SHIFT_PRIOR, MIN_SHIFT_S = 100, 30, 20, 60.0
GAINS = (0.0, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0)  # weight of the likelihood against the prior
REPEATS = 20
DROP = (0.05, 0.1, 0.2, 0.4)
AN = {
    r["animal_id"]: r["celltype"]
    for r in csv.DictReader(open(ROOT / "metadata" / "imaging" / "animals.csv", newline=""))
}
EXPS = tuple(
    r["exp_id"]
    for r in csv.DictReader(open(ROOT / "metadata" / "imaging" / "experiments.csv", newline=""))
    if r["exclude"] != "1"
)
CONDS = ("all", "light", "dark", "still", "spot", "travel")


def windowed(trace: np.ndarray, bad: np.ndarray, k: int, positive: bool) -> np.ndarray:
    """(frames, rois) activity as the mean over ``k`` frames, bad frames left out of the mean."""
    x = np.nan_to_num(trace.T.astype(float))
    if positive:
        x = np.maximum(x, 0.0)
    x[bad[: x.shape[0]]] = np.nan
    return ds.window_mean(x, k)


def unit_scale(x: np.ndarray, ok: np.ndarray) -> np.ndarray:
    """Every ROI divided by its mean over the frames used, times the mean of those means."""
    m = np.nanmean(x[ok], axis=0)
    return x / np.where(m > 0, m, np.inf) * np.mean(m)


def within_light(
    x: np.ndarray, ok: np.ndarray, light: np.ndarray, standardise: bool
) -> np.ndarray:
    """Activity with the difference between lights on and off taken out, ROI by ROI.

    Bayesian decoder: every ROI is multiplied, in each light condition, by its overall mean
    over its mean in that condition. Ridge: every ROI is centred and divided by its standard
    deviation within each condition.
    """
    out = x.copy()
    overall = np.nanmean(x[ok], axis=0)
    for cond in (light, ~light):
        m = ok & cond
        mean = np.nanmean(x[m], axis=0)
        if standardise:
            sd = np.nanstd(x[m], axis=0)
            out[cond] = (x[cond] - mean) / np.where(sd > 0, sd, np.inf)
        else:
            out[cond] = x[cond] * (overall / np.where(mean > 0, mean, np.inf))
    return out


def one(job: tuple[int, str]) -> tuple[pd.DataFrame, dict] | None:
    index, exp_id = job
    part = OUT / "parts" / f"{exp_id}.csv"
    if part.exists() and (OUT / f"frames-{exp_id}.npz").exists():
        return pd.read_csv(part), pd.read_csv(OUT / "parts" / f"{exp_id}-info.csv").iloc[
            0
        ].to_dict()
    try:
        t0 = time.time()
        rng = np.random.default_rng(1000 + index)
        b = load_behaviour(exp_id)
        with h5py.File(sync_path(exp_id)) as h:
            groups = read_groups(h)
            sig = load_signals(h, ROOT, exp_id)
        t, light, bad, hd = b["t"], b["light"], b["bad"], b["heading"] % 360.0
        n = t.size
        ok = ~bad & (b["square"] >= 0) & np.isfinite(hd) & np.isin(b["state"], (0, 1, 2))
        fold = block_folds(t, light, N_FOLDS, GAP_S)
        fold[~ok] = -1
        hd = np.where(ok, hd, np.nan)
        sq = np.maximum(b["square"], 0).astype(np.int64)
        quarter = (b["px"] - CELLS[sq, 0] >= 0.5) + 2 * (b["py"] - CELLS[sq, 1] >= 0.5)
        label = np.where(ok, sq * 4 + quarter, -1)
        square = np.where(ok, sq, -1)
        state = b["state"]
        masks = {
            "all": ok,
            "light": ok & light,
            "dark": ok & ~light,
            "still": ok & (state == 0),
            "spot": ok & (state == 1),
            "travel": ok & (state == 2),
        }
        cells = np.flatnonzero(np.isin(groups, CELL_GROUPS))
        kind = groups[cells]
        control = np.flatnonzero(groups == "control")
        animal = exp_id.split("_")[-1]
        base = dict(exp_id=exp_id, animal=animal, celltype=AN[animal])
        rows: list[dict] = []

        def add(analysis: str, value: float, **keys) -> None:
            rows.append(dict(**base, analysis=analysis, value=float(value), **keys))

        def errors(analysis: str, decoded: np.ndarray, **keys) -> None:
            for c in CONDS:
                add(analysis, ds.median_error(decoded, hd, masks[c]), cond=c, **keys)

        # ---------------------------------------------------------------- scan of signals and windows
        x0 = None
        alpha0 = 1.0
        frames = dict(t=t, light=light, heading=hd, ok=ok, fold=fold, state=state, square=square)
        for s in ("spikes", "deconv", "events", "dff"):
            if s not in sig:
                continue
            for k in WINDOWS:
                xw = windowed(sig[s][cells], bad, k, positive=s != "dff")
                if s != "dff":
                    for scale in ("stored", "unit"):
                        xb = (xw if scale == "stored" else unit_scale(xw, ok)) * k
                        r = ds.cv_decode(xb, hd, fold, n_bins=N_BINS)
                        errors(
                            "scan", r["decoded"], signal=s, method="bayes", scale=scale, window=k
                        )
                        if s == "spikes" and k == K0 and scale == "stored":
                            x0 = xb
                            frames["bayes"], frames["bayes_conf"] = r["decoded"], r["confidence"]
                if s in ("spikes", "dff") or k == K0:
                    r = ds.nested_linear_decode(xw, hd, fold, ALPHAS)
                    errors("scan", r["decoded"], signal=s, method="linear", scale="", window=k)
                    if s == "spikes" and k == K0:
                        vals, counts = np.unique(r["alpha"], return_counts=True)
                        alpha0 = float(vals[counts.argmax()])
                        frames["linear"] = r["decoded"]
                        xl0 = xw
        n_rois = x0.shape[1]

        # ---------------------------------------------------------------- shifted in time
        lo = int(round(MIN_SHIFT_S * b["fps"]))
        shifts = np.linspace(lo, n - lo, N_SHIFT).round().astype(int)
        null = ds.shift_errors(x0, hd, fold, shifts, n_bins=N_BINS)
        for v in null:
            add("shift", v, method="bayes", cond="all")
        for s in shifts[:: max(1, N_SHIFT // N_SHIFT_PRIOR)]:
            hd_s, label_s = np.roll(hd, int(s)), np.roll(label, int(s))
            r = ds.cv_decode(x0, hd_s, fold, method="prior", label=label_s, n_bins=N_BINS)
            add(
                "shift",
                ds.median_error(r["decoded"], hd_s),
                method="prior",
                cond="all",
                shift=int(s),
            )
            r = ds.nested_gain_decode(x0, hd_s, fold, label_s, GAINS, n_bins=N_BINS)
            add(
                "shift",
                ds.median_error(r["decoded"], hd_s),
                method="bayes+prior",
                cond="all",
                shift=int(s),
            )
        for v in ds.shift_errors(
            xl0,
            hd,
            fold,
            shifts[:: max(1, N_SHIFT // N_SHIFT_LINEAR)],
            method="linear",
            alpha=alpha0,
        ):
            add("shift", v, method="linear", cond="all")

        # ---------------------------------------------------------------- the position of the head as prior
        for name, lab in (("quarter", label), ("square", square)):
            r = ds.cv_decode(x0, hd, fold, method="prior", label=lab, n_bins=N_BINS)
            errors("prior", r["decoded"], method="prior", label=name)
            if name == "quarter":
                frames["prior"] = r["decoded"]
            r = ds.nested_gain_decode(x0, hd, fold, lab, GAINS, n_bins=N_BINS)
            errors("prior", r["decoded"], method="bayes+prior", label=name)
            add("gain", float(np.mean(r["gain"])), method="bayes+prior", label=name, cond="all")
            add(
                "gain",
                float((r["gain"] > 0).mean()),
                method="folds_with_gain",
                label=name,
                cond="all",
            )
            if name == "quarter":
                frames["bayes_prior"] = r["decoded"]

        # ---------------------------------------------------------------- kinds of ROI
        xc = (
            windowed(sig["spikes"][control], bad, K0, positive=True) * K0 if control.size else None
        )
        for name, x in (
            *((g, x0[:, kind == g]) for g in CELL_GROUPS),
            ("control", xc),
        ):
            if x is None or x.shape[1] < 3:
                continue
            r = ds.cv_decode(x, hd, fold, n_bins=N_BINS)
            add("class", ds.median_error(r["decoded"], hd), rois=name, size=x.shape[1], cond="all")
            if x.shape[1] >= 10:
                e = [
                    ds.median_error(
                        ds.cv_decode(
                            x[:, rng.choice(x.shape[1], 10, replace=False)],
                            hd,
                            fold,
                            n_bins=N_BINS,
                        )["decoded"],
                        hd,
                    )
                    for _ in range(REPEATS)
                ]
                add("class", np.mean(e), rois=name, size=10, cond="all")

        # ---------------------------------------------------------------- number of ROIs
        for size in (*[s for s in SIZES if s < n_rois], n_rois):
            reps = 1 if size == n_rois else REPEATS
            eb, el = [], []
            for _ in range(reps):
                pick = np.sort(rng.choice(n_rois, size, replace=False))
                eb.append(
                    ds.median_error(
                        ds.cv_decode(x0[:, pick], hd, fold, n_bins=N_BINS)["decoded"], hd
                    )
                )
                el.append(
                    ds.median_error(
                        ds.cv_decode(xl0[:, pick], hd, fold, method="linear", alpha=alpha0)[
                            "decoded"
                        ],
                        hd,
                    )
                )
            add("size", np.mean(eb), method="bayes", size=size, cond="all", full=size == n_rois)
            add("size", np.mean(el), method="linear", size=size, cond="all", full=size == n_rois)

        # ---------------------------------------------------------------- ROIs of another mouse
        for other in EXPS:
            if other.split("_")[-1] == animal:
                continue
            with h5py.File(sync_path(other)) as h:
                g = read_groups(h)
                rois = np.flatnonzero(np.isin(g, CELL_GROUPS))
                if rois.size > n_rois:
                    rois = np.sort(rng.choice(rois, n_rois, replace=False))
                trace = h["spikes"][:][rois]
                bad_o = h["bad_frames"][:].astype(bool)
            m = min(n, trace.shape[1])
            xo = np.nan_to_num(windowed(trace[:, :m], bad_o[:m], K0, positive=True)) * K0
            r = ds.cv_decode(xo, hd[:m], fold[:m], n_bins=N_BINS)
            add(
                "other",
                ds.median_error(r["decoded"], hd[:m]),
                method="bayes",
                cond="all",
                other=other,
                size=rois.size,
            )

        # ---------------------------------------------------------------- lights on against off
        n_train = ds.matched_n_train(fold, [masks["light"], masks["dark"]])
        for norm in ("within", "raw"):
            xb = within_light(x0, ok, light, standardise=False) if norm == "within" else x0
            xl = within_light(xl0, ok, light, standardise=True) if norm == "within" else xl0
            for trained in ("light", "dark"):
                r = ds.cv_decode(
                    xb, hd, fold, train=masks[trained], n_train=n_train, seed=index, n_bins=N_BINS
                )
                rl = ds.nested_linear_decode(
                    xl, hd, fold, ALPHAS, train=masks[trained], n_train=n_train, seed=index
                )
                for tested in ("light", "dark"):
                    for method, dec in (("bayes", r["decoded"]), ("linear", rl["decoded"])):
                        add(
                            "light",
                            ds.median_error(dec, hd, masks[tested]),
                            method=method,
                            norm=norm,
                            trained=trained,
                            tested=tested,
                            cond=tested,
                        )
                    add(
                        "light_conf",
                        float(np.nanmean(r["confidence"][masks[tested]])),
                        method="bayes",
                        norm=norm,
                        trained=trained,
                        tested=tested,
                        cond=tested,
                    )
                frames[f"bayes_{trained}_{norm}"] = r["decoded"]
                frames[f"conf_{trained}_{norm}"] = r["confidence"]
                frames[f"linear_{trained}_{norm}"] = rl["decoded"]

        # ---------------------------------------------------------------- which ROIs carry it
        drop = ds.cv_decode_dropping(
            x0, hd, fold, DROP, n_bins=N_BINS, repeats=REPEATS, seed=index
        )
        add("drop", drop["error_all"], removed="none", fraction=0.0, cond="all")
        for f in DROP:
            add("drop", drop["error_top"][f], removed="top", fraction=f, cond="all")
            add("drop", drop["error_random"][f], removed="random", fraction=f, cond="all")
        contribution = drop["contribution"]
        add("weights", ds.top_share(contribution, 0.1), measure="top_share_10", cond="all")
        add("weights", float((contribution > 0).mean()), measure="share_positive", cond="all")
        total = np.maximum(contribution, 0).sum()
        for g in CELL_GROUPS:
            if total > 0 and (kind == g).any():
                add(
                    "weights",
                    float(np.maximum(contribution[kind == g], 0).sum() / total),
                    measure=f"share_of_{g}",
                    cond="all",
                    size=int((kind == g).sum()),
                )
        usable = ok & np.isfinite(xl0).all(axis=1)
        r = np.deg2rad(hd[usable])
        fit = ds.ridge_fit(xl0[usable], np.column_stack([np.cos(r), np.sin(r)]), alpha0)
        add(
            "weights",
            ds.top_share((fit["weights"] ** 2).sum(axis=1), 0.1),
            measure="linear_top_share_10",
            cond="all",
        )

        # ---------------------------------------------------------------- two parts of the maze
        col = CELLS[sq, 0]
        part_masks = {"west": ok & (col <= 2), "east": ok & (col >= 4)}
        n_part = ds.matched_n_train(fold, list(part_masks.values()))
        if n_part >= 500:
            for trained in part_masks:
                r = ds.cv_decode(
                    x0,
                    hd,
                    fold,
                    train=part_masks[trained],
                    n_train=n_part,
                    seed=index,
                    n_bins=N_BINS,
                )
                for tested in part_masks:
                    add(
                        "maze",
                        ds.median_error(r["decoded"], hd, part_masks[tested]),
                        method="bayes",
                        trained=trained,
                        tested=tested,
                        cond="all",
                    )

        # ---------------------------------------------------------------- the headings the mouse takes
        # the same heading for every frame: the most frequent one of the training frames
        r = ds.cv_decode(x0, hd, fold, method="prior", label=np.where(ok, 0, -1), n_bins=N_BINS)
        errors("occupancy", r["decoded"], method="prior")

        # ---------------------------------------------------------------- frames in which the mouse moves
        # A mouse that rests in one place faces one way, and the activity is lower at rest, so
        # that the activity can give the heading through the movement state alone. Here the
        # decoders are fitted and tested on the frames on the spot and travelling only.
        moving = np.isin(state, (1, 2))
        fold_m = np.where(moving, fold, -1)
        if (fold_m >= 0).sum() >= 2000:
            r = ds.cv_decode(x0, hd, fold_m, n_bins=N_BINS)
            frames["bayes_moving"] = r["decoded"]
            add("moving", ds.median_error(r["decoded"], hd), method="bayes", cond="all")
            for c in ("light", "dark"):
                add("moving", ds.median_error(r["decoded"], hd, masks[c]), method="bayes", cond=c)
            rl = ds.nested_linear_decode(xl0, hd, fold_m, ALPHAS)
            add("moving", ds.median_error(rl["decoded"], hd), method="linear", cond="all")
            vals, counts = np.unique(rl["alpha"], return_counts=True)
            for v in ds.shift_errors(x0, hd, fold_m, shifts[::2], n_bins=N_BINS):
                add("moving_shift", v, method="bayes", cond="all")
            for v in ds.shift_errors(
                xl0,
                hd,
                fold_m,
                shifts[:: max(1, N_SHIFT // N_SHIFT_LINEAR)],
                method="linear",
                alpha=float(vals[counts.argmax()]),
            ):
                add("moving_shift", v, method="linear", cond="all")
            r = ds.cv_decode(
                x0, hd, fold_m, method="prior", label=np.where(ok, 0, -1), n_bins=N_BINS
            )
            add("moving", ds.median_error(r["decoded"], hd), method="occupancy", cond="all")
            r = ds.cv_decode(x0, hd, fold_m, method="prior", label=label, n_bins=N_BINS)
            add("moving", ds.median_error(r["decoded"], hd), method="prior", cond="all")
            r = ds.nested_gain_decode(x0, hd, fold_m, label, GAINS, n_bins=N_BINS)
            add("moving", ds.median_error(r["decoded"], hd), method="bayes+prior", cond="all")
            for s in shifts[:: max(1, N_SHIFT // N_SHIFT_PRIOR)]:
                hd_s, label_s = np.roll(hd, int(s)), np.roll(label, int(s))
                r = ds.cv_decode(x0, hd_s, fold_m, method="prior", label=label_s, n_bins=N_BINS)
                add(
                    "moving_shift",
                    ds.median_error(r["decoded"], hd_s),
                    method="prior",
                    cond="all",
                    shift=int(s),
                )
                r = ds.nested_gain_decode(x0, hd_s, fold_m, label_s, GAINS, n_bins=N_BINS)
                add(
                    "moving_shift",
                    ds.median_error(r["decoded"], hd_s),
                    method="bayes+prior",
                    cond="all",
                    shift=int(s),
                )
            for size in (18, 40):
                if size <= n_rois:
                    e = [
                        ds.median_error(
                            ds.cv_decode(
                                x0[:, np.sort(rng.choice(n_rois, size, replace=False))],
                                hd,
                                fold_m,
                                n_bins=N_BINS,
                            )["decoded"],
                            hd,
                        )
                        for _ in range(1 if size == n_rois else REPEATS)
                    ]
                    add("moving", np.mean(e), method="bayes", size=size, cond="size")
            n_m = ds.matched_n_train(fold_m, [masks["light"], masks["dark"]])
            if n_m >= 500:
                xb = within_light(x0, ok & moving, light, standardise=False)
                for trained in ("light", "dark"):
                    r = ds.cv_decode(
                        xb,
                        hd,
                        fold_m,
                        train=masks[trained],
                        n_train=n_m,
                        seed=index,
                        n_bins=N_BINS,
                    )
                    for tested in ("light", "dark"):
                        add(
                            "moving_light",
                            ds.median_error(r["decoded"], hd, masks[tested]),
                            method="bayes",
                            trained=trained,
                            tested=tested,
                            cond=tested,
                        )

        info = dict(
            **base,
            n_rois=n_rois,
            **{f"n_{g}": int((kind == g).sum()) for g in CELL_GROUPS},
            n_control=int(control.size),
            frames=int(n),
            frames_used=int((fold >= 0).sum()),
            frames_light=int((masks["light"] & (fold >= 0)).sum()),
            frames_dark=int((masks["dark"] & (fold >= 0)).sum()),
            frames_moving=int((fold_m >= 0).sum()),
            share_still=float((state[ok] == 0).mean()),
            n_train_light_dark=int(n_train),
            n_train_maze=int(n_part),
            alpha=alpha0,
            fps=b["fps"],
            seconds=round(time.time() - t0, 1),
        )
        table = pd.DataFrame(rows)
        (OUT / "parts").mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            OUT / f"frames-{exp_id}.npz", **frames, contribution=contribution, kind=kind
        )
        pd.DataFrame([info]).to_csv(OUT / "parts" / f"{exp_id}-info.csv", index=False)
        table.to_csv(part, index=False)
        print(
            f"{exp_id}: {n_rois} ROIs, {info['frames_used']} frames, {info['seconds']} s",
            flush=True,
        )
        return table, info
    except Exception as err:  # one recording must not stop the others
        import traceback

        print(
            f"FAILED {exp_id}: {type(err).__name__}: {err}\n{traceback.format_exc()}", flush=True
        )
        return None


def main() -> None:
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    (OUT / "parts").mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(workers) as pool:
        res = [r for r in pool.map(one, list(enumerate(EXPS))) if r is not None]
    pd.concat([r[0] for r in res], ignore_index=True).to_csv(OUT / "sessions.csv", index=False)
    pd.DataFrame([r[1] for r in res]).to_csv(OUT / "info.csv", index=False)
    print(f"{len(res)} of {len(EXPS)} recordings")


if __name__ == "__main__":
    main()
