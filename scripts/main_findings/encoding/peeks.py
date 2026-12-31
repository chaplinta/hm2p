"""Do cell bodies respond to peeks, beyond what the rest of the encoding model explains?

A peek is a short look into a maze square with the head, without the body following
(``hm2p.maze.route_measures``; times from behaviour/behaviour.json, made by
behaviour/compute.py). To the full model of encoding/cells.py (turning speed, heading, place,
place by heading, walls around the head, speed and movement, lights) a group of regressors is
added that follows the time from the start of each peek: ``N_BUMPS`` overlapping bumps from
``BEFORE_S`` before to ``AFTER_S`` after it, summed over the peeks. The model with them is
compared with the model without them on held-out blocks of time and tested per cell with the
signed-rank test over blocks (``encoding_stats.block_gains``, ``signed_rank_p``).

``peek_change`` is the mean of the fitted coefficients of the bumps from the start of the peek
to one second after it, from a fit to all frames: the change of the log rate around a peek,
positive when the cell is more active than the rest of the model predicts.

Check (``data`` = "other"): the cell bodies of another mouse, frame for frame, against the peeks
and behaviour of this recording; 5 % or fewer should pass.

Outputs in results/main-findings/encoding: ``peeks-rois.csv`` and ``peeks-recordings.csv``; a
summary is printed, with the two cell types compared per mouse and over cells. Local.

Usage: PYTHONPATH=src python scripts/main_findings/encoding/peeks.py [workers]
"""

from __future__ import annotations

import csv
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cells import ALL, DEFAULT_ALPHA, chosen_alpha, partners, soma_activity  # noqa: E402
from pilot import AN, FIBRE, OUT, ROOT, USED, columns, design, sync_path  # noqa: E402

import h5py  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from cell_level import group_difference_test, share_test  # noqa: E402
from encoding_stats import (  # noqa: E402
    bits_per_unit,
    block_gains,
    cv_predict,
    fit_poisson_ridge,
    light_blocks,
    poisson_loglik,
    signed_rank_p,
)
from mouse_level import stratified_permutation  # noqa: E402
from scipy import sparse  # noqa: E402

from hm2p.analysis.encoding import linear_basis  # noqa: E402

BEFORE_S, AFTER_S, N_BUMPS = 1.0, 2.0, 7
MIN_UNIT, N_BOOT = 5, 2000


def peek_regressors(t: np.ndarray, peeks: np.ndarray) -> np.ndarray:
    """Bumps over the time from each peek, summed over the peeks: (frames, N_BUMPS)."""
    out = np.zeros((t.size, N_BUMPS))
    for p in peeks:
        m = (t >= p - BEFORE_S) & (t <= p + AFTER_S)
        if m.any():
            out[m] += linear_basis(t[m] - p, N_BUMPS, (-BEFORE_S, AFTER_S))
    return out


def test(x, extra, y, fold, block, alpha) -> dict:
    """Gain of the model with the peek regressors over the one without, with its p value."""
    eta0, fits = cv_predict(x, y, fold, alpha)
    start = [(b, np.vstack([w, np.zeros((extra.shape[1], w.shape[1]))])) for b, w in fits]
    eta1, _ = cv_predict(sparse.hstack([x, extra], format="csr"), y, fold, alpha, start=start)
    activity = y.sum(axis=0)
    return dict(
        activity=activity,
        gain_peek=bits_per_unit(poisson_loglik(y, eta1), poisson_loglik(y, eta0), activity),
        p_peek=signed_rank_p(block_gains(y, eta1, eta0, block)),
    )


def one(args: tuple[tuple[str, str, str], dict, list]) -> tuple[pd.DataFrame, dict] | None:
    (exp_id, signal, other), alphas, peeks = args
    try:
        alpha = alphas.get((exp_id, signal), DEFAULT_ALPHA[signal])
        x, cols, idx, fold = design(exp_id, "strict")
        x = sparse.csr_matrix(x)[:, columns(cols, ALL)]
        with h5py.File(sync_path(exp_id)) as h:
            t = h["frame_times"][:].astype(float)
            light = h["light_on"][:].astype(bool)
        block = light_blocks(light)[idx]
        peeks = np.asarray(peeks, dtype=float)
        extra = sparse.csr_matrix(peek_regressors(t[idx], peeks))
        rois, y_all = soma_activity(exp_id, signal)
        y = y_all[:, idx].T
        animal = exp_id.split("_")[-1]
        base = dict(
            exp_id=exp_id, animal=animal, celltype=AN[animal], fibre=FIBRE[exp_id], signal=signal
        )
        row = test(x, extra, y, fold, block, alpha)
        _, w, _ = fit_poisson_ridge(sparse.hstack([x, extra], format="csr"), y, alpha)
        centres = np.linspace(-BEFORE_S, AFTER_S, N_BUMPS)
        row["peek_change"] = w[x.shape[1] :][(centres >= 0) & (centres <= 1.0)].mean(axis=0)
        tables = [pd.DataFrame(dict(**base, roi=rois, data="real", **row))]
        other_rois, other_all = soma_activity(other, signal)
        ok = idx < other_all.shape[1]
        r = test(x[ok], extra[ok], other_all[:, idx[ok]].T, fold[ok], block[ok], alpha)
        tables.append(pd.DataFrame(dict(**base, roi=other_rois, data="other", **r)))
        used = np.isin(np.searchsorted(t, peeks).clip(0, t.size - 1), idx)
        info = dict(
            exp_id=exp_id,
            signal=signal,
            peeks=int(peeks.size),
            peeks_in_frames_used=int(used.sum()),
            peeks_lights_on=int(light[np.searchsorted(t, peeks).clip(0, t.size - 1)].sum()),
            frames_near_a_peek=int((np.asarray(extra.sum(axis=1)).ravel() > 0).sum()),
            rois=int(rois.size),
        )
        return pd.concat(tables, ignore_index=True), info
    except Exception as err:  # one recording must not stop the others
        print(f"FAILED {exp_id} {signal}: {type(err).__name__}: {err}", flush=True)
        return None


def main() -> None:
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    exps = tuple(
        r["exp_id"]
        for r in csv.DictReader(open(ROOT / "metadata" / "experiments.csv", newline=""))
        if r["exclude"] != "1"
    )
    beh = json.load(open(ROOT / "results" / "main-findings" / "behaviour" / "behaviour.json"))
    peeks = {en["exp_id"]: en["summary"]["peeks"]["t"] for en in beh["entries"]}
    other, alphas = partners(exps), chosen_alpha()
    jobs = [((e, s, other[e]), alphas, peeks[e]) for e in exps for s in USED]
    with ProcessPoolExecutor(workers) as pool:
        res = [r for r in pool.map(one, jobs) if r is not None]
    d = pd.concat([r[0] for r in res], ignore_index=True)
    d.to_csv(OUT / "peeks-rois.csv", index=False)
    info = pd.DataFrame([r[1] for r in res])
    info.to_csv(OUT / "peeks-recordings.csv", index=False)
    i = info[info.signal == USED[0]]
    print(
        f"{len(res)} of {len(jobs)} jobs; peeks per recording median {i.peeks.median():.0f} "
        f"({i.peeks.min()} to {i.peeks.max()}), {i.peeks.sum()} in all, {i.peeks_lights_on.sum()} with the lights on"
    )
    d["unit"] = d.animal.astype(str) + "-" + d.fibre
    for s in USED:
        real = d[(d.signal == s) & (d.data == "real") & d.p_peek.notna()]
        chk = d[(d.signal == s) & (d.data == "other") & d.p_peek.notna()]
        t = share_test(real.p_peek < 0.05, real.animal.astype(str), 0.05, n_boot=N_BOOT)
        c = share_test(chk.p_peek < 0.05, chk.animal.astype(str), 0.05, n_boot=N_BOOT)
        per = (real.p_peek < 0.05).groupby(real.unit).agg(["mean", "size"])
        per = per[per["size"] >= MIN_UNIT]
        hit = real[real.p_peek < 0.05]
        print(
            f"{s}: peeks add to the prediction in {100 * t['est']:.1f} % of {t['n_cells']} cell bodies "
            f"({100 * t['lo']:.0f} to {100 * t['hi']:.0f}); units above 5 %: {(per['mean'] > 0.05).sum()}/{len(per)}; "
            f"cells of another mouse {100 * c['est']:.1f} % ({100 * c['lo']:.0f} to {100 * c['hi']:.0f}); "
            f"median gain {real.gain_peek.median():+.4f} bits; of the {len(hit)} that pass, "
            f"{int((hit.peek_change > 0).sum())} are more active around a peek and {int((hit.peek_change < 0).sum())} less"
        )
        flag = (real.p_peek < 0.05).astype(float)
        g = group_difference_test(
            flag, real.animal.astype(str), real.celltype, "nonpenk", n_boot=N_BOOT
        )
        pm = (
            real.assign(v=flag)
            .groupby(["unit", "celltype", "fibre"])
            .v.agg(["mean", "size"])
            .reset_index()
        )
        pm = pm[pm["size"] >= MIN_UNIT]
        m = stratified_permutation(pm["mean"], pm.celltype, pm.fibre, "nonpenk")
        means = flag.groupby(real.celltype).mean()
        print(
            f"   cell types: Penk+ {100 * means['penk']:.1f} %, Penk-negative CamKII+ {100 * means['nonpenk']:.1f} %; "
            f"over cells p {g['p']:.3f}, per mouse p {m['p']:.3f}"
        )


if __name__ == "__main__":
    main()
