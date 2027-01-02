"""Controls made from the recorded cells themselves, in place of rejected ROIs.

Rejected ROIs are never used as a control (rule of 1 January 2027, docs/stats-strategy.md). Each
question they were used for is answered here with the traces of the counted cell bodies, counted
dendrites and rejected ROIs with cell-like events, in all four signals:

  other   Does the test find tuning where there can be none? The activity of each ROI is paired,
          frame for frame, with the behaviour of a recording of another mouse. The activity
          keeps its event numbers, event shape and slow changes; only the relation is broken.
          The share of ROIs that pass is the false positive rate of the test on these data.
          Not used for the effect of light: the light schedule is the same in all mice.
  image   Is it movement of the image? Every trace is regressed on the rigid shifts of the frame,
          their squares and product, the correlation with the reference image and five principal
          components of the non-rigid shifts, at lags of -1, 0 and 1 frame
          (``neighbours/brain_movement.py``), and the measure is repeated on what is left; for
          the rank correlation with speed the regressors are held constant. This also takes
          away true activity that goes with movement, so it errs against an effect.
          ``r2``: share of the variance the regressors account for.
  down    Are the detected events fluctuations of the trace? The detector is run with the same
          settings on dF/F0 turned upside down. A calcium transient only goes up; noise, movement
          and changes of focus go both ways, so the number of downward events estimates the
          number of false upward ones. Dombeck et al. 2007. "Imaging large-scale neural activity
          with cellular resolution in awake, mobile mice." Neuron 56(1):43-57.
          doi:10.1016/j.neuron.2007.08.003
  leak    Is the change with the lights room light on the detector? Such light is added to every
          pixel at once: the raw trace would reach its new level in the first whole frame after
          the switch, and fall as fast when the lights go off. Change of the raw trace, of the
          raw trace of the surround and of dF/F0 in the first two whole frames (``first``) and 3
          to 10 s after the switch (``later``), against the 2 s before it.

``own`` is the same measure on the trace as it is, with the same number of shifts, for the
comparison. Measures: head direction (mean vector length) and place (spatial information) with
N_SHIFTS circular shifts, speed while moving (rank correlation, 0.5 s bins, all shifts of 20 s or
more), and the means over moving, still, lit and dark frames.

Writes controls.csv (ROI x signal), controls-events.csv (a row per ROI) and controls-image.csv
(movement of the image by light and movement, a row per recording) to
results/main-findings/responses. Local, a few minutes.

Usage: PYTHONPATH=src python scripts/main_findings/responses/controls.py
"""

from __future__ import annotations

import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from hm2p.analysis.significance import hd_tuning_significance, place_tuning_significance
from hm2p.analysis.tuning import frames_with_hd, place_bin_edges
from hm2p.calcium.transients import detect_transients_single

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "neighbours"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from brain_movement import S2P, movement_regressors, residualise  # noqa: E402
from recording import OUT, POSITIVE, SIGNALS, load, recordings, scale, sync_path  # noqa: E402
from responses_stats import cond_mean, partial_ranks, rank_shift_test, shift_test  # noqa: E402

N_SHIFTS, SPEED_CM_S, BIN_S, MIN_SHIFT_S, WORKERS = 500, 2.5, 0.5, 20.0, 6


def partner(exp_id: str, every: list[str]) -> str:
    """The next recording in the list that is of another mouse."""
    i = every.index(exp_id)
    later = every[i + 1 :] + every[:i]
    return next(o for o in later if o.split("_")[-1] != exp_id.split("_")[-1])


def measures(sig: dict, b: dict, good: np.ndarray, lift: bool, held=None) -> dict:
    """Tests and condition means of every signal against the behaviour ``b``.

    ``lift``: the traces can be negative, so the lowest value is taken off before the tuning
    measures, as is always done for dF/F0. ``held``: the traces as they were and the regressors
    (frames x k), for the correlation with speed with the regressors held constant.
    """
    n = good.size
    fps, light, state = b["fps"], b["light"][:n], b["state"][:n]
    hd, x, y = (b[k][:n] for k in ("hd", "x_cm", "y_cm"))
    mv = good & (b["speed_stage6"][:n] >= SPEED_CM_S)
    hmask, edges = frames_with_hd(hd, mv), place_bin_edges(x, y, mv, 2.5)
    k = max(1, int(round(BIN_S * fps)))
    nb = n // k

    def coarse(q):
        return q[..., : nb * k].reshape(*q.shape[:-1], nb, k).mean(axis=-1)

    moving, still = good & np.isin(state, (1, 2)), good & (state == 0)
    speed = b["speed"][:n]
    use = coarse((moving & np.isfinite(speed)).astype(float)) > 0.99
    sp = coarse(np.nan_to_num(speed))[use]
    need = int(5 * fps)
    out = {}
    for name in SIGNALS:
        s = sig[name][:, :n]
        r = {"p_hd": [], "p_place": []}
        for i, row in enumerate(s):
            rng = np.random.default_rng(20270101 + i)
            q = row - row[mv].min() if lift or name == "dff" else row
            if not (q[mv] != 0).any():
                r["p_hd"].append(np.nan)
                r["p_place"].append(np.nan)
                continue
            a = hd_tuning_significance(q, hd, hmask, n_shuffles=N_SHIFTS, rng=rng)
            c = place_tuning_significance(
                q, x, y, mv, n_shuffles=N_SHIFTS, bin_size=2.5, smoothing_sigma=1.2,
                min_occupancy_s=0.5, fps=fps, rng=rng, bin_edges=edges,
            )  # fmt: skip
            r["p_hd"].append(a["p_value"])
            r["p_place"].append(c["p_value"])
        least = int(round(MIN_SHIFT_S / BIN_S))
        if held is None:
            r["rho_speed"], r["p_speed"] = rank_shift_test(coarse(s)[:, use], sp, least)
        else:
            z = coarse(held[1][:n].T)[:, use].T
            r["rho_speed"], r["p_speed"] = shift_test(
                partial_ranks(coarse(held[0][name][:, :n])[:, use], z),
                partial_ranks(sp[None], z)[0],
                least,
            )
        for c, m in (
            ("moving", moving), ("still", still), ("light", good & light), ("dark", good & ~light),
            ("light_still", still & light), ("dark_still", still & ~light),
        ):  # fmt: skip
            r[c] = cond_mean(s, m, need)
        out[name] = r
    return out


def one(args) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    exp_id, other = args
    t0 = time.time()
    d, o = load(exp_id), load(other)
    good, light = d["good"], d["light"]
    q = exp_id.split("_")
    plane = S2P / f"sub-{q[4]}" / f"ses-{q[0]}T{q[1]}{q[2]}{q[3]}" / "suite2p" / "plane0"
    with h5py.File(sync_path(exp_id)) as h:
        rois = d["ident"].roi.to_numpy()
        dark_level = float(h.attrs["dark_level"])
        raw = h["F_raw"][:][rois].astype(float)
        ring = h["Fneu_raw"][:][rois].astype(float)
    if not np.allclose(np.load(plane / "F.npy", mmap_mode="r")[rois[:3], :2000], raw[:3, :2000]):
        raise ValueError(f"{exp_id}: the stored registration is not that of sync.h5")
    basic, reg = movement_regressors(np.load(plane / "ops.npy", allow_pickle=True).item())
    # every signal in units of its own mean (dF/F0: SD), so that the means can be compared
    sig = {k: d["sig"][k] / scale(k, d["sig"][k], good)[:, None] for k in SIGNALS}
    sig = {k: np.nan_to_num(v) for k, v in sig.items()}
    rest, r2 = {}, {}
    for k, v in sig.items():
        rest[k], r2[k] = residualise(v, reg, good)
    n = min(good.size, o["good"].size)
    own = measures(sig, d, good, False)
    image = measures(rest, d, good, True, (sig, reg))
    wrong = measures(sig, o, (good[:n] & o["good"][:n]), False)
    rows = []
    for k in SIGNALS:
        r = d["ident"].assign(signal=k, other=other, r2=r2[k])
        for name, m in (("own", own), ("image", image), ("other", wrong)):
            for c, v in m[k].items():
                r[f"{name}_{c}"] = v
        if k in POSITIVE:  # an ROI that is silent in this signal has no value
            cols = [c for c in r if c.startswith(("own_", "image_", "other_"))]
            r.loc[d["sig"][k][:, good].sum(axis=1) == 0, cols] = np.nan
        rows.append(r)

    # ---- downward events
    dff, fps = d["sig"]["dff"], d["fps"]
    state = d["state"]
    conds = {
        "all": good,
        "light": good & light,
        "dark": good & ~light,
        "moving": good & np.isin(state, (1, 2)),
        "still": good & (state == 0),
    }
    ev = d["ident"].copy()
    for name, sign in (("up", 1.0), ("down", -1.0)):
        found = [detect_transients_single(sign * x, fps, bad_frames=~good) for x in dff]
        for c, m in conds.items():
            minutes = m.sum() / fps / 60
            ev[f"{name}_{c}"] = [m[f.peak_frame.astype(int)].sum() / minutes for f in found]
        ev[f"{name}_n"] = [f.peak_frame.size for f in found]
    # ---- speed of the change after a switch of the lights
    raw, ring = raw - dark_level, ring - dark_level
    a, b = int(round(2 * fps)), int(round(3 * fps))
    z = int(round(10 * fps))
    for side, lit in (("on", True), ("off", False)):
        at = np.flatnonzero((light[1:] == lit) & (light[:-1] != lit)) + 1
        at = [s for s in at if s - a >= 0 and s + z < good.size and good[s - a : s + z].all()]
        for name, x, unit in (
            ("raw", raw, raw[:, good].mean(axis=1)),
            ("ring", ring, ring[:, good].mean(axis=1)),
            ("dff", dff, dff[:, good].std(axis=1)),
        ):
            base = np.array([x[:, s - a : s].mean(axis=1) for s in at])
            first = np.array([x[:, s + 1 : s + 3].mean(axis=1) for s in at])
            later = np.array([x[:, s + b : s + z].mean(axis=1) for s in at])
            ok = len(at) >= 3
            ev[f"{side}_{name}_first"] = (first - base).mean(axis=0) / unit if ok else np.nan
            ev[f"{side}_{name}_later"] = (later - base).mean(axis=0) / unit if ok else np.nan
    # ---- movement of the image itself
    off = np.hypot(*(basic[:, :2] - np.median(basic[good, :2], axis=0)).T)
    step = np.r_[0, np.hypot(*np.diff(basic[:, :2], axis=0).T)]
    im = {"exp_id": exp_id, "animal": q[4], "celltype": d["ident"].celltype.iloc[0]}
    for c, m in conds.items():
        im |= {f"offset_{c}": off[m].mean(), f"step_{c}": step[m].mean()}
        im[f"corr_{c}"] = basic[m, 2].mean()
    print(exp_id, "with", other, len(dff), "ROIs", round(time.time() - t0), "s", flush=True)
    return pd.concat(rows), ev, im


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    every = [r["exp_id"] for r in recordings()]
    jobs = [(e, partner(e, every)) for e in every]
    if sys.argv[1:]:  # one recording, to time it; writes nothing
        t, ev, im = one(jobs[int(sys.argv[1])])
        print(t.groupby("signal")[["own_p_hd", "other_p_hd", "image_p_hd"]].agg(
            lambda p: (p.dropna() < 0.05).mean()))  # fmt: skip
        print(ev.select_dtypes("number").mean().round(4).to_string(), im)
        sys.exit()
    with ProcessPoolExecutor(WORKERS) as p:
        res = list(p.map(one, jobs))
    pd.concat([r[0] for r in res], ignore_index=True).to_csv(OUT / "controls.csv", index=False)
    pd.concat([r[1] for r in res], ignore_index=True).to_csv(
        OUT / "controls-events.csv", index=False
    )
    pd.DataFrame([r[2] for r in res]).to_csv(OUT / "controls-image.csv", index=False)
