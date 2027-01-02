"""Activity as a function of speed and turning speed, and around the start and end of movement.

Per ROI (cell bodies, dendrites, rejected ROIs with cell-like events) and signal
(CASCADE spikes, dF/F0, deconvolved dF/F0, calcium events). Every signal is divided by the ROI's
own mean over the good frames, dF/F0 by its standard deviation.

  curves    mean activity in bins of smoothed head speed (SPEED_EDGES; the first bin is the still
            state) and, while the mouse moves, of absolute angular head velocity (AHV_EDGES);
            all frames, lights on, lights off
  score     rank correlation of activity with speed over the moving frames, in bins of 0.5 s,
            with a two-sided p value over circular shifts of 20 s or more; the same with
            absolute angular head velocity, with speed taken out of both (ranks), and for speed
            with angular head velocity taken out. Speed score after Kropff et al. 2015. "Speed
            cells in the medial entorhinal cortex." Nature 523(7561):419-424.
            doi:10.1038/nature14622 (there a Pearson correlation)
  lag       rank correlation of activity with speed at lags of -3 to 3 s, moving frames
  onset     mean activity from 4 s before to 6 s after the start of movement (still for 2 s or
            more, then moving for 2 s or more) and the end of it, lights on and off; and the
            change over the 2 s after against the 2 s before
  rest      activity by the time since the mouse came to a stop (REST_EDGES)
  matched   movement against rest with the behaviour held equal: the mean of four speed bins
            with the same weight, against the frames 1 to 5 s after a stop
  switch    change of activity at the switches of the lights (0.5 to 4 s after against the 2 s
            before) over the switches at which the mouse was still from 2 s before to 4 s after,
            those at which it moved throughout (90 % of the frames), and all

Writes speed.csv (a row per ROI and signal), speed-curves.npz and speed-sessions.csv to
results/main-findings/responses. Local, about two minutes.

Usage: PYTHONPATH=src python scripts/main_findings/responses/speed.py
"""

from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from recording import OUT, SIGNALS, WORKERS, load, recordings, scale  # noqa: E402
from responses_stats import (  # noqa: E402
    bin_means,
    cond_mean,
    rank_residual,
    rank_shift_test,
    state_changes,
    time_in_state,
)

SPEED_EDGES = (1.5, 3.0, 5.0, 8.0, 12.0)  # cm/s; below the first edge or still: bin 0
AHV_EDGES = (10.0, 25.0, 50.0, 100.0, 200.0)  # deg/s
REST_EDGES = (1.0, 2.0, 5.0, 10.0, 30.0)  # s since the stop
MIN_BIN_S, SCORE_BIN_S, MIN_SHIFT_S, HOLD_S = 10.0, 0.5, 20.0, 2.0
ONSET = np.round(np.arange(-4.0, 6.01, 0.1), 2)
LAGS = np.round(np.arange(-3.0, 3.01, 0.1), 2)
CONDS = ("all", "light", "dark")


def coarse(x: np.ndarray, k: int) -> np.ndarray:
    n = x.shape[-1] // k * k
    return x[..., :n].reshape(*x.shape[:-1], -1, k).mean(axis=-1)


def around(x: np.ndarray, frames: np.ndarray, off: np.ndarray, good: np.ndarray):
    """Mean over the given frames of every row of ``x`` at ``frame + off``; (rois, len(off))."""
    f = frames[(frames + off[0] >= 0) & (frames + off[-1] < x.shape[1])]
    f = np.array([i for i in f if good[i + off].all()], dtype=int)
    if f.size == 0:
        return np.full((x.shape[0], off.size), np.nan), 0
    return np.mean([x[:, i + off] for i in f], axis=0), int(f.size)


def one(rec: dict):
    d = load(rec["exp_id"])
    t, fps, good, light, state = (d[k] for k in ("t", "fps", "good", "light", "state"))
    speed, ahv = d["speed"], np.abs(d["ahv"])
    still, moving = good & (state == 0), good & (state > 0)
    sb = np.where(still, 0, np.where(moving, np.maximum(np.digitize(speed, SPEED_EDGES), 1), -1))
    sb = np.where(np.isfinite(speed), sb, -1)
    ab = np.where(moving & np.isfinite(ahv), np.digitize(ahv, AHV_EDGES), -1)
    rest = np.where(still, np.digitize(time_in_state(state > 0, t), REST_EDGES), -1)
    conds = {"all": good, "light": light, "dark": ~light}
    k = int(round(SCORE_BIN_S * fps))
    need = int(MIN_BIN_S * fps)
    mv = coarse((moving & np.isfinite(speed) & np.isfinite(ahv)).astype(float), k) > 0.99
    sp_c, ah_c = coarse(np.nan_to_num(speed), k)[mv], coarse(np.nan_to_num(ahv), k)[mv]
    hold = int(round(HOLD_S * fps))
    off = np.round(ONSET * fps).astype(int)
    ev = {
        "start": state_changes(still, moving, hold),
        "stop": state_changes(moving, still, hold),
    }
    sw = np.flatnonzero(np.diff(light.astype(int)) != 0) + 1
    b2, a05, a4 = int(round(2 * fps)), int(round(0.5 * fps)), int(round(4 * fps))
    sw = np.array(
        [i for i in sw if i - b2 >= 0 and i + a4 < t.size and good[i - b2 : i + a4].all()]
    )
    held = {
        "any": np.ones(len(sw), bool),
        "still": np.array([still[i - b2 : i + a4].all() for i in sw], bool),
        "moving": np.array([moving[i - b2 : i + a4].mean() >= 0.9 for i in sw], bool),
        "begins": np.array(
            [still[i - b2 : i].all() and moving[i : i + a4].any() for i in sw], bool
        ),
    }
    up = light[sw] if len(sw) else np.zeros(0, bool)
    rows, cur = [], {}
    lagk = np.round(LAGS * fps).astype(int)
    for name in SIGNALS:
        x = d["sig"][name]
        z = x / scale(name, x, good)[:, None]
        r = d["ident"].assign(signal=name)
        for c, m in conds.items():
            for var, code, n in (("speed", sb, 6), ("ahv", ab, 6)):
                v, _ = bin_means(z, np.where(m, code, -1), n, need)
                cur[f"{var}_{c}_{name}"] = v
        cur[f"rest_all_{name}"], _ = bin_means(z, rest, 6, need)
        for c in ("light", "dark"):
            cur[f"rest_{c}_{name}"], _ = bin_means(z, np.where(conds[c], rest, -1), 6, need)
            r[f"early_rest_{c}"] = cond_mean(z, np.isin(rest, (1, 2)) & conds[c], need)
            r[f"fast_{c}"] = cur[f"speed_{c}_{name}"][:, 1:5].mean(axis=1)
        r["fast_all"] = cur[f"speed_all_{name}"][:, 1:5].mean(axis=1)
        r["early_rest_all"] = cond_mean(z, np.isin(rest, (1, 2)), need)
        # speed score over moving bins of 0.5 s
        zc = coarse(np.nan_to_num(z), k)[:, mv]
        shift = int(round(MIN_SHIFT_S / SCORE_BIN_S))
        r["rho_speed"], r["p_speed"] = rank_shift_test(zc, sp_c, shift)
        r["rho_ahv"], r["p_ahv"] = rank_shift_test(zc, ah_c, shift)
        za = np.array([rank_residual(q, sp_c) for q in zc])
        r["rho_ahv_given_speed"], r["p_ahv_given_speed"] = rank_shift_test(
            za, rank_residual(ah_c, sp_c), shift
        )
        zs = np.array([rank_residual(q, ah_c) for q in zc])
        r["rho_speed_given_ahv"], r["p_speed_given_ahv"] = rank_shift_test(
            zs, rank_residual(sp_c, ah_c), shift
        )
        lc = coarse(light.astype(float), k)[mv]
        for c, m in (("light", lc > 0.99), ("dark", lc < 0.01)):
            r[f"rho_speed_{c}"], _ = rank_shift_test(zc[:, m], sp_c[m], shift)
        # lag of activity against speed, frames in which the mouse moves
        full = moving & np.isfinite(speed)
        rk = np.zeros_like(z)
        for i, q in enumerate(z):
            y = rankdata(np.nan_to_num(q[full]))
            rk[i, full] = (y - y.mean()) / max(y.std(), 1e-12)
        y = rankdata(speed[full])
        rs = np.zeros(t.size)
        rs[full] = (y - y.mean()) / y.std()
        cc = np.full((len(z), lagk.size), np.nan)
        for j, lag in enumerate(lagk):  # positive: activity after speed
            i0, i1 = max(0, -lag), min(t.size, t.size - lag)
            s_, a_ = slice(i0, i1), slice(i0 + lag, i1 + lag)
            nn = (full[s_] & full[a_]).sum()
            cc[:, j] = (rk[:, a_] @ rs[s_]) / nn
        cc[~np.isfinite(z[:, 0])] = np.nan
        cur[f"lag_all_{name}"] = cc
        for kind, fr in ev.items():
            for c, m in conds.items():
                v, nn = around(z, fr[m[fr]] if fr.size else fr, off, good)
                cur[f"{kind}_{c}_{name}"] = v
                r[f"n_{kind}_{c}"] = nn
                pre, post = (ONSET >= -2) & (ONSET < -0.05), (ONSET > 0.05) & (ONSET <= 2)
                r[f"{kind}_change_{c}"] = v[:, post].mean(axis=1) - v[:, pre].mean(axis=1)
        for h, m in held.items():
            for lab, u in (("on", up), ("off", ~up)):
                f = sw[m & u] if len(sw) else sw
                r[f"n_switch_{lab}_{h}"] = len(f)
                r[f"switch_{lab}_{h}"] = (
                    np.mean(
                        [
                            z[:, i + a05 : i + a4].mean(axis=1) - z[:, i - b2 : i].mean(axis=1)
                            for i in f
                        ],
                        axis=0,
                    )
                    if len(f)
                    else np.nan
                )
        rows.append(r)
    sess = {"exp_id": rec["exp_id"], "minutes": good.sum() / fps / 60}
    for c, m in conds.items():
        for j in range(6):
            sess[f"speed{j}_{c}"] = float((sb[m & good] == j).mean())
            sess[f"rest{j}_{c}"] = float((rest[m & good] == j).mean())
        for kind, fr in ev.items():
            sp, nn = around(speed[None], fr[m[fr]] if fr.size else fr, off, good)
            sess |= {f"n_{kind}_{c}": nn}
            cur[f"{kind}speed_{c}"] = sp
    print(rec["exp_id"], len(rows[0]), "ROIs", {k_: len(v) for k_, v in ev.items()}, flush=True)
    return pd.concat(rows), cur, sess


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(WORKERS) as p:
        res = list(p.map(one, recordings()))
    pd.concat([r[0] for r in res], ignore_index=True).to_csv(OUT / "speed.csv", index=False)
    pd.DataFrame([r[2] for r in res]).to_csv(OUT / "speed-sessions.csv", index=False)
    # rows of every array: the ROIs of the recordings in order, as in speed.csv for one signal;
    # startspeed_* and stopspeed_*: one row per recording
    np.savez_compressed(
        OUT / "speed-curves.npz",
        onset=ONSET,
        lags=LAGS,
        **{k: np.concatenate([r[1][k] for r in res]).astype(np.float32) for k in res[0][1]},
    )
