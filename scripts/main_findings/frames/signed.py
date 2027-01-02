"""Signed direction preferences per ROI, to read the frame scores of ``compute.py``.

A frame score says that a preference repeats between squares, not which way it points. This
script gives the preference itself, for the same frames and labels as ``compute.py``:

* ``maze``: activity while facing away from the centre minus towards it, within a square and
  turn category;
* ``body``: activity during left head turns minus right ones, within a square and facing
  quadrant;
* ``room_ew`` and ``room_sn``: facing east minus west, and south minus north, within a square and
  turn category.

Each difference is taken between two bins of one stratum that both have at least ``MIN_BIN``
frames, and the strata are averaged with the weight n1 * n2 / (n1 + n2). Activity is in units of
the ROI's standard deviation over the frames that are not bad. Conditions: all, the two halves
(alternate light cycles), lights on and off, and the two halves within lights on and within lights
off. The last four give, per frame, how well an ROI's preference repeats with the lights on,
with them off, and between the two; the correlation between on and off divided by the geometric
mean of the two within-condition correlations is the share of the preference that is common to
both. The same time shifts as in ``compute.py`` give a
mean and standard deviation without tuning (``N_SHIFT`` shifts, condition all only).

Output: ``results/main-findings/frames/signed.csv`` and, from ``summarise``, ``signed.log``.
Usage: ``signed.py`` computes, ``signed.py summarise [n_boot]`` reads the table.
"""

from __future__ import annotations

import csv
import sys
from multiprocessing import Pool
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy import sparse, stats

from hm2p.analysis import conjunctive_frame as cf

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cell_level import cell_test  # noqa: E402
from compute import (  # noqa: E402
    LABELS,
    MIN_BIN,
    MIN_SHIFT_S,
    NB,
    NL,
    OUT,
    ROOT,
    SEED,
    TURN_DEG_S,
    facing_quadrant,
    squares,
)
from roi_groups import read_groups  # noqa: E402
from signals import load_signals  # noqa: E402

N_SHIFT = 50
CONDS = ("all", "half0", "half1", "light", "dark", "light0", "light1", "dark0", "dark1")
PREFS = ("maze", "body", "room_ew", "room_sn")
KINDS = ("soma", "dendrite", "control")
SIGNALS = ("spikes", "dff", "deconv", "events", "onsets")


def pair_mean(sa: np.ndarray, na: np.ndarray, sb: np.ndarray, nb: np.ndarray) -> np.ndarray:
    """Weighted mean over strata of rate a minus rate b; sums (rois, strata), frames (strata,)."""
    ok = (na >= MIN_BIN) & (nb >= MIN_BIN)
    if not ok.any():
        return np.full(sa.shape[0], np.nan)
    w = na[ok] * nb[ok] / (na[ok] + nb[ok])
    return ((sa[:, ok] / na[ok] - sb[:, ok] / nb[ok]) * w).sum(axis=1) / w.sum()


def preferences(tot: np.ndarray, n: np.ndarray) -> dict[str, np.ndarray]:
    """The four signed preferences from sums (rois, squares, 4, 3) and frames (squares, 4, 3)."""
    r = tot.shape[0]
    away = (LABELS.root_out == 1)[None, :, :, None]
    back = (LABELS.root_out == 0)[None, :, :, None]
    out = {
        "maze": pair_mean(
            (tot * away).sum(axis=2).reshape(r, -1),
            (n[None] * away).sum(axis=2).ravel(),
            (tot * back).sum(axis=2).reshape(r, -1),
            (n[None] * back).sum(axis=2).ravel(),
        ),
        "body": pair_mean(
            tot[:, :, :, 0].reshape(r, -1),
            n[:, :, 0].ravel(),
            tot[:, :, :, 2].reshape(r, -1),
            n[:, :, 2].ravel(),
        ),
        "room_ew": pair_mean(
            tot[:, :, 0, :].reshape(r, -1),
            n[:, 0, :].ravel(),
            tot[:, :, 2, :].reshape(r, -1),
            n[:, 2, :].ravel(),
        ),
        "room_sn": pair_mean(
            tot[:, :, 1, :].reshape(r, -1),
            n[:, 1, :].ravel(),
            tot[:, :, 3, :].reshape(r, -1),
            n[:, 3, :].ravel(),
        ),
    }
    return out


def run(row: dict) -> pd.DataFrame:
    e = row["exp_id"]
    animal = e.split("_")[-1]
    ses = f"ses-{e[:8]}T{e[9:11]}{e[12:14]}{e[15:17]}"
    rng = np.random.default_rng(SEED)
    with h5py.File(f"{ROOT}/results/main-findings/sync/sub-{animal}/{ses}/sync.h5") as f:
        fps = float(f.attrs["fps_imaging"])
        bad = f["bad_frames"][:].astype(bool)
        state = f["move_state"][:]
        light = f["light_on"][:].astype(bool)
        hd = f["hd_deg"][:].astype(float)
        ahv = f["ahv_deg_s"][:].astype(float)
        hx = f["bp_head_midpoint_x_maze"][:].astype(float)
        hy = f["bp_head_midpoint_y_maze"][:].astype(float)
        types, keep = f["roi_types"][:], f["roi_keep"][:].astype(bool)
        same_cell = read_groups(f) == "same_cell"
        sig = load_signals(f, ROOT, e)
        onset = np.zeros(sig["spikes"].shape)
        of = np.floor(f["transients/onset_frame"][:]).astype(int)
        ok = (of >= 0) & (of < bad.size)
        np.add.at(onset, (f["transients/roi"][:][ok], of[ok]), 1.0)
    sig["onsets"] = onset
    n_roi, n_all = sig["spikes"].shape
    kind = np.where(
        types == 2, "control", np.where(~keep, "dropped", np.where(types == 0, "soma", "dendrite"))
    )
    kind[same_cell] = "dropped"  # one ROI per cell (roi_groups.py)
    _, quad = facing_quadrant(hd)
    sq = squares(hx, hy)
    moving = ~bad & np.isin(state, (1, 2))
    turn = np.where(ahv > TURN_DEG_S, 0, np.where(ahv < -TURN_DEG_S, 2, 1))
    okf = moving & (sq >= 0) & (quad >= 0) & np.isfinite(ahv)
    mz = np.full(n_all, -1, dtype=np.int64)
    mz[okf] = LABELS.root_out[sq[okf], quad[okf]]
    main_bin = np.where(okf & (mz >= 0), sq * NB + quad * 3 + turn, -1)
    par = cf.epoch_parity(light)
    masks = {
        "all": np.ones(n_all, bool),
        "half0": par == 0,
        "half1": par == 1,
        "light": light,
        "dark": ~light,
    }
    for h in (0, 1):  # alternate light cycles within lights on and within lights off
        masks[f"light{h}"], masks[f"dark{h}"] = light & (par == h), ~light & (par == h)
    good = np.flatnonzero(~bad)
    n_good = good.size
    rows_i, cols_i = [], []
    for i, c in enumerate(CONDS):
        b = np.where(masks[c], main_bin, -1)[good]
        r = np.flatnonzero(b >= 0)
        rows_i.append(r)
        cols_i.append(i * NL * NB + b[r])
    r_i, c_i = np.concatenate(rows_i), np.concatenate(cols_i)
    mat = sparse.csr_matrix(
        (np.ones(r_i.size, dtype=np.float32), (r_i, c_i)), shape=(n_good, len(CONDS) * NL * NB)
    )
    counts = np.asarray(mat.sum(axis=0)).ravel().reshape(len(CONDS), NL, 4, 3)
    shifts = rng.integers(int(MIN_SHIFT_S * fps), n_good - int(MIN_SHIFT_S * fps), size=N_SHIFT)
    base = np.arange(n_good)
    out = []
    for name, full in sig.items():
        x = np.nan_to_num(full[:, good]).astype(float)
        mean, sd = x.mean(axis=1), x.std(axis=1)
        z = np.ascontiguousarray(
            ((x - mean[:, None]) / np.where(sd > 0, sd, 1.0)[:, None]).T.astype(np.float32)
        )
        tot = np.asarray(mat.T @ z).T.astype(float).reshape(n_roi, len(CONDS), NL, 4, 3)
        d = {
            "exp_id": e,
            "animal": animal,
            "roi": np.arange(n_roi),
            "kind": kind,
            "signal": name,
            "mean": mean,
            "sd": sd,
        }
        for i, c in enumerate(CONDS):
            for k, v in preferences(tot[:, i], counts[i]).items():
                d[f"{k}_{c}"] = v
        null = {k: np.zeros((N_SHIFT, n_roi)) for k in PREFS}
        for j, sh in enumerate(shifts):
            tn = np.asarray(mat[(base + sh) % n_good][:, : NL * NB].T @ z).T.astype(float)
            for k, v in preferences(tn.reshape(n_roi, NL, 4, 3), counts[0]).items():
                null[k][j] = v
        for k in PREFS:
            d[f"{k}_null"], d[f"{k}_null_sd"] = null[k].mean(axis=0), null[k].std(axis=0)
        out.append(pd.DataFrame(d))
    print(e, flush=True)
    return pd.concat(out, ignore_index=True)


def spearman(v: np.ndarray) -> float:
    return float(stats.spearmanr(v[:, 0], v[:, 1]).statistic)


def summarise(n_boot: int) -> None:
    df = pd.read_csv(OUT / "signed.csv", dtype={"animal": str})
    df = df[df["kind"].isin(KINDS)].copy()
    log = open(OUT / "signed.log", "w")

    def say(*a) -> None:
        print(*a)
        print(*a, file=log, flush=True)

    def ct(v, animals, statistic=np.mean, null_value=0.0) -> str:
        v = np.asarray(v, dtype=float)
        ok = np.isfinite(v) if v.ndim == 1 else np.isfinite(v).all(axis=1)
        r = cell_test(
            v[ok],
            np.asarray(animals)[ok],
            statistic=statistic,
            null_value=null_value,
            n_boot=n_boot,
        )
        return f"{r['est']:+.3f} [{r['lo']:+.3f},{r['hi']:+.3f}]"

    for p in PREFS:
        df[f"{p}_z"] = (df[f"{p}_all"] - df[f"{p}_null"]) / df[f"{p}_null_sd"]
        for c in CONDS:
            # preference with the mean of the ROIs of the same kind in the recording removed
            df[f"{p}_{c}_rel"] = df[f"{p}_{c}"] - df.groupby(["exp_id", "signal", "kind"])[
                f"{p}_{c}"
            ].transform("mean")
    say("units: standard deviations of the ROI's activity. z: against the ROI's own time shifts.")
    say(
        "\n== mean signed preference over ROIs (a common direction), share of ROIs with |z| > 1.96 (5 % expected), spread of z (1 expected)"
    )
    for s in SIGNALS:
        for k in KINDS:
            d = df[(df["signal"] == s) & (df["kind"] == k)]
            txt = []
            for p in PREFS:
                zz = d[f"{p}_z"].replace([np.inf, -np.inf], np.nan)
                txt.append(
                    f"{p} mean {ct(d[f'{p}_all'], d['animal'])} mice+ {(d.groupby('animal')[f'{p}_all'].mean() > 0).sum()}/{d['animal'].nunique()}"
                    f" |z|>1.96 {ct((zz.abs() > 1.96).astype(float).where(zz.notna()), d['animal'], null_value=0.05)} sd(z) {zz.std():.2f}"
                )
            say(f"{s:7s} {k:9s} " + "\n                  ".join(txt))
    say(
        "\n== does an ROI keep its preference? Spearman over ROIs between halves, and between lights on and off"
    )
    say("   raw, and (rel) after removing the mean of the ROIs of the same kind in the recording")
    for s in SIGNALS:
        for k in KINDS:
            d = df[(df["signal"] == s) & (df["kind"] == k)]
            txt = []
            for p in PREFS:
                a = ct(d[[f"{p}_half0", f"{p}_half1"]].to_numpy(), d["animal"], statistic=spearman)
                b = ct(
                    d[[f"{p}_half0_rel", f"{p}_half1_rel"]].to_numpy(),
                    d["animal"],
                    statistic=spearman,
                )
                c = ct(
                    d[[f"{p}_light_rel", f"{p}_dark_rel"]].to_numpy(),
                    d["animal"],
                    statistic=spearman,
                )
                txt.append(f"{p} halves {a} rel {b} | on-off rel {c}")
            say(f"{s:7s} {k:9s} " + "\n                  ".join(txt))
    say(
        "\n== lights on and off: Spearman over ROIs of the preference (recording mean removed) between halves within on,"
    )
    say(
        "   within off, and between on and off (mean of the four pairs of halves); common = between / sqrt(on * off)"
    )

    def light_stats(v: np.ndarray) -> np.ndarray:
        r = lambda a, b: stats.spearmanr(v[:, a], v[:, b]).statistic  # noqa: E731
        on, off = r(0, 1), r(2, 3)
        across = np.mean([r(0, 2), r(0, 3), r(1, 2), r(1, 3)])
        return np.array(
            [
                on,
                off,
                across,
                on - off,
                across / np.sqrt(on * off) if on > 0 and off > 0 else np.nan,
            ]
        )

    for s in SIGNALS:
        for k in KINDS:
            d = df[(df["signal"] == s) & (df["kind"] == k)]
            txt = []
            for p in PREFS:
                v = d[[f"{p}_{c}_rel" for c in ("light0", "light1", "dark0", "dark1")]].to_numpy()
                parts = [
                    ct(v, d["animal"], statistic=lambda x, i=i: float(light_stats(x)[i]))
                    for i in range(5)
                ]
                txt.append(
                    f"{p} on {parts[0]} off {parts[1]} between {parts[2]} on-off {parts[3]} common {parts[4]}"
                )
            say(f"{s:7s} {k:9s} " + "\n                  ".join(txt))
    say(
        "\n== mean signed preference with the lights on and off (a common direction in one condition)"
    )
    for s in SIGNALS:
        for k in KINDS:
            d = df[(df["signal"] == s) & (df["kind"] == k)]
            txt = [
                f"{p} on {ct(d[f'{p}_light'], d['animal'])} off {ct(d[f'{p}_dark'], d['animal'])}"
                for p in PREFS
            ]
            say(f"{s:7s} {k:9s} " + "; ".join(txt))
    say(
        "\n== size as a share of the ROI's mean activity: median over ROIs of |preference| * sd / mean, and of the shifts' spread"
    )
    for s in ("spikes", "deconv", "events", "onsets"):
        for k in KINDS:
            d = df[(df["signal"] == s) & (df["kind"] == k) & (df["mean"] > 0)]
            txt = []
            for p in PREFS:
                f = d[f"{p}_all"].abs() * d["sd"] / d["mean"]
                n0 = np.sqrt(2 / np.pi) * d[f"{p}_null_sd"] * d["sd"] / d["mean"]
                txt.append(f"{p} {f.median():.2f} (shifts {n0.median():.2f})")
            say(f"{s:7s} {k:9s} " + "; ".join(txt))
    say(
        "\n== size: mean absolute preference minus the same for the shifts' spread (sqrt(2/pi) * null sd), lights on and off"
    )
    for s in SIGNALS:
        for k in KINDS:
            d = df[(df["signal"] == s) & (df["kind"] == k)]
            txt = []
            for p in PREFS:
                ex = d[f"{p}_all"].abs() - np.sqrt(2 / np.pi) * d[f"{p}_null_sd"]
                txt.append(
                    f"{p} |pref| {d[f'{p}_all'].abs().mean():.3f} excess {ct(ex, d['animal'])} on-off |pref| {ct(d[f'{p}_light'].abs() - d[f'{p}_dark'].abs(), d['animal'])}"
                )
            say(f"{s:7s} {k:9s} " + "; ".join(txt))
    say(
        "\n== per recording: mean preference of cell bodies against that of control ROIs (Spearman over recordings)"
    )
    for s in SIGNALS:
        d = df[df["signal"] == s]
        g = d.groupby(["exp_id", "kind"])[[f"{p}_all" for p in PREFS]].mean().unstack("kind")
        txt = []
        for p in PREFS:
            a, b = g[(f"{p}_all", "soma")], g[(f"{p}_all", "control")]
            ok = a.notna() & b.notna()
            txt.append(f"{p} rho {stats.spearmanr(a[ok], b[ok]).statistic:+.2f} (n={ok.sum()})")
        say(f"{s:7s} " + "; ".join(txt))
    g = (
        df[df["signal"] == "spikes"]
        .groupby(["exp_id", "animal", "kind"])[[f"{p}_all" for p in ("maze", "body")]]
        .mean()
        .unstack("kind")
        .round(3)
    )
    say("\n== per recording, spikes: mean preference by kind")
    say(g.to_string())


def main() -> None:
    if len(sys.argv) > 1 and sys.argv[1] == "summarise":
        summarise(int(sys.argv[2]) if len(sys.argv) > 2 else 2000)
        return
    sheet = sorted(
        (
            r
            for r in csv.DictReader(open(f"{ROOT}/metadata/imaging/experiments.csv", newline=""))
            if r["exclude"] != "1"
        ),
        key=lambda r: r["exp_id"],
    )
    with Pool(2) as pool:
        res = pool.map(run, sheet, chunksize=1)
    pd.concat(res, ignore_index=True).to_csv(OUT / "signed.csv", index=False)
    print("written", len(res), "recordings")


if __name__ == "__main__":
    main()
