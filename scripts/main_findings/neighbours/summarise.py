"""Neighbours through a wall: measures over cells, over recordings and over mice.

Reads the per-ROI products of ``compute.py`` and writes, under results/main-findings/neighbours/,
one set of files per signal:

``summary_cells_{signal}.csv``  one row per variant x condition x ROI group x measure: the value
    over ROIs with the interval of the two-level bootstrap (mice, then ROIs within mouse;
    ``cell_level.cell_test``), the number of ROIs and mice, and the number of mice whose own value
    has the sign of the estimate.
``population_{signal}.csv``  one row per recording x ROI group x variant x condition: partial
    Spearman correlations of the population dissimilarity with path and Euclidean distance
    (``hm2p.analysis.maze_geometry``), class contrasts, and their time-shift null (z, p, null mean).
``per_mouse_{signal}.csv``  the similarity of each class of pairs per mouse (its ROIs pooled).
``pair_classes.csv``  the pairs of squares in each class.

Classes of pairs of squares (E = Euclidean distance, P = path distance, in squares):
  path1        path neighbours, E 1, P 1 (22 pairs)
  wall         the squares touch but a wall lies between them, E 1, P 7 (2 pairs, all dead ends)
  de_perp_far  the middle dead end (3, 4) with the six dead ends it does not touch, E 3 to 5, P 7
  de_sib       two dead ends either side of one junction, E 2, P 2 (4 pairs)
  de_gap       two dead ends facing each other, E 2, P 10 (2 pairs)
  de_near      de_sib and de_gap together (all are reached by opposite turns)
  de_same      two dead ends reached by the same turn (left or right) off the stem of their
               junction, E 4 to 7.2, P 6 or 10 (12 pairs)
  de_opp_far   two dead ends reached by opposite turns, not near, E 4 to 6, P 6 or 10 (10 pairs)
  de_turn_only two dead ends reached by the same turn but entered with opposite headings in the
               room, E 4.5 or 7.2 (8 pairs)
  de_head_only two dead ends entered with the same heading in the room but reached by opposite
               turns, E 4 or 5.7 (8 pairs)
  diag_near    dead end and corridor square diagonal to it round a corner, E 1.41, P 2 (8 pairs)
  diag_wall    dead end and corridor square diagonal to it behind a wall, E 1.41, P 6 (2 pairs)
  type_same    two squares of the same kind (dead end, corridor, junction), not path neighbours
  type_diff    two squares of different kinds, not path neighbours

Similarity of a class: S = sum over ROIs and pairs of G_ij / sum of (G_ii + G_jj) / 2, the
correlation over ROIs between the true (noise-free, centred) map values of the two squares of a
pair. 1 = the same activity, 0 = unrelated. Because G comes from different time blocks, noise and
anything short-lived in time do not enter. ``Sn`` is the same with the mean signal variance of all
squares as denominator. Variant ``raw_nc`` has the mean of the time-shift null of each ROI
subtracted from G; ``raw_naive`` takes both factors from the same half (not cross-validated).

Turn index of an ROI: mean activity in the dead ends reached by a left turn minus that in the dead
ends reached by a right turn, per half. Kind index: dead ends minus corridor squares. For each:
the Spearman correlation over ROIs between the two halves (``*_rel``), the mean cross-half product
(``*_var``, the variance over ROIs of the true index) and the share of ROIs with a positive index.

Usage: PYTHONPATH=src python scripts/main_findings/neighbours/summarise.py [n_boot] [signal ...]
"""

from __future__ import annotations

import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(os.environ.get("HM2P_ROOT", str(Path(__file__).resolve().parents[3])))
sys.path.insert(0, str(ROOT / "scripts" / "main_findings"))

from cell_level import cell_test  # noqa: E402
from signals import SIGNALS  # noqa: E402

from hm2p.analysis import maze_geometry as mg  # noqa: E402
from hm2p.maze.topology import build_rose_maze  # noqa: E402

OUT = ROOT / "results" / "main-findings" / "neighbours"
PAIRS = OUT / "pairs"
MAZE = build_rose_maze()
NSQ = len(MAZE.cell_list)
IU = np.triu_indices(NSQ)
TRI = np.full((NSQ, NSQ), -1)
TRI[IU] = np.arange(IU[0].size)
TRI = np.maximum(TRI, TRI.T)
DIAG = TRI[np.arange(NSQ), np.arange(NSQ)]
CEN = mg.cell_centres(MAZE)
EUC = np.linalg.norm(CEN[:, None] - CEN[None, :], axis=2)
PATH = MAZE.dist.astype(float)
KIND = np.array([MAZE.node_types[c] for c in MAZE.cell_list])
CONDS = ("all", "light", "dark")
VARIANTS = ("raw", "beh", "beh2", "hp")
NULL_VARIANTS = ("raw", "beh")
GROUPS = ("soma", "dend", "ctrl")
MIN_POP = 5  # ROIs needed for a population measure of a recording


def turn_of_dead_ends() -> np.ndarray:
    """Per square: -1 if a dead end reached by a left turn off the stem of its junction, +1 by a
    right turn, 0 otherwise (not a dead end, or a dead end that does not hang off a junction).

    Maze coordinates have y down the image, so a positive cross product of the step along the
    stem and the step into the dead end is a turn to the right.
    """
    out = np.zeros(NSQ, dtype=int)
    for k, d in enumerate(MAZE.cell_list):
        if KIND[k] != "dead_end":
            continue
        p = MAZE.adj[d][0]
        stems = [s for s in MAZE.adj[p] if MAZE.node_types[s] != "dead_end"]
        if MAZE.node_types[p] != "t_junction" or len(stems) != 1:
            continue
        s = stems[0]
        cross = (p[0] - s[0]) * (d[1] - p[1]) - (p[1] - s[1]) * (d[0] - p[0])
        out[k] = int(np.sign(cross))
    return out


TURN = turn_of_dead_ends()
# step into each dead end from its only neighbour (the heading in the room on entering it)
ENTRY = np.array(
    [
        (c[0] - MAZE.adj[c][0][0], c[1] - MAZE.adj[c][0][1])
        if MAZE.node_types[c] == "dead_end"
        else (0, 0)
        for c in MAZE.cell_list
    ]
)


def _classes() -> dict[str, np.ndarray]:
    """Boolean masks over the pairs in ``IU`` order (False on the diagonal)."""
    i, j = IU
    e, p = EUC[i, j], PATH[i, j]
    off = i != j
    de_i, de_j = KIND[i] == "dead_end", KIND[j] == "dead_end"
    co_i, co_j = KIND[i] == "corridor", KIND[j] == "corridor"
    both_de = de_i & de_j
    de_co = (de_i & co_j) | (co_i & de_j)
    r2 = np.isclose(e, np.sqrt(2))
    wall = np.isclose(e, 1) & (p > 1)
    sib = both_de & np.isclose(e, 2) & (p == 2)
    gap = both_de & np.isclose(e, 2) & (p > 2)
    hand = TURN[i] * TURN[j]
    same_entry = (ENTRY[i] == ENTRY[j]).all(axis=1)
    mid = MAZE.cell_to_idx[(3, 4)]
    return {
        "path1": p == 1,
        "wall": wall,
        "de_perp_far": both_de & ((i == mid) | (j == mid)) & ~wall & off,
        "de_sib": sib,
        "de_gap": gap,
        "de_near": sib | gap,
        "de_same": both_de & (hand == 1) & off,
        "de_opp_far": both_de & (hand == -1) & ~sib & ~gap,
        "de_turn_only": both_de & (hand == 1) & ~same_entry & off,
        "de_head_only": both_de & (hand == -1) & same_entry,
        "diag_near": de_co & r2 & (p == 2),
        "diag_wall": de_co & r2 & (p > 2),
        "type_same": (KIND[i] == KIND[j]) & off & (p > 1),
        "type_diff": (KIND[i] != KIND[j]) & (p > 1),
    }


CLASSES = _classes()
OFF = IU[0] != IU[1]
CONTRASTS = {
    "path1-wall": ("path1", "wall"),
    "wall-de_perp_far": ("wall", "de_perp_far"),
    "de_sib-de_gap": ("de_sib", "de_gap"),
    "de_near-de_opp_far": ("de_near", "de_opp_far"),
    "diag_near-diag_wall": ("diag_near", "diag_wall"),
    "de_same-de_opp_far": ("de_same", "de_opp_far"),
    "de_turn_only-de_head_only": ("de_turn_only", "de_head_only"),
    "type_same-type_diff": ("type_same", "type_diff"),
}


def class_values(g: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per ROI: mean over the kept pairs of a class of G_ij, and of (G_ii + G_jj) / 2."""
    cols = np.flatnonzero(mask)
    num = g[:, cols]
    den = 0.5 * (g[:, DIAG[IU[0][cols]]] + g[:, DIAG[IU[1][cols]]])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        return np.nanmean(num, axis=1), np.nanmean(den, axis=1)


def stratum_weights(
    kept_pair: np.ndarray, by: np.ndarray, x: np.ndarray, local: float | None
) -> np.ndarray:
    """Weights over pairs for 'pairs with the larger ``x`` minus pairs with the smallest ``x``'
    within strata of equal ``by``, strata weighted by the smaller of their two counts.

    Zero outside usable strata; the weights of the larger-``x`` pairs sum to 1 and those of the
    smallest-``x`` pairs to -1 (all zero if there is no usable stratum).
    """
    w = np.zeros(by.size)
    tot = 0.0
    for b in np.unique(np.round(by[kept_pair], 3)):
        s = kept_pair & (np.round(by, 3) == b)
        if local is not None and (EUC[IU][s] > local).any():
            continue
        lo = s & np.isclose(x, x[s].min())
        hi = s & ~lo
        if hi.sum() == 0:
            continue
        m = min(lo.sum(), hi.sum())
        w[hi] += m / hi.sum()
        w[lo] -= m / lo.sum()
        tot += m
    return w / tot if tot > 0 else w


def sim(v: np.ndarray) -> float:
    return float(v[:, 0].sum() / v[:, 1].sum())


def sim_diff(v: np.ndarray) -> float:
    return float(v[:, 0].sum() / v[:, 1].sum() - v[:, 2].sum() / v[:, 3].sum())


def mean1(v: np.ndarray) -> float:
    return float(np.mean(v))


def halves_rho(v: np.ndarray) -> float:
    """Mean over the two block phases of the Spearman correlation between the halves' indices."""
    return float(
        np.mean([stats.spearmanr(v[:, 0], v[:, 1])[0], stats.spearmanr(v[:, 2], v[:, 3])[0]])
    )


def over_cells(vals, animals, stat, n_boot: int, null_value: float = 0.0) -> dict | None:
    """``cell_test`` plus the number of mice whose own value lies on the estimate's side of the null."""
    v = np.asarray(vals, dtype=float)
    ok = np.isfinite(v) if v.ndim == 1 else np.isfinite(v).all(axis=1)
    v, a = v[ok], np.asarray(animals)[ok]
    if np.unique(a).size < 2:
        return None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = cell_test(v, a, statistic=stat, null_value=null_value, n_boot=n_boot)
        per = np.array([stat(v[a == m]) if (a == m).sum() > 2 else np.nan for m in np.unique(a)])
    per = per[np.isfinite(per)]
    r["n_mice_same"] = int((np.sign(per - null_value) == np.sign(r["est"] - null_value)).sum())
    r["n_mice_value"] = int(per.size)
    return r


def load(signal: str) -> list[dict]:
    """Per recording: ROI table, pair tables and the arrays of ``compute.py`` for one signal."""
    exps = pd.read_csv(ROOT / "metadata" / "imaging" / "experiments.csv")
    exps = exps[exps.exclude != 1]
    recs = []
    for e in exps.exp_id:
        f = PAIRS / f"{e}__{signal}.npz"
        if not f.exists():
            continue
        d = dict(np.load(f))
        rois = pd.read_csv(PAIRS / f"{e}__rois.csv", dtype={"animal": str})
        pairs = {
            c: pd.read_csv(p) if (p := PAIRS / f"{e}__pairs_{c}.csv").exists() else None
            for c in CONDS
        }
        recs.append({"exp_id": e, "rois": rois, "pairs": pairs, "d": d})
    return recs


def index_halves(m: np.ndarray, plus: np.ndarray, minus: np.ndarray) -> np.ndarray:
    """Index (mean over ``plus`` squares minus mean over ``minus`` squares) per ROI for each
    phase and half: columns (phase 0 half A, phase 0 half B, phase 1 half A, phase 1 half B).

    ``m``: (N_OFF, 2, NSQ, n_roi). NaN if fewer than two squares on either side.
    """
    n_roi = m.shape[-1]
    if plus.sum() < 2 or minus.sum() < 2:
        return np.full((n_roi, 4), np.nan)
    h = m[:, :, plus].mean(axis=2) - m[:, :, minus].mean(axis=2)  # (N_OFF, 2, n_roi)
    return h.reshape(4, n_roi).T


def roi_table(recs: list[dict], variant: str, cond: str) -> pd.DataFrame:
    """One row per ROI with the quantities from which the over-cells measures are formed."""
    out = []
    ci = CONDS.index(cond)
    for r in recs:
        d = r["d"]
        base = variant.replace("_nc", "").replace("_naive", "")
        if variant.endswith("_naive"):
            g = d["Gsame_raw_all"].astype(float)
        else:
            g = d[f"G_{base}_{cond}"].astype(float)
            if variant.endswith("_nc"):
                g = g - d[f"nullroi_{base}_all"].astype(float)
        t = r["rois"].copy()
        t["rel"] = d[f"rel_{base}_{cond}"]
        kept_sq = d["kept"][ci]
        kept_pair = kept_sq[IU[0]] & kept_sq[IU[1]] & OFF
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            t["sigvar"] = np.nanmean(g[:, DIAG], axis=1)
        active = np.isfinite(t["sigvar"].to_numpy())
        for k, m in CLASSES.items():
            t[f"num_{k}"], t[f"den_{k}"] = class_values(g, m)
        dd = g[:, DIAG[IU[0]]] + g[:, DIAG[IU[1]]] - 2 * g  # cross-validated squared difference
        dz = np.where(kept_pair, dd, 0.0)
        for name, by, x in (("detour", EUC[IU], PATH[IU]), ("straight", PATH[IU], EUC[IU])):
            w = stratum_weights(kept_pair, by, x, None)
            t[name] = np.where(active & (np.abs(w).sum() > 0), dz @ w, np.nan)
            same = kept_pair & (KIND[IU[0]] == KIND[IU[1]])
            w = stratum_weights(same, by, x, None)
            t[f"{name}_sametype"] = np.where(active & (np.abs(w).sum() > 0), dz @ w, np.nan)
        t["mean_d"] = np.where(active, dz.sum(axis=1) / max(kept_pair.sum(), 1), np.nan)
        maps = d[f"M_{base}"][:, ci].astype(float)  # (N_OFF, 2, NSQ, n_roi)
        for name, plus, minus in (
            ("turn", kept_sq & (TURN == -1), kept_sq & (TURN == 1)),
            ("kind", kept_sq & (KIND == "dead_end"), kept_sq & (KIND == "corridor")),
        ):
            h = index_halves(maps, plus, minus)
            h[~active] = np.nan
            for c in range(4):
                t[f"{name}_h{c}"] = h[:, c]
        out.append(t)
    return pd.concat(out, ignore_index=True)


def cell_measures(t: pd.DataFrame, n_boot: int, only: tuple[str, ...] | None = None) -> list[dict]:
    """Over-cells measures of one ROI table (one signal, variant, condition and ROI group)."""
    a = t["animal"].to_numpy()
    rows = []

    def add(name, vals, stat, null_value=0.0):
        if only is not None and name not in only:
            return
        r = over_cells(vals, a, stat, n_boot, null_value)
        if r is not None:
            rows.append({"measure": name, **r})

    add("rel", t["rel"].to_numpy(), mean1)
    add("sigvar", t["sigvar"].to_numpy(), mean1)
    for k in CLASSES:
        add(f"S_{k}", t[[f"num_{k}", f"den_{k}"]].to_numpy(), sim)
    for name, (k1, k2) in CONTRASTS.items():
        add(
            f"S_{name}",
            t[[f"num_{k1}", f"den_{k1}", f"num_{k2}", f"den_{k2}"]].to_numpy(),
            sim_diff,
        )
        add(f"Sn_{name}", t[[f"num_{k1}", "sigvar", f"num_{k2}", "sigvar"]].to_numpy(), sim_diff)
    for k in ("detour", "detour_sametype", "straight", "straight_sametype"):
        add(f"{k}/mean_d", t[[k, "mean_d"]].to_numpy(), sim)
    for k in ("turn", "kind"):
        h = t[[f"{k}_h{c}" for c in range(4)]].to_numpy()
        add(f"{k}_rel", h, halves_rho)
        add(f"{k}_var", 0.5 * (h[:, 0] * h[:, 1] + h[:, 2] * h[:, 3]), mean1)
        add(
            f"{k}_share_pos",
            (h.sum(axis=1) > 0).astype(float) + np.where(np.isfinite(h.sum(axis=1)), 0, np.nan),
            mean1,
            0.5,
        )
    return rows


def population_rows(recs: list[dict], signal: str) -> list[dict]:
    """Per recording, ROI group, variant and condition: population measures with the shift null."""
    rows = []
    for r in recs:
        d = r["d"]
        grp = r["rois"]["group"].to_numpy()
        act = d["active"]
        for cond in CONDS:
            pairs = r["pairs"][cond]
            if pairs is None or len(pairs) < 30:
                continue
            ci, cj = pairs["cell_i"].to_numpy(), pairs["cell_j"].to_numpy()
            col = TRI[ci, cj]
            design = mg.geometry_design(pairs, directed=False)
            g_, e_ = pairs["graph"].to_numpy(float), pairs["euclid"].to_numpy(float)
            ctrl = pairs[list(mg.CONTROL_COLS)].to_numpy(float)
            kind_i, kind_j = KIND[ci], KIND[cj]
            same = kind_i == kind_j
            dum = np.column_stack([kind_i == "dead_end", kind_i == "corridor"]).astype(float)
            design["prho_graph_sametype"] = mg.PartialDesign(
                g_, np.column_stack([e_, ctrl, dum]), rows=same
            )
            design["prho_euclid_sametype"] = mg.PartialDesign(
                e_, np.column_stack([g_, ctrl, dum]), rows=same
            )
            kept_sq = d["kept"][CONDS.index(cond)]
            cls = {
                k: np.flatnonzero(m & kept_sq[IU[0]] & kept_sq[IU[1]]) for k, m in CLASSES.items()
            }

            def stats_of(gp: np.ndarray) -> dict[str, float]:
                """Statistics of one population vector of G (mean over ROIs, ``IU`` order)."""
                dv = gp[DIAG[IU[0]]] + gp[DIAG[IU[1]]] - 2 * gp
                y = dv[col]
                s = {k: f(y) for k, f in design.items()}
                s["graph_minus_euclid"] = s["prho_graph"] - s["prho_euclid"]
                for k, c in cls.items():
                    s[f"d_{k}"] = float(dv[c].mean()) if c.size else np.nan
                for name, (k1, k2) in CONTRASTS.items():
                    s[f"D_{name}"] = (
                        s[f"d_{k2}"] - s[f"d_{k1}"]
                    )  # > 0: the first class is more alike
                s["mean_d"] = float(y.mean())
                return s

            for gi, gname in enumerate(GROUPS):
                sel = (grp == gname) & act
                if sel.sum() < MIN_POP:
                    continue
                for v in NULL_VARIANTS:
                    obs = stats_of(d[f"G_{v}_{cond}"][sel].astype(float).mean(axis=0))
                    nul = [
                        stats_of(x / sel.sum()) for x in d[f"null_{v}_{cond}"][:, gi].astype(float)
                    ]
                    row = {
                        "exp_id": r["exp_id"],
                        "animal": r["rois"]["animal"].iloc[0],
                        "signal": signal,
                        "variant": v,
                        "cond": cond,
                        "group": gname,
                        "n_roi": int(sel.sum()),
                        "n_squares": int(kept_sq.sum()),
                    }
                    for k, o in obs.items():
                        nv = np.array([x[k] for x in nul], dtype=float)
                        nv = nv[np.isfinite(nv)]
                        row[k] = o
                        if nv.size > 1 and np.isfinite(o) and not k.startswith("d_"):
                            row[f"{k}_null"] = float(nv.mean())
                            row[f"{k}_z"] = (
                                float((o - nv.mean()) / nv.std()) if nv.std() > 0 else np.nan
                            )
                    rows.append(row)
    return rows


def main() -> None:
    n_boot = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
    wanted = tuple(sys.argv[2:]) or SIGNALS
    i, j = IU
    pd.DataFrame(
        [
            {
                "class": k,
                "square_i": MAZE.cell_list[a],
                "square_j": MAZE.cell_list[b],
                "euclid": round(float(EUC[a, b]), 3),
                "path": int(PATH[a, b]),
                "kind_i": KIND[a],
                "kind_j": KIND[b],
                "turn_i": int(TURN[a]),
                "turn_j": int(TURN[b]),
            }
            for k, m in CLASSES.items()
            for a, b in zip(i[m], j[m], strict=True)
        ]
    ).to_csv(OUT / "pair_classes.csv", index=False)
    for signal in wanted:
        recs = load(signal)
        if not recs:
            print(f"{signal}: no files", flush=True)
            continue
        cells, mouse = [], []
        for cond in CONDS:
            for v in VARIANTS + (("raw_nc", "raw_naive") if cond == "all" else ()):
                t = roi_table(recs, v, cond)
                for gname in GROUPS:
                    tg = t[t["group"] == gname]
                    for r in cell_measures(tg, n_boot):
                        cells.append(
                            {"signal": signal, "variant": v, "cond": cond, "group": gname, **r}
                        )
                    if v != "raw":
                        continue
                    for an, tm in tg.groupby("animal"):
                        row = {
                            "signal": signal,
                            "variant": v,
                            "cond": cond,
                            "group": gname,
                            "animal": an,
                            "n_roi": int(tm["sigvar"].notna().sum()),
                        }
                        for k in CLASSES:
                            x = tm[[f"num_{k}", f"den_{k}"]].dropna()
                            row[f"S_{k}"] = sim(x.to_numpy()) if len(x) > 2 else np.nan
                        row["rel"] = tm["rel"].mean()
                        mouse.append(row)
                print(signal, cond, v, "cells done", flush=True)
        pd.DataFrame(cells).to_csv(OUT / f"summary_cells_{signal}.csv", index=False)
        pd.DataFrame(mouse).to_csv(OUT / f"per_mouse_{signal}.csv", index=False)
        pd.DataFrame(population_rows(recs, signal)).to_csv(
            OUT / f"population_{signal}.csv", index=False
        )
        print(signal, "population done", flush=True)


if __name__ == "__main__":
    main()
