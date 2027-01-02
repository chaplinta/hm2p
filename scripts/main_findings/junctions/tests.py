"""Tests over ROIs of what ``junctions/activity.py`` measured, and of the map of the light effect.

Unit: the ROI, with a bootstrap over mice and then ROIs (``responses_stats.py``). ``cells``: cell
bodies, dendrites and cell-like rejected ROIs together; each kind also on its own. All four
signals. Measures:

  difference   mean over ROIs of the difference between the two kinds of trial, against 0
  share        share of ROIs with p < 0.05 against 5 %
  repeat       product of the differences in odd and even light cycles, against 0
  same arms    product of the difference between the two arms in entries and in peeks
               (``arm of a peek``), against 0
  map          activity lights on over lights off in each square while moving, against 1, and on
               minus off, against 0 (``late``: without the first 20 s after a
               switch); and the right of the maze (x = 5, 6) minus the mirror
               squares
               on the left, for the lights on, off, and on minus off

Comparisons: ``level`` (against the value without an effect), ``above other`` (share or repeat
minus the same with the behaviour of another mouse, in the same ROIs), ``light`` (trials with the
lights on minus off), ``side`` (right minus left side), ``type`` (Penk+ minus Penk-negative
CamKII+, with the check over other ways to give the types to the mice).

q: Benjamini-Hochberg in the group ``cells``, variant ``held``, over all tests of one comparison.

Writes tests.csv to results/main-findings/junctions. Local, about a minute.

Usage: PYTHONPATH=src python scripts/main_findings/junctions/tests.py
"""

from __future__ import annotations

import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve()
for folder in ("responses", "."):
    sys.path.insert(0, str(HERE.parents[1] / folder))
from recording import CELLS, F  # noqa: E402
from responses_stats import N_BOOT, Pools, bh, ratio_test, two_sided, type_test  # noqa: E402
from signals import POSITIVE, SIGNALS  # noqa: E402

from hm2p.maze.topology import build_rose_maze  # noqa: E402

OUT = F / "junctions"
MIN_ROIS, MIN_MICE, MIN_TYPE = 20, 5, 3
NULL = {"difference": 0.0, "share": 0.05, "repeat": 0.0, "same arms": 0.0}
MAZE = build_rose_maze()


def flags(p) -> np.ndarray:
    """p < 0.05 as 1 or 0; NaN stays NaN."""
    return np.where(np.isfinite(p), p < 0.05, np.nan)


def means(v: np.ndarray, animals, null: np.ndarray, n_boot: int = N_BOOT) -> list[dict]:
    """``responses_stats.mean_test`` for many columns without gaps, resampled together."""
    p = Pools(v, animals, n_boot)
    est, boot = p.means()
    lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
    above = (p.total / p.size[:, None] > null).sum(axis=0)
    n = dict(n_rois=int(p.size.sum()), n_mice=len(p.mice))
    return [
        dict(est=float(est[i]), lo=float(lo[i]), hi=float(hi[i]), p=two_sided(boot[:, i], null[i]),
             mice_above=int(above[i]), **n)
        for i in range(v.shape[1])
    ]  # fmt: skip


def types(v: np.ndarray, animals, celltype, n_boot: int = N_BOOT) -> list[dict]:
    """``responses_stats.type_test`` for many columns without gaps (without the shuffle check)."""
    p = Pools(v, animals, n_boot)
    penk = np.array([celltype[animals == m][0] == "penk" for m in p.mice])
    (ea, ba), (eb, bb) = p.means(np.flatnonzero(penk)), p.means(np.flatnonzero(~penk))
    boot = ba - bb
    lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
    n = dict(n_rois=[int(p.size[penk].sum()), int(p.size[~penk].sum())],
             n_mice=[int(penk.sum()), int((~penk).sum())])  # fmt: skip
    return [
        dict(a=float(ea[i]), b=float(eb[i]), est=float(ea[i] - eb[i]), lo=float(lo[i]),
             hi=float(hi[i]), p=two_sided(boot[:, i], 0.0), **n)
        for i in range(v.shape[1])
    ]  # fmt: skip


def run(batch) -> list[dict]:
    """One kind of ROI, one kind of test, and the jobs whose values have the same gaps.

    ``batch``: group, "mean", "type" or "ratio", labels, values (ROIs x jobs; x 2 for a ratio),
    the values without an effect, and the animal and cell type of the ROIs.
    """
    warnings.filterwarnings("ignore")
    g, how, heads, v, null, animals, celltype = batch
    n = N_BOOT if g == "cells" else 2000  # the kinds of ROI on their own: in the table only
    if how == "ratio":
        rows = [ratio_test(v[:, 0], v[:, 1], animals, n)]
    elif how == "mean":
        rows = means(v, animals, null, n)
    else:
        rows = types(v, animals, celltype, n)
        for i, r in enumerate(rows):  # the slow check, where it can change the reading
            if g == "cells" and r["p"] < 0.05:
                q = type_test(v[:, i], animals, celltype, n_boot=1000, n_boot_shuffle=1000)
                r["p_shuffle"] = q["p_shuffle"]
    return [dict(h, group=g, **r) for h, r in zip(heads, rows, strict=True)]


def batches(J: list[tuple], who: pd.DataFrame, most: int = 60) -> list[tuple]:
    """The jobs by kind of ROI, kind of test and gaps, at most ``most`` in one batch."""
    found: dict = {}
    animal, celltype = who.animal.to_numpy(str), who.celltype.to_numpy(str)
    member = {g: (who.group == g).to_numpy() for g in CELLS}
    member["cells"] = np.logical_or.reduce(list(member.values()))
    for head, how, v in J:
        v = np.asarray(v, dtype=float).reshape(len(who), -1)
        kind = how if isinstance(how, str) else "mean"
        for g, k in member.items():
            if g != "cells" and head["variant"] not in ("own", "held"):
                continue  # the controls are read for all ROIs together
            m = k & np.isfinite(v).all(axis=1)
            mice = np.unique(animal[m])
            if m.sum() < MIN_ROIS or len(mice) < MIN_MICE:
                continue
            if kind == "type":
                n = [len(np.unique(animal[m & (celltype == c)])) for c in ("penk", "nonpenk")]
                if min(n) < MIN_TYPE:
                    continue
            one = id(v) if kind == "ratio" else 0
            null = 0.0 if kind != "mean" else float(how)
            found.setdefault((g, kind, m.tobytes(), one), []).append((head, v, null))
    out = []
    for (g, kind, mask, _), x in found.items():
        m = np.frombuffer(mask, dtype=bool)
        for i in range(0, len(x), most):
            part = x[i : i + most]
            out.append((g, kind, [h for h, _, _ in part], np.hstack([v[m] for _, v, _ in part]),
                        np.array([q for *_, q in part]), animal[m], celltype[m]))  # fmt: skip
    return out


def jobs(z) -> list[tuple]:
    J = []
    cols = {}
    for k in z.files:
        c, sub, w, variant, s, stat = k.split("|")
        m = {"d": "difference", "p": "share", "share": "share", "cv": "repeat"}[stat]
        if c == "arm of a peek":
            if stat != "cv":
                continue
            m = "same arms"
        v = flags(z[k]) if stat == "p" else z[k]
        cols[c, sub, w, variant, s, m] = v
    for (c, sub, w, variant, s, m), v in cols.items():
        h = dict(contrast=c, subset=sub, window=w, variant=variant, signal=s, measure=m)
        J.append((h | dict(comparison="level"), NULL[m], v))
        if variant == "held":
            o = cols.get((c, sub, w, "other", s, m))
            if o is not None and m != "difference":
                J.append((h | dict(comparison="above other"), 0.0, v - o))
            J.append((h | dict(comparison="type"), "type", v))
        if variant in ("own", "held", "image") and sub.endswith("light"):
            o = cols.get((c, sub.replace("light", "dark"), w, variant, s, m))
            if o is not None:
                J.append((h | dict(subset="light - dark", comparison="light"), 0.0, v - o))
        if c.endswith("right side") or c.endswith("right"):
            o = cols.get((c.replace("right", "left"), sub, w, variant, s, m))
            if o is not None and m == "difference":
                J.append((h | dict(comparison="side"), 0.0, v - o))
    return J


def map_jobs(z) -> list[tuple]:
    """Activity by square: lights on over off, and right against left."""
    J = []
    cells = MAZE.cell_list
    right = [i for i, (x, _) in enumerate(cells) if x >= 5]
    left = [MAZE.cell_to_idx[(6 - cells[i][0], cells[i][1])] for i in right]

    def sides(v):
        k = np.isfinite(v[:, right]) & np.isfinite(v[:, left])
        with np.errstate(invalid="ignore", divide="ignore"):
            m = np.where(k, v[:, right] - v[:, left], 0).sum(axis=1) / k.sum(axis=1)
        return np.where(k.sum(axis=1) >= 3, m, np.nan)

    for variant, s in product(("own", "held", "image", "other", "late"), SIGNALS):
        a, b = z[f"{variant}|light|{s}"], z[f"{variant}|dark|{s}"]
        h = dict(contrast="map", window="moving", variant=variant, signal=s)
        for i, c in enumerate(cells):
            t = h | dict(subset=f"{c[0]},{c[1]}", comparison="level")
            if s in POSITIVE and variant == "own":
                J.append(
                    (
                        t | dict(measure="lights on over off"),
                        "ratio",
                        np.column_stack([a[:, i], b[:, i]]),
                    )
                )
            J.append((t | dict(measure="lights on minus off"), 0.0, a[:, i] - b[:, i]))
        t = h | dict(subset="right - left", comparison="side")
        for m, v in (("lights on minus off", a - b), ("lights on", a), ("lights off", b)):
            J.append((t | dict(measure=m), 0.0, sides(v)))
        if variant == "held":
            J.append(
                (t | dict(measure="lights on minus off", comparison="type"), "type", sides(a - b))
            )
    return J


def main() -> None:
    who = pd.read_csv(OUT / "rois.csv", dtype={"animal": str})
    J = jobs(np.load(OUT / "rois.npz")) + map_jobs(np.load(OUT / "map.npz"))
    work = sorted(batches(J, who), key=lambda b: -b[3].size)
    with ProcessPoolExecutor(6) as p:
        t = pd.DataFrame([r for rs in p.map(run, work) for r in rs])
    t["q"] = np.nan
    main = (t.group == "cells") & ((t.variant == "held") | (t.contrast == "map"))
    fam = t.comparison + np.where(t.contrast == "map", " map", "")
    for _, i in t[main].groupby(fam[main]).groups.items():
        t.loc[i, "q"] = bh(t.loc[i, "p"])
    for c in ("n_rois", "n_mice"):
        t[c] = t[c].astype(str)
    t.to_csv(OUT / "tests.csv", index=False)
    print(len(J), "measures,", len(t), "tests in", len(work), "batches")


if __name__ == "__main__":
    main()
