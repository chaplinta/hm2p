"""Data of the page section on activity at the junctions of the maze.

Gathers the numbers of trials (behaviour.csv), the tests over ROIs (tests.csv), the mean courses
around a crossing (courses.npz) and the effect of light in every square (map.npz) into
results/main-findings/data/junctions.json.

Usage: PYTHONPATH=src python scripts/main_findings/junctions/page_data.py
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve()
for folder in ("responses", "."):
    sys.path.insert(0, str(HERE.parents[1] / folder))
from recording import CELLS, SIGNALS, F  # noqa: E402

# by path: this file has the same name
_spec = importlib.util.spec_from_file_location(
    "responses_page_data", HERE.parents[1] / "responses" / "page_data.py"
)
_responses = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_responses)
curve, sig4 = _responses.curve, _responses.sig4

OUT = F / "junctions"
KEYS = ["contrast", "subset", "window", "variant", "signal", "measure", "group", "comparison"]
EVERY = 2  # bins of 0.1 s per point of a course


def trials(b: pd.DataFrame, who: pd.DataFrame) -> dict[str, dict]:
    """Trials of each kind per contrast and subset, in all recordings that have enough of both."""
    animal = who.drop_duplicates("exp_id").set_index("exp_id").animal
    b = b[(b.variant == "own") & ~b.contrast.isin(["arm of a peek", "arm, 60 trials"])]
    b = b.assign(animal=b.exp_id.map(animal)).groupby(["contrast", "subset", "exp_id", "animal"])
    b = b[["n1", "n0"]].max().reset_index()
    return {
        f"{c}|{s}": dict(one=int(g.n1.sum()), two=int(g.n0.sum()), recordings=len(g),
                         mice=int(g.animal.nunique()))
        for (c, s), g in b.groupby(["contrast", "subset"])
    }  # fmt: skip


def passes(b: pd.DataFrame, who: pd.DataFrame) -> dict[str, float]:
    """Median number of passes per recording in the comparison of the arms, per cell type."""
    b = b[(b.variant == "own") & (b.contrast == "arm") & (b.subset == "all")]
    n = (b.n1 + b.n0).groupby(b.exp_id).max()
    kind = who.drop_duplicates("exp_id").set_index("exp_id").celltype
    return n.groupby(n.index.map(kind)).median().to_dict()


def tests(t: pd.DataFrame) -> dict[str, dict]:
    """The tests, without the gaps; the cell types with the value of each and the check.

    One kind of ROI, and single squares of the maze: with the behaviour held constant only.
    """
    one_square = (t.contrast == "map") & (t.comparison == "level")
    t = t[(t.variant == "held") | ((t.group == "cells") & ~one_square)]
    out = {}
    for r in t.to_dict("records"):
        v = {k: sig4(r[k]) for k in ("est", "lo", "hi", "p")}
        v |= dict(n=str(r["n_rois"]).strip("[]").replace(", ", " / "),
                  mice=str(r["n_mice"]).strip("[]").replace(", ", " / "))  # fmt: skip
        for k in ("q", "a", "b", "p_shuffle", "mice_above"):
            if np.isfinite(r.get(k, np.nan)):
                v[k] = sig4(r[k])
        out["|".join(str(r[k]) for k in KEYS)] = v
    return out


def light_map(z, who: pd.DataFrame, k: np.ndarray, least: int = 20) -> dict[str, list]:
    """Mean over the ROIs ``k`` of lights on minus off per square, per variant and signal."""
    out = {}
    for variant in ("own", "held"):
        for s in SIGNALS:
            d = (z[f"{variant}|light|{s}"] - z[f"{variant}|dark|{s}"])[k]
            n = np.isfinite(d).sum(axis=0)
            mean = np.nansum(d, axis=0) / np.maximum(n, 1)
            out[f"{variant}|{s}"] = [
                sig4(m) if c >= least else None for m, c in zip(mean, n, strict=True)
            ]
    return out


def courses(z, animals: np.ndarray, k: np.ndarray) -> dict[str, dict]:
    """Mean course over the ROIs ``k`` with its interval, per contrast, kind of trial, signal."""
    return {n: curve(z[n][k][:, ::EVERY], animals[k]) for n in z.files if n != "grid"}


def main() -> None:
    who = pd.read_csv(OUT / "rois.csv", dtype={"animal": str})
    k = who.group.isin(CELLS).to_numpy()
    animals = who.animal.to_numpy(str)
    mice = who.drop_duplicates("animal")
    b = pd.read_csv(OUT / "behaviour.csv")
    z = np.load(OUT / "courses.npz")
    J = dict(
        n=dict(recordings=int(who.exp_id.nunique()), mice=len(mice), rois=int(k.sum()),
               penk=int((mice.celltype == "penk").sum()),
               nonpenk=int((mice.celltype == "nonpenk").sum()),
               **{g: int((who.group == g).sum()) for g in CELLS}),
        passes=passes(b, who),
        trials=trials(b, who),
        tests=tests(pd.read_csv(OUT / "tests.csv", low_memory=False)),
        map=light_map(np.load(OUT / "map.npz"), who, k),
        grid=[round(float(v), 2) for v in z["grid"][::EVERY]],
        course=courses(z, animals, k),
    )  # fmt: skip
    path = F / "data" / "junctions.json"
    path.write_text(json.dumps(J, separators=(",", ":"), ensure_ascii=False))
    print(path, round(path.stat().st_size / 1e6, 2), "MB", len(J["tests"]), "tests")


if __name__ == "__main__":
    main()
