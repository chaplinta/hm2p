"""Data of the page section on the strategy of exploration: results/main-findings/data/strategy.json.

Gathers the tables of this folder's scripts. Means are over recordings; the lines of single mice
are means over the recordings of a mouse. Nothing is tested here except in what the scripts
before it stored.

Usage: PYTHONPATH=src python scripts/main_findings/strategy/page_data.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from routes import OUT, F, load  # noqa: E402

COLS = ("est", "lo", "hi", "p", "q", "a", "b", "p_shuffle", "mice_above")
BIASES = ("goes forward, from the stem", "goes forward, from the bar",
          "takes the stem, from the bar", "turns the other way than at the last stem")  # fmt: skip
LINES = ("leaves the right side", "leaves the left side", "back: corner from stem")
WALKS = ("value", "own", "kinds", "random")


def sig4(v):
    """Four significant digits for JSON; None when not finite."""
    return float(f"{v:.4g}") if np.isfinite(v) else None


def rows(t: pd.DataFrame, key: list[str], n: str, mice: str) -> dict:
    """Tests as a dict by their labels joined with "|"."""
    out = {}
    for r in t.to_dict("records"):
        v = {c: sig4(r[c]) for c in COLS if c in r and np.isfinite(r[c])}
        out["|".join(str(r[k]) for k in key)] = v | {"n": int(r[n]), "mice": int(r[mice])}
    return out


def mean_by(t: pd.DataFrame, by: str, value: str) -> dict:
    return {k: sig4(v) for k, v in t.groupby(by, sort=False)[value].mean().items()}


def main() -> None:
    info, stays, passes = load()
    who = info.set_index("exp_id")
    tests = pd.read_csv(OUT / "tests.csv")
    choice = pd.read_csv(OUT / "choices-tests.csv")
    score = pd.read_csv(OUT / "choices-scores.csv")
    rate = pd.read_csv(OUT / "choices-rates.csv", dtype={"animal": str})
    seq = pd.read_csv(OUT / "sequences.csv")
    whole = seq[(seq.condition == "all") & seq.value.notna()]
    peek = pd.read_csv(OUT / "deliberation-peeks.csv")
    hes = pd.read_csv(OUT / "deliberation.csv")
    home = pd.read_csv(OUT / "homebase.csv", dtype={"animal": str})
    maps = pd.read_csv(OUT / "homebase-maps.csv")

    lines = {}
    for m in LINES:
        w = rate[rate.measure == m].pivot(index="exp_id", columns="condition", values="value")
        w = w[["light", "dark"]].dropna()
        g = w.groupby(who.animal[w.index].to_numpy())
        lines[m] = [
            dict(animal=a, celltype=who.celltype[v.index[0]], n=len(v),
                 light=sig4(v.light.mean()), dark=sig4(v.dark.mean()))
            for a, v in g
        ]  # fmt: skip
    right = rate[rate.measure == LINES[0]].pivot(
        index="exp_id", columns="condition", values="value"
    )
    d = (right.light - right.dark).dropna()
    turned = d.groupby(who.orientation[d.index].to_numpy())
    orientation = {
        str(k): dict(est=sig4(v.mean()), n=len(v), up=int((v > 0).sum())) for k, v in turned
    }

    every = pd.concat(passes.values())
    bias = rate[(rate.condition == "all") & rate.measure.isin(BIASES)]
    per_mouse = bias.groupby(["measure", "animal"]).value.mean().groupby("measure")
    again = home[
        home.condition.str.startswith("another recording") & (home.measure == "fidelity, time")
    ]
    fav = {}
    for e, g in maps.groupby("exp_id"):
        t = g.sort_values("square").time.to_numpy()
        fav[e] = [sig4(v) for v in t / t.sum()]
    out = {
        "n": dict(
            recordings=len(info),
            mice=info.animal.nunique(),
            penk=int(info[info.celltype == "penk"].animal.nunique()),
            nonpenk=int(info[info.celltype == "nonpenk"].animal.nunique()),
            marked=int(info.tether_marked.sum()),
            passes=len(every),
            moves=int(sum(len(s) - s.start.sum() for s in stays.values())),
            starts=int(len({int(s.square[0]) for s in stays.values()})),
        ),
        "tests": rows(tests, ["family", "measure", "contrast"], "n", "mice"),
        "choice": rows(choice, ["measure", "contrast"], "n_cells", "n_mice"),
        "bits": mean_by(score[score.condition == "all"], "model", "bits"),
        "weights": pd.read_csv(OUT / "choices-weights.csv").round(4).to_dict("records"),
        "bias": {k: dict(mean=sig4(v.mean()), sd=sig4(v.std()), lo=sig4(v.min()), hi=sig4(v.max()))
                 for k, v in per_mouse},
        "rates": {c: mean_by(g, "measure", "value") for c, g in rate.groupby("condition")},
        "lines": lines,
        "orientation": orientation,
        "walks": {w: mean_by(whole, "measure", w) for w in WALKS}
        | {"early": mean_by(whole[whole.measure == "cover"], "measure", "early")},
        "covered": int((whole.measure == "cover").sum()),
        "fidelity": {
            f"{m}|{c}": [sig4(g.value.mean()), sig4(g.null.mean())]
            for (m, c), g in home.groupby(["measure", "condition"])
        },
        "again": {
            a: {c.split(", ")[1]: sig4(h.value.mean()) for c, h in g.groupby("condition")}
            for a, g in again.groupby("animal")
        },
        "maps": [
            dict(exp_id=e, animal=who.animal[e], celltype=who.celltype[e],
                 orientation=int(who.orientation[e]), share=fav[e])
            for e in info.exp_id
        ],
        "after_peek": dict(
            n=len(peek),
            same=sig4((peek.arm_out == peek.arm).mean()),
            back=sig4((peek.arm_out == peek.arm_in).mean()),
            back_without=sig4((every[every.n_peeks == 0].choice == "back").mean()),
        ),
        "hesitation": {c: mean_by(g, "measure", "value") for c, g in hes.groupby("condition")},
    }  # fmt: skip
    p = F / "data" / "strategy.json"
    text = json.dumps(out, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    p.write_text(text)
    print(p, len(text) // 1000, "kB;", len(out["tests"]), "tests")


if __name__ == "__main__":
    main()
