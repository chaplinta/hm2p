"""Tests of the measures of strategy/ over recordings: reference, lights, time and cell type.

Every measure has one value per recording. Contrasts:

  reference      value minus what the reference of the measure gives: the recording's own walk
                 without memory (sequences), other squares of the same class or chance (home
                 base), passes without the sign of hesitation (deliberation)
  tether marked  the same in the 15 recordings in which the periods held by the tether are
                 marked and left out of the route
  light          lights on minus off; also without the first light cycle where stored
  time           last minus first third or half of the recording
  type           Penk+ minus Penk-CamKII+ mice, for the value minus its reference; also with the
                 cell types exchanged over the mice (``p_shuffle``)

Estimate: mean over recordings. Interval and p: bootstrap of mice, then of the recordings of each
mouse drawn (cell_level.py). Peeks are tested over peeks, resampled within mice. ``q``: Benjamini
and Hochberg over the tests of one contrast.

Writes tests.csv to results/main-findings/strategy. Local, half a minute.

Usage: PYTHONPATH=src python scripts/main_findings/strategy/tests.py
"""

from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cell_level import cell_test, group_difference_test, group_shuffle_check  # noqa: E402
from routes import OUT, sheet  # noqa: E402

PAIRS = (("light", "dark", "light"),
         ("light, after the first cycle", "dark, after the first cycle", "light, first cycle out"),
         ("last third", "first third", "time"), ("second half", "first half", "time"))  # fmt: skip
WALKS = ("random", "kinds", "own")
NO_REFERENCE = ("n", "expected", "share")  # endings of columns that only describe a measure


def collect(info: pd.DataFrame) -> list[dict]:
    """Every test to run, as its labels and its values per recording."""
    jobs: list[dict] = []
    marked = info.set_index("exp_id").tether_marked
    kind = info.set_index("exp_id").celltype

    def add(family, measure, contrast, d: pd.Series, **k):
        d = d.dropna()
        if len(d) >= 8 and d.index.str[-7:].nunique() >= 6:
            jobs.append(dict(family=family, measure=measure, contrast=contrast, d=d, **k))

    def compare(family, measure, wide: pd.DataFrame, reference=True):
        """``wide``: recordings by condition, already minus the reference if there is one."""
        if "all" in wide:
            d = wide["all"]
            if reference:
                add(family, measure, "reference", d)
                add(family, measure, "tether marked", d[marked[d.index]])
            add(family, measure, "type", d, kind=kind)
        for a, b, name in PAIRS:
            if a in wide and b in wide:
                add(family, measure, name, wide[a] - wide[b])

    def wide_of(t, value):
        return t.assign(v=value).pivot(index="exp_id", columns="condition", values="v")

    for family, name in (("home base", "homebase"), ("hesitation", "deliberation")):
        t = pd.read_csv(OUT / f"{name}.csv")
        for m, g in t.groupby("measure", sort=False):
            ref = g.null.notna().any()
            w = wide_of(g, g.value - g.null if ref else g.value)
            if family == "home base" and "all" not in w:
                for c in w:
                    add(family, f"{m}: {c}", "reference", w[c])
                    add(family, f"{m}: {c}", "tether marked", w[c][marked[w.index]])
                    add(family, f"{m}: {c}", "type", w[c], kind=kind)
            else:
                compare(family, m, w, reference=ref)
    t = pd.read_csv(OUT / "sequences.csv")
    for m, g in t.groupby("measure", sort=False):
        if m.split(", ")[-1] in NO_REFERENCE:
            continue
        for w in WALKS:
            x = wide_of(g, g.value - g[w])
            if w == "own":
                compare("sequence", m, x)
            else:
                add("sequence", f"{m}, against {w}", "reference", x["all"])
        if m == "cover":
            g = g.set_index("exp_id")
            add("sequence", "cover, against early", "reference", g.value - g.early)
    t = pd.read_csv(OUT / "choices-rates.csv")
    for m, g in t.groupby("measure", sort=False):
        compare("steps", m, wide_of(g, g.value), reference=False)
    return jobs


def run(job: dict) -> dict:
    d = job.pop("d")
    mice = d.index.str[-7:].to_numpy()
    kind = job.pop("kind", None)
    if kind is not None:
        k = kind[d.index].to_numpy()
        r = group_difference_test(d.to_numpy(), mice, k, "penk", n_boot=4000)
        r["p_shuffle"] = group_shuffle_check(d.to_numpy(), mice, k, "penk", n_boot=500)[
            "p_shuffle"
        ]
        n = dict(n=int(sum(r.pop("n_cells"))), mice=int(sum(r.pop("n_mice"))))
        return job | r | n | {"a": d[k == "penk"].mean(), "b": d[k != "penk"].mean()}
    r = cell_test(d.to_numpy(), mice, statistic=np.mean)
    per = d.groupby(mice).mean()
    n = dict(n=r.pop("n_cells"), mice=r.pop("n_mice"))
    return job | r | n | {"mice_above": int((per > 0).sum())}


def peeks(info: pd.DataFrame) -> list[dict]:
    """After a peek into an arm ahead: taking that arm, minus its usual share. Over peeks."""
    k = pd.read_csv(OUT / "deliberation-peeks.csv")
    k["d"] = k.took - k.usual
    marked = set(info[info.tether_marked].exp_id)
    kind = k.animal.astype(str).map(dict(zip(info.animal, info.celltype, strict=True)))
    sets = {
        "reference": k.d.notna(),
        "head back at the centre of the junction": k.back_to <= 0.1,
        "went ahead": k.arm_out != k.arm_in,
        "tether marked": k.exp_id.isin(marked),
        "light": k.light == 1,
        "dark": k.light == 0,
        "penk": kind == "penk",
        "nonpenk": kind == "nonpenk",
    }
    out = []
    for c, m in sets.items():
        g = k[m]
        r = cell_test(g.d, g.animal.astype(str), statistic=np.mean)
        per = g.groupby("animal").d.mean()
        out.append(dict(family="peek", measure="peeked arm taken", contrast=c, a=g.took.mean(),
                        b=g.usual.mean(), n=r.pop("n_cells"), mice=r.pop("n_mice"),
                        mice_above=int((per > 0).sum()), **r))  # fmt: skip
    return out


def main() -> None:
    info = sheet()
    jobs = collect(info)
    with ProcessPoolExecutor(5) as ex:
        rows = list(ex.map(run, jobs, chunksize=8))
    t = pd.DataFrame(rows + peeks(info))
    t["q"] = t.groupby("contrast").p.transform(lambda p: false_discovery_control(p))
    t.to_csv(OUT / "tests.csv", index=False)
    show = ["measure", "contrast", "est", "lo", "hi", "p", "q", "n", "mice", "mice_above", "a", "b",
            "p_shuffle"]  # fmt: skip
    with pd.option_context("display.width", 250, "display.max_colwidth", 60):
        for c, g in t.groupby("contrast", sort=False):
            g = g if c in ("reference", "tether marked") else g[g.p < 0.05]
            print(f"\n{c}: {(t.contrast == c).sum()} tests")
            print(g[show].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
