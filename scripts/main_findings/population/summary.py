"""Population structure over recordings and mice: levels, conditions and the two cell types.

Reads the tables of population/structure.py and writes ``summary.csv`` in the same folder
(results/main-findings/population); the table is also printed.

Tests.
  A recording as its own unit (a level against its shifted copies, one condition against
  another within the recording): the mean over recordings, with a hierarchical bootstrap that
  draws mice and then the recordings of each mouse (``cell_level.cell_test``); ``mice_positive``
  is the number of mice whose own mean is above zero.
  Penk+ against Penk-negative CamKII+: measures per cell over cells
  (``cell_level.group_difference_test``, with ``group_shuffle_check`` for the p value against
  the cell types shuffled over mice and the false-positive rate of the bootstrap); measures
  per recording as one value per mouse with the exact permutation of the cell type over mice
  (``mouse_level.stratified_permutation`` with one stratum). Fibre type is not used.

The periods in which a mouse was held by the tether are not marked in the recordings whose
``bad_behav_times`` is "?" in ``metadata/imaging/experiments.csv``. The comparisons between conditions
are therefore repeated on the recordings in which they are marked.

A recording enters the values per recording of the pairwise correlation with ``MIN_PAIRS`` or
more pairs of cell bodies at least 30 pixels apart. The measures per cell use every cell body
with at least one other cell body 30 pixels away.

Usage: PYTHONPATH=src python scripts/main_findings/population/summary.py
"""

from __future__ import annotations

import csv
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("HM2P_ROOT", str(Path(__file__).resolve().parents[3])))
sys.path.insert(0, str(ROOT / "scripts" / "main_findings"))
from cell_level import cell_test, group_difference_test, group_shuffle_check  # noqa: E402
from mouse_level import stratified_permutation  # noqa: E402

OUT = ROOT / "results" / "main-findings" / "population"
AN = {
    r["animal_id"]: r["celltype"]
    for r in csv.DictReader(open(ROOT / "metadata" / "imaging" / "animals.csv", newline=""))
}
MARKED = {
    r["exp_id"]: r["bad_behav_times"].strip() != "?"
    for r in csv.DictReader(open(ROOT / "metadata" / "imaging" / "experiments.csv", newline=""))
}
SIGNALS = ("total", "residual")
MIN_PAIRS = 10
CONTRASTS = (("light", "dark"), ("moving", "still"))
ROWS: list[dict] = []


def read(name: str) -> pd.DataFrame:
    t = pd.read_csv(OUT / f"{name}.csv")
    t["animal"] = t.exp_id.str.split("_").str[-1]
    t["celltype"] = t.animal.map(AN)
    return t


def over(values, animals, test: bool = True) -> dict:
    """Mean over recordings with its bootstrap interval, and the p value against zero when
    ``test`` (a level such as a participation ratio is described, not tested against zero)."""
    v, a = np.asarray(values, dtype=float), np.asarray(animals).astype(str)
    ok = np.isfinite(v)
    v, a = v[ok], a[ok]
    mice = pd.Series(v).groupby(a).mean()
    out = dict(recordings=int(v.size), mice=int(mice.size), mice_positive=int((mice > 0).sum()))
    if mice.size < 2:
        return dict(est=float(v.mean()) if v.size else np.nan, **out)
    r = cell_test(v, a, statistic=np.mean)
    return dict(est=r["est"], lo=r["lo"], hi=r["hi"], **({"p": r["p"]} if test else {}), **out)


def add(section: str, measure: str, result: dict, **labels) -> None:
    ROWS.append(dict(section=section, measure=measure, **labels, **result))


def spread(v) -> dict:
    """Median and range of the values per recording."""
    v = np.asarray(v, dtype=float)
    v = v[np.isfinite(v)]
    if not v.size:
        return {}
    return dict(median=float(np.median(v)), lowest=float(v.min()), highest=float(v.max()))


def levels(rec: pd.DataFrame, pairs: pd.DataFrame, dist: pd.DataFrame) -> None:
    """Measures 1 to 3 over all bins."""
    r = rec[(rec.condition == "all") & (rec.pairs > 0)]
    for group in ("soma", "control"):
        for sig in SIGNALS:
            g = r[(r.group == group) & (r.signal == sig)]
            lab = dict(group=group, signal=sig)
            add("correlation", "median over pairs", over(g.r_median, g.animal, False), **lab)
            add(
                "correlation",
                "median over pairs of shifted series",
                over(g.null_median, g.animal, False),
                **lab,
            )
            add(
                "correlation",
                "median over pairs minus that of shifted series",
                over(g.r_median - g.null_median, g.animal),
                **lab,
            )
            add(
                "distance",
                "rank correlation of r with distance",
                over(g.rho_distance, g.animal),
                **lab,
            )
    for group in ("soma", "control"):
        w = r[r.group == group].pivot(index="exp_id", columns="signal", values="r_median")
        add(
            "correlation",
            "median over pairs, total minus residual",
            over(w.total - w.residual, w.index.str.split("_").str[-1]),
            group=group,
        )
    far = pairs[pairs.far & (pairs.group == "soma")]
    plain = far.groupby("exp_id").r_plain.median()
    add(
        "correlation",
        "median over pairs, ranks of rate minus prediction (not used)",
        over(plain, plain.index.str.split("_").str[-1], False),
        group="soma",
        signal="residual",
    )
    d = dist[~dist.under_30_px & (dist.pairs > 0)]
    for sig in SIGNALS:
        w = d[d.signal == sig].pivot_table(
            index=["exp_id", "um_from"], columns="group", values=["r_mean", "pairs"]
        )
        if ("r_mean", "control") not in w or ("r_mean", "soma") not in w:
            continue
        w = w.dropna()
        diff = (w["r_mean", "soma"] - w["r_mean", "control"]) * w["pairs", "soma"]
        per = diff.groupby("exp_id").sum() / w["pairs", "soma"].groupby("exp_id").sum()
        add(
            "correlation",
            "cell bodies minus control ROIs at the same distances",
            over(per, per.index.str.split("_").str[-1]),
            group="soma",
            signal=sig,
        )
    for (group, sig, lo, hi), g in d.groupby(["group", "signal", "um_from", "um_to"]):
        add(
            "distance",
            f"mean r, {lo:g} to {hi:g} um",
            dict(
                est=float(np.average(g.r_mean, weights=g.pairs)),
                null=float(np.average(g.null_mean, weights=g.pairs)),
                recordings=int(len(g)),
                mice=int(g.animal.nunique()),
                pairs=int(g.pairs.sum()),
            ),
            group=group,
            signal=sig,
        )
    near = dist[dist.under_30_px & (dist.pairs > 0)]
    for (group, sig), g in near.groupby(["group", "signal"]):
        add(
            "distance",
            "mean r, under 30 px (left out elsewhere)",
            dict(
                est=float(np.average(g.r_mean, weights=g.pairs)),
                recordings=int(len(g)),
                mice=int(g.animal.nunique()),
                pairs=int(g.pairs.sum()),
            ),
            group=group,
            signal=sig,
        )


def matched(dim: pd.DataFrame, ev: pd.DataFrame) -> None:
    """Measures 4 and 5 in sets of cell bodies of one size, all bins."""
    size = int(dim.set_size.iloc[0])
    for sig in SIGNALS:
        g = dim[(dim.condition == "all") & (dim.signal == sig)]
        lab = dict(group="soma", signal=sig)
        for col, name in (
            ("pr", f"participation ratio of {size} cells"),
            ("pr_null", f"participation ratio of {size} cells, shifted"),
            ("dims_shift", "eigenvalues above those of shifted cells"),
            ("dims_holdout", "dimensions at which the held-out prediction stops improving"),
            ("dims_holdout_shifted", "the same for shifted cells"),
            *[
                (f"score_{k}", f"held-out share of variance predicted through {k} dimensions")
                for k in range(1, 6)
            ],
            ("score_1_shifted", "the same through 1 dimension for shifted cells"),
        ):
            result = dict(**over(g[col], g.animal, False), **spread(g[col]))
            add("dimension", name, result, **lab)
        add(
            "dimension",
            "participation ratio minus shifted",
            over(g.pr - g.pr_null, g.animal),
            **lab,
        )
        add(
            "dimension",
            "first eigenvalue minus 95th percentile of shifted",
            over(g.eig1 - g.eig1_null95, g.animal),
            **lab,
        )
    g = ev[ev.condition == "all"]
    for col, name in (
        ("events_per_min", "population events per minute"),
        ("null_per_min", "population events per minute, shifted"),
        ("cells_in_event", f"active cells of {size} in a population event"),
        ("threshold", f"threshold (active cells of {size})"),
    ):
        result = dict(**over(g[col], g.animal, False), **spread(g[col]))
        add("events", name, result, group="soma")
    add(
        "events",
        "share of bins that are events minus shifted",
        over(g.event_share - g.null_share, g.animal),
        group="soma",
    )


def conditions(rec: pd.DataFrame, dim: pd.DataFrame, ev: pd.DataFrame) -> None:
    """One condition against the other within a recording, each against its own shifts."""
    soma = rec[(rec.group == "soma") & (rec.pairs > 0)].assign(
        value=lambda t: t.r_median - t.null_median
    )
    tables = [
        ("median r minus shifted", soma, True),
        ("participation ratio minus shifted", dim.assign(value=dim.pr - dim.pr_null), True),
        (
            "share of event bins minus shifted",
            ev.assign(value=ev.event_share - ev.null_share),
            False,
        ),
        ("population events per minute", ev.assign(value=ev.events_per_min), False),
    ]
    for name, t, by_signal in tables:
        for sig in SIGNALS if by_signal else (None,):
            g = t if sig is None else t[t.signal == sig]
            w = g.pivot(index="exp_id", columns="condition", values="value")
            animal = w.index.str.split("_").str[-1]
            marked = np.array([MARKED[e] for e in w.index])
            for cond in w.columns:  # the level within each condition
                result = over(w[cond].to_numpy(), animal, name.endswith("shifted"))
                add(
                    "conditions, levels",
                    name,
                    result,
                    group="soma",
                    signal=sig or "",
                    contrast=cond,
                )
            for a, b in CONTRASTS:
                if a not in w or b not in w:
                    continue
                diff = (w[a] - w[b]).to_numpy()
                lab = dict(group="soma", signal=sig or "", contrast=f"{a} minus {b}")
                add("conditions", name, over(diff, animal), **lab)
                add(
                    "conditions, tether periods marked",
                    name,
                    over(diff[marked], animal[marked]),
                    **lab,
                )


def cell_types(
    rec: pd.DataFrame, cells: pd.DataFrame, dim: pd.DataFrame, ev: pd.DataFrame
) -> None:
    """Penk+ minus Penk-negative CamKII+."""
    contrast = "Penk+ minus Penk-negative CamKII+"
    for col, name in (
        ("median_total", "median r of a cell with the others, total"),
        ("median_residual", "median r of a cell with the others, residual"),
        ("median_total_matched", "the same within sets of one size, total"),
        ("median_residual_matched", "the same within sets of one size, residual"),
    ):
        if col not in cells:
            continue
        g = cells[np.isfinite(cells[col])]
        t = group_difference_test(g[col], g.animal, g.celltype, "penk")
        c = group_shuffle_check(g[col], g.animal, g.celltype, "penk")
        # one value per mouse: the mean over its cell bodies, five or more
        m = g.groupby("animal").agg(
            v=(col, "mean"), n=(col, "size"), celltype=("celltype", "first")
        )
        m = m[m.n >= 5]
        per_mouse = stratified_permutation(m.v, m.celltype, np.zeros(len(m)), "penk")
        add(
            "cell types, over cells",
            name,
            dict(
                est=t["est"],
                lo=t["lo"],
                hi=t["hi"],
                p=t["p"],
                p_shuffle=c["p_shuffle"],
                p_mouse=per_mouse["p"],
                false_positive=c["false_positive"],
                penk=float(g[col][g.celltype == "penk"].mean()),
                nonpenk=float(g[col][g.celltype != "penk"].mean()),
                cells=f"{t['n_cells'][0]} and {t['n_cells'][1]}",
                mice=f"{t['n_mice'][0]} and {t['n_mice'][1]}",
            ),
            group="soma",
            contrast=contrast,
        )
    soma = rec[(rec.group == "soma") & (rec.condition == "all") & (rec.pairs > 0)]
    d, e = dim[dim.condition == "all"], ev[ev.condition == "all"]
    per_recording = [
        (
            f"median r minus shifted, {s}",
            soma[soma.signal == s].assign(v=lambda t: t.r_median - t.null_median),
        )
        for s in SIGNALS
    ]
    for s in SIGNALS:
        ds = d[d.signal == s]
        per_recording += [
            (f"participation ratio of a set, {s}", ds.assign(v=ds.pr)),
            (f"participation ratio minus shifted, {s}", ds.assign(v=ds.pr - ds.pr_null)),
            (f"eigenvalues above those of shifted cells, {s}", ds.assign(v=ds.dims_shift)),
            (f"dimensions by held-out prediction, {s}", ds.assign(v=ds.dims_holdout)),
        ]
    per_recording += [
        ("population events per minute", e.assign(v=e.events_per_min)),
        ("share of event bins minus shifted", e.assign(v=e.event_share - e.null_share)),
    ]
    for name, t in per_recording:
        m = t.groupby("animal").agg(v=("v", "mean"), celltype=("celltype", "first")).dropna()
        s = stratified_permutation(m.v, m.celltype, np.zeros(len(m)), "penk")
        penk = m.celltype == "penk"
        add(
            "cell types, one value per mouse",
            name,
            dict(
                est=float(m.v[penk].mean() - m.v[~penk].mean()),
                p_mouse=s["p"],
                delta=s["delta"],
                penk=float(m.v[penk].mean()),
                nonpenk=float(m.v[~penk].mean()),
                mice=f"{int(penk.sum())} and {int((~penk).sum())}",
            ),
            group="soma",
            contrast=contrast,
        )


def main() -> None:
    rec, pairs, dist, cells = read("recordings"), read("pairs"), read("distance"), read("cells")
    dim, ev = read("dimension"), read("events")
    # a median over fewer than MIN_PAIRS pairs is too uncertain to count as one recording
    n = rec[(rec.group == "soma") & (rec.condition == "all") & (rec.signal == "total")]
    few = set(n.exp_id[n.pairs < MIN_PAIRS])
    rec = rec[~((rec.group == "soma") & rec.exp_id.isin(few))]
    dist = dist[~((dist.group == "soma") & dist.exp_id.isin(few))]
    pairs = pairs[~((pairs.group == "soma") & pairs.exp_id.isin(few))]
    levels(rec, pairs, dist)
    matched(dim, ev)
    conditions(rec, dim, ev)
    cell_types(rec, cells, dim, ev)
    first = ["section", "measure", "group", "signal", "contrast", "est", "lo", "hi", "p"]
    t = pd.DataFrame(ROWS)
    t = t[[c for c in first if c in t] + [c for c in t if c not in first]]
    t.to_csv(OUT / "summary.csv", index=False)
    n = rec[(rec.group == "soma") & (rec.condition == "all") & (rec.signal == "total")]
    print(
        f"{len(n)} recordings with {MIN_PAIRS} or more pairs of cell bodies ({len(few)} with "
        f"fewer left out of the values per recording), {n.animal.nunique()} mice, "
        f"{int(n.pairs.sum())} pairs at least 30 px apart; "
        f"{dim.exp_id.nunique()} recordings with a set of {int(dim.set_size.iloc[0])}, "
        f"{dim.animal.nunique()} mice"
    )
    with pd.option_context(
        "display.width", 250, "display.max_colwidth", 70, "display.max_rows", 500
    ):
        print(t.to_string(index=False, float_format=lambda v: f"{v:.4g}", na_rep=""))


if __name__ == "__main__":
    main()
