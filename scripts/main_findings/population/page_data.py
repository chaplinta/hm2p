"""The numbers of the population structure that the main-findings page shows, in one file.

Reads the tables of population/structure.py and population/summary.py and writes
results/main-findings/data/population.json. It computes nothing new except counts, the
histograms of the pairwise correlations and the means over recordings of the tables by
distance and by number of active cells. Local.

Contents of the file:
  n               recordings, mice, cell bodies, control ROIs and pairs in the analysis, and
                  the same for the recordings with a set of cell bodies of the matched size;
                  the bin edges of distance; how many recordings have the tether periods marked
  results         every row of summary.csv: section, measure, group of ROIs, series (total or
                  residual), contrast, estimate, interval, p, the value under the null where
                  there is one, and n. The text of the section takes its numbers from here
  recordings      one row per recording, group, series and condition (median r over pairs,
                  the same for shifted series, rank correlation of r with distance)
  distance        per group, series and bin of distance: mean r over recordings weighted by
                  pairs, the same with the cells exchanged, pairs and recordings; and the rows
                  per recording
  pairs           histograms of r over the pairs at least 30 px apart, per group and series
  dimension       one row per recording, series and condition, sets of the matched size
  events          one row per recording and condition, sets of the matched size
  event_counts    share of bins by number of active cells of a set, observed and shifted: mean
                  over recordings, and per recording
  cells           one row per cell body: median r with the others

Usage: PYTHONPATH=src python scripts/main_findings/population/page_data.py
"""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("HM2P_ROOT", str(Path(__file__).resolve().parents[3])))
F = ROOT / "results" / "main-findings"
POP = F / "population"
AN = {
    r["animal_id"]: r["celltype"]
    for r in csv.DictReader(open(ROOT / "metadata" / "animals.csv", newline=""))
}
MARKED = {
    r["exp_id"]: r["bad_behav_times"].strip() != "?"
    for r in csv.DictReader(open(ROOT / "metadata" / "experiments.csv", newline=""))
}
HIST_EDGES = np.round(np.arange(-0.2, 0.62, 0.02), 2)


def value(v):
    """A value for JSON: floats rounded, None when not finite, numpy types made plain."""
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (int, np.integer)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        return round(float(v), 5) if np.isfinite(v) else None
    return None if v is None else str(v)


def records(t: pd.DataFrame) -> list[dict]:
    """Rows of a table as dictionaries; empty cells are left out."""
    return [
        {k: value(v) for k, v in row.items() if value(v) is not None}
        for row in t.to_dict(orient="records")
    ]


def read(name: str) -> pd.DataFrame:
    t = pd.read_csv(POP / f"{name}.csv")
    if "exp_id" in t:
        t["animal"] = t.exp_id.str.split("_").str[-1]
        t["celltype"] = t.animal.map(AN)
    return t


def weighted(t: pd.DataFrame, keys: list[str], cols: list[str], weight: str) -> pd.DataFrame:
    """Mean of ``cols`` over the rows of each group of ``keys``, weighted by ``weight``."""
    rows = []
    for key, g in t.groupby(keys, dropna=False):
        row = dict(zip(keys, key if isinstance(key, tuple) else (key,), strict=True))
        for c in cols:
            ok = g[c].notna() & (g[weight] > 0)
            row[c] = float(np.average(g[c][ok], weights=g[weight][ok])) if ok.any() else np.nan
        rows.append(dict(**row, pairs=int(g[weight].sum()), recordings=int((g[weight] > 0).sum())))
    return pd.DataFrame(rows)


def main() -> None:
    summary, rec, pairs = read("summary"), read("recordings"), read("pairs")
    dist, dim, ev, counts, cells = (
        read("distance"),
        read("dimension"),
        read("events"),
        read("event-counts"),
        read("cells"),
    )
    soma = rec[(rec.group == "soma") & (rec.condition == "all") & (rec.signal == "total")]
    ctrl = rec[(rec.group == "control") & (rec.condition == "all") & (rec.signal == "total")]
    sets = dim[(dim.condition == "all") & (dim.signal == "total")]
    out = dict(
        n=dict(
            recordings=int(cells.exp_id.nunique()),
            mice=int(cells.animal.nunique()),
            cells=int(len(cells)),
            recordings_with_pairs=int((soma.pairs > 0).sum()),
            mice_with_pairs=int(soma[soma.pairs > 0].animal.nunique()),
            pairs=int(soma.pairs.sum()),
            control_rois=int(ctrl.cells.sum()),
            control_pairs=int(ctrl.pairs.sum()),
            set_size=int(dim.set_size.iloc[0]),
            recordings_sets=int(len(sets)),
            mice_sets=int(sets.animal.nunique()),
            mice_sets_penk=int(sets[sets.celltype == "penk"].animal.nunique()),
            mice_sets_nonpenk=int(sets[sets.celltype == "nonpenk"].animal.nunique()),
            cells_sets=int(cells.median_total_matched.notna().sum()),
            recordings_tether_marked=int(sum(MARKED[e] for e in soma.exp_id)),
            distance_edges_um=sorted(set(dist.um_from[~dist.under_30_px]) | {dist.um_to.max()}),
        ),
        results=records(summary),
        recordings=records(rec),
        distance=dict(
            mean=records(
                weighted(
                    dist,
                    ["group", "signal", "under_30_px", "um_from", "um_to"],
                    ["r_mean", "null_mean"],
                    "pairs",
                )
            ),
            per_recording=records(dist),
        ),
        pairs=dict(
            edges=HIST_EDGES.tolist(),
            counts={
                f"{g}_{s}": np.histogram(
                    pairs[pairs.far & (pairs.group == g)][f"r_{s}"].clip(
                        HIST_EDGES[0], HIST_EDGES[-1]
                    ),
                    HIST_EDGES,
                )[0].tolist()
                for g in ("soma", "control")
                for s in ("total", "residual")
            },
        ),
        dimension=records(dim),
        events=records(ev),
        event_counts=dict(
            mean=records(
                counts.groupby("active_cells", as_index=False)[
                    ["share_of_bins", "share_shifted"]
                ].mean()
            ),
            per_recording=records(counts),
        ),
        cells=records(cells),
    )
    (F / "data").mkdir(exist_ok=True)
    with open(F / "data" / "population.json", "w") as fh:
        json.dump(out, fh, allow_nan=False)
    n = out["n"]
    print(
        f"{n['cells']} cell bodies, {n['recordings']} recordings, {n['mice']} mice; {n['pairs']} "
        f"pairs in {n['recordings_with_pairs']} recordings; sets of {n['set_size']} in "
        f"{n['recordings_sets']} recordings of {n['mice_sets']} mice; "
        f"{len(out['results'])} results"
    )


if __name__ == "__main__":
    main()
