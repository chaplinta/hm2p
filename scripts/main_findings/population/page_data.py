"""The numbers of the population structure that the main-findings page shows, in one file.

Reads the tables of population/structure.py and population/summary.py and writes
results/main-findings/data/population.json. It computes nothing new except counts, the
histograms of the pairwise correlations and the means over recordings of the tables by
distance and by number of active cells. Local.

Contents of the file:
  n               recordings with two or more cell bodies, their mice, cell bodies, pairs and
                  control ROIs; the
                  same for the recordings with ``MIN_PAIRS`` or more pairs, from which the
                  values per recording come (``..._used``), and for those with a set of cell
                  bodies of the matched size; the bin edges of distance; the share of bins in
                  which the rate of a cell body is zero; the largest distance of a pair; how
                  many of the recordings used have the tether periods marked
  extra           numbers of the text that are in no test: share of bins that are population
                  events, observed and shifted, and the largest number of active cells; the
                  range of the smallest shift between two cells of a set; the median
                  correlation of the pairs under 15 pixels and from 15 to 30 pixels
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

from summary import MIN_PAIRS

ROOT = Path(os.environ.get("HM2P_ROOT", str(Path(__file__).resolve().parents[3])))
F = ROOT / "results" / "main-findings"
POP = F / "population"
AN = {
    r["animal_id"]: r["celltype"]
    for r in csv.DictReader(open(ROOT / "metadata" / "imaging" / "animals.csv", newline=""))
}
MARKED = {
    r["exp_id"]: r["bad_behav_times"].strip() != "?"
    for r in csv.DictReader(open(ROOT / "metadata" / "imaging" / "experiments.csv", newline=""))
}
HIST_EDGES = np.round(np.arange(-0.2, 0.62, 0.02), 2)


def value(v):
    """A value for JSON: floats rounded, None when not finite, numpy types made plain."""
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (int, np.integer)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        return float(f"{v:.6g}") if np.isfinite(v) else None  # six significant digits
    if v is None:
        return None
    return int(v) if str(v).isdigit() else str(v)  # a count read from a column of mixed types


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
    # the values per recording of the cell bodies come from the recordings with enough pairs
    few = set(soma.exp_id[soma.pairs < MIN_PAIRS])
    all_pairs = int(soma.pairs.sum())
    rec, dist, pairs = (t[~((t.group == "soma") & t.exp_id.isin(few))] for t in (rec, dist, pairs))
    ctrl = rec[(rec.group == "control") & (rec.condition == "all") & (rec.signal == "total")]
    sets = dim[(dim.condition == "all") & (dim.signal == "total")]
    used = soma[soma.pairs >= MIN_PAIRS]
    near = pairs[~pairs.far & (pairs.group == "soma") & pairs.exp_id.isin(used.exp_id)]
    every = ev[ev.condition == "all"]
    seen = counts[counts.share_of_bins > 0]
    out = dict(
        n=dict(
            recordings=int(cells.exp_id.nunique()),
            mice=int(cells.animal.nunique()),
            cells=int(len(cells)),
            recordings_with_pairs=int((soma.pairs > 0).sum()),
            mice_with_pairs=int(soma[soma.pairs > 0].animal.nunique()),
            pairs=all_pairs,
            control_rois=int(ctrl.cells.sum()),
            control_pairs=int(ctrl.pairs.sum()),
            set_size=int(dim.set_size.iloc[0]),
            recordings_sets=int(len(sets)),
            mice_sets=int(sets.animal.nunique()),
            mice_sets_penk=int(sets[sets.celltype == "penk"].animal.nunique()),
            mice_sets_nonpenk=int(sets[sets.celltype == "nonpenk"].animal.nunique()),
            cells_sets=int(cells.median_total_matched.notna().sum()),
            min_pairs=MIN_PAIRS,
            recordings_used=int(len(used)),
            mice_used=int(used.animal.nunique()),
            mice_used_penk=int(used[used.celltype == "penk"].animal.nunique()),
            mice_used_nonpenk=int(used[used.celltype == "nonpenk"].animal.nunique()),
            cells_used=int(used.cells.sum()),
            pairs_used=int(used.pairs.sum()),
            zero_share=float(used.zero_share.median()),
            max_pair_um=float(pairs[pairs.far & (pairs.group == "soma")].dist_um.max()),
            recordings_tether_marked=int(sum(MARKED[e] for e in used.exp_id)),
            distance_edges_um=sorted(set(dist.um_from[~dist.under_30_px]) | {dist.um_to.max()}),
        ),
        extra=dict(
            event_share=float(every.event_share.mean()),
            event_share_shifted=float(every.null_share.mean()),
            most_active_cells=int(seen.active_cells.max()),
            min_shift_all=[int(every.min_shift.min()), int(every.min_shift.max())],
            min_shift_condition=[
                int(ev[ev.condition != "all"].min_shift.min()),
                int(ev[ev.condition != "all"].min_shift.max()),
            ],
            near_pairs=[
                dict(
                    px_from=lo,
                    px_to=hi,
                    pairs=int(((near.dist_px >= lo) & (near.dist_px < hi)).sum()),
                    median_total=float(
                        near[(near.dist_px >= lo) & (near.dist_px < hi)].r_total.median()
                    ),
                )
                for lo, hi in ((0, 15), (15, 30))
            ],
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
