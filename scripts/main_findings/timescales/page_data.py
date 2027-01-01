"""The numbers of the analysis of timescales that the main-findings page shows, in one file.

Reads only the outputs of timescales/autocorrelation.py and timescales/summarise.py
(results/main-findings/timescales) and writes results/main-findings/data/timescales.json. It
computes nothing new except means of the stored curves and the share of stays in a movement
state that last longer than a given time. Local.

  parts        which parts of part B the file holds (``residual``, ``population``)
  results      every row of summary.csv by its name: estimate, interval, p, n, test
  limits       what the fit can recover (timescales_stats.py)
  left_at_10s  autocorrelation at 10 s over that at 1.5 s, cell bodies and behaviour
  lags, curves mean autocorrelation over cell bodies (all, each cell type, each condition, and
               of the onsets of the calcium events) and
               over recordings (speed, angular head velocity, heading); every 0.1 s to 5 s,
               then every 0.5 s
  recordings   per recording: time constants of the behaviour and of the mean over its cells
  mice         per mouse: time constants of the mean over its cells
  cells        per cell body: calcium events, its own fit, autocorrelation at 2 and 10 s and
               summed over lags of 1.5 to 10 s (whole recording and each condition)
  stays        per movement state: share of the complete stays longer than each duration
  population   (when timescales/population.py has run) per recording, kind and component: share
               of the variance, fit, summed autocorrelation; mean curves in ``curves``
  model_cells  (when timescales/residual.py has run) per cell body: share of the variance per
               frame that the encoding model predicts, and the summed autocovariances
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("HM2P_ROOT", str(Path(__file__).resolve().parents[3])))
sys.path.insert(0, str(ROOT / "scripts" / "main_findings"))
import timescales_stats as ts  # noqa: E402

F = ROOT / "results" / "main-findings"
OUT = F / "timescales"
STATES = ("still", "on_the_spot", "travelling")
COUNTS = ("n_", "mice_", "of_cells", "fitted", "max_events")  # columns that hold counts


def num(v, d: int = 5):
    """A value for JSON: floats rounded, None when not finite, other types as they are."""
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (int, np.integer)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        return round(float(v), d) if np.isfinite(v) else None
    return v


def records(frame: pd.DataFrame, columns) -> list[dict]:
    return [
        {c: num(v) for c, v in zip(columns, row, strict=True)} for row in frame[columns].values
    ]


summary = pd.read_csv(OUT / "summary.csv")
cells = pd.read_csv(OUT / "cells.csv", dtype={"animal": str})
recs = pd.read_csv(OUT / "recordings.csv", dtype={"animal": str})
mice = pd.read_csv(OUT / "mice.csv", dtype={"animal": str})
dwell = pd.read_csv(OUT / "dwell.csv")
z = np.load(OUT / "curves.npz")
lags = z["lags"].astype(float)
keep = (lags <= 5.0) | np.isclose(lags * 2, np.round(lags * 2))


def mean(key: str, mask=None) -> list:
    c = z[key].astype(float)
    return [num(v) for v in ts.mean_curve(c if mask is None else c[mask])[keep]]


seconds = np.round(np.r_[np.arange(0.5, 10, 0.5), np.arange(10, 61, 2.0)], 1)
out = dict(
    n_cells=int(len(cells)),
    n_mice=int(cells.animal.nunique()),
    n_recordings=int(cells.exp_id.nunique()),
    recordings_without_marked_tether=int((~recs.tether_marked).sum()),
    # which parts of the analysis the file holds: part A always; of part B the residual of the
    # encoding model and the population components once their scripts have run
    parts=dict(
        residual=(OUT / "curves-residual.npz").exists(),
        population=(OUT / "curves-population.npz").exists(),
    ),
    limits=dict(
        first_lag_s=ts.FIRST_LAG_S,
        min_events_cell=ts.MIN_EVENTS_CELL,
        min_events_pooled=ts.MIN_EVENTS_POOLED,
        shortest_tau_s=1.0,
        longest_tau_s=30.0,
        longest_tau_lags_to_20_s=10.0,
        smoothing_sd_s=0.2,
    ),
    results={
        r["measure"]: {
            k: int(v) if k.startswith(COUNTS) else num(v)
            for k, v in r.items()
            if k != "measure" and not pd.isna(v)
        }
        for r in summary.to_dict("records")
    },
    lags=[num(v, 1) for v in lags[keep]],
    curves=dict(
        cells=mean("cells"),
        onsets=mean("cells_onsets"),
        cells_penk=mean("cells", (cells.celltype == "penk").to_numpy()),
        cells_nonpenk=mean("cells", (cells.celltype == "nonpenk").to_numpy()),
        **{k: mean(f"cells_{k}") for k in ("light", "dark", "still", "moving")},
        **{k: mean(k) for k in ("speed", "ahv", "abs_ahv", "heading")},
    ),
    recordings=records(
        recs,
        [
            "exp_id",
            "animal",
            "celltype",
            "gcamp",
            "minutes",
            "tether_marked",
            "n_cells",
            "n_events",
            "enough_events",
            "tau_cells_s",
            "r2_cells",
            "tau_speed_s",
            "tau_ahv_s",
            "tau_abs_ahv_s",
            "tau_heading_s",
            *[f"stay_median_{s}_s" for s in STATES],
            *[f"stays_{s}" for s in STATES],
        ],
    ),
    mice=records(mice, list(mice.columns)),
    cells=records(
        cells,
        [
            "exp_id",
            "roi",
            "animal",
            "celltype",
            "n_events",
            "tau_s",
            "r2",
            "r_2s",
            "r_10s",
            "area_s",
            "area_light_s",
            "area_dark_s",
            "area_still_s",
            "area_moving_s",
        ],
    ),
    stays=dict(
        seconds=[num(v, 1) for v in seconds],
        longer={
            s: [num((dwell.duration_s[dwell.state == k] > t).mean()) for t in seconds]
            for k, s in enumerate(STATES)
        },
        n={s: int((dwell.state == k).sum()) for k, s in enumerate(STATES)},
    ),
)
if (OUT / "curves-residual.npz").exists():  # part B: what the encoding model leaves
    zr = np.load(OUT / "curves-residual.npz")
    res = pd.read_csv(OUT / "residual-cells.csv")
    for k in (
        "observed",
        "predicted",
        "residual",
        "predicted_share",
        "residual_share",
        "shared_share",
    ):
        out["curves"][f"model_{k}"] = [num(v) for v in ts.mean_curve(zr[k].astype(float))[keep]]
    out["model_cells"] = records(
        res,
        ["exp_id", "roi", "variance_explained", "area_observed_s", "area_shared_share_s"],
    )
if (OUT / "curves-population.npz").exists():  # part B: the population components
    pcs = pd.read_csv(OUT / "population-components.csv", dtype={"animal": str})
    zc = np.load(OUT / "curves-population.npz")["curves"].astype(float)
    for kind in ("total", "residual"):
        for k in (1, 2, 3):
            m = ((pcs.kind == kind) & (pcs.component == k)).to_numpy()
            out["curves"][f"population_{kind}_{k}"] = [num(v) for v in ts.mean_curve(zc[m])[keep]]
    out["population"] = records(
        pcs,
        [
            "exp_id",
            "animal",
            "celltype",
            "kind",
            "component",
            "n_cells",
            "variance_share",
            "tau_s",
            "r2",
            "area_s",
        ],
    )
# what is left at 10 s of the autocorrelation at 1.5 s, for the cell bodies and the behaviour
out["left_at_10s"] = {
    k: num(out["results"][f"r_{k}_10s"]["est"] / out["results"][f"r_{k}_1.5s"]["est"], 3)
    for k in ("cells", "speed", "abs_ahv", "heading")
}
with open(F / "data" / "timescales.json", "w") as fh:
    json.dump(out, fh, allow_nan=False)
r = out["results"]
print(
    f"{out['n_cells']} cell bodies, {out['n_mice']} mice, {out['n_recordings']} recordings; "
    f"time constant of the mean autocorrelation {r['tau_cells']['est']} s "
    f"[{r['tau_cells']['lo']}, {r['tau_cells']['hi']}]; speed {r['tau_speed']['est']} s, "
    f"heading {r['tau_heading']['est']} s"
)
