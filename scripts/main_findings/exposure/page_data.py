"""The numbers of the exposure analysis for the main-findings page, gathered in one file.

Reads the tables of exposure/compute.py (recordings.csv, courses.csv, junctions.csv and
summary.json) and writes results/main-findings/data/exposure.json. It computes nothing new
except medians, ranges and counts over the rows of those tables. Local.

The file holds, for the section on the page: ``recordings`` (one row per recording with the
cell type, the order of recording, what is known of the exposure, the tether marks and every
measure, for the charts and the table), ``each`` (median and range of every measure over the
recordings), ``courses`` (first against last recording of the mice recorded more than once; a
description, ``descriptive`` is true and there is no test), ``within`` (last against first
third of a recording, with interval, p and numbers of mice), ``celltype`` (the two cell types
at the first recording, with the test) and ``known_first`` (the mice at a known first
exposure; a description).
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("HM2P_ROOT", str(Path(__file__).resolve().parents[3])))
F = ROOT / "results" / "main-findings"
EXP = F / "exposure"
CENSORED = {"min_to_half": "half_censored", "min_to_90": "most_censored"}
ENTROPIES = ("choice_entropy", "junction_entropy")
MARKS = [
    "exp_id",
    "animal",
    "celltype",
    "date_rank",
    "days_since_first",
    "exposure",
    "bad_times",
    "bad_min",
    "tether_note",
]


def num(v, d: int = 4):
    """A float for JSON: rounded, None when it is not finite."""
    v = float(v)
    return round(v, d) if np.isfinite(v) else None


def records(df: pd.DataFrame) -> list[dict]:
    """Rows of a table as dicts, with missing values as None."""
    return json.loads(df.to_json(orient="records", double_precision=4))


def spread(v: pd.Series) -> dict:
    v = v.dropna()
    return dict(median=num(v.median()), min=num(v.min()), max=num(v.max()), n=int(v.size))


with open(EXP / "summary.json") as fh:
    S = json.load(fh)
rec = pd.read_csv(EXP / "recordings.csv", dtype={"animal": str})
cour = pd.read_csv(EXP / "courses.csv", dtype={"animal": str})
junc = pd.read_csv(EXP / "junctions.csv")
squares = dict(zip(("min_to_half", "min_to_90"), S["squares_for_half_and_90"], strict=True))
LABEL = {  # measure: (name on the page, unit)
    "squares": (f"Squares visited, of {S['n_squares']}", "squares"),
    "min_to_half": (f"Time to {squares['min_to_half']} squares", "min of route"),
    "min_to_90": (f"Time to {squares['min_to_90']} squares", "min of route"),
    "moves_per_min": ("Moves between squares", "per min"),
    "dead_entries_per_min": ("Dead-end entries", "per min"),
    "return_share": (
        f"Dead-end entries followed by a return within {S['return_s']:.0f} s",
        "share",
    ),
    "repeat_share": ("Dead-end entries into the dead end entered before", "share"),
    "directness": ("Directness between dead ends", "shortest path / moves made"),
    "back_share": ("Junction passes that go back", "share"),
    "choice_entropy": ("Entropy of the arm out given junction and arm in", "bits"),
    "junction_entropy": ("Entropy of the arm out given the junction", "bits"),
}
first = rec[rec.date_rank == 1]
multi = rec[rec.n_recordings > 1]
start = pd.to_datetime(rec.exp_id.str[:17], format="%Y%m%d_%H_%M_%S")
gap_h = start.groupby(rec.animal).diff().dt.total_seconds().dropna() / 3600.0

each = {m: spread(rec[m]) for m in LABEL}
for m, flag in CENSORED.items():
    each[m].update(not_reached=int(rec[flag].sum()), max_reached=num(rec.loc[~rec[flag], m].max()))
for m in ENTROPIES:
    each[m].update(
        walk=spread(rec[f"{m}_walk"]), below_walk=int((rec[m] < rec[f"{m}_walk"]).sum())
    )


def overlap(k: pd.DataFrame, m: str) -> bool:
    """Whether the ranges of the two cell types overlap in measure ``m``."""
    a, b = k.loc[k.celltype == "penk", m], k.loc[k.celltype == "nonpenk", m]
    return bool(max(a.min(), b.min()) <= min(a.max(), b.max()))


known = rec[rec.exposure == "first"]
geno = S["celltype_first_recording"]
flags = list(CENSORED.values())
out = dict(
    window_min=S["window_min"],
    return_s=S["return_s"],
    n_squares=S["n_squares"],
    squares_needed=squares,
    passes_per_entropy=S["passes_per_entropy"],
    entropy_draws=S["entropy_draws"],
    min_events=S["min_events"],
    measures=[
        dict(key=m, label=a, unit=u, censored=CENSORED.get(m)) for m, (a, u) in LABEL.items()
    ],
    n=dict(
        recordings=int(len(rec)),
        mice=int(rec.animal.nunique()),
        penk=int((first.celltype == "penk").sum()),
        nonpenk=int((first.celltype == "nonpenk").sum()),
        recorded_more_than_once=int(multi.animal.nunique()),
        recorded_once=int((first.n_recordings == 1).sum()),
        excluded_for_imaging=int(rec.excluded_for_imaging.sum()),
    ),
    recordings=records(rec),
    each=each,
    all_squares=int((rec.squares == S["n_squares"]).sum()),
    route_min=dict(**spread(rec.route_min), below_20=int((rec.route_min < 20).sum())),
    junction_back={
        role: dict(
            junctions=int(g.junction.nunique()),
            passes=int(g.passes.sum()),
            back=int(g.back.sum()),
            share=num(g.back.sum() / g.passes.sum()),
        )
        for role, g in junc.groupby("role")
    },
    courses=dict(
        descriptive=True,
        note="First against last recording of the mice recorded more than once; no test.",
        animals=sorted(multi.animal.unique().tolist()),
        start_known_first=int((multi[multi.date_rank == 1].exposure == "first").sum()),
        gap_hours_min=num(gap_h.min(), 2),
        gap_days_max=num(gap_h.max() / 24.0, 2),
        days_first_to_last=spread(multi.groupby("animal").days_since_first.max()),
        direction=S["first_against_last_recording"],
        rows=records(cour),
    ),
    first_by_exposure={
        k: dict(
            n=int(len(g)),
            penk=int((g.celltype == "penk").sum()),
            nonpenk=int((g.celltype == "nonpenk").sum()),
            min_to_90=[num(g.min_to_90.min()), num(g.min_to_90.max())],
            not_reached=int(g.most_censored.sum()),
        )
        for k, g in first.groupby("exposure")
    },
    within=dict(
        test="Mean over recordings of last third minus first third; 95 % interval and p from "
        "a bootstrap that resamples mice and then recordings (cell_level.cell_test).",
        third_min=spread(rec.duration_min / 3.0),
        rows=S["within_recording"],
    ),
    celltype=dict(
        test="Exact permutation of the cell type over mice, one value per mouse "
        "(mouse_level.stratified_permutation). delta is Cliff's delta, positive when the "
        "Penk-negative CamKII+ mice are higher. p values are not corrected.",
        rows=geno,
        delta=[min(r["delta"] for r in geno), max(r["delta"] for r in geno)],
        p=[min(r["p"] for r in geno), max(r["p"] for r in geno)],
        per_mouse=records(first[[*MARKS, *LABEL, *flags]]),
    ),
    known_first=dict(
        descriptive=True,
        note="Mice at a known first exposure to the maze; too few for a test.",
        penk=int((known.celltype == "penk").sum()),
        nonpenk=int((known.celltype == "nonpenk").sum()),
        ranges_overlap=[m for m in LABEL if overlap(known, m)],
        mice=records(known[[*MARKS, *LABEL, *flags]]),
    ),
    tether=dict(
        states=S["bad_times"],
        bad_min=spread(rec.loc[rec.bad_times == "periods given", "bad_min"]),
        notes=records(rec.loc[rec.tether_note.notna(), ["exp_id", "animal", "tether_note"]]),
        repeated_mice_that_differ=int(
            sum(g.bad_times.iloc[0] != g.bad_times.iloc[-1] for _, g in multi.groupby("animal"))
        ),
    ),
    check_against_behaviour_json=S["thirds_against_behaviour_json"],
)

with open(F / "data" / "exposure.json", "w") as fh:
    json.dump(out, fh, allow_nan=False)
w = {r["measure"]: r for r in out["within"]["rows"]}["moves_per_min"]
d = {r["measure"]: r for r in out["courses"]["direction"]}["moves_per_min"]
print(
    f"{out['n']['recordings']} recordings, {out['n']['mice']} mice ({out['n']['penk']} Penk+, "
    f"{out['n']['nonpenk']} Penk-negative CamKII+); moves per min, last minus first third "
    f"{w['change']:.1f} ({w['lo']:.1f} to {w['hi']:.1f}), lower in {w['mice_down']} of "
    f"{w['n_mice']} mice; last minus first recording lower in {d['down']} of "
    f"{out['n']['recorded_more_than_once']} mice; cell types, p {out['celltype']['p'][0]:.2f} "
    f"to {out['celltype']['p'][1]:.2f}"
)
