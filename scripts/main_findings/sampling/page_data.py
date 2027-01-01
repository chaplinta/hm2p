"""The numbers of the behaviour sampling analysis that the main-findings page shows, in one file.

Reads only the tables that sampling/measures.py wrote (results/main-findings/sampling) and
writes results/main-findings/data/sampling.json. It computes nothing new except medians and
ranges over recordings and mice, and the share of the time in the dead-end squares with the
heading into the dead end and towards its open side, from the per-square tables. No number in
the file comes from simulated activity (``simulation.done`` is false). Local.

Layout of the file
  n_recordings, n_mice, n_mice_by_celltype, n_tether_unmarked, settings, criterion, simulation
  layout                  heading bins, squares, quarters, wall configurations, squares per kind
  conditions[condition]   median, min, max and n over recordings of every measure; ``place``
                          has the plug-in value, the value of the time shifts and their
                          difference as shares of the entropy of heading (1 - ratio)
  light_dark              the rows of light-dark.csv
  celltype, tether, mice  moving frames, no test
  statement               the criterion and one row per recording
  recordings              one entry per recording with its values in every condition
  examples                per-square tables (moving frames) of the recordings with the most and
                          the fewest squares that meet condition (a)

Usage: PYTHONPATH=src results/venv-qc/bin/python scripts/main_findings/sampling/page_data.py
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from measures import MIN_LEFT, MIN_SQUARES, N_HEAD  # settings, as measures.py applied them

ROOT = Path(os.environ.get("HM2P_ROOT", str(Path(__file__).resolve().parents[3])))
F = ROOT / "results" / "main-findings"
S = F / "sampling"
PLACES = ("square", "quarter", "walls")
KINDS = ("dead_end", "corridor", "t_junction")
QUAD = ("xpos", "ypos", "xneg", "yneg")
SIDE = {"+x": 0, "+y": 1, "-x": 2, "-y": 3}  # heading quadrant that points at an open side
COUNTS = ("squares_passes", "squares_passes_frames", "squares_seconds", "passes")
ID = ["exp_id", "animal", "celltype", "tether_marked"]


def num(v, d: int = 5):
    """A number for JSON: rounded, None when it is not finite; other values as they are.

    Five decimals, so that a share shown in per cent with one decimal rounds as the full value.
    """
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (int, float, np.integer, np.floating)):
        return round(float(v), d) if np.isfinite(v) else None
    return v


def record(row) -> dict:
    return {k: num(v) for k, v in dict(row).items()}


def spread(x) -> dict:
    """Median and range of one value per recording (or per mouse), with their number."""
    x = pd.Series(x, dtype=float).dropna()
    return dict(median=num(x.median()), min=num(x.min()), max=num(x.max()), n=int(len(x)))


def dead_ends(exp_id: str) -> pd.DataFrame:
    """Per condition: time in the dead-end squares with the heading into the dead end, towards
    its open side and in all, and in how many of them the most occupied quadrant points in."""
    d = pd.read_csv(S / "recordings" / f"{exp_id}.csv")
    d = d[d.type == "dead_end"]
    sec = d[[f"s_{q}" for q in QUAD]].to_numpy()
    side, row = d.open_sides.map(SIDE).to_numpy(), np.arange(len(d))
    t = pd.DataFrame(
        dict(
            exp_id=exp_id,
            condition=d.condition.to_numpy(),
            into=sec[row, (side + 2) % 4],
            towards=sec[row, side],
            total=sec.sum(axis=1),
            top_into=sec.argmax(axis=1) == (side + 2) % 4,
            squares=1,
        )
    )
    t = t.groupby(["exp_id", "condition"], sort=False).sum().reset_index()
    return t.assign(dead_end_into=t.into / t.total, dead_end_towards=t.towards / t.total)


s = pd.read_csv(S / "summary.csv", dtype={"animal": str})
mi = pd.read_csv(S / "mi.csv", dtype={"animal": str})
mice = pd.read_csv(S / "mice.csv", dtype={"animal": str})
st = pd.read_csv(S / "statement.csv", dtype={"animal": str})
settings = json.loads((S / "edges.json").read_text())
s = s.merge(pd.concat([dead_ends(e) for e in s.exp_id.unique()]), on=["exp_id", "condition"])
for p in PLACES:
    s[f"plugin_{p}"] = 1 - s[f"ratio_{p}"]
    s[f"shifts_{p}"] = 1 - s[f"ratio_{p}_null"]
    s[f"bits_{p}"] = s[f"share_{p}"] * s.heading_entropy
mi["pair"] = mi.a + "-" + mi.b


def condition(name: str) -> dict:
    d, m = s[s.condition == name], mi[mi.condition == name]
    return dict(
        frames=spread(d.frames),
        minutes=spread(d.minutes),
        heading_entropy=spread(d.heading_entropy),
        place={
            p: {k: spread(d[f"{k}_{p}"]) for k in ("plugin", "shifts", "share", "bits")}
            for p in PLACES
        },
        walls_of_square={
            **spread(d.walls_of_square),
            "above_one": int((d.walls_of_square > 1).sum()),
        },
        quadrants={
            k: dict(one=spread(d[f"quadrants1_{k}"]), two=spread(d[f"quadrants2_{k}"]))
            for k in KINDS
        },
        dead_end=dict(
            into=spread(d.dead_end_into),
            towards=spread(d.dead_end_towards),
            top_into=int(d.top_into.sum()),
            squares=int(d.squares.sum()),
        ),
        counts={k: spread(d[k]) for k in COUNTS},
        mi={
            pair: dict(
                plugin=spread(g.mi),
                shifts=spread(g.mi_null),
                corrected=spread(g.mi_corrected),
                above_shifts=int((g.mi > g.mi_null_hi).sum()),
                entropy_a=num(g.entropy_a.median()),
                entropy_b=num(g.entropy_b.median()),
            )
            for pair, g in m.groupby("pair", sort=False)
        },
    )


def recording(exp_id: str) -> dict:
    d = s[s.exp_id == exp_id]
    keep = [c for c in d.columns if c not in (*ID, "condition", "into", "towards", "total")]
    pairs = mi[(mi.exp_id == exp_id) & mi.condition.isin(("all", "moving"))]
    return dict(
        **record(d.iloc[0][ID]),
        conditions={r.condition: record(r[keep]) for _, r in d.iterrows()},
        mi={
            c: {r.pair: [num(r.mi), num(r.mi_null), num(r.mi_corrected)] for r in g.itertuples()}
            for c, g in pairs.groupby("condition", sort=False)
        },
    )


def example(exp_id: str) -> dict:
    """Per-square table of one recording, moving frames, with the heading occupancy."""
    d = pd.read_csv(S / "recordings" / f"{exp_id}.csv")
    d = d[d.condition == "moving"]
    heading = [c for c in d.columns if c.startswith("heading_") and c != "heading_entropy"]
    plain = [c for c in d.columns if c not in (*heading, "exp_id", "condition")]
    return dict(
        exp_id=exp_id,
        squares=[
            {**record(r[plain]), "heading": r[heading].astype(int).tolist()}
            for _, r in d.iterrows()
        ],
    )


moving = s[s.condition == "moving"]
by_mouse = mice[mice.condition == "moving"]
shown = ["share_square", "share_quarter", "walls_of_square", *COUNTS[:3]]
order = st.sort_values(["squares_passes", "exp_id"]).exp_id.tolist()
maze = pd.read_csv(S / "recordings" / f"{order[0]}.csv").query("condition == 'moving'")
layout = dict(
    heading_bins=N_HEAD,
    heading_bin_deg=num(360 / N_HEAD),
    heading_entropy_max=num(np.log2(N_HEAD)),
    squares=int(len(maze)),
    quarters=int(4 * len(maze)),
    wall_configurations=int(maze.open_sides.nunique()),
    **{k: int((maze.type == k).sum()) for k in KINDS},
)
out = dict(
    date="2027-01-01",
    n_recordings=int(s.exp_id.nunique()),
    n_mice=int(s.animal.nunique()),
    n_mice_by_celltype={k: int(v) for k, v in by_mouse.celltype.value_counts().items()},
    n_tether_unmarked=int((~moving.tether_marked).sum()),
    settings=settings,
    layout=layout,
    criterion=dict(
        frames="moving",
        a="at least min_squares squares in which min_quadrants or more heading quadrants have "
        "min_passes or more passes each, a pass counted in the quadrant of its mean heading",
        b="a quarter of a maze square leaves at least min_left of the entropy of heading",
        min_squares=MIN_SQUARES,
        min_left=MIN_LEFT,
        min_quadrants=settings["min_quadrants"],
        min_passes=settings["min_passes"],
        note="necessary conditions on the behaviour; not a test on activity",
    ),
    simulation=dict(
        done=False,
        note="activity of known tuning was not simulated: CLAUDE.md forbids simulated data "
        "outside unit tests and the rule was not set aside",
    ),
    conditions={c: condition(c) for c in s.condition.unique()},
    light_dark=[record(r) for _, r in pd.read_csv(S / "light-dark.csv").iterrows()],
    celltype={
        k: dict(n_mice=int(len(g)), **{c: spread(g[c]) for c in shown})
        for k, g in by_mouse.groupby("celltype")
    },
    tether={
        k: {c: spread(g[c]) for c in shown}
        for k, g in moving.groupby(moving.tether_marked.map({True: "marked", False: "unmarked"}))
    },
    mice=[
        record(r)
        for _, r in by_mouse[["animal", "celltype", "recordings", "minutes", *shown]].iterrows()
    ],
    statement=dict(
        met=int(st.estimable.sum()),
        met_a=int(st.meets_a.sum()),
        met_b=int(st.meets_b.sum()),
        met_passes_frames=int(st.estimable_passes_frames.sum()),
        mice_with_a_recording_that_meets_it=int(st.groupby("animal").estimable.any().sum()),
        entropy_left_quarter=spread(st.entropy_left_quarter),
        recordings=[record(r) for _, r in st.iterrows()],
    ),
    recordings=[recording(e) for e in s.exp_id.unique()],
    examples=dict(most=example(order[-1]), fewest=example(order[0])),
)
with open(F / "data" / "sampling.json", "w") as fh:
    json.dump(out, fh, allow_nan=False)
c = out["conditions"]["moving"]
print(
    f"{out['n_recordings']} recordings, {out['n_mice']} mice; moving frames: square "
    f"{100 * c['place']['square']['share']['median']:.1f} % of the entropy of heading, quarter "
    f"{100 * c['place']['quarter']['share']['median']:.1f} %; criterion met in "
    f"{out['statement']['met']} recordings; examples {order[-1]} and {order[0]}"
)
