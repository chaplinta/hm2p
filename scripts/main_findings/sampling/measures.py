"""Joint sampling of heading, place, speed and angular head velocity in each recording.

Which combinations of the behavioural variables does a recording sample, how strongly do they
depend on one another, and how far is heading fixed by place? Behaviour only, no activity.
Local, read-only.

Recordings: the 23 with ``exclude != 1``. Behaviour at the imaging frames from
``egocentric/compute.py::load_behaviour``. Frames: not bad, head in a maze square, and
heading, speed, angular head velocity and movement state known.

Conditions
  all, moving                 every such frame; those on the spot or travelling
  light, dark                 lights on, lights off. The condition with more frames is thinned
                              at random, without replacement, to the number of the other.
  moving_light, moving_dark   the same among the moving frames

Variables
  heading  36 bins of 10 deg in the frame of the maze (0 deg: +x, 90 deg: +y, down the image)
  square   the 23 maze squares
  quarter  a quarter of a maze square (92), as in the strict design of encoding/pilot.py
  walls    which sides of the square are open: 9 kinds among the 23 squares. Two squares with
           the same open sides are the same place for this variable, so what it says about
           heading follows from the layout of the corridors alone.
  speed    5 bins, and angular head velocity, 7 bins symmetric about zero. The edges are the
           same in every recording: quantiles of the moving frames of all recordings pooled
           (``pooled_edges``), written to ``edges.json``.
  state    still, on the spot, travelling

Measures, per recording and condition
  1  H(heading | place) / H(heading) for place = square, quarter and walls, with the same ratio
     for place shifted in time against heading (mean and 2.5th to 97.5th percentile of the
     shifts). ``share_<place>`` = ratio of the shifts minus the observed ratio: the share of
     the entropy of heading that place accounts for, without the bias of the estimate.
     ``walls_of_square`` = share_walls / share_square.
  2  Mutual information between each pair of heading, square, speed, angular head velocity
     and movement state, observed and for the same shifts; ``mi_corrected`` is the difference.
  3  Passes (``sampling_stats.passes``: one stay in a square). Per square the passes in each
     heading quadrant, counted by the mean heading of the pass and by the quadrants in which
     the pass has a frame; per recording the squares in which at least three quadrants have
     five or more passes. For reference the same with seconds: three quadrants with 5 s or
     more each, which can be a single pass. ``quadrants1_<type>`` and ``quadrants2_<type>``:
     the share of the time in the dead ends, corridor squares and T-junctions that falls in
     the one or two most occupied heading quadrants of each square (0.25 and 0.5 for a heading
     that does not depend on the square).

Shifts: 500 circular shifts of at least 60 s among the frames of the condition joined end to
end, without those that pair frames a multiple of 120 s apart (``sampling_stats.shift_offsets``).

Light against dark: mean over recordings of the difference, with the interval and p value of
a bootstrap over mice and then recordings (``cell_level.mean_difference_test``).

Statement per recording (``statement``): can tuning to heading independent of place be
estimated? Criterion, fixed on 2027-01-01 before the measures were computed. Among the moving
frames both must hold:
  a  in at least 4 maze squares three or more heading quadrants have five or more passes
     each, a pass counted in the quadrant of its mean heading (``squares_passes``);
  b  a quarter of a maze square leaves at least half of the entropy of heading
     (1 - ``share_quarter``).
Both are necessary conditions on the behaviour, and the thresholds 4 and one half are
conventions. They do not show that an analysis of the activity recovers tuning to heading and
not tuning to place: that takes activity with known tuning passed through the analysis, which
has not been done here.

In 9 of the 23 recordings the periods in which the mouse was held by the tether are not marked
(``bad_behav_times`` is "?" in the sheet; ``tether_marked`` is False). Frames of such periods
are in the measures of those recordings.

Outputs in results/main-findings/sampling:
  recordings/{exp_id}.csv   one row per condition and square
  summary.csv               one row per recording and condition
  mi.csv                    one row per recording, condition and pair of variables
  mice.csv                  mean over the recordings of each mouse, with its cell type
  overall.csv               median and range over recordings of each measure
  light-dark.csv            light against dark
  statement.csv             one row per recording: the two conditions and whether both hold
  edges.json                bin edges, open sides of the squares, settings

Usage: PYTHONPATH=src results/venv-qc/bin/python scripts/main_findings/sampling/measures.py
"""

from __future__ import annotations

import json
import os
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("HM2P_ROOT", str(Path(__file__).resolve().parents[3])))
sys.path.insert(0, str(ROOT / "scripts" / "main_findings"))
sys.path.insert(0, str(ROOT / "scripts" / "main_findings" / "egocentric"))
import sampling_stats as ss  # noqa: E402
from cell_level import mean_difference_test  # noqa: E402
from compute import ANIMALS, CELLS, MAZE, SHEET, load_behaviour  # noqa: E402

OUT = ROOT / "results" / "main-findings" / "sampling"
N_SQ = len(MAZE.cell_list)
N_HEAD, N_SPEED, N_AHV = 36, 5, 7
N_SHIFT, MIN_SHIFT_S, PERIOD_S, GUARD_S = 500, 60.0, 120.0, 10.0
MIN_PASSES, MIN_SECONDS, MIN_QUADRANTS = 5, 5.0, 3
MIN_SQUARES, MIN_LEFT = 4, 0.5  # the criterion of the statement per recording
SEED = 20270101
QUAD = ("xpos", "ypos", "xneg", "yneg")  # heading within 45 deg of +x, +y, -x, -y
SIDES = (("+x", (1, 0)), ("-x", (-1, 0)), ("+y", (0, 1)), ("-y", (0, -1)))
OPEN = [
    " ".join(s for s, (dc, dr) in SIDES if (c + dc, r + dr) in MAZE.adj[(c, r)])
    for c, r in MAZE.cell_list
]
WALLS = np.unique(OPEN, return_inverse=True)[1]  # kind of wall layout of every square
TYPE = np.array([MAZE.node_types[c] for c in MAZE.cell_list])  # dead_end, corridor, t_junction
SIZE = {
    "heading": N_HEAD,
    "square": N_SQ,
    "quarter": 4 * N_SQ,
    "walls": int(WALLS.max()) + 1,
    "speed": N_SPEED,
    "ahv": N_AHV,
    "state": 3,
}
PLACES = ("square", "quarter", "walls")
PAIRS = tuple(combinations(("heading", "square", "speed", "ahv", "state"), 2))


def frames_used(b: dict) -> tuple[np.ndarray, np.ndarray]:
    """Frames that enter the measures, and those of them in which the mouse moves."""
    ok = (
        ~b["bad"]
        & (b["square"] >= 0)
        & np.isfinite(b["heading"])
        & np.isfinite(b["speed"])
        & np.isfinite(b["ahv"])
        & np.isin(b["state"], (0, 1, 2))
    )
    return ok, ok & np.isin(b["state"], (1, 2))


def pooled_edges(recs: dict) -> dict:
    """Bin edges of speed (cm/s) and angular head velocity (deg/s), the same for every recording.

    Quantiles of the moving frames of all recordings pooled, rounded: speed in ``N_SPEED``
    bins of equal count; angular head velocity in ``N_AHV`` bins of equal count that are
    symmetric about zero (edges at quantiles of its absolute value).
    """
    moving = {e: frames_used(b)[1] for e, b in recs.items()}
    speed = np.concatenate([b["speed"][moving[e]] for e, b in recs.items()])
    turn = np.abs(np.concatenate([b["ahv"][moving[e]] for e, b in recs.items()]))
    a = np.round(np.quantile(turn, np.arange(1, N_AHV, 2) / N_AHV), 0)
    return {
        "speed": np.round(np.quantile(speed, np.arange(1, N_SPEED) / N_SPEED), 2).tolist(),
        "ahv": np.r_[-a[::-1], a].tolist(),
    }


def labels(b: dict, edges: dict) -> dict:
    """Bin of every frame for each variable (meaningless in frames that are not used)."""
    sq = np.maximum(b["square"].astype(np.int64), 0)
    quarter = (b["px"] - CELLS[sq, 0] >= 0.5) + 2 * (b["py"] - CELLS[sq, 1] >= 0.5)
    heading = np.nan_to_num(b["heading"]) % 360.0
    return {
        "heading": np.floor(heading / (360.0 / N_HEAD)).astype(np.int64) % N_HEAD,
        "square": sq,
        "quarter": sq * 4 + quarter,
        "walls": WALLS[sq],
        "speed": np.searchsorted(edges["speed"], np.nan_to_num(b["speed"]), side="right"),
        "ahv": np.searchsorted(edges["ahv"], np.nan_to_num(b["ahv"]), side="right"),
        "state": np.clip(np.nan_to_num(b["state"]).astype(np.int64), 0, 2),
    }


def conditions(ok: np.ndarray, moving: np.ndarray, light: np.ndarray, rng) -> dict:
    """Frame numbers of every condition, in order of time; light and dark of equal size."""
    sets = {"all": np.flatnonzero(ok), "moving": np.flatnonzero(moving)}
    for prefix, base in (("", ok), ("moving_", moving)):
        lit, unlit = np.flatnonzero(base & light), np.flatnonzero(base & ~light)
        n = min(lit.size, unlit.size)
        sets[prefix + "light"] = np.sort(rng.choice(lit, n, replace=False))
        sets[prefix + "dark"] = np.sort(rng.choice(unlit, n, replace=False))
    return sets


def with_null(a, b, n_a, n_b, offsets, statistic) -> tuple[float, float, float, float]:
    """Observed value, and mean, 2.5th and 97.5th percentile of the shifts."""
    obs = statistic(ss.joint_counts(a, b, n_a, n_b))
    if len(offsets) == 0:
        return obs, np.nan, np.nan, np.nan
    null = ss.null_values(a, b, n_a, n_b, offsets, statistic)
    return obs, float(null.mean()), *np.percentile(null, [2.5, 97.5]).tolist()


def one(row: dict, b: dict, edges: dict) -> tuple[pd.DataFrame, list, list]:
    """Tables of one recording: per square, per condition, per pair of variables."""
    exp_id = row["exp_id"]
    animal = exp_id.split("_")[-1]
    rng = np.random.default_rng([SEED, int(row["exp_index"])])
    ok, moving = frames_used(b)
    lab = labels(b, edges)
    fps = b["fps"]
    start, stop, pass_square = ss.passes(b["square"], b["t"])  # -1: bad frame or no position
    base = dict(
        exp_id=exp_id,
        animal=animal,
        celltype=ANIMALS[animal],
        tether_marked=row["bad_behav_times"].strip() != "?",
    )
    squares, summary, pairs = [], [], []
    for cond, idx in conditions(ok, moving, b["light"], rng).items():
        offsets = ss.shift_offsets(b["t"][idx], fps, N_SHIFT, rng, MIN_SHIFT_S, PERIOD_S, GUARD_S)
        v = {k: x[idx] for k, x in lab.items()}
        occ = ss.joint_counts(v["square"], v["heading"], N_SQ, N_HEAD)
        res = dict(
            **base,
            condition=cond,
            frames=int(idx.size),
            minutes=idx.size / fps / 60.0,
            shifts=int(offsets.size),
            heading_entropy=ss.entropy(occ.sum(axis=0)),
        )
        # ---- 1: how far place fixes heading
        for place in PLACES:
            obs, mean, lo, hi = with_null(
                v[place], v["heading"], SIZE[place], N_HEAD, offsets, ss.entropy_ratio
            )
            res.update(
                {
                    f"ratio_{place}": obs,
                    f"ratio_{place}_null": mean,
                    f"ratio_{place}_null_lo": lo,
                    f"ratio_{place}_null_hi": hi,
                    f"share_{place}": mean - obs,
                }
            )
        res["walls_of_square"] = (
            res["share_walls"] / res["share_square"] if res["share_square"] > 0 else np.nan
        )
        # ---- 2: mutual information between the pairs of variables
        for x, y in PAIRS:
            obs, mean, lo, hi = with_null(
                v[x], v[y], SIZE[x], SIZE[y], offsets, ss.mutual_information
            )
            h_x = ss.entropy(np.bincount(v[x], minlength=SIZE[x]))
            h_y = ss.entropy(np.bincount(v[y], minlength=SIZE[y]))
            pairs.append(
                dict(
                    **base,
                    condition=cond,
                    a=x,
                    b=y,
                    frames=int(idx.size),
                    entropy_a=h_x,
                    entropy_b=h_y,
                    mi=obs,
                    mi_null=mean,
                    mi_null_lo=lo,
                    mi_null_hi=hi,
                    mi_corrected=obs - mean,
                    share_of_smaller_entropy=(obs - mean) / min(h_x, h_y)
                    if min(h_x, h_y) > 0
                    else np.nan,
                )
            )
        # ---- 3: passes and seconds per square and heading quadrant
        use = np.zeros(ok.size, dtype=bool)
        use[idx] = True
        by_mean, by_frames = ss.pass_quadrants(
            start, stop, pass_square, b["square"], b["heading"], use, N_SQ
        )
        seconds = ss.joint_counts(v["square"], ss.quadrant(b["heading"][idx]), N_SQ, 4) / fps
        for name, table, least in (
            ("squares_passes", by_mean, MIN_PASSES),
            ("squares_passes_frames", by_frames, MIN_PASSES),
            ("squares_seconds", seconds, MIN_SECONDS),
        ):
            res[name] = int(((table >= least).sum(axis=1) >= MIN_QUADRANTS).sum())
        res["passes"] = int(by_mean.sum())
        # share of the time in the one or two most occupied heading quadrants of each square
        top = np.sort(seconds, axis=1)[:, ::-1].cumsum(axis=1)
        for kind in ("dead_end", "corridor", "t_junction"):
            of_kind = np.isin(TYPE, kind)
            for k in (1, 2):
                res[f"quadrants{k}_{kind}"] = top[of_kind, k - 1].sum() / seconds[of_kind].sum()
        summary.append(res)
        t = pd.DataFrame(
            dict(
                exp_id=exp_id,
                condition=cond,
                square=np.arange(N_SQ),
                col=CELLS[:, 0],
                row=CELLS[:, 1],
                type=TYPE,
                open_sides=OPEN,
                frames=occ.sum(axis=1).astype(int),
                seconds=occ.sum(axis=1) / fps,
                heading_entropy=[ss.entropy(r) for r in occ],
            )
        )
        for name, table in (("passes", by_mean), ("passes_frames", by_frames), ("s", seconds)):
            for q, quad in enumerate(QUAD):
                t[f"{name}_{quad}"] = table[:, q]
        occupancy = pd.DataFrame(
            occ.astype(int), columns=[f"heading_{10 * k:03d}" for k in range(N_HEAD)]
        )
        squares.append(pd.concat([t, occupancy], axis=1))
    return pd.concat(squares, ignore_index=True), summary, pairs


def light_dark(summary: pd.DataFrame) -> pd.DataFrame:
    """Light minus dark over recordings, for all frames and for the moving frames."""
    rows = []
    for prefix in ("", "moving_"):
        lit = summary[summary.condition == prefix + "light"].set_index("exp_id")
        unlit = summary[summary.condition == prefix + "dark"].set_index("exp_id").loc[lit.index]
        for m in ("share_square", "share_quarter", "share_walls", "squares_passes"):
            d = lit[m] - unlit[m]
            per_mouse = d.groupby(lit.animal).mean()
            rows.append(
                dict(
                    measure=m,
                    frames="moving" if prefix else "all",
                    light=lit[m].mean(),
                    dark=unlit[m].mean(),
                    **mean_difference_test(lit[m].to_numpy(), unlit[m].to_numpy(), lit.animal),
                    mice_light_larger=int((per_mouse > 0).sum()),
                    mice_dark_larger=int((per_mouse < 0).sum()),
                )
            )
    return pd.DataFrame(rows).rename(columns={"n_cells": "n_recordings"})


def statement(summary: pd.DataFrame) -> pd.DataFrame:
    """Per recording, among the moving frames: the two conditions of the criterion.

    ``estimable_passes_frames`` is the same criterion with a pass counted in every quadrant
    in which it has a frame, for comparison.
    """
    s = summary[summary.condition == "moving"]
    t = s[["exp_id", "animal", "celltype", "tether_marked", "minutes"]].copy()
    for c in ("squares_passes", "squares_passes_frames", "squares_seconds"):
        t[c] = s[c]
    t["entropy_left_square"] = 1 - s.share_square
    t["entropy_left_quarter"] = 1 - s.share_quarter
    t["meets_a"] = t.squares_passes >= MIN_SQUARES
    t["meets_b"] = t.entropy_left_quarter >= MIN_LEFT
    t["estimable"] = t.meets_a & t.meets_b
    t["estimable_passes_frames"] = (t.squares_passes_frames >= MIN_SQUARES) & t.meets_b
    return t


def main() -> None:
    (OUT / "recordings").mkdir(parents=True, exist_ok=True)
    recs = {r["exp_id"]: load_behaviour(r["exp_id"]) for r in SHEET}
    edges = pooled_edges(recs)
    print("edges", edges, flush=True)
    summary, pairs = [], []
    for r in SHEET:
        squares, s, p = one(r, recs[r["exp_id"]], edges)
        squares.to_csv(OUT / "recordings" / f"{r['exp_id']}.csv", index=False)
        summary += s
        pairs += p
        shares = {k: round(s[1][k], 3) for k in ("share_square", "share_quarter")}
        print(r["exp_id"], shares, flush=True)
    summary = pd.DataFrame(summary)
    summary.to_csv(OUT / "summary.csv", index=False)
    pd.DataFrame(pairs).to_csv(OUT / "mi.csv", index=False)
    kinds = ("frames", "minutes", "heading", "ratio", "share", "walls", "squares", "passes")
    kinds += ("quadrants1", "quadrants2")
    measures = [c for c in summary.columns if c.split("_")[0] in kinds]
    mice = summary.groupby(["animal", "celltype", "condition"], sort=False)
    mice[measures].mean().assign(recordings=mice.size()).reset_index().to_csv(
        OUT / "mice.csv", index=False
    )
    overall = summary.groupby("condition", sort=False)[measures].agg(["median", "min", "max"])
    overall.columns = [f"{m}_{s}" for m, s in overall.columns]
    overall.assign(
        recordings=summary.groupby("condition", sort=False).size(),
        mice=summary.groupby("condition", sort=False).animal.nunique(),
    ).reset_index().to_csv(OUT / "overall.csv", index=False)
    light_dark(summary).to_csv(OUT / "light-dark.csv", index=False)
    statement(summary).to_csv(OUT / "statement.csv", index=False)
    settings = dict(
        edges=edges,
        open_sides=dict(zip(map(str, MAZE.cell_list), OPEN, strict=True)),
        n_shifts=N_SHIFT,
        min_shift_s=MIN_SHIFT_S,
        period_s=PERIOD_S,
        guard_s=GUARD_S,
        min_passes=MIN_PASSES,
        min_seconds=MIN_SECONDS,
        min_quadrants=MIN_QUADRANTS,
        seed=SEED,
    )
    (OUT / "edges.json").write_text(json.dumps(settings, indent=1))
    print(f"{summary.exp_id.nunique()} recordings, {summary.animal.nunique()} mice", flush=True)


if __name__ == "__main__":
    main()
