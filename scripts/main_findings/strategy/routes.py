"""Tables of the route and the junction passes for the scripts of strategy/, and their loader.

Run as a script it reads the kinematics of stage 3 (30 frames per second; results/
rerun-2026-12-26/kin-flat) for the 25 recordings of the comparisons of behaviour, derives the
route with ``hm2p.maze.route_measures.analyse_session`` (peeks removed, periods marked as held
by the tether left out) and writes to results/main-findings/strategy:

  stays.csv    one row per stay in a square: times, lights, seconds still, light cycle
  passes.csv   one row per junction pass: all columns of ``hm2p.maze.junctions`` and the cycle
  peeks.csv    one row per peek from a junction: the arm, the arm taken next, and ``back_to``, how
               far the head then came back: its smallest distance along the direction of the arm
               from the centre of the junction (0.5 is the doorway, 0 the centre, below 0 the far
               side), before the next peek or the end of the pass; ``t_in`` and ``t_out``, the times
               at which the head crossed into the arm and back

A light cycle is the 2 min from one switch-off to the next. The square sequence is compared
with the stored one (behaviour/behaviour.json) and the script stops if they differ.

Usage: PYTHONPATH=src python scripts/main_findings/strategy/routes.py
"""

from __future__ import annotations

import csv
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from hm2p.kinematics.movement_states import STILL
from hm2p.maze.junctions import CHOICES
from hm2p.maze.route_measures import analyse_session
from hm2p.maze.topology import build_rose_maze

ROOT = Path(os.environ.get("HM2P_ROOT", str(Path(__file__).resolve().parents[3])))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import strategy_stats as ss  # noqa: E402

F = ROOT / "results" / "main-findings"
OUT = F / "strategy"
LEFT_OUT = "20221117_13_20_31_1118317"  # the mouse stayed on one side of the maze
MAZE = build_rose_maze()
G = ss.graph(MAZE)
JUNCTION = np.array([c in set(MAZE.junctions) for c in MAZE.cell_list])


def kinematics_dir() -> Path:
    """Folder of the stage 3 files; of the main checkout when this is a worktree."""
    for root in (ROOT, *ROOT.parents):
        p = root / "results" / "rerun-2026-12-26" / "kin-flat"
        if p.is_dir():
            return p
    raise SystemExit("results/rerun-2026-12-26/kin-flat not found")


def sheet() -> pd.DataFrame:
    """One row per recording of the comparison, in order, with what the sheets say about it."""
    with open(ROOT / "metadata/imaging/animals.csv", newline="") as f:
        animals = {r["animal_id"]: r for r in csv.DictReader(f)}
    with open(ROOT / "metadata/imaging/experiments.csv", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["exp_id"] != LEFT_OUT]
    out = []
    for r in sorted(rows, key=lambda r: r["exp_id"]):
        a = r["exp_id"].split("_")[-1]
        out.append(
            dict(
                exp_id=r["exp_id"],
                animal=a,
                celltype=animals[a]["celltype"],
                orientation=int(r["orientation"]),
                tether_marked=r["bad_behav_times"].strip() != "?",
            )
        )
    return pd.DataFrame(out)


def peeks_of(s) -> pd.DataFrame:
    """The peeks made from the junctions of a route; see the module."""
    rows = []
    k = s.peeks.reset_index(drop=True)
    of = {int(i): g for i, g in k.groupby("route_index")}
    for p in s.passes.itertuples():
        g = of.get(int(p.route_index))
        if g is None:
            continue
        ends = [*g.frame_in.iloc[1:].astype(int), int(p.frame_out)]
        for (_, q), end in zip(g.iterrows(), ends, strict=True):
            arm, a = int(q.square), int(q.frame_out)
            (cx, cy), (ax, ay) = MAZE.cell_list[int(p.junction)], MAZE.cell_list[arm]
            u = (s.head_x[a : end + 1] - cx - 0.5) * (ax - cx)
            u = u + (s.head_y[a : end + 1] - cy - 0.5) * (ay - cy)
            rows.append(
                dict(route_index=int(p.route_index), junction=int(p.junction), role=p.role,
                     entry=p.entry, arm_in=int(p.arm_in), arm=arm, arm_out=int(p.arm_out),
                     last=end == int(p.frame_out), light=p.light_in,
                     back_to=float(np.nanmin(u)) if np.isfinite(u).any() else np.nan,
                     frame_in=int(q.frame_in), frame_out=a,
                     after_s=(end - a) / s.fps)
            )  # fmt: skip
    return pd.DataFrame(rows)


def one(e: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    with h5py.File(kinematics_dir() / f"{e}.kinematics.h5") as h:
        kin = {k: h[k][:] for k in h if isinstance(h[k], h5py.Dataset)}
    s = analyse_session(kin, maze=MAZE)
    t = np.asarray(kin["frame_times"], dtype=float)
    light = np.asarray(kin["light_on"], dtype=bool)
    still = np.asarray(kin["move_state"]) == STILL
    off = np.r_[not light[0], light[:-1] & ~light[1:]]
    cycle = np.cumsum(off)
    last = t.size - 1
    r = s.route
    a = r["frame_in"].to_numpy(dtype=int)
    b = np.maximum(r["frame_out"].to_numpy(dtype=int), a + 1)
    cum = np.r_[0, np.cumsum(still)]
    stays = pd.DataFrame(
        {
            "exp_id": e,
            "square": r["square"].to_numpy(dtype=int),
            "t_in": r["t_in"].to_numpy() - t[0],
            "t_out": r["t_out"].to_numpy() - t[0],
            "start": (r["break_before"] != "").to_numpy(),
            "filled": r["filled"].to_numpy(dtype=bool),
            "still_s": (cum[np.minimum(b, last + 1)] - cum[a]) / s.fps,
            "light_in": light[a],
            "light_out": light[np.minimum(b, last)],
            "cycle": cycle[np.minimum(b, last)],
        }
    )
    p = s.passes.copy()
    p.insert(0, "exp_id", e)
    p["t_in"] -= t[0]
    p["t_out"] -= t[0]
    p["cycle"] = cycle[np.minimum(p["frame_out"].to_numpy(dtype=int), last)]
    p["duration_s"] = t[-1] - t[0]
    k = peeks_of(s).assign(exp_id=e)
    for c in ("in", "out"):
        k[f"t_{c}"] = t[k.pop(f"frame_{c}")] - t[0]
    return stays, p, k


def load() -> tuple[pd.DataFrame, dict[str, pd.DataFrame], dict[str, pd.DataFrame]]:
    """The sheet rows, and the stays and the passes of every recording."""
    info = sheet()
    stays, passes = pd.read_csv(OUT / "stays.csv"), pd.read_csv(OUT / "passes.csv")
    return (
        info,
        {e: g.reset_index(drop=True) for e, g in stays.groupby("exp_id")},
        {e: g.reset_index(drop=True) for e, g in passes.groupby("exp_id")},
    )


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    info = sheet()
    with open(F / "behaviour" / "behaviour.json") as f:
        stored = {x["exp_id"]: x["summary"] for x in json.load(f)["entries"]}
    with ProcessPoolExecutor(5) as ex:
        done = list(ex.map(one, info.exp_id))
    for e, (stays, p, _) in zip(info.exp_id, done, strict=True):
        r, q = stored[e]["route"], stored[e]["passes"]
        if r["square"] != stays.square.tolist() or r["start"] != stays.start.astype(int).tolist():
            raise SystemExit(f"{e}: the route differs from behaviour.json")
        if q["choice"] != [CHOICES.index(c) for c in p.choice] or q["junction"] != list(
            p.junction
        ):
            raise SystemExit(f"{e}: the junction passes differ from behaviour.json")
    stays, passes, peeks = (pd.concat([d[i] for d in done], ignore_index=True) for i in range(3))
    stays.round(3).to_csv(OUT / "stays.csv", index=False)
    passes.round(3).to_csv(OUT / "passes.csv", index=False)
    peeks.round(3).to_csv(OUT / "peeks.csv", index=False)
    print(len(info), "recordings,", info.animal.nunique(), "mice,", len(stays), "stays,",
          len(passes), "junction passes,", len(peeks), "peeks; route as in behaviour.json")  # fmt: skip


if __name__ == "__main__":
    main()
