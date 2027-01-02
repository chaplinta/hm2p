"""Retracing and search: does the mouse remember more than the square it has just come from?

Three walks on the maze graph are the references. Each has the stretches of the recorded route
(same first two squares, same number of moves) and is simulated ``N_SIM`` times:

  random   every arm of a square with the same probability
  kinds    the rates of the mice for each kind of step (turning back, straight on, into the
           stem; ``strategy_stats.step_class``), no preference for a place or a direction
  own      the recording's own probability of every next square given the last two: its
           preferences for places and directions, still no memory of anything earlier

  retrace    after turning round, share of junctions at which the mouse takes the arm by which
             it came on the way out, against the share of its other passes from the same arm of
             the same junction that take that arm; first, second and later junctions apart
  corner     visits of a corner that enter none, one or both of its dead ends
  lag        share of entries of a dead end that are to the one entered k entries earlier
  distinct   different dead ends in 9 successive entries (9 when none is repeated)
  cover      moves until all nine dead ends were entered (walking along one wall: 44 at most,
             each of the 22 links of the maze twice); also against ``kinds`` with the rates of
             the first third of the recordings (``early``), because mice turn back less then
  triplets   share of triplets of successive dead ends that had occurred before

The measure of search by the number of different dead ends in a number of entries follows
Rosenberg et al. 2021. eLife 10:e66175. doi:10.7554/eLife.66175.

Writes sequences.csv (long: recording, measure, condition, value and the mean of each walk) and
sequences-retrace.csv to results/main-findings/strategy. Local, under a minute.

Usage: PYTHONPATH=src python scripts/main_findings/strategy/sequences.py
"""

from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import strategy_stats as ss  # noqa: E402
from routes import JUNCTION, MAZE, OUT, G, load  # noqa: E402

N_SIM = 100
LAGS = 10
WINDOW = 9
WALKS = ("random", "kinds", "own")
CORNER = np.array([ss._kind_of(MAZE, c) == "corner" for c in MAZE.cell_list])
CORNER_DEAD = np.array([G.dead[i] and CORNER[G.nb[i][0]] for i in range(G.n)])
DEAD = np.flatnonzero(G.dead)


def retraced(square, start, part: np.ndarray | None = None) -> dict[str, float]:
    """Share of junctions retraced minus the share expected, for the 1st, 2nd and later ones."""
    sq, st = np.asarray(square), np.asarray(start, bool)
    ev = pd.DataFrame(ss.retrace_events(sq, st, JUNCTION))
    s = ss.steps(sq, st)
    s = s[JUNCTION[s[:, 2]]]
    out = {}
    if len(ev):
        ev = ev.drop_duplicates("at", keep="last")  # the latest turn counts
        row = {int(a): i for i, a in enumerate(s[:, 0])}
        target = s[:, 3].copy()
        where = ev["at"].map(row).to_numpy()
        target[where] = ev.came_by
        e = ss.expected_share(s[:, 1], s[:, 2], s[:, 3], target)[where]
        ev["excess"] = (ev.out == ev.came_by).astype(float) - e
        ev["expected"], ev["took"] = e, (ev.out == ev.came_by).astype(float)
        ev = ev[np.isfinite(ev.excess)]
        if part is not None:
            ev = ev[part[ev["at"]]]
    for name, lo, hi in (("1st", 1, 1), ("2nd", 2, 2), ("3rd and later", 3, 99)):
        g = ev[(ev.depth >= lo) & (ev.depth <= hi)] if len(ev) else ev
        ok = len(g) >= 5
        out[f"retrace {name}"] = float(g.excess.mean()) if ok else np.nan
        out[f"retrace {name}, share"] = float(g.took.mean()) if ok else np.nan
        out[f"retrace {name}, expected"] = float(g.expected.mean()) if ok else np.nan
        out[f"retrace {name}, n"] = float(len(g))
    return out


def corner_visits(square, start) -> dict[str, float]:
    """Visits of a corner from its stem and back to it, by how many dead ends were entered."""
    sq, st = np.asarray(square), np.asarray(start, bool)
    n_dead, inside, entered = [], False, set()
    for i in range(1, len(sq)):
        if st[i]:
            inside = False
            continue
        a, b = sq[i - 1], sq[i]
        if CORNER[b] and not CORNER_DEAD[a]:
            inside, entered = True, set()
        elif CORNER_DEAD[b]:
            entered.add(int(b))
        elif CORNER[a] and not CORNER_DEAD[b] and inside:
            n_dead.append(len(entered))
            inside = False
    n = np.array(n_dead)
    if len(n) < 5:
        return {f"corner, {k} dead ends": np.nan for k in (0, 1, 2)}
    return {f"corner, {k} dead ends": float((n == k).mean()) for k in (0, 1, 2)}


def measures(square, start, parts: dict[str, np.ndarray]) -> dict[tuple[str, str], float]:
    """Every measure of a route, and those that can be split by the lights or by half."""
    sq = np.asarray(square)
    seq, at = ss.dead_end_sequence(sq, start, G.dead)
    lag = ss.return_by_lag(seq, LAGS) if len(seq) >= 15 else np.full(LAGS, np.nan)
    m = {(f"lag {k + 1}", "all"): v for k, v in enumerate(lag)}
    m["lag 1 to 3", "all"] = lag[:3].mean()
    m["lag 4 to 10", "all"] = lag[3:].mean()
    m["distinct", "all"] = ss.distinct_in_window(seq, WINDOW)
    m["cover", "all"] = ss.moves_to_cover(sq, DEAD)
    m["triplets", "all"] = ss.repeated_triplets(seq) if len(seq) >= 15 else np.nan
    m |= {(k, "all"): v for k, v in corner_visits(sq, start).items()}
    m |= {(k, "all"): v for k, v in retraced(sq, start).items()}
    for name, part in parts.items():
        m |= {(k, name): v for k, v in retraced(sq, start, part).items()}
        m["lag 1 to 3", name] = np.nan
        p = part[at]
        if len(seq) >= 15 and p.sum() >= 8:
            again = [np.r_[np.full(k, np.nan), seq[k:] == seq[:-k]] for k in (1, 2, 3)]
            m["lag 1 to 3", name] = float(np.nanmean(np.array(again)[:, p]))
    return m


def one(args) -> tuple[list[dict], pd.DataFrame]:
    e, animal, s, rates, early, seed = args
    rng = np.random.default_rng(seed)
    sq, st = s.square.to_numpy(), s.start.to_numpy(bool)
    dwell = (s.t_out - s.t_in).to_numpy()
    half = np.cumsum(dwell) > dwell.sum() / 2
    parts = {"light": s.light_out.to_numpy(bool), "dark": ~s.light_out.to_numpy(bool),
             "first half": ~half, "second half": half}  # fmt: skip
    kinds = ss.walk_table(G, rates)
    tables = {
        "random": {k: np.full(len(v), 1 / len(v)) for k, v in kinds.items()},
        "kinds": kinds,
        "own": ss.own_table(G, ss.steps(sq, st), kinds),
    }
    real = measures(sq, st, parts)
    sims = {
        w: [measures(ss.simulate(G, tables[w], sq, st, rng), st, parts) for _ in range(N_SIM)]
        for w in WALKS
    }
    table = ss.walk_table(G, early)
    covers = [ss.moves_to_cover(ss.simulate(G, table, sq, st, rng), DEAD) for _ in range(N_SIM)]
    rows = []
    for (name, cond), v in real.items():
        row = dict(exp_id=e, animal=animal, measure=name, condition=cond, value=v)
        for w in WALKS:
            x = np.array([m[name, cond] for m in sims[w]], float)
            if name == "cover":  # a walk that did not cover the maze took longer than all moves
                x = np.where(np.isfinite(x), x, len(sq))
                row["early"] = float(np.where(np.isfinite(covers), covers, len(sq)).mean())
            row[w] = float(np.nanmean(x)) if np.isfinite(x).any() else np.nan
            row[f"{w}_above"] = float(np.nanmean(x >= v)) if np.isfinite(v) else np.nan
        rows.append(row)
    ev = pd.DataFrame(ss.retrace_events(sq, st, JUNCTION)).assign(exp_id=e)
    return rows, ev


def main() -> None:
    info, stays, _ = load()
    steps = {e: ss.steps(stays[e].square, stays[e].start) for e in info.exp_id}
    third = {e: ss.steps(g.square, g.start) for e, g in
             ((e, stays[e][stays[e].t_out < stays[e].t_out.iloc[-1] / 3]) for e in info.exp_id)}  # fmt: skip
    jobs = []
    for i, (e, a) in enumerate(zip(info.exp_id, info.animal, strict=True)):
        others = [k for k, b in zip(info.exp_id, info.animal, strict=True) if b != a]
        rates, early = (
            ss.class_rates(G, np.vstack([x[k] for k in others])) for x in (steps, third)
        )
        jobs.append((e, a, stays[e], rates, early, 1000 + i))
    with ProcessPoolExecutor(5) as ex:
        done = list(ex.map(one, jobs))
    d = pd.DataFrame([r for rows, _ in done for r in rows])
    d.to_csv(OUT / "sequences.csv", index=False)
    pd.concat([ev for _, ev in done]).to_csv(OUT / "sequences-retrace.csv", index=False)
    print(d.groupby(["measure", "condition"])[["value", *WALKS]].mean().round(3).to_string())


if __name__ == "__main__":
    main()
