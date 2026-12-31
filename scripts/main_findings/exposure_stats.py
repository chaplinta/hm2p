"""Helpers of exposure/compute.py: measures of exploration from the route through the maze.

The route is the sequence of stays in maze squares of ``hm2p.maze.route`` with the peeks
removed. The functions take it as arrays in the order of the stays: ``square`` (index of the
square), ``t_in`` and ``t_out`` (seconds) and ``start`` (true for the first stay of a stretch
of route without a break; within a stretch every stay is in a square next to the one before).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from hm2p.maze.route_measures import entropy_bits


def window_route(route: pd.DataFrame, a: float, b: float) -> pd.DataFrame:
    """The stays of a route that overlap the time window [a, b), cut to the window.

    ``route`` has the columns ``square``, ``t_in``, ``t_out`` and ``start``; other columns
    are kept. Added columns: ``entered`` (the stay began inside the window) and ``entry_min``
    (minutes of route inside the window before the stay). The first stay of the result is
    marked as a ``start``, because the stay before it is not in the window.
    """
    w = route[(route["t_out"] > a) & (route["t_in"] < b)].copy()
    w["entered"] = w["t_in"] >= a
    w["t_in"], w["t_out"] = w["t_in"].clip(lower=a), w["t_out"].clip(upper=b)
    w["start"] = w["start"].astype(bool)
    if len(w):
        w.iloc[0, w.columns.get_loc("start")] = True
    stay_min = (w["t_out"] - w["t_in"]).to_numpy() / 60.0
    w["entry_min"] = np.concatenate([[0.0], np.cumsum(stay_min)[:-1]]) if len(w) else stay_min
    return w.reset_index(drop=True)


def time_to_coverage(square, entry_min, n_needed: int, limit_min: float) -> tuple[float, bool]:
    """Minutes of route until ``n_needed`` different squares had been entered.

    ``entry_min`` is the minutes of route at the entry of each stay and ``limit_min`` the
    minutes of route that were observed. Returns the time and False, or ``limit_min`` and True
    when the number was not reached: the time is then censored, known only to be longer.
    """
    first: dict[int, float] = {}
    for s, m in zip(np.asarray(square).tolist(), np.asarray(entry_min).tolist(), strict=True):
        first.setdefault(s, m)
    times = np.sort(list(first.values()))
    if times.size >= n_needed and times[n_needed - 1] <= limit_min:
        return float(times[n_needed - 1]), False
    return float(limit_min), True


def censored_change(first: float, last: float, first_censored: bool, last_censored: bool) -> float:
    """Sign of ``last - first`` for two times of which either may be censored.

    A censored time is a lower bound. Returns 1, -1 or 0, and NaN when the bounds leave the
    sign open (both censored, or the censored time is below the other one).
    """
    if not first_censored and not last_censored:
        return float(np.sign(last - first))
    if last_censored and not first_censored and last >= first:
        return 1.0
    if first_censored and not last_censored and first >= last:
        return -1.0
    return float("nan")


def dead_end_returns(square, t_in, t_out, start, dead_end, within_s: float) -> tuple[int, int]:
    """Entries of a dead end, and those followed by another entry of the same dead end.

    An entry counts as followed by a return when the mouse enters the same dead end again
    within ``within_s`` seconds of leaving it, whatever it visits between. An entry is left out
    when the route breaks or ends less than ``within_s`` after the mouse left the dead end and
    no return was seen by then, because a return could not have been observed.

    ``dead_end`` is a boolean array over the square indices. Returns (entries, returned).
    """
    square, start = np.asarray(square), np.asarray(start, dtype=bool)
    t_in, t_out = np.asarray(t_in, dtype=float), np.asarray(t_out, dtype=float)
    dead_end = np.asarray(dead_end, dtype=bool)
    entries = returned = 0
    for i in np.flatnonzero(dead_end[square]):
        j = i + 1
        seen = t_out[i]  # the route is unbroken up to this time
        back = False
        while j < len(square) and not start[j] and t_in[j] - t_out[i] <= within_s:
            if square[j] == square[i]:
                back = True
                break
            seen = t_out[j]
            j += 1
        if back or seen - t_out[i] >= within_s or (j < len(square) and not start[j]):
            entries += 1
            returned += back
    return entries, returned


def dead_end_pairs(square, start, dead_end, dist) -> tuple[int, int, int, int]:
    """Successive entries of dead ends: how direct the way between two, and how many repeat.

    Every entry of a dead end is paired with the dead end entered before it, when the route has
    no break between the two. For a pair of different dead ends the shortest path between them
    (``dist``, squares) and the number of moves the mouse made from leaving the first to
    entering the second are summed. A pair of entries of the same dead end is a repeat; the
    next pair starts from the later of the two.

    Returns (pairs of different dead ends, their summed shortest path, their summed moves,
    repeats). Directness is the second divided by the third: 1 when the mouse never turned
    round on the way. The share of repeats, repeats / (pairs + repeats), does not depend on
    how fast the mouse moves.
    """
    square, start = np.asarray(square), np.asarray(start, dtype=bool)
    dead_end, dist = np.asarray(dead_end, dtype=bool), np.asarray(dist)
    pairs = shortest = moves = repeats = 0
    last = None
    for i, s in enumerate(square):
        if start[i]:
            last = None
        if dead_end[s]:
            if last is not None and square[last] != s:
                pairs += 1
                shortest += int(dist[square[last], s])
                moves += i - last
            elif last is not None:
                repeats += 1
            last = i
    return pairs, shortest, moves, repeats


def conditional_entropy_bits(context, outcome) -> float:
    """Entropy of ``outcome`` given ``context``, in bits.

    The entropy of the outcome is computed within each value of the context
    (``hm2p.maze.route_measures.entropy_bits``, with the Miller-Madow correction) and averaged
    with the number of observations as weight. With the junction and the arm in as context and
    the arm out as outcome this is ``hm2p.maze.route_measures.choice_entropy_bits``.
    """
    context, outcome = np.asarray(context), np.asarray(outcome)
    if context.size == 0:
        return float("nan")
    total = 0.0
    for c in np.unique(context):
        m = context == c
        total += m.sum() * entropy_bits(np.unique(outcome[m], return_counts=True)[1])
    return float(total / context.size)


def equalised_entropy(
    context, outcome, n: int, n_options: int = 3, n_draws: int = 200, seed: int = 0
) -> tuple[float, float]:
    """Conditional entropy in ``n`` observations drawn without replacement, and its reference.

    The estimate of an entropy falls with the number of observations, so two recordings are
    compared at the same number: ``n`` of the observations are drawn ``n_draws`` times and the
    entropies averaged. The reference is a random walk on the maze graph: in every draw the
    same contexts are given an outcome chosen from ``n_options`` with equal probability, so it
    carries the same bias as the estimate. Returns (data, random walk); NaN for both with
    fewer than ``n`` observations.
    """
    context, outcome = np.asarray(context), np.asarray(outcome)
    if n < 1 or context.size < n:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    data, walk = [], []
    for _ in range(n_draws):
        pick = rng.choice(context.size, n, replace=False)
        data.append(conditional_entropy_bits(context[pick], outcome[pick]))
        walk.append(conditional_entropy_bits(context[pick], rng.integers(0, n_options, n)))
    return float(np.mean(data)), float(np.mean(walk))
