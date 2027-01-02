"""Helpers of strategy/: choice models, walks on the maze graph, retracing, search, excursions.

The route is the sequence of stays in maze squares of ``hm2p.maze.route`` with the peeks
removed. ``square`` holds the index of the square of every stay and ``start`` is true for the
first stay of a stretch of route without a break, so that within a stretch every stay is in a
square next to the one before.

A step of the route is the move out of square ``cur`` after coming from square ``prev``. The
maze is a tree and is symmetric: turning it over, or exchanging the two corners on one side,
gives the same graph. Steps that this symmetry makes equal form one class (``step_class``). The
walk that knows only the class of a step has the mice's own rates of turning back, of going
straight on and of entering side arms, but no preference for a direction or a place and no
memory; it is the reference for everything that could be a strategy.

Dividing a maze into nodes, and testing predictions of the next node with models of growing
memory, follows Rosenberg et al. 2021. "Mice in a labyrinth show rapid learning, sudden insight,
and efficient exploration." eLife 10:e66175. doi:10.7554/eLife.66175. The choice model is the
conditional logit of McFadden 1974, "Conditional logit analysis of qualitative choice behavior",
in Zarembka (ed.), Frontiers in Econometrics, 105-142.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from hm2p.maze.junctions import junction_arms
from hm2p.maze.topology import RoseMaze

# ------------------------------------------------------------------ the graph


def step_class(maze: RoseMaze, prev: int, cur: int, nxt: int) -> tuple[str, str]:
    """Class of a step by the symmetry of the maze: (situation, kind of step).

    The situation is the square the mouse is in and the way it came; the kind of step is
    "back" (to where it came from), and otherwise "straight" or "stem" at a junction entered
    from a bar arm, "side" (left or right) at a junction entered from the stem, and "on" in a
    corridor or out of a dead end.
    """
    c, p, n = maze.cell_list[cur], maze.cell_list[prev], maze.cell_list[nxt]
    arms = junction_arms(maze).get(c)
    if arms is None:
        if maze.node_types[c] == "dead_end":
            return "dead end", "back"
        nbs = maze.adj[c]
        kinds = sorted(_kind_of(maze, x) for x in nbs)
        return f"corridor {'-'.join(kinds)} from {_kind_of(maze, p)}", "back" if n == p else "on"
    side = "stem" if p == arms.stem else "bar"
    if n == p:
        kind = "back"
    elif side == "stem":
        kind = "side"
    else:
        kind = "stem" if n == arms.stem else "straight"
    return f"{arms.role} from {side}", kind


def _kind_of(maze: RoseMaze, cell) -> str:
    arms = junction_arms(maze)
    return arms[cell].role if cell in arms else maze.node_types[cell]


@dataclass(frozen=True)
class Graph:
    """The maze as arrays: ``nb[cur]`` the neighbours, ``cls[(prev, cur)]`` the step classes."""

    n: int
    nb: list[list[int]]
    cls: dict[tuple[int, int], list[tuple[str, str]]]
    dead: np.ndarray
    dist: np.ndarray


def graph(maze: RoseMaze) -> Graph:
    """Neighbours, step classes, dead ends and distances of the maze."""
    idx = maze.cell_to_idx
    nb = [sorted(idx[x] for x in maze.adj[c]) for c in maze.cell_list]
    cls = {
        (p, c): [step_class(maze, p, c, n) for n in nb[c]] for c in range(len(nb)) for p in nb[c]
    }
    dead = np.array([maze.node_types[c] == "dead_end" for c in maze.cell_list])
    return Graph(len(nb), nb, cls, dead, np.asarray(maze.dist))


def steps(square, start) -> np.ndarray:
    """Every step with a known square before: rows (index of the stay, prev, cur, next)."""
    sq, st = np.asarray(square, dtype=int), np.asarray(start, dtype=bool)
    i = np.arange(1, len(sq) - 1)
    i = i[~st[i] & ~st[i + 1]]
    return np.column_stack([i, sq[i - 1], sq[i], sq[i + 1]])


# --------------------------------------------------- probabilities of the next square


def class_rates(g: Graph, s: np.ndarray) -> dict[tuple[str, str], float]:
    """How often each kind of step is taken in each situation, over the steps ``s``.

    Half a step is added to each kind, so that none has probability zero.
    """
    counts: dict[str, dict[str, float]] = {}
    for situation, kind in {x for v in g.cls.values() for x in v}:
        counts.setdefault(situation, {})[kind] = 0.5
    for _, p, c, n in s:
        situation, kind = g.cls[p, c][g.nb[c].index(n)]
        counts[situation][kind] += 1
    return {(a, k): v / sum(d.values()) for a, d in counts.items() for k, v in d.items()}


def walk_table(g: Graph, rates: dict[tuple[str, str], float]) -> dict[tuple[int, int], np.ndarray]:
    """Probability of every next square given the last two, from the rates of the classes.

    A kind of step that two squares share (left and right from the stem) is divided equally.
    """
    table = {}
    for key, classes in g.cls.items():
        share = np.array([rates[c] / classes.count(c) for c in classes])
        table[key] = share / share.sum()
    return table


def own_table(
    g: Graph, s: np.ndarray, prior: dict[tuple[int, int], np.ndarray], weight: float = 4.0
) -> dict[tuple[int, int], np.ndarray]:
    """Probability of the next square given the last two, from the steps of one recording.

    ``prior`` counts as ``weight`` steps in every situation. This walk has the preferences of
    the mouse for arms and directions but no memory beyond the square it comes from.
    """
    count = {k: weight * v for k, v in prior.items()}
    for _, p, c, n in s:
        count[p, c][g.nb[c].index(n)] += 1
    return {k: v / v.sum() for k, v in count.items()}


def simulate(
    g: Graph,
    table: dict[tuple[int, int], np.ndarray],
    square,
    start,
    rng: np.random.Generator,
) -> np.ndarray:
    """A walk with the stretches of a route: same first two squares and number of stays each."""
    sq, st = np.asarray(square, dtype=int), np.asarray(start, dtype=bool)
    cum = {k: np.cumsum(v) for k, v in table.items()}
    out = sq.copy()
    u = rng.random(len(sq))
    for i in range(1, len(sq)):
        if st[i] or st[i - 1]:
            continue  # the first two stays of a stretch are those of the route
        p, c = int(out[i - 2]), int(out[i - 1])
        k = int(np.searchsorted(cum[p, c], u[i], side="right"))
        out[i] = g.nb[c][min(k, len(g.nb[c]) - 1)]
    return out


# --------------------------------------------------------------- conditional logit


def log_softmax(u: np.ndarray) -> np.ndarray:
    """Log probability of each option of a row of utilities."""
    m = u.max(axis=1, keepdims=True)
    return u - m - np.log(np.exp(u - m).sum(axis=1, keepdims=True))


def fit_logit(
    x: np.ndarray, chosen: np.ndarray, offset: np.ndarray, ridge, n_iter: int = 50
) -> np.ndarray:
    """Weights of a conditional logit by Newton steps.

    Args:
        x: (choices, options, terms).
        chosen: (choices,) index of the option taken.
        offset: (choices, options) utilities that are not fitted.
        ridge: Penalty on half the squared weight, one value or one per term.
        n_iter: Most Newton steps.

    Returns:
        (terms,) weights.
    """
    n, _, k = x.shape
    w = np.zeros(k)
    if n == 0 or k == 0:
        return w
    pen = np.broadcast_to(np.asarray(ridge, dtype=float), (k,))
    taken = x[np.arange(n), chosen].sum(axis=0)

    def loss(v):
        lp = log_softmax(offset + x @ v)
        return -lp[np.arange(n), chosen].sum() + 0.5 * (pen * v**2).sum()

    now = loss(w)
    for _ in range(n_iter):
        p = np.exp(log_softmax(offset + x @ w))
        mean = np.einsum("no,nok->nk", p, x)
        grad = mean.sum(axis=0) - taken + pen * w
        hess = np.einsum("no,nok,nol->kl", p, x, x) - mean.T @ mean + np.diag(pen)
        step = np.linalg.solve(hess + 1e-9 * np.eye(k), grad)
        scale = 1.0
        while scale > 1e-4 and loss(w - scale * step) > now + 1e-12:
            scale /= 2
        w = w - scale * step
        new = loss(w)
        if now - new < 1e-9:
            break
        now = new
    return w


def log2_taken(x, chosen, offset, w) -> np.ndarray:
    """Log2 probability of the option taken at every choice."""
    lp = log_softmax(offset + (x @ w if len(w) else 0.0))
    return lp[np.arange(len(chosen)), chosen] / np.log(2)


# ------------------------------------------------------------------- retracing


def retrace_events(square, start, junction) -> list[dict]:
    """After every turning round, the junctions at which the mouse could retrace its way.

    The mouse turns round in square ``i`` when the square after is the square before. From
    there the way back is compared with the way out, junction by junction: ``depth`` 1 is the
    first junction reached after the turn. An entry holds the stay at the junction (``at``),
    ``prev`` (the arm it now comes from), ``cur``, ``came_by`` (the arm by which it had come to
    this junction on the way out) and ``out`` (the arm it takes). When ``out`` is ``came_by`` the
    mouse retraces and the next junction is examined; otherwise the series ends. It also ends
    at a break of the route or where the way out is not known.
    """
    sq, st = np.asarray(square, dtype=int), np.asarray(start, dtype=bool)
    junction = np.asarray(junction, dtype=bool)
    out = []
    n = len(sq)
    for i in range(1, n - 1):
        if st[i] or st[i + 1] or sq[i - 1] != sq[i + 1]:
            continue
        k, depth = 1, 0
        while True:
            # the mouse is in sq[i + k] == sq[i - k]; the square after against that before
            if i + k + 1 >= n or st[i + k + 1] or i - k - 1 < 0 or st[i - k]:
                break
            same = sq[i + k + 1] == sq[i - k - 1]
            if junction[sq[i + k]]:
                depth += 1
                out.append(
                    dict(turn=i, depth=depth, at=i + k, prev=int(sq[i + k - 1]),
                         cur=int(sq[i + k]), came_by=int(sq[i - k - 1]), out=int(sq[i + k + 1]))
                )  # fmt: skip
            if not same:
                break
            k += 1
    return out


def expected_share(prev, cur, out, target) -> np.ndarray:
    """Chance that each choice goes to ``target``, from the other choices in its situation.

    The situation is the junction and the arm come from. For every choice the share of the
    *other* choices of the same situation that went to its ``target``; NaN with fewer than three
    others. This is what a walk without memory beyond the arm it comes from would give.
    """
    prev, cur, out, target = (np.asarray(v, dtype=int) for v in (prev, cur, out, target))
    e = np.full(len(out), np.nan)
    for key in {(p, c) for p, c in zip(prev.tolist(), cur.tolist(), strict=True)}:
        m = np.flatnonzero((prev == key[0]) & (cur == key[1]))
        if len(m) < 4:
            continue
        for i in m:
            e[i] = ((out[m] == target[i]).sum() - (out[i] == target[i])) / (len(m) - 1)
    return e


# --------------------------------------------------------------- dead ends, search


def dead_end_sequence(square, start, dead) -> tuple[np.ndarray, np.ndarray]:
    """Dead ends in the order entered, and the stays of the route they are."""
    sq = np.asarray(square, dtype=int)
    i = np.flatnonzero(np.asarray(dead, dtype=bool)[sq])
    return sq[i], i


def return_by_lag(seq, max_lag: int) -> np.ndarray:
    """Share of entries of a dead end that are to the one entered ``lag`` entries earlier."""
    s = np.asarray(seq)
    return np.array(
        [np.mean(s[k:] == s[:-k]) if len(s) > k else np.nan for k in range(1, max_lag + 1)]
    )


def distinct_in_window(seq, width: int) -> float:
    """Mean number of different dead ends in ``width`` successive entries."""
    s = np.asarray(seq)
    if len(s) < width:
        return float("nan")
    return float(np.mean([len(set(s[i : i + width].tolist())) for i in range(len(s) - width + 1)]))


def moves_to_cover(square, targets) -> float:
    """Number of moves until every square of ``targets`` was entered; NaN when never."""
    want, seen = set(np.asarray(targets).tolist()), set()
    for i, s in enumerate(np.asarray(square).tolist()):
        if s in want:
            seen.add(s)
            if len(seen) == len(want):
                return float(i)
    return float("nan")


def repeated_triplets(seq) -> float:
    """Share of triplets of successive dead ends that occurred earlier in the recording."""
    s = np.asarray(seq).tolist()
    seen, n, again = set(), 0, 0
    for a in zip(s, s[1:], s[2:], strict=False):
        n += 1
        again += a in seen
        seen.add(a)
    return again / n if n else float("nan")


# ------------------------------------------------------------ home base, excursions


def excursions(square, start, base: int) -> list[tuple[int, int]]:
    """Stays from leaving square ``base`` to being back in it: (first stay away, stay of return).

    An excursion cut by a break of the route or by the end of the recording is left out.
    """
    sq, st = np.asarray(square, dtype=int), np.asarray(start, dtype=bool)
    out, left = [], None
    for i, s in enumerate(sq):
        if st[i]:
            left = None
        if s == base:
            if left is not None:
                out.append((left, i))
            left = i + 1
    return [(a, b) for a, b in out if b > a]


def out_and_back(square, t_in, t_out, a: int, b: int, dist_to_base) -> dict:
    """The way out and the way back of one excursion, stays ``a`` to ``b`` (the return).

    The way out ends at the first arrival at the farthest square and the way back starts when
    the mouse last leaves that distance. Durations in seconds, lengths in moves.
    """
    d = np.asarray(dist_to_base)[np.asarray(square, dtype=int)[a:b]]
    far = int(d.max())
    first, last = a + int(np.argmax(d == far)), b - 1 - int(np.argmax(d[::-1] == far))
    return dict(
        moves=b - a + 1,
        far=far,
        out_moves=first - a + 1,
        back_moves=b - last,
        out_s=float(t_in[first] - t_in[a]),
        back_s=float(t_in[b] - t_out[last]),
        away_s=float(t_in[b] - t_in[a]),
    )


# ------------------------------------------------------------------- small tools


def rank_within(values, strata) -> np.ndarray:
    """Rank of each value within its stratum, from -0.5 to 0.5; NaN stays NaN."""
    from scipy.stats import rankdata

    v, s = np.asarray(values, dtype=float), np.asarray(strata)
    out = np.full(len(v), np.nan)
    for k in np.unique(s):
        m = np.flatnonzero((s == k) & np.isfinite(v))
        if len(m) > 1:
            out[m] = (rankdata(v[m]) - 1) / (len(m) - 1) - 0.5
    return out


def spearman(a, b) -> float:
    """Rank correlation over the pairs in which both values are finite; NaN below 5 pairs."""
    from scipy.stats import spearmanr

    a, b = np.asarray(a, float), np.asarray(b, float)
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 5 or np.ptp(a[m]) == 0 or np.ptp(b[m]) == 0:
        return float("nan")
    return float(spearmanr(a[m], b[m])[0])
