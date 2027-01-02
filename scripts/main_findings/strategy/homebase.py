"""Is there a home base: a square the mouse stays in, comes back to and explores from?

Time in a square depends on how often the layout of the maze leads through it and on the kind of
square. Squares are therefore compared with the squares of the same class: those that the
symmetry of the maze makes equal (the eight dead ends of the corners, the four corner junctions,
the two side junctions, the four long and the two cross corridors).

  fidelity     the square with most time in one part of the data, its share of the time of all
               squares of its class in another part, against the share expected by chance (one
               over the number of squares). Parts: first and second half of the route, also with
               the lights on or off in each, another recording of the mouse, a recording of
               another mouse. Choosing
               the square in one part and measuring in another keeps the choice out of the
               estimate. For time, still time and number of visits.
  start        the same share for the square the route starts in, after the first 2 min
  top          share of the time in the square with most time, and the chance of that much when
               the durations of the stays are exchanged within a class
  excursions   from leaving the square with most time to being back: number, moves, farthest
               distance, moves and seconds per move on the way out and back; the same from the
               other squares of its class

A home base is the place where a mouse spends most time and which it visits most often: Golani
et al. 1993. "Some characteristics of the exploratory behaviour of rats: a home base and
excursions from it." Behav Brain Res 53:21-33. doi:10.1016/s0166-4328(05)80263-3. Slow out and
fast back: Tchernichovski et al. 1998. "The dynamics of long term exploration in the rat."
Biol Cybern 78:423-432. doi:10.1007/s004220050446.

Writes homebase.csv (long: recording, measure, condition, value, null), homebase-maps.csv and
homebase-pairs.csv to results/main-findings/strategy. Local, half a minute.

Usage: PYTHONPATH=src python scripts/main_findings/strategy/homebase.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import strategy_stats as ss  # noqa: E402
from routes import MAZE, OUT, G, load  # noqa: E402

N_PERM = 1000
KINDS = ("time", "still", "visits")
LIGHTS = ("light", "dark")


def square_class() -> np.ndarray:
    """Class of every square: its kind and the kinds of the squares next to it."""
    kind = [ss._kind_of(MAZE, c) for c in MAZE.cell_list]
    return np.array([f"{kind[i]}|{'-'.join(sorted(kind[k] for k in G.nb[i]))}"
                     for i in range(G.n)])  # fmt: skip


CLASS = square_class()
SIZE = np.array([(c == CLASS).sum() for c in CLASS])
# the square that takes the place of each square when the maze is turned by 180 degrees
TURNED = np.array([MAZE.cell_to_idx.get((6 - x, 4 - y), -1) for x, y in MAZE.cell_list])


def maps(s: pd.DataFrame) -> dict[str, np.ndarray]:
    """Seconds, seconds still and visits per square."""
    return {
        "time": np.bincount(s.square, s.t_out - s.t_in, G.n),
        "still": np.bincount(s.square, s.still_s, G.n),
        "visits": np.bincount(s.square, minlength=G.n).astype(float),
    }


def favourite(m: np.ndarray) -> int:
    """Square with the largest value among those whose class has more than one square."""
    v = np.where(SIZE > 1, m, -1.0)
    return int(v.argmax()) if v.max() > 0 else -1


def share_in_class(m: np.ndarray, k: int) -> float:
    """Value of square ``k`` as a share of its class; NaN when the class has none."""
    if k < 0:
        return float("nan")
    total = m[CLASS[k] == CLASS].sum()
    return float(m[k] / total) if total > 0 else float("nan")


def main() -> None:
    info, stays, _ = load()
    who = info.set_index("exp_id")
    rng = np.random.default_rng(42)
    rows, pairs, whole = [], [], {}

    def add(e, measure, condition, value, null=np.nan):
        rows.append(dict(exp_id=e, animal=who.animal[e], measure=measure, condition=condition,
                         value=float(value), null=float(null)))  # fmt: skip

    for e in info.exp_id:
        s = stays[e]
        dwell = (s.t_out - s.t_in).to_numpy()
        half = np.cumsum(dwell) > dwell.sum() / 2
        light = s.light_out.to_numpy(bool)
        whole[e] = maps(s)
        parts = {"first half": maps(s[~half]), "second half": maps(s[half])}
        for c, m in (("light", light), ("dark", ~light)):
            parts |= {
                f"{c}, first half": maps(s[m & ~half]),
                f"{c}, second half": maps(s[m & half]),
            }
        for kind in KINDS:
            for a, b in (("first half", "second half"), *(
                (f"{x}, first half", f"{y}, second half") for x in LIGHTS for y in LIGHTS)):  # fmt: skip
                k = favourite(parts[a][kind])
                add(e, f"fidelity, {kind}", f"{a} to {b}", share_in_class(parts[b][kind], k),
                    1 / SIZE[k])  # fmt: skip
        later = maps(s[s.t_in > 120])
        k0 = int(s.square[0])
        if SIZE[k0] > 1:
            add(e, "start square, time", "all", share_in_class(later["time"], k0), 1 / SIZE[k0])

        # the square with most time, and the same with durations exchanged within a class
        t = whole[e]["time"]
        top = favourite(t)
        sq, null = s.square.to_numpy(), np.zeros(N_PERM)
        groups = [np.flatnonzero(CLASS[sq] == c) for c in np.unique(CLASS)]
        for i in range(N_PERM):
            d = dwell.copy()
            for g in groups:
                d[g] = d[rng.permutation(g)]
            m = np.bincount(sq, d, G.n)
            null[i] = m[favourite(m)] / m.sum()
        obs = t[top] / t.sum()
        add(e, "share of the top square", "all", obs, null.mean())
        add(e, "p of the top square", "all", (1 + (null >= obs).sum()) / (N_PERM + 1))
        add(e, "top square in visits: rank in class", "all",
            1 + (whole[e]["visits"][CLASS[top] == CLASS] > whole[e]["visits"][top]).sum(),
            (1 + SIZE[top]) / 2)  # fmt: skip

        # excursions from the top square, and from the others of its class
        def trips(base: int, sq=sq, s=s):
            d = G.dist[:, base]
            x = [ss.out_and_back(sq, s.t_in.to_numpy(), s.t_out.to_numpy(), a, b, d)
                 for a, b in ss.excursions(sq, s.start, base)]  # fmt: skip
            x = pd.DataFrame(x)
            if len(x) < 5:
                return None
            far = x[x.far >= 3]  # as far as another junction or dead end
            out = dict(
                excursions=len(x),
                moves=x.moves.median(),
                farthest=x.far.mean(),
                detour_out=(far.out_moves.sum() / far.far.sum()) if len(far) else np.nan,
                detour_back=(far.back_moves.sum() / far.far.sum()) if len(far) else np.nan,
                pace_out=(far.out_s / far.out_moves).median() if len(far) else np.nan,
                pace_back=(far.back_s / far.back_moves).median() if len(far) else np.nan,
                growth=ss.spearman(np.arange(len(x)), x.moves),
            )
            out["detour_back_minus_out"] = out["detour_back"] - out["detour_out"]
            out["pace_back_over_out"] = out["pace_back"] / out["pace_out"]
            return out

        mine = trips(top)
        others = [
            trips(k) for k in np.flatnonzero((CLASS[top] == CLASS) & (np.arange(G.n) != top))
        ]
        others = [o for o in others if o]
        if mine:
            for k, v in mine.items():
                ref = [o[k] for o in others if np.isfinite(o[k])]
                add(e, f"excursions, {k}", "all", v, np.mean(ref) if ref else np.nan)

    # favourite squares of one recording in another: same mouse, other mouse, two frames
    flip = who.orientation == 180
    for a in info.exp_id:
        for b in info.exp_id:
            if a == b:
                continue
            for frame in ("maze", "image"):
                turn = frame == "image" and flip[a] != flip[b]
                for kind in KINDS:
                    k = favourite(whole[a][kind])
                    k = int(TURNED[k]) if turn else k
                    pairs.append(dict(source=a, exp_id=b, animal=who.animal[b], frame=frame,
                                      kind=kind, same=who.animal[a] == who.animal[b], turned=turn,
                                      value=share_in_class(whole[b][kind], k),
                                      null=1 / SIZE[k]))  # fmt: skip
    pairs = pd.DataFrame(pairs)
    pairs.to_csv(OUT / "homebase-pairs.csv", index=False)
    for (e, frame, kind, same), g in pairs.groupby(["exp_id", "frame", "kind", "same"]):
        d = (g.value - g.null).mean()
        add(e, f"fidelity, {kind}",
            f"{'another recording' if same else 'another mouse'}, {frame}", d, 0.0)  # fmt: skip

    pd.DataFrame(rows).to_csv(OUT / "homebase.csv", index=False)
    pd.DataFrame(
        [dict(exp_id=e, square=i, col=MAZE.cell_list[i][0], row=MAZE.cell_list[i][1],
              **{k: round(float(m[k][i]), 2) for k in KINDS})
         for e, m in whole.items() for i in range(G.n)]
    ).to_csv(OUT / "homebase-maps.csv", index=False)  # fmt: skip
    d = pd.DataFrame(rows)
    x = d.groupby(["measure", "condition"]).agg(value=("value", "mean"), null=("null", "mean"),
                                                n=("value", "count"))  # fmt: skip
    print(x.round(3).to_string())
    print((d[d.measure == "p of the top square"].value < 0.05).sum(), "recordings with p < 0.05")


if __name__ == "__main__":
    main()
