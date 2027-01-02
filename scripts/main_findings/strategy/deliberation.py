"""Hesitation at junctions: where it occurs, and whether it tells which arm is taken.

Four signs of hesitation in a junction pass: time in the junction, a pause (still for 0.5 s or
more), the summed change of head direction beyond the net turn from the way in to the way out,
and a peek (the head less than half a square into an arm and back). Summed head movement at the
choice point is the usual sign of vicarious trial and error; Redish 2016. "Vicarious trial and
error." Nat Rev Neurosci 17:147-159. doi:10.1038/nrn.2015.30.

Passes are compared only with passes of the same situation (kind of junction, entered from the
stem or from a bar arm): a value is its rank among them, from -0.5 to 0.5.

  rate      share of passes with a pause and with a peek, median time in the junction, median
            extra head movement; by situation (passes in which the mouse turned back left out,
            because turning takes time), by lights, by third of the recording
  rank      the same as mean rank in the situation, lights on and off, first and last third
  peek      after a peek into one of the two arms ahead: whether that arm is taken, and how
            often it is taken from the same arm of the same junction without a peek
            (deliberation-peeks.csv, one row per peek)
  rare      how often the less usual of the two arms ahead is taken, with and without a sign of
            hesitation; the usual arm is that of the other passes of the recording from the same
            arm of the same junction
  back      how often the mouse turns back, with and without hesitation

Writes deliberation.csv (long: recording, measure, condition, value, null) to
results/main-findings/strategy. Local, a few seconds.

Usage: PYTHONPATH=src python scripts/main_findings/strategy/deliberation.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import strategy_stats as ss  # noqa: E402
from routes import OUT, G, load  # noqa: E402

MIN = 8  # passes on each side of a comparison
NET = {"back": 180.0, "left": 90.0, "right": 90.0, "straight": 0.0}


def prepare(p: pd.DataFrame) -> pd.DataFrame:
    """The passes with their situation, signs of hesitation and the usual arm ahead."""
    d = p[~p.filled.astype(bool)].copy()
    d["situation"] = d.role + " from " + d.entry
    d["sweep"] = (d.head_sweep_deg - d.choice.map(NET)).clip(lower=0)
    d["peek"] = d.n_peeks > 0
    for k in ("dwell_s", "sweep"):
        d[f"{k}_rank"] = ss.rank_within(d[k], d.situation)
    d["long"] = d.dwell_s_rank > 1 / 6  # the longest third of the situation
    d["sweeping"] = d.sweep_rank > 1 / 6
    d["back"] = d.choice == "back"
    usual = np.full(len(d), np.nan)
    out, a_in, j = d.arm_out.to_numpy(), d.arm_in.to_numpy(), d.junction.to_numpy()
    for i in range(len(d)):
        ahead = [n for n in G.nb[j[i]] if n != a_in[i]]
        m = (j == j[i]) & (a_in == a_in[i]) & (np.arange(len(d)) != i)
        n = [int((out[m] == k).sum()) for k in ahead]
        if out[i] in ahead and sum(n) >= 5 and n[0] != n[1]:
            usual[i] = float(out[i] == ahead[int(np.argmax(n))])
    d["rare"] = 1 - usual
    return d


def split(d: pd.DataFrame, value: str, sign: str) -> tuple[float, float]:
    """Mean of ``value`` with and without ``sign``, over situations with both, weighted alike."""
    a, b, w = [], [], []
    for _, g in d[d[value].notna()].groupby("situation"):
        y, n = g[g[sign]][value], g[~g[sign]][value]
        if len(y) >= 3 and len(n) >= 3:
            a.append(y.mean())
            b.append(n.mean())
            w.append(len(y))
    if sum(w) < MIN:
        return np.nan, np.nan
    return float(np.average(a, weights=w)), float(np.average(b, weights=w))


def peeked(k: pd.DataFrame, d: pd.DataFrame) -> pd.DataFrame:
    """The peeks into an arm ahead that were the last of their pass, with what came after.

    ``took``: the mouse then took that arm. ``usual``: share of the passes without a peek or a
    turn back, from the same arm of the same junction, that took it (half where there are fewer
    than three).
    """
    g = k[k["last"] & (k.arm != k.arm_in)].copy()
    plain = d[~d.peek & ~d.back]
    ref = []
    for r in g.itertuples():
        m = plain[(plain.junction == r.junction) & (plain.arm_in == r.arm_in)]
        ref.append((m.arm_out == r.arm).mean() if len(m) >= 3 else 0.5)
    return g.assign(took=(g.arm == g.arm_out).astype(float), usual=ref)


def main() -> None:
    info, _, passes = load()
    peeks = pd.read_csv(OUT / "peeks.csv")
    rows, looks = [], []
    for e, a in zip(info.exp_id, info.animal, strict=True):
        d = prepare(passes[e])
        looks.append(peeked(peeks[peeks.exp_id == e], d).assign(animal=a))

        def add(measure, condition, value, null=np.nan, e=e, a=a):
            rows.append(dict(exp_id=e, animal=a, measure=measure, condition=condition,
                             value=float(value), null=float(null)))  # fmt: skip

        conds = {
            "all": np.ones(len(d), bool),
            "light": (d.light_in == 1).to_numpy(),
            "dark": (d.light_in == 0).to_numpy(),
            "first third": (d.third == 1).to_numpy(),
            "last third": (d.third == 3).to_numpy(),
        }
        for c, m in conds.items():
            g = d[m]
            if len(g) < MIN:
                continue
            add("pause, share", c, g.paused.mean())
            add("peek, share", c, g.peek.mean())
            add("time in junction, rank", c, g.dwell_s_rank.mean())
            add("head movement, rank", c, g.sweep_rank.mean())
            ahead = g[~g.back]
            add("pause, share, going ahead", c, ahead.paused.mean())
            add("time in junction, rank, going ahead", c, ahead.dwell_s_rank.mean())
            add("head movement, rank, going ahead", c, ahead.sweep_rank.mean())
            add("turns back, share", c, g.back.mean())
            for s, h in g[~g.back].groupby("situation"):
                if len(h) >= MIN:
                    add(f"pause, share: {s}", c, h.paused.mean())
                    add(f"peek, share: {s}", c, h.peek.mean())
                    add(f"time in junction (s): {s}", c, h.dwell_s.median())
                    add(f"extra head movement (deg): {s}", c, h.sweep.median())
            if c in ("all", "light", "dark"):
                for sign, label in (("paused", "pause"), ("sweeping", "head movement"),
                                    ("peek", "peek"), ("long", "long stay")):  # fmt: skip
                    add(f"less usual arm with {label}", c, *split(g, "rare", sign))
                    add(f"turns back with {label}", c,
                        *split(g.assign(b=g.back.astype(float)), "b", sign))  # fmt: skip
    d = pd.DataFrame(rows)
    d.to_csv(OUT / "deliberation.csv", index=False)
    pd.concat(looks).to_csv(OUT / "deliberation-peeks.csv", index=False)
    x = d.pivot_table(index="measure", columns="condition", values="value", aggfunc="mean")
    x["null"] = d[d.condition == "all"].groupby("measure").null.mean()
    print(x.round(3).to_string())


if __name__ == "__main__":
    main()
