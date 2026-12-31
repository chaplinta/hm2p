"""Summary of the two tests of the past of compute.py, for every signal that has been run.

1. The arm the mouse came from, given the junction and the arm it leaves by (from-cells.csv).
2. The dead end visited before leaving a corner module by its stem (stem-cells.csv), with the
   four corners pooled by the turn out of the dead-end arm or by the side of the room.

For each signal, window and light condition: the share of counted cell bodies and of control
ROIs with p < 0.05, where 5 % is expected by chance, with the bootstrap of cell_level.py (mice,
then ROIs within each mouse); how many units (animal under one fibre, five or more ROIs) are
above 5 %; and the share of recordings in which behaviour (head direction, head speed, turning)
differs in the same test. Writes results/main-findings/passes/past-summary.csv and prints it.
"""

import os
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cell_level import share_test  # noqa: E402

OUT = (
    os.environ.get("HM2P_ROOT", str(Path(__file__).resolve().parents[3]))
    + "/results/main-findings/passes"
)
SIGNALS = {
    "": "spikes",
    "-dff": "dff",
    "-deconv": "deconv",
    "-events": "events",
    "-onsets": "onsets",
}
CONDS = ("all", "light", "dark")
FROM = {
    "before": "1.5 to 0.5 s before entering",
    "inside": "at the junction",
    "after": "0.5 to 1.5 s after leaving",
    "one_two": "1 to 2 s after leaving",
    "two_three": "2 to 3 s after leaving",
}
STEM = {
    "stem": "in the stem",
    "next": "at the next junction",
    "after": "0.5 to 1.5 s after it, straight on",
    "later": "1.5 to 2.5 s after it, straight on",
}
BEHAVIOUR = ("cos_hd", "sin_hd", "speed", "turning")
rows = []


def shares(cells, behaviour, col, test, signal, cond, window, frame=""):
    """One row per group for the p values in ``col``."""
    b = behaviour[behaviour[col].notna()]
    differs = (
        {v: float((b.loc[b.roi == v, col] < 0.05).mean()) for v in BEHAVIOUR} if len(b) else {}
    )
    for group in ("soma", "control"):
        q = cells[(cells.group == group) & cells[col].notna()]
        if len(q) < 20 or q.animal.nunique() < 3:
            continue
        t = share_test(q[col] < 0.05, q.animal, 0.05)
        n = q.groupby("unit").size()
        per = (q[col] < 0.05).groupby(q.unit).mean()[n >= 5]
        rows.append(
            dict(
                test=test,
                signal=signal,
                cond=cond,
                window=window,
                frame=frame,
                group=group,
                share=t["est"],
                lo=t["lo"],
                hi=t["hi"],
                p=t["p"],
                n=t["n_cells"],
                n_mice=t["n_mice"],
                units_above=int((per > 0.05).sum()),
                n_units=len(per),
                recordings=int(b.exp_id.nunique()) if len(b) else 0,
                **{f"behaviour_{k}": v for k, v in differs.items()},
            )
        )


def read(name, tag):
    path = f"{OUT}/{name}{tag}.csv"
    if not os.path.exists(path):
        return None
    d = pd.read_csv(path, dtype={"animal": str})
    d = d[d.exclude == 0]
    return d.assign(unit=d.animal + " " + d.fibre)


for tag, signal in SIGNALS.items():
    fc, fb = read("from-cells", tag), read("from-behaviour", tag)
    if fc is not None:
        for cond in CONDS:
            for w in FROM:
                shares(fc, fb, f"p_{w}_{cond}", "arm it came from", signal, cond, w)
    sc, sb = read("stem-cells", tag), read("stem-behaviour", tag)
    if sc is not None:
        for frame in ("turn", "room"):
            for cond in CONDS:
                for w in STEM:
                    shares(
                        sc,
                        sb,
                        f"p_{w}_{cond}_{frame}",
                        "dead end before the stem",
                        signal,
                        cond,
                        w,
                        frame,
                    )
out = pd.DataFrame(rows)
out.to_csv(f"{OUT}/past-summary.csv", index=False)
label = {**FROM, **{k: v for k, v in STEM.items() if k not in FROM}}
for (test, frame, cond), g in out.groupby(["test", "frame", "cond"], sort=False):
    print(
        f"\n== {test}{' (' + frame + ')' if frame else ''}, {cond}: share of ROIs with p < 0.05 (5 % by chance)"
    )
    names = STEM if test.startswith("dead end") else FROM
    for w in names:
        print(f"  {names[w]}")
        for signal in SIGNALS.values():
            x = g[(g.window == w) & (g.signal == signal)]
            if x.empty:
                continue
            parts = [
                f"{r.group} {100 * r.share:4.1f} % ({100 * r.lo:.1f} to {100 * r.hi:.1f}) n {r.n}, units above 5 %: {r.units_above}/{r.n_units}"
                for r in x.itertuples()
            ]
            r = x.iloc[0]
            beh = ", ".join(
                f"{k} {100 * r[f'behaviour_{k}']:.0f} %"
                for k in BEHAVIOUR
                if f"behaviour_{k}" in x
            )
            print(
                f"    {signal:7s} "
                + " | ".join(parts)
                + (
                    f" | behaviour differs: {beh} of {r.recordings} recordings"
                    if signal == "spikes"
                    else ""
                )
            )
