"""Main measures of the three first looks for cell bodies and for the control ROIs alone.

The summaries of neighbours/, frames/ and egocentric/ compare cells with all rejected ROIs. Here
their per-ROI tables are joined to the groups of roi_groups.py (column ``group`` of
tuning/pvalues.csv) and the main measure of each is given for cell bodies and for the control
group, over ROIs with the bootstrap of cell_level.py (mice, then ROIs within each mouse).

- egocentric: share of ROIs whose map of the walls around the head repeats between halves of the
  recording (p < 0.05 against time shifts).
- frames: leave-one-location-out score of a direction preference in the frame of the body, the
  maze and the room, above the mean of its time shifts.
- neighbours (brain_movement.py): repeatability between halves of the left-against-right turn
  preference, before movement of the image is removed.

Prints a table and writes results/main-findings/robust/first-looks-by-group.csv. Local.
"""

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cell_level import cell_test, share_test  # noqa: E402

F = (
    os.environ.get("HM2P_ROOT", str(Path(__file__).resolve().parents[3]))
    + "/results/main-findings/"
)
GROUPS = {"soma": "cell bodies", "control": "control ROIs"}
groups = pd.read_csv(F + "tuning/pvalues.csv", usecols=["exp", "roi", "group"]).rename(
    columns={"exp": "exp_id"}
)
rows = []


def add(analysis, measure, signal, x, fn):
    for g, label in GROUPS.items():
        q = x[x.group == g]
        if len(q) < 20 or q.animal.nunique() < 3:
            continue
        r = fn(q)
        rows.append(dict(analysis=analysis, measure=measure, signal=signal, rois=label, **r))


for signal in ("spikes", "events"):
    e = pd.read_csv(F + f"egocentric/rois_{signal}.csv", dtype={"animal": str})
    e = e[e.tested].merge(groups, on=["exp_id", "roi"])
    e = e[e.r_half_A_p.notna()]
    add(
        "egocentric",
        "map repeats between halves (share)",
        signal,
        e,
        lambda q: share_test(q.r_half_A_p < 0.05, q.animal, 0.05),
    )
    f = pd.read_csv(F + "frames/scores.csv", dtype={"animal": str})
    f = f[(f.cond == "all") & (f.signal == signal)].merge(groups, on=["exp_id", "roi"])
    for frame in ("body", "maze", "room"):
        f["score"] = f[frame] - f[frame + "_null"]
        add(
            "frames",
            f"{frame} frame (score above time shifts)",
            signal,
            f[f.score.notna()],
            lambda q: cell_test(q.score, q.animal, statistic=np.mean),
        )
    b = pd.read_csv(F + "neighbours/brain-movement-rois.csv", dtype={"animal": str})
    b = b.rename(columns={"kind": "group"})
    for name, label in (("dead_end", "at dead ends"), ("head_turn", "during head turns")):
        col = f"prod_{signal}_{name}_before"
        add(
            "turn preference",
            f"{label} (repeatability)",
            signal,
            b[b[col].notna()],
            lambda q, col=col: cell_test(q[col], q.animal, statistic=np.mean),
        )
out = pd.DataFrame(rows)
out.to_csv(F + "robust/first-looks-by-group.csv", index=False)
for (analysis, measure, signal), g in out.groupby(["analysis", "measure", "signal"], sort=False):
    print(
        f"{analysis:16s} {measure:42s} {signal:7s} "
        + " | ".join(
            f"{r.rois} {r.est:+.3f} ({r.lo:+.3f} to {r.hi:+.3f}) n {r.n_cells}"
            for r in g.itertuples()
        )
    )
