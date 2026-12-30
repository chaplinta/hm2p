"""Summary of compute.py: activity around route events against what the movement state gives.

Each test is over cells: the median over counted somas of a per-cell difference, with a bootstrap
that resamples mice and then cells within each mouse (cell_level.py; Saravanan et al. 2020,
Neurons, Behavior, Data analysis, and Theory 3(5), PMID 33644783, preprint doi:10.1101/819334).
The window means per unit (animal under one fibre) are printed beside it as a check that one
mouse does not carry a result. Local.
"""

from __future__ import annotations

import collections
import os
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cell_level import cell_test, share_test  # noqa: E402

OUT = (
    os.environ.get("HM2P_ROOT", str(Path(__file__).resolve().parents[3]))
    + "/results/main-findings/passes"
)
MIN_SOMA, MIN_EVENTS = 3, 10
d = pickle.load(open(f"{OUT}/traces.pkl", "rb"))
T, R = d["tgrid"], d["recordings"]
use = [r for r in R.values() if not r["exclude"] and r.get("n_soma_used", 0) >= MIN_SOMA]
print(
    f"recordings used: {len(use)} of {len(R)} (not excluded, {MIN_SOMA}+ counted soma with activity); soma {sum(r['n_soma_used'] for r in use)}"
)
CW = pd.read_csv(f"{OUT}/cell-windows.csv")
CW = CW[(CW.exclude == 0) & (CW.n >= MIN_EVENTS)].dropna(subset=["act", "pred"])
CW["animal"] = CW.animal.astype(str)
WIN = {
    "-2 to -1 s": (-2.0, -1.0),
    "-0.5 to 0 s": (-0.5, -0.01),
    "0 to 0.5 s": (0.0, 0.5),
    "1 to 2 s": (1.0, 2.0),
}


def unit_traces(event, key):
    """Per unit, the mean over its recordings of one trace of one event type."""
    acc = collections.defaultdict(list)
    for r in use:
        ev = r["events"].get(event)
        if ev and ev["n"] >= MIN_EVENTS and np.isfinite(ev[key]).any():
            acc[f"{r['animal']} {r['fibre']}"].append(ev[key])
    return {u: np.nanmean(v, axis=0) for u, v in acc.items()}


def wmean(tr, lo, hi):
    m = (T >= lo) & (T <= hi)
    return float(np.nanmean(tr[m]))


def cells_of(event, window):
    """Per-cell rows of one event type and window, indexed by recording and ROI."""
    q = CW[(CW.event == event) & (CW.window == window)]
    return q.set_index(["exp_id", "roi"])


def tested(r):
    """A cell-level difference as text: estimate, interval, p, counts."""
    return (
        f"{r['est']:+.3f} ({r['lo']:+.3f} to {r['hi']:+.3f}), p {r['p']:.4f}, "
        f"{r['n_cells']} cells of {r['n_mice']} mice"
    )


def row(event):
    act, pred, spd, trav = (unit_traces(event, k) for k in ("act", "pred", "speed", "travel"))
    units = sorted(act)
    n_ev = sum(r["events"][event]["n"] for r in use if event in r["events"])
    print(f"\n{event}: {len(units)} units, {n_ev} events")
    print(
        "  window        activity  from movement state  units above  head speed cm/s  travelling  | cells: activity minus movement state (median, 95 % interval)"
    )
    for name, (lo, hi) in WIN.items():
        a = np.array([wmean(act[u], lo, hi) for u in units])
        q = np.array([wmean(pred[u], lo, hi) for u in units])
        c = cells_of(event, name)
        t = tested(cell_test(c.act - c.pred, c.animal)) if len(c) else "no cells"
        print(
            f"  {name:12s} {np.median(a):8.2f} {np.median(q):12.2f} {int((a > q).sum()):12d}/{len(units)} {np.median([wmean(spd[u], lo, hi) for u in units]):12.1f} {np.median([wmean(trav[u], lo, hi) for u in units]):12.2f}  | {t}"
        )
    return units, act, pred


for event in (
    "junction_in",
    "junction_out",
    "corridor_in",
    "corridor_out",
    "deadend_in",
    "deadend_out",
    "peek",
):
    row(event)
print(
    "\nmedian dwell (s) over recordings: junction",
    round(float(np.nanmedian([r["dwell"]["junction"] for r in use])), 2),
    "corridor",
    round(float(np.nanmedian([r["dwell"]["corridor"] for r in use])), 2),
    "dead end",
    round(float(np.nanmedian([r["dwell"]["deadend"] for r in use])), 2),
)
print(
    "activity by movement state (cell mean over own mean), median over recordings:",
    {k: round(float(np.median([r["state_mean"][k] for r in use])), 2) for k in ("0", "1", "2")},
)


def compare(ev_a, ev_b, window, label):
    a, b = cells_of(ev_a, window), cells_of(ev_b, window)
    both = a.join(b[["act", "pred"]], rsuffix="_b", how="inner")
    if both.animal.nunique() < 6:
        print(f"  {label}: {both.animal.nunique()} mice with cells in both, too few")
        return
    raw = cell_test(both.act - both.act_b, both.animal)
    beyond = cell_test((both.act - both.pred) - (both.act_b - both.pred_b), both.animal)
    print(
        f"  {label:58s} activity {both.act.median():5.2f} vs {both.act_b.median():5.2f}, first minus second {tested(raw)}; beyond movement state {tested(beyond)}"
    )


print(
    "\ncomparisons (window in s relative to the event; median over cells of the per-cell difference, bootstrap over mice then cells, not corrected)"
)
compare(
    "junction_in", "corridor_in", "-0.5 to 0.5 s", "junction entry vs corridor entry, -0.5 to 0.5"
)
compare(
    "junction_out", "corridor_out", "-0.5 to 0.5 s", "junction exit vs corridor exit, -0.5 to 0.5"
)
compare(
    "junction_out",
    "corridor_out",
    "-1 to 0 s",
    "second before junction exit vs before corridor exit",
)
compare(
    "junction_out/paused",
    "junction_out/moving",
    "-1 to 0 s",
    "second before exit: paused vs not paused passes",
)
compare(
    "junction_out/paused",
    "junction_out/moving",
    "0 to 1 s",
    "second after exit: paused vs not paused passes",
)
compare(
    "junction_in/light", "junction_in/dark", "-0.5 to 0.5 s", "junction entry: lights on vs off"
)
compare(
    "corridor_in/light", "corridor_in/dark", "-0.5 to 0.5 s", "corridor entry: lights on vs off"
)
compare(
    "junction_out/left", "junction_out/right", "-1 to 0 s", "second before exit: left vs right"
)
compare(
    "junction_out/straight",
    "junction_out/left",
    "-1 to 0 s",
    "second before exit: straight vs left",
)
compare(
    "junction_out/back",
    "junction_out/straight",
    "-1 to 0 s",
    "second before exit: back vs straight",
)
compare(
    "junction_out/stem",
    "junction_out/bar",
    "-1 to 0 s",
    "second before exit: came by the stem vs by a bar arm",
)
compare(
    "junction_out/withpeek",
    "junction_out",
    "-1 to 0 s",
    "second before exit: passes with a peek vs all",
)

# ---- per-cell test of the upcoming arm
rows = pd.read_csv(f"{OUT}/cells.csv")
rows = rows[rows.exclude == 0]
rows["unit"] = rows.animal.astype(str) + " " + rows.fibre
print(
    f"\nupcoming arm, given junction and arm in: {len(rows)} counted soma of recordings not excluded (permutation within junction and arm in, 1000 shuffles; 5 % expected by chance)"
)
for w in ("early", "approach", "inside", "after"):
    q = rows[rows[f"p_{w}"].notna()]
    p = q[f"p_{w}"].to_numpy(float)
    by_unit = (q[f"p_{w}"] < 0.05).groupby(q.unit).agg(["mean", "size"])
    share = by_unit[by_unit["size"] >= 5]["mean"].to_numpy()
    t = share_test(p < 0.05, q.animal.astype(str), 0.05)
    print(
        f"  {w:9s} cells with p < 0.05: {100 * t['est']:5.1f} % of {len(p)} ({100 * t['lo']:.1f} to {100 * t['hi']:.1f} %), p against 5 % {t['p']:.4f}, {t['n_mice']} mice; p < 0.01: {100 * (p < 0.01).mean():4.1f} %; per unit (5+ cells) median {100 * np.median(share):.1f} %, above 5 % in {int((share > 0.05).sum())}/{len(share)}"
    )
print(
    "  the same test on behaviour (cos HD, sin HD, head speed), share of recordings with p < 0.05:"
)
for w in ("early", "approach", "inside", "after"):
    b = np.array([r["behaviour_p"][w] for r in use if "behaviour_p" in r])
    print(
        f"    {w:9s} cos HD {100 * np.nanmean(b[:, 0] < 0.05):5.1f} %  sin HD {100 * np.nanmean(b[:, 1] < 0.05):5.1f} %  speed {100 * np.nanmean(b[:, 2] < 0.05):5.1f} %  ({len(b)} recordings)"
    )


# ---- the arm the mouse came from, given the junction and the arm it leaves by
def paired_p(a, b):
    """Wilcoxon signed-rank p over units; NaN with fewer than six pairs or no difference."""
    d = np.asarray(a, float) - np.asarray(b, float)
    d = d[np.isfinite(d)]
    return float(wilcoxon(d).pvalue) if len(d) >= 6 and np.any(d != 0) else np.nan


WINDOWS = {
    "before": "1.5 to 0.5 s before entering (still in the arm it came from)",
    "inside": "at the junction",
    "after": "0.5 to 1.5 s after leaving",
    "later": "1.5 to 2.5 s after leaving",
}
for tag, signal in (("", "spike rate"), ("-events", "calcium events")):
    if not os.path.exists(f"{OUT}/from-cells{tag}.csv"):
        continue
    fc = pd.read_csv(f"{OUT}/from-cells{tag}.csv", dtype={"animal": str})
    fc = fc[fc.exclude == 0]
    fc["unit"] = fc.animal + " " + fc.fibre
    print(
        f"\nthe arm the mouse came from, given junction and arm out, {signal}: share of ROIs with "
        "p < 0.05 (permutation within junction and arm out; 5 % expected by chance)"
    )
    for w, label in WINDOWS.items():
        parts, per = [], {}
        for group in ("soma", "control"):
            q = fc[(fc.group == group) & fc[f"p_{w}"].notna()]
            t = share_test(q[f"p_{w}"] < 0.05, q.animal, 0.05)
            n = q.groupby("unit").size()
            per[group] = (q[f"p_{w}"] < 0.05).groupby(q.unit).mean()[n >= 5]
            parts.append(
                f"{group} {100 * t['est']:5.1f} % ({100 * t['lo']:.1f} to {100 * t['hi']:.1f}) of {t['n_cells']}, "
                f"p against 5 % {t['p']:.4f}, units above 5 %: {int((per[group] > 0.05).sum())}/{len(per[group])}"
            )
        both = pd.concat(per, axis=1).dropna()
        higher = int((both.soma > both.control).sum())
        print(
            f"  {label:62s} "
            + " | ".join(parts)
            + f" | soma above control in {higher}/{len(both)} units, p {paired_p(both.soma, both.control):.3f}"
        )
    fb = pd.read_csv(f"{OUT}/from-behaviour{tag}.csv")
    fb = fb[fb.exclude == 0]
    print("  the same test on behaviour, share of recordings with p < 0.05:")
    for w in WINDOWS:
        print(
            f"    {w:7s} "
            + "  ".join(
                f"{name} {100 * (fb[f'{name}_{w}'].dropna() < 0.05).mean():5.1f} %"
                for name in ("cos_hd", "sin_hd", "speed", "turning")
            )
            + f"  ({int(fb[f'cos_hd_{w}'].notna().sum())} recordings)"
        )
