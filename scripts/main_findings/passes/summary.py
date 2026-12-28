"""Summary of compute.py: window means per unit (animal under one fibre) and paired tests. Local."""

from __future__ import annotations

import collections
import csv
import os
import pickle
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

OUT = (
    os.environ.get("HM2P_ROOT", str(Path(__file__).resolve().parents[3]))
    + "/results/main-findings-2026-12-28/passes"
)
MIN_SOMA, MIN_EVENTS = 3, 10
d = pickle.load(open(f"{OUT}/traces.pkl", "rb"))
T, R = d["tgrid"], d["recordings"]
use = [r for r in R.values() if not r["exclude"] and r.get("n_soma_used", 0) >= MIN_SOMA]
print(
    f"recordings used: {len(use)} of {len(R)} (not excluded, {MIN_SOMA}+ counted soma with activity); soma {sum(r['n_soma_used'] for r in use)}"
)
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


def p_of(a, b=None):
    a = np.asarray(a, float)
    x = a if b is None else a - np.asarray(b, float)
    x = x[np.isfinite(x)]
    return float(wilcoxon(x).pvalue) if len(x) >= 6 and np.any(x != 0) else np.nan


def row(event):
    act, pred, spd, trav = (unit_traces(event, k) for k in ("act", "pred", "speed", "travel"))
    units = sorted(act)
    n_ev = sum(r["events"][event]["n"] for r in use if event in r["events"])
    print(f"\n{event}: {len(units)} units, {n_ev} events")
    print(
        "  window        activity  from movement state  difference  units above  p      head speed cm/s  travelling"
    )
    for name, (lo, hi) in WIN.items():
        a = np.array([wmean(act[u], lo, hi) for u in units])
        q = np.array([wmean(pred[u], lo, hi) for u in units])
        print(
            f"  {name:12s} {np.median(a):8.2f} {np.median(q):12.2f} {np.median(a - q):+17.2f} {int((a > q).sum()):6d}/{len(units)} {p_of(a, q):8.3f} {np.median([wmean(spd[u], lo, hi) for u in units]):12.1f} {np.median([wmean(trav[u], lo, hi) for u in units]):12.2f}"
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


def compare(ev_a, ev_b, lo, hi, label):
    aa, pa = unit_traces(ev_a, "act"), unit_traces(ev_a, "pred")
    ab, pb = unit_traces(ev_b, "act"), unit_traces(ev_b, "pred")
    units = sorted(set(aa) & set(ab))
    if len(units) < 6:
        print(f"  {label}: {len(units)} units, too few")
        return
    xa = np.array([wmean(aa[u], lo, hi) for u in units])
    xb = np.array([wmean(ab[u], lo, hi) for u in units])
    ra = xa - np.array([wmean(pa[u], lo, hi) for u in units])
    rb = xb - np.array([wmean(pb[u], lo, hi) for u in units])
    print(
        f"  {label:58s} activity {np.median(xa):5.2f} vs {np.median(xb):5.2f} (first higher {int((xa > xb).sum())}/{len(units)}, p {p_of(xa, xb):.3f}); beyond movement state {np.median(ra):+.2f} vs {np.median(rb):+.2f} (first higher {int((ra > rb).sum())}/{len(units)}, p {p_of(ra, rb):.3f})"
    )


print(
    "\ncomparisons (window in s relative to the event; paired over units, Wilcoxon signed-rank, not corrected)"
)
compare("junction_in", "corridor_in", -0.5, 0.5, "junction entry vs corridor entry, -0.5 to 0.5")
compare("junction_out", "corridor_out", -0.5, 0.5, "junction exit vs corridor exit, -0.5 to 0.5")
compare(
    "junction_out",
    "corridor_out",
    -1.0,
    0.0,
    "second before junction exit vs before corridor exit",
)
compare(
    "junction_out/paused",
    "junction_out/moving",
    -1.0,
    0.0,
    "second before exit: paused vs not paused passes",
)
compare(
    "junction_out/paused",
    "junction_out/moving",
    0.0,
    1.0,
    "second after exit: paused vs not paused passes",
)
compare("junction_in/light", "junction_in/dark", -0.5, 0.5, "junction entry: lights on vs off")
compare("corridor_in/light", "corridor_in/dark", -0.5, 0.5, "corridor entry: lights on vs off")
compare("junction_out/left", "junction_out/right", -1.0, 0.0, "second before exit: left vs right")
compare(
    "junction_out/straight", "junction_out/left", -1.0, 0.0, "second before exit: straight vs left"
)
compare(
    "junction_out/back", "junction_out/straight", -1.0, 0.0, "second before exit: back vs straight"
)
compare(
    "junction_out/stem",
    "junction_out/bar",
    -1.0,
    0.0,
    "second before exit: came by the stem vs by a bar arm",
)
compare(
    "junction_out/withpeek",
    "junction_out",
    -1.0,
    0.0,
    "second before exit: passes with a peek vs all",
)

# ---- per-cell test of the upcoming arm
rows = [r for r in csv.DictReader(open(f"{OUT}/cells.csv")) if r["exclude"] == "0"]
print(
    f"\nupcoming arm, given junction and arm in: {len(rows)} counted soma of recordings not excluded (permutation within junction and arm in, 1000 shuffles; 5 % expected by chance)"
)
for w in ("early", "approach", "inside", "after"):
    p = np.array([float(r[f"p_{w}"]) for r in rows if r[f"p_{w}"] != ""])
    byu = collections.defaultdict(list)
    for r in rows:
        if r[f"p_{w}"] != "":
            byu[f"{r['animal']} {r['fibre']}"].append(float(r[f"p_{w}"]) < 0.05)
    share = np.array([np.mean(v) for v in byu.values() if len(v) >= 5])
    pv = p_of(share - 0.05)
    print(
        f"  {w:9s} cells with p < 0.05: {100 * (p < 0.05).mean():5.1f} % of {len(p)}; p < 0.01: {100 * (p < 0.01).mean():4.1f} %; per unit (5+ cells) median {100 * np.median(share):.1f} %, above 5 % in {int((share > 0.05).sum())}/{len(share)}, p {pv:.3f}"
    )
print(
    "  the same test on behaviour (cos HD, sin HD, head speed), share of recordings with p < 0.05:"
)
for w in ("early", "approach", "inside", "after"):
    b = np.array([r["behaviour_p"][w] for r in use if "behaviour_p" in r])
    print(
        f"    {w:9s} cos HD {100 * np.nanmean(b[:, 0] < 0.05):5.1f} %  sin HD {100 * np.nanmean(b[:, 1] < 0.05):5.1f} %  speed {100 * np.nanmean(b[:, 2] < 0.05):5.1f} %  ({len(b)} recordings)"
    )
