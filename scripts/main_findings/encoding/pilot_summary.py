"""Summary of the encoding-model pilot (encoding/pilot.py).

For each signal, design and group of ROIs: the gain of the full model over drift alone, and for
every group of regressors what it adds when it comes last (``unique``) and, in the first design,
what it explains on its own (``alone``); all in bits per unit of activity on held-out frames.

A value is set against the same quantity for activity shifted in time: the share of ROIs above
the 95th percentile of the shifted values of their group (5 % expected when nothing is encoded).
With four recordings there is no test between the cell types; the values are given per
recording.

Also: whether the turning curve of the model points the way of the left-against-right difference
of turning/compute.py in the same cell bodies.

Writes results/main-findings/encoding/pilot-summary.csv and prints tables. Local.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("HM2P_ROOT", str(Path(__file__).resolve().parents[3])))
OUT = ROOT / "results" / "main-findings" / "encoding"
ORDER = ("turn", "heading", "place", "conj", "walls", "speed", "light")
NAME = {
    "full": "all together",
    "turn": "turning speed",
    "heading": "heading",
    "place": "place",
    "conj": "place x heading",
    "walls": "walls around the head",
    "speed": "speed and movement",
    "light": "lights",
}

d = pd.read_csv(OUT / "pilot-rois.csv", dtype={"animal": str})
d = d[d.activity > 0]
rows = []
for (signal, design, group), x in d.groupby(["signal", "design", "group"]):
    real, shifted = x[x.data == "real"], x[x.data == "shifted"]
    for v in ("full", *ORDER):
        col = "gain_full" if v == "full" else f"unique_{v}"
        if col not in x or real[col].notna().sum() == 0:
            continue
        thr = shifted[col].quantile(0.95)
        alone = real.get(f"alone_{v}")
        rows.append(
            dict(
                signal=signal,
                design=design,
                group=group,
                variable=v,
                n=int(real[col].notna().sum()),
                median=float(real[col].median()),
                q25=float(real[col].quantile(0.25)),
                q75=float(real[col].quantile(0.75)),
                share_above_shifted=float((real[col] > thr).mean()),
                share_positive=float((real[col] > 0).mean()),
                shifted_median=float(shifted[col].median()),
                shifted_95=float(thr),
                alone_median=float(alone.median())
                if alone is not None and alone.notna().any()
                else np.nan,
                recordings_above=int(
                    sum((r[col] > thr).mean() > 0.05 for _, r in real.groupby("exp_id"))
                ),
                n_recordings=int(real.exp_id.nunique()),
            )
        )
s = pd.DataFrame(rows)
s.to_csv(OUT / "pilot-summary.csv", index=False)

for signal in ("spikes", "events"):
    for design in ("square", "strict"):
        x = s[(s.signal == signal) & (s.design == design)]
        if x.empty:
            continue
        print(f"\n===== {signal}, design {design}: bits per unit of activity on held-out frames")
        print(f"  {'':24s} {'cell bodies':>44s}   {'control ROIs':>40s}")
        for v in ("full", *ORDER):
            a, c = (
                x[(x.variable == v) & (x.group == "soma")],
                x[(x.variable == v) & (x.group == "control")],
            )
            if a.empty:
                continue
            a, c = a.iloc[0], c.iloc[0]
            alone = "" if not np.isfinite(a.alone_median) else f" alone {a.alone_median:+.3f}"
            print(
                f"  {NAME[v]:24s} median {a['median']:+.3f} ({a.q25:+.3f} to {a.q75:+.3f}), above shifted "
                f"{100 * a.share_above_shifted:3.0f} % ({a.recordings_above}/{a.n_recordings} rec){alone:13s} | "
                f"median {c['median']:+.3f}, above shifted {100 * c.share_above_shifted:3.0f} %"
            )

# ---- per recording, cell bodies
soma = d[(d.group == "soma") & (d.data == "real")]
sh = d[(d.group == "soma") & (d.data == "shifted")]
print("\n===== cell bodies per recording: share above the shifted 95th percentile, strict design")
for signal in ("spikes", "events"):
    x, y = (q[(q.signal == signal) & (q.design == "strict")] for q in (soma, sh))
    print(f"  {signal}")
    for (e, ct, fb), r in x.groupby(["exp_id", "celltype", "fibre"]):
        out = []
        for v in ORDER:
            thr = y[f"unique_{v}"].quantile(0.95)
            out.append(f"{v} {100 * (r[f'unique_{v}'] > thr).mean():3.0f} %")
        print(
            f"    {e[-7:]} {ct:8s} {fb} n {len(r):2d}  full {r.gain_full.median():+.3f}  "
            + "  ".join(out)
        )

# ---- the turning curve of the model against the earlier left-against-right difference
turn = pd.read_csv(
    ROOT / "results" / "main-findings" / "turning" / "per-roi.csv", dtype={"animal": str}
)
print(
    "\n===== direction of the turning preference: model against turning/compute.py (cell bodies)"
)
for signal in ("spikes", "events"):
    asym = []
    for f in sorted(OUT.glob(f"coef-*-{signal}-strict.npz")):
        z = np.load(f, allow_pickle=True)
        e = f.name[len("coef-") : -len(f"-{signal}-strict.npz")]
        w = z["coef"][z["cols_turn"]]  # (7 bumps from fast right to fast left, rois)
        asym.append(
            pd.DataFrame(dict(exp_id=e, roi=z["rois"], model=w[4:].mean(0) - w[:3].mean(0)))
        )
    a = pd.concat(asym).merge(turn[turn.signal == signal], on=["exp_id", "roi"])
    a = a[(a.group == "soma") & a.lr_held.notna()]
    tuned = a[a.p_lr_held < 0.05]
    rho = a[["model", "lr_held"]].corr(method="spearman").iloc[0, 1]
    print(
        f"  {signal}: same direction in {100 * (np.sign(a.model) == np.sign(a.lr_held)).mean():.0f} % of "
        f"{len(a)} cell bodies, and in {100 * (np.sign(tuned.model) == np.sign(tuned.lr_held)).mean():.0f} % of the "
        f"{len(tuned)} with p < 0.05 there; rank correlation {rho:.2f}"
    )
