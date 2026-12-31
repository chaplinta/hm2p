"""The numbers of the encoding model that the main-findings page shows, gathered in one file.

Reads the summaries of encoding/cells_summary.py and encoding/shared_summary.py, the per-cell
tables of cells.py and shared.py, the shared shapes, and the binned tuning tests of stage 6
(tuning/pvalues.csv), and writes results/main-findings/data/encoding.json. It computes nothing
new except the cross-table with the binned tests. Local.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("HM2P_ROOT", str(Path(__file__).resolve().parents[3])))
F = ROOT / "results" / "main-findings"
ENC = F / "encoding"
SIGNALS = ("events", "spikes")
ORDER = ("speed", "walls", "conj", "light", "turn", "place", "heading")
TESTED = ("turn", "heading", "place", "conj", "walls", "speed")
BINS = ("0", "1", "5", "30")
RANKS = (1, 2, 3, 5, 8, 12, 20)
GROUPS = ("turn", "heading", "place", "conj", "walls", "speed", "light")


def num(v, d: int = 5):
    """A float for JSON: rounded, None when it is not finite."""
    if v is None:
        return None
    v = float(v)
    return round(v, d) if np.isfinite(v) else None


def pick(table: dict, signal: str, measure: str, keys=("est", "lo", "hi")) -> dict:
    r = table[signal, measure]
    return {k: num(r.get(k)) for k in keys}


summary = {
    (r.signal, r.measure): r._asdict() for r in pd.read_csv(ENC / "cells-summary.csv").itertuples()
}
shared = {
    (r.signal, r.measure): r._asdict()
    for r in pd.read_csv(ENC / "shared-summary.csv").itertuples()
}
cells = pd.read_csv(ENC / "cells-rois.csv", dtype={"animal": str})
cells = cells[cells.data == "real"]
peers = pd.read_csv(ENC / "shared-rois.csv", dtype={"animal": str})
peers = peers[peers.data == "real"]
rank = pd.read_csv(ENC / "shared-rank.csv", dtype={"animal": str})
binned = pd.read_csv(F / "tuning" / "pvalues.csv").rename(columns={"exp": "exp_id"})
with_units = ("est", "lo", "hi", "units_above", "n_units")

out = dict(
    n_cells=int(cells[cells.signal == "events"].shape[0]),
    n_mice=int(cells.animal.nunique()),
    n_recordings=int(cells.exp_id.nunique()),
    order=list(ORDER),
    bins=list(BINS),
    signals={},
)
for s in SIGNALS:
    c = cells[cells.signal == s]
    p = peers[(peers.signal == s) & peers.gain_both.notna()]
    o = dict(
        check={v: pick(summary, s, f"check_{v}") for v in ("beh", *TESTED, "light", "full")},
        n_check=int(summary[s, "check_beh"]["n"]),
        passes={
            v: {
                **pick(summary, s, f"pass_{v}", with_units),
                "bits": num(summary[s, f"pass_{v}"]["median_bits"]),
            }
            for v in ("full", "beh", *ORDER)
        },
        deviance=pick(summary, s, "dev_full"),
        variance={
            b: {
                **pick(summary, s, f"ev_full_{b}"),
                "top_tenth": num(summary[s, f"ev_full_{b}"]["top_tenth"]),
                "drift": num(summary[s, f"ev_full_{b}"]["drift"]),
            }
            for b in BINS
        },
        activity_light_over_dark=num(c.activity_light.sum() / c.activity_dark.sum(), 3),
        light={
            v: dict(
                lit=pick(summary, s, f"light_{v}"),
                dark=pick(summary, s, f"dark_{v}"),
                bits=pick(summary, s, f"light_minus_dark_bits_{v}", ("est", "lo", "hi", "p")),
                **({} if v == "full" else {"curve": pick(summary, s, f"inter_{v}", with_units)}),
            )
            for v in ("full", *TESTED)
        },
        peers=dict(
            n=int(len(p)),
            median_other=num(p.n_peers.median(), 1),
            check={k: pick(shared, s, f"check_{k}") for k in ("peer_unique", "beh_unique")},
            passes={
                k: {
                    **pick(shared, s, f"pass_{k}", with_units),
                    "bits": num(p[f"gain_{k}"].median()),
                }
                for k in ("beh", "peer", "peer_unique", "beh_unique")
            },
            deviance={k: pick(shared, s, f"dev_{k}") for k in ("beh", "peer", "both")},
            deviance_gain=pick(shared, s, "dev_both_minus_beh"),
            variance={
                b: {
                    **{k: pick(shared, s, f"ev_{k}_{b}") for k in ("beh", "peer", "both")},
                    "gain": pick(shared, s, f"ev_both_{b}_minus_beh"),
                }
                for b in BINS
            },
        ),
    )
    k = rank[rank.signal == s].merge(
        peers[peers.signal == s][["exp_id", "roi", "gain_beh"]], on=["exp_id", "roi"]
    )
    k = k[k.gain.notna() & k.gain_beh.notna()]
    o["shapes"] = dict(
        separate=num(k[k["rank"] == RANKS[0]].gain_beh.median()),
        ranks=[
            dict(
                k=r,
                median=num(shared[s, f"rank_{r}_minus_cell"]["median"]),
                better=num(shared[s, f"rank_{r}_minus_cell"]["better"]),
                **pick(shared, s, f"rank_{r}_minus_cell"),
            )
            for r in RANKS
        ],
    )
    z = np.load(ENC / f"shared-shapes-{s}.npz")
    sv = z["singular_values"] ** 2
    o["shapes"]["first_five"] = num(sv[:5].sum() / sv.sum())
    o["shapes"]["made_of"] = [
        dict(
            share=num(sv[i] / sv.sum()),
            parts={g: num((z["shapes"][:, i][z[f"cols_{g}"]] ** 2).sum(), 3) for g in GROUPS},
        )
        for i in range(5)
    ]
    out["signals"][s] = o

# ---- what the cells that pass the binned tests of stage 6 follow in the model (calcium events)
x = cells[cells.signal == "events"].merge(
    binned[["exp_id", "roi", "events_hd_all", "events_place_all"]],
    on=["exp_id", "roi"],
    how="left",
)
out["binned"] = {}
for name, col in (("hd", "events_hd_all"), ("place", "events_place_all")):
    tuned, rest = x[x[col] < 0.05], x[x[col] >= 0.05]
    out["binned"][name] = dict(
        n=int(len(tuned)),
        n_rest=int(len(rest)),
        tuned={v: num((tuned[f"p_{v}"] < 0.05).mean()) for v in TESTED},
        rest={v: num((rest[f"p_{v}"] < 0.05).mean()) for v in TESTED},
    )

# ---- control ROIs in the first version of the model (one shift per ROI), for the note on the walls
first = ENC / "all-summary.csv"
if first.exists():
    a = pd.read_csv(first)
    a = a[(a.design == "strict") & (a.variable == "walls")]
    out["first_version_walls"] = {
        f"{r.signal}_{r.group}": num(r.share)
        for r in a.itertuples()
        if r.group in ("soma", "control")
    }

# ---- cell types
ct = pd.concat([pd.read_csv(ENC / "cells-celltype.csv"), pd.read_csv(ENC / "shared-celltype.csv")])
lean = ct[(ct.signal == "events") & (ct.measure == "ev_both_5")].iloc[0]
out["celltype"] = dict(
    n=int(len(ct)),
    mouse=int((ct.p_mouse < 0.05).sum()),
    cell=int((ct.p_cell < 0.05).sum()),
    both=int(((ct.p_mouse < 0.05) & (ct.p_cell < 0.05)).sum()),
    variance_5=dict(
        penk=num(lean.penk),
        nonpenk=num(lean.nonpenk),
        p_cell=num(lean.p_cell),
        p_mouse=num(lean.p_mouse),
    ),
)
with open(F / "data" / "encoding.json", "w") as fh:
    json.dump(out, fh, allow_nan=False)
e = out["signals"]["events"]
print(
    f"{out['n_cells']} cell bodies, {out['n_mice']} mice, {out['n_recordings']} recordings; events: all together "
    f"{100 * e['passes']['full']['est']:.0f} %, variance over 5 s {100 * e['variance']['5']['est']:.1f} %, "
    f"with other cells {100 * e['peers']['variance']['5']['both']['est']:.1f} %; "
    f"binned head-direction cells {out['binned']['hd']['n']}, of which heading in the model "
    f"{100 * out['binned']['hd']['tuned']['heading']:.0f} %"
)
