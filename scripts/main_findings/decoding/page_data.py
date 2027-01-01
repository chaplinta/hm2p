"""The numbers of the page section on decoding head direction from the population.

Reads the tables of decoding/summarise.py (per-session.csv, summary.csv, celltype.csv,
timecourse.csv) and decoding/sessions.csv and info.csv of decoding/decode.py, and writes
results/main-findings/data/decoding.json. It computes nothing new: medians over the recordings
of the per-recording measures, the tests of summary.csv and celltype.csv as they are, and counts
of recordings.

Usage: PYTHONPATH=src python scripts/main_findings/decoding/page_data.py
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("HM2P_ROOT", str(Path(__file__).resolve().parents[3])))
F = ROOT / "results" / "main-findings"
D = F / "decoding"
ps = pd.read_csv(D / "per-session.csv", index_col=0, dtype={"animal": str})
summary = pd.read_csv(D / "summary.csv")
ct = pd.read_csv(D / "celltype.csv")
tc = pd.read_csv(D / "timecourse.csv")
d = pd.read_csv(D / "sessions.csv", low_memory=False)
info = pd.read_csv(D / "info.csv")


def num(v):
    if isinstance(v, (float, np.floating)):
        return None if not np.isfinite(v) else round(float(v), 4)
    if isinstance(v, np.integer):
        return int(v)
    return v


def stat(col: str) -> dict:
    v = ps[col].dropna()
    return dict(median=num(v.median()), min=num(v.min()), max=num(v.max()), n=int(v.size))


MEDIANS = (
    "n_rois",
    "error",
    "shift",
    "other",
    "occupancy",
    "linear",
    "linear_shift",
    "prior",
    "with_prior",
    "m_error",
    "m_shift",
    "m_occupancy",
    "m_linear",
    "m_prior",
    "m_with_prior",
    "LL_within",
    "DD_within",
    "LD_within",
    "DL_within",
    "m_LL",
    "m_DD",
    "m_LD",
    "m_DL",
    "maze_within",
    "maze_across",
    "top_share_10",
    "share_still",
    "class10_soma",
    "class10_dendrite",
    "class10_rejected_cell_like",
    "class10_control",
    "size_10",
    "error_best_window",
)
# recordings in which the most frequent heading alone decodes well below what chance gives
REST_BELOW = 60.0
rest = ps[ps.occupancy < REST_BELOW]
scan = d[
    (d.analysis == "scan") & (d.cond == "all") & (d.signal == "spikes") & (d.method == "bayes")
]
scan = scan[scan.scale == "stored"].groupby("window").value.median()
fps = float(info.fps.median())
out = dict(
    n_sessions=int(len(ps)),
    n_mice=int(ps.animal.nunique()),
    sessions_by_type={k: int(v) for k, v in ps.celltype.value_counts().items()},
    mice_by_type={k: int(v) for k, v in ps.groupby("celltype").animal.nunique().items()},
    stat={c: stat(c) for c in MEDIANS},
    tests={
        r["measure"]: {k: num(v) for k, v in r.items() if k not in ("measure", "what")}
        for r in summary.to_dict("records")
    },
    counts=dict(
        shift=int((ps.p_shift <= 0.05).sum()),
        other=int((ps.p_other <= 0.05).sum()),
        both=int(((ps.p_shift <= 0.05) & (ps.p_other <= 0.05)).sum()),
        adds=int((ps.p_adds <= 0.05).sum()),
        moving_shift=int((ps.p_m_shift <= 0.05).sum()),
        moving_adds=int((ps.p_m_adds <= 0.05).sum()),
    ),
    rest=dict(
        n=int(len(rest)),
        still=[num(rest.share_still.min()), num(rest.share_still.max())],
        occupancy=[num(rest.occupancy.min()), num(rest.occupancy.max())],
        error=[num(rest.error.min()), num(rest.error.max())],
        celltypes=sorted(rest.celltype.unique().tolist()),
        below=REST_BELOW,
    ),
    size=[
        dict(rois=int(c.split("_")[1]), error=num(ps[c].median()), n=int(ps[c].notna().sum()))
        for c in ("size_5", "size_10", "size_20", "size_40", "size_80", "size_120")
    ],
    window=[dict(seconds=num(k / fps), error=num(v)) for k, v in scan.items()],
    timecourse={
        f"{dec}_{cond}": [num(v) for v in g.groupby("t").error.median()]
        for (dec, cond), g in tc.groupby(["decoder", "cond"])
    },
    celltype={
        r["measure"]: {k: num(v) for k, v in r.items() if k != "measure"}
        for r in ct.to_dict("records")
    },
    celltype_tested=int(ct.q_boot.notna().sum()),
    celltype_after_correction=sorted(ct[ct.q_boot < 0.05].measure.tolist()),
    celltype_shuffle_after_correction=int((ct.q_shuffle < 0.05).sum()),
    celltype_mouse_after_correction=int((ct.q_mouse < 0.05).sum()),
)
with open(F / "data" / "decoding.json", "w") as fh:
    json.dump(out, fh, allow_nan=False)
s = out["stat"]
print(
    f"{out['n_sessions']} recordings of {out['n_mice']} mice; error {s['error']['median']:.1f} deg, shifted "
    f"{s['shift']['median']:.1f}, position alone {s['prior']['median']:.1f}; moving frames {s['m_error']['median']:.1f}; "
    f"{out['rest']['n']} recordings in which the most frequent heading does as well; "
    f"after correction: {out['celltype_after_correction']}"
)
