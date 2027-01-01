"""The numbers of the head-direction precision analysis for the main-findings page, in one file.

Reads the tables that hd_precision/compute.py wrote to results/main-findings/hd_precision/ and
writes results/main-findings/data/hd_precision.json. It computes nothing new: medians over
recordings of tables that are per recording, and a few differences and counts (``derived``).
Local.

Content of the file
  n            recordings, mice, mice per cell type, recordings without marked tether periods
  measures     every measure of recordings.csv: median, quartiles and range over recordings
  recordings   every measure per recording (for the charts); ``mice``: the mean per mouse
  light_dark   per measure and movement state: medians with the lights on and off, mean
               difference light minus dark with 95 % interval and p (hierarchical bootstrap over
               mice, then recordings), mice with a higher value in each, and the two values of
               every recording in the order of ``recordings``
  after_switch first second after a switch of the lights against the rest of that light period
  labels       error against the human labels on the held-out frames: per head keypoint in
               pixels, per estimate in degrees (measured, and derived from the pixel error),
               lights on against off, and the error of every labelled frame
  by_heading   difference between the two head-fixed estimates by head direction in the maze
               frame, relative to the mean of the recording: per recording and the median
  by_square, by_speed, by_state   median over recordings per bin: that difference and its SD,
               gross errors, keypoints below the likelihood cut-off, frames without a direction
  offset_map   square by head direction: median over recordings of the difference (squares and
               directions with 20 frames or more in at least 5 recordings)
  derived      numbers of the text that are differences or counts of the above

Usage: PYTHONPATH=src results/venv-qc/bin/python scripts/main_findings/hd_precision/page_data.py
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from hm2p.maze.topology import build_rose_maze

ROOT = Path(os.environ.get("HM2P_ROOT", str(Path(__file__).resolve().parents[3])))
F = ROOT / "results" / "main-findings"
D = F / "hd_precision"
BIN_COLUMNS = (
    "offset_mean_deg",
    "offset_sd_deg",
    "gross45",
    "gross90",
    "low_any",
    "low_nose_tip",
    "hd_missing",
)
LABEL_KEYS = {
    "distance between the two keypoints: median (px)": "distance_px",
    "angular error measured: median size (deg)": "median_deg",
    "angular error measured: 1.4826 x median size (deg)": "robust_sd_deg",
    "angular error measured: circular SD (deg)": "circ_sd_deg",
    "angular error measured: mean (deg)": "mean_deg",
    "angular error measured: factor on mean vector length": "mvl_factor",
    "angular error measured: share above 45 deg": "above45",
    "angular SD derived from the rms pixel error (deg)": "derived_from_rms_deg",
    "angular SD derived from the median pixel error (deg)": "derived_from_median_deg",
    "angular error measured, lights on: median size (deg)": "light_median_deg",
    "angular error measured, lights off: median size (deg)": "dark_median_deg",
    "angular error measured, lights on minus off: median size (deg)": "light_minus_dark_deg",
    "the same: p, lights permuted within recording": "light_minus_dark_p",
    "pixel error: median (px)": "median_px",
    "pixel error: rms (px)": "rms_px",
}


def num(v, d: int = 5):
    """A value for JSON: floats rounded, None when not finite; other numpy scalars as Python."""
    if isinstance(v, (float, np.floating)):
        return round(float(v), d) if np.isfinite(v) else None
    return v.item() if isinstance(v, np.generic) else v


def rows(table: pd.DataFrame) -> list[dict]:
    return [{k: num(v) for k, v in r.items()} for r in table.to_dict("records")]


rec = pd.read_csv(D / "recordings.csv", dtype={"animal": str})
mouse = pd.read_csv(D / "per-mouse.csv", dtype={"animal": str})
summary = pd.read_csv(D / "summary.csv", index_col="measure")
by_light = pd.read_csv(D / "by-light.csv", dtype={"animal": str})
tests = pd.read_csv(D / "light-dark.csv")
bins = pd.read_csv(D / "by-bin.csv", dtype={"bin": str})
omap = pd.read_csv(D / "offset-map.csv")
frames = pd.read_csv(D / "labels.csv")
label_rows = pd.read_csv(D / "labels-summary.csv")
order = list(rec.exp_id)

out = dict(
    n=dict(
        recordings=len(rec),
        mice=int(rec.animal.nunique()),
        mice_by_celltype={k: int(v) for k, v in rec.groupby("celltype").animal.nunique().items()},
        tether_not_marked=int((~rec.tether_marked).sum()),
    ),
    measures={
        m: {k: num(r[k]) for k in ("median", "q25", "q75", "min", "max", "n_recordings")}
        for m, r in summary.iterrows()
    },
    recordings=rows(rec),
    mice=rows(mouse),
    after_switch=rows(pd.read_csv(D / "after-switch.csv")),
)

# ---- lights on against off, with the two values of every recording
out["light_dark"] = []
for r in tests.to_dict("records"):
    g = by_light[(by_light.measure == r["measure"]) & (by_light.state == r["state"])]
    g = g.set_index("exp_id").reindex(order)
    out["light_dark"].append(
        {k: num(v) for k, v in r.items()}
        | dict(light=[num(v) for v in g.light], dark=[num(v) for v in g.dark])
    )

# ---- human labels
lab = {"n_frames": len(frames), "n_recordings": int(frames.exp_id.nunique())}
lab |= {"n_light": int(frames.light.sum()), "n_dark": int((~frames.light).sum())}
for r in label_rows.itertuples():
    lab.setdefault(r.of, {})[LABEL_KEYS[r.quantity]] = num(r.value)
    if LABEL_KEYS[r.quantity] in ("light_median_deg", "dark_median_deg"):
        lab[r.of]["n_" + LABEL_KEYS[r.quantity][:-11]] = int(r.n)
keep = ["exp_id", "light", "err_deg_ears", "err_deg_nose_head"]
lab["frames"] = rows(frames[keep])
out["labels"] = lab

# ---- the difference between the two head-fixed estimates by head direction, square, speed, state
h = bins[bins.variable == "heading"].assign(deg=lambda t: t["bin"].astype(float))
h = h.pivot(index="exp_id", columns="deg", values="offset_mean_deg").reindex(order)
out["by_heading"] = dict(
    heading_deg=[num(c) for c in h.columns],
    median=[num(v) for v in h.median()],
    recordings={e: [num(v) for v in h.loc[e]] for e in order},
)
cells = build_rose_maze().cell_list
for var in ("square", "speed", "state"):
    g = bins[bins.variable == var]
    med = g.groupby("bin", sort=False)[list(BIN_COLUMNS)].median()
    out[f"by_{var}"] = [
        {"bin": b}
        | ({"cell": [int(c) for c in cells[int(b)]]} if var == "square" else {})
        | {c: num(med.loc[b, c]) for c in BIN_COLUMNS}
        for b in med.index
    ]
m = omap.groupby(["square", "heading"]).offset_mean_deg.agg(["median", "size"])
m = m[m["size"] >= 5]
out["offset_map"] = [
    dict(square=int(s), heading_deg=int(hd), offset_deg=num(r["median"]), n=int(r["size"]))
    for (s, hd), r in m.iterrows()
]

# ---- numbers of the text that are differences or counts
late = rec.exp_id.str[:6] >= "202210"
pixel = [v["median_px"] for v in lab.values() if isinstance(v, dict) and "median_px" in v]
track, each = rec.mvl_factor_tracking, rec.mvl_factor_tracking_each
out["derived"] = dict(
    n_light_dark_tests=len(tests),
    n_light_dark_below_005=int((tests.p < 0.05).sum()),
    gross90_fused_not_reported=num(1 - rec.gross90_fused_reported.median()),
    fused_away_of_all_frames_max=num(rec.fused_away_of_all_frames.max(), 6),
    loss_tracking=[num(1 - each.median()), num(1 - track.median())],
    loss_spikes=num(1 - rec.mvl_factor_spikes.median()),
    loss_dff=num(1 - rec.mvl_factor_dff.median()),
    mice_time_costs_more=dict(
        spikes=int((mouse.mvl_factor_spikes < mouse.mvl_factor_tracking).sum()),
        dff=int((mouse.mvl_factor_dff < mouse.mvl_factor_tracking).sum()),
    ),
    agree_sd_from_october_2022=dict(
        n=int(late.sum()), min=num(rec.agree_sd[late].min()), max=num(rec.agree_sd[late].max())
    ),
    agree_sd_before=dict(
        n=int((~late).sum()),
        min=num(rec.agree_sd[~late].min()),
        max=num(rec.agree_sd[~late].max()),
    ),
    label_pixel_median_range=[num(min(pixel)), num(max(pixel))],
    # SD of the difference of two independent errors of the sizes found against the labels, and
    # the same measure (1.4826 x median size) of the difference between the two estimates
    label_two_errors_sd_deg=num(
        np.hypot(lab["ears"]["robust_sd_deg"], lab["nose_head"]["robust_sd_deg"])
    ),
    agree_robust_sd_deg=num(1.4826 * rec.agree_mad_deg.median()),
)

with open(F / "data" / "hd_precision.json", "w") as fh:
    json.dump(out, fh, allow_nan=False)
ms = out["measures"]
print(
    f"{out['n']['recordings']} recordings, {out['n']['mice']} mice; difference between the two "
    f"head-fixed estimates: SD {ms['agree_sd']['median']:.1f} deg; factor on mean vector length: "
    f"tracking {ms['mvl_factor_tracking']['median']:.3f}, spike rate "
    f"{ms['mvl_factor_spikes']['median']:.3f}, dF/F0 {ms['mvl_factor_dff']['median']:.3f}; "
    f"{out['derived']['n_light_dark_below_005']} of {out['derived']['n_light_dark_tests']} "
    f"comparisons of lights on and off below 0.05"
)
