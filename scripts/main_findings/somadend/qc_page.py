"""Collect the data of the page reports/qc/qc-somadend.html: soma and dendrite ROIs of one neuron.

Reads the tables of pairs.py and events.py (``pairs.csv``, ``pair-events.csv``, ``events.csv``,
``summary.json`` in results/main-findings/somadend), and for every soma that was given one or
more dendrites the Suite2p summary images and ROI pixels (``ops.npy``, ``stat.npy``) and the
dF/F traces of ``sync.h5``. Writes

  results/qc/data/somadend.json            the page data: recordings, pairs, and per soma the
                                           crops of the enhanced mean image and the maximum
                                           projection with the outlines of its ROIs
  results/qc/assets/somadend/<unit>.json   per soma, loaded when it is opened: the dF/F traces
                                           of the soma and its dendrites in units of their
                                           noise SD, and the onset and class of every transient

``scripts/reports/build_qc_reports_html.py --reports somadend --data-dir <that data folder>`` then
builds the page. Local files only.

Usage: PYTHONPATH=src python scripts/main_findings/somadend/qc_page.py
"""

from __future__ import annotations

import json
import sys
from datetime import UTC, datetime
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pairs import OUT, ROOT, F, recordings, suite2p_stat  # noqa: E402
from somadend_stats import (  # noqa: E402
    ALPHA,
    JITTER_S,
    MIN_CLASS_EVENTS,
    MIN_EVENTS,
    MIN_FRAC,
    N_SURR,
    RESPONSE_SD,
    WINDOW_S,
)

from hm2p.qc.common import encode_u8, mask_intervals  # noqa: E402
from hm2p.qc.roi_assets import frame_images  # noqa: E402
from hm2p.qc.somadend import crop_box, crop_u8, outlines  # noqa: E402

QC = ROOT / "results" / "qc"
SHOW_S = 180.0  # stretch of the recording the trace view opens on
CODE = {"joint": 0, "dend_sub": 1, "dend_only": 2, "soma_sub": 3, "soma_only": 4}
PAIR_COLS = [
    *("n_soma", "n_dend", "n_joint", "frac_dend", "frac_soma", "z", "lag_median_s", "amp_rho"),
    *("gap_px", "dist_px", "hd_p_soma", "hd_p_dend"),
    *("ev_joint", "ev_soma_sub", "ev_dend_sub", "ev_soma_only", "ev_dend_only"),
]


def num(v, nd: int = 4):
    """A table value as a JSON number; None when it is not finite."""
    v = float(v)
    return round(v, nd) if np.isfinite(v) else None


def busiest(times: np.ndarray, length: float, width: float = SHOW_S) -> float:
    """Start of the stretch of ``width`` seconds that holds most of ``times``, in steps of 30 s."""
    starts = np.arange(0.0, max(30.0, length - width + 30.0), 30.0)
    counts = [((times >= a) & (times < a + width)).sum() for a in starts]
    return float(starts[int(np.argmax(counts))]) if len(times) else 0.0


def one_recording(rec: dict, chosen: pd.DataFrame, events: pd.DataFrame) -> list[dict]:
    """Page entries of the somata of one recording; writes their trace files."""
    with h5py.File(F / "sync" / rec["rel"] / "sync.h5") as h:
        t = h["frame_times"][:].astype(float)
        fps = float(h.attrs["fps_imaging"])
        dark = mask_intervals(~h["light_on"][:].astype(bool))
        bad = mask_intervals(h["bad_frames"][:].astype(bool))
        rois = np.unique(np.r_[chosen.soma.to_numpy(), chosen.dend.to_numpy()])
        noise = h["transients_roi/noise_sd"][:].astype(float)
        rows = h["dff"][rois].astype(float)
        dff = {int(r): row / noise[r] for r, row in zip(rois, rows, strict=True)}
        raw_head = h["F_raw"][:3, :2000]
    stat, plane = suite2p_stat(rec, raw_head)
    ops = np.load(plane / "ops.npy", allow_pickle=True).item()
    images = frame_images(ops)
    shape = (int(ops["Ly"]), int(ops["Lx"]))
    units = []
    for soma, pairs in chosen.groupby("soma"):
        pairs = pairs.sort_values("frac_dend", ascending=False)
        dends = [int(d) for d in pairs.dend]
        members = [int(soma), *dends]
        box = crop_box(
            np.concatenate([stat[r]["ypix"] for r in members]),
            np.concatenate([stat[r]["xpix"] for r in members]),
            shape,
        )
        key = f"{rec['exp_id']}_s{int(soma)}"
        ev = events[(events.soma == soma) & events.dend.isin(dends)]
        own = ev[ev.source == "soma"].drop_duplicates("onset_time")
        per_dend, alone = {}, []
        for d in dends:
            e = ev[ev.dend == d]
            mine = e[(e.source == "dend") & e.cls.isin(CODE)]
            missed = e[(e.source == "soma") & e.cls.isin(["soma_sub", "soma_only"])]
            both = pd.concat([mine, missed])
            per_dend[str(d)] = {
                "t": [round(float(v) - t[0], 2) for v in both.onset_time],
                "c": [CODE[c] for c in both.cls],
                "a": [num(v, 1) for v in both.amp_sd],
            }
            alone.append(both.onset_time[both.cls.isin(["dend_only", "soma_only"])].to_numpy())
        asset = {
            "fps": fps,
            "n": int(t.size),
            "dark": dark,
            "bad": bad,
            "show": [busiest(np.concatenate(alone) - t[0], t[-1] - t[0]), SHOW_S],
            "traces": {str(r): encode_u8(dff[r]) for r in members},
            "soma_t": [round(float(v) - t[0], 2) for v in own.onset_time],
            "events": per_dend,
        }
        (QC / "assets" / "somadend" / f"{key}.json").write_text(
            json.dumps(asset, separators=(",", ":"))
        )
        units.append(
            {
                "key": key,
                "exp_id": rec["exp_id"],
                "animal": rec["animal"],
                "celltype": rec["celltype"],
                "soma": int(soma),
                "dends": dends,
                "box": [int(v) for v in box],
                "frame": list(shape),
                "images": {
                    "mean": crop_u8(images["meanImgE"], box),
                    "max": crop_u8(images["max_proj"], box),
                },
                "outlines": {
                    str(r): outlines(stat[r]["ypix"], stat[r]["xpix"], box) for r in members
                },
            }
        )
    return units


if __name__ == "__main__":
    table = pd.read_csv(OUT / "pair-events.csv", dtype={"animal": str})
    chosen = table[table.sel].copy()
    events = pd.read_csv(OUT / "events.csv")
    tested = pd.read_csv(OUT / "pairs.csv", dtype={"animal": str})
    tested = tested[(tested.n_soma >= MIN_EVENTS) & (tested.n_dend >= MIN_EVENTS)]
    # the largest share of the dendrite's transients paired with a soma other than its own
    second = {}
    for name, g in tested.groupby(["exp_id", "dend"]):
        shares = np.sort(g.frac_dend.to_numpy())[::-1]
        second[name] = shares[1] if shares.size > 1 else np.nan
    (QC / "data").mkdir(parents=True, exist_ok=True)
    assets = QC / "assets" / "somadend"
    assets.mkdir(parents=True, exist_ok=True)
    for old in assets.glob("*.json"):
        old.unlink()
    sessions, units = [], []
    for rec in recordings():
        mine = chosen[chosen.exp_id == rec["exp_id"]]
        seen = tested[tested.exp_id == rec["exp_id"]]
        sessions.append(
            {
                "exp_id": rec["exp_id"],
                "animal": rec["animal"],
                "celltype": rec["celltype"],
                "exclude": False,
                "primary": rec.get("primary_exp") == "1",
                "notes": None,
                "summary": {
                    "somata": int(seen.soma.nunique()),
                    "dendrites": int(seen.dend.nunique()),
                    "pairs_tested": int(len(seen)),
                    "paired_dendrites": int(len(mine)),
                    "paired_somata": int(mine.soma.nunique()),
                },
                "error": None,
            }
        )
        if len(mine):
            units += one_recording(rec, mine, events[events.exp_id == rec["exp_id"]])
            print(rec["exp_id"], "somata", mine.soma.nunique(), flush=True)
    pairs = []
    for r in chosen.itertuples():
        row = {"exp_id": r.exp_id, "animal": r.animal, "celltype": r.celltype}
        row.update(soma=int(r.soma), dend=int(r.dend), same_unit=bool(r.same_unit))
        row["both_halves"] = bool(r.sel_h0 and r.sel_h1)
        row["second"] = num(second.get((r.exp_id, r.dend), np.nan))
        row.update({c: num(getattr(r, c)) for c in PAIR_COLS})
        pairs.append(row)
    doc = {
        "report": "somadend",
        "generated": datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC"),
        "criteria": {
            "window_s": WINDOW_S,
            "jitter_s": JITTER_S,
            "n_surrogates": N_SURR,
            "min_events": MIN_EVENTS,
            "min_frac": MIN_FRAC,
            "alpha": ALPHA,
            "response_sd": RESPONSE_SD,
            "min_class_events": MIN_CLASS_EVENTS,
        },
        "overview": json.loads((OUT / "summary.json").read_text()),
        "sessions": sessions,
        "pairs": pairs,
        "units": units,
    }
    out = QC / "data" / "somadend.json"
    out.write_text(json.dumps(doc, separators=(",", ":")))
    print(f"{len(units)} somata, {len(pairs)} pairs -> {out} ({out.stat().st_size / 1e6:.1f} MB)")
