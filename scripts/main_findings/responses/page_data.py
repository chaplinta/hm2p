"""Data of the page section on calcium events, speed, tuning strength and the new controls.

Gathers tests.csv, the mean curves over ROIs (speed, start and stop of movement, course of an
event) with intervals from the same bootstrap, the activity by syllable, and the tests of the
behaviour (behaviour.csv; recordings nested in mice, as in ``darkness/``) into
results/main-findings/data/responses.json.

Usage: PYTHONPATH=src python scripts/main_findings/responses/page_data.py
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from recording import CELLS, OUT, SIGNALS, F  # noqa: E402
from responses_stats import Pools, bh, mean_test, type_test  # noqa: E402

N_BOOT = 2000
SPEEDS = ("still", "1.5–3", "3–5", "5–8", "8–12", "> 12")


def sig4(v):
    """Four significant digits for JSON; None when not finite."""
    return float(f"{v:.4g}") if np.isfinite(v) else None


def curve(x: np.ndarray, animals: np.ndarray) -> dict:
    """Mean over ROIs of every column with its 95 % interval; a gap leaves the ROI out."""
    known = np.isfinite(x)
    k = x.shape[1]
    # sums of the values and numbers of ROIs that have one, both resampled together
    est, boot = Pools(np.hstack([np.where(known, x, 0.0), known]), animals, N_BOOT).means()
    with np.errstate(invalid="ignore", divide="ignore"):
        m, b = est[:k] / est[k:], boot[:, :k] / boot[:, k:]
    lo, hi = np.nanpercentile(b, [2.5, 97.5], axis=0)
    few = [c.sum() < 20 or len(set(animals[c])) < 5 for c in known.T]
    return {
        name: [None if f else sig4(q) for f, q in zip(few, v, strict=True)]
        for name, v in (("m", m), ("lo", lo), ("hi", hi))
    }


def behaviour() -> dict:
    """Every measure of behaviour.csv: lights on, off, their difference, and the cell types."""
    b = pd.read_csv(OUT / "behaviour.csv", dtype={"animal": str})
    w = b.pivot_table(
        index=["exp_id", "animal", "celltype", "measure"], columns="condition", values="value"
    ).reset_index()
    out = {}
    for m, d in w.groupby("measure"):
        d = d[np.isfinite(d.on) & np.isfinite(d.off)]
        if d.animal.nunique() < 8:
            continue
        r = mean_test(d.on - d.off, d.animal)
        t = type_test((d.on + d.off) / 2, d.animal, d.celltype)
        x = type_test(d.on - d.off, d.animal, d.celltype)
        out[m] = {
            "on": d.on.mean(),
            "off": d.off.mean(),
            "first": d["first"].mean() if "first" in d else np.nan,
            "n": len(d),
            "mice": r["n_mice"],
            "light": [r["est"], r["lo"], r["hi"], r["p"]],
            "type": [t["a"], t["b"], t["est"], t["lo"], t["hi"], t["p"], t["p_shuffle"]],
            "light_type": [x["est"], x["lo"], x["hi"], x["p"], x["p_shuffle"]],
        }
    for fam in ("syllable", "square"):
        k = [m for m in out if m.startswith(fam)]
        for name, i in (("light", 3), ("type", 5)):
            for m, q in zip(k, bh([out[m][name][i] for m in k]), strict=True):
                out[m][f"q_{name}"] = q
    return json.loads(
        json.dumps(out), parse_float=lambda s: sig4(float(s)), parse_constant=sig4_none
    )


def sig4_none(_):
    return None


def main() -> None:
    warnings.filterwarnings("ignore")
    t = pd.read_csv(OUT / "tests.csv", low_memory=False)
    tests = {}
    cols = ("est", "lo", "hi", "p", "q", "a", "b", "p_shuffle", "mice_above")
    for r in t.to_dict("records"):
        key = "|".join((r["section"], r["measure"], r["signal"], r["group"], r["contrast"]))
        v = {c: sig4(r[c]) for c in cols if c in r and np.isfinite(r[c])}
        tests[key] = v | {"n": r["n_rois"], "mice": r["n_mice"]}
    sp = pd.read_csv(OUT / "speed.csv", dtype={"animal": str})
    who = sp[sp.signal == SIGNALS[0]].reset_index(drop=True)
    a, g = who.animal.to_numpy(), who.group.to_numpy()
    z = np.load(OUT / "speed-curves.npz")
    speed = {f"{c}_{s}": curve(z[f"speed_{c}_{s}"], a) for c in ("light", "dark") for s in SIGNALS}
    move = {
        f"{e}_{c}_{s}": curve(z[f"{e}_{c}_{s}"], a)
        for e in ("start", "stop")
        for c in ("light", "dark")
        for s in SIGNALS
    }
    for e in ("start", "stop"):
        for c in ("light", "dark"):
            v = z[f"{e}speed_{c}"]
            move[f"{e}_{c}_speed"] = [sig4(q) for q in np.nanmean(v, axis=0)]
    ev = pd.read_csv(OUT / "events.csv", dtype={"animal": str})
    ce = np.load(OUT / "event-courses.npz")
    course = {}
    for k in CELLS:
        both = (ev.group == k).to_numpy() & (ev.gcamp != "8f").to_numpy()
        both &= np.isfinite(ce["light_dff"]).all(1) & np.isfinite(ce["dark_dff"]).all(1)
        for c in ("light", "dark"):
            course[f"{k}_{c}"] = curve(ce[f"{c}_dff"][both], ev.animal.to_numpy()[both])
        course[f"{k}_n"] = int(both.sum())
    sy = np.load(OUT / "syllables-rois.npz")
    use = {f"{k}_{s}": curve(sy[f"{k}_all_{s}"], a) for k in ("level", "excess") for s in SIGNALS}
    out = {
        "n": {k: int((g == k).sum()) for k in CELLS},
        "mice": int(who.animal.nunique()),
        "recordings": int(who.exp_id.nunique()),
        "tests": tests,
        "speeds": SPEEDS,
        "speed": speed,
        "onset": [sig4(v) for v in z["onset"]],
        "move": move,
        "grid": [sig4(v) for v in ce["grid"]],
        "course": course,
        "syllables": sy["syllables"].tolist(),
        "syllable": use,
        "behaviour": behaviour(),
    }
    p = F / "data" / "responses.json"
    p.write_text(json.dumps(out, separators=(",", ":"), ensure_ascii=False))
    print(p, round(p.stat().st_size / 1e6, 2), "MB,", len(tests), "tests")


if __name__ == "__main__":
    main()
