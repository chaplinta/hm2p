"""Strength and shape of the tuning to head direction and place, lights on and off, every signal.

The page tests whether an ROI is tuned (a share of ROIs at p < 0.05). This gives how strongly and
how sharply, per ROI (cell bodies, dendrites, rejected ROIs with cell-like events),
signal and light condition, with the maps, bins, smoothing and speed threshold of stage 6
(``hm2p.analysis.tuning``; head speed of the body of 2.5 cm/s or more):

  mvl      mean vector length of the head-direction tuning curve, and the same minus its mean
           over N_SHIFTS circular shifts of the activity (``mvl_x``). A curve made from few
           events is uneven by chance, and by more with fewer events; the shifted activity has
           the same number, so the excess can be compared between light and dark
  width    full width at half height of the largest peak of that curve (deg)
  info     spatial information (hm2p.analysis.tuning) and its excess over the shifts (``info_x``);
           dF/F0 is taken from its lowest value per ROI, as it has no zero (``dff`` only)
  sparsity, field, fields   sparsity of the place map, share of the visited bins at or above
           half its peak, and number of separate patches of 3 bins or more
  pd_*     angle between the preferred head directions in the lit and the dark frames
           (``pd_across``) and between those in odd and even light cycles of one condition
           (``pd_within``, mean of light and dark)
  thin_*   calcium events only: mvl and information above the shifts with the number of events
           in light and dark made equal (the smaller of the two, at least MIN_LD; N_DRAWS draws)

The p values of all ROIs, signals and conditions are those stored by ``tuning/controls.py`` and
``robust/compute.py`` (2,000 shifts).

Writes tuning.csv to results/main-findings/responses, a row per ROI and signal. Local.

Usage: PYTHONPATH=src python scripts/main_findings/responses/tuning.py
"""

from __future__ import annotations

import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from hm2p.analysis.significance import hd_tuning_significance, place_tuning_significance
from hm2p.analysis.tuning import (
    compute_hd_tuning_curve,
    frames_with_hd,
    place_bin_edges,
    preferred_direction,
    spatial_sparsity,
    tuning_width_fwhm,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from recording import OUT, SIGNALS, WORKERS, load, recordings  # noqa: E402
from responses_stats import circular_difference, field_measures, runs  # noqa: E402

N_SHIFTS, N_DRAWS, MIN_LD, SPEED_CM_S = 100, 3, 8, 2.5
CONDS = ("all", "light", "dark")


def one(rec: dict) -> pd.DataFrame:
    t0 = time.time()
    d = load(rec["exp_id"])
    light, hd, x, y, fps = d["light"], d["hd"], d["x_cm"], d["y_cm"], d["fps"]
    mv = d["good"] & (d["speed_stage6"] >= SPEED_CM_S)
    masks = {"all": mv, "light": mv & light, "dark": mv & ~light}
    hmask = {c: frames_with_hd(hd, m) for c, m in masks.items()}
    edges = place_bin_edges(x, y, mv, 2.5)
    cyc = np.cumsum(np.r_[0, np.abs(np.diff(light.astype(int)))]) // 2 % 2
    n = light.size

    def hd_of(s, c, rng) -> dict:
        r = hd_tuning_significance(s, hd, hmask[c], n_shuffles=N_SHIFTS, rng=rng)
        return {
            "mvl": r["observed"],
            "mvl_x": r["observed"] - float(np.nanmean(r["shuffle_distribution"])),
            "width": tuning_width_fwhm(r["tuning_curve"], r["bin_centers"]),
            "pd": preferred_direction(r["tuning_curve"], r["bin_centers"]),
        }

    def place_of(s, c, rng) -> dict:
        r = place_tuning_significance(
            s, x, y, masks[c], n_shuffles=N_SHIFTS, bin_size=2.5, smoothing_sigma=1.2,
            min_occupancy_s=0.5, fps=fps, rng=rng, bin_edges=edges,
        )  # fmt: skip
        f, k = field_measures(r["rate_map"])
        return {
            "info": r["observed"],
            "info_x": r["observed"] - float(np.nanmean(r["shuffle_distribution"])),
            "sparsity": spatial_sparsity(r["rate_map"], r["occupancy_map"]),
            "field": f,
            "fields": k,
        }

    def pd_of(s, m) -> float:
        return preferred_direction(*compute_hd_tuning_curve(s, hd, m))

    rows = []
    for name in SIGNALS:
        for i, ident in enumerate(d["ident"].to_dict("records")):
            rng = np.random.default_rng(20270101 + ident["roi"])
            s = d["sig"][name][i]
            r = dict(ident, signal=name)
            if not (s[mv] != 0).any():
                continue
            sp = s - s[mv].min() if name == "dff" else s
            for c in CONDS:
                if not (s[masks[c]] != 0).any():
                    continue
                r |= {f"{k}_{c}": v for k, v in hd_of(s, c, rng).items()}
                r |= {f"{k}_{c}": v for k, v in place_of(sp, c, rng).items()}
            if "pd_light" in r and "pd_dark" in r:
                halves = {(c, h): hmask[c] & (cyc == h) for c in ("light", "dark") for h in (0, 1)}
                if all((s[m] != 0).any() for m in halves.values()):
                    p = {k: pd_of(s, m) for k, m in halves.items()}
                    r["pd_within"] = np.mean(
                        [circular_difference(p[c, 0], p[c, 1]) for c in ("light", "dark")]
                    )
                    r["pd_across"] = np.mean(
                        [
                            circular_difference(p["light", a], p["dark", b])
                            for a in (0, 1)
                            for b in (0, 1)
                        ]
                    )
                r["pd_light_dark"] = circular_difference(r["pd_light"], r["pd_dark"])
            if name == "events":
                st, en = runs(s > 0)
                on = {c: np.flatnonzero(masks[c][st]) for c in ("light", "dark")}
                k = min(len(v) for v in on.values())
                r["n_moving"], r["n_ld"] = int(masks["all"][st].sum()), k
                if k >= MIN_LD:
                    for c in ("light", "dark"):
                        v = []
                        for _ in range(N_DRAWS):
                            z = np.zeros(n)
                            for j in rng.choice(on[c], k, replace=False):
                                z[st[j] : en[j]] = 1.0
                            v.append((hd_of(z, c, rng)["mvl_x"], place_of(z, c, rng)["info_x"]))
                        r[f"thin_mvl_x_{c}"], r[f"thin_info_x_{c}"] = np.mean(v, axis=0)
            rows.append(r)
    print(rec["exp_id"], len(d["ident"]), "ROIs", round(time.time() - t0), "s", flush=True)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    recs = recordings()
    if sys.argv[1:]:  # only the first so many recordings, to time it; writes nothing
        one(recs[int(sys.argv[1])])
        sys.exit()
    with ProcessPoolExecutor(WORKERS + 1) as p:
        pd.concat(p.map(one, recs), ignore_index=True).to_csv(OUT / "tuning.csv", index=False)
