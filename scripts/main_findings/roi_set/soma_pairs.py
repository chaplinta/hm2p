"""Pictures of the pairs of somata that may be one soma outlined twice, to be judged by eye.

One row per pair of ``pairs.csv`` (``compute.py``) whose two ROIs are counted somata and that is
either linked (alike and overlapping), alike without that overlap, or within NEAR_UM of each
other without being alike: the Suite2p mean image and maximum projection with both outlines,
and the dF/F0 of both in units of their noise SD over the 60 s with most transients.

Writes soma-pairs-<number>.png, ROWS pairs each, and prints which pair is in which row.
Local files only, results/main-findings/roi-set.

Usage: PYTHONPATH=src python scripts/main_findings/roi_set/soma_pairs.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "somadend"))
import roi_set_stats as rs  # noqa: E402
from pairs import F, recordings, suite2p_stat  # noqa: E402

from hm2p.qc.roi_assets import frame_images  # noqa: E402
from hm2p.qc.somadend import crop_box, outlines  # noqa: E402

OUT = F / "roi-set"
ROWS = 8
SHOW_S = 60.0
COLOURS = ("tab:cyan", "tab:orange")


def group_of(p: pd.Series) -> str:
    return "linked" if p.link else "alike, little overlap" if p.alike else "close, not alike"


def draw(axes, p: pd.Series, rec: dict) -> None:
    pair = (int(p.roi_a), int(p.roi_b))
    with h5py.File(F / "sync" / rec["rel"] / "sync.h5") as h:
        t = h["frame_times"][:].astype(float)
        x = [h["dff"][r].astype(float) / float(h["transients_roi/noise_sd"][r]) for r in pair]
        onset = h["transients/onset_time"][:][np.isin(h["transients/roi"][:], pair)]
        raw_head = h["F_raw"][:3, :2000]
    stat, plane = suite2p_stat(rec, raw_head)
    images = frame_images(np.load(plane / "ops.npy", allow_pickle=True).item())
    ypix, xpix = (np.concatenate([stat[r][k] for r in pair]) for k in ("ypix", "xpix"))
    box = crop_box(ypix, xpix, images["meanImgE"].shape, margin=15, min_size=60)
    for ax, name in zip(axes[:2], ("meanImgE", "max_proj"), strict=True):
        crop = np.asarray(images[name], float)[box[0] : box[1], box[2] : box[3]]
        ax.imshow(
            crop,
            cmap="gray",
            vmin=np.nanpercentile(crop, 1),
            vmax=np.nanpercentile(crop, 99.7),
            extent=(0, crop.shape[1], crop.shape[0], 0),
            aspect=1.414,
        )
        for r, c in zip(pair, COLOURS, strict=True):
            for poly in outlines(stat[r]["ypix"], stat[r]["xpix"], box):
                ax.plot(*np.array(poly).T, color=c, lw=1)
        ax.set_xticks([]), ax.set_yticks([])
    starts = np.arange(t[0], max(t[-1] - SHOW_S, t[0]) + 1, 10.0)
    at = starts[np.argmax([((onset >= s) & (onset < s + SHOW_S)).sum() for s in starts])]
    m = (t >= at) & (t < at + SHOW_S)
    for v, c in zip(x, COLOURS, strict=True):
        axes[2].plot(t[m] - at, v[m], color=c, lw=0.8)
    axes[2].set_ylabel("dF/F0 (noise SD)")
    axes[0].set_title(f"{rec['exp_id']}\nROIs {pair[0]} and {pair[1]}: {group_of(p)}", fontsize=8)
    axes[2].set_title(
        f"{p.dist_um:.1f} µm apart, {100 * p.overlap:.0f} % of pixels shared, {p.n_a} and {p.n_b} "
        f"transients, {100 * p.share:.0f} % together, correlation {p['corr']:.2f}",
        fontsize=8,
    )


if __name__ == "__main__":
    pairs = pd.read_csv(OUT / "pairs.csv")
    pairs = pairs[(pairs.kind_a == "soma") & (pairs.kind_b == "soma")]
    pairs = pairs[pairs.alike | (pairs.dist_um <= rs.NEAR_UM)]
    pairs = pairs.sort_values(["link", "alike", "dist_um"], ascending=[False, False, True])
    recs = {r["exp_id"]: r for r in recordings(excluded=True)}
    for old in OUT.glob("soma-pairs-*.png"):
        old.unlink()
    for n, start in enumerate(range(0, len(pairs), ROWS)):
        rows = pairs.iloc[start : start + ROWS]
        fig, ax = plt.subplots(
            len(rows),
            3,
            figsize=(13, 2.6 * len(rows)),
            squeeze=False,
            width_ratios=(1, 1, 3),
            layout="constrained",
        )
        for axes, (_, p) in zip(ax, rows.iterrows(), strict=True):
            draw(axes, p, recs[p.exp_id])
            print(n, p.exp_id, int(p.roi_a), int(p.roi_b), group_of(p))
        fig.savefig(OUT / f"soma-pairs-{n}.png", dpi=110)
        plt.close(fig)
    print(len(pairs), "pairs of somata")
