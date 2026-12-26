"""Patching review: morphology metrics from the trees saved by the legacy pipeline.

The SWC tracings are not on this machine. What exists is one ``morph_data.mat``
per cell, written in 2022 by ``morphology_readout.m``. It holds the apical tree,
the combined basal tree, the soma outline, the pial surface trace and the axon
(TREES toolbox structures: ``dA`` adjacency, ``X``, ``Y``, ``Z``), after soma
subtraction, Y flip and rotation to the pial surface, plus the statistics the
TREES toolbox computed (``gstats``, ``dstats``).

For every cell this script writes three sets of numbers:

``ml_*``    the values stored by MATLAB (what the 2022 tables were built from).
``port_*``  ``hm2p.patching.morphology.compute_tree_stats`` / ``compute_sholl``
            run on the same trees, to test the Python port against MATLAB.
``rev_*``   measures added for this review, mainly about truncation: where the
            soma sat in the image stack, how far the tree extends on the side
            towards the cut slice surface (z below the soma) and on the side
            away from it, and the cable length on each side.

TREES toolbox: Cuntz et al. 2010. "One rule to grow them all: a general theory
of neuronal branching and its practical application." PLoS Computational
Biology 6(8):e1000877. doi:10.1371/journal.pcbi.1000877
(code: https://www.treestoolbox.org).
Sholl analysis: Sholl 1953. "Dendritic organization in the neurons of the
visual and motor cortices of the cat." Journal of Anatomy 87(4):387-406.

Nothing is written outside the repository. Outputs go to
``results/patching_review/`` (git-ignored).
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.io as sio

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

DEFAULT_DATA = Path(
    "/Users/tristan/Library/CloudStorage/Dropbox/Neuro/Margrie/hm2p/patching/patching"
)
GSTATS = ["len", "max_plen", "bpoints", "mpeucl", "maxbo", "mblen", "mplen", "mbo", "width", "height", "depth"]
PORT_KEY = {
    "len": "total_length",
    "max_plen": "max_path_length",
    "bpoints": "n_branch_points",
    "mpeucl": "mean_eucl_path_ratio",
    "maxbo": "max_branch_order",
    "mblen": "mean_branch_length",
    "mplen": "mean_path_length",
    "mbo": "mean_branch_order",
    "width": "width",
    "height": "height",
    "depth": "depth",
}

#: Half-thickness (um, in z) of the slab around the soma used for the
#: truncation-matched measures. 12 um is inside the imaged range of every
#: cell but one (cell 11, 10 um on each side).
SLAB_HALF_UM = 12.0

log = logging.getLogger("patching_review_morph")


def tree_arrays(t) -> dict:
    """TREES structure -> coordinates and parent index (-1 for the root).

    In the TREES toolbox ``dA(i, j) = 1`` means node ``j`` is the parent of
    node ``i``, so every row holds at most one entry.
    """
    xyz = np.c_[np.asarray(t.X, float), np.asarray(t.Y, float), np.asarray(t.Z, float)]
    da = t.dA.tocoo()
    parent = np.full(len(xyz), -1, dtype=int)
    parent[da.row] = da.col
    return {"xyz": xyz, "parent": parent}


def to_port_inputs(tr: dict) -> tuple[pd.DataFrame, np.ndarray]:
    n = len(tr["xyz"])
    nodes = pd.DataFrame(
        {
            "id": np.arange(n),
            "x": tr["xyz"][:, 0],
            "y": tr["xyz"][:, 1],
            "z": tr["xyz"][:, 2],
            "radius": 1.0,
            "parent_id": tr["parent"],
        }
    )
    child = np.flatnonzero(tr["parent"] >= 0)
    edges = np.c_[tr["parent"][child], child]
    return nodes, edges


def review_tree(tr: dict) -> dict:
    """Truncation-related measures for one tree (coordinates relative to soma)."""
    xyz, parent = tr["xyz"], tr["parent"]
    child = np.flatnonzero(parent >= 0)
    seg = np.linalg.norm(xyz[child] - xyz[parent[child]], axis=1)
    seg_xy = np.linalg.norm(xyz[child, :2] - xyz[parent[child], :2], axis=1)
    zmid = (xyz[child, 2] + xyz[parent[child], 2]) / 2
    n_child = np.bincount(parent[child], minlength=len(xyz))
    bp = n_child > 1
    tips = n_child == 0
    radial = np.linalg.norm(xyz, axis=1)
    in_slab = np.abs(zmid) <= SLAB_HALF_UM
    node_in_slab = np.abs(xyz[:, 2]) <= SLAB_HALF_UM
    r_xy = np.linalg.norm(xyz[:, :2], axis=1)
    return {
        "len_slab": float(seg[in_slab].sum()),
        "len_xy_slab": float(seg_xy[in_slab].sum()),
        "bp_slab": int((bp & node_in_slab).sum()),
        "radial_xy_slab": float(r_xy[node_in_slab].max()) if node_in_slab.any() else np.nan,
        "len": float(seg.sum()),
        "len_xy": float(seg_xy.sum()),
        "len_shallow": float(seg[zmid < 0].sum()),
        "len_deep": float(seg[zmid >= 0].sum()),
        "bp": int(bp.sum()),
        "bp_deep": int((bp & (xyz[:, 2] >= 0)).sum()),
        "tips": int(tips.sum()),
        "n_roots": int((parent < 0).sum()),
        "root_children": int(n_child[np.flatnonzero(parent < 0)].sum()),
        "zmin": float(xyz[:, 2].min()),
        "zmax": float(xyz[:, 2].max()),
        "max_radial": float(radial.max()),
        "max_radial_xy": float(np.linalg.norm(xyz[:, :2], axis=1).max()),
    }


def thin(xyz: np.ndarray, n: int = 900) -> list:
    step = max(1, len(xyz) // n)
    return np.round(xyz[::step], 1).tolist()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data-root", type=Path, default=DEFAULT_DATA)
    ap.add_argument("--out", type=Path, default=REPO / "results" / "patching_review")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args.out.mkdir(parents=True, exist_ok=True)

    from hm2p.patching.morphology import compute_sholl, compute_tree_stats

    cells = pd.read_csv(REPO / "metadata" / "patching" / "cells.csv", encoding="latin-1")
    legacy = pd.read_csv(args.data_root / "analysis" / "metrics.csv")

    rows, arrays = [], {}
    for _, c in cells.iterrows():
        name = f"{int(c['cell_index']):03d}-{c['animal_id']}-{c['slice_id']}-{int(c['cell_slice_id'])}"
        fp = args.data_root / "processed" / name / "morph_data.mat"
        if not fp.exists():
            continue
        md = sio.loadmat(fp, squeeze_me=True, struct_as_record=False)["morphData"]
        trees = {
            "api": tree_arrays(md.traces[0]),
            "bas": tree_arrays(md.traces[1]),
            "soma": tree_arrays(md.traces[2]),
        }
        surface = np.c_[np.asarray(md.traces_opt.surface.X, float), np.asarray(md.traces_opt.surface.Y, float)]
        has_axon = hasattr(md.traces_opt.axon, "X")
        row = {
            "cell_index": int(c["cell_index"]),
            "animal_id": c["animal_id"],
            "cell_type": c["cell_type"],
            "slice_id": c["slice_id"],
            "hemisphere": c["hemisphere"],
            "area": c["area"],
            "layer": c["layer"],
            "quality": str(c["quality"]).strip(),
            "depth_slice": float(c["depth_slice"]),
            "depth_pial_csv": float(c["depth_pial"]),
            "soma_z_stack": float(md.soma_stats.mz),
            "depth_pial": float(md.surface_stats.dist_soma),
            "surface_angle_deg": float(md.surface_stats.angle_soma_deg),
            "has_axon_trace": int(has_axon),
        }
        arr = {"surface": thin(surface, 300)}
        for key, stats in (("api", md.apical_stats), ("bas", md.basal_stats)):
            g = stats.gstats
            for s in GSTATS:
                row[f"ml_{key}_{s}"] = float(getattr(g, s))
            sh = np.asarray(stats.dstats.sholl, float)
            rad = np.asarray(stats.dsholl, float)
            row[f"ml_{key}_shlpeakcr"] = float(sh.max())
            row[f"ml_{key}_shlpeakcrdist"] = float(rad[int(np.argmax(sh))])
            row[f"ml_{key}_sholl_step"] = float(np.median(np.diff(rad))) if len(rad) > 1 else np.nan
            if key == "bas":
                row["ml_bas_ntrees"] = float(g.basaltrees)

            nodes, edges = to_port_inputs(trees[key])
            ps = compute_tree_stats(nodes, edges)
            for s in GSTATS:
                row[f"port_{key}_{s}"] = float(ps[PORT_KEY[s]])
            # As MATLAB does it: circles around the root of the tree, given as diameters.
            root = trees[key]["xyz"][trees[key]["parent"] < 0][0]
            psh = compute_sholl(nodes, root, rad / 2.0, edges)
            row[f"port_{key}_shlpeakcr"] = float(psh.max())
            row[f"port_{key}_shlpeakcrdist"] = float(rad[int(np.argmax(psh))])

            rv = review_tree(trees[key])
            for k, v in rv.items():
                row[f"rev_{key}_{k}"] = v
            arr[f"{key}_sholl_r"] = rad[::5].tolist()
            arr[f"{key}_sholl_n"] = sh[::5].tolist()
            arr[f"{key}_xyz"] = thin(trees[key]["xyz"])
        arr["soma_xyz"] = thin(trees["soma"]["xyz"], 60)

        zmin = min(row["rev_api_zmin"], row["rev_bas_zmin"])
        zmax = max(row["rev_api_zmax"], row["rev_bas_zmax"])
        row["rev_z_above"] = -zmin  # extent towards z = 0 of the stack
        row["rev_z_below"] = zmax
        row["rev_z_extent"] = zmax - zmin
        row["rev_len_total"] = row["rev_api_len"] + row["rev_bas_len"]
        row["rev_len_deep"] = row["rev_api_len_deep"] + row["rev_bas_len_deep"]
        row["rev_len_shallow"] = row["rev_api_len_shallow"] + row["rev_bas_len_shallow"]
        row["rev_frac_shallow"] = row["rev_len_shallow"] / row["rev_len_total"]
        row["rev_len_slab"] = row["rev_api_len_slab"] + row["rev_bas_len_slab"]
        row["rev_slab_ok"] = int(min(row["rev_z_above"], row["rev_z_below"]) >= SLAB_HALF_UM)

        leg = legacy.loc[legacy.cell_index == row["cell_index"]].iloc[0]
        for col in legacy.columns:
            if col.startswith("morph_"):
                row[f"csv_{col}"] = float(leg[col])
        rows.append(row)
        arrays[str(row["cell_index"])] = arr
        log.info(
            "cell %2d %s  soma z %5.1f  z above/below %5.1f/%5.1f  bas len %6.0f (deep %6.0f)  ntrees %d",
            row["cell_index"],
            row["cell_type"],
            row["soma_z_stack"],
            row["rev_z_above"],
            row["rev_z_below"],
            row["rev_bas_len"],
            row["rev_bas_len_deep"],
            int(row["ml_bas_ntrees"]),
        )

    df = pd.DataFrame(rows)
    df.to_csv(args.out / "morph_cells.csv", index=False)
    (args.out / "morph_arrays.json").write_text(json.dumps(arrays))
    log.info("wrote %s (%d cells)", args.out / "morph_cells.csv", len(df))


if __name__ == "__main__":
    main()
