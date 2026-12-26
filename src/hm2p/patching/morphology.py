"""Morphology processing: SWC loading, soma subtraction, rotation, tree statistics.

Loading, centring and rotation follow the 2022 MATLAB analysis
(``morphology_readout.m``), which used the TREES toolbox. Three things differ
from it on purpose:

- The basal dendrites stay separate trees. MATLAB joined them end to end into
  one, so path lengths, branch orders and branch points depended on the number of
  dendrites and on the order of the files. Here each dendrite is measured from
  its own root and the values are pooled.
- Sholl circles are centred on the soma, not on the root of the first tree.
- Sholl positions are radii. TREES reports diameters.

References
----------
TREES toolbox:
    Cuntz et al. 2010. "One rule to grow them all: a general theory of neuronal
    branching and its practical application." PLoS Computational Biology
    6:e1000877. doi:10.1371/journal.pcbi.1000877. Code: https://www.treestoolbox.org

Sholl analysis:
    Sholl 1953. "Dendritic organization in the neurons of the visual and motor
    cortices of the cat." Journal of Anatomy 87:387-406.
"""

from __future__ import annotations

from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

# ============================================================================
# SWC parser
# ============================================================================

#: Standard SWC column names
_SWC_COLUMNS = ["id", "type", "x", "y", "z", "radius", "parent_id"]


def _load_swc(path: Path) -> dict[str, Any]:
    """Parse an SWC file into a dict with 'nodes' DataFrame and 'edges' array.

    SWC format columns: id, type, x, y, z, radius, parent_id.
    Lines beginning with ``#`` are treated as comments and skipped.

    Parameters
    ----------
    path : Path
        Path to the ``.swc`` file.

    Returns
    -------
    dict
        ``nodes`` — :class:`pandas.DataFrame` with columns
        ``id, type, x, y, z, radius, parent_id``.
        ``edges`` — ``(E, 2)`` int array of ``(parent_id, child_id)`` pairs
        (excluding the root whose parent_id is ``-1``).
    """
    rows: list[list[float]] = []
    with open(path) as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            parts = stripped.split()
            if len(parts) < 7:
                continue
            rows.append([float(v) for v in parts[:7]])

    if not rows:
        raise ValueError(f"No valid SWC data found in {path}")

    arr = np.array(rows)
    nodes = pd.DataFrame(arr, columns=_SWC_COLUMNS)
    nodes["id"] = nodes["id"].astype(int)
    nodes["type"] = nodes["type"].astype(int)
    nodes["parent_id"] = nodes["parent_id"].astype(int)

    # Build edges: (parent, child) for non-root nodes
    mask = nodes["parent_id"] != -1
    edges = nodes.loc[mask, ["parent_id", "id"]].values.astype(int)

    return {"nodes": nodes, "edges": edges}


# ============================================================================
# Public API
# ============================================================================


def find_tracing_dir(
    morph_dir: Path,
    date_confocal: str,
    date_slice: str,
    slice_id: str,
    hemisphere: str,
    cell_slice_id: int | str,
    both_hemispheres: bool = False,
) -> Path:
    """Folder with the SWC files of one cell.

    The layout is ``<date_confocal>/<date_slice>_<slice_id>/Tracing/Cell<N>``. A
    slice with cells in both hemispheres has one more level,
    ``<date_slice>_<slice_id>_<hemisphere>``, above ``Tracing``; some slices with
    cells on one side have it too, so it is also used when the shorter path does
    not exist (as in ``procPC.m``).

    Parameters
    ----------
    morph_dir : Path
        Root of the confocal data.
    date_confocal, date_slice : str
        Dates as in ``animals.csv`` (YYMMDD).
    slice_id : str
        Slice, e.g. ``"S1"``.
    hemisphere : str
        ``"L"`` or ``"R"``.
    cell_slice_id : int or str
        Number of the cell within the slice (and hemisphere).
    both_hemispheres : bool
        Whether the slice has cells in both hemispheres.

    Returns
    -------
    Path
        The folder. It may not exist.
    """
    slice_folder = f"{date_slice}_{slice_id}"
    base = Path(morph_dir) / str(date_confocal) / slice_folder
    cell = Path("Tracing") / f"Cell{cell_slice_id}"
    if both_hemispheres or not (base / cell).is_dir():
        return base / f"{slice_folder}_{hemisphere}" / cell
    return base / cell


def load_morphology(tracing_path: Path) -> dict[str, dict[str, Any]]:
    """Load SWC files from a tracing directory.

    Looks for files named ``Soma.swc``, ``Apical*.swc``, ``Basal*.swc``,
    ``Surface.swc``, and ``Axon.swc`` (case-insensitive).

    Parameters
    ----------
    tracing_path : Path
        Directory containing SWC files.

    Returns
    -------
    dict
        Keyed by type (``'soma'``, ``'apical'``, ``'basal'``, ``'surface'``,
        ``'axon'``).  Each value is a dict with ``'nodes'``
        (:class:`~pandas.DataFrame`) and ``'edges'`` (ndarray).
        ``'basal'`` holds every Basal*.swc file in name order, each as a
        separate tree with its own root.  Keys for types that have no file are
        omitted.
    """
    tracing_path = Path(tracing_path)
    swc_files = sorted(p for p in tracing_path.iterdir() if p.suffix.lower() == ".swc")

    result: dict[str, dict[str, Any]] = {}
    basal_parts: list[dict[str, Any]] = []

    for fp in swc_files:
        name_lower = fp.stem.lower()
        data = _load_swc(fp)
        if "soma" in name_lower:
            result["soma"] = data
        elif "apical" in name_lower:
            result["apical"] = data
        elif "basal" in name_lower:
            basal_parts.append(data)
        elif "surface" in name_lower:
            result["surface"] = data
        elif "axon" in name_lower:
            result["axon"] = data

    if basal_parts:
        result["basal"] = _collect_trees(basal_parts)

    return result


def _collect_trees(trees: list[dict[str, Any]]) -> dict[str, Any]:
    """Put several SWC trees into one table without connecting them.

    Node ids are shifted so that they stay unique; every tree keeps its root
    (``parent_id == -1``).
    """
    nodes, edges = [], []
    offset = 0
    for tree in trees:
        shifted = tree["nodes"].copy()
        shifted["id"] += offset
        shifted.loc[shifted["parent_id"] != -1, "parent_id"] += offset
        nodes.append(shifted)
        edges.append(np.asarray(tree["edges"], dtype=int).reshape(-1, 2) + offset)
        offset = int(shifted["id"].max()) + 1
    return {"nodes": pd.concat(nodes, ignore_index=True), "edges": np.vstack(edges)}


# ---------------------------------------------------------------------------
# Soma subtraction
# ---------------------------------------------------------------------------


def soma_subtract(
    neurons: dict[str, dict[str, Any]],
    soma_center: np.ndarray | None = None,
) -> dict[str, dict[str, Any]]:
    """Subtract soma centroid from all trees and flip Y axis.

    Implements ``morphology_readout.m`` lines 82-111:
    ``X = X - soma_mx; Y = (Y - soma_my) * -1; Z = Z - soma_mz``

    Parameters
    ----------
    neurons : dict
        As returned by :func:`load_morphology`.
    soma_center : ndarray, optional
        ``(3,)`` array ``[x, y, z]``.  If *None*, computed from the mean of
        the ``'soma'`` nodes.

    Returns
    -------
    dict
        New dict with centred coordinates (original is not mutated).
    """
    if soma_center is None:
        if "soma" not in neurons:
            raise ValueError("No soma data available and no soma_center provided.")
        soma_nodes = neurons["soma"]["nodes"]
        soma_center = np.array(
            [soma_nodes["x"].mean(), soma_nodes["y"].mean(), soma_nodes["z"].mean()]
        )

    result: dict[str, dict[str, Any]] = {}
    for key, tree in neurons.items():
        new_nodes = tree["nodes"].copy()
        new_nodes["x"] = new_nodes["x"] - soma_center[0]
        new_nodes["y"] = (new_nodes["y"] - soma_center[1]) * -1
        new_nodes["z"] = new_nodes["z"] - soma_center[2]
        result[key] = {"nodes": new_nodes, "edges": tree["edges"].copy()}

    return result


# ---------------------------------------------------------------------------
# Rotate to surface
# ---------------------------------------------------------------------------


def rotate_to_surface(
    neurons: dict[str, dict[str, Any]],
    surface_pts: np.ndarray,
    n_close_pts: int = 500,
) -> tuple[dict[str, dict[str, Any]], float]:
    """Rotate all trees so the pial surface is horizontal.

    Implements ``morphology_readout.m`` lines 117-153 and ``rotate_tree.m``.

    Parameters
    ----------
    neurons : dict
        Soma-subtracted neuron dict.
    surface_pts : ndarray
        ``(N, 2)`` array of surface X, Y coordinates (already soma-subtracted
        and Y-flipped).
    n_close_pts : int
        Number of surface points on each side of the closest-to-soma point to
        use for the linear fit (default 500, matching MATLAB).

    Returns
    -------
    tuple[dict, float]
        ``(rotated_neurons, angle_deg)``
    """
    soma_pt = np.array([[0.0, 0.0]])
    # Find closest surface point to soma
    dists = np.linalg.norm(surface_pts - soma_pt, axis=1)
    k = int(np.argmin(dists))

    # Select nearby surface points
    start = max(0, k - n_close_pts)
    end = min(len(surface_pts), k + n_close_pts + 1)
    close_pts = surface_pts[start:end]

    # Fit line: Y = slope * X + intercept
    slope = np.polyfit(close_pts[:, 0], close_pts[:, 1], 1)[0]

    # Compute rotation angle
    angle_rad = np.arctan(-slope)
    closest_pt = surface_pts[k]
    if closest_pt[1] < 0:
        # Surface is below soma — rotate the other way
        angle_rad = np.pi + angle_rad

    angle_deg = float(np.degrees(angle_rad))

    # Apply rotation to all trees
    y_offset = 0.0  # MATLAB uses surfFitOffset = 0
    rotated = _rotate_all(neurons, angle_rad, y_offset)

    return rotated, angle_deg


def _rotate_tree_2d(nodes: pd.DataFrame, angle_rad: float, y_offset: float) -> pd.DataFrame:
    """Apply 2D rotation to X, Y columns of a node DataFrame.

    Implements ``rotate_tree.m``:
    ``pts2d = [X, Y - offset]'; rotated = R * pts2d; X = rotated[0]; Y = rotated[1] + offset``
    """
    new_nodes = nodes.copy()
    x = new_nodes["x"].values
    y = new_nodes["y"].values - y_offset
    cos_a = np.cos(angle_rad)
    sin_a = np.sin(angle_rad)
    new_nodes["x"] = cos_a * x - sin_a * y
    new_nodes["y"] = sin_a * x + cos_a * y + y_offset
    return new_nodes


def _rotate_all(
    neurons: dict[str, dict[str, Any]], angle_rad: float, y_offset: float
) -> dict[str, dict[str, Any]]:
    """Rotate all trees by *angle_rad*."""
    result: dict[str, dict[str, Any]] = {}
    for key, tree in neurons.items():
        new_nodes = _rotate_tree_2d(tree["nodes"], angle_rad, y_offset)
        result[key] = {"nodes": new_nodes, "edges": tree["edges"].copy()}
    return result


# ---------------------------------------------------------------------------
# Tree statistics
# ---------------------------------------------------------------------------


def _build_adjacency(nodes: pd.DataFrame, edges: np.ndarray) -> dict[int, list[int]]:
    """Build parent -> [children] adjacency dict from edges."""
    children: dict[int, list[int]] = {int(nid): [] for nid in nodes["id"]}
    for parent_id, child_id in edges:
        children.setdefault(int(parent_id), []).append(int(child_id))
    return children


def _find_roots(nodes: pd.DataFrame) -> list[int]:
    """Ids of the root nodes: no parent, or a parent that is not in the table."""
    has_parent = nodes["parent_id"].isin(nodes["id"])
    return [int(i) for i in nodes.loc[~has_parent, "id"]]


def _segment_lengths(nodes: pd.DataFrame, edges: np.ndarray) -> np.ndarray:
    """Euclidean length of each edge (segment) in the tree."""
    if len(edges) == 0:
        return np.array([])
    id_to_idx = {int(nid): i for i, nid in enumerate(nodes["id"])}
    xyz = nodes[["x", "y", "z"]].values
    lengths = np.empty(len(edges))
    for i, (pid, cid) in enumerate(edges):
        p_idx = id_to_idx[int(pid)]
        c_idx = id_to_idx[int(cid)]
        lengths[i] = np.linalg.norm(xyz[p_idx] - xyz[c_idx])
    return lengths


def _path_and_straight_distance(
    nodes: pd.DataFrame, edges: np.ndarray
) -> tuple[dict[int, float], dict[int, float]]:
    """Path length and straight-line distance from every node to its own root."""
    children = _build_adjacency(nodes, edges)
    xyz = dict(zip(nodes["id"].astype(int), nodes[["x", "y", "z"]].to_numpy(float), strict=True))
    path: dict[int, float] = {}
    straight: dict[int, float] = {}
    for root in _find_roots(nodes):
        path[root] = straight[root] = 0.0
        queue = deque([root])
        while queue:
            nid = queue.popleft()
            for cid in children.get(nid, []):
                path[cid] = path[nid] + float(np.linalg.norm(xyz[cid] - xyz[nid]))
                straight[cid] = float(np.linalg.norm(xyz[cid] - xyz[root]))
                queue.append(cid)
    return path, straight


def _branch_order_per_node(nodes: pd.DataFrame, edges: np.ndarray) -> dict[int, int]:
    """Branch order of each node: the number of branch points between it and its root."""
    children = _build_adjacency(nodes, edges)
    order: dict[int, int] = {}
    for root in _find_roots(nodes):
        order[root] = 0
        queue = deque([root])
        while queue:
            nid = queue.popleft()
            below = children.get(nid, [])
            for cid in below:
                order[cid] = order[nid] + (1 if len(below) > 1 else 0)
                queue.append(cid)
    return order


def _dissect_into_branches(nodes: pd.DataFrame, edges: np.ndarray) -> list[list[int]]:
    """Dissect tree into branches (sequences of nodes between branch/terminal points).

    Returns a list of branches, each being a list of node ids from start to end.
    """
    children = _build_adjacency(nodes, edges)

    # Branch points have >1 child, terminal nodes have 0 children
    bp_set = {nid for nid, ch in children.items() if len(ch) > 1}
    terminal_set = {nid for nid, ch in children.items() if len(ch) == 0}
    cut_set = bp_set | terminal_set

    branches: list[list[int]] = []

    # BFS to find branches
    queue: deque[tuple[int, list[int]]] = deque((r, [r]) for r in _find_roots(nodes))
    while queue:
        nid, current_branch = queue.popleft()
        for cid in children.get(nid, []):
            if cid in cut_set:
                # End this branch
                branches.append(current_branch + [cid])
                # If it's a branch point, start new branches from it
                if cid in bp_set:
                    queue.append((cid, [cid]))
            else:
                # Continue the branch
                queue.append((cid, current_branch + [cid]))

    return branches


def compute_tree_stats(nodes: pd.DataFrame, edges: np.ndarray) -> dict[str, float]:
    """Compute morphological statistics for one tree or several separate trees.

    With several trees (the basal dendrites), path lengths, straight distances
    and branch orders are measured from the root of each tree and pooled.

    - ``total_length`` — sum of all segment lengths (um)
    - ``max_path_length`` — longest path from root (um)
    - ``n_branch_points`` — number of nodes with > 1 child
    - ``max_branch_order`` — highest branch order, i.e. number of branch points
      between a node and its root
    - ``mean_branch_length`` — mean length of dissected branches (um)
    - ``mean_path_length`` — mean path-length-from-root across all nodes (um);
      depends on how densely the tracing placed nodes
    - ``mean_branch_order`` — mean branch order at topological points
    - ``mean_eucl_path_ratio`` — mean ratio of straight-line distance to path length
      at branch and terminal points; 1 is a straight dendrite, lower is more winding
    - ``width`` — max X - min X
    - ``height`` — max Y - min Y
    - ``depth`` — max Z - min Z
    - ``width_height_ratio`` — width / height (NaN if height == 0)
    - ``width_depth_ratio`` — width / depth (NaN if depth == 0)

    Parameters
    ----------
    nodes : DataFrame
        Node table with ``id, x, y, z, radius, parent_id`` columns.
    edges : ndarray
        ``(E, 2)`` array of ``(parent_id, child_id)`` pairs.

    Returns
    -------
    dict
        Metric name -> value.
    """
    seg_lens = _segment_lengths(nodes, edges)
    total_length = float(seg_lens.sum()) if len(seg_lens) > 0 else 0.0

    path_lens, straight = _path_and_straight_distance(nodes, edges)
    plen_values = np.array(list(path_lens.values()))
    max_path_length = float(plen_values.max()) if len(plen_values) > 0 else 0.0
    mean_path_length = float(plen_values.mean()) if len(plen_values) > 0 else 0.0

    children = _build_adjacency(nodes, edges)
    bp_set = {nid for nid, ch in children.items() if len(ch) > 1}
    n_branch_points = len(bp_set)

    bo = _branch_order_per_node(nodes, edges)
    bo_values = np.array(list(bo.values()))
    max_branch_order = int(bo_values.max()) if len(bo_values) > 0 else 0

    # Topological points: branch + terminal
    terminal_set = {nid for nid, ch in children.items() if len(ch) == 0}
    topo_set = bp_set | terminal_set
    if topo_set:
        topo_bo = np.array([bo[nid] for nid in topo_set if nid in bo])
        mean_branch_order = float(topo_bo.mean()) if len(topo_bo) > 0 else 0.0
    else:
        mean_branch_order = 0.0

    # Straight-line distance over path length at topological points
    ratios = [straight[n] / path_lens[n] for n in topo_set if path_lens.get(n, 0.0) > 0]
    mean_eucl_path_ratio = float(np.mean(ratios)) if ratios else float("nan")

    # Branch lengths via dissection
    id_to_idx = {int(nid): i for i, nid in enumerate(nodes["id"])}
    xyz = nodes[["x", "y", "z"]].values
    branches = _dissect_into_branches(nodes, edges)
    branch_lengths = []
    for branch in branches:
        if len(branch) < 2:
            continue
        blen = 0.0
        for i in range(len(branch) - 1):
            p_idx = id_to_idx.get(branch[i])
            c_idx = id_to_idx.get(branch[i + 1])
            if p_idx is not None and c_idx is not None:
                blen += float(np.linalg.norm(xyz[p_idx] - xyz[c_idx]))
        if blen > 0.2:  # Match MATLAB threshold
            branch_lengths.append(blen)
    mean_branch_length = float(np.mean(branch_lengths)) if branch_lengths else 0.0

    # Spatial extents
    x_vals = nodes["x"].values
    y_vals = nodes["y"].values
    z_vals = nodes["z"].values
    width = float(x_vals.max() - x_vals.min()) if len(x_vals) > 0 else 0.0
    height = float(y_vals.max() - y_vals.min()) if len(y_vals) > 0 else 0.0
    depth = float(z_vals.max() - z_vals.min()) if len(z_vals) > 0 else 0.0

    width_height_ratio = width / height if height > 0 else float("nan")
    width_depth_ratio = width / depth if depth > 0 else float("nan")

    return {
        "total_length": total_length,
        "max_path_length": max_path_length,
        "n_branch_points": n_branch_points,
        "max_branch_order": max_branch_order,
        "mean_branch_length": mean_branch_length,
        "mean_path_length": mean_path_length,
        "mean_branch_order": mean_branch_order,
        "mean_eucl_path_ratio": mean_eucl_path_ratio,
        "width": width,
        "height": height,
        "depth": depth,
        "width_height_ratio": width_height_ratio,
        "width_depth_ratio": width_depth_ratio,
    }


# ---------------------------------------------------------------------------
# Sholl analysis
# ---------------------------------------------------------------------------


def compute_sholl(
    nodes: pd.DataFrame,
    soma_center: np.ndarray,
    radii: np.ndarray,
    edges: np.ndarray | None = None,
) -> np.ndarray:
    """Compute Sholl intersection profile.

    For each radius in *radii*, count the number of tree segments that cross
    the sphere of that radius centred on *soma_center*.

    A segment between two nodes crosses a sphere of radius *r* if one node is
    inside and the other is outside (or on) the sphere.

    Parameters
    ----------
    nodes : DataFrame
        Node table with ``x, y, z`` columns.
    soma_center : ndarray
        ``(3,)`` centre point for Sholl shells.
    radii : ndarray
        Sorted array of shell radii.
    edges : ndarray, optional
        ``(E, 2)`` edge array.  If *None*, edges are inferred from
        ``parent_id`` column.

    Returns
    -------
    ndarray
        Integer array of length ``len(radii)`` with intersection counts.

    References
    ----------
    Sholl 1953. "Dendritic organization in the neurons of the visual and motor
    cortices of the cat." J Anat 87(4):387-406.
    """
    xyz = nodes[["x", "y", "z"]].values
    dists = np.linalg.norm(xyz - soma_center, axis=1)

    if edges is None:
        id_to_idx = {int(nid): i for i, nid in enumerate(nodes["id"])}
        edge_list = []
        for _, row in nodes.iterrows():
            pid = int(row["parent_id"])
            if pid != -1 and pid in id_to_idx:
                edge_list.append((id_to_idx[pid], id_to_idx[int(row["id"])]))
        edge_indices = np.array(edge_list, dtype=int) if edge_list else np.empty((0, 2), dtype=int)
    else:
        id_to_idx = {int(nid): i for i, nid in enumerate(nodes["id"])}
        edge_indices = (
            np.array(
                [
                    [id_to_idx[int(e[0])], id_to_idx[int(e[1])]]
                    for e in edges
                    if int(e[0]) in id_to_idx and int(e[1]) in id_to_idx
                ],
                dtype=int,
            )
            if len(edges) > 0
            else np.empty((0, 2), dtype=int)
        )

    counts = np.zeros(len(radii), dtype=int)
    if len(edge_indices) == 0:
        return counts

    d_parent = dists[edge_indices[:, 0]]
    d_child = dists[edge_indices[:, 1]]

    for i, r in enumerate(radii):
        # Crossing: one side <= r, other side > r
        crosses = (d_parent <= r) != (d_child <= r)
        counts[i] = int(crosses.sum())

    return counts


# ---------------------------------------------------------------------------
# Surface distance
# ---------------------------------------------------------------------------


def compute_surface_distance(
    surface_pts: np.ndarray, dendrite_pts: np.ndarray
) -> dict[str, float]:
    """Compute min and max distance from dendrite points to the surface.

    Implements ``getSurfDist.m``: for each dendrite point find the nearest
    surface point, then report the minimum (most superficial) and maximum
    (deepest) of those nearest-surface distances.

    Parameters
    ----------
    surface_pts : ndarray
        ``(N, D)`` array of surface coordinates (typically 2D: X, Y).
    dendrite_pts : ndarray
        ``(M, D)`` array of dendrite coordinates.

    Returns
    -------
    dict
        ``dist_superficial`` — minimum nearest-surface distance (closest
        dendrite to surface).
        ``dist_deep`` — maximum nearest-surface distance (furthest dendrite
        from its closest surface point).
    """
    tree = cKDTree(surface_pts)
    dists, _ = tree.query(dendrite_pts)
    return {
        "dist_superficial": float(np.min(dists)),
        "dist_deep": float(np.max(dists)),
    }
