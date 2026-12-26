"""Orchestrator for the patching electrophysiology and morphology pipeline.

Loads metadata, loops over cells, processes each one (ephys + morphology),
assembles per-cell metrics, and saves the output table.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from hm2p.patching.config import PatchConfig
from hm2p.patching.metrics import (
    build_cell_metrics,
    build_metrics_table,
    compute_derived_metrics,
)
from hm2p.patching.morphology import (
    compute_sholl,
    compute_surface_distance,
    compute_tree_stats,
    find_tracing_dir,
    load_morphology,
    rotate_to_surface,
    soma_subtract,
)
from hm2p.patching.protocols import process_all_protocols

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Metadata loading
# ---------------------------------------------------------------------------


def load_metadata(config: PatchConfig) -> pd.DataFrame:
    """Load and merge animals.csv and cells.csv from *config.metadata_dir*.

    Parameters
    ----------
    config : PatchConfig
        Pipeline configuration with ``metadata_dir`` pointing to the
        directory containing ``animals.csv`` and ``cells.csv``.

    Returns
    -------
    pd.DataFrame
        Merged DataFrame on ``animal_id``, with ``both_hemispheres`` true for
        cells of slices that have cells on both sides.

    Raises
    ------
    FileNotFoundError
        If either CSV file is missing.
    """
    animals_path = config.metadata_dir / "animals.csv"
    cells_path = config.metadata_dir / "cells.csv"

    if not animals_path.exists():
        raise FileNotFoundError(f"animals.csv not found: {animals_path}")
    if not cells_path.exists():
        raise FileNotFoundError(f"cells.csv not found: {cells_path}")

    # cells.csv holds degree signs in Latin-1; dates name folders, so keep them as text.
    animals = pd.read_csv(animals_path, dtype=str, encoding="latin-1")
    cells = pd.read_csv(cells_path, encoding="latin-1")
    cells["animal_id"] = cells["animal_id"].astype(str)

    merged = cells.merge(animals, on="animal_id", how="left")
    if {"slice_id", "hemisphere"} <= set(merged.columns):
        sides = merged.groupby(["animal_id", "slice_id"])["hemisphere"].transform("nunique")
        merged["both_hemispheres"] = sides > 1
    logger.info(
        "Loaded metadata: %d cells, %d animals -> %d rows",
        len(cells),
        len(animals),
        len(merged),
    )
    return merged


# ---------------------------------------------------------------------------
# Per-cell processing
# ---------------------------------------------------------------------------


def _build_ephys_data(protocol_results: dict) -> dict[str, Any]:
    """Convert protocol result dataclasses into the dict expected by build_cell_metrics."""
    ephys: dict[str, Any] = {}

    # Passive properties
    passive: dict[str, Any] = {}
    # Resting potential from the first recording that has a clean baseline.
    for name in ("iv", "rheobase", "passive"):
        if name in protocol_results:
            passive["RMP"] = protocol_results[name].rmp
            break
    if "passive" in protocol_results:
        passive["rin"] = protocol_results["passive"].rin
        passive["tau"] = protocol_results["passive"].tau
    if "sag" in protocol_results:
        ratio = protocol_results["sag"].sag_ratio
        passive["sag"] = float(np.nanmean(ratio)) if np.isfinite(ratio).any() else np.nan
    ephys["passive"] = passive

    # Rheobase
    if "rheobase" in protocol_results:
        ephys["rheobase"] = protocol_results["rheobase"].rheo_current
    else:
        ephys["rheobase"] = np.nan

    # Max spike rate from IV
    if "iv" in protocol_results:
        iv = protocol_results["iv"]
        ephys["max_spike_rate"] = float(np.max(iv.spike_counts))
    else:
        ephys["max_spike_rate"] = np.nan

    return ephys


def _extract_active_features(protocol_results: dict) -> dict[str, float] | None:
    """Shape of the first spike of the rheobase step, or None without a rheobase."""
    if "rheobase" not in protocol_results:
        return None
    spike = protocol_results["rheobase"].first_spike
    return {
        "threshold": spike.threshold,
        "minVm": spike.trough,
        "peakVm": spike.peak,
        "maxVmSlope": spike.upstroke,
        "minVmSlope": spike.downstroke,
        "amplitude": spike.amplitude,
        "maxAHP": spike.ahp,
        "halfWidth": spike.half_width,
    }


def _build_morph_data(
    tracing_path: Path,
) -> dict[str, Any] | None:
    """Load morphology from *tracing_path* and compute all metrics.

    Returns
    -------
    dict or None
        Dict with keys expected by ``build_cell_metrics`` for morphology,
        or *None* if the directory doesn't exist or contains no valid data.
    """
    if not tracing_path.is_dir():
        logger.warning("Tracing directory not found: %s", tracing_path)
        return None

    neurons = load_morphology(tracing_path)
    if "soma" not in neurons:
        logger.warning("No soma SWC in %s — skipping morphology", tracing_path)
        return None

    # Soma subtraction
    neurons = soma_subtract(neurons)
    soma_center = np.array([0.0, 0.0, 0.0])  # after subtraction

    # Rotate to surface if surface data available
    if "surface" in neurons:
        surface_xy = neurons["surface"]["nodes"][["x", "y"]].values
        if len(surface_xy) > 2:
            neurons, _ = rotate_to_surface(neurons, surface_xy)

    result: dict[str, Any] = {}

    surface_xy = neurons["surface"]["nodes"][["x", "y"]].values if "surface" in neurons else None
    if surface_xy is not None:
        soma_dist = compute_surface_distance(surface_xy, soma_center[np.newaxis, :2])
        result["depth_pial"] = soma_dist["dist_superficial"]

    for part in ("apical", "basal"):
        if part not in neurons:
            result[f"{part}_stats"] = {}
            result[f"{part}_sholl"] = {}
            result[f"{part}_surface_dist"] = {}
            continue
        nodes, edges = neurons[part]["nodes"], neurons[part]["edges"]
        xyz = nodes[["x", "y", "z"]].to_numpy(dtype=float)
        result[f"{part}_stats"] = compute_tree_stats(nodes, edges)
        reach = float(np.linalg.norm(xyz - soma_center, axis=1).max())
        radii = np.arange(1.0, np.ceil(reach) + 1.0)
        crossings = compute_sholl(nodes, soma_center, radii, edges)
        peak = int(np.argmax(crossings))
        result[f"{part}_sholl"] = {
            "peak_crossings": int(crossings[peak]),
            "peak_distance": float(radii[peak]),
        }
        result[f"{part}_surface_dist"] = (
            compute_surface_distance(surface_xy, xyz[:, :2]) if surface_xy is not None else {}
        )

    # Count basal trees from original files
    result["n_basal_trees"] = sum(
        p.suffix.lower() == ".swc" and "basal" in p.stem.lower() for p in tracing_path.iterdir()
    )

    return result


def _build_cell_info(cell_row: pd.Series) -> dict[str, Any]:
    """Extract metadata fields from a cell row for build_cell_metrics."""
    info: dict[str, Any] = {}
    meta_keys = [
        "cell_index",
        "animal_id",
        "slice_id",
        "cell_slice_id",
        "hemisphere",
        "cell_type",
        "depth_slice",
        "depth_pial",
        "area",
        "layer",
    ]
    for key in meta_keys:
        val = cell_row.get(key, np.nan)
        # Convert pandas NA / NaN-like to np.nan
        if pd.isna(val):
            val = np.nan
        info[key] = val
    return info


def cell_folders(cell_row: pd.Series, config: PatchConfig) -> tuple[Path | None, Path | None]:
    """Recording folder and tracing folder of one cell.

    None where the metadata say that the cell has no recording or no usable
    morphology. The folders may not exist.
    """
    ephys_id = cell_row.get("ephys_id")
    ephys = None
    if not pd.isna(ephys_id) and str(ephys_id).strip():
        ephys = config.ephys_dir / str(cell_row["date_slice"]) / str(ephys_id).strip()
    morph = None
    if cell_row.get("good_morph") in (True, 1):
        morph = find_tracing_dir(
            config.morph_dir,
            date_confocal=cell_row["date_confocal"],
            date_slice=cell_row["date_slice"],
            slice_id=cell_row["slice_id"],
            hemisphere=cell_row["hemisphere"],
            cell_slice_id=cell_row["cell_slice_id"],
            both_hemispheres=bool(cell_row.get("both_hemispheres", False)),
        )
    return ephys, morph


def process_cell(cell_row: pd.Series, config: PatchConfig) -> dict | None:
    """Process a single cell: extract ephys and/or morphology, build metrics.

    Parameters
    ----------
    cell_row : pd.Series
        A row from the merged metadata DataFrame.
    config : PatchConfig
        Pipeline configuration.

    Returns
    -------
    dict or None
        Flat metrics dict for this cell (as returned by
        :func:`~hm2p.patching.metrics.build_cell_metrics`), or *None*
        if the cell has no processable data.
    """
    cell_id = cell_row.get("cell_index", "unknown")
    logger.info("Processing cell %s", cell_id)

    ephys_dir, tracing_dir = cell_folders(cell_row, config)
    if ephys_dir is None and tracing_dir is None:
        logger.info("Cell %s has no ephys or morphology data — skipping", cell_id)
        return None

    ephys_data: dict[str, Any] | None = None
    morph_data: dict[str, Any] | None = None

    # --- Electrophysiology ---
    if ephys_dir is not None:
        try:
            protocol_results = process_all_protocols(ephys_dir)

            if protocol_results:
                ephys_data = _build_ephys_data(protocol_results)

                # Extract active (spike) features
                try:
                    active_features = _extract_active_features(protocol_results)
                    if active_features is not None:
                        ephys_data["active"] = active_features
                except Exception:
                    logger.exception("Failed to extract spike features for cell %s", cell_id)
            else:
                logger.warning("No protocols extracted for cell %s", cell_id)
        except Exception:
            logger.exception("Failed to process ephys for cell %s", cell_id)

    # --- Morphology ---
    if tracing_dir is not None:
        try:
            morph_data = _build_morph_data(tracing_dir)
        except Exception:
            logger.exception("Failed to process morphology for cell %s", cell_id)

    if ephys_data is None and morph_data is None:
        logger.info("Cell %s: no data could be extracted", cell_id)
        return None

    cell_info = _build_cell_info(cell_row)
    return build_cell_metrics(ephys_data, morph_data, cell_info)


# ---------------------------------------------------------------------------
# Full pipeline
# ---------------------------------------------------------------------------


def run_pipeline(
    config: PatchConfig, metadata: pd.DataFrame | None = None, save: bool = True
) -> pd.DataFrame:
    """Run the full patching pipeline: metadata -> process cells -> metrics table.

    Parameters
    ----------
    config : PatchConfig
        Pipeline configuration.
    metadata : pd.DataFrame, optional
        Cells to process, as returned by :func:`load_metadata` (default: all).
    save : bool
        Write the table to ``<analysis_dir>/metrics.csv``.

    Returns
    -------
    pd.DataFrame
        Metrics table with one row per cell.
    """
    if metadata is None:
        metadata = load_metadata(config)
    logger.info("Processing %d cells...", len(metadata))

    cell_metrics: list[dict[str, Any]] = []
    for idx, row in metadata.iterrows():
        try:
            result = process_cell(row, config)
            if result is not None:
                cell_metrics.append(result)
        except Exception:
            logger.exception("Unexpected error processing cell at index %s", idx)

    logger.info("Processed %d / %d cells successfully", len(cell_metrics), len(metadata))

    df = build_metrics_table(cell_metrics)
    df = compute_derived_metrics(df)

    if save:
        config.analysis_dir.mkdir(parents=True, exist_ok=True)
        output_path = config.analysis_dir / "metrics.csv"
        df.to_csv(output_path, index=False)
        logger.info("Saved metrics table to %s (%d rows)", output_path, len(df))

    return df


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------


def run_statistics(metrics_df: pd.DataFrame, config: PatchConfig) -> None:
    """Compute and save summary statistics and group comparisons.

    Writes ``summary_stats.csv`` and ``mannwhitney.csv``. The Mann-Whitney tests
    treat cells as independent and are descriptive.

    Parameters
    ----------
    metrics_df : pd.DataFrame
        Metrics table as returned by :func:`run_pipeline`.
    config : PatchConfig
        Pipeline configuration.
    """
    from hm2p.patching import statistics as stats_mod

    config.analysis_dir.mkdir(parents=True, exist_ok=True)

    # Auto-detect numeric metric columns (exclude metadata columns)
    meta_cols = {
        "cell_index",
        "animal_id",
        "slice_id",
        "cell_slice_id",
        "hemisphere",
        "cell_type",
        "area",
        "layer",
        "ephys_id",
        "has_morph",
        "good_morph",
    }
    metric_cols = [
        c
        for c in metrics_df.columns
        if c not in meta_cols and metrics_df[c].dtype.kind in ("f", "i")
    ]

    summary = stats_mod.compute_summary_stats(metrics_df, metric_cols)
    summary_path = config.analysis_dir / "summary_stats.csv"
    summary.to_csv(summary_path, index=False)
    logger.info("Saved summary stats to %s", summary_path)

    mw = stats_mod.mann_whitney_comparison(metrics_df, metric_cols)
    mw_path = config.analysis_dir / "mannwhitney.csv"
    mw.to_csv(mw_path, index=False)
    logger.info("Saved Mann-Whitney results to %s", mw_path)


# ---------------------------------------------------------------------------
# PCA
# ---------------------------------------------------------------------------


def run_pca_analysis(metrics_df: pd.DataFrame, config: PatchConfig) -> None:
    """Run PCA on the ephys, morphology and combined metrics and save the results.

    For each subset, writes ``pca_<subset>.csv`` (cell index, cell type, animal
    and one column per component), ``pca_<subset>_loadings.csv`` and
    ``pca_<subset>_variance.csv``. Cells with a missing metric are left out, and
    so are the columns in :data:`hm2p.patching.pca.DEFAULT_EXCLUDE`.

    Parameters
    ----------
    metrics_df : pd.DataFrame
        Metrics table as returned by :func:`run_pipeline`.
    config : PatchConfig
        Pipeline configuration.
    """
    from hm2p.patching import pca as pca_mod

    pca_dir = config.analysis_dir / "pca"
    pca_dir.mkdir(parents=True, exist_ok=True)

    named = pca_mod.get_metric_subsets()
    subsets = {
        name: [c for c in pca_mod.filter_exclude_cols(named[key]) if c in metrics_df.columns]
        for name, key in (("ephys", "all_ephys"), ("morph", "all_morph"), ("all", "combined"))
    }

    for subset_name, cols in subsets.items():
        if not cols:
            logger.info("No %s columns for PCA — skipping", subset_name)
            continue
        try:
            result = pca_mod.run_pca(metrics_df, metric_cols=cols)
            output_path = pca_dir / f"pca_{subset_name}.csv"
            components = [f"PC{i + 1}" for i in range(result.n_components)]
            id_cols = [c for c in ("cell_index", "cell_type", "animal_id") if c in metrics_df]
            scores = pd.DataFrame(result.scores, columns=components, index=result.row_index)
            metrics_df.loc[result.row_index, id_cols].join(scores).to_csv(output_path, index=False)
            pd.DataFrame(
                result.loadings.T, columns=components, index=pd.Index(cols, name="metric")
            ).to_csv(pca_dir / f"pca_{subset_name}_loadings.csv")
            pd.DataFrame(
                {"component": components, "explained_variance": result.explained_variance}
            ).to_csv(pca_dir / f"pca_{subset_name}_variance.csv", index=False)
            logger.info("Saved PCA (%s) to %s", subset_name, output_path)
        except ValueError as exc:  # no cell has every metric of the subset
            logger.warning("No PCA for subset '%s': %s", subset_name, exc)
