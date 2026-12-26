"""PCA analysis for the patching pipeline.

Provides dimensionality reduction on electrophysiology and morphology
metrics, with predefined metric subsets for common analyses.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from hm2p.patching.metrics import (
    ACTIVE_EPHYS_COLS,
    APICAL_MORPH_COLS,
    BASAL_MORPH_COLS,
    PASSIVE_EPHYS_COLS,
)


@dataclass
class PCAResult:
    """Result of a PCA analysis.

    Attributes
    ----------
    scores : np.ndarray
        Projected data, shape (n_samples, n_components).
    loadings : np.ndarray
        Principal component loadings, shape (n_components, n_features).
    explained_variance : np.ndarray
        Fraction of variance explained per component, shape (n_components,).
    feature_names : list[str]
        Names of the features used.
    n_samples : int
        Number of samples after dropping NaN rows.
    n_components : int
        Number of components retained.
    row_index : np.ndarray
        Index labels of the rows used, in the order of ``scores``.
    """

    scores: np.ndarray  # (n_samples, n_components)
    loadings: np.ndarray  # (n_components, n_features)
    explained_variance: np.ndarray  # (n_components,) fraction
    feature_names: list[str]
    n_samples: int
    n_components: int
    row_index: np.ndarray


def run_pca(
    df: pd.DataFrame,
    metric_cols: list[str],
    n_components: int = 5,
) -> PCAResult:
    """Run PCA on selected metric columns of a DataFrame.

    Parameters
    ----------
    df : pd.DataFrame
        Input data. Rows with any NaN in ``metric_cols`` are dropped.
    metric_cols : list[str]
        Column names to include in the PCA.
    n_components : int, optional
        Maximum number of principal components to retain. Clamped to
        ``min(n_components, n_samples, n_features)``.

    Returns
    -------
    PCAResult
        Dataclass with scores, loadings, explained variance, and metadata.

    Raises
    ------
    ValueError
        If no rows remain after dropping NaNs or if ``metric_cols`` is empty.
    """
    if not metric_cols:
        raise ValueError("metric_cols must not be empty")

    sub = df[metric_cols].dropna()
    n_samples, n_features = sub.shape

    if n_samples == 0:
        raise ValueError("No rows remain after dropping NaN values")

    n_components = min(n_components, n_samples, n_features)

    scaler = StandardScaler()
    scaled = scaler.fit_transform(sub.values)

    pca = PCA(n_components=n_components)
    scores = pca.fit_transform(scaled)

    return PCAResult(
        scores=scores,
        loadings=pca.components_,
        explained_variance=pca.explained_variance_ratio_,
        feature_names=list(metric_cols),
        n_samples=n_samples,
        n_components=n_components,
        row_index=sub.index.to_numpy(),
    )


#: Morphology columns that depend on how much of the cell was in the imaged slab.
#: The 2022 analysis left out all of these but the number of basal dendrites,
#: which follows the imaged z range as well (docs/patching-review/morphology.html).
DEFAULT_EXCLUDE = (
    *(
        f"morph_{part}_{name}"
        for part in ("api", "bas")
        for name in ("depth", "wd", "len", "bpoints", "shlpeakcr")
    ),
    "morph_bas_ntrees",
)


def get_metric_subsets() -> dict[str, list[str]]:
    """Return predefined metric subsets for PCA analysis.

    Returns
    -------
    dict[str, list[str]]
        Mapping from subset name to list of column names.
    """
    all_ephys = PASSIVE_EPHYS_COLS + ACTIVE_EPHYS_COLS
    all_morph = APICAL_MORPH_COLS + BASAL_MORPH_COLS
    return {
        "passive_ephys": list(PASSIVE_EPHYS_COLS),
        "active_ephys": list(ACTIVE_EPHYS_COLS),
        "all_ephys": all_ephys,
        "apical_morph": list(APICAL_MORPH_COLS),
        "basal_morph": list(BASAL_MORPH_COLS),
        "all_morph": all_morph,
        "combined": all_ephys + all_morph,
    }


def filter_exclude_cols(
    cols: list[str],
    exclude: list[str] | None = None,
) -> list[str]:
    """Remove excluded columns from a list.

    Parameters
    ----------
    cols : list[str]
        Input column names.
    exclude : list[str] | None, optional
        Columns to remove. Defaults to :data:`DEFAULT_EXCLUDE`.

    Returns
    -------
    list[str]
        Filtered column names with excluded columns removed.
    """
    exclude_set = set(DEFAULT_EXCLUDE if exclude is None else exclude)
    return [c for c in cols if c not in exclude_set]
