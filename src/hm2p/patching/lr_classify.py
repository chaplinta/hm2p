"""Low-rheobase (LR) vs regular-spiking (RS) scoring of RSC L2/3 neurons.

Brennan et al. 2020 describe LR neurons of granular retrosplenial cortex layer
2/3 as small pyramidal cells with a low rheobase, high input resistance, no
spike-frequency adaptation and spikes between fast-spiking and regular-spiking
widths. This module scores cells along those lines:

- :func:`classify_lr_rs` gives each cell an ``lr_score`` and ``lr_class`` from
  the thresholds in :data:`LR_CRITERIA`.
- Spike-train descriptors (:func:`adaptation_index`,
  :func:`first_spike_latency_s`, :func:`spike_frequency_adaptation_ratio`) that
  take spike times.
- :func:`data_driven_lr_axis` — alternative without thresholds: PCA on z-scored
  ephys metrics plus a Gaussian-mixture BIC check for bimodality of PC1.
- :func:`enrichment_test` — is the LR class more common in one cell type, tested
  inside the animals that have both.

What the thresholds are
-----------------------
The default thresholds are working values for this data set, **not values from
the paper**; its numbers have not been checked here. Absolute values also depend
on temperature, internal solution and protocol. Two of the thresholds (half-width
and spike count) lie between the medians of the two cell types of this data set,
so a difference in LR counts between them partly restates those differences. Do
not read the counts as evidence that cells belong to the published LR type.

References
----------
Brennan et al. 2020. "Hyperexcitable Neurons Enable Precise and Persistent
Information Encoding in the Superficial Retrosplenial Cortex." Cell Reports
30:1598-1612. doi:10.1016/j.celrep.2019.12.093

Robles et al. 2020. "Layer 2/3 Pyramidal Neurons of the Mouse Granular
Retrosplenial Cortex and Their Innervation by Cortico-Cortical Axons."
Frontiers in Neural Circuits 14:576504. doi:10.3389/fncir.2020.576504

Druckmann et al. 2007. "A novel multiple objective optimization framework for
constraining conductance-based neuron models by experimental data." Frontiers
in Neuroscience 1:7-18. doi:10.3389/neuro.01.1.1.001.2007 (adaptation index)
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture

from hm2p.patching.statistics import (
    ordered_groups,
    permutation_p_value,
    within_animal_labelings,
)

# Column names in ``results/patching/analysis/metrics.csv``.
COL_RIN = "ephys_passive_rin"
COL_RHEOBASE = "ephys_passive_rhreo"
COL_MAX_SPIKES = "ephys_passive_maxsp"
COL_HALF_WIDTH = "ephys_active_halfWidth"
COL_ADAPTATION = "adaptation_index"

LR_CLASS = "LR"
RS_CLASS = "RS"
AMBIGUOUS_CLASS = "ambiguous"


@dataclass(frozen=True)
class LRCriteria:
    """Thresholds separating LR from RS neurons, with the column each applies to.

    Each threshold is a single-sided rule: a cell meets the criterion when its
    value is above (``*_min``) or below (``*_max``) the threshold. The defaults
    are working values, not published ones — see the module docstring.

    Attributes
    ----------
    rin_min_mohm : float
        Input resistance above this (MΩ) is LR-like.
    rheobase_max_pa : float
        Rheobase below this (pA) is LR-like — the defining LR property.
    half_width_max_ms : float
        Spike half-width below this (ms) is LR-like: LR spikes are narrower than
        regular-spiking but broader than fast-spiking interneurons. Temperature
        dependent.
    adaptation_index_max : float or None
        Adaptation index below this is LR-like (little or no spike-frequency
        adaptation). None (the default) leaves the criterion out: no value is
        established for this index.
    max_spikes_min : float
        Spike count in the maximum current step above this is LR-like
        (sustained high firing).
    rin_col, rheobase_col, half_width_col, adaptation_col, max_spikes_col : str
        Column names the thresholds are read from.
    source : str
        Provenance string recorded with the results.
    """

    rin_min_mohm: float = 150.0
    rheobase_max_pa: float = 100.0
    half_width_max_ms: float = 2.0
    adaptation_index_max: float | None = None
    max_spikes_min: float = 15.0

    rin_col: str = COL_RIN
    rheobase_col: str = COL_RHEOBASE
    half_width_col: str = COL_HALF_WIDTH
    adaptation_col: str = COL_ADAPTATION
    max_spikes_col: str = COL_MAX_SPIKES

    source: str = (
        "Working thresholds for this data set, not values from Brennan et al. 2020 "
        "(Cell Reports 30:1598-1612, doi:10.1016/j.celrep.2019.12.093)."
    )

    def rules(self) -> list[tuple[str, str, str, float]]:
        """Return the criteria as ``(name, column, direction, threshold)`` tuples.

        Returns
        -------
        list of tuple
            ``direction`` is ``"gt"`` (value must exceed the threshold) or
            ``"lt"`` (value must fall below it).
        """
        rules = [
            ("rin", self.rin_col, "gt", self.rin_min_mohm),
            ("rheobase", self.rheobase_col, "lt", self.rheobase_max_pa),
            ("half_width", self.half_width_col, "lt", self.half_width_max_ms),
            ("max_spikes", self.max_spikes_col, "gt", self.max_spikes_min),
        ]
        if self.adaptation_index_max is not None:
            rules.append(("adaptation", self.adaptation_col, "lt", self.adaptation_index_max))
        return rules


#: Default LR criteria (see :class:`LRCriteria` for provenance and caveats).
LR_CRITERIA = LRCriteria()


# ============================================================================
# Threshold classification
# ============================================================================


def _criterion_met(values: pd.Series, direction: str, threshold: float) -> pd.Series:
    """Evaluate one single-sided criterion, propagating NaN as "not evaluable".

    Parameters
    ----------
    values : Series
        Metric values.
    direction : {"gt", "lt"}
        Whether the value must exceed or fall below *threshold*.
    threshold : float
        Threshold value.

    Returns
    -------
    Series of object
        ``True`` (met), ``False`` (not met) or ``pd.NA`` (value missing).

    Raises
    ------
    ValueError
        If *direction* is not ``"gt"`` or ``"lt"``.
    """
    if direction not in ("gt", "lt"):
        raise ValueError(f"direction must be 'gt' or 'lt', got {direction!r}")
    numeric = pd.to_numeric(values, errors="coerce")
    met = numeric > threshold if direction == "gt" else numeric < threshold
    return met.astype("object").where(numeric.notna(), other=pd.NA)


def classify_lr_rs(
    df: pd.DataFrame,
    criteria: LRCriteria | None = None,
    min_criteria_met: int = 3,
) -> pd.DataFrame:
    """Score each cell against the LR criteria and assign an LR/RS/ambiguous class.

    A cell is ``"LR"`` when at least *min_criteria_met* criteria are met,
    ``"RS"`` when at least *min_criteria_met* evaluable criteria are failed, and
    ``"ambiguous"`` otherwise (including when too few metrics are available).
    Criteria whose column is missing from *df*, or whose value is NaN for that
    cell, are not evaluated and count towards neither side.

    Parameters
    ----------
    df : DataFrame
        Cell-level metrics table.
    criteria : LRCriteria, optional
        Thresholds; defaults to :data:`LR_CRITERIA`.
    min_criteria_met : int
        Number of criteria required for a confident call (default 3).

    Returns
    -------
    DataFrame
        Copy of *df* with added columns: ``lr_<name>`` (bool or NA) per
        criterion, ``lr_score`` (int, criteria met), ``lr_n_evaluable`` (int),
        ``lr_fraction_met`` (float, NaN when nothing evaluable) and ``lr_class``
        in {``"LR"``, ``"RS"``, ``"ambiguous"``}.

    Raises
    ------
    ValueError
        If *min_criteria_met* is not positive, or none of the criterion columns
        are present in *df*.

    References
    ----------
    Brennan et al. 2020. "Hyperexcitable Neurons Enable Precise and Persistent
    Information Encoding in the Superficial Retrosplenial Cortex." Cell Reports
    30:1598-1612. doi:10.1016/j.celrep.2019.12.093
    """
    if min_criteria_met < 1:
        raise ValueError(f"min_criteria_met must be >= 1, got {min_criteria_met}")
    crit = criteria if criteria is not None else LR_CRITERIA

    rules = [r for r in crit.rules() if r[1] in df.columns]
    if not rules:
        raise ValueError(
            "none of the LR criterion columns are present in the DataFrame: "
            f"{[r[1] for r in crit.rules()]}"
        )

    out = df.copy()
    met_cols: list[str] = []
    for name, column, direction, threshold in rules:
        col = f"lr_{name}"
        out[col] = _criterion_met(out[column], direction, threshold)
        met_cols.append(col)

    met_frame = out[met_cols]
    n_met = met_frame.apply(lambda row: sum(v is True for v in row), axis=1).astype(int)
    n_failed = met_frame.apply(lambda row: sum(v is False for v in row), axis=1).astype(int)
    n_evaluable = n_met + n_failed

    out["lr_score"] = n_met
    out["lr_n_evaluable"] = n_evaluable
    out["lr_fraction_met"] = n_met / n_evaluable.replace(0, np.nan)

    lr_class = np.full(len(out), AMBIGUOUS_CLASS, dtype=object)
    lr_class[(n_met >= min_criteria_met).to_numpy()] = LR_CLASS
    lr_class[((n_failed >= min_criteria_met) & (n_met < min_criteria_met)).to_numpy()] = RS_CLASS
    out["lr_class"] = lr_class
    return out


# ============================================================================
# Spike-train descriptors
# ============================================================================


def _interspike_intervals(spike_times_s: Sequence[float] | np.ndarray) -> np.ndarray:
    """Return finite, sorted inter-spike intervals in seconds.

    Parameters
    ----------
    spike_times_s : array-like
        Spike times in seconds.

    Returns
    -------
    ndarray
        Inter-spike intervals, shape (n_spikes - 1,); empty if fewer than
        2 finite spike times.
    """
    times = np.asarray(list(spike_times_s), dtype=float)
    times = np.sort(times[np.isfinite(times)])
    if times.size < 2:
        return np.zeros(0, dtype=float)
    return np.diff(times)


def adaptation_index(spike_times_s: Sequence[float] | np.ndarray) -> float:
    """Mean normalised change in successive inter-spike intervals.

    ``mean_i (ISI_{i+1} - ISI_i) / (ISI_{i+1} + ISI_i)``. Positive values mean
    the train slows down (adaptation), zero means no adaptation, negative means
    acceleration. LR neurons show little or no adaptation (Brennan et al. 2020).

    Parameters
    ----------
    spike_times_s : array-like
        Spike times in seconds, in any order.

    Returns
    -------
    float
        Adaptation index, or NaN if fewer than 3 spikes (2 ISIs) are available
        or an ISI pair sums to zero.

    References
    ----------
    Druckmann et al. 2007. "A novel multiple objective optimization framework
    for constraining conductance-based neuron models by experimental data."
    Frontiers in Neuroscience 1:7-18. doi:10.3389/neuro.01.1.1.001.2007
    """
    isis = _interspike_intervals(spike_times_s)
    if isis.size < 2:
        return float("nan")
    numerator = isis[1:] - isis[:-1]
    denominator = isis[1:] + isis[:-1]
    if np.any(denominator == 0):
        return float("nan")
    return float(np.mean(numerator / denominator))


def first_spike_latency_s(
    spike_times_s: Sequence[float] | np.ndarray,
    stim_onset_s: float,
) -> float:
    """Latency from stimulus onset to the first spike at or after onset.

    Parameters
    ----------
    spike_times_s : array-like
        Spike times in seconds.
    stim_onset_s : float
        Current-step onset in seconds.

    Returns
    -------
    float
        Latency in seconds, or NaN if there is no spike at or after onset, or
        *stim_onset_s* is not finite.
    """
    if not np.isfinite(stim_onset_s):
        return float("nan")
    times = np.asarray(list(spike_times_s), dtype=float)
    times = times[np.isfinite(times)]
    after = times[times >= stim_onset_s]
    if after.size == 0:
        return float("nan")
    return float(after.min() - stim_onset_s)


def spike_frequency_adaptation_ratio(spike_times_s: Sequence[float] | np.ndarray) -> float:
    """Ratio of the last to the first inter-spike interval.

    1.0 means no adaptation; > 1 means the train slows down. Complements
    :func:`adaptation_index`, which is sensitive to the whole train rather than
    only its ends.

    Parameters
    ----------
    spike_times_s : array-like
        Spike times in seconds.

    Returns
    -------
    float
        ``ISI_last / ISI_first``, or NaN if fewer than 3 spikes are available or
        the first ISI is zero.
    """
    isis = _interspike_intervals(spike_times_s)
    if isis.size < 2 or isis[0] == 0:
        return float("nan")
    return float(isis[-1] / isis[0])


# ============================================================================
# Unsupervised LR axis
# ============================================================================


def data_driven_lr_axis(
    df: pd.DataFrame,
    metric_cols: Sequence[str],
    group_col: str = "cell_type",
) -> dict[str, Any]:
    """Threshold-free LR axis: PCA on z-scored metrics plus a bimodality check.

    Complements :func:`classify_lr_rs`, which depends on absolute thresholds
    that may not transfer between recording conditions. Metrics are z-scored,
    PCA is run on complete cases, and PC1 is treated as the candidate
    excitability axis. A 2-component Gaussian mixture is compared with a
    1-component mixture by BIC to ask whether PC1 is bimodal, i.e. whether the
    data themselves support two cell classes.

    A BIC difference favouring two components is suggestive, not a test: with
    tens of cells, mixture BIC is noisy and can favour two components for
    skewed unimodal data. Treat it as a descriptive check.

    Parameters
    ----------
    df : DataFrame
        Cell-level metrics table.
    metric_cols : sequence of str
        Numeric columns forming the axis (ephys metrics for the LR question).
    group_col : str
        Column with cell-type labels, reported per group but not used to fit.

    Returns
    -------
    dict
        ``metric_cols``, ``n_cells``, ``pc1_loadings`` (metric -> loading),
        ``explained_variance_ratio`` (list), ``pc1_scores`` (ndarray),
        ``pc2_scores`` (ndarray or None), ``groups`` (ndarray of labels aligned
        with the scores), ``pc1_by_group`` (group -> ndarray of scores),
        ``pc1_median_by_group`` (group -> float), ``bic_1``, ``bic_2``,
        ``bic_delta`` (``bic_1 - bic_2``; positive favours two components) and
        ``bimodal`` (bool, ``bic_delta > 0``). Mixture entries are NaN/False
        when there are too few cells to fit two components.

    Raises
    ------
    ValueError
        If *metric_cols* is empty, a column is missing, or fewer than 3 complete
        cases remain.

    References
    ----------
    Brennan et al. 2020. "Hyperexcitable Neurons Enable Precise and Persistent
    Information Encoding in the Superficial Retrosplenial Cortex." Cell Reports
    30:1598-1612. doi:10.1016/j.celrep.2019.12.093
    """
    metric_cols = list(metric_cols)
    if not metric_cols:
        raise ValueError("metric_cols must not be empty")
    missing = [c for c in metric_cols if c not in df.columns]
    if missing:
        raise ValueError(f"metric columns not found in DataFrame: {missing}")

    keep_cols = list(metric_cols)
    has_group = group_col in df.columns
    if has_group:
        keep_cols = keep_cols + [group_col]

    sub = df[keep_cols].dropna(subset=metric_cols)
    if len(sub) < 3:
        raise ValueError(f"need at least 3 complete cases for PCA, got {len(sub)}")

    matrix = sub[metric_cols].to_numpy(dtype=float)
    sd = matrix.std(axis=0, ddof=0)
    sd[sd == 0] = 1.0  # constant metric contributes nothing rather than NaN
    z = (matrix - matrix.mean(axis=0)) / sd

    n_components = min(2, z.shape[0], z.shape[1])
    pca = PCA(n_components=n_components)
    scores = pca.fit_transform(z)
    pc1 = scores[:, 0]
    pc2 = scores[:, 1] if scores.shape[1] > 1 else None

    groups = sub[group_col].to_numpy() if has_group else np.full(len(sub), "all", dtype=object)
    pc1_by_group = {str(g): pc1[groups == g] for g in ordered_groups(groups)}

    bic_1 = bic_2 = float("nan")
    if len(pc1) >= 4:
        x = pc1.reshape(-1, 1)
        bic_1 = float(GaussianMixture(n_components=1, random_state=0).fit(x).bic(x))
        bic_2 = float(GaussianMixture(n_components=2, random_state=0).fit(x).bic(x))
    bic_delta = bic_1 - bic_2

    return {
        "metric_cols": metric_cols,
        "n_cells": int(len(sub)),
        "pc1_loadings": dict(zip(metric_cols, pca.components_[0].tolist(), strict=True)),
        "explained_variance_ratio": pca.explained_variance_ratio_.tolist(),
        "pc1_scores": pc1,
        "pc2_scores": pc2,
        "groups": groups,
        "pc1_by_group": pc1_by_group,
        "pc1_median_by_group": {
            g: float(np.median(v)) if v.size else float("nan") for g, v in pc1_by_group.items()
        },
        "bic_1": bic_1,
        "bic_2": bic_2,
        "bic_delta": bic_delta,
        "bimodal": bool(np.isfinite(bic_delta) and bic_delta > 0),
    }


# ============================================================================
# Enrichment of the LR class in one cell type
# ============================================================================


def _lr_fraction(is_lr: np.ndarray, is_group: np.ndarray) -> float:
    """Fraction of LR cells within one group.

    Parameters
    ----------
    is_lr : ndarray of bool
        LR membership per cell.
    is_group : ndarray of bool
        Group membership per cell.

    Returns
    -------
    float
        ``mean(is_lr[is_group])``, NaN if the group is empty.
    """
    if not is_group.any():
        return float("nan")
    return float(np.mean(is_lr[is_group]))


def enrichment_test(
    df: pd.DataFrame,
    class_col: str = "lr_class",
    group_col: str = "cell_type",
    animal_col: str = "animal_id",
    n_perms: int = 2000,
    rng: np.random.Generator | int | None = None,
) -> dict[str, Any]:
    """Test whether the LR class is more common in one cell type, within animals.

    The statistic is the difference in LR fraction between the two cell types
    inside each animal that has both, averaged over those animals, and cell-type
    labels are permuted within them. Animals with one cell type cannot
    contribute. The Fisher p-value over all cells ignores animals and is
    descriptive only.

    Parameters
    ----------
    df : DataFrame
        Cell-level table with *class_col* (output of :func:`classify_lr_rs`),
        *group_col* and *animal_col*.
    class_col : str
        Column holding ``"LR"`` / ``"RS"`` / ``"ambiguous"`` labels.
    group_col : str
        Cell-type column with exactly two groups.
    animal_col : str
        Animal identity column.
    n_perms : int
        Largest number of within-animal labelings to evaluate; all are listed if
        there are fewer.
    rng : numpy Generator, int or None
        Random source or seed.

    Returns
    -------
    dict
        ``groups`` (the two labels in reporting order), ``n_cells``,
        ``n_animals``, ``n_<group>``, ``n_lr_<group>``, ``frac_lr_<group>``,
        ``pooled_diff`` (first minus second fraction over all cells),
        ``observed_diff`` (the statistic tested), ``n_animals_used``,
        ``fisher_odds_ratio``, ``fisher_p_descriptive``, ``p_perm``, ``p_min``
        (smallest p the test could give), ``n_labelings``, ``exact``,
        ``null_median``.

    Raises
    ------
    ValueError
        If a required column is missing, *n_perms* is not positive, or
        *group_col* does not contain exactly two groups.
    """
    for col in (class_col, group_col, animal_col):
        if col not in df.columns:
            raise ValueError(f"column {col!r} not found in DataFrame columns")
    if n_perms < 1:
        raise ValueError(f"n_perms must be >= 1, got {n_perms}")

    sub = df[[class_col, group_col, animal_col]].dropna()
    groups = ordered_groups(sub[group_col])
    if len(groups) != 2:
        raise ValueError(
            f"enrichment test requires exactly 2 groups in {group_col!r}, "
            f"found {len(groups)}: {groups}"
        )
    g1, g2 = groups
    generator = np.random.default_rng(rng)

    is_lr = (sub[class_col] == LR_CLASS).to_numpy()
    is_g1 = (sub[group_col] == g1).to_numpy()
    animal_names, animal_codes = np.unique(sub[animal_col].to_numpy(), return_inverse=True)

    frac_g1 = _lr_fraction(is_lr, is_g1)
    frac_g2 = _lr_fraction(is_lr, ~is_g1)

    table = np.array(
        [
            [int(np.sum(is_lr & is_g1)), int(np.sum(~is_lr & is_g1))],
            [int(np.sum(is_lr & ~is_g1)), int(np.sum(~is_lr & ~is_g1))],
        ]
    )
    odds_ratio, fisher_p = stats.fisher_exact(table)

    index_groups = [
        idx
        for idx in (np.flatnonzero(animal_codes == c) for c in range(animal_names.size))
        if is_g1[idx].any() and not is_g1[idx].all()
    ]

    def statistic(labels: np.ndarray) -> float:
        return float(
            np.mean(
                [
                    _lr_fraction(is_lr[i], labels[i]) - _lr_fraction(is_lr[i], ~labels[i])
                    for i in index_groups
                ]
            )
        )

    observed, null, exact = float("nan"), np.zeros(0), False
    if index_groups:
        observed = statistic(is_g1)
        labelings, exact = within_animal_labelings(is_g1, index_groups, n_perms, generator)
        null = np.array([statistic(lab) for lab in labelings])
    p_perm, p_min = permutation_p_value(observed, null, exact)
    finite_null = null[np.isfinite(null)]

    return {
        "groups": [str(g1), str(g2)],
        "n_cells": int(len(sub)),
        "n_animals": int(animal_names.size),
        f"n_{g1}": int(is_g1.sum()),
        f"n_{g2}": int((~is_g1).sum()),
        f"n_lr_{g1}": int(np.sum(is_lr & is_g1)),
        f"n_lr_{g2}": int(np.sum(is_lr & ~is_g1)),
        f"frac_lr_{g1}": frac_g1,
        f"frac_lr_{g2}": frac_g2,
        "pooled_diff": frac_g1 - frac_g2,
        "observed_diff": observed,
        "n_animals_used": len(index_groups),
        "fisher_odds_ratio": float(odds_ratio),
        "fisher_p_descriptive": float(fisher_p),
        "p_perm": p_perm,
        "p_min": p_min,
        "n_labelings": int(null.size),
        "exact": exact,
        "null_median": float(np.median(finite_null)) if finite_null.size else float("nan"),
    }


def with_thresholds(**overrides: Any) -> LRCriteria:
    """Return a copy of :data:`LR_CRITERIA` with selected thresholds replaced.

    Parameters
    ----------
    **overrides
        Field names of :class:`LRCriteria` to override (thresholds, column names
        or the provenance string).

    Returns
    -------
    LRCriteria
        New criteria object; :data:`LR_CRITERIA` is frozen and unchanged.

    Raises
    ------
    TypeError
        If an unknown field name is given.
    """
    return replace(LR_CRITERIA, **overrides)
