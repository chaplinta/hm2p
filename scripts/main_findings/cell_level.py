"""Cell-level tests for results in which each cell is its own control.

The statistic is computed over all cells. Its interval and p value come from a two-level
bootstrap that resamples mice and then cells within each drawn mouse
(``hm2p.analysis.mixed_stats.hierarchical_bootstrap``), so that cells of one mouse are not
treated as independent. A mouse recorded with two fibre types is one mouse here, and the cells
of its repeated recordings are pooled.

Saravanan et al. 2020. "Application of the hierarchical bootstrap to multi-level data in
neuroscience." Neurons, Behavior, Data analysis, and Theory 3(5). PMID 33644783, PMCID
PMC7906290; preprint doi:10.1101/819334.
Code: https://github.com/soberlab/Hierarchical-Bootstrap-Paper
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from hm2p.analysis.mixed_stats import hierarchical_bootstrap

N_BOOT = 10000
BITS_CONDITIONS = ("WL", "WD", "CL", "CD")
BITS_COLUMNS = [
    f"{source}_{part}{cond}"
    for cond in BITS_CONDITIONS
    for source in ("m", "null")
    for part in ("s", "n")
]


def animal_of(units) -> np.ndarray:
    """Animal id of unit labels such as ``1117646-SFB`` or ``1117646 TFB``."""
    return np.array([str(u).replace("-", " ").split(" ")[0] for u in units])


def cell_test(
    values,
    animals,
    statistic: Callable[[np.ndarray], float] | None = None,
    null_value: float = 0.0,
    n_boot: int = N_BOOT,
    seed: int = 42,
) -> dict:
    """Cell-level statistic with its bootstrap interval and p value, ready for JSON.

    Returns ``est``, ``lo``, ``hi`` (95 % percentile interval), ``p`` (two-sided, against
    ``null_value``), ``n_cells`` and ``n_mice``.
    """
    r = hierarchical_bootstrap(
        np.asarray(values, dtype=float),
        np.asarray(animals),
        statistic=statistic,
        null_value=null_value,
        n_boot=n_boot,
        seed=seed,
    )
    return {
        "est": r["estimate"],
        "lo": r["ci_low"],
        "hi": r["ci_high"],
        "p": r["p_value"],
        "n_cells": r["n_obs"],
        "n_mice": r["n_clusters"],
    }


def ratio_of_means(v: np.ndarray) -> float:
    """Mean of the first column of ``v`` divided by the mean of the second."""
    with np.errstate(invalid="ignore", divide="ignore"):
        return float(v[:, 0].mean() / v[:, 1].mean())


def ratio_test(a, b, animals, n_boot: int = N_BOOT, seed: int = 42) -> dict:
    """Mean over cells of ``a`` divided by the mean over cells of ``b``, tested against 1.

    ``a`` and ``b`` are the activity of each cell in two conditions, each divided by the cell's
    own mean, so that every cell has the same weight. The ratio of the means is used and not
    the per-cell ratio because a cell with few calcium events can have all of them in one
    condition, which makes its own ratio zero or infinite. Cells without a value in both
    conditions are left out.
    """
    v = np.column_stack([np.asarray(a, dtype=float), np.asarray(b, dtype=float)])
    return cell_test(
        v, animals, statistic=ratio_of_means, null_value=1.0, n_boot=n_boot, seed=seed
    )


def share_test(flags, animals, null_value: float, n_boot: int = N_BOOT, seed: int = 42) -> dict:
    """Share of cells with a true flag, tested against ``null_value``."""
    return cell_test(
        np.asarray(flags, dtype=float),
        animals,
        statistic=np.mean,
        null_value=null_value,
        n_boot=n_boot,
        seed=seed,
    )


def mean_difference_test(a, b, animals, n_boot: int = N_BOOT, seed: int = 42) -> dict:
    """Mean over cells of ``a - b``, tested against 0. For flags: the difference of two shares."""
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    return cell_test(d, animals, statistic=np.mean, n_boot=n_boot, seed=seed)


def group_difference_test(
    values, animals, group, positive, n_boot: int = N_BOOT, seed: int = 42
) -> dict:
    """Mean over the cells of the ``positive`` group minus that of the other group.

    For a comparison between two groups of mice at cell level, for example the two cell types,
    each of which is fixed per mouse. The interval and p value come from a bootstrap that
    resamples the mice of each group and then the cells of each drawn mouse, so that the cells
    of a mouse are not treated as independent and the mice of a group stand for its population.
    The p value is two-sided: twice the smaller share of resampled differences at or below and
    at or above zero, with one added to numerator and denominator, capped at 1.

    With few mice in a group the percentile interval is narrower than its nominal level, so the
    result is more favourable to a difference than a test with one value per mouse.

    Returns ``est``, ``lo``, ``hi``, ``p``, and ``n_cells`` and ``n_mice`` as [positive, other].
    Values that are not finite are left out. Raises ValueError when a group has fewer than two
    mice.
    """
    values = np.asarray(values, dtype=float)
    animals, group = np.asarray(animals).astype(str), np.asarray(group)
    ok = np.isfinite(values)
    values, animals, group = values[ok], animals[ok], group[ok]
    sides = []
    for is_positive in (True, False):
        m = (group == positive) == is_positive
        sides.append([values[m & (animals == a)] for a in sorted(set(animals[m].tolist()))])
    if min(len(cells) for cells in sides) < 2:
        raise ValueError("each group needs at least two mice")
    rng = np.random.default_rng(seed)
    boot = np.empty(n_boot)
    for i in range(n_boot):
        means = []
        for cells in sides:
            total, count = 0.0, 0
            for j in rng.integers(0, len(cells), len(cells)):
                c = cells[j]
                total += c[rng.integers(0, c.size, c.size)].sum()
                count += c.size
            means.append(total / count)
        boot[i] = means[0] - means[1]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    tail = min(int((boot <= 0).sum()), int((boot >= 0).sum()))
    return {
        "est": float(np.concatenate(sides[0]).mean() - np.concatenate(sides[1]).mean()),
        "lo": float(lo),
        "hi": float(hi),
        "p": float(min(1.0, 2 * (1 + tail) / (n_boot + 1))),
        "n_cells": [int(sum(c.size for c in cells)) for cells in sides],
        "n_mice": [len(cells) for cells in sides],
    }


def pooled_bits(v: np.ndarray) -> np.ndarray:
    """Bits per held-out event, pooled over the rows of ``v``, above the time-shift null.

    ``v`` has the columns ``BITS_COLUMNS``: for each condition the summed score and the number
    of scored events of the data, then of the null. Returns one value per condition in the
    order of ``BITS_CONDITIONS``: map from the same light for events in light (WL) and in
    darkness (WD), map from the other light for events in light (CL) and in darkness (CD).
    """
    s = np.asarray(v, dtype=float).sum(axis=0).reshape(len(BITS_CONDITIONS), 4)
    with np.errstate(invalid="ignore", divide="ignore"):
        return s[:, 0] / s[:, 1] - s[:, 2] / s[:, 3]


def bits_light_minus_dark(v: np.ndarray) -> float:
    """Pooled bits per event with the lights on minus off, each with its own-light map."""
    b = pooled_bits(v)
    return float(b[0] - b[1])


def bits_own_minus_other(v: np.ndarray) -> float:
    """Pooled bits per event with a map from the same light minus one from the other light."""
    b = pooled_bits(v)
    return float((b[0] + b[1]) / 2 - (b[2] + b[3]) / 2)
