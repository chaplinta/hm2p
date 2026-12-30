"""Tests with one value per mouse (or per mouse under one fibre)."""

from __future__ import annotations

from itertools import combinations, product

import numpy as np
from scipy.stats import rankdata


def stratified_permutation(values, group, strata, positive) -> dict:
    """Exact permutation test of two groups within strata.

    The values are ranked within each stratum. The statistic is the sum over strata of the
    rank sum of the ``positive`` group minus its expectation. Its null distribution is every
    way of choosing which values of a stratum belong to that group, with the group sizes kept.
    Strata that hold one group only, and values that are not finite, are left out.

    Returns ``delta`` (Cliff's delta pooled over the within-stratum pairs: 1 when every value of
    the positive group is above every value of the other group of its stratum), ``p`` (two-sided)
    and ``n`` (values used). ``delta`` and ``p`` are None when no stratum holds both groups.
    """
    values = np.asarray(values, dtype=float)
    group, strata = np.asarray(group), np.asarray(strata)
    parts = []
    for s in sorted(set(strata.tolist())):
        m = (strata == s) & np.isfinite(values)
        x, g = values[m], group[m] == positive
        if g.any() and (~g).any():
            parts.append((rankdata(x) / (len(x) + 1), g, x))
    if not parts:
        return {"delta": None, "p": None, "n": 0}

    def stat(chosen):
        return sum(
            r[i].sum() - len(i) * r.mean() for (r, _, _), i in zip(parts, chosen, strict=True)
        )

    observed = stat([np.flatnonzero(g) for _, g, _ in parts])
    null = np.array(
        [
            stat([np.array(c) for c in choice])
            for choice in product(
                *[combinations(range(len(r)), int(g.sum())) for r, g, _ in parts]
            )
        ]
    )
    pairs = np.concatenate([[np.sign(a - b) for a in x[g] for b in x[~g]] for _, g, x in parts])
    return {
        "delta": float(pairs.mean()),
        "p": float(np.mean(np.abs(null) >= abs(observed) - 1e-12)),
        "n": int(sum(len(x) for _, _, x in parts)),
    }
