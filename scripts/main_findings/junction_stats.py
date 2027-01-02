"""Helpers of ``junctions/``: activity in windows of a trial, and contrasts within strata.

A trial is a pass through a junction or a crossing into an arm. A contrast compares two kinds of
trial within strata: trials that share the junction, the arm the mouse came from and whatever else
is held constant. Differences are taken within strata only, so a preference of a cell for a place
or a direction of travel cannot produce one. Arrays are trials x ROIs.

Three statistics per ROI:

  d    mean of one kind minus the mean of the other, within strata
  p    labels exchanged between the trials of a stratum
  cv   product of the difference in the odd and in the even light cycles, over the variance
       between trials: above 0 on average only when the difference is the same in both halves,
       whichever sign it has in an ROI. Its expectation without a difference is 0.
"""

from __future__ import annotations

import numpy as np


def window_means(x, mid, start, stop, good, min_frames: int = 2, min_share: float = 0.6):
    """Mean of every row of ``x`` (rows x frames) over the frames with start <= mid < stop.

    Trials x rows. NaN for a trial with fewer than ``min_frames`` good frames or with less than
    ``min_share`` of its frames good.
    """
    x, good = np.atleast_2d(np.asarray(x, dtype=float)), np.asarray(good, dtype=bool)
    a, b = np.searchsorted(mid, start), np.searchsorted(mid, stop)
    c = np.pad(np.cumsum(np.where(good, x, 0.0), axis=1), ((0, 0), (1, 0)))
    n = np.r_[0, np.cumsum(good)]
    b = np.maximum(a, b)
    k = n[b] - n[a]
    ok = (k >= min_frames) & (k >= min_share * (b - a))
    out = np.full((len(a), x.shape[0]), np.nan)
    out[ok] = ((c[:, b] - c[:, a])[:, ok] / k[ok]).T
    return out


def codes(*columns) -> np.ndarray:
    """One integer per combination of the values of the columns."""
    k = np.stack([np.unique(np.asarray(c), return_inverse=True)[1] for c in columns], axis=1)
    return np.unique(k, axis=0, return_inverse=True)[1].reshape(-1)


def demean(v, strata) -> np.ndarray:
    """Columns of ``v`` minus their mean in the stratum."""
    v = np.asarray(v, dtype=float)
    n = np.bincount(strata)
    w = v.reshape(len(v), -1)
    m = np.stack([np.bincount(strata, c, minlength=n.size) for c in w.T], axis=1)
    return (w - (m / np.maximum(n, 1)[:, None])[strata]).reshape(v.shape)


def both_kinds(strata, label, least: int = 1) -> np.ndarray:
    """Trials in strata that hold ``least`` trials or more of each of their two kinds."""
    strata, label = np.asarray(strata), np.asarray(label, dtype=bool)
    k = strata.max() + 1 if strata.size else 0
    a, b = np.bincount(strata[label], minlength=k), np.bincount(strata[~label], minlength=k)
    return ((a >= least) & (b >= least))[strata] if k else np.zeros(0, dtype=bool)


def with_lags(x, lags) -> np.ndarray:
    """Columns of ``x`` (frames x k) as they were ``lag`` frames before, side by side."""
    x = np.asarray(x, dtype=float)
    at = np.arange(len(x))
    return np.hstack([x[np.clip(at - k, 0, len(x) - 1)] for k in lags])


def permutations(strata, n_perm: int, rng) -> np.ndarray:
    """``n_perm`` orders of the trials that exchange trials within strata only."""
    strata = np.asarray(strata)
    place = np.argsort(strata, kind="stable")
    keys = rng.random((n_perm, strata.size)) + strata[place]
    out = np.empty((n_perm, strata.size), dtype=int)
    out[:, place] = place[np.argsort(keys, axis=1)]
    return out


def two_kinds(y, label, strata, half, n_perm: int = 500, seed: int = 0) -> dict:
    """The contrast of two kinds of trial with one sign in all strata; see the module.

    ``half``: True for the trials of one half of the recording (odd light cycles). Returns d, p,
    cv, and the numbers of trials of each kind that were used.
    """
    y, label = np.asarray(y, dtype=float), np.asarray(label, dtype=bool)
    half = np.asarray(half, dtype=bool)
    sub = codes(strata)
    use = both_kinds(sub, label)
    r = y.shape[1]
    nan = dict(d=np.full(r, np.nan), p=np.full(r, np.nan), cv=np.full(r, np.nan))
    nan |= dict(n1=int(label[use].sum()), n0=int((~label[use]).sum()))
    if min(nan["n1"], nan["n0"]) == 0:
        return nan
    y, label, half, s = y[use], label[use], half[use], codes(sub[use])
    lab, res = demean(label.astype(float), s), demean(y, s)
    size = (lab**2).sum()
    d = lab @ res / size
    order = permutations(s, n_perm, np.random.default_rng(seed))
    null = lab[order] @ res / size
    p = (1 + (np.abs(null) >= np.abs(d) - 1e-12).sum(axis=0)) / (1 + n_perm)
    parts = []
    for h in (half, ~half):
        k = h.copy()
        k[h] = both_kinds(s[h], label[h])
        if label[k].sum() < 3 or (~label[k]).sum() < 3:
            break
        part = demean(label[k].astype(float), codes(s[k]))
        parts.append(part @ demean(res[k], codes(s[k])) / (part**2).sum())
    sd2 = res.var(axis=0)
    flat = sd2 < 1e-12
    with np.errstate(invalid="ignore", divide="ignore"):
        cv = parts[0] * parts[1] / sd2 if len(parts) == 2 else nan["cv"]
    return nan | dict(d=d, p=np.where(flat, np.nan, p), cv=np.where(flat, np.nan, cv))


def stratum_differences(y, label, strata, which) -> tuple[np.ndarray, np.ndarray]:
    """Mean of one kind minus the other in each stratum of ``which`` (strata x ROIs), and weights.

    The weight of a stratum is n1 n0 / (n1 + n0); 0 and a difference of 0 without both kinds.
    """
    y, label, strata = np.asarray(y, float), np.asarray(label, bool), np.asarray(strata)
    d, w = np.zeros((len(which), y.shape[1])), np.zeros(len(which))
    for i, k in enumerate(which):
        a, b = y[(strata == k) & label], y[(strata == k) & ~label]
        if len(a) and len(b):
            d[i], w[i] = a.mean(axis=0) - b.mean(axis=0), len(a) * len(b) / (len(a) + len(b))
    return d, w


def agreement(d1, w1, d2, w2) -> np.ndarray:
    """Weighted mean over strata of the product of two sets of differences; NaN without any."""
    with np.errstate(invalid="ignore", divide="ignore"):
        w = np.where((w1 > 0) & (w2 > 0), w1 * w2 / (w1 + w2), 0.0)
    return w @ (d1 * d2) / w.sum() if w.sum() > 0 else np.full(d1.shape[1], np.nan)


def any_sign(y, label, strata, half, n_perm: int = 500, seed: int = 0) -> dict:
    """The contrast of two kinds of trial that may have another sign in every stratum.

    For the two arms ahead at a junction. ``p``: sum over strata of the squared differences
    (weighted as an analysis of variance does), labels exchanged within strata. ``cv``: product
    of the differences of each stratum in the two halves, over the variance between trials.
    """
    y, label = np.asarray(y, dtype=float), np.asarray(label, dtype=bool)
    half = np.asarray(half, dtype=bool)
    sub = codes(strata)
    use = both_kinds(sub, label)
    r = y.shape[1]
    nan = dict(p=np.full(r, np.nan), cv=np.full(r, np.nan))
    nan |= dict(n1=int(label[use].sum()), n0=int((~label[use]).sum()))
    if min(nan["n1"], nan["n0"]) == 0:
        return nan
    y, label, half, s = y[use], label[use], half[use], codes(sub[use])
    res = demean(y, s)
    lab = demean(label.astype(float), s)
    one = np.zeros((s.max() + 1, len(y)))
    one[s, np.arange(len(y))] = lab
    one /= np.sqrt((one**2).sum(axis=1, keepdims=True))
    seen = ((one @ res) ** 2).sum(axis=0)
    order = permutations(s, n_perm, np.random.default_rng(seed))
    hits = np.zeros(r)
    for o in order:
        hits += ((one @ res[o]) ** 2).sum(axis=0) >= seen - 1e-12
    which = np.arange(s.max() + 1)
    a = stratum_differences(res[half], label[half], s[half], which)
    b = stratum_differences(res[~half], label[~half], s[~half], which)
    sd2 = res.var(axis=0)
    flat = sd2 < 1e-12
    with np.errstate(invalid="ignore", divide="ignore"):
        cv = agreement(*a, *b) / sd2
    return nan | dict(
        p=np.where(flat, np.nan, (1 + hits) / (1 + n_perm)), cv=np.where(flat, np.nan, cv)
    )


def shared_difference(one: tuple, two: tuple) -> np.ndarray:
    """Do two sets of trials differ alike between the same two arms? See :func:`agreement`.

    ``one`` and ``two``: (y, label, strata) with strata and labels in the same codes.
    Differences are divided by the standard deviation between trials of their set.
    """
    both = np.intersect1d(np.unique(one[2]), np.unique(two[2]))
    parts = []
    for y, label, strata in (one, two):
        res = demean(y, codes(strata))
        sd = res.std(axis=0)
        d, w = stratum_differences(res, label, strata, both)
        with np.errstate(invalid="ignore", divide="ignore"):
            parts += [np.where(sd > 1e-6, d / sd, np.nan), w]
    if not len(both):
        return np.full(one[0].shape[1], np.nan)
    return agreement(*parts)
