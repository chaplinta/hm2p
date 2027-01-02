"""Helpers of ``responses/``: tests over ROIs, event-aligned averages, speed curves, place fields.

The tests have the ROI as their unit and the bootstrap of ``cell_level.py`` (mice drawn with
replacement, then ROIs within each drawn mouse; Saravanan et al. 2020. "Application of the
hierarchical bootstrap to multi-level data in neuroscience." Neurons, Behavior, Data analysis,
and Theory 3(5). PMID 33644783; preprint doi:10.1101/819334). They differ from it in speed only:
the resampled sums of every mouse are drawn once, ``n_boot`` of them, and every draw of that
mouse takes one of them at random, as ``cell_level.group_shuffle_check`` does. This holds for
statistics that are made from sums over ROIs (a mean, a ratio of two means, a share, a
difference of means), which are the ones used here.
"""

from __future__ import annotations

from itertools import combinations

import numpy as np
from scipy import ndimage
from scipy.stats import rankdata

N_BOOT = 10000


# ---------------------------------------------------------------- tests over ROIs
class Pools:
    """Resampled sums of every mouse, and draws of mice from them."""

    def __init__(self, values, animals, n_boot: int = N_BOOT, seed: int = 42):
        v = np.asarray(values, dtype=float)
        v = v[:, None] if v.ndim == 1 else v
        a = np.asarray(animals).astype(str)
        ok = np.isfinite(v).all(axis=1)
        v, a = v[ok], a[ok]
        self.rng = np.random.default_rng(seed)
        self.n_boot = n_boot
        self.mice = sorted(set(a.tolist()))
        rows = [v[a == m] for m in self.mice]
        self.size = np.array([len(r) for r in rows])
        self.total = np.array([r.sum(axis=0) for r in rows]).reshape(len(rows), v.shape[1])
        self.pool = np.zeros((len(rows), n_boot, v.shape[1]))
        for i, r in enumerate(rows):
            # counts of every ROI in every resample; the same as drawing ROIs with replacement
            w = self.rng.multinomial(len(r), np.full(len(r), 1 / len(r)), size=n_boot)
            self.pool[i] = w @ r

    def means(self, index=None) -> tuple[np.ndarray, np.ndarray]:
        """Mean over the ROIs of the mice ``index``: observed (k,) and resampled (n_boot, k)."""
        idx = np.arange(len(self.mice)) if index is None else np.asarray(index, dtype=int)
        draw = idx[self.rng.integers(0, idx.size, (self.n_boot, idx.size))]
        pick = self.rng.integers(0, self.n_boot, draw.shape)
        boot = self.pool[draw, pick].sum(axis=1) / self.size[draw].sum(axis=1)[:, None]
        return self.total[idx].sum(axis=0) / self.size[idx].sum(), boot


def two_sided(boot: np.ndarray, null: float) -> float:
    """Twice the smaller share of resampled values on either side of ``null``, capped at 1."""
    b = boot[np.isfinite(boot)]
    if b.size == 0:
        return float("nan")
    return float(min(1.0, 2 * (1 + min((b <= null).sum(), (b >= null).sum())) / (b.size + 1)))


def _result(est: float, boot: np.ndarray, null: float, p: Pools) -> dict:
    b = boot[np.isfinite(boot)]
    lo, hi = np.percentile(b, [2.5, 97.5]) if b.size else (np.nan, np.nan)
    per_mouse = p.total[:, 0] / p.size
    if p.total.shape[1] == 2:
        with np.errstate(invalid="ignore", divide="ignore"):
            per_mouse = p.total[:, 0] / p.total[:, 1]
    return {
        "est": float(est),
        "lo": float(lo),
        "hi": float(hi),
        "p": two_sided(boot, null),
        "n_rois": int(p.size.sum()),
        "n_mice": len(p.mice),
        "mice_above": int((per_mouse > null).sum()),
    }


def mean_test(values, animals, null: float = 0.0, n_boot: int = N_BOOT, seed: int = 42) -> dict:
    """Mean over ROIs against ``null``. For flags: a share against the share expected."""
    p = Pools(values, animals, n_boot, seed)
    if len(p.mice) < 2:
        raise ValueError("needs at least two mice")
    est, boot = p.means()
    return _result(est[0], boot[:, 0], null, p)


def ratio_test(a, b, animals, n_boot: int = N_BOOT, seed: int = 42) -> dict:
    """Mean over ROIs of ``a`` divided by the mean over the same ROIs of ``b``, against 1."""
    p = Pools(np.column_stack([a, b]), animals, n_boot, seed)
    if len(p.mice) < 2:
        raise ValueError("needs at least two mice")
    est, boot = p.means()
    with np.errstate(invalid="ignore", divide="ignore"):
        return _result(est[0] / est[1], boot[:, 0] / boot[:, 1], 1.0, p)


def type_test(
    values, animals, types, positive="penk", n_boot: int = N_BOOT, n_boot_shuffle: int = 1000
) -> dict:
    """Mean over the ROIs of one cell type minus that of the other; every mouse has one type.

    ``p``: mice of each type resampled, then their ROIs. ``p_shuffle``: the difference divided
    by the standard deviation of its resampled values, against the same quantity for every other
    way of giving the cell types to the mice. Both as in ``cell_level.py``. With
    ``n_boot_shuffle`` 0 the slow second test is left out and ``p_shuffle`` is NaN.
    """
    v, a, g = np.asarray(values, float), np.asarray(animals).astype(str), np.asarray(types)
    ok = np.isfinite(v)
    v, a, g = v[ok], a[ok], g[ok]
    p = Pools(v, a, n_boot)
    own = {m: g[a == m][0] for m in p.mice}
    pos = np.array([i for i, m in enumerate(p.mice) if own[m] == positive])
    neg = np.array([i for i, m in enumerate(p.mice) if own[m] != positive])
    if min(pos.size, neg.size) < 2:
        raise ValueError("each cell type needs at least two mice")
    (ea, ba), (eb, bb) = p.means(pos), p.means(neg)
    boot = ba[:, 0] - bb[:, 0]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    p_shuffle = float("nan")
    if n_boot_shuffle:
        p_shuffle = _shuffle_check(Pools(v, a, n_boot_shuffle), pos)
    return {
        "a": float(ea[0]),
        "b": float(eb[0]),
        "est": float(ea[0] - eb[0]),
        "lo": float(lo),
        "hi": float(hi),
        "p": two_sided(boot, 0.0),
        "p_shuffle": p_shuffle,
        "n_rois": [int(p.size[pos].sum()), int(p.size[neg].sum())],
        "n_mice": [int(pos.size), int(neg.size)],
    }


def _shuffle_check(s: Pools, pos: np.ndarray) -> float:
    """Share of all ways to choose as many mice that give a difference as large as ``pos``."""
    everyone = np.arange(len(s.mice))

    def z(chosen) -> float:
        x, y = np.asarray(chosen), np.setdiff1d(everyone, chosen)
        (e1, b1), (e2, b2) = s.means(x), s.means(y)
        sd = (b1[:, 0] - b2[:, 0]).std()
        return abs(float(e1[0] - e2[0])) / sd if sd > 0 else 0.0

    zs = [z(pos)] + [
        z(c) for c in combinations(range(len(s.mice)), pos.size) if c != tuple(pos.tolist())
    ]
    return float((np.array(zs) >= zs[0] - 1e-12).mean())


def group_test(a, animals_a, b, animals_b, n_boot: int = N_BOOT, seed: int = 42) -> dict:
    """Mean over one group of ROIs minus that over another group, in mice that hold both.

    The same mice are drawn for both groups, and the ROIs of each group within them.
    """
    mice = sorted(set(np.asarray(animals_a, str)) & set(np.asarray(animals_b, str)))
    out = []
    for v, m in ((a, animals_a), (b, animals_b)):
        v, m = np.asarray(v, float), np.asarray(m).astype(str)
        out.append((v, m))
    pa, pb = Pools(*out[0], n_boot, seed), Pools(*out[1], n_boot, seed + 1)
    mice = [m for m in mice if m in pa.mice and m in pb.mice]
    if len(mice) < 2:
        raise ValueError("needs at least two mice that hold both groups")
    ia = np.array([pa.mice.index(m) for m in mice])
    ib = np.array([pb.mice.index(m) for m in mice])
    rng = np.random.default_rng(seed + 2)
    draw = rng.integers(0, len(mice), (n_boot, len(mice)))
    means = []
    for p, idx in ((pa, ia), (pb, ib)):
        d = idx[draw]
        pick = rng.integers(0, n_boot, d.shape)
        means.append(p.pool[d, pick, 0].sum(axis=1) / p.size[d].sum(axis=1))
    boot = means[0] - means[1]
    ea = pa.total[ia, 0].sum() / pa.size[ia].sum()
    eb = pb.total[ib, 0].sum() / pb.size[ib].sum()
    lo, hi = np.percentile(boot, [2.5, 97.5])
    d = pa.total[ia, 0] / pa.size[ia] - pb.total[ib, 0] / pb.size[ib]
    return {
        "a": float(ea),
        "b": float(eb),
        "est": float(ea - eb),
        "lo": float(lo),
        "hi": float(hi),
        "p": two_sided(boot, 0.0),
        "n_rois": [int(pa.size[ia].sum()), int(pb.size[ib].sum())],
        "n_mice": len(mice),
        "mice_above": int((d > 0).sum()),
    }


def bh(p) -> np.ndarray:
    """Benjamini-Hochberg corrected p values; NaN stays NaN."""
    p = np.asarray(p, dtype=float)
    q = np.full(p.shape, np.nan)
    i = np.flatnonzero(np.isfinite(p))
    if i.size == 0:
        return q
    o = i[np.argsort(p[i])]
    ranked = p[o] * i.size / np.arange(1, i.size + 1)
    q[o] = np.minimum(1, np.minimum.accumulate(ranked[::-1])[::-1])
    return q


# ---------------------------------------------------------------- traces
def runs(mask) -> tuple[np.ndarray, np.ndarray]:
    """Start and end (exclusive) of each run of True."""
    d = np.diff(np.r_[0, np.asarray(mask).astype(np.int8), 0])
    return np.flatnonzero(d == 1), np.flatnonzero(d == -1)


def cond_mean(x: np.ndarray, mask: np.ndarray, min_frames: int = 1) -> np.ndarray:
    """Mean of every row of ``x`` over the frames of ``mask``; NaN with too few frames."""
    n = int(mask.sum())
    return x[:, mask].mean(axis=1) if n >= max(1, min_frames) else np.full(x.shape[0], np.nan)


def bin_means(x: np.ndarray, codes: np.ndarray, n: int, min_frames: int = 1) -> tuple:
    """Mean of every row of ``x`` (rois, frames) in each code 0..n-1; negative codes are left out.

    Returns (rois, n) means, NaN in codes with fewer than ``min_frames`` frames, and the frames
    per code.
    """
    c = np.asarray(codes)
    use = np.flatnonzero((c >= 0) & (c < n))
    onehot = np.zeros((use.size, n))
    onehot[np.arange(use.size), c[use]] = 1.0
    count = onehot.sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        m = (x[:, use] @ onehot) / count
    m[:, count < min_frames] = np.nan
    return m, count


def noise_sd(x: np.ndarray, use: np.ndarray) -> float:
    """Noise of a trace from the differences of successive frames (1.4826 x median size / sqrt 2).

    Only pairs in which both frames are in ``use`` count. NaN with fewer than 100 pairs.
    """
    u = np.asarray(use, dtype=bool)
    pair = u[1:] & u[:-1]
    if pair.sum() < 100:
        return float("nan")
    d = np.diff(np.asarray(x, dtype=float))[pair]
    return float(1.4826 * np.median(np.abs(d - np.median(d))) / np.sqrt(2))


def aligned(x: np.ndarray, t: np.ndarray, at: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """One trace read at ``at + grid`` by linear interpolation: (len(at), len(grid)).

    Rows that reach beyond the recording are NaN.
    """
    at = np.asarray(at, dtype=float)
    q = at[:, None] + np.asarray(grid)[None, :]
    out = np.interp(q.ravel(), t, x).reshape(q.shape)
    out[(q[:, 0] < t[0]) | (q[:, -1] > t[-1])] = np.nan
    return out


def decay_half_time(curve: np.ndarray, grid: np.ndarray) -> float:
    """Time from the peak of a curve until it is half-way back to zero; NaN if it never is."""
    c = np.asarray(curve, dtype=float)
    if not np.isfinite(c).any():
        return float("nan")
    k = int(np.nanargmax(c))
    below = np.flatnonzero(c[k:] <= c[k] / 2)
    if below.size == 0 or below[0] == 0:
        return float("nan")
    j = k + int(below[0])
    f = (c[j - 1] - c[k] / 2) / (c[j - 1] - c[j])
    return float(grid[j - 1] + f * (grid[j] - grid[j - 1]) - grid[k])


def isolated(onsets: np.ndarray, before: float, after: float) -> np.ndarray:
    """True for the onsets (sorted) with no other onset within the given times."""
    o = np.asarray(onsets, dtype=float)
    gap = np.diff(o)
    return np.r_[True, gap > before] & np.r_[gap > after, True] if o.size else np.zeros(0, bool)


# ---------------------------------------------------------------- behaviour
def state_changes(before: np.ndarray, after: np.ndarray, hold: int) -> np.ndarray:
    """Frames at which ``before`` has held for ``hold`` frames and ``after`` holds for ``hold``."""
    b, a = np.asarray(before, dtype=int), np.asarray(after, dtype=int)
    n = b.size
    cb, ca = np.r_[0, np.cumsum(b)], np.r_[0, np.cumsum(a)]
    i = np.arange(hold, n - hold + 1)
    return i[(cb[i] - cb[i - hold] == hold) & (ca[i + hold] - ca[i] == hold)]


def time_in_state(state: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Seconds since the present run of the same value began, for every frame."""
    s = np.asarray(state)
    start = np.r_[True, s[1:] != s[:-1]]
    first = np.maximum.accumulate(np.where(start, np.arange(s.size), 0))
    return np.asarray(t, dtype=float) - np.asarray(t, dtype=float)[first]


def rank_shift_test(x: np.ndarray, v: np.ndarray, min_shift: int) -> tuple[np.ndarray, np.ndarray]:
    """Rank correlation of every row of ``x`` with ``v``, and its p value over circular shifts.

    Every shift of ``min_shift`` samples or more either way is used. The p value is two-sided,
    measured from the mean of the shifted values. Rows that do not vary give NaN.
    """
    return shift_test(ranks_z(x), ranks_z(v[None])[0], min_shift)


def ranks_z(x: np.ndarray) -> np.ndarray:
    """Ranks of every row with mean 0 and SD 1; a row that does not vary becomes NaN."""
    r = np.apply_along_axis(rankdata, 1, x)
    r -= r.mean(axis=1, keepdims=True)
    s = r.std(axis=1, keepdims=True)
    return r / np.where(s > 0, s, np.nan)


def partial_ranks(x: np.ndarray, regressors: np.ndarray) -> np.ndarray:
    """Ranks of every row with their dependence on the ranks of the regressors taken out.

    ``regressors``: samples x k. The product of two such rows over the number of samples is the
    rank correlation with the regressors held constant. The ranks are taken first: in a sparse
    trace most samples are zero, and after a regression on the trace itself they would be ordered
    by the regressors, which makes any two traces look correlated.
    """
    z = ranks_z(x)
    held = np.nan_to_num(ranks_z(np.asarray(regressors, dtype=float).T)).T
    design = np.column_stack([np.ones(held.shape[0]), held])
    beta, *_ = np.linalg.lstsq(design, np.nan_to_num(z).T, rcond=None)
    left = z - (design @ beta).T
    s = left.std(axis=1, keepdims=True)
    return left / np.where(s > 1e-9, s, np.nan)


def shift_test(x: np.ndarray, v: np.ndarray, min_shift: int) -> tuple[np.ndarray, np.ndarray]:
    """:func:`rank_shift_test` on rows and a variable that already have mean 0 and SD 1."""
    n = v.size
    fz = np.conj(np.fft.rfft(v))
    r, p = np.full(x.shape[0], np.nan), np.full(x.shape[0], np.nan)
    keep = np.arange(min_shift, n - min_shift + 1)
    if keep.size < 20:
        return r, p
    for i, y in enumerate(x):
        if not np.isfinite(y).all():
            continue
        c = np.fft.irfft(np.fft.rfft(y) * fz, n) / n
        null = c[keep]
        r[i] = c[0]
        m = null.mean()
        p[i] = (1 + (np.abs(null - m) >= abs(c[0] - m) - 1e-12).sum()) / (1 + keep.size)
    return r, p


def rank_residual(y: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Ranks of ``y`` with their straight-line dependence on the ranks of ``v`` taken out."""
    a, b = rankdata(y), rankdata(v)
    a, b = a - a.mean(), b - b.mean()
    return a - b * (a @ b) / max(b @ b, 1e-12)


# ---------------------------------------------------------------- tuning
def circular_difference(a: float, b: float) -> float:
    """Smallest angle between two directions, 0 to 180 degrees."""
    d = abs((a - b) % 360.0)
    return float(min(d, 360.0 - d))


def field_measures(rate_map: np.ndarray, min_bins: int = 3) -> tuple[float, int]:
    """Share of the visited bins at or above half the peak, and the number of separate patches.

    Patches are bins that touch by an edge; patches under ``min_bins`` bins do not count.
    """
    m = np.asarray(rate_map, dtype=float)
    ok = np.isfinite(m)
    if not ok.any() or np.nanmax(m) <= 0:
        return float("nan"), 0
    high = ok & (np.nan_to_num(m) >= np.nanmax(m) / 2)
    lab, n = ndimage.label(high)
    sizes = np.bincount(lab.ravel())[1:] if n else np.zeros(0)
    return float(high.sum() / ok.sum()), int((sizes >= min_bins).sum())
