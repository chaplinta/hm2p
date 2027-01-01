"""Soma and dendrite ROIs of one neuron, found from the timing of their calcium transients.

A back-propagating action potential, or a burst of them, raises calcium in the soma and in the
dendrites of the same neuron within a few milliseconds, so the transients of a dendrite ROI
that belongs to an imaged soma start together with those of that soma. The functions here

- pair the transient onsets of two ROIs (:func:`match_events`) and count the pairs against what
  the slow course of the two event rates alone produces (:func:`coincidence`, with onsets
  redrawn inside windows of a few seconds, the interval jitter of Amarasingham et al. 2012);
- pick for each dendrite the soma with whose transients most of its own are paired
  (:func:`passes`, :func:`select_pairs`);
- measure how far the trace of one ROI rises at the unpaired transients of the other
  (:func:`response_sd`), so that a transient below the detection threshold is not counted as
  absent;
- test whether two classes of transients of one ROI, those with and those without a transient
  in its partner, occur at the same head directions or places (:func:`permuted_counts`,
  :func:`total_variation`, :func:`preferred_direction`).

Transients that occur in soma and dendrite together, in the soma alone or in the dendrite alone
are the three classes of Francioni et al. 2019 and Beaulieu-Laroche et al. 2019, who imaged soma
and apical dendrite of layer 5 neurons in two planes. Here both lie in one plane, and which
dendrite belongs to which soma is not known beforehand.

Onset times are those of ``hm2p.calcium.transients``; they are not corrected for where in the
frame an ROI is scanned, which is up to one frame period (0.1 s).

Amarasingham A, Harrison MT, Hatsopoulos NG, Geman S. 2012. "Conditional modeling and the
jitter method of spike resampling." Journal of Neurophysiology 107(2):517-531.
doi:10.1152/jn.00633.2011

Francioni V, Padamsey Z, Rochefort NL. 2019. "High and asymmetric somato-dendritic coupling of
V1 layer 5 neurons independent of visual stimulation and locomotion." eLife 8:e49145.
doi:10.7554/eLife.49145

Beaulieu-Laroche L, Toloza EHS, Brown NJ, Harnett MT. 2019. "Widespread and Highly Correlated
Somato-dendritic Activity in Cortical Layer 5 Neurons." Neuron 103(2):235-241.e4.
doi:10.1016/j.neuron.2019.05.014
"""

from __future__ import annotations

import warnings

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.stats import spearmanr

WINDOW_S = 0.3  # onsets of two ROIs no further apart than this are one event
JITTER_S = 5.0  # width of the windows inside which surrogate onsets are redrawn
N_SURR = 1000
MIN_EVENTS = 10  # transients per ROI for a pair to be considered
MIN_FRAC = 0.5  # share of the transients of the dendrite that must be paired with the soma's
ALPHA = 0.001  # with N_SURR = 1000: no surrogate reaches the observed count
RESPONSE_SD = 3.0  # rise of the partner trace, in noise SDs, that counts as a response
MIN_CLASS_EVENTS = 15  # transients of each class for their tuning to be compared
N_PERM = 2000


def _nearest(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Index of the value of sorted ``b`` nearest to each value of ``a``."""
    j = np.searchsorted(b, a)
    lo, hi = np.clip(j - 1, 0, b.size - 1), np.clip(j, 0, b.size - 1)
    return np.where(np.abs(a - b[lo]) <= np.abs(b[hi] - a), lo, hi)


def match_events(a, b, window: float = WINDOW_S) -> tuple[np.ndarray, np.ndarray]:
    """Pair the onsets of two ROIs: indices ``(ia, ib)`` of the paired events.

    An event of ``a`` and one of ``b`` are paired when each is the other's nearest event and
    they are no more than ``window`` apart, so an event has at most one partner. Both inputs
    are sorted times.
    """
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if a.size == 0 or b.size == 0:
        return np.zeros(0, dtype=int), np.zeros(0, dtype=int)
    to_b, to_a = _nearest(a, b), _nearest(b, a)
    ia = np.flatnonzero((to_a[to_b] == np.arange(a.size)) & (np.abs(a - b[to_b]) <= window))
    return ia, to_b[ia]


def partner_counts(a, b_rows, window: float = WINDOW_S) -> np.ndarray:
    """For each row of ``b_rows``, how many events of ``a`` have an event of that row within
    ``window``.

    ``b_rows`` is (n_rows, n_events): one set of event times per row, in any order.
    """
    a = np.asarray(a, dtype=float)
    rows = np.atleast_2d(np.asarray(b_rows, dtype=float))
    if a.size == 0 or rows.shape[1] == 0:
        return np.zeros(rows.shape[0], dtype=int)
    rows = np.sort(rows, axis=1)
    # every row is moved to its own stretch of the time axis, so one search serves all rows
    span = max(rows.max(), a.max()) - min(rows.min(), a.min()) + 4 * window + 1.0
    shift = np.arange(rows.shape[0])[:, None] * span
    flat = (rows + shift).ravel()
    first = np.searchsorted(flat, (a[None, :] - window + shift).ravel(), "left")
    last = np.searchsorted(flat, (a[None, :] + window + shift).ravel(), "right")
    return (last > first).reshape(rows.shape[0], a.size).sum(axis=1)


def interval_jitter(times, width: float, n: int, rng: np.random.Generator) -> np.ndarray:
    """``n`` surrogate copies of a set of event times, shape (n, n_events), each row sorted.

    The time axis is cut into windows of ``width`` from 0, and every event is redrawn uniformly
    inside its own window. The number of events in each window, and so the course of the event
    rate over times longer than ``width``, is that of the data; timing finer than ``width`` is
    lost (interval jitter, Amarasingham et al. 2012).
    """
    t = np.asarray(times, dtype=float)
    start = np.floor(t / width) * width
    return np.sort(start[None, :] + rng.random((n, t.size)) * width, axis=1)


def coincidence(a, b, window: float = WINDOW_S, b_surrogates=None) -> dict:
    """How far the events of two ROIs coincide.

    ``n_joint`` is the number of paired events (:func:`match_events`); ``frac_a`` and
    ``frac_b`` are its share of the events of each ROI, and ``jaccard`` its share of all
    events, a pair counted once. ``lag_median`` and ``lag_iqr`` describe the onset of ``b``
    minus that of ``a`` over the paired events.

    With ``b_surrogates`` (rows of jittered times of ``b``, :func:`interval_jitter`) the number
    of events of ``a`` that have an event of ``b`` within ``window`` is compared with the same
    count in each surrogate: ``expected`` is the mean over surrogates, ``z`` the observed count
    minus that mean over the standard deviation of the surrogates, and ``p`` the share of
    surrogates with a count at least as large, the data counted among them (one-sided).
    """
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    ia, ib = match_events(a, b, window)
    lag = b[ib] - a[ia]
    q = np.percentile(lag, [25, 50, 75]) if lag.size else np.full(3, np.nan)
    out = {
        "n_a": int(a.size),
        "n_b": int(b.size),
        "n_joint": int(ia.size),
        "frac_a": ia.size / a.size if a.size else np.nan,
        "frac_b": ia.size / b.size if b.size else np.nan,
        "jaccard": ia.size / (a.size + b.size - ia.size) if a.size + b.size else np.nan,
        "lag_median": float(q[1]),
        "lag_iqr": float(q[2] - q[0]),
    }
    if b_surrogates is not None:
        observed = int(partner_counts(a, b[None, :], window)[0])
        null = partner_counts(a, b_surrogates, window)
        sd = float(null.std())
        out["expected"] = float(null.mean())
        out["z"] = (observed - out["expected"]) / sd if sd > 0 else np.nan
        out["p"] = float((1 + (null >= observed).sum()) / (1 + null.size))
    return out


def passes(
    n_soma,
    n_dend,
    frac_dend,
    p,
    min_events: int = MIN_EVENTS,
    min_frac: float = MIN_FRAC,
    alpha: float = ALPHA,
) -> np.ndarray:
    """Whether a soma and a dendrite ROI meet the criteria for one neuron.

    Both have ``min_events`` transients or more, at least ``min_frac`` of the transients of the
    dendrite are paired with one of the soma, and the jitter test gives ``p`` of ``alpha`` or
    less. A value that is not finite fails its criterion.

    The share of the transients of the soma that are paired is not a criterion. In the 23
    recordings (2027-01-01) the largest share of a dendrite's transients paired with any soma
    has two modes, below 0.3 and above 0.8, with fewest dendrites between 0.5 and 0.7; among
    the dendrites of the upper mode the share of the soma's transients that are paired ranges
    from 0.2 to 0.8, as when a part of the somatic transients does not reach the dendrite
    (Francioni et al. 2019). A criterion on the soma's share would leave such pairs out and
    would set the share of soma-only transients that is to be measured.
    """
    with np.errstate(invalid="ignore"):
        return (
            (np.asarray(n_soma) >= min_events)
            & (np.asarray(n_dend) >= min_events)
            & (np.asarray(frac_dend, dtype=float) >= min_frac)
            & (np.asarray(p, dtype=float) <= alpha)
        )


def select_pairs(dend, score, ok) -> np.ndarray:
    """For each dendrite, its row with the highest ``score`` among the rows with ``ok``.

    A dendrite is given to one soma at most; a soma can have several dendrites. ``dend`` is a
    label per row that is unique to a dendrite ROI across recordings. Returns a boolean mask
    over the rows. Of equal scores the first row is taken.
    """
    dend, score = np.asarray(dend), np.asarray(score, dtype=float)
    ok = np.asarray(ok, dtype=bool)
    chosen = np.zeros(dend.size, dtype=bool)
    for d in np.unique(dend[ok]):
        rows = np.flatnonzero(ok & (dend == d))
        chosen[rows[np.argmax(score[rows])]] = True
    return chosen


def response_sd(
    trace,
    noise_sd: float,
    frames,
    fps: float,
    peak_s: tuple[float, float] = (-0.2, 0.5),
    base_s: tuple[float, float] = (-1.3, -0.3),
) -> np.ndarray:
    """Rise of a dF/F trace around given frames, in units of its noise SD.

    The trace is smoothed with a Gaussian of one frame, as in the transient detector. For each
    frame the value is the largest smoothed value in the window ``peak_s`` (seconds from the
    frame) minus the median over the window ``base_s``, divided by ``noise_sd``. NaN where a
    window reaches beyond the trace or holds no finite value.
    """
    s = gaussian_filter1d(np.asarray(trace, dtype=float), 1.0, mode="nearest")
    f = np.asarray(frames, dtype=int)
    peak = np.arange(round(peak_s[0] * fps), round(peak_s[1] * fps) + 1)
    base = np.arange(round(base_s[0] * fps), round(base_s[1] * fps) + 1)
    out = np.full(f.size, np.nan)
    ok = (f + min(peak[0], base[0]) >= 0) & (f + max(peak[-1], base[-1]) < s.size)
    if not ok.any() or not noise_sd > 0:
        return out
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # a window without a finite value
        top = np.nanmax(s[f[ok, None] + peak[None, :]], axis=1)
        rest = np.nanmedian(s[f[ok, None] + base[None, :]], axis=1)
    out[ok] = (top - rest) / noise_sd
    return out


def permuted_counts(
    bins, is_a, n_bins: int, strata=None, n_perm: int = 2000, rng: np.random.Generator = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Events per bin of two classes of events, and of class ``a`` with the classes shuffled.

    ``bins`` is the bin of each event (head-direction sector or maze square at its onset) and
    ``is_a`` its class. In each of ``n_perm`` shuffles the class labels are permuted among the
    events, within each value of ``strata`` when that is given (for example lights on and
    off), so that every shuffle has the same number of events of each class in each stratum
    as the data. If the two classes have the same tuning, the data are one such shuffle.

    Returns ``(count_a, count_b, null_a)``: the counts per bin of each class, shapes
    (n_bins,), and of class ``a`` in every shuffle, shape (n_perm, n_bins). The counts of
    class ``b`` in a shuffle are ``count_a + count_b - null_a``.
    """
    bins, is_a = np.asarray(bins, dtype=int), np.asarray(is_a, dtype=bool)
    rng = np.random.default_rng(0) if rng is None else rng
    strata = np.zeros(bins.size, dtype=int) if strata is None else np.asarray(strata)
    one_hot = np.zeros((bins.size, n_bins))
    one_hot[np.arange(bins.size), bins] = 1.0
    labels = np.tile(is_a.astype(float), (n_perm, 1))
    for s in np.unique(strata):
        idx = np.flatnonzero(strata == s)
        labels[:, idx] = rng.permuted(labels[:, idx], axis=1)
    return is_a.astype(float) @ one_hot, (~is_a).astype(float) @ one_hot, labels @ one_hot


def total_variation(count_a, count_b) -> np.ndarray:
    """Half the summed absolute difference of two histograms, each divided by its total.

    0 when the two classes are spread over the bins in the same proportions, 1 when no bin
    holds events of both. Works along the last axis; NaN where a histogram is empty.
    """
    a, b = np.asarray(count_a, dtype=float), np.asarray(count_b, dtype=float)
    with np.errstate(invalid="ignore", divide="ignore"):
        pa = a / a.sum(axis=-1, keepdims=True)
        pb = b / b.sum(axis=-1, keepdims=True)
    return 0.5 * np.abs(pa - pb).sum(axis=-1)


def preferred_direction(counts, occupancy_s) -> np.ndarray:
    """Preferred head direction, in degrees, of events counted in equal sectors of the circle.

    The direction of the mean vector of the event rate per sector (count over the time spent
    in the sector), with sector ``i`` of ``n`` centred on ``(i + 0.5) * 360 / n``. Sectors in
    which no time was spent are left out. Works along the last axis.
    """
    c, occ = np.asarray(counts, dtype=float), np.asarray(occupancy_s, dtype=float)
    n = c.shape[-1]
    rate = np.where(occ > 0, c / np.where(occ > 0, occ, 1.0), 0.0)
    angle = np.radians((np.arange(n) + 0.5) * 360.0 / n)
    return np.degrees(np.angle((rate * np.exp(1j * angle)).sum(axis=-1))) % 360.0


def circular_difference(a_deg, b_deg) -> np.ndarray:
    """Absolute difference of two directions the short way round, 0 to 180 degrees."""
    d = np.asarray(a_deg, dtype=float) - np.asarray(b_deg, dtype=float)
    return np.abs((d + 180.0) % 360.0 - 180.0)


def alignment(count_a, count_b, occupancy_s) -> np.ndarray:
    """How far the transients of class ``a`` lie at the preferred direction of class ``b``.

    The mean, over the transients of class ``a``, of the cosine of the angle between the centre
    of their head-direction sector and the preferred direction of class ``b``
    (:func:`preferred_direction`): 1 when all lie in that direction, 0 when they are unrelated
    to it, negative when they lie opposite. Works along the last axis.
    """
    a = np.asarray(count_a, dtype=float)
    n = a.shape[-1]
    centre = (np.arange(n) + 0.5) * 360.0 / n
    away = np.radians(centre - np.asarray(preferred_direction(count_b, occupancy_s))[..., None])
    with np.errstate(invalid="ignore", divide="ignore"):
        return (a * np.cos(away)).sum(axis=-1) / a.sum(axis=-1)


def pooled_permutation(observed, null, weights) -> dict:
    """A statistic averaged over ROIs, against the same average in each shuffle.

    ``observed`` has one value per ROI, ``null`` the values of its shuffles, shape
    (n_rois, n_perm), and ``weights`` the weight of each ROI in the average (here its number of
    dendrite-only transients). Shuffle ``i`` of every ROI is combined into one pooled shuffle,
    which is valid because the ROIs are shuffled independently of each other. For ROIs with too
    few transients of a class to be tested one by one.

    Returns ``est`` (weighted mean of the data), ``null_mean`` and ``null_sd`` of the pooled
    shuffles, ``p_greater`` and ``p_less`` (share of pooled shuffles at least as large, and at
    least as small, the data included), ``p`` (twice the smaller, at most 1) and ``n`` ROIs.
    """
    obs, w = np.asarray(observed, dtype=float), np.asarray(weights, dtype=float)
    null = np.atleast_2d(np.asarray(null, dtype=float))
    est = float((w * obs).sum() / w.sum())
    pooled = (w[:, None] * null).sum(axis=0) / w.sum()
    greater = float((1 + (pooled >= est - 1e-12).sum()) / (1 + pooled.size))
    less = float((1 + (pooled <= est + 1e-12).sum()) / (1 + pooled.size))
    return {
        "est": est,
        "null_mean": float(pooled.mean()),
        "null_sd": float(pooled.std()),
        "p_greater": greater,
        "p_less": less,
        "p": min(1.0, 2 * min(greater, less)),
        "n": int(obs.size),
    }


def permutation_p(observed: float, null) -> float:
    """Share of the shuffles with a value at least as large as the data, the data included."""
    null = np.asarray(null, dtype=float)
    null = null[np.isfinite(null)]
    return float((1 + (null >= observed - 1e-12).sum()) / (1 + null.size))


def event_classes(joint, partner_sd, source: str, min_sd: float = RESPONSE_SD) -> np.ndarray:
    """Class of each transient of one ROI of a pair.

    ``joint`` says whether the transient is paired with one of the other ROI, ``partner_sd``
    how far the trace of the other ROI rises at it (:func:`response_sd`) and ``source`` is
    ``"soma"`` or ``"dend"``. A paired transient is ``joint``. An unpaired one is
    ``<source>_sub`` when the other trace rises by ``min_sd`` or more (a transient there below
    the detection threshold), ``<source>_only`` when it does not, and ``unknown`` when the
    rise could not be measured.
    """
    rise = np.asarray(partner_sd, dtype=float)
    with np.errstate(invalid="ignore"):
        alone = np.where(rise >= min_sd, f"{source}_sub", f"{source}_only")
    alone = np.where(np.isfinite(rise), alone, "unknown")
    return np.where(np.asarray(joint, dtype=bool), "joint", alone)


def compare_classes(
    bins,
    is_a,
    n_bins: int,
    strata=None,
    rng: np.random.Generator = None,
    occupancy_s=None,
    n_perm: int = N_PERM,
    min_events: int = MIN_CLASS_EVENTS,
    min_a: int | None = None,
    keep_shuffles: bool = False,
) -> dict:
    """Whether two classes of transients of one ROI are spread over the bins alike.

    ``bins`` is the head-direction sector or maze square at the onset of each transient and
    ``is_a`` its class (true: class ``a``, here the dendrite-only transients; false: the joint
    ones). Returns an empty dict when class ``b`` has fewer than ``min_events`` transients or
    class ``a`` fewer than ``min_a`` (``min_events`` when not given). With one or a few
    transients of class ``a`` the values of one ROI say little; they are meant to be pooled
    over ROIs (:func:`pooled_permutation`), for which ``keep_shuffles`` adds the value of
    every shuffle as ``tv_shuffles`` and ``align_shuffles``.

    ``tv`` is the total variation distance between the histograms of the two classes,
    ``tv_null`` its mean over ``n_perm`` shuffles of the class labels (within ``strata``),
    ``z`` the distance minus that mean over the standard deviation of the shuffles and ``p``
    the share of shuffles with a distance at least as large. Two sets of transients drawn from
    one tuning curve still differ by sampling, so ``tv`` is read against ``tv_null``.

    With ``occupancy_s`` (time spent in each sector; head direction only): ``pd_a`` and
    ``pd_b``, the preferred direction of each class, ``dpd`` their difference, ``dpd_null``
    the median difference in the shuffles and ``p_dpd`` the share of shuffles with a difference
    at least as large; ``rho`` is the rank correlation of the two rate curves over the
    sectors, given as a description of their likeness; ``align`` is :func:`alignment` of
    class ``a`` with the preferred direction of class ``b`` and ``align_null`` its mean over
    the shuffles.
    """
    is_a = np.asarray(is_a, dtype=bool)
    need_a = min_events if min_a is None else min_a
    if int(is_a.sum()) < need_a or int((~is_a).sum()) < min_events:
        return {}
    a, b, null_a = permuted_counts(bins, is_a, n_bins, strata, n_perm, rng)
    null_b = a + b - null_a
    tv, null = float(total_variation(a, b)), total_variation(null_a, null_b)
    sd = float(null.std())
    out = {
        "n_a": int(is_a.sum()),
        "n_b": int((~is_a).sum()),
        "tv": tv,
        "tv_null": float(null.mean()),
        "z": (tv - float(null.mean())) / sd if sd > 0 else np.nan,
        "p": permutation_p(tv, null),
    }
    if keep_shuffles:
        out["tv_shuffles"] = null
    if occupancy_s is not None:
        occ = np.asarray(occupancy_s, dtype=float)
        pd_a, pd_b = preferred_direction(a, occ), preferred_direction(b, occ)
        d = float(circular_difference(pd_a, pd_b))
        d_null = circular_difference(
            preferred_direction(null_a, occ), preferred_direction(null_b, occ)
        )
        seen = occ > 0
        out.update(
            pd_a=float(pd_a),
            pd_b=float(pd_b),
            dpd=d,
            dpd_null=float(np.median(d_null)),
            p_dpd=permutation_p(d, d_null),
            rho=float(spearmanr(a[seen] / occ[seen], b[seen] / occ[seen])[0]),
        )
        align_null = alignment(null_a, null_b, occ)
        out.update(align=float(alignment(a, b, occ)), align_null=float(align_null.mean()))
        if keep_shuffles:
            out["align_shuffles"] = align_null
    return out
