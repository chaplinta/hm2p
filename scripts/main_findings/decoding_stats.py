"""Population decoding of head direction: the functions of the decoding/ scripts.

Head direction is decoded from the activity of all ROIs of a recording at once. Every decoder
is fitted on training frames and applied to held-out frames; the folds are blocks of whole
light cycles (``encoding_stats.block_folds``), so that the decay of a calcium transient cannot
link a training frame to a test frame.

Bayesian   The likelihood of the activity of each ROI at each head direction is Poisson with
           the tuning curve of the ROI as its mean, the ROIs are taken as independent given
           head direction, and the posterior over head direction is the product of the
           likelihoods with a prior (``tuning_curves``, ``log_likelihood``, ``posterior``).
           The prior is flat or is the distribution of head direction at a label of the frame,
           for example the maze square the mouse is in (``label_log_prior``). The decoded
           direction is the peak of the posterior; the mean resultant length of the posterior
           says how concentrated it is (``read_posterior``).
linear     Ridge regression of the activity onto the cosine and the sine of head direction;
           the decoded direction is the angle of the predicted pair (``linear_decode``). It
           assumes no shape of the tuning curves, and its weights say which ROIs it uses.
prior      The peak of the prior alone: head direction decoded from the label of the frame
           without any activity. With the maze square as label this is the reference for how
           far head direction follows from where the mouse is.

``cv_decode`` runs one of them over the folds, with separate masks for the frames that may be
used for fitting and for testing, so that a decoder fitted with the lights on can be tested in
darkness on the same held-out frames as one fitted in darkness.

The activity must not be negative for the Bayesian decoder. Its scale matters there: an ROI
whose activity is multiplied by a constant gets a weight in the likelihood multiplied by the
same constant, so the scale has to be stated by the script that calls it. A constant common to
all ROIs changes the width of the posterior and not its peak. The linear decoder standardises
every ROI and does not depend on scale.

Zhang et al. 1998. "Interpreting neuronal population activity by reconstruction: unified
framework with application to hippocampal place cells." Journal of Neurophysiology
79(2):1017-1044. doi:10.1152/jn.1998.79.2.1017 (Bayesian reconstruction with independent
Poisson likelihoods; linear estimation as a basis-function method).

Ajabi et al. 2023. "Population dynamics of head-direction neurons during drift and
reorientation." Nature 615(7954):892-899. doi:10.1038/s41586-023-05813-2 (decoded minus actual
head direction as the measure of drift in darkness and of realignment to a visual cue).
"""

from __future__ import annotations

import numpy as np


def circ_diff(a, b) -> np.ndarray:
    """Signed difference ``a - b`` of two directions in degrees, in [-180, 180)."""
    return (np.asarray(a, dtype=float) - np.asarray(b, dtype=float) + 180.0) % 360.0 - 180.0


def abs_error(decoded, actual) -> np.ndarray:
    """Absolute angular error in degrees, 0 to 180; NaN where either direction is NaN."""
    return np.abs(circ_diff(decoded, actual))


def circ_mean_deg(a, axis=None) -> np.ndarray:
    """Circular mean in degrees, in [-180, 180); NaN values are left out."""
    r = np.deg2rad(np.asarray(a, dtype=float))
    return np.rad2deg(
        np.arctan2(np.nanmean(np.sin(r), axis=axis), np.nanmean(np.cos(r), axis=axis))
    )


def bin_centres(n_bins: int) -> np.ndarray:
    """Centres in degrees of ``n_bins`` equal bins of head direction over 0 to 360."""
    return (np.arange(n_bins) + 0.5) * 360.0 / n_bins


def bin_hd(hd_deg, n_bins: int) -> np.ndarray:
    """Bin of each head direction; -1 where it is not finite."""
    hd = np.asarray(hd_deg, dtype=float)
    out = np.full(hd.shape, -1, dtype=np.int64)
    ok = np.isfinite(hd)
    out[ok] = np.minimum((hd[ok] % 360.0 / 360.0 * n_bins).astype(np.int64), n_bins - 1)
    return out


def _circular_kernel(n_bins: int, sd_bins: float) -> np.ndarray:
    """Gaussian weights on the ring of ``n_bins``, centred on bin 0 and summing to 1."""
    d = np.minimum(np.arange(n_bins), n_bins - np.arange(n_bins)).astype(float)
    if sd_bins <= 0:
        return (d == 0).astype(float)
    w = np.exp(-0.5 * (d / sd_bins) ** 2)
    return w / w.sum()


def tuning_curves(
    x, hd_bin, n_bins: int, smooth_bins: float = 1.0, floor: float = 0.02
) -> np.ndarray:
    """Mean activity of each ROI in each bin of head direction: (rois, bins).

    The summed activity and the number of frames per bin are each smoothed over the ring with
    a Gaussian of ``smooth_bins`` standard deviation before they are divided, so that a bin
    with few frames borrows from its neighbours and one with none is filled in. Every curve
    is kept above ``floor`` times the mean activity of its ROI (and above a small positive
    number for an ROI without activity), because the Poisson likelihood needs a positive
    mean. Frames with ``hd_bin`` below 0 are left out.
    """
    x = np.asarray(x, dtype=float)
    b = np.asarray(hd_bin)
    ok = b >= 0
    onehot = np.zeros((int(ok.sum()), n_bins))
    onehot[np.arange(onehot.shape[0]), b[ok]] = 1.0
    total = x[ok].T @ onehot  # (rois, bins)
    count = onehot.sum(axis=0)
    k = np.fft.rfft(_circular_kernel(n_bins, smooth_bins))
    total = np.fft.irfft(np.fft.rfft(total, axis=1) * k[None, :], n=n_bins, axis=1)
    count = np.fft.irfft(np.fft.rfft(count) * k, n=n_bins)
    curves = total / np.maximum(count, 1e-9)[None, :]
    mean = x[ok].mean(axis=0) if ok.any() else np.zeros(x.shape[1])
    return np.maximum(curves, np.maximum(floor * mean, 1e-9)[:, None])


def log_likelihood(x, curves) -> np.ndarray:
    """Poisson log likelihood of each frame at each bin, up to a constant per frame.

    ``x`` is (frames, rois) and ``curves`` (rois, bins); the result is (frames, bins):
    the sum over ROIs of ``x * log(curve) - curve``.
    """
    x = np.asarray(x, dtype=float)
    curves = np.asarray(curves, dtype=float)
    return x @ np.log(curves) - curves.sum(axis=0)[None, :]


def posterior(loglik, log_prior=None) -> np.ndarray:
    """Posterior over the bins for each frame, each row summing to 1.

    ``log_prior`` is (bins,) or (frames, bins); without it the prior is flat.
    """
    lp = np.asarray(loglik, dtype=float)
    if log_prior is not None:
        lp = lp + np.asarray(log_prior, dtype=float)
    lp = lp - lp.max(axis=1, keepdims=True)
    p = np.exp(lp)
    return p / p.sum(axis=1, keepdims=True)


def read_posterior(post) -> dict:
    """Decoded direction and concentration of a posterior (frames, bins).

    ``peak`` is the centre of the bin with the highest posterior, ``mean`` the circular mean
    of the posterior (both in degrees, 0 to 360) and ``concentration`` its mean resultant
    length: 1 for a posterior in one bin, 0 for a flat one.
    """
    post = np.asarray(post, dtype=float)
    n_bins = post.shape[1]
    centres = np.deg2rad(bin_centres(n_bins))
    c, s = post @ np.cos(centres), post @ np.sin(centres)
    return {
        "peak": bin_centres(n_bins)[post.argmax(axis=1)],
        "mean": np.rad2deg(np.arctan2(s, c)) % 360.0,
        "concentration": np.hypot(c, s),
    }


def label_log_prior(label, hd_bin, n_labels: int, n_bins: int, add: float = 1.0) -> np.ndarray:
    """Log distribution of head direction at each label: (labels, bins).

    Counts of the frames of each label in each bin, with ``add`` added to every cell so that
    no bin has probability zero, divided by their sum per label. A label without frames gets
    the distribution over all frames. Frames with a label or a bin below 0 are left out.
    """
    label, b = np.asarray(label), np.asarray(hd_bin)
    ok = (label >= 0) & (b >= 0)
    counts = np.zeros((n_labels, n_bins))
    np.add.at(counts, (label[ok], b[ok]), 1.0)
    empty = counts.sum(axis=1) == 0
    counts[empty] = counts.sum(axis=0)[None, :]
    counts = counts + add
    return np.log(counts / counts.sum(axis=1, keepdims=True))


def ridge_fit(x, y, alpha: float) -> dict:
    """Ridge regression of ``y`` (frames, targets) on standardised ``x`` (frames, rois).

    Each ROI is centred and divided by its standard deviation over the frames given (an ROI
    that does not vary is left at zero), and ``y`` is centred. ``alpha`` is the penalty on the
    squared weights, in units of the number of frames. Returns ``weights`` (rois, targets),
    ``x_mean``, ``x_sd`` and ``y_mean``.
    """
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    mu, sd = x.mean(axis=0), x.std(axis=0)
    sd = np.where(sd > 0, sd, np.inf)
    z = (x - mu) / sd
    ym = y.mean(axis=0)
    gram = z.T @ z + alpha * x.shape[0] * np.eye(x.shape[1])
    w = np.linalg.solve(gram, z.T @ (y - ym))
    return {"weights": w, "x_mean": mu, "x_sd": sd, "y_mean": ym}


def ridge_predict(fit: dict, x) -> np.ndarray:
    """Prediction of a ``ridge_fit`` for the frames of ``x``."""
    z = (np.asarray(x, dtype=float) - fit["x_mean"]) / fit["x_sd"]
    return z @ fit["weights"] + fit["y_mean"]


def linear_decode(x_train, hd_train_deg, x_test, alpha: float) -> dict:
    """Head direction of the test frames from a ridge regression onto its cosine and sine.

    Returns ``decoded`` in degrees (0 to 360), ``length`` (length of the predicted pair: near 1
    when the prediction is confident, near 0 when it is not) and ``fit``.
    """
    r = np.deg2rad(np.asarray(hd_train_deg, dtype=float))
    fit = ridge_fit(x_train, np.column_stack([np.cos(r), np.sin(r)]), alpha)
    pred = ridge_predict(fit, x_test)
    return {
        "decoded": np.rad2deg(np.arctan2(pred[:, 1], pred[:, 0])) % 360.0,
        "length": np.hypot(pred[:, 0], pred[:, 1]),
        "fit": fit,
    }


def window_mean(x, k: int) -> np.ndarray:
    """Mean of each column of ``x`` over a window of ``k`` frames centred on each frame.

    Frames that are NaN are left out of the mean; a window without any finite frame gives NaN.
    At the two ends the window is shorter. ``k`` of 1 returns the values as they are.
    """
    x = np.asarray(x, dtype=float)
    if k <= 1:
        return x.copy()
    one = x.ndim == 1
    v = x[:, None] if one else x
    ok = np.isfinite(v)
    pad = np.zeros((1, v.shape[1]))
    csum = np.vstack([pad, np.cumsum(np.where(ok, v, 0.0), axis=0)])
    cnum = np.vstack([pad, np.cumsum(ok, axis=0)])
    lo = np.clip(np.arange(v.shape[0]) - (k - 1) // 2, 0, v.shape[0])
    hi = np.clip(np.arange(v.shape[0]) + k // 2 + 1, 0, v.shape[0])
    n = cnum[hi] - cnum[lo]
    with np.errstate(invalid="ignore", divide="ignore"):
        out = np.where(n > 0, (csum[hi] - csum[lo]) / n, np.nan)
    return out[:, 0] if one else out


def cv_decode(
    x,
    hd_deg,
    fold,
    method: str = "bayes",
    train=None,
    test=None,
    n_bins: int = 36,
    smooth_bins: float = 1.0,
    alpha: float = 1.0,
    label=None,
    n_train: int | None = None,
    seed: int = 0,
    keep_posterior: bool = False,
    gain: float = 1.0,
) -> dict:
    """Head direction of every held-out frame, decoded by a decoder fitted on the other folds.

    ``x`` is (frames, rois) and ``fold`` the fold of every frame, below 0 for frames that
    belong to none. For each fold the decoder is fitted on the frames of the other folds for
    which ``train`` is true and applied to the frames of the fold for which ``test`` is true
    (both default to all frames). Frames without a finite head direction or with activity
    that is not finite are neither used for fitting nor decoded.

    ``method``: "bayes" (Poisson likelihoods with the prior of ``label`` if given, else a
    flat prior), "linear" (ridge with penalty ``alpha``) or "prior" (the prior of ``label``
    alone, without activity). ``label`` is an integer per frame, below 0 where unknown; its
    prior is counted on the training frames of each fold. ``n_train`` draws that many training
    frames at random in each fold when there are more, to equate the amount of training data
    between conditions. ``gain`` multiplies the log likelihood of the Bayesian decoder before
    it meets the prior: the likelihood takes the ROIs as independent and their activity as
    Poisson counts, which overstates how much the activity says, so that against a prior it
    has to be weighted down (``nested_gain_decode`` chooses by how much). With a flat prior the
    gain changes the width of the posterior and not its peak.

    Returns ``decoded`` (degrees, NaN where a frame was not decoded) and ``confidence`` (the
    concentration of the posterior, or the length of the predicted pair for "linear"); with
    ``keep_posterior`` also ``posterior`` (frames, bins) for "bayes" and "prior".
    """
    if method not in ("bayes", "linear", "prior"):
        raise ValueError(f"unknown method {method!r}")
    if method == "prior" and label is None:
        raise ValueError('method "prior" needs a label')
    x = np.asarray(x, dtype=float)
    hd = np.asarray(hd_deg, dtype=float)
    fold = np.asarray(fold)
    n = hd.size
    usable = np.isfinite(hd) & np.isfinite(x).all(axis=1) & (fold >= 0)
    train = usable if train is None else usable & np.asarray(train, dtype=bool)
    test = usable if test is None else usable & np.asarray(test, dtype=bool)
    hd_bin = bin_hd(hd, n_bins)
    if label is not None:
        label = np.asarray(label)
        n_labels = int(label.max()) + 1 if (label >= 0).any() else 1
    rng = np.random.default_rng(seed)
    decoded, confidence = np.full(n, np.nan), np.full(n, np.nan)
    post_all = np.full((n, n_bins), np.nan) if keep_posterior and method != "linear" else None
    for k in np.unique(fold[fold >= 0]):
        tr = np.flatnonzero(train & (fold != k))
        te = np.flatnonzero(test & (fold == k))
        if tr.size == 0 or te.size == 0:
            continue
        if n_train is not None and tr.size > n_train:
            tr = np.sort(rng.choice(tr, n_train, replace=False))
        if method == "linear":
            r = linear_decode(x[tr], hd[tr], x[te], alpha)
            decoded[te], confidence[te] = r["decoded"], r["length"]
            continue
        log_prior = None
        if label is not None:
            table = label_log_prior(label[tr], hd_bin[tr], n_labels, n_bins)
            overall = np.log(np.exp(table).mean(axis=0))
            log_prior = np.where(
                (label[te] >= 0)[:, None], table[np.maximum(label[te], 0)], overall
            )
        if method == "prior":
            post = posterior(np.zeros((te.size, n_bins)), log_prior)
        else:
            curves = tuning_curves(x[tr], hd_bin[tr], n_bins, smooth_bins)
            post = posterior(gain * log_likelihood(x[te], curves), log_prior)
        r = read_posterior(post)
        decoded[te], confidence[te] = r["peak"], r["concentration"]
        if post_all is not None:
            post_all[te] = post
    out = {"decoded": decoded, "confidence": confidence}
    if post_all is not None:
        out["posterior"] = post_all
    return out


def median_error(decoded, actual, mask=None) -> float:
    """Median absolute angular error in degrees over the decoded frames (of ``mask`` if given)."""
    e = abs_error(decoded, actual)
    if mask is not None:
        e = e[np.asarray(mask, dtype=bool)]
    e = e[np.isfinite(e)]
    return float(np.median(e)) if e.size else float("nan")


def shift_errors(x, hd_deg, fold, shifts, **kwargs) -> np.ndarray:
    """Median error of ``cv_decode`` with head direction shifted in time against the activity.

    For each shift (in frames) head direction, and the label if one is given, is rotated by
    that many frames along the recording, which keeps the time course of the behaviour and of
    the activity and breaks the relation between them. The folds and the masks stay with the
    activity. Returns one median absolute error per shift.
    """
    hd = np.asarray(hd_deg, dtype=float)
    label = kwargs.pop("label", None)
    out = np.empty(len(shifts))
    for i, s in enumerate(shifts):
        rolled = np.roll(hd, int(s))
        lab = None if label is None else np.roll(np.asarray(label), int(s))
        d = cv_decode(x, rolled, fold, label=lab, **kwargs)
        out[i] = median_error(d["decoded"], rolled)
    return out


def _first_smallest(errors) -> int:
    """Index of the smallest error, the first among equals; 0 when none is finite.

    None is finite when the training folds hold no frame that can be decoded, as can happen
    with head direction shifted in time in a recording with many frames left out; the first
    candidate is then taken.
    """
    e = np.round(np.asarray(errors, dtype=float), 6)
    return int(np.nanargmin(e)) if np.isfinite(e).any() else 0


def choose_alpha(x, hd_deg, fold, alphas, train=None) -> float:
    """The ridge penalty of ``alphas`` with the smallest median error over the folds given.

    Meant to be called with the training frames of an outer fold only (``train``), so that
    the held-out frames of the outer fold take no part in the choice.
    """
    hd = np.asarray(hd_deg, dtype=float)
    errors = [
        median_error(
            cv_decode(x, hd, fold, method="linear", alpha=float(a), train=train, test=train)[
                "decoded"
            ],
            hd,
        )
        for a in alphas
    ]
    return float(np.asarray(alphas, dtype=float)[_first_smallest(errors)])


def nested_linear_decode(
    x, hd_deg, fold, alphas, train=None, test=None, n_train=None, seed=0
) -> dict:
    """``cv_decode`` with the linear decoder, the ridge penalty chosen inside the training folds.

    For each held-out fold the penalty is chosen by ``choose_alpha`` over the other folds, from
    training frames only, and the decoder with that penalty is applied to the held-out fold.
    Returns ``decoded``, ``confidence`` and ``alpha`` (the penalty of each fold, in the order
    of the fold numbers).
    """
    hd = np.asarray(hd_deg, dtype=float)
    fold = np.asarray(fold)
    tr_all = np.ones(hd.size, dtype=bool) if train is None else np.asarray(train, dtype=bool)
    te_all = np.ones(hd.size, dtype=bool) if test is None else np.asarray(test, dtype=bool)
    decoded, confidence, chosen = np.full(hd.size, np.nan), np.full(hd.size, np.nan), []
    for k in np.unique(fold[fold >= 0]):
        alpha = choose_alpha(x, hd, fold, alphas, train=tr_all & (fold != k))
        r = cv_decode(
            x,
            hd,
            fold,
            method="linear",
            alpha=alpha,
            train=tr_all,
            test=te_all & (fold == k),
            n_train=n_train,
            seed=seed,
        )
        done = np.isfinite(r["decoded"])
        decoded[done], confidence[done] = r["decoded"][done], r["confidence"][done]
        chosen.append(alpha)
    return {"decoded": decoded, "confidence": confidence, "alpha": np.array(chosen)}


def roi_contribution(x, hd_bin, curves) -> np.ndarray:
    """What each ROI adds to the log posterior of the actual head direction, per frame.

    For ROI i with tuning curve f and activity x in a frame with head direction in bin b, the
    Poisson log likelihood is ``x log f(b) - f(b)``. The contribution is its value at the
    actual bin minus its mean over all bins, averaged over the frames: positive when the ROI
    favours the actual direction, zero for a flat tuning curve. In nats per frame. Frames
    with ``hd_bin`` below 0 are left out.
    """
    x, curves = np.asarray(x, dtype=float), np.asarray(curves, dtype=float)
    b = np.asarray(hd_bin)
    ok = b >= 0
    logf = np.log(curves)
    at = logf[:, b[ok]].T  # (frames, rois)
    f_at = curves[:, b[ok]].T
    gain = x[ok] * (at - logf.mean(axis=1)[None, :]) - (f_at - curves.mean(axis=1)[None, :])
    return gain.mean(axis=0) if ok.any() else np.zeros(curves.shape[0])


def top_share(values, share: float = 0.1) -> float:
    """Share of the summed positive values that the largest ``share`` of the values hold."""
    v = np.sort(np.maximum(np.asarray(values, dtype=float), 0.0))[::-1]
    total = v.sum()
    if v.size == 0 or total <= 0:
        return float("nan")
    return float(v[: max(1, int(round(share * v.size)))].sum() / total)


def cv_decode_dropping(
    x,
    hd_deg,
    fold,
    fractions,
    n_bins: int = 36,
    smooth_bins: float = 1.0,
    repeats: int = 20,
    seed: int = 0,
) -> dict:
    """Bayesian decoding with the ROIs that contribute most taken out.

    In each fold the tuning curves and the contribution of every ROI (``roi_contribution``)
    are taken from the training frames. For each fraction the ROIs with the largest
    contributions are removed, that fraction of all ROIs, and the held-out frames are decoded
    from the rest; for comparison the same number of ROIs chosen at random is removed,
    ``repeats`` times. Because the ranking uses training frames only, the held-out error is
    not biased by it.

    Returns ``error_top`` and ``error_random`` (median absolute error for each fraction; the
    second is the mean over the repeats), ``error_all`` (no ROI removed) and ``contribution``
    (rois, mean over the folds).
    """
    x = np.asarray(x, dtype=float)
    hd = np.asarray(hd_deg, dtype=float)
    fold = np.asarray(fold)
    usable = np.isfinite(hd) & np.isfinite(x).all(axis=1) & (fold >= 0)
    hd_bin = bin_hd(hd, n_bins)
    n_rois = x.shape[1]
    rng = np.random.default_rng(seed)
    fractions = [float(f) for f in fractions]
    top = {f: np.full(hd.size, np.nan) for f in fractions}
    rand = {f: np.full((repeats, hd.size), np.nan) for f in fractions}
    full = np.full(hd.size, np.nan)
    contributions = []
    centres = bin_centres(n_bins)
    for k in np.unique(fold[fold >= 0]):
        tr, te = np.flatnonzero(usable & (fold != k)), np.flatnonzero(usable & (fold == k))
        if tr.size == 0 or te.size == 0:
            continue
        curves = tuning_curves(x[tr], hd_bin[tr], n_bins, smooth_bins)
        contribution = roi_contribution(x[tr], hd_bin[tr], curves)
        contributions.append(contribution)
        order = np.argsort(-contribution)
        logf, total = np.log(curves), curves

        def decode(keep, te=te, logf=logf, total=total):
            ll = x[te][:, keep] @ logf[keep] - total[keep].sum(axis=0)[None, :]
            return centres[ll.argmax(axis=1)]

        full[te] = decode(np.arange(n_rois))
        for f in fractions:
            m = min(n_rois - 1, int(round(f * n_rois)))
            top[f][te] = decode(np.sort(order[m:]))
            for r in range(repeats):
                rand[f][r, te] = decode(np.sort(rng.permutation(n_rois)[m:]))
    return {
        "error_all": median_error(full, hd),
        "error_top": {f: median_error(top[f], hd) for f in fractions},
        "error_random": {
            f: float(np.mean([median_error(rand[f][r], hd) for r in range(repeats)]))
            if repeats
            else float("nan")
            for f in fractions
        },
        "contribution": np.mean(contributions, axis=0)
        if contributions
        else np.full(n_rois, np.nan),
    }


def matched_n_train(fold, masks) -> int:
    """The largest number of training frames that every mask has in every fold.

    For each fold the training frames of a mask are its frames in the other folds; the result
    is the smallest such count over the folds and the masks, to be passed as ``n_train`` so
    that decoders fitted on different sets of frames have the same amount of training data.
    """
    fold = np.asarray(fold)
    counts = [
        int((np.asarray(m, dtype=bool) & (fold >= 0) & (fold != k)).sum())
        for k in np.unique(fold[fold >= 0])
        for m in masks
    ]
    return min(counts) if counts else 0


def since_switch(t, light) -> tuple[np.ndarray, np.ndarray]:
    """Time since the last switch of the lights, and the number of the light cycle, per frame.

    A light cycle is one stretch of lights on or off. In the first cycle the time is counted
    from the first frame, which is not a switch; its cycle number is 0.
    """
    t = np.asarray(t, dtype=float)
    cycle = np.cumsum(np.r_[0, np.abs(np.diff(np.asarray(light).astype(np.int8)))]).astype(
        np.int64
    )
    start = np.r_[0, np.flatnonzero(np.diff(cycle) != 0) + 1]
    return t - t[start][cycle], cycle


def binned_median(values, x, edges) -> np.ndarray:
    """Median of the finite ``values`` whose ``x`` falls in each bin of ``edges``; NaN if none."""
    values, x = np.asarray(values, dtype=float), np.asarray(x, dtype=float)
    out = np.full(len(edges) - 1, np.nan)
    which = np.digitize(x, edges) - 1
    for i in range(len(edges) - 1):
        v = values[(which == i) & np.isfinite(values)]
        if v.size:
            out[i] = np.median(v)
    return out


def drift_coherence(
    signed_error,
    cycle,
    time_in_cycle,
    window=(20.0, 60.0),
    chunk_s: float = 2.0,
    min_frames: int = 10,
) -> dict:
    """Whether the decoding error has an offset that is specific to a light cycle.

    Within ``window`` (seconds since the switch) the frames of every cycle are split into
    alternating chunks of ``chunk_s``; the circular mean of the signed error is taken over the
    even chunks (A) and over the odd chunks (B). If the represented direction has rotated as a
    whole during a cycle, A and B of that cycle agree with each other more than A of one cycle
    agrees with B of another: ``delta`` is the mean of cos(A - B) within cycles minus that
    between different cycles. It is near zero when the error has no offset or the same offset
    in every cycle. Also returns ``same``, ``other``, ``n_cycles`` and ``abs_offset`` (median
    over cycles of the absolute circular mean of the error in the window, in degrees).
    Cycles with fewer than ``min_frames`` finite frames in either half are left out.
    """
    e = np.asarray(signed_error, dtype=float)
    cycle, tc = np.asarray(cycle), np.asarray(time_in_cycle, dtype=float)
    ok = np.isfinite(e) & (tc >= window[0]) & (tc < window[1])
    half = np.floor((tc - window[0]) / chunk_s).astype(np.int64) % 2
    a, b, whole = [], [], []
    for c in np.unique(cycle[ok]):
        m = ok & (cycle == c)
        if (m & (half == 0)).sum() < min_frames or (m & (half == 1)).sum() < min_frames:
            continue
        a.append(circ_mean_deg(e[m & (half == 0)]))
        b.append(circ_mean_deg(e[m & (half == 1)]))
        whole.append(circ_mean_deg(e[m]))
    a, b = np.deg2rad(np.array(a)), np.deg2rad(np.array(b))
    n = a.size
    if n < 3:
        return {
            "delta": float("nan"),
            "same": float("nan"),
            "other": float("nan"),
            "n_cycles": int(n),
            "abs_offset": float("nan"),
        }
    agree = np.cos(a[:, None] - b[None, :])
    same = float(np.trace(agree) / n)
    other = float((agree.sum() - np.trace(agree)) / (n * (n - 1)))
    return {
        "delta": same - other,
        "same": same,
        "other": other,
        "n_cycles": int(n),
        "abs_offset": float(np.median(np.abs(whole))),
    }


def nested_gain_decode(
    x, hd_deg, fold, label, gains, n_bins: int = 36, smooth_bins: float = 1.0
) -> dict:
    """Bayesian decoding with a prior from ``label``, the weight of the likelihood chosen in training.

    For each held-out fold the gain of the log likelihood is chosen from ``gains`` by the
    median error over the other folds (the smallest gain among equals), and the decoder with
    that gain is applied to the held-out fold. A gain of 0 is the prior alone, so the result
    cannot be worse than the prior alone except by what the choice costs on held-out data;
    how far it is better says what the activity adds to the label.

    Returns ``decoded``, ``confidence`` and ``gain`` (the gain of each fold).
    """
    hd = np.asarray(hd_deg, dtype=float)
    fold = np.asarray(fold)
    decoded, confidence, chosen = np.full(hd.size, np.nan), np.full(hd.size, np.nan), []
    kw = dict(label=label, n_bins=n_bins, smooth_bins=smooth_bins)
    for k in np.unique(fold[fold >= 0]):
        inner = fold != k
        errors = [
            median_error(
                cv_decode(x, hd, fold, train=inner, test=inner, gain=float(g), **kw)["decoded"], hd
            )
            for g in gains
        ]
        best = float(np.asarray(gains, dtype=float)[_first_smallest(errors)])
        r = cv_decode(x, hd, fold, test=fold == k, gain=best, **kw)
        done = np.isfinite(r["decoded"])
        decoded[done], confidence[done] = r["decoded"][done], r["confidence"][done]
        chosen.append(best)
    return {"decoded": decoded, "confidence": confidence, "gain": np.array(chosen)}
