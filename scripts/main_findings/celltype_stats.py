"""Properties of the activity of one ROI that need no behaviour (celltype/basic.py).

Each is a plain descriptive number. Measures of timing and of shape are preferred to measures
of size: the height of a calcium event and the estimated spike rate depend on the background
correction of each ROI and cannot be compared between cells.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import rankdata


def interval_cv(onsets_s, min_events: int = 6) -> float:
    """Spread of the intervals between events: their standard deviation over their mean.

    About 1 for events at random times, above 1 when events come in bursts with long gaps,
    below 1 when they are evenly spaced. NaN with fewer than ``min_events`` events.
    """
    t = np.sort(np.asarray(onsets_s, dtype=float))
    if t.size < min_events:
        return float("nan")
    d = np.diff(t)
    return float(d.std() / d.mean()) if d.mean() > 0 else float("nan")


def near_share(onsets_s, within_s: float, min_events: int = 6) -> float:
    """Share of events that start within ``within_s`` of the start of the previous event."""
    t = np.sort(np.asarray(onsets_s, dtype=float))
    if t.size < min_events:
        return float("nan")
    return float((np.diff(t) <= within_s).mean())


def fano(counts) -> float:
    """Variance over mean of counts per time bin: 1 for a steady random rate, more for bursts."""
    c = np.asarray(counts, dtype=float)
    return float(c.var() / c.mean()) if c.size and c.mean() > 0 else float("nan")


def top_share(x, share: float = 0.1) -> float:
    """Share of the summed activity that falls in the most active ``share`` of the samples.

    ``share`` itself for a constant signal, close to 1 when the activity is confined to a few
    samples. NaN for a signal without activity.
    """
    v = np.sort(np.asarray(x, dtype=float))[::-1]
    total = v.sum()
    if v.size == 0 or total <= 0:
        return float("nan")
    return float(v[: max(1, int(round(share * v.size)))].sum() / total)


def autocorr_at(x, lag: int) -> float:
    """Rank correlation of a series with itself ``lag`` samples later; NaN if it cannot be had."""
    v = np.asarray(x, dtype=float)
    if lag < 1 or v.size <= lag + 2:
        return float("nan")
    a, b = rankdata(v[:-lag]), rankdata(v[lag:])
    if np.ptp(a) == 0 or np.ptp(b) == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def coupling(x: np.ndarray) -> np.ndarray:
    """Rank correlation of each row of ``x`` (rois, bins) with the mean of the other rows.

    The other rows are each divided by their own mean first, so that no ROI dominates the
    mean. NaN with fewer than three rows and for a row that does not vary.
    """
    x = np.asarray(x, dtype=float)
    n = x.shape[0]
    out = np.full(n, np.nan)
    if n < 3:
        return out
    mean = x.mean(axis=1, keepdims=True)
    z = x / np.where(mean > 0, mean, np.nan)
    total, count = np.nansum(z, axis=0), np.isfinite(z).sum(axis=0)
    for i in range(n):
        own = np.nan_to_num(z[i])
        rest = (total - own) / np.maximum(count - np.isfinite(z[i]).astype(int), 1)
        a, b = rankdata(x[i]), rankdata(rest)
        if np.ptp(a) > 0 and np.ptp(b) > 0:
            out[i] = np.corrcoef(a, b)[0, 1]
    return out


def switch_response(
    x: np.ndarray, frames, before: int, after: int
) -> tuple[np.ndarray, np.ndarray]:
    """Change of activity at given frames: mean of the ``after`` frames from each one minus the
    mean of the ``before`` frames up to it.

    ``x`` is (rois, frames). Returns, per ROI, the mean change over the given frames divided by
    the mean of the ROI over the whole recording, and the share of the given frames at which
    the activity rose (frames with no change do not count). Frames too close to either end are
    left out; NaN without any usable frame or without activity.
    """
    x = np.asarray(x, dtype=float)
    f = np.asarray(frames, dtype=int)
    f = f[(f - before >= 0) & (f + after <= x.shape[1])]
    n = x.shape[0]
    if f.size == 0:
        return np.full(n, np.nan), np.full(n, np.nan)
    d = np.array([x[:, k : k + after].mean(axis=1) - x[:, k - before : k].mean(axis=1) for k in f])
    mean = x.mean(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        size = np.where(mean > 0, d.mean(axis=0) / mean, np.nan)
        moved = (d != 0).sum(axis=0)
        rose = np.where(moved > 0, (d > 0).sum(axis=0) / moved, np.nan)
    return size, rose
