"""Tests of scripts/main_findings/timescales_stats.py on synthetic arrays.

The second half is the validation of the estimator. Activity of the kind it is applied to is
simulated with a known time constant (:func:`simulate`) and the tests fix what can be
recovered from it: from which lag the fit may start, the shortest and the longest time
constant, and the number of events needed. The module docstring of timescales_stats.py quotes
these limits.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter1d
from scipy.signal import lfilter

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "main_findings"))
import timescales_stats as ts  # noqa: E402

FPS = 9.7  # frames per second of the recordings (9.64 to 9.77)
MINUTES = 30.0  # length of a recording (22 of 23 are 30 to 31 min)
N_FRAMES = int(MINUTES * 60 * FPS)
MAX_LAG = int(round(60 * FPS))
LAG_S = np.arange(MAX_LAG + 1) / FPS
WHOLE = np.array([[0, N_FRAMES]])
ONE_MINUTE = int(round(60 * FPS))
# every other minute: the stretches of one light condition
MINUTES_ON = np.array(
    [[a, a + ONE_MINUTE] for a in range(0, N_FRAMES - ONE_MINUTE + 1, 2 * ONE_MINUTE)]
)


# --------------------------------------------------------------------------- the parts


def test_runs_of():
    mask = np.array([1, 1, 0, 1, 0, 0, 1, 1, 1], dtype=bool)
    assert ts.runs_of(mask).tolist() == [[0, 2], [6, 9]]  # the single frame is too short
    assert ts.runs_of(mask, min_len=1).tolist() == [[0, 2], [3, 4], [6, 9]]
    assert ts.runs_of(np.zeros(5, dtype=bool)).shape == (0, 2)


def test_runs_of_indices_ends_a_stretch_where_a_frame_is_missing():
    frames = np.array([4, 5, 6, 9, 11, 12, 20, 21, 22, 23])
    assert ts.runs_of_indices(frames).tolist() == [[0, 3], [4, 6], [6, 10]]
    assert ts.runs_of_indices(frames, min_len=1).tolist() == [[0, 3], [3, 4], [4, 6], [6, 10]]
    assert ts.runs_of_indices(np.arange(7)).tolist() == [[0, 7]]


def test_match_runs_gives_both_conditions_the_same_lengths():
    a = np.array([[0, 10], [20, 50], [60, 64]])  # lengths 10, 30, 4
    b = np.array([[100, 120], [130, 133], [140, 141], [150, 190]])  # 20, 3, 1, 40
    ma, mb = ts.match_runs(a, b)
    assert (ma[:, 1] - ma[:, 0]).tolist() == (mb[:, 1] - mb[:, 0]).tolist() == [30, 10, 3]
    assert ma.tolist() == [[20, 50], [0, 10], [60, 63]]  # each keeps its first frames
    assert mb.tolist() == [[150, 180], [100, 110], [130, 133]]
    # so the number of pairs of frames is the same at every lag
    x = np.zeros((1, 200))
    assert np.array_equal(ts.lagged_products(x, ma, 40)[1], ts.lagged_products(x, mb, 40)[1])


def test_lagged_products_stay_within_a_stretch():
    rng = np.random.default_rng(0)
    x = rng.standard_normal((2, 60))
    runs = np.array([[3, 20], [25, 31], [40, 60]])
    sums, pairs = ts.lagged_products(x, runs, 12)
    for lag in (0, 1, 5, 12):
        want = sum(
            (x[:, a : b - lag] * x[:, a + lag : b]).sum(axis=1) for a, b in runs if b - a > lag
        )
        assert sums[:, lag] == pytest.approx(want)
        assert pairs[lag] == sum(max(b - a - lag, 0) for a, b in runs)
    assert pairs[12] == 5 + 8  # the stretch of 6 frames has no pair 12 frames apart


def test_autocorr_of_a_first_order_process_from_short_stretches():
    # stretches of 6 s; with one mean per stretch the value at 3 s would be pulled below zero
    rng = np.random.default_rng(1)
    tau_frames = 20.0
    a = np.exp(-1 / tau_frames)
    x = lfilter([np.sqrt(1 - a * a)], [1, -a], rng.standard_normal(400_000))
    runs = np.array([[s, s + 60] for s in range(0, x.size - 60, 100)])
    r, pairs = ts.autocorr(x, runs, 40)
    assert r.shape == (1, 41) and r[0, 0] == pytest.approx(1.0)
    assert r[0, [5, 20, 40]] == pytest.approx(
        np.exp(-np.array([5, 20, 40]) / tau_frames), abs=0.02
    )
    assert pairs[40] == len(runs) * 20
    flat, _ = ts.autocorr(np.ones((1, 50)), np.array([[0, 50]]), 5)
    assert np.isnan(flat).all()
    assert np.isnan(ts.autocorr(x[None, :100], np.empty((0, 2), int), 5)[0]).all()


def test_circular_autocorr():
    rng = np.random.default_rng(2)
    step = 0.1  # rad per frame; the mean cosine of the change falls as exp(-lag step^2 / 2)
    theta = np.cumsum(step * rng.standard_normal(300_000))
    c, _ = ts.circular_autocorr(theta, np.array([[0, theta.size]]), 200)
    assert c[0] == pytest.approx(1.0)
    assert c[[50, 200]] == pytest.approx(np.exp(-np.array([50, 200]) * step**2 / 2), abs=0.02)
    still, _ = ts.circular_autocorr(np.full(100, 2.5), np.array([[0, 100]]), 10)
    assert still == pytest.approx(1.0)


def test_fit_exponential_recovers_its_own_curve():
    lag = np.arange(0, 60.05, 0.1)
    r = 0.3 * np.exp(-lag / 4.2) - 0.02
    f = ts.fit_exponential(lag, r, 1.5, 60.0)
    assert f["tau"] == pytest.approx(4.2, rel=1e-3)
    assert f["amp"] == pytest.approx(0.3, rel=1e-3) and f["offset"] == pytest.approx(
        -0.02, abs=1e-4
    )
    assert f["r2"] == pytest.approx(1.0)
    # the first lags are not used: a narrow peak at lag 0 changes nothing
    spiked = r + np.exp(-0.5 * (lag / 0.28) ** 2)
    assert ts.fit_exponential(lag, spiked, 1.5, 60.0)["tau"] == pytest.approx(4.2, rel=1e-2)
    assert ts.fit_exponential(lag, spiked, 0.0, 60.0)["tau"] < 1.0


def test_fit_exponential_says_when_there_is_no_time_constant():
    lag = np.arange(0, 20.05, 0.1)
    assert np.isnan(ts.fit_exponential(lag, 0.1 + 0.01 * lag, 1.5, 20.0)["tau"])  # rises
    assert np.isnan(ts.fit_exponential(lag, np.full(lag.size, 0.2), 1.5, 20.0)["tau"])  # flat
    assert np.isnan(ts.fit_exponential(lag, np.exp(-lag / 5000.0), 1.5, 20.0)["tau"])  # too slow
    assert np.isnan(ts.fit_exponential(lag[:18], np.exp(-lag[:18]), 1.5, 20.0)["tau"])  # 3 lags
    two = np.exp(-lag / 3.0)[None, :] * [[1.0], [3.0]]
    two[1, 100:] = np.nan  # a row without a value at the long lags is left out there
    assert ts.mean_curve(two)[[0, 150]] == pytest.approx([2.0, np.exp(-5.0)])
    assert ts.mean_curve_tau(two[:, :100], lag[:100], 1.5, 20.0) == pytest.approx(3.0, rel=1e-3)
    assert np.isnan(ts.mean_curve(np.full((2, 3), np.nan))).all()


def test_cycle_phase_restarts_at_every_switch_to_lights_on():
    t = np.arange(0, 500, 0.5)
    light = ((t - 30.0) % 120.0) < 60.0  # on at 30, 150, 270, 390 s
    phase = ts.cycle_phase(t, light)
    assert phase[t == 30.0] == 0.0 and phase[t == 149.5] == 119.5 and phase[t == 150.0] == 0.0
    assert phase[t == 0.0] == 90.0  # before the first switch: as if the cycle had run before
    with pytest.raises(ValueError):
        ts.cycle_phase(t[:200], light[:200])


def test_dwell_times_counts_complete_stays_only():
    #                0  1  2  3  4  5  6  7  8  9 10 11 12 13
    state = np.array([0, 0, 2, 2, 2, 0, 1, 1, 0, 0, 2, 2, 0, 0])
    good = np.ones(14, dtype=bool)
    good[9] = False
    t = np.arange(14) * 0.5
    s, d = ts.dwell_times(state, good, t)
    # left out: the first and the last stay, the stay of state 0 cut by the bad frame, and the
    # stay of state 2 that starts right after it
    assert s.tolist() == [2, 0, 1]
    assert d.tolist() == [1.5, 0.5, 1.0]


def test_group_curve_test_finds_a_difference_between_two_groups_of_mice():
    rng = np.random.default_rng(3)
    lag = np.arange(0, 20.05, 0.1)
    animals = np.repeat([f"m{i}" for i in range(8)], 15)
    group = np.where(np.isin(animals, ["m0", "m1", "m2", "m3"]), "a", "b")

    def curves(tau_a, tau_b):
        tau = np.where(group == "a", tau_a, tau_b)[:, None]
        return 0.2 * np.exp(-lag[None, :] / tau) + 0.01 * rng.standard_normal((120, lag.size))

    def log_tau(curve):
        return float(np.log(ts.fit_exponential(lag, curve, 1.5, 20.0)["tau"]))

    d = ts.group_curve_test(curves(6.0, 3.0), animals, group, "a", log_tau, n_boot=200)
    assert d["est"] == pytest.approx(np.log(2.0), abs=0.05)
    assert d["lo"] > 0 and d["p"] < 0.02
    assert d["n_shuffles"] == 69  # the other ways of choosing 4 of 8 mice
    assert d["p_shuffle"] == pytest.approx(2 / 70)  # only the true labels and their mirror
    assert d["n_cells"] == [60, 60] and d["n_mice"] == [4, 4]
    same = ts.group_curve_test(curves(4.0, 4.0), animals, group, "a", log_tau, n_boot=200)
    assert same["lo"] < 0 < same["hi"] and same["p_shuffle"] > 0.05
    with pytest.raises(ValueError):
        ts.group_curve_test(curves(4.0, 4.0), animals, animals == "m0", True, log_tau, n_boot=10)


# --------------------------------------------------------------------------- validation


def simulate(rng, tau_s, events, noise=0.05, smooth_s=0.2, light_gain=0.0):
    """Estimated spike rate of cells whose activity has the time constant ``tau_s``.

    One row per entry of ``events`` (the expected number of events of that cell in the
    recording). The rate of events is the square of an Ornstein-Uhlenbeck process with time
    constant ``2 tau_s``: it cannot be negative, it is sparse (coefficient of variation 1.4)
    and its autocorrelation is exactly ``exp(-lag / tau_s)``. Events are drawn from it per
    frame (Poisson) and smoothed with a Gaussian of standard deviation ``smooth_s``, as the
    CASCADE model does to the spikes it was trained on; noise with the same smoothing is
    added, its standard deviation ``noise`` times the height of one event. With
    ``light_gain`` the rate is multiplied by ``1 + light_gain`` in every other minute.
    No indicator kernel: this is the output of the spike inference, not fluorescence.
    """
    events = np.atleast_1d(np.asarray(events, dtype=float))
    burn = int(20 * tau_s * FPS)
    a = np.exp(-1.0 / (2 * tau_s * FPS))
    z = lfilter(
        [np.sqrt(1 - a * a)], [1, -a], rng.standard_normal((events.size, N_FRAMES + burn)), axis=1
    )[:, burn:]
    rate = events[:, None] / N_FRAMES * z**2
    if light_gain:
        lit = (np.arange(N_FRAMES) // ONE_MINUTE) % 2 == 0
        rate = rate * np.where(lit, 1 + light_gain, 1.0) / (1 + light_gain / 2)
    sigma = smooth_s * FPS
    x = gaussian_filter1d(rng.poisson(rate).astype(float), sigma, axis=1, mode="constant")
    white = gaussian_filter1d(rng.standard_normal(x.shape), sigma, axis=1, mode="constant")
    height = 1 / (np.sqrt(2 * np.pi) * sigma)
    return x + noise * height * white / white.std()


def events_like_the_cell_bodies(rng, n):
    """Calcium events per cell body in 31 min: median 51, quartiles 30 and 81 (basic-cells.csv)."""
    return rng.lognormal(np.log(51.0), 0.74, n)


def mean_autocorr(x, runs=WHOLE):
    return ts.mean_curve(ts.autocorr(x, runs, MAX_LAG)[0])


def tau_of(curve, first_s=ts.FIRST_LAG_S, last_s=60.0):
    return ts.fit_exponential(LAG_S, curve, first_s, last_s)["tau"]


def test_first_lag_is_beyond_the_smoothing():
    # 390 cells as sparse as the cell bodies: the slow part is a few per cent of the variance,
    # so what is left of the smoothing at the first fitted lag has to be far smaller than that
    rng = np.random.default_rng(10)
    documented = mean_autocorr(simulate(rng, 2.0, events_like_the_cell_bodies(rng, 390)))
    assert 0.01 < documented[np.searchsorted(LAG_S, 1.5)] < 0.08
    assert tau_of(documented, 1.5) == pytest.approx(2.0, rel=0.25)
    assert tau_of(documented, 1.0) == pytest.approx(2.0, rel=0.25)
    assert tau_of(documented, 0.5) < 0.3 * 2.0  # the smoothing is taken for the time constant
    # if the smoothing in effect is 0.3 s, 1.0 s is too early and 1.5 s is not
    wider = mean_autocorr(simulate(rng, 2.0, events_like_the_cell_bodies(rng, 390), smooth_s=0.3))
    assert tau_of(wider, 1.0) < 0.7 * 2.0
    assert tau_of(wider, 1.5) == pytest.approx(2.0, rel=0.3)


@pytest.mark.parametrize("tau", [1.0, 5.0, 30.0])
def test_range_of_time_constants_recovered_from_the_mean_over_390_cells(tau):
    # 1 s is the shortest (e^-1.5 of the slow part is left at the first lag), 30 s the longest
    rng = np.random.default_rng(int(10 * tau))
    curve = mean_autocorr(simulate(rng, tau, events_like_the_cell_bodies(rng, 390)))
    assert tau_of(curve) == pytest.approx(tau, rel=0.3)
    if tau <= 5.0:
        assert tau_of(curve, last_s=20.0) == pytest.approx(tau, rel=0.3)


def test_half_a_second_is_below_what_can_be_recovered():
    rng = np.random.default_rng(11)
    got = np.array(
        [
            tau_of(mean_autocorr(simulate(rng, 0.5, events_like_the_cell_bodies(rng, 390))))
            for _ in range(6)
        ]
    )
    off = ~np.isfinite(got) | (got < 0.5 / 1.5) | (got > 0.5 * 1.5)
    assert off.sum() >= 2  # a fit is not determined, or off by more than a factor of 1.5


def test_events_needed_by_one_cell():
    rng = np.random.default_rng(12)

    def share_within_factor_2(events, tau):
        r, _ = ts.autocorr(simulate(rng, tau, np.full(120, float(events))), WHOLE, MAX_LAG)
        got = np.array([tau_of(row) for row in r])
        return np.mean((got > tau / 2) & (got < tau * 2))  # a fit without a value counts as out

    assert share_within_factor_2(ts.MIN_EVENTS_CELL, 5.0) >= 0.75
    assert share_within_factor_2(ts.MIN_EVENTS_CELL, 2.0) >= 0.7
    assert share_within_factor_2(50, 5.0) < 0.5  # the median cell body


def test_events_needed_by_a_mean_over_cells():
    # one recording: 18 cells with about 1,000 events between them
    rng = np.random.default_rng(13)
    events = np.geomspace(13, 145, 18)
    assert events.sum() == pytest.approx(ts.MIN_EVENTS_POOLED, rel=0.05)
    for tau, share in ((3.0, 0.5), (10.0, 0.8)):
        got = np.array([tau_of(mean_autocorr(simulate(rng, tau, events))) for _ in range(40)])
        assert np.mean((got > tau / 1.5) & (got < tau * 1.5)) >= share
        assert np.nanmedian(got) == pytest.approx(tau, rel=0.2)


def test_longest_time_constant_from_stretches_of_one_minute():
    # every other minute, 390 cells, fitted over lags of 1.5 to 20 s
    rng = np.random.default_rng(14)

    def fitted(tau, n):
        return np.array(
            [
                tau_of(
                    mean_autocorr(
                        simulate(rng, tau, events_like_the_cell_bodies(rng, 390)), MINUTES_ON
                    ),
                    last_s=20.0,
                )
                for _ in range(n)
            ]
        )

    assert fitted(10.0, 3) == pytest.approx(10.0, rel=0.35)
    slow = fitted(30.0, 6)  # beyond the limit: the fits scatter or have no value
    assert (~np.isfinite(slow) | (slow < 30.0 / 1.5) | (slow > 30.0 * 1.5)).sum() >= 2


def test_mean_over_the_light_cycle_is_removed_without_changing_the_time_constant():
    rng = np.random.default_rng(15)
    x = simulate(rng, 5.0, events_like_the_cell_bodies(rng, 390), light_gain=2.0)
    t = np.arange(N_FRAMES) / FPS
    light = (np.arange(N_FRAMES) // ONE_MINUTE) % 2 == 0
    good = np.ones(N_FRAMES, dtype=bool)
    at_60 = np.searchsorted(LAG_S, 59.0)
    raw = mean_autocorr(x)
    cleaned = mean_autocorr(ts.subtract_cycle_mean(x, ts.cycle_phase(t, light), good))
    plain = mean_autocorr(simulate(rng, 5.0, events_like_the_cell_bodies(rng, 390)))
    # the lights put a component with a period of 120 s into the autocorrelation: negative at
    # 60 s, and the fit is pulled away from 5 s
    assert raw[at_60:].mean() < plain[at_60:].mean() - 0.004
    assert abs(cleaned[at_60:].mean() - plain[at_60:].mean()) < 0.002
    assert tau_of(cleaned) == pytest.approx(5.0, rel=0.2)
    assert abs(np.log(tau_of(raw) / 5.0)) > abs(np.log(tau_of(cleaned) / 5.0))


def test_subtract_cycle_mean_uses_good_frames_only():
    phase = np.tile(np.arange(4.0), 3)
    x = np.tile([1.0, 2.0, 3.0, 4.0], 3)[None, :] + 0.0
    good = np.ones(12, dtype=bool)
    x[0, 5], good[5] = 100.0, False
    out = ts.subtract_cycle_mean(x, phase, good)
    assert out[0, good] == pytest.approx(0.0)
    assert out[0, 5] == pytest.approx(98.0)
