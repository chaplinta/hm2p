"""Tests of scripts/main_findings/somadend_stats.py on small synthetic arrays."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "main_findings"))
import somadend_stats as sd  # noqa: E402


def _train(rng, n, duration=1800.0, gap=0.5):
    """Sorted event times at least ``gap`` apart."""
    t = np.sort(rng.uniform(0, duration, n))
    return t[np.r_[True, np.diff(t) > gap]]


# --- pairing of onsets ---------------------------------------------------------------------


def test_match_events_pairs_within_the_window_only():
    a = np.array([1.0, 5.0, 9.0, 20.0])
    b = np.array([1.1, 5.5, 8.8, 30.0])
    ia, ib = sd.match_events(a, b, 0.3)
    np.testing.assert_array_equal(ia, [0, 2])
    np.testing.assert_array_equal(ib, [0, 2])


def test_match_events_gives_an_event_one_partner_the_nearest():
    a = np.array([10.0, 10.25])
    b = np.array([10.28])
    ia, ib = sd.match_events(a, b, 0.3)
    np.testing.assert_array_equal(ia, [1])  # 0.03 s away, not the one 0.28 s away
    np.testing.assert_array_equal(ib, [0])


def test_match_events_is_symmetric_and_handles_empty_input():
    rng = np.random.default_rng(0)
    a, b = _train(rng, 80), _train(rng, 60)
    ia, ib = sd.match_events(a, b, 0.3)
    jb, ja = sd.match_events(b, a, 0.3)
    np.testing.assert_array_equal(np.sort(ia), np.sort(ja))
    np.testing.assert_array_equal(np.sort(ib), np.sort(jb))
    assert len(set(ia)) == ia.size and len(set(ib)) == ib.size
    for x, y in ((a, np.array([])), (np.array([]), b)):
        assert sd.match_events(x, y)[0].size == 0


def test_partner_counts_matches_a_direct_count_for_every_row():
    rng = np.random.default_rng(1)
    a = _train(rng, 50)
    rows = rng.uniform(0, 1800, (7, 40))
    direct = [(np.abs(a[:, None] - r[None, :]) <= 0.3).any(axis=1).sum() for r in rows]
    np.testing.assert_array_equal(sd.partner_counts(a, rows, 0.3), direct)
    assert sd.partner_counts(np.array([]), rows, 0.3).tolist() == [0] * 7
    assert sd.partner_counts(a, np.zeros((3, 0)), 0.3).tolist() == [0] * 3


# --- jitter and coincidence ----------------------------------------------------------------


def test_interval_jitter_keeps_every_event_in_its_window():
    rng = np.random.default_rng(2)
    t = _train(rng, 100)
    s = sd.interval_jitter(t, 5.0, 20, rng)
    assert s.shape == (20, t.size)
    assert (np.diff(s, axis=1) >= 0).all()
    want = np.sort(np.floor(t / 5.0))
    for row in s:
        np.testing.assert_array_equal(np.floor(row / 5.0), want)
    assert not np.allclose(s[0], s[1])


def test_coincidence_of_one_neuron_seen_twice():
    rng = np.random.default_rng(3)
    soma = _train(rng, 120)
    seen = rng.random(soma.size) < 0.8  # the dendrite misses a fifth of the events
    dend = np.sort(np.r_[soma[seen] + rng.normal(0, 0.03, seen.sum()), _train(rng, 10)])
    c = sd.coincidence(soma, dend, 0.3, sd.interval_jitter(dend, 5.0, 300, rng))
    assert c["n_a"] == soma.size and c["n_b"] == dend.size
    assert 0.75 < c["frac_a"] < 0.9 and c["frac_b"] > 0.85
    assert c["jaccard"] == pytest.approx(c["n_joint"] / (c["n_a"] + c["n_b"] - c["n_joint"]))
    assert abs(c["lag_median"]) < 0.02 and c["lag_iqr"] < 0.1
    assert c["p"] == pytest.approx(1 / 301) and c["z"] > 10
    assert c["expected"] < 0.3 * c["n_joint"]


def test_coincidence_of_two_unrelated_rois_that_share_a_slow_rate():
    rng = np.random.default_rng(4)
    # both fire only in the first 20 s of every minute, independently of each other
    p = []
    for _ in range(40):
        a, b = _train(rng, 400), _train(rng, 400)
        a, b = a[a % 60 < 20], b[b % 60 < 20]
        p.append(sd.coincidence(a, b, 0.3, sd.interval_jitter(b, 5.0, 200, rng))["p"])
    assert np.mean(np.array(p) < 0.05) < 0.15  # the jitter keeps the shared slow rate
    assert sd.coincidence(a, b, 0.3)["frac_a"] < 0.3


def test_coincidence_without_events_or_surrogates():
    c = sd.coincidence(np.array([]), np.array([1.0, 2.0]))
    assert c["n_joint"] == 0 and np.isnan(c["frac_a"]) and c["frac_b"] == 0
    assert np.isnan(c["lag_median"]) and "p" not in c


# --- choice of pairs -----------------------------------------------------------------------


def test_passes_needs_every_criterion():
    n_soma = np.array([40, 40, 40, 40, 5, 40])
    n_dend = np.array([40, 40, 40, 40, 40, 5])
    frac_dend = np.array([0.7, 0.4, 0.7, np.nan, 0.7, 0.7])
    p = np.array([0.001, 0.001, 0.02, 0.001, 0.001, 0.001])
    got = sd.passes(n_soma, n_dend, frac_dend, p)
    np.testing.assert_array_equal(got, [True, False, False, False, False, False])
    assert sd.passes(5, 40, 0.7, 0.001, min_events=5)
    assert not sd.passes(40, 40, 0.7, 0.001, min_frac=0.8)


def test_select_pairs_gives_each_dendrite_its_best_soma():
    dend = np.array(["x:1", "x:1", "x:1", "x:2", "y:1", "y:1"])
    score = np.array([0.5, 0.9, 0.95, 0.4, 0.3, 0.6])
    ok = np.array([True, True, False, True, False, False])
    np.testing.assert_array_equal(
        sd.select_pairs(dend, score, ok), [False, True, False, True, False, False]
    )
    assert not sd.select_pairs(dend, score, np.zeros(6, bool)).any()


# --- rise of the partner trace -------------------------------------------------------------


def test_response_sd_sees_a_transient_and_not_its_absence():
    rng = np.random.default_rng(5)
    fps, noise = 10.0, 0.05
    trace = rng.normal(0, noise, 3000)
    at = np.array([500, 1200, 2000])
    for f in at:
        trace[f : f + 30] += 0.5 * np.exp(-np.arange(30) / 6.0)  # 10 noise SDs
    quiet = np.array([300, 900, 1600, 2500])
    assert (sd.response_sd(trace, noise, at, fps) > 6).all()
    assert (sd.response_sd(trace, noise, quiet, fps) < 3).all()


def test_response_sd_is_nan_at_the_ends_and_without_noise():
    trace = np.zeros(200)
    out = sd.response_sd(trace, 0.1, np.array([2, 100, 198]), 10.0)
    assert np.isnan(out[0]) and out[1] == 0 and np.isnan(out[2])
    assert np.isnan(sd.response_sd(trace, 0.0, np.array([100]), 10.0)).all()
    gap = np.zeros(200)
    gap[80:120] = np.nan
    assert np.isnan(sd.response_sd(gap, 0.1, np.array([100]), 10.0)).all()


def test_event_classes():
    joint = np.array([True, False, False, False])
    rise = np.array([9.0, 4.0, 1.0, np.nan])
    np.testing.assert_array_equal(
        sd.event_classes(joint, rise, "dend"), ["joint", "dend_sub", "dend_only", "unknown"]
    )
    assert sd.event_classes([False], [2.0], "soma", min_sd=2.0)[0] == "soma_sub"


# --- tuning of two classes of transients ---------------------------------------------------


def test_permuted_counts_keep_the_totals_within_strata():
    rng = np.random.default_rng(6)
    bins = rng.integers(0, 6, 80)
    is_a = rng.random(80) < 0.4
    strata = rng.integers(0, 2, 80)
    a, b, null_a = sd.permuted_counts(bins, is_a, 6, strata, 50, rng)
    np.testing.assert_array_equal(a, np.bincount(bins[is_a], minlength=6))
    np.testing.assert_array_equal(a + b, np.bincount(bins, minlength=6))
    assert null_a.shape == (50, 6)
    np.testing.assert_array_equal(null_a.sum(axis=1), np.full(50, is_a.sum()))
    assert ((a + b)[None, :] - null_a >= 0).all()
    # a stratum that holds one bin only keeps its count of class a in every shuffle
    bins2 = np.r_[np.zeros(10, int), np.ones(10, int)]
    is_a2 = np.r_[np.ones(3, bool), np.zeros(7, bool), np.ones(6, bool), np.zeros(4, bool)]
    null2 = sd.permuted_counts(bins2, is_a2, 2, bins2, 20, rng)[2]
    np.testing.assert_array_equal(null2, np.tile([3.0, 6.0], (20, 1)))


def test_total_variation():
    assert sd.total_variation([2, 2, 0], [10, 10, 0]) == pytest.approx(0.0)
    assert sd.total_variation([3, 0, 0], [0, 0, 5]) == pytest.approx(1.0)
    assert sd.total_variation([1, 1], [1, 3]) == pytest.approx(0.25)
    assert np.isnan(sd.total_variation([0, 0], [1, 3]))
    out = sd.total_variation(np.array([[1, 1], [2, 0]]), np.array([[1, 3], [2, 0]]))
    np.testing.assert_allclose(out, [0.25, 0.0])


def test_preferred_direction_and_circular_difference():
    occ = np.ones(12)
    counts = np.zeros(12)
    counts[3] = 10  # sector from 90 to 120 degrees
    assert sd.preferred_direction(counts, occ) == pytest.approx(105.0)
    # twice the time in a sector halves its rate: equal counts either side now lean to one
    two = np.zeros(12)
    two[[2, 4]] = 10
    occ2 = occ.copy()
    occ2[4] = 2.0
    assert sd.preferred_direction(two, occ) == pytest.approx(105.0)
    assert sd.preferred_direction(two, occ2) < 105.0
    occ0 = occ.copy()
    occ0[3] = 0.0
    assert np.isfinite(sd.preferred_direction(counts + 1, occ0))
    np.testing.assert_allclose(
        sd.circular_difference([350, 10, 90], [10, 350, 270]), [20, 20, 180]
    )


def test_permutation_p():
    null = np.arange(99.0)
    assert sd.permutation_p(98.0, null) == pytest.approx(2 / 100)
    assert sd.permutation_p(200.0, null) == pytest.approx(1 / 100)
    assert sd.permutation_p(-1.0, np.r_[null, np.nan]) == pytest.approx(1.0)


def _events_from_curve(rng, n, centre, n_bins=12, width=1.5):
    """Sector of ``n`` events drawn from a tuning curve that peaks in sector ``centre``."""
    d = (np.arange(n_bins) - centre + n_bins / 2) % n_bins - n_bins / 2
    w = np.exp(-0.5 * (d / width) ** 2) + 0.05
    return rng.choice(n_bins, n, p=w / w.sum())


def test_compare_classes_same_tuning_is_not_rejected():
    rng = np.random.default_rng(7)
    occ = np.ones(12)
    p = []
    for _ in range(60):
        bins = _events_from_curve(rng, 90, 4)
        is_a = np.arange(90) < 30
        p.append(sd.compare_classes(bins, is_a, 12, None, rng, occ, n_perm=200)["p"])
    assert np.mean(np.array(p) < 0.05) < 0.15


def test_compare_classes_finds_a_shifted_curve():
    rng = np.random.default_rng(8)
    occ = np.ones(12)
    bins = np.r_[_events_from_curve(rng, 40, 2), _events_from_curve(rng, 60, 8)]
    is_a = np.arange(100) < 40
    r = sd.compare_classes(bins, is_a, 12, None, rng, occ, n_perm=500)
    assert r["n_a"] == 40 and r["n_b"] == 60
    assert r["p"] < 0.01 and r["z"] > 3 and r["tv"] > r["tv_null"]
    assert r["dpd"] > 120 and r["p_dpd"] < 0.01 and r["rho"] < 0.3
    assert r["pd_a"] == pytest.approx(75, abs=25) and r["pd_b"] == pytest.approx(255, abs=25)
    # without the time per sector only the histograms are compared
    assert "dpd" not in sd.compare_classes(bins, is_a, 12, None, rng, n_perm=100)


def test_compare_classes_needs_enough_events_and_respects_strata():
    rng = np.random.default_rng(9)
    assert sd.compare_classes(np.zeros(40, int), np.arange(40) < 5, 12, None, rng) == {}
    # class a occurs only with the lights on, and tuning differs between light and dark:
    # shuffled over all events the classes differ, shuffled within light they do not
    light = np.r_[np.ones(80, bool), np.zeros(80, bool)]
    bins = np.r_[_events_from_curve(rng, 80, 2), _events_from_curve(rng, 80, 8)]
    is_a = np.r_[np.arange(80) < 40, np.zeros(80, bool)]
    free = sd.compare_classes(bins, is_a, 12, None, rng, n_perm=500)
    held = sd.compare_classes(bins, is_a, 12, light, rng, n_perm=500)
    assert free["p"] < 0.01 and held["p"] > 0.01
    assert held["tv_null"] > free["tv_null"]


# --- classes with few transients, pooled over ROIs -----------------------------------------


def test_alignment_with_the_preferred_direction_of_the_other_class():
    occ = np.ones(12)
    b = np.zeros(12)
    b[3] = 20  # preferred direction 105 degrees
    same, opposite, side = np.zeros(12), np.zeros(12), np.zeros(12)
    same[3], opposite[9], side[[0, 6]] = 4, 4, 2
    assert sd.alignment(same, b, occ) == pytest.approx(1.0)
    assert sd.alignment(opposite, b, occ) == pytest.approx(-1.0)
    assert sd.alignment(side, b, occ) == pytest.approx(0.0, abs=1e-9)
    out = sd.alignment(np.stack([same, opposite]), np.stack([b, b]), occ)
    np.testing.assert_allclose(out, [1.0, -1.0])


def test_pooled_permutation_weights_and_p_values():
    obs = np.array([1.0, 3.0])
    null = np.array([[0.0, 1.0, 2.0, 3.0], [0.0, 1.0, 2.0, 3.0]])
    r = sd.pooled_permutation(obs, null, [3, 1])
    assert r["est"] == pytest.approx(1.5) and r["n"] == 2
    assert r["null_mean"] == pytest.approx(1.5)
    assert r["p_greater"] == pytest.approx(3 / 5) and r["p_less"] == pytest.approx(3 / 5)
    assert r["p"] == 1.0
    top = sd.pooled_permutation(np.array([9.0, 9.0]), null, [1, 1])
    assert top["p_greater"] == pytest.approx(1 / 5) and top["p"] == pytest.approx(2 / 5)


def test_few_transients_per_roi_pooled_over_rois():
    rng = np.random.default_rng(10)
    occ = np.ones(12)

    def pooled(shift):
        obs, null, n, align, align_null = [], [], [], [], []
        for _ in range(40):  # 40 ROIs, each with 3 transients of class a and 40 of class b
            bins = np.r_[_events_from_curve(rng, 3, 4 + shift), _events_from_curve(rng, 40, 4)]
            r = sd.compare_classes(
                bins,
                np.arange(43) < 3,
                12,
                None,
                rng,
                occ,
                n_perm=300,
                min_a=1,
                keep_shuffles=True,
            )
            obs.append(r["tv"]), null.append(r["tv_shuffles"]), n.append(r["n_a"])
            align.append(r["align"]), align_null.append(r["align_shuffles"])
        return (
            sd.pooled_permutation(obs, np.stack(null), n),
            sd.pooled_permutation(align, np.stack(align_null), n),
        )

    tv, align = pooled(0)
    assert tv["p"] > 0.01 and align["p"] > 0.01  # one tuning curve: no difference
    assert align["est"] > 0.5  # and class a lies at the preferred direction of class b
    tv, align = pooled(6)
    assert tv["p_greater"] < 0.01 and align["p_less"] < 0.01  # shifted by half a turn
    assert align["est"] < 0 < align["null_mean"]
    # one ROI of this kind is not tested without min_a
    bins = np.r_[_events_from_curve(rng, 3, 4), _events_from_curve(rng, 40, 4)]
    assert sd.compare_classes(bins, np.arange(43) < 3, 12, None, rng, occ) == {}
    assert sd.compare_classes(bins, np.arange(43) < 40, 12, None, rng, occ, min_a=1) == {}
