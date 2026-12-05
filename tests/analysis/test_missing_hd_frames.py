"""Frames without a head direction must not enter any head-direction bin.

Stage 3 sets head direction to NaN where it is not reported. ``np.digitize``
puts NaN after the last bin edge, so binning and clipping counted such
frames in the last bin (350 to 360 degrees). Each function that bins head
direction is checked here in the same way: its result with NaN head
directions must equal its result when those frames are taken out of the
mask. All data are synthetic.
"""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from hm2p.analysis.cell_features import _hd_occupancy
from hm2p.analysis.coupling import noise_correlations
from hm2p.analysis.decoder import cross_validated_decode, template_decode, template_decode_cv
from hm2p.analysis.information import mutual_information_binned, synergy_redundancy
from hm2p.analysis.population import population_vector_correlation
from hm2p.analysis.run import AnalysisParams, analyze_cell
from hm2p.analysis.tuning import compute_hd_tuning_curve, frames_with_hd

N_CELLS, N_FRAMES = 6, 1200


def _session(seed: int = 0, missing_frac: float = 0.15):
    """Signals tuned to head direction, with head direction missing in some frames.

    Returns ``(signals, hd, mask, hd_filled, mask_without)``: ``hd`` has NaN
    in the missing frames; ``hd_filled`` has a finite value there (355
    degrees, inside the last bin) and ``mask_without`` leaves those frames
    out.
    """
    rng = np.random.default_rng(seed)
    hd_true = np.mod(np.cumsum(rng.normal(0.0, 12.0, N_FRAMES)) + 180.0, 360.0)
    pref = np.linspace(0.0, 360.0, N_CELLS, endpoint=False)
    signals = np.exp(2.0 * np.cos(np.deg2rad(hd_true[None, :] - pref[:, None])))
    signals = signals + rng.normal(0.0, 0.3, signals.shape)
    mask = rng.random(N_FRAMES) > 0.1
    missing = rng.random(N_FRAMES) < missing_frac
    # the cells are active, each to a different degree, in the frames without
    # a head direction, so that counting those frames in a bin changes the
    # result
    signals[:, missing] += np.linspace(2.0, 8.0, N_CELLS)[:, None]
    hd = hd_true.copy()
    hd[missing] = np.nan
    hd_filled = np.where(missing, 355.0, hd_true)
    return signals, hd, mask, hd_filled, mask & ~missing


def test_frames_with_hd() -> None:
    hd = np.array([10.0, np.nan, 350.0, np.inf, -20.0])
    mask = np.array([True, True, False, True, True])
    np.testing.assert_array_equal(frames_with_hd(hd, mask), [True, False, False, False, True])
    assert frames_with_hd(hd, mask).dtype == bool
    # integers and lists are accepted
    np.testing.assert_array_equal(frames_with_hd([1, 2], [1, 0]), [True, False])


def test_tuning_curve_ignores_frames_without_hd() -> None:
    # activity only in the frames without a head direction: no bin may see it
    hd = np.tile(np.arange(5.0, 360.0, 10.0), 10)
    signal = np.zeros(hd.size)
    hd[::7] = np.nan
    signal[::7] = 1.0
    tc, centers = compute_hd_tuning_curve(
        signal, hd, np.ones(hd.size, dtype=bool), smoothing_sigma_deg=0
    )
    assert centers[-1] == 355.0
    np.testing.assert_array_equal(tc, np.zeros(36))


def test_tuning_curve_equals_the_curve_without_those_frames() -> None:
    signals, hd, mask, hd_filled, mask_without = _session()
    for cell in range(N_CELLS):
        got, _ = compute_hd_tuning_curve(signals[cell], hd, mask)
        want, _ = compute_hd_tuning_curve(signals[cell], hd_filled, mask_without)
        np.testing.assert_allclose(got, want)
        # counting the frames in the last bin, as before the fix, differs
        wrong, _ = compute_hd_tuning_curve(signals[cell], hd_filled, mask)
        assert not np.allclose(got, wrong)


@given(
    seed=st.integers(0, 10_000),
    n=st.integers(40, 400),
    n_bins=st.sampled_from([8, 12, 36]),
    frac=st.floats(0.0, 0.9),
)
@settings(max_examples=60, deadline=None)
def test_tuning_curve_property(seed: int, n: int, n_bins: int, frac: float) -> None:
    rng = np.random.default_rng(seed)
    hd = rng.uniform(-720.0, 720.0, n)
    signal = rng.normal(size=n)
    mask = rng.random(n) > 0.2
    missing = rng.random(n) < frac
    hd_nan = np.where(missing, np.nan, hd)
    got, _ = compute_hd_tuning_curve(signal, hd_nan, mask, n_bins=n_bins, smoothing_sigma_deg=0)
    want, _ = compute_hd_tuning_curve(
        signal, hd, mask & ~missing, n_bins=n_bins, smoothing_sigma_deg=0
    )
    np.testing.assert_allclose(got, want, equal_nan=True)
    # each occupied bin is the mean of the frames of that bin
    keep = mask & ~missing
    idx = np.clip(
        np.digitize(np.mod(hd[keep], 360.0), np.linspace(0, 360, n_bins + 1)) - 1, 0, n_bins - 1
    )
    for b in np.unique(idx):
        assert got[b] == pytest.approx(signal[keep][idx == b].mean())


def test_hd_occupancy_counts_only_frames_with_hd() -> None:
    _, hd, mask, hd_filled, mask_without = _session()
    occ = _hd_occupancy(hd, mask, 36)
    assert occ.sum() == mask_without.sum()
    np.testing.assert_array_equal(occ, _hd_occupancy(hd_filled, mask_without, 36))
    assert _hd_occupancy(hd_filled, mask, 36)[-1] > occ[-1]


def test_noise_correlations() -> None:
    signals, hd, mask, hd_filled, mask_without = _session()
    got = noise_correlations(signals, hd, mask)
    np.testing.assert_allclose(got, noise_correlations(signals, hd_filled, mask_without))
    assert np.isfinite(got[~np.eye(N_CELLS, dtype=bool)]).all()
    assert not np.allclose(got, noise_correlations(signals, hd_filled, mask), equal_nan=True)


def test_template_decode() -> None:
    signals, hd, mask, hd_filled, mask_without = _session()
    decoded, confidence = template_decode(signals, hd, mask)
    want_decoded, want_confidence = template_decode(signals, hd_filled, mask_without)
    np.testing.assert_allclose(decoded, want_decoded, equal_nan=True)
    np.testing.assert_allclose(confidence, want_confidence)
    # decoded where the frame is used, NaN (confidence 0) where it is not
    assert np.isfinite(decoded[mask_without]).all()
    assert np.isnan(decoded[~mask_without]).all() and (confidence[~mask_without] == 0).all()


@pytest.mark.parametrize("decode", [template_decode_cv, cross_validated_decode])
def test_cross_validated_decoders(decode) -> None:
    signals, hd, mask, hd_filled, mask_without = _session()
    got = decode(signals, hd, mask, n_folds=4, rng=np.random.default_rng(1))
    want = decode(signals, hd_filled, mask_without, n_folds=4, rng=np.random.default_rng(1))
    assert got["decoded_deg"].shape == (int(mask_without.sum()),)
    np.testing.assert_allclose(got["decoded_deg"], want["decoded_deg"])
    np.testing.assert_allclose(got["actual_deg"], want["actual_deg"])
    assert np.isfinite(got["actual_deg"]).all()
    assert np.isfinite(got["errors"]["mean_abs_error"])
    assert got["errors"]["mean_abs_error"] == pytest.approx(want["errors"]["mean_abs_error"])


def test_information_measures() -> None:
    signals, hd, mask, hd_filled, mask_without = _session()
    got = mutual_information_binned(signals[0], hd, mask)
    assert got == pytest.approx(mutual_information_binned(signals[0], hd_filled, mask_without))
    assert got != pytest.approx(mutual_information_binned(signals[0], hd_filled, mask))
    syn = synergy_redundancy(signals, hd, mask, 0, 1)
    want = synergy_redundancy(signals, hd_filled, mask_without, 0, 1)
    assert set(syn) == set(want)
    for key, value in want.items():
        assert syn[key] == pytest.approx(value), key


def test_population_vector_correlation() -> None:
    signals, hd, mask, hd_filled, mask_without = _session()
    got = population_vector_correlation(signals, hd, mask, n_bins=12)
    np.testing.assert_allclose(
        got, population_vector_correlation(signals, hd_filled, mask_without, n_bins=12)
    )
    assert not np.allclose(got, population_vector_correlation(signals, hd_filled, mask, n_bins=12))


def test_analyze_cell_uses_only_frames_with_hd() -> None:
    signals, hd, _, hd_filled, _ = _session(missing_frac=0.2)
    rng = np.random.default_rng(3)
    missing = np.isnan(hd)
    common = {
        "roi_idx": 0,
        "dff": signals,
        "deconv": None,
        "event_masks": None,
        "x_cm": rng.uniform(0, 50, N_FRAMES),
        "y_cm": rng.uniform(0, 40, N_FRAMES),
        "speed": np.full(N_FRAMES, 10.0),
        "light_on": (np.arange(N_FRAMES) // 100) % 2 == 0,
        "fps": 10.0,
        "params": AnalysisParams(n_shuffles=20),
    }
    got = analyze_cell(hd_deg=hd, active_mask=np.ones(N_FRAMES, dtype=bool), **common)
    # the same analysis with those frames marked as not usable
    want = analyze_cell(hd_deg=hd_filled, active_mask=~missing, **common)
    for cond in ("hd_all", "hd_light", "hd_dark"):
        g, w = getattr(got, cond), getattr(want, cond)
        np.testing.assert_allclose(g["tuning_curve"], w["tuning_curve"])
        assert g["mvl"] == pytest.approx(w["mvl"])
        assert g["p_value"] == pytest.approx(w["p_value"])
    for key, value in want.gain.items():
        assert got.gain[key] == pytest.approx(value, nan_ok=True), key
    # too few frames with a head direction: no head-direction result, although
    # the animal moves in every frame
    sparse = np.full(N_FRAMES, np.nan)
    sparse[:50] = hd_filled[:50]
    few = analyze_cell(hd_deg=sparse, active_mask=np.ones(N_FRAMES, dtype=bool), **common)
    assert not few.hd_all and not few.gain and few.place_all
