"""Tests for hm2p.calcium.transients (synthetic traces only)."""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from hm2p.calcium import transients as tr

FPS = 10.0


def _kernel(n: int, tau_s: float, sub: float = 0.0, tau_r: float = 0.05) -> np.ndarray:
    """Transient starting *sub* frames after index 0: fast rise, exponential decay, peak 1."""
    t = (np.arange(n) - sub) / FPS
    v = np.where(
        t > 0,
        (1 - np.exp(-np.clip(t, 0, None) / tau_r)) * np.exp(-np.clip(t, 0, None) / tau_s),
        0.0,
    )
    fine = np.linspace(0, 10, 100001)
    return v / np.max((1 - np.exp(-fine / tau_r)) * np.exp(-fine / tau_s))


def _trace(onsets=(300, 900, 1500, 2400), amp=1.0, tau=0.6, T=3000, noise=0.02, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(0, noise, T)
    for a in onsets:
        n = min(80, T - a)
        x[a : a + n] += amp * _kernel(n, tau)
    return x


def test_noise_sd_recovers_sd_and_ignores_transients():
    x = _trace(noise=0.02)
    assert tr.noise_sd(x) == pytest.approx(0.02, rel=0.1)
    assert np.isnan(tr.noise_sd(np.zeros(20)))
    # frames marked as not usable are left out of the differences
    y = x.copy()
    y[::3] = 0.0
    assert tr.noise_sd(y, y != 0) == pytest.approx(0.02, rel=0.25)
    assert np.isnan(tr.noise_sd(x, np.zeros(x.size, bool)))


def test_resting_level_is_the_mode_not_the_median():
    rng = np.random.default_rng(1)
    rest = rng.normal(0.0, 0.02, 6000)
    active = rng.normal(0.5, 0.02, 5000)  # active for almost half of the time
    v = np.concatenate([rest, active])
    assert abs(tr.resting_level(v, 0.02)) < 0.02
    assert np.median(v) > 0.02
    assert tr.resting_level(np.full(100, 0.3), 0.02) == pytest.approx(0.3)
    assert np.isnan(tr.resting_level(np.array([np.nan]), 0.02))


def test_find_peaks_above_noise_height_prominence_and_separation():
    s = np.zeros(400)
    s[100] = 1.0
    s[102] = 0.9  # within 0.3 s of the first: same transient
    s[200] = 0.3  # below the threshold of 5 x 0.1
    s[300:320] = 2.0
    s[310] = 2.2  # rides on a plateau: prominent against the trace around the plateau only
    pk = tr.find_peaks_above_noise(s, 0.0, 0.1, FPS, k=5.0)
    assert pk.tolist() == [100, 310]
    assert tr.find_peaks_above_noise(np.zeros(50), 0.0, 0.1, FPS).size == 0


def test_cross_down_and_cross_up_interpolate():
    y = np.array([0.0, 0.0, 1.0, 0.5, 0.0, 0.0])
    assert tr._cross_down(y, 2, 0.25, 6) == pytest.approx(3.5)
    assert np.isnan(tr._cross_down(y, 2, 0.25, 3))  # stops before the crossing
    assert np.isnan(tr._cross_down(y, 2, -1.0, 6))
    assert tr._cross_up(y, 0, 0.5, 2) == pytest.approx(1.5)
    assert np.isnan(tr._cross_up(y, 0, 2.0, 2))
    flat = np.array([1.0, 0.2, 0.2])
    assert tr._cross_down(flat, 0, 0.2, 3) == pytest.approx(1.0)


def test_measure_transients_onset_amplitude_decay_and_end():
    x = _trace(onsets=(300,), amp=1.0, tau=0.6, noise=0.005)
    m = tr.measure_transients(x, np.array([302]), 0.005, FPS, 0.0)
    assert m["peak_frame"][0] in (301, 302, 303)
    assert m["onset_frame"][0] == pytest.approx(300.0, abs=1.0)
    assert m["amplitude"][0] == pytest.approx(1.0, abs=0.1)
    assert abs(m["base"][0]) < 0.02
    # true half-decay of this shape is 0.46 s and it is down to 20 % after 1.14 s
    assert m["half_decay_s"][0] == pytest.approx(0.46, abs=0.1)
    assert (m["end_frame"][0] - m["onset_frame"][0]) / FPS == pytest.approx(1.14, abs=0.2)
    assert m["width_s"][0] == pytest.approx(0.57, abs=0.15)
    assert 0 <= m["rise_s"][0] < 0.4
    assert not m["cut"][0]


def test_measure_transients_cut_by_the_next_and_base_not_below_rest():
    x = _trace(onsets=(300, 304), amp=1.0, tau=1.5, noise=0.002)
    pk = np.array([302, 306])
    m = tr.measure_transients(x, pk, 0.002, FPS, 0.0)
    assert m["cut"].tolist() == [True, False]
    assert np.isnan(m["end_frame"][0]) and np.isfinite(m["end_frame"][1])
    assert m["base"][1] > 0.3  # the second starts on the decay of the first
    # a dip just before the rise is not taken as the baseline
    y = _trace(onsets=(300,), noise=0.002)
    y[296:300] -= 0.3
    assert tr.measure_transients(y, np.array([302]), 0.002, FPS, 0.0)["base"][0] == 0.0
    empty = tr.measure_transients(y, np.zeros(0, dtype=np.int64), 0.002, FPS, 0.0)
    assert all(v.size == 0 for v in empty.values())


def test_measure_transients_peak_at_the_edges():
    x = np.zeros(50)
    x[0] = 1.0
    x[49] = 1.0
    m = tr.measure_transients(x, np.array([0, 49]), 0.01, FPS, 0.0)
    assert m["peak_frame"].tolist() == [0, 49]
    assert m["cut"][1]  # no decay inside the recording


def test_transient_mask_spans_onset_to_end():
    onset = np.array([10.4, 30.2, 50.0])
    end = np.array([15.2, np.nan, np.nan])
    peak = np.array([11, 31, 52])
    m = tr.transient_mask(onset, end, peak, 60)
    assert m[10:16].all() and not m[9] and not m[16]
    assert m[30:50].all() and not m[29]  # cut: to the onset of the next
    assert m[50:53].all() and not m[53]  # last and cut: to its peak
    assert tr.transient_mask(np.zeros(0), np.zeros(0), np.zeros(0), 5).sum() == 0


def test_detect_transients_single_finds_each_transient_once():
    x = _trace()
    t = tr.detect_transients_single(x, FPS)
    assert t.peak_frame.size == 4
    np.testing.assert_allclose(t.onset_frame, [300, 900, 1500, 2400], atol=1.0)
    assert t.noise_sd == pytest.approx(0.02, rel=0.15)
    assert abs(t.resting_level) < 0.02
    assert t.threshold == pytest.approx(t.resting_level + 5 * t.noise_sd)
    assert t.mask.sum() > 0 and t.mask[305] and not t.mask[100]
    # pure noise: nothing at 5 SD
    rng = np.random.default_rng(3)
    assert tr.detect_transients_single(rng.normal(0, 0.02, 20000), FPS).peak_frame.size <= 1


def test_detect_transients_single_does_not_depend_on_activity():
    """A transient of the same height is found in a quiet and in a busy trace."""
    quiet = _trace(onsets=(1500,), amp=0.25, noise=0.02, T=6000)
    busy_on = tuple(range(100, 1300, 40)) + tuple(range(1700, 5900, 40))
    busy = _trace(onsets=busy_on, amp=1.0, noise=0.02, T=6000)
    busy[1500:1580] += 0.25 * _kernel(80, 0.6)
    for x in (quiet, busy):
        t = tr.detect_transients_single(x, FPS)
        assert np.any(np.abs(t.peak_frame - 1501) <= 2)


def test_detect_transients_single_bursts_are_counted_one_by_one():
    x = _trace(onsets=(300, 312, 324), amp=1.0, tau=0.4, noise=0.01)
    t = tr.detect_transients_single(x, FPS)
    assert t.peak_frame.size == 3


def test_detect_transients_single_masked_frames_floor_and_flat_trace():
    x = _trace()
    bad = np.zeros(x.size, bool)
    bad[880:960] = True
    t = tr.detect_transients_single(x, FPS, bad_frames=bad)
    assert t.peak_frame.size == 3 and not np.any((t.peak_frame > 880) & (t.peak_frame < 960))
    # a trace at its floor for half of the frames: noise comes from the other frames
    y = np.clip(x, 0, None)
    tf = tr.detect_transients_single(y, FPS, above_floor=y > 0)
    assert tf.peak_frame.size == 4 and tf.noise_sd > 0
    flat = tr.detect_transients_single(np.zeros(500), FPS)
    assert flat.peak_frame.size == 0 and np.isnan(flat.noise_sd) and flat.mask.sum() == 0


def test_frame_to_time():
    ft = 0.5 + np.arange(10) / FPS
    out = tr.frame_to_time(np.array([0.0, 2.5, np.nan]), ft)
    assert out[0] == pytest.approx(0.5) and out[1] == pytest.approx(0.75) and np.isnan(out[2])
    assert tr.frame_to_time(np.zeros(0), ft).size == 0


def test_detect_transients_table_and_schema():
    from hm2p.io.hdf5 import validate_ca_h5

    dff = np.stack([_trace(seed=0), _trace(onsets=(500,), seed=1), np.zeros(3000)]).astype(
        np.float32
    )
    ft = np.arange(3000) / FPS
    out = tr.detect_transients(dff, FPS, ft)
    assert out["transients/roi"].tolist() == [0, 0, 0, 0, 1]
    assert out["transients_roi/count"].tolist() == [4, 1, 0]
    assert out["transients/roi"].dtype == np.int32 and out["transient_masks"].dtype == bool
    assert out["transient_masks"].shape == dff.shape
    np.testing.assert_allclose(out["transients/onset_time"][:4], [30, 90, 150, 240], atol=0.1)
    assert np.all(out["transients/end_time"] > out["transients/peak_time"])
    assert np.isnan(out["transients_roi/noise_sd"][2])
    validate_ca_h5({"frame_times": ft, "dff": dff, **out})
    with pytest.raises(ValueError, match="dff"):
        tr.detect_transients(dff[0], FPS, ft)
    none = tr.detect_transients(np.zeros((2, 300), np.float32), FPS, np.arange(300) / FPS)
    assert none["transients/roi"].size == 0 and none["transients/cut"].dtype == bool


def test_detect_transients_uses_floor_and_masked_frames():
    dff = np.stack([np.clip(_trace(), 0, None)]).astype(np.float32)
    bad = np.zeros(3000, bool)
    bad[1480:1560] = True
    out = tr.detect_transients(dff, FPS, np.arange(3000) / FPS, f_corr=dff, bad_frames=bad)
    assert out["transients_roi/count"].tolist() == [3]


def test_schema_rejects_inconsistent_transients():
    from pandera.errors import SchemaError

    from hm2p.io.hdf5 import validate_ca_h5

    dff = np.stack([_trace()]).astype(np.float32)
    ft = np.arange(3000) / FPS
    out = tr.detect_transients(dff, FPS, ft)
    base = {"frame_times": ft, "dff": dff}
    with pytest.raises(SchemaError, match="transients"):
        validate_ca_h5({**base, **out, "transients/cut": out["transients/cut"][:2]})
    with pytest.raises(SchemaError, match="outside"):
        validate_ca_h5({**base, **out, "transients/roi": out["transients/roi"] + 5})
    with pytest.raises(SchemaError, match="n_rois"):
        validate_ca_h5({**base, **out, "transients_roi/count": np.zeros(3, np.int32)})
    with pytest.raises(SchemaError, match="transient_masks"):
        validate_ca_h5({**base, **out, "transient_masks": out["transient_masks"][:, :10]})


@settings(max_examples=30, deadline=None)
@given(
    amp=st.floats(0.3, 3.0),
    tau=st.floats(0.3, 1.5),
    sub=st.floats(0.0, 0.99),
    seed=st.integers(0, 1000),
)
def test_onset_and_ordering_hold_for_any_clear_transient(amp, tau, sub, seed):
    rng = np.random.default_rng(seed)
    x = rng.normal(0, 0.01, 1200)
    x[500:600] += amp * _kernel(100, tau, sub=sub)
    t = tr.detect_transients_single(x, FPS)
    hit = np.flatnonzero(np.abs(t.peak_frame - 502) <= 3)
    assert hit.size == 1
    i = hit[0]
    assert t.onset_frame[i] == pytest.approx(500 + sub, abs=1.0)
    assert t.onset_frame[i] <= t.peak_frame[i] < t.end_frame[i]
    assert t.amplitude[i] == pytest.approx(amp, rel=0.25)
    assert t.half_decay_s[i] > 0 and t.width_s[i] > 0


def test_decay_crossing_falls_back_to_the_unsmoothed_trace_and_is_never_before_the_peak():
    x = np.zeros(40)
    x[20] = 1.0  # one frame: the smoothed trace never reaches half of the unsmoothed height
    x[21] = 0.2
    from scipy import ndimage

    s = ndimage.gaussian_filter1d(x, tr.SMOOTH_SIGMA_FRAMES)
    assert s[20] < 0.5
    t = tr._decay_crossing(x, s, 20, 0.5, 40)
    assert 20 < t < 21
    # a broad transient is followed on the smoothed trace
    y = _trace(onsets=(300,), noise=0.0)
    sy = ndimage.gaussian_filter1d(y, tr.SMOOTH_SIGMA_FRAMES)
    assert tr._decay_crossing(y, sy, 301, 0.5, 400) == tr._cross_down(sy, 301, 0.5, 400)
    # already at the level at the peak: the crossing is the peak itself
    assert tr._decay_crossing(x, s, 20, 2.0, 40) == 20.0


def test_single_frame_transient_has_positive_decay_and_end_after_peak():
    rng = np.random.default_rng(5)
    x = rng.normal(0, 0.01, 600)
    x[300] += 1.0
    x[301] += 0.3
    t = tr.detect_transients_single(x, FPS)
    i = int(np.flatnonzero(t.peak_frame == 300)[0])
    assert t.half_decay_s[i] > 0 and t.width_s[i] > 0
    assert t.end_frame[i] > t.peak_frame[i] >= t.onset_frame[i]


def test_no_transient_with_its_largest_value_on_a_masked_frame():
    x = np.zeros(600)
    rng = np.random.default_rng(6)
    x += rng.normal(0, 0.01, 600)
    x[300] += 0.9  # the smoothed peak is at 300 or 301, the largest value at 301
    x[301] += 1.0
    x[302] += 0.9
    bad = np.zeros(600, bool)
    for f in (300, 301, 302):
        b = bad.copy()
        b[f] = True
        t = tr.detect_transients_single(x, FPS, bad_frames=b)
        assert not b[t.peak_frame].any()


def test_frames_after_a_dark_frame_are_not_a_transient():
    rng = np.random.default_rng(8)
    x = rng.normal(0, 0.01, 900)
    x[300:400] += _kernel(100, 3.0)  # one slow transient
    x[310] = 0.0  # one dark frame on its decay
    s = ndimage_smooth(x)
    # the smoothed trace has a second peak after the dark frame that passes the peak test ...
    pk = tr.find_peaks_above_noise(s, 0.0, 0.01, FPS)
    assert np.any((pk > 310) & (pk < 316))
    # ... but it does not rise above its own base, so it is not reported
    t = tr.detect_transients_single(x, FPS)
    assert not np.any((t.peak_frame > 310) & (t.peak_frame < 316))
    assert np.any(np.abs(t.onset_frame - 300) < 2)
    assert np.all(t.amplitude >= 5 * t.noise_sd)
    fin = np.isfinite(t.end_frame)
    assert np.all(t.end_frame[fin] >= t.peak_frame[fin]) and np.array_equal(~fin, t.cut)


def ndimage_smooth(x):
    from scipy import ndimage

    return ndimage.gaussian_filter1d(x, tr.SMOOTH_SIGMA_FRAMES)
