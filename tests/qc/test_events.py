"""Tests for hm2p.qc.events (synthetic traces only)."""

from __future__ import annotations

import json

import numpy as np
import pytest

from hm2p.calcium.events import detect_events, estimate_noise_probability
from hm2p.calcium.transients import detect_transients, detect_transients_single
from hm2p.qc import events as qev
from hm2p.qc.common import decode_u8

FPS = 10.0


def _trace(n_events: int = 8, T: int = 6000, amp: float = 1.0, seed: int = 0) -> tuple:
    """Noise with *n_events* transients; returns (trace, onset frames)."""
    rng = np.random.default_rng(seed)
    x = rng.normal(0, 0.05, T)
    on = np.linspace(300, T - 300, n_events).astype(int)
    for a in on:
        x[a : a + 40] += amp * np.exp(-np.arange(40) / 8.0)
    return x, on


def _ca(n_rois: int = 4, T: int = 6000) -> dict:
    dff = np.stack([_trace(4 + 3 * i, T, seed=i)[0] for i in range(n_rois)])
    spk = np.zeros((n_rois, T))
    for i in range(n_rois):
        for a in _trace(4 + 3 * i, T, seed=i)[1]:
            spk[i, a : a + 3] = 1.0
    raw = 100.0 * (1.0 + dff)
    return {
        "dff": dff,
        "event_masks": detect_events(dff, FPS, prob_onset=0.2, alpha=0.05),
        "spikes": spk,
        "F_raw": raw + 30.0,
        "Fneu_raw": np.full((n_rois, T), 30.0 / 0.7),
        "F_corr": np.clip(raw, 0, None),
        "roi_types": np.array([0, 0, 1, 2][:n_rois], dtype=np.uint8),
        "roi_keep": np.array([True, False, True, False][:n_rois]),
        "bad_imaging_frames": np.arange(T) >= T - 200,
    }


def test_intervals():
    on, off = qev.intervals([0, 1, 1, 0, 1])
    assert on.tolist() == [1, 4] and off.tolist() == [3, 5]
    on, off = qev.intervals(np.zeros(5))
    assert on.size == 0 and off.size == 0


def test_noise_sd_recovers_sd_and_ignores_transients_and_floor():
    x, _ = _trace()
    assert qev.noise_sd(x) == pytest.approx(0.05, rel=0.1)
    # frames at a floor would give differences of exactly 0
    y = x.copy()
    y[::2] = 0.0
    assert qev.noise_sd(y, y != 0) != 0
    assert np.isnan(qev.noise_sd(np.zeros(10)))
    assert np.isnan(qev.noise_sd(x, np.zeros(x.size, bool)))


def test_smooth_rectified_is_non_negative_and_smoother():
    x, _ = _trace()
    s = qev.smooth_rectified(x)
    assert s.min() >= 0 and s.shape == x.shape
    assert np.abs(np.diff(s)).mean() < np.abs(np.diff(x)).mean()


def test_detector_levels_order_and_dependence_on_activity():
    quiet, _ = _trace(2)
    busy, _ = _trace(60)
    lq, lb = qev.detector_levels(quiet), qev.detector_levels(busy)
    assert lq["centre"] < lq["onset"] < lq["keep"]
    assert lq["keep"] == pytest.approx(lq["centre"] + qev.Z_KEEP * lq["spread"])
    # same noise, more activity: the level rises
    assert lb["keep"] > 2 * lq["keep"]
    assert qev.detector_levels(np.zeros(100))["spread"] > 0


def test_noise_prob_with_own_model_equals_the_detector():
    x, _ = _trace()
    lv = qev.detector_levels(x)
    p = qev.noise_prob_with_model(qev.smooth_rectified(x), lv["centre"], lv["spread"])
    ref, _ = estimate_noise_probability(x)
    np.testing.assert_allclose(p, ref, atol=1e-9)
    assert p.min() >= 0 and p.max() <= 1


def test_mirror_counts():
    x, on = _trace(8)
    pos, neg = qev.mirror_counts(x)
    assert pos == 8 and neg == 0
    # downward transients are found only in the mirror image
    pos2, neg2 = qev.mirror_counts(-x)
    assert neg2 >= 1 and pos2 <= neg2
    # onsets on excluded frames are not counted
    ok = np.ones(x.size, bool)
    ok[: on[4] - 30] = False  # the onset frame is a few frames before the rise
    assert qev.mirror_counts(x, ok)[0] == 4
    assert qev.mirror_counts(x, np.zeros(x.size, bool)) == (0, 0)


def test_plain_dff_shape_and_baseline():
    c = _ca()
    d = qev.plain_dff(c["F_raw"], c["Fneu_raw"], FPS)
    assert d.shape == c["dff"].shape
    assert abs(np.median(d)) < 0.1
    assert qev.plain_dff(c["F_raw"][0], c["Fneu_raw"][0], FPS).shape == (1, c["dff"].shape[1])


def test_spike_bursts():
    s = np.zeros(100)
    s[10:13] = 0.5  # 1.5 spikes
    s[40:42] = 0.2  # 0.4 spikes: too few
    s[70] = 0.01  # below the per-frame level
    on, off, tot = qev.spike_bursts(s)
    assert on.tolist() == [10] and off.tolist() == [13] and tot[0] == pytest.approx(1.5)
    assert qev.spike_bursts(np.full(5, np.nan))[0].size == 0


def test_rise_delay_frames():
    x = np.zeros(200)
    x[100:140] = np.exp(-np.arange(40) / 8.0)
    assert qev.rise_delay_frames(x, 95, 130, back=10) == pytest.approx(5, abs=1)
    assert qev.rise_delay_frames(x, 100, 130, back=10) == pytest.approx(0, abs=1)
    assert isinstance(qev.rise_delay_frames(x, 0, 1, back=10), int)


def test_roi_event_metrics_counts_and_agreement():
    c = _ca()
    plain = qev.plain_dff(c["F_raw"], c["Fneu_raw"], FPS)
    m = qev.roi_event_metrics(
        c["dff"][0], c["event_masks"][0], FPS, c["spikes"][0], plain[0], c["F_corr"][0]
    )
    assert m["n_events"] == 4 and m["n_bursts"] == 4
    assert m["n_bursts_missed"] == 0 and m["ev_no_spikes"] == 0.0
    assert m["mirror_pos"] == 4 and m["mirror_neg"] == 0
    assert m["thr_onset"] < m["thr"] and m["thr_over_sd"] > 0
    assert m["rate"] == pytest.approx(4 / 10.0, rel=0.01)
    assert 0 < m["frac_time"] < 0.2 and m["n_long"] == 0
    json.dumps(m)


def test_roi_event_metrics_missed_bursts_false_events_and_masked_frames():
    x, on = _trace(6)
    em = np.zeros(x.size, bool)
    em[on[0] : on[0] + 30] = True  # one real event marked
    em[50:80] = True  # one event on noise
    spk = np.zeros(x.size)
    for a in on:
        spk[a : a + 3] = 1.0
    m = qev.roi_event_metrics(x, em, FPS, spk)
    assert m["n_events"] == 2 and m["n_no_spikes"] == 1 and m["ev_no_spikes"] == 0.5
    assert m["n_bursts"] == 6 and m["n_bursts_missed"] == 5
    assert m["spikes_outside"] == pytest.approx(5 / 6, abs=0.01)
    assert "mirror_pos" not in m and m["zero_frac"] is None
    # an event that starts on a masked frame is not counted
    bad = np.zeros(x.size, bool)
    bad[:100] = True
    assert qev.roi_event_metrics(x, em, FPS, spk, bad=bad)["n_events"] == 1
    # no events at all
    e = qev.roi_event_metrics(x, np.zeros(x.size, bool), FPS, spk)
    assert e["n_events"] == 0 and e["dur_med_s"] is None and e["ev_no_spikes"] is None
    assert e["bursts_missed"] == 1.0


def test_roi_event_metrics_long_event():
    x, _ = _trace(2)
    em = np.zeros(x.size, bool)
    em[1000:1300] = True  # 30 s
    m = qev.roi_event_metrics(x, em, FPS)
    assert m["n_long"] == 1 and m["dur_max_s"] == 30.0 and "n_bursts" not in m


def test_example_windows():
    c = _ca()
    plain = qev.plain_dff(c["F_raw"], c["Fneu_raw"], FPS)
    w = qev.example_windows(
        c["dff"][0], c["event_masks"][0], FPS, c["spikes"][0], plain[0], c["bad_imaging_frames"]
    )
    assert [x["kind"] for x in w] == ["busiest", "outside"]
    n = round(qev.WINDOW_S * FPS)
    for x in w:
        assert decode_u8(x["dff"]).size == n and decode_u8(x["smooth"]).size == n
        assert 0 <= x["start"] <= c["dff"].shape[1] - n
        assert {"plain", "spikes", "events"} <= set(x)
    assert w[0]["events"]  # the busiest window holds an event
    # without optional inputs, and with a trace shorter than the window
    short = qev.example_windows(c["dff"][0][:200], c["event_masks"][0][:200], FPS)
    assert decode_u8(short[0]["dff"]).size == 200 and "plain" not in short[0]
    json.dumps(w)


def test_pooled():
    rois = [
        {"n_events": 10, "n_bursts": 20, "n_bursts_missed": 10, "n_no_spikes": 1, "n_long": 1,
         "mirror_pos": 10, "mirror_neg": 1, "thr_over_sd": 6.0, "rate": 1.0, "rise_delay_s": 0.3},
        {"n_events": 10, "n_bursts": 5, "n_bursts_missed": 0, "n_no_spikes": 3, "n_long": 0,
         "mirror_pos": 10, "mirror_neg": 3, "thr_over_sd": 2.0, "rate": 2.0, "rise_delay_s": 0.1},
    ]  # fmt: skip
    p = qev._pooled(rois)
    assert p["n"] == 2 and p["n_events"] == 20
    assert p["bursts_missed"] == 0.4 and p["ev_no_spikes"] == 0.2 and p["mirror_ratio"] == 0.2
    assert p["thr_over_sd_hi"] == 0.5 and p["long_events"] == 0.05
    assert p["rho_events_bursts"] is None  # fewer than five cells
    e = qev._pooled([])
    assert e["n"] == 0 and e["bursts_missed"] is None and e["mirror_ratio"] is None
    many = [dict(rois[0], n_events=k, n_bursts=2 * k) for k in range(1, 7)]
    assert qev._pooled(many)["rho_events_bursts"] == 1.0


def test_summarise_events_and_overview_row():
    c = _ca()
    s, asset = qev.summarise_events(c, {"fps_imaging": FPS})
    json.dumps(s)
    json.dumps(asset)
    assert [r["i"] for r in s["rois"]] == [0, 1, 2]  # the artefact ROI is left out
    assert s["counts"] == {"soma": 2, "dend": 1}
    assert s["soma"]["n"] == 1 and s["dend"]["n"] == 1  # counted ROIs only
    assert s["has"] == {"spikes": True, "plain": True}
    assert s["masked_frac"] == pytest.approx(200 / 6000, abs=1e-4)
    assert set(asset["rois"]) == {"0", "1", "2"} and asset["fps"] == FPS
    o = qev.overview_row(s)
    assert o["n_soma"] == 1 and o["n_dend"] == 1 and o["bursts_missed"] == 0.0
    assert o["mirror_ratio"] == 0.0 and o["rate_med"] > 0


def test_summarise_events_minimal_inputs_and_errors():
    c = _ca()
    s, asset = qev.summarise_events(
        {"dff": c["dff"], "event_masks": c["event_masks"]}, {"fps_imaging": FPS}, with_traces=False
    )
    assert s["has"] == {"spikes": False, "plain": False} and asset["rois"] == {}
    assert len(s["rois"]) == 4 and "n_bursts" not in s["rois"][0]
    assert s["soma"]["ev_no_spikes"] is None and s["soma"]["mirror_ratio"] is None
    with pytest.raises(ValueError, match="fps"):
        qev.summarise_events(c, {})
    with pytest.raises(ValueError, match="dff"):
        qev.summarise_events(
            {"dff": c["dff"][0], "event_masks": c["event_masks"][0]}, {"fps_imaging": FPS}
        )


def _ca_with_transients(**kw) -> dict:
    ca = _ca(**kw)
    T = ca["dff"].shape[1]
    ca.update(
        detect_transients(ca["dff"], FPS, np.arange(T) / FPS, bad_frames=ca["bad_imaging_frames"])
    )
    return ca


def test_mirror_transient_counts():
    x, on = _trace()
    up, down = qev.mirror_transient_counts(x, FPS)
    assert up == len(on) and down == 0
    assert qev.mirror_transient_counts(-x, FPS) == (0, len(on))
    ok = np.ones(x.size, bool)
    ok[on[0] - 5 : on[0] + 60] = False
    assert qev.mirror_transient_counts(x, FPS, ok)[0] == len(on) - 1
    assert qev.mirror_transient_counts(np.zeros(500), FPS) == (0, 0)  # no noise, no level


def test_plain_dff_dark_level_raises_the_size_only():
    rng = np.random.default_rng(1)
    raw = 100.0 + rng.normal(0, 1, (1, 3000))
    raw[0, 1500:1520] += 50.0
    neu = np.full((1, 3000), 20.0)
    a = qev.plain_dff(raw, neu, FPS)[0]
    b = qev.plain_dff(raw, neu, FPS, dark_level=50.0)[0]
    # half of the baseline is the detector's offset, so dF/F is twice as large without it
    np.testing.assert_allclose(b / a, 2.0, rtol=0.06)


def test_transient_bounds():
    on, off = qev.transient_bounds([1.5, 10.2, 20.0], [5.1, np.nan, np.nan], [2, 12, 22], 30)
    assert on.tolist() == [1, 10, 20] and off.tolist() == [6, 20, 23]
    on, off = qev.transient_bounds([], [], [], 30)
    assert on.size == 0 and off.size == 0
    assert qev.transient_bounds([28.0], [40.0], [29], 30)[1].tolist() == [30]


def test_transient_bounds_cover_the_transient_mask():
    x, _ = _trace(n_events=20, T=3000)
    t = detect_transients_single(x, FPS)
    mask = np.zeros(x.size, bool)
    on, off = qev.transient_bounds(t.onset_frame, t.end_frame, t.peak_frame, x.size)
    for a, b in zip(on, off, strict=True):
        mask[a:b] = True
    np.testing.assert_array_equal(mask, t.mask)


def test_roi_transient_metrics():
    x, on = _trace()
    t = detect_transients_single(x, FPS)
    table = {k: getattr(t, k) for k in qev.TRANSIENT_COLUMNS}
    spk = np.zeros(x.size)
    for a in on[1:]:
        spk[a : a + 3] = 1.0  # the first transient has no spikes
    spk[on[0] + 200 : on[0] + 203] = 1.0  # and one burst has no transient
    m = qev.roi_transient_metrics(
        x, table, t.noise_sd, t.threshold, t.resting_level, FPS, spk, plain=x
    )
    assert m["n_events"] == len(on) and m["thr_over_sd"] == pytest.approx(5.0)
    assert m["n_no_spikes"] == 1 and m["n_bursts"] == len(on) and m["n_bursts_missed"] == 1
    assert (m["mirror_pos"], m["mirror_neg"]) == (len(on), 0)
    assert abs(m["rise_delay_s"]) < 0.2  # the onset is at the rise
    assert m["cut_frac"] == 0 and m["n_long"] == 0 and 0 < m["width_med_s"] < m["dur_med_s"]
    assert m["amp_med"] == pytest.approx(1.0, rel=0.2) and m["amp_over_sd_med"] > 10
    # no transients
    none = {k: np.zeros(0) for k in qev.TRANSIENT_COLUMNS}
    e = qev.roi_transient_metrics(x, none, 0.05, 0.25, 0.0, FPS)
    assert e["n_events"] == 0 and e["dur_med_s"] is None and e["rise_delay_s"] is None


def test_summarise_events_uses_the_transients_when_stored():
    ca = _ca_with_transients()
    s, asset = qev.summarise_events(ca, {"fps_imaging": FPS, "dark_level": 0.0})
    assert s["detector"] == "transients" and s["soma"]["n_events"] == 4
    assert s["percentile"]["soma"]["n"] == s["soma"]["n"] == 1
    assert all("n_percentile" in r for r in s["rois"])
    w = asset["rois"]["0"][0]
    assert w["onsets"] and all(0 <= v < len(decode_u8(w["dff"])) for v in w["onsets"])
    json.dumps([s, asset])
    ov = qev.overview_row(s)
    assert ov["dur_med_s"] > 0 and ov["bursts_missed"] == 0
    assert ov["percentile_bursts_missed"] == s["percentile"]["soma"]["bursts_missed"]
    # without the table: the percentile events, as before
    old, _ = qev.summarise_events(_ca(), {"fps_imaging": FPS})
    assert old["detector"] == "percentile" and "percentile" not in old
    assert qev.overview_row(old)["percentile_bursts_missed"] is None
