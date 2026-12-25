"""Tests for the frame selection of hm2p.pose.retrain (made-up likelihoods only)."""

from __future__ import annotations

import numpy as np
import pytest

from hm2p.pose.retrain import select_retraining_frames


def _likelihood(n: int = 3000) -> np.ndarray:
    rng = np.random.default_rng(42)
    return np.clip(rng.normal(0.9, 0.1, (n, 3)), 0, 1)


def test_stratified_selection() -> None:
    result = select_retraining_frames(_likelihood(), method="stratified", n_frames=20)
    assert len(result["indices"]) > 0
    assert result["method"] == "stratified"
    assert result["bins"] is not None


def test_worst_selection_takes_the_bad_stretch() -> None:
    likelihood = _likelihood()
    likelihood[500:1000] = 0.1
    result = select_retraining_frames(likelihood, method="worst", n_frames=5, min_spacing=30)
    indices = np.sort(result["indices"])
    assert len(indices) == 5
    assert ((indices >= 500) & (indices < 1000)).all()
    assert (np.diff(indices) >= 30).all()


def test_unknown_method() -> None:
    with pytest.raises(ValueError, match="Unknown method"):
        select_retraining_frames(_likelihood(), method="random")
