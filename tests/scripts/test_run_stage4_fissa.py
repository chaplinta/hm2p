"""Tests for ``scripts/run_stage4_fissa.py`` — FISSA reprocessing helpers.

Covers the pure alignment-validation function that gates the FISSA reprocessing
path: it must report a high rank correlation when the regenerated movie is
aligned to the existing ROI masks, and a low one when the movie is spatially
shifted relative to the masks (the failure mode the gate must catch).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "scripts"))

import run_stage4_fissa as rsf  # noqa: E402


def _synthetic_movie_and_masks(
    n_frames: int = 60,
    ly: int = 16,
    lx: int = 16,
    n_rois: int = 4,
    seed: int = 0,
) -> tuple[np.ndarray, list[np.ndarray], np.ndarray]:
    """Build a movie whose ROI pixels follow distinct per-ROI time courses.

    Each ROI is a small square with its own random temporal signal added on top
    of a shared background, so the mean over an ROI's mask tracks that ROI's
    signal. ``stored_F`` is computed as the mask-mean over the same movie, i.e.
    the ideal aligned re-extraction.
    """
    rng = np.random.default_rng(seed)
    background = rng.normal(100.0, 1.0, size=(n_frames, ly, lx))
    masks: list[np.ndarray] = []
    movie = background.copy()
    # Place ROIs on a grid so they do not overlap.
    centres = [(4, 4), (4, 11), (11, 4), (11, 11)][:n_rois]
    for cy, cx in centres:
        mask = np.zeros((ly, lx), dtype=bool)
        mask[cy - 1 : cy + 2, cx - 1 : cx + 2] = True
        signal = rng.normal(0.0, 20.0, size=n_frames)
        movie[:, mask] += signal[:, None]
        masks.append(mask)

    stored_F = np.stack([movie[:, m].mean(axis=1) for m in masks], axis=0)
    return movie, masks, stored_F


def test_aligned_movie_reports_high_correlation():
    movie, masks, stored_F = _synthetic_movie_and_masks()
    report = rsf.validate_movie_alignment(movie, masks, stored_F)
    assert report["n_rois"] == len(masks)
    assert report["n_evaluated"] == len(masks)
    # Mask-mean re-extraction of the same movie reproduces stored_F exactly.
    assert report["median_spearman"] > 0.99
    assert report["min_spearman"] > 0.99


def test_shifted_movie_reports_low_correlation():
    movie, masks, stored_F = _synthetic_movie_and_masks()
    # Roll the movie spatially so masks no longer cover their ROI pixels.
    shifted = np.roll(movie, shift=5, axis=2)
    report = rsf.validate_movie_alignment(shifted, masks, stored_F)
    # The gate (threshold 0.9) must reject this.
    assert report["median_spearman"] < 0.9


def test_empty_mask_is_skipped_not_evaluated():
    movie, masks, stored_F = _synthetic_movie_and_masks()
    masks[0] = np.zeros_like(masks[0])  # ROI with no pixels
    report = rsf.validate_movie_alignment(movie, masks, stored_F)
    assert report["n_rois"] == len(masks)
    assert report["n_evaluated"] == len(masks) - 1


def test_constant_trace_is_skipped():
    movie, masks, stored_F = _synthetic_movie_and_masks()
    # Make ROI 1's stored trace constant -> spearman undefined -> skipped.
    stored_F[1, :] = 7.0
    report = rsf.validate_movie_alignment(movie, masks, stored_F)
    assert report["n_evaluated"] == len(masks) - 1


def test_all_masks_empty_returns_nan_report():
    movie, masks, stored_F = _synthetic_movie_and_masks()
    masks = [np.zeros_like(m) for m in masks]
    report = rsf.validate_movie_alignment(movie, masks, stored_F)
    assert report["n_evaluated"] == 0
    assert np.isnan(report["median_spearman"])
    assert np.isnan(report["min_spearman"])


def test_roi_count_mismatch_raises():
    movie, masks, stored_F = _synthetic_movie_and_masks()
    with pytest.raises(ValueError, match="ROIs"):
        rsf.validate_movie_alignment(movie, masks[:-1], stored_F)


def test_frame_count_mismatch_raises():
    movie, masks, stored_F = _synthetic_movie_and_masks()
    with pytest.raises(ValueError, match="frames"):
        rsf.validate_movie_alignment(movie[:-1], masks, stored_F)


class TestRegenerateRegisteredBinary:
    """Registration is repeated with the settings of the Stage 1 run (fake Suite2p)."""

    @staticmethod
    def _fake_suite2p(captured: dict):
        from unittest.mock import MagicMock

        mock = MagicMock()
        mock.default_settings.return_value = {
            "fs": 10.0, "tau": 1.0, "run": {"do_deconvolution": True}, "io": {"delete_bin": True},
            "registration": {"block_size": (128, 128)}, "detection": {"sparsery_settings": {}},
            "extraction": {}, "classification": {},
        }  # fmt: skip

        def run_s2p(db, settings):
            captured.update(db=db, settings=settings)
            plane0 = Path(db["save_path0"]) / "suite2p" / "plane0"
            plane0.mkdir(parents=True)
            (plane0 / "data.bin").write_bytes(b"\x00")

        mock.run_s2p = run_s2p
        return mock

    def test_stored_settings_are_used(self, tmp_path):
        from unittest.mock import patch

        stored = {
            "fs": 9.0, "tau": 0.7, "run": {"do_registration": 1, "do_detection": True},
            "io": {"delete_bin": True},
            "registration": {"block_size": (32, 32), "two_step_registration": True},
            "classification": {
                "classifier_path": "/elsewhere/c.npy", "use_builtin_classifier": False,
            },
        }  # fmt: skip
        captured: dict = {}
        tiffs = tmp_path / "tiffs"
        tiffs.mkdir()
        with patch.dict("sys.modules", {"suite2p": self._fake_suite2p(captured)}):
            plane0 = rsf.regenerate_registered_binary(
                tiffs, tmp_path / "out", fps=9.77, tau=0.7,
                stored_settings=stored, stored_db={"keep_movie_raw": True}, bad_frames=[(4, 6)],
            )  # fmt: skip
        assert (plane0 / "data.bin").exists()
        got = captured["settings"]
        assert got["registration"] == {"block_size": (32, 32), "two_step_registration": True}
        assert got["fs"] == 9.77 and got["tau"] == 0.7
        assert got["io"]["delete_bin"] is False
        assert got["run"]["do_detection"] is False and got["run"]["do_registration"] is True
        assert got["classification"] == {"classifier_path": None, "use_builtin_classifier": True}
        assert captured["db"]["keep_movie_raw"] is True
        np.testing.assert_array_equal(np.load(tiffs / "bad_frames.npy"), [4, 5])
        # the stored dictionary is not changed
        assert stored["io"]["delete_bin"] is True and stored["run"]["do_detection"] is True

    def test_without_stored_settings_the_october_profile_is_used(self, tmp_path):
        from unittest.mock import patch

        captured: dict = {}
        tiffs = tmp_path / "tiffs"
        tiffs.mkdir()
        with patch.dict("sys.modules", {"suite2p": self._fake_suite2p(captured)}):
            rsf.regenerate_registered_binary(tiffs, tmp_path / "out", fps=9.77, tau=1.5)
        got = captured["settings"]
        assert got["registration"]["block_size"] == (96, 96) and got["tau"] == 1.5
        assert captured["db"]["keep_movie_raw"] is False
        assert not (tiffs / "bad_frames.npy").exists()

    def test_missing_binary_raises(self, tmp_path):
        from unittest.mock import MagicMock, patch

        mock = MagicMock()
        mock.default_settings.return_value = {
            "run": {}, "io": {}, "registration": {},
            "detection": {}, "extraction": {}, "classification": {},
        }  # fmt: skip
        mock.run_s2p = lambda db, settings: None
        (tmp_path / "tiffs").mkdir()
        with (
            patch.dict("sys.modules", {"suite2p": mock}),
            pytest.raises(RuntimeError, match="data.bin"),
        ):
            rsf.regenerate_registered_binary(
                tmp_path / "tiffs", tmp_path / "out", fps=9.77, tau=1.5
            )
