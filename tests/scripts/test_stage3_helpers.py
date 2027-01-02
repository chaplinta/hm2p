"""Tests for helper functions in scripts/pipeline/run_stage3_kinematics.py."""

from __future__ import annotations

import inspect
import sys
from pathlib import Path

import numpy as np
import pytest

from hm2p.kinematics.compute import run
from hm2p.kinematics.maze_frame import scale_from_outline

# Add scripts to path so we can import the module
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "scripts" / "pipeline"))

from run_stage3_kinematics import (
    _extract_dlc_provenance,
    config_kwargs,
    max_dist_kwargs,
    parse_bad_behav_times,
    parse_meta_frame,
    parse_meta_txt,
    plausibility_kwargs,
)


class TestPlausibilityKwargs:
    def test_default_and_off(self):
        assert plausibility_kwargs(True, None) == {}
        assert plausibility_kwargs(True, []) == {}
        assert plausibility_kwargs(False, ["hd_allow_single=true"]) == {"plausibility": None}

    def test_overrides_keep_the_type_of_the_field(self):
        from hm2p.kinematics.plausibility import DEFAULT_LIMITS

        limits = plausibility_kwargs(
            True, ["hd_allow_single=false", "min_head_estimates=2", "max_ahv_deg_s = 1200"]
        )["plausibility"]
        assert limits.hd_allow_single is False
        assert limits.min_head_estimates == 2 and isinstance(limits.min_head_estimates, int)
        assert limits.max_ahv_deg_s == 1200.0
        assert limits.hd_max_dev_deg == DEFAULT_LIMITS.hd_max_dev_deg

    @pytest.mark.parametrize(
        "item",
        [
            "unknown=1",
            "hd_allow_single",
            "hd_allow_single=yes",
            "max_ahv_deg_s=fast",
            "max_ahv_deg_s=0",
            "min_head_estimates=1.5",
        ],
    )
    def test_bad_override_raises(self, item):
        with pytest.raises(ValueError):
            plausibility_kwargs(True, [item])


class TestConfigKwargs:
    def test_pipeline_yaml_and_defaults_of_run_agree(self):
        kwargs = config_kwargs()
        params = inspect.signature(run).parameters
        assert set(kwargs) <= set(params)
        for name in ("confidence_threshold", "gap_fill_frames", "speed_active_threshold"):
            assert kwargs[name] == params[name].default, name
        assert kwargs["plausibility"] == params["plausibility"].default

    def test_values_come_from_the_file(self, tmp_path):
        path = tmp_path / "pipeline.yaml"
        path.write_text("pose_gap_fill_frames: 9\npose_plausibility: null\n")
        kwargs = config_kwargs(path)
        assert kwargs["gap_fill_frames"] == 9
        assert kwargs["plausibility"] is None


class TestMaxDistKwargs:
    def test_option_not_given_leaves_the_default(self):
        assert max_dist_kwargs(None) == {}

    @pytest.mark.parametrize("value", ["none", "None", " off "])
    def test_none_or_off_switches_the_filter_off(self, value):
        assert max_dist_kwargs(value) == {"max_dist_from_centre_mm": None}

    def test_number_is_the_distance_in_mm(self):
        assert max_dist_kwargs("80") == {"max_dist_from_centre_mm": 80.0}
        assert max_dist_kwargs("120.5") == {"max_dist_from_centre_mm": 120.5}

    @pytest.mark.parametrize("value", ["0", "-10", "abc"])
    def test_invalid_value_raises(self, value):
        with pytest.raises(ValueError):
            max_dist_kwargs(value)


# ---------------------------------------------------------------------------
# parse_bad_behav_times
# ---------------------------------------------------------------------------


class TestParseBadBehavTimes:
    def test_empty_string(self):
        assert parse_bad_behav_times("") == []

    def test_whitespace_only(self):
        assert parse_bad_behav_times("   ") == []

    def test_question_mark(self):
        assert parse_bad_behav_times("?") == []

    def test_question_mark_with_whitespace(self):
        assert parse_bad_behav_times("  ?  ") == []

    def test_none_input(self):
        assert parse_bad_behav_times(None) == []

    def test_single_interval(self):
        result = parse_bad_behav_times("11:10-11:30")
        assert result == [(670.0, 690.0)]

    def test_multiple_intervals(self):
        result = parse_bad_behav_times("11:10-11:30;13:20-21:00")
        assert len(result) == 2
        assert result[0] == (670.0, 690.0)
        assert result[1] == (800.0, 1260.0)

    def test_end_keyword(self):
        result = parse_bad_behav_times("27:00-end")
        assert len(result) == 1
        assert result[0] == (1620.0, 999999.0)

    def test_mixed_intervals_and_end(self):
        result = parse_bad_behav_times("11:10-11:30;13:20-21:00;27:00-end")
        assert len(result) == 3
        assert result[0] == (670.0, 690.0)
        assert result[1] == (800.0, 1260.0)
        assert result[2] == (1620.0, 999999.0)

    def test_zero_time(self):
        result = parse_bad_behav_times("0:00-1:00")
        assert result == [(0.0, 60.0)]

    def test_large_minutes(self):
        result = parse_bad_behav_times("120:30-125:45")
        assert result == [(7230.0, 7545.0)]

    def test_whitespace_around_segments(self):
        result = parse_bad_behav_times("  1:00-2:00 ; 3:00-4:00  ")
        assert len(result) == 2
        assert result[0] == (60.0, 120.0)
        assert result[1] == (180.0, 240.0)

    def test_whitespace_around_dash(self):
        result = parse_bad_behav_times("1:00 - 2:00")
        assert result == [(60.0, 120.0)]

    def test_trailing_semicolon(self):
        result = parse_bad_behav_times("1:00-2:00;")
        assert len(result) == 1
        assert result[0] == (60.0, 120.0)

    def test_return_types_are_float(self):
        result = parse_bad_behav_times("5:30-10:15")
        assert isinstance(result[0][0], float)
        assert isinstance(result[0][1], float)

    def test_invalid_segment_skipped(self, capsys):
        result = parse_bad_behav_times("garbage")
        assert result == []
        captured = capsys.readouterr()
        assert "WARNING" in captured.out

    def test_partial_invalid_keeps_valid(self, capsys):
        result = parse_bad_behav_times("1:00-2:00;bad;3:00-4:00")
        assert len(result) == 2
        assert result[0] == (60.0, 120.0)
        assert result[1] == (180.0, 240.0)
        captured = capsys.readouterr()
        assert "WARNING" in captured.out

    def test_seconds_conversion_accuracy(self):
        # 5 minutes 30 seconds = 330 seconds
        result = parse_bad_behav_times("5:30-6:00")
        assert result[0][0] == 330.0
        assert result[0][1] == 360.0

    def test_single_second_values(self):
        result = parse_bad_behav_times("0:01-0:02")
        assert result == [(1.0, 2.0)]

    def test_same_start_end(self):
        result = parse_bad_behav_times("5:00-5:00")
        assert result == [(300.0, 300.0)]


# ---------------------------------------------------------------------------
# parse_meta_txt
# ---------------------------------------------------------------------------


class TestParseMetaTxt:
    CORNERS = [[171.0, 100.0], [788.0, 98.0], [790.0, 523.0], [173.0, 526.0]]

    def _write_meta(
        self,
        path: Path,
        mm_per_pix: float,
        corners: list[list[float]],
        crop_x: int = 108,
        crop_y: int = 261,
        crop_wh: tuple[int, int] = (832, 608),
        raw: list[list[float]] | None = None,
    ):
        lines = [
            "[crop]",
            f"x = {crop_x}",
            f"y = {crop_y}",
            f"width = {crop_wh[0]}",
            f"height = {crop_wh[1]}",
            "",
            "[scale]",
            f"mm_per_pix = {mm_per_pix}",
            "",
            "[roi]",
        ]
        for i, (x, y) in enumerate(raw or [], start=1):
            lines.append(f"x{i}_raw = {x}")
            lines.append(f"y{i}_raw = {y}")
        for i, (x, y) in enumerate(corners, start=1):
            lines.append(f"x{i} = {x}")
            lines.append(f"y{i} = {y}")
        path.write_text("\n".join(lines))

    def test_basic_parsing(self, tmp_path):
        meta = tmp_path / "meta.txt"
        self._write_meta(meta, 0.1234, self.CORNERS)
        mm_per_pix, result_corners, camera_center, maze_rot = parse_meta_txt(meta)
        # from the outline, not the hand-measured value
        assert mm_per_pix == pytest.approx(scale_from_outline(np.array(self.CORNERS)))
        assert parse_meta_frame(meta)[1]["scale_mm_per_px_meta"] == pytest.approx(0.1234)
        np.testing.assert_allclose(result_corners, np.array(self.CORNERS))
        assert isinstance(mm_per_pix, float) and isinstance(result_corners, np.ndarray)
        assert result_corners.shape == (4, 2)
        assert isinstance(camera_center, tuple) and len(camera_center) == 2
        assert isinstance(maze_rot, float) and abs(maze_rot) < 1.0

    def test_camera_center_computation(self, tmp_path):
        meta = tmp_path / "meta.txt"
        self._write_meta(meta, 0.5, self.CORNERS, crop_x=108, crop_y=261)
        _, _, (cx, cy), _ = parse_meta_txt(meta)
        assert cx == pytest.approx(1280 / 2 - 108)
        assert cy == pytest.approx(1024 / 2 - 261)
        self._write_meta(meta, 0.5, self.CORNERS, crop_x=0, crop_y=0)
        _, _, (cx, cy), _ = parse_meta_txt(meta)
        assert (cx, cy) == (640.0, 512.0)

    def test_corners_are_ordered_by_position(self, tmp_path):
        meta = tmp_path / "meta.txt"
        self._write_meta(meta, 1.0, self.CORNERS[::-1])
        _, result_corners, _, _ = parse_meta_txt(meta)
        np.testing.assert_allclose(result_corners, np.array(self.CORNERS))

    def test_fractional_corners(self, tmp_path):
        meta = tmp_path / "meta.txt"
        corners = [[10.5, 20.3], [630.7, 22.1], [628.9, 460.2], [9.4, 458.6]]
        self._write_meta(meta, 0.0, corners)
        mm_per_pix, result_corners, _, _ = parse_meta_txt(meta)
        assert mm_per_pix == pytest.approx(scale_from_outline(np.array(corners)))
        np.testing.assert_allclose(result_corners, np.array(corners), atol=1e-10)

    def test_turned_video_and_frame_details(self, tmp_path):
        # crop taller than wide: the tracked video is the crop turned 90 degrees
        meta = tmp_path / "meta.txt"
        stored = [[124.0, 120.0], [554.0, 120.0], [554.0, 709.0], [124.0, 709.0]]
        raw = [[x + 269, y + 98] for x, y in stored]
        self._write_meta(meta, 0.8, stored, crop_x=269, crop_y=98, crop_wh=(672, 832), raw=raw)
        with pytest.raises(ValueError, match="neither 0 nor 180"):
            parse_meta_frame(meta)  # a turned video needs the sheet orientation of 90
        mm_per_pix, frame = parse_meta_frame(meta, 90.0)
        assert mm_per_pix == pytest.approx(frame["scale_mm_per_px"])
        assert frame["scale_mm_per_px_meta"] == pytest.approx(0.8)
        assert frame["rotation_deg"] == pytest.approx(0.0)
        assert frame["video_turned"] is True and frame["roi_source"] == "raw"
        np.testing.assert_allclose(
            frame["maze_corners_px"], [[120, 118], [709, 118], [709, 548], [120, 548]]
        )
        assert frame["camera_center_px"] == (512.0 - 98, 672 - (640.0 - 269))
        _, corners, centre, rot = parse_meta_txt(meta, 90.0)
        np.testing.assert_allclose(corners, frame["maze_corners_px"])
        assert centre == frame["camera_center_px"] and rot == pytest.approx(0.0)

    def test_orientation_180_leaves_a_half_turn(self, tmp_path):
        meta = tmp_path / "meta.txt"
        self._write_meta(meta, 0.5, self.CORNERS)
        _, frame = parse_meta_frame(meta, 180.0)
        assert frame["remaining_turn_deg"] == 180.0
        assert frame["rotation_deg"] == pytest.approx(180.0 + frame["maze_rotation_deg"])
        np.testing.assert_allclose(frame["maze_corners_px"][0], self.CORNERS[2])

    def test_unusable_outline_raises(self, tmp_path):
        meta = tmp_path / "meta.txt"
        self._write_meta(meta, 0.5, [[10, 20], [30, 40], [50, 60], [70, 80]])
        with pytest.raises(ValueError, match="no usable maze outline"):
            parse_meta_txt(meta)

    def test_missing_scale_section_raises(self, tmp_path):
        meta = tmp_path / "meta.txt"
        meta.write_text(
            "[crop]\nx = 0\ny = 0\nwidth = 100\nheight = 100\n[roi]\nx1 = 10\ny1 = 20\nx2 = 30\ny2 = 40\nx3 = 50\ny3 = 60\nx4 = 70\ny4 = 80\n"
        )
        with pytest.raises(KeyError):
            parse_meta_txt(meta)

    def test_missing_roi_section_raises(self, tmp_path):
        meta = tmp_path / "meta.txt"
        meta.write_text(
            "[crop]\nx = 0\ny = 0\nwidth = 100\nheight = 100\n[scale]\nmm_per_pix = 0.1\n"
        )
        with pytest.raises(KeyError):
            parse_meta_txt(meta)

    def test_missing_corner_key_raises(self, tmp_path):
        meta = tmp_path / "meta.txt"
        content = "[crop]\nx = 0\ny = 0\nwidth = 100\nheight = 100\n[scale]\nmm_per_pix = 0.1\n[roi]\nx1 = 10\ny1 = 20\nx2 = 30\ny2 = 40\nx3 = 50\ny3 = 60\n"
        meta.write_text(content)
        with pytest.raises((KeyError, configparser.NoOptionError)):
            parse_meta_txt(meta)

    def test_nonexistent_file_raises(self, tmp_path):
        meta = tmp_path / "nonexistent.txt"
        with pytest.raises(FileNotFoundError):
            parse_meta_txt(meta)

    def test_extra_sections_ignored(self, tmp_path):
        meta = tmp_path / "meta.txt"
        content = (
            "[crop]\nx = 0\ny = 0\nwidth = 100\nheight = 100\n"
            "[scale]\nmm_per_pix = 0.25\n"
            "[roi]\nx1=10\ny1=20\nx2=710\ny2=20\nx3=710\ny3=520\nx4=10\ny4=520\n"
            "[extra]\nfoo = bar\n"
        )
        meta.write_text(content)
        mm_per_pix, corners, _, _ = parse_meta_txt(meta)
        assert mm_per_pix == pytest.approx(scale_from_outline(corners))
        assert corners.shape == (4, 2)


# Need configparser for the raises test
import configparser

# ---------------------------------------------------------------------------
# _extract_dlc_provenance
# ---------------------------------------------------------------------------


class TestExtractDlcProvenance:
    """Tests use DLC filename patterns matching actual project output.

    DLC names output files as::

        <video_stem>DLC_<arch>_<project><shuffleN>_snapshot-best-<iter>.h5

    where ``<project>`` may contain hyphens and the ``shuffleN`` suffix is
    appended directly to the project name (no underscore separator).
    """

    def test_superanimal_baseline_no_arch_tag(self):
        # SuperAnimal output: no Hrnet/Resnet in name, no snapshot marker.
        fname = "20220804DLC_superanimal_topviewmouse.h5"
        model, snap = _extract_dlc_provenance(fname)
        assert model == "superanimal_topviewmouse"
        assert snap == "superanimal"

    def test_finetuned_hrnet_snapshot_with_project_name(self):
        # Realistic DLC output from the actual project.
        # DLC appends shuffleN directly to the project name.
        fname = "20220804DLC_HrnetW32_hm2p-retrainMar20-trainset80shuffle1_snapshot-best-200000.h5"
        model, snap = _extract_dlc_provenance(fname)
        assert snap == "200000"
        assert isinstance(model, str)

    def test_finetuned_resnet_snapshot(self):
        fname = "sessionDLC_Resnet50_myproject-johnshuffle2_snapshot-best-50000.h5"
        model, snap = _extract_dlc_provenance(fname)
        assert snap == "50000"
        assert isinstance(model, str)

    def test_hrnet_with_underscore_snapshot_separator(self):
        # Some DLC versions use snapshot_best_N instead of snapshot-best-N.
        fname = "vidDLC_HrnetW32_projshuffle1_snapshot_best_100000.h5"
        model, snap = _extract_dlc_provenance(fname)
        assert snap == "100000"

    def test_no_snapshot_number_returns_unknown_snap(self):
        # Hrnet in name but no snapshot-best marker.
        fname = "vidDLC_HrnetW32_myprojshuffle1.h5"
        model, snap = _extract_dlc_provenance(fname)
        # is_finetuned is True because of Hrnet, but snap can't be parsed
        assert snap == "unknown"

    def test_plain_file_no_dlc_tag(self):
        # Plain filename with no DLC markers → treated as SuperAnimal baseline.
        fname = "pose_output.h5"
        model, snap = _extract_dlc_provenance(fname)
        assert model == "superanimal_topviewmouse"
        assert snap == "superanimal"

    def test_returns_strings(self):
        fname = "20220804DLC_HrnetW32_projshuffle1_snapshot-best-99000.h5"
        model, snap = _extract_dlc_provenance(fname)
        assert isinstance(model, str)
        assert isinstance(snap, str)

    def test_resnet_uppercase_detected(self):
        fname = "vidDLC_Resnet101_testproj2026shuffle1_snapshot-best-300000.h5"
        model, snap = _extract_dlc_provenance(fname)
        assert snap == "300000"

    def test_lowercase_arch_not_detected_as_finetuned(self):
        # 'Hrnet' check is case-sensitive — lowercase 'hrnet' is not detected.
        fname = "20220804DLC_hrnet_w32_projshuffle1.h5"
        model, snap = _extract_dlc_provenance(fname)
        assert model == "superanimal_topviewmouse"
        assert snap == "superanimal"

    def test_snapshot_number_is_string(self):
        fname = "vidDLC_HrnetW32_projshuffle1_snapshot-best-500.h5"
        _, snap = _extract_dlc_provenance(fname)
        assert isinstance(snap, str)
        assert snap == "500"
