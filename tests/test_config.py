"""Tests for config.py — PipelineConfig + YAML loading."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from hm2p.config import PipelineConfig, load_config

# ---------------------------------------------------------------------------
# PipelineConfig defaults
# ---------------------------------------------------------------------------


class TestPipelineConfigDefaults:
    def test_default_compute_profile(self) -> None:
        cfg = PipelineConfig()
        assert cfg.compute_profile == "local"

    def test_default_data_root(self) -> None:
        cfg = PipelineConfig()
        assert cfg.data_root == Path("data")

    def test_default_neuropil_coefficient(self) -> None:
        cfg = PipelineConfig()
        assert cfg.neuropil_coefficient == 0.7

    def test_default_cascade_model(self) -> None:
        cfg = PipelineConfig()
        assert "Global_EXC" in cfg.cascade_model

    def test_override_via_kwargs(self) -> None:
        cfg = PipelineConfig(compute_profile="aws-batch", neuropil_coefficient=0.5)
        assert cfg.compute_profile == "aws-batch"
        assert cfg.neuropil_coefficient == 0.5

    def test_invalid_compute_profile_raises(self) -> None:
        with pytest.raises(ValidationError):
            PipelineConfig(compute_profile="nonexistent")

    def test_neuropil_coefficient_bounds(self) -> None:
        with pytest.raises(ValidationError):
            PipelineConfig(neuropil_coefficient=1.5)
        with pytest.raises(ValidationError):
            PipelineConfig(neuropil_coefficient=-0.1)

    def test_pose_confidence_bounds(self) -> None:
        with pytest.raises(ValidationError):
            PipelineConfig(pose_confidence_threshold=1.5)

    def test_pose_max_dist_from_centre(self) -> None:
        assert PipelineConfig().pose_max_dist_from_centre_mm == 100.0
        assert (
            PipelineConfig(pose_max_dist_from_centre_mm=None).pose_max_dist_from_centre_mm is None
        )
        assert PipelineConfig(pose_max_dist_from_centre_mm=80).pose_max_dist_from_centre_mm == 80.0
        with pytest.raises(ValidationError):
            PipelineConfig(pose_max_dist_from_centre_mm=0.0)

    def test_pose_plausibility(self) -> None:
        from dataclasses import asdict, replace

        from hm2p.kinematics.plausibility import DEFAULT_LIMITS

        cfg = PipelineConfig()
        assert cfg.pose_plausibility == asdict(DEFAULT_LIMITS)
        assert cfg.plausibility_limits() == DEFAULT_LIMITS
        # null switches the rules off
        off = PipelineConfig(pose_plausibility=None)
        assert off.pose_plausibility is None and off.plausibility_limits() is None
        # limits that are not named keep their default
        part = PipelineConfig(pose_plausibility={"hd_allow_single": False, "max_ahv_deg_s": 1200})
        assert part.plausibility_limits() == replace(
            DEFAULT_LIMITS, hd_allow_single=False, max_ahv_deg_s=1200.0
        )
        assert part.pose_plausibility["min_body_keypoints"] == 2
        for bad in (
            {"no_such_limit": 1},
            {"hd_allow_single": 1},
            {"max_ahv_deg_s": 0},
            {"min_body_keypoints": 1.5},
        ):
            with pytest.raises(ValidationError):
                PipelineConfig(pose_plausibility=bad)

    def test_movement_state(self, tmp_path: Path) -> None:
        from dataclasses import asdict, replace

        from hm2p.kinematics.movement_states import DEFAULT_PARAMS

        cfg = PipelineConfig()
        assert cfg.movement_state == asdict(DEFAULT_PARAMS)
        assert cfg.movement_state_params() == DEFAULT_PARAMS
        # limits that are not named keep their default; null means the defaults
        part = PipelineConfig(movement_state={"min_duration_s": 1})
        assert part.movement_state_params() == replace(DEFAULT_PARAMS, min_duration_s=1.0)
        assert PipelineConfig(movement_state=None).movement_state_params() == DEFAULT_PARAMS
        for bad in ({"no_such_limit": 1}, {"min_duration_s": 0}, {"smooth_polyorder": 1.5}, 3):
            with pytest.raises(ValidationError):
                PipelineConfig(movement_state=bad)
        # the limits listed in config/pipeline.yaml are the defaults of the code
        repo_yaml = Path(__file__).resolve().parent.parent / "config" / "pipeline.yaml"
        assert load_config(repo_yaml).movement_state_params() == DEFAULT_PARAMS
        yaml_path = tmp_path / "pipeline.yaml"
        yaml_path.write_text("movement_state:\n  travel_displacement_cm: 3.0\n")
        assert load_config(yaml_path).movement_state_params().travel_displacement_cm == 3.0

    def test_pose_plausibility_in_pipeline_yaml(self, tmp_path: Path) -> None:
        from hm2p.kinematics.plausibility import DEFAULT_LIMITS

        # the limits listed in config/pipeline.yaml are the defaults of the code
        repo_yaml = Path(__file__).resolve().parent.parent / "config" / "pipeline.yaml"
        assert load_config(repo_yaml).plausibility_limits() == DEFAULT_LIMITS
        yaml_path = tmp_path / "pipeline.yaml"
        yaml_path.write_text("pose_plausibility:\n  gate_pad_frames: 0\n")
        assert load_config(yaml_path).plausibility_limits().gate_pad_frames == 0
        yaml_path.write_text("pose_plausibility: null\n")
        assert load_config(yaml_path).plausibility_limits() is None


# ---------------------------------------------------------------------------
# load_config — YAML loading
# ---------------------------------------------------------------------------


class TestLoadConfig:
    def test_loads_defaults_when_no_yaml(self, tmp_path: Path) -> None:
        """When YAML doesn't exist, returns defaults."""
        cfg = load_config(tmp_path / "nonexistent.yaml")
        assert cfg.compute_profile == "local"
        assert cfg.neuropil_coefficient == 0.7

    def test_loads_from_yaml(self, tmp_path: Path) -> None:
        """YAML values override defaults."""
        yaml_path = tmp_path / "pipeline.yaml"
        yaml_path.write_text(
            "compute_profile: local-gpu\n"
            "neuropil_coefficient: 0.5\n"
            "pose_confidence_threshold: 0.8\n"
        )
        cfg = load_config(yaml_path)
        assert cfg.compute_profile == "local-gpu"
        assert cfg.neuropil_coefficient == 0.5
        assert cfg.pose_confidence_threshold == 0.8

    def test_partial_yaml_uses_defaults_for_rest(self, tmp_path: Path) -> None:
        """YAML with only some keys still gets defaults for others."""
        yaml_path = tmp_path / "partial.yaml"
        yaml_path.write_text("neuropil_coefficient: 0.6\n")
        cfg = load_config(yaml_path)
        assert cfg.neuropil_coefficient == 0.6
        assert cfg.compute_profile == "local"  # default
        assert cfg.dff_baseline_window_s == 60.0  # default

    def test_empty_yaml_returns_defaults(self, tmp_path: Path) -> None:
        """Empty YAML file returns all defaults."""
        yaml_path = tmp_path / "empty.yaml"
        yaml_path.write_text("")
        cfg = load_config(yaml_path)
        assert cfg.compute_profile == "local"

    def test_real_pipeline_yaml(self) -> None:
        """The actual config/pipeline.yaml loads successfully."""
        yaml_path = Path(__file__).resolve().parent.parent / "config" / "pipeline.yaml"
        if yaml_path.exists():
            cfg = load_config(yaml_path)
            assert cfg.compute_profile == "local"
            assert cfg.neuropil_coefficient == 0.7
            assert cfg.cascade_model == "Global_EXC_10Hz_smoothing200ms"

    def test_yaml_extra_keys_ignored(self, tmp_path: Path) -> None:
        """Unknown keys in YAML are ignored (extra='ignore' in model_config)."""
        yaml_path = tmp_path / "extra.yaml"
        yaml_path.write_text(
            "compute_profile: local\nunknown_key: some_value\nanother_unknown: 42\n"
        )
        cfg = load_config(yaml_path)
        assert cfg.compute_profile == "local"

    def test_default_path_used(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """When no path given, defaults to config/pipeline.yaml."""
        # Change to the repo root (where config/pipeline.yaml lives) computed
        # from this file's location — not a hardcoded /workspace, which does not
        # exist on CI runners.
        repo_root = Path(__file__).resolve().parent.parent
        monkeypatch.chdir(repo_root)
        cfg = load_config()
        # Should load from config/pipeline.yaml (which exists)
        assert isinstance(cfg, PipelineConfig)

    def test_env_vars_override_yaml(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """Env vars (HM2P_*) take precedence over YAML values."""
        yaml_path = tmp_path / "pipeline.yaml"
        yaml_path.write_text("data_root: /from/yaml\nneuropil_coefficient: 0.3\n")
        monkeypatch.setenv("HM2P_DATA_ROOT", "/from/env")
        cfg = load_config(yaml_path)
        assert str(cfg.data_root) == "/from/env"  # env wins
        assert cfg.neuropil_coefficient == 0.3  # yaml wins (no env var set)

    def test_env_var_without_yaml(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """Env vars work when no YAML file exists."""
        monkeypatch.setenv("HM2P_COMPUTE_PROFILE", "aws-batch")
        cfg = load_config(tmp_path / "nonexistent.yaml")
        assert cfg.compute_profile == "aws-batch"
