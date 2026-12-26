"""Tests for ``hm2p.pose.dlc_finetune`` (DeepLabCut itself is replaced by stand-ins)."""

from __future__ import annotations

import sys
import types

import pytest

from hm2p.pose import dlc_finetune as ft


def _config(final_conv: bool = False) -> dict:
    heatmap: dict = {"channels": [32, 8], "kernel_size": [1], "strides": [1]}
    if final_conv:
        heatmap = {
            "channels": [32],
            "kernel_size": [],
            "strides": [],
            "final_conv": {"out_channels": 8, "kernel_size": 1},
        }
    return {
        "model": {
            "heads": {
                "bodypart": {
                    "heatmap_config": heatmap,
                    "predictor": {"location_refinement": False},
                    "target_generator": {"generate_locref": False},
                    "criterion": {"heatmap": {"type": "WeightedMSECriterion", "weight": 1.0}},
                }
            }
        },
        "runner": {"optimizer": {"type": "AdamW"}},
    }


class TestEnableLocationRefinement:
    def test_layer_has_two_outputs_per_heatmap(self):
        cfg = _config()
        ft.enable_location_refinement(cfg)
        head = cfg["model"]["heads"]["bodypart"]
        assert head["locref_config"] == {"channels": [32, 16], "kernel_size": [1], "strides": [1]}
        assert head["heatmap_config"]["channels"] == [32, 8]

    def test_final_conv_has_two_outputs_per_heatmap(self):
        cfg = _config(final_conv=True)
        ft.enable_location_refinement(cfg)
        locref = cfg["model"]["heads"]["bodypart"]["locref_config"]
        assert locref["final_conv"] == {"out_channels": 16, "kernel_size": 1}
        assert locref["channels"] == [32]

    def test_target_prediction_and_loss_agree(self):
        cfg = _config()
        ft.enable_location_refinement(cfg)
        head = cfg["model"]["heads"]["bodypart"]
        assert head["predictor"]["location_refinement"] is True
        assert head["target_generator"]["generate_locref"] is True
        assert head["predictor"]["locref_std"] == head["target_generator"]["locref_std"]
        assert head["criterion"]["locref"]["weight"] == ft.LOCREF_WEIGHT
        assert "heatmap" in head["criterion"]

    def test_head_without_heatmap_raises(self):
        cfg = _config()
        del cfg["model"]["heads"]["bodypart"]["heatmap_config"]
        with pytest.raises(ValueError, match="bodypart"):
            ft.enable_location_refinement(cfg)


class TestSetLearningRate:
    def test_written_where_deeplabcut_reads_it(self):
        cfg = _config()
        ft.set_learning_rate(cfg, 5e-5, (10, 20))
        assert cfg["runner"]["optimizer"]["params"]["lr"] == 5e-5
        params = cfg["runner"]["scheduler"]["params"]
        assert params["milestones"] == [10, 20]
        assert params["lr_list"] == [[pytest.approx(5e-6)], [pytest.approx(5e-7)]]
        assert "train_settings" not in cfg

    @pytest.mark.parametrize("lr", [0, -1e-5])
    def test_rate_must_be_positive(self, lr):
        with pytest.raises(ValueError, match="positive"):
            ft.set_learning_rate(_config(), lr)

    @pytest.mark.parametrize("milestones", [(0, 10), (20, 10), (10, 10)])
    def test_milestones_must_increase(self, milestones):
        with pytest.raises(ValueError, match="increase"):
            ft.set_learning_rate(_config(), 1e-5, milestones)


class TestWithMissingLocref:
    own = {"heatmap_head.w": "own", "locref_head.w": "random", "locref_head.b": "random"}

    def test_filled_when_the_snapshot_has_none(self):
        out = ft.with_missing_locref({"heatmap_head.w": "stored"}, self.own)
        assert out == {
            "heatmap_head.w": "stored",
            "locref_head.w": "random",
            "locref_head.b": "random",
        }

    def test_stored_refinement_is_kept(self):
        state = {"heatmap_head.w": "stored", "locref_head.w": "stored", "locref_head.b": "stored"}
        assert ft.with_missing_locref(state, self.own) == state

    def test_other_missing_weights_stay_missing(self):
        assert "heatmap_head.w" not in ft.with_missing_locref({}, self.own)
        partial = {"locref_head.w": "stored"}
        assert ft.with_missing_locref(partial, self.own) == partial


class Normalize:
    """Stand-in for the albumentations transform of the same name."""


class Jitter:
    """Stand-in for RandomBrightnessContrast."""

    def __init__(self, **kwargs):
        self.kwargs = kwargs


class TestTransforms:
    def test_inserted_before_normalisation(self):
        transforms: list = ["affine", Normalize()]
        ft.insert_before_normalise(transforms, "new")
        assert transforms[:2] == ["affine", "new"]

    def test_appended_without_normalisation(self):
        transforms: list = ["affine"]
        ft.insert_before_normalise(transforms, "new")
        assert transforms == ["affine", "new"]

    def test_only_training_images_are_changed(self):
        def build(_aug):
            return types.SimpleNamespace(transforms=[Normalize()])

        wrapped = ft._wrap_build_transforms(build, Jitter)
        training = wrapped({"affine": {"rotation": 30}}).transforms
        assert isinstance(training[0], Jitter)
        assert training[0].kwargs == ft.BRIGHTNESS_CONTRAST
        assert len(wrapped({"normalize_images": True}).transforms) == 1


def test_wrap_load_state_dict_passes_filled_weights():
    seen = {}

    class Head:
        def state_dict(self):
            return {"heatmap_head.w": 0, "locref_head.w": 1}

        def load_state_dict(self, state, strict=True):
            seen.update(state=state, strict=strict)
            return "loaded"

    Head.load_state_dict = ft._wrap_load_state_dict(Head.load_state_dict)
    assert Head().load_state_dict({"heatmap_head.w": 5}, strict=True) == "loaded"
    assert seen == {"state": {"heatmap_head.w": 5, "locref_head.w": 1}, "strict": True}


def test_install_hooks_once(monkeypatch):
    class HeatmapHead:
        def load_state_dict(self, state):
            return state

    training = types.ModuleType("training")
    training.build_transforms = lambda aug: None
    head_module = types.ModuleType("simple_head")
    head_module.HeatmapHead = HeatmapHead
    jitter = types.ModuleType("albumentations")
    jitter.RandomBrightnessContrast = Jitter
    base = "deeplabcut.pose_estimation_pytorch"
    apis = types.ModuleType(f"{base}.apis")
    apis.training = training
    for name, module in {
        "albumentations": jitter,
        "deeplabcut": types.ModuleType("deeplabcut"),
        base: types.ModuleType(base),
        f"{base}.apis": apis,
        f"{base}.models": types.ModuleType(f"{base}.models"),
        f"{base}.models.heads": types.ModuleType(f"{base}.models.heads"),
        f"{base}.models.heads.simple_head": head_module,
    }.items():
        monkeypatch.setitem(sys.modules, name, module)
    plain = (training.build_transforms, HeatmapHead.load_state_dict)
    ft.install_hooks()
    first = (training.build_transforms, HeatmapHead.load_state_dict)
    assert first[0] is not plain[0]
    assert first[1] is not plain[1]
    ft.install_hooks()
    assert (training.build_transforms, HeatmapHead.load_state_dict) == first
