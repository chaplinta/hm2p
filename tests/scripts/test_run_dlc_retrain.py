"""Tests for ``scripts/pipeline/run_dlc_retrain.py`` — SA-finetune wiring.

DLC and dlclibrary are heavy and not import-safe in CI, so all DLC
calls are mocked. These tests focus on:

- argparse plumbing (``--sa-finetune``, ``--epochs`` default resolution)
- pre-condition checks (``default_net_type`` rewrite, conversion table,
  model availability)
- settings written into ``pytorch_config.yaml``
- where a run writes on S3
"""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "scripts" / "pipeline"))

# Pre-stub heavy imports so the module loads cleanly under test.
sys.modules.setdefault("deeplabcut", MagicMock())
sys.modules.setdefault("dlclibrary", MagicMock())

import run_dlc_retrain as rdr  # noqa: E402

# ---------------------------------------------------------------------------
# argparse
# ---------------------------------------------------------------------------


class TestArgparse:
    def test_sa_finetune_flag_parses(self):
        parser = rdr._build_arg_parser()
        args = parser.parse_args(["--run-id", "r", "--sa-finetune"])
        assert args.sa_finetune is True

    def test_sa_finetune_default_off(self):
        parser = rdr._build_arg_parser()
        args = parser.parse_args(["--run-id", "r"])
        assert args.sa_finetune is False

    def test_epochs_default_none(self):
        parser = rdr._build_arg_parser()
        args = parser.parse_args(["--run-id", "r"])
        assert args.epochs is None

    def test_explicit_epochs_honoured(self):
        parser = rdr._build_arg_parser()
        args = parser.parse_args(["--run-id", "r", "--sa-finetune", "--epochs", "200"])
        assert args.epochs == 200

    def test_compatible_with_infer_only(self):
        parser = rdr._build_arg_parser()
        args = parser.parse_args(["--run-id", "r", "--sa-finetune", "--infer-only"])
        assert args.sa_finetune is True
        assert args.infer_only is True

    def test_maxiters_help_mentions_legacy(self):
        parser = rdr._build_arg_parser()
        # maxiters has the legacy help text.
        for action in parser._actions:
            if action.dest == "maxiters":
                assert "Legacy" in action.help
                break
        else:
            pytest.fail("--maxiters argparse action not found")


# ---------------------------------------------------------------------------
# resolve_epochs
# ---------------------------------------------------------------------------


class TestResolveEpochs:
    def test_default_imagenet_400(self):
        assert rdr.resolve_epochs(None, sa_finetune=False) == 400

    def test_default_sa_200(self):
        assert rdr.resolve_epochs(None, sa_finetune=True) == 200

    def test_explicit_overrides_imagenet_default(self):
        assert rdr.resolve_epochs(50, sa_finetune=False) == 50

    def test_explicit_overrides_sa_default(self):
        assert rdr.resolve_epochs(75, sa_finetune=True) == 75


# ---------------------------------------------------------------------------
# _ensure_default_net_type_hrnet
# ---------------------------------------------------------------------------


class TestEnsureDefaultNetType:
    def test_no_rewrite_when_already_hrnet(self, tmp_path: Path):
        cfg_path = tmp_path / "config.yaml"
        cfg_path.write_text(yaml.dump({"default_net_type": "hrnet_w32"}))
        rewrote = rdr._ensure_default_net_type_hrnet(cfg_path)
        assert rewrote is False

    def test_rewrites_resnet_to_hrnet(self, tmp_path: Path, capsys):
        cfg_path = tmp_path / "config.yaml"
        cfg_path.write_text(yaml.dump({"default_net_type": "resnet_50"}))
        rewrote = rdr._ensure_default_net_type_hrnet(cfg_path)
        assert rewrote is True
        out = capsys.readouterr().out
        assert "WARNING" in out
        # Disk content has been rewritten.
        new = yaml.safe_load(cfg_path.read_text())
        assert new["default_net_type"] == "hrnet_w32"

    def test_handles_missing_key(self, tmp_path: Path):
        cfg_path = tmp_path / "config.yaml"
        cfg_path.write_text(yaml.dump({"other_key": "x"}))
        rewrote = rdr._ensure_default_net_type_hrnet(cfg_path)
        assert rewrote is True


# ---------------------------------------------------------------------------
# _validate_sa_conversion_table
# ---------------------------------------------------------------------------


class TestValidateConversionTable:
    def _write_cfg(self, tmp_path: Path, table: dict) -> Path:
        cfg_path = tmp_path / "config.yaml"
        cfg_path.write_text(
            yaml.dump(
                {
                    "SuperAnimalConversionTables": {
                        "superanimal_topviewmouse": table,
                    }
                }
            )
        )
        return cfg_path

    def test_complete_table_passes(self, tmp_path: Path):
        full = {bp: i for i, bp in enumerate(rdr.PROJECT_BODYPARTS)}
        cfg = self._write_cfg(tmp_path, full)
        # Should not raise.
        rdr._validate_sa_conversion_table(cfg)

    def test_missing_bodypart_raises(self, tmp_path: Path):
        partial = {bp: i for i, bp in enumerate(rdr.PROJECT_BODYPARTS) if bp != "head_midpoint"}
        cfg = self._write_cfg(tmp_path, partial)
        with pytest.raises(ValueError, match="head_midpoint"):
            rdr._validate_sa_conversion_table(cfg)

    def test_empty_table_raises(self, tmp_path: Path):
        cfg = self._write_cfg(tmp_path, {})
        with pytest.raises(ValueError):
            rdr._validate_sa_conversion_table(cfg)


# ---------------------------------------------------------------------------
# _validate_sa_model_available
# ---------------------------------------------------------------------------


class TestValidateModelAvailable:
    def test_passes_when_available(self):
        # dlclibrary.get_available_models("superanimal_topviewmouse")
        # returns short names ["hrnet_w32", "resnet_50"], not the prefixed
        # "superanimal_topviewmouse_hrnet_w32" form.
        rdr._validate_sa_model_available(["hrnet_w32", "resnet_50"])

    def test_raises_when_missing(self):
        with pytest.raises(RuntimeError, match="hrnet_w32"):
            rdr._validate_sa_model_available(["resnet_50"])


# ---------------------------------------------------------------------------
# _check_sa_input_size
# ---------------------------------------------------------------------------


class TestCheckInputSize:
    def test_warns_only_on_mismatch(self, tmp_path: Path, capsys):
        path = tmp_path / "pytorch_config.yaml"
        path.write_text(
            yaml.dump(
                {
                    "data": {"train": {"input_size": [512, 512]}},
                }
            )
        )
        ok = rdr._check_sa_input_size(path)
        assert ok is False
        out = capsys.readouterr().out
        assert "WARNING" in out
        assert "512" in out

    def test_passes_at_256(self, tmp_path: Path):
        path = tmp_path / "pytorch_config.yaml"
        path.write_text(
            yaml.dump(
                {
                    "data": {"train": {"input_size": [256, 256]}},
                }
            )
        )
        assert rdr._check_sa_input_size(path) is True


# ---------------------------------------------------------------------------
# _apply_sa_training_settings
# ---------------------------------------------------------------------------


def _pytorch_config(**extra) -> dict:
    """The parts of a ``pytorch_config.yaml`` that the settings touch."""
    return {
        "data": {
            "train": {
                "input_size": [256, 256],
                "affine": {"rotation": 45, "scaling": [0.5, 2.0]},
                "gaussian_noise": 30,
                "hflip": True,
            }
        },
        "model": {
            "backbone": {"model_name": "sa_hrnet_w32"},
            "heads": {
                "bodypart": {
                    "heatmap_config": {"channels": [32, 8], "kernel_size": [1], "strides": [1]},
                    "predictor": {"location_refinement": False},
                    "target_generator": {"generate_locref": False},
                    "criterion": {"heatmap": {"weight": 1.0}},
                }
            },
        },
        "runner": {"optimizer": {"type": "AdamW", "params": {"lr": 1e-5}}},
        "train_settings": {"dataloader_workers": 0},
        **extra,
    }


class TestTrainingSettings:
    def _apply(self, tmp_path: Path, epochs: int = 200, lr: float = 5e-5) -> dict:
        path = tmp_path / "pytorch_config.yaml"
        path.write_text(yaml.dump(_pytorch_config()))
        rdr._apply_sa_training_settings(path, epochs=epochs, lr=lr)
        return yaml.safe_load(path.read_text())

    def test_augmentation_without_mirroring(self, tmp_path: Path):
        train = self._apply(tmp_path)["data"]["train"]
        assert train["affine"]["rotation"] == 30
        assert train["affine"]["scaling"] == [0.7, 1.3]
        assert train["gaussian_noise"] == 10.0
        assert not train["hflip"]

    def test_location_refinement_and_learning_rate(self, tmp_path: Path):
        new = self._apply(tmp_path, lr=2e-5)
        head = new["model"]["heads"]["bodypart"]
        assert head["predictor"]["location_refinement"] is True
        assert new["runner"]["optimizer"]["params"]["lr"] == 2e-5
        assert new["runner"]["scheduler"]["params"]["milestones"] == [160, 190]

    def test_backbone_left_alone(self, tmp_path: Path):
        new = self._apply(tmp_path)
        assert new["model"]["backbone"] == {"model_name": "sa_hrnet_w32"}
        assert new["train_settings"]["dataloader_workers"] == rdr.DATALOADER_WORKERS


# ---------------------------------------------------------------------------
# Where a run writes
# ---------------------------------------------------------------------------


class TestRunId:
    @pytest.fixture(autouse=True)
    def _restore(self, monkeypatch):
        monkeypatch.setattr(rdr, "_run", dict(rdr._run))

    def test_outputs_and_logs(self):
        assert rdr.set_run_id("20261226-a", "infer-1") == "dlc-retrain/runs/20261226-a"
        assert rdr.out_prefix() == "dlc-retrain/runs/20261226-a"
        s3 = MagicMock()
        rdr.update_progress(s3, "training")
        key = s3.upload_file.call_args.args[2]
        assert key == "dlc-retrain/runs/20261226-a/logs/infer-1/_retrain_progress.json"

    @pytest.mark.parametrize("name", ["", "a/b", "a b", "../x"])
    def test_unsafe_names_raise(self, name):
        with pytest.raises(ValueError, match="valid name"):
            rdr.set_run_id(name)
        with pytest.raises(ValueError, match="valid name"):
            rdr.set_run_id("a", name)

    def test_list_keys_reads_every_page(self):
        s3 = MagicMock()
        s3.get_paginator.return_value.paginate.return_value = [
            {"Contents": [{"Key": "a"}]},
            {},
            {"Contents": [{"Key": "b"}]},
        ]
        assert rdr._list_keys(s3, "x/") == ["a", "b"]

    def test_trained_run_is_not_trained_again(self, monkeypatch):
        rdr.set_run_id("20261226-a")
        monkeypatch.setattr(rdr, "_list_keys", lambda s3, prefix: [f"{prefix}snapshot.pt"])
        with pytest.raises(FileExistsError, match="another --run-id"):
            rdr.train(MagicMock(), sa_finetune=True)


def test_no_delete_calls_in_the_script():
    source = Path(rdr.__file__).read_text()
    assert "delete_object" not in source
    assert "s3 rm" not in source


# ---------------------------------------------------------------------------
# _build_sa_notes
# ---------------------------------------------------------------------------


def test_build_sa_notes_format():
    notes = rdr._build_sa_notes(
        conversion_array=[0, 1, 2, 26, 7, 8, 9, 13],
        epochs=120,
        lr=5e-5,
        batch_size=8,
    )
    assert "init: superanimal_topviewmouse_hrnet_w32 (no memory replay)" in notes
    assert "epochs: 120" in notes
    assert "lr: 5e-05" in notes
    assert "bs: 8" in notes
    assert "freeze_bn_stats: True" in notes
    assert "[0, 1, 2, 26, 7, 8, 9, 13]" in notes


# ---------------------------------------------------------------------------
# _train_sa_finetune (heavy integration test with mocked DLC + dlclibrary)
# ---------------------------------------------------------------------------


def _make_minimal_project(tmp_path: Path) -> tuple[Path, Path, Path]:
    """Build a minimal NeuroBlueprint-style DLC project under tmp_path.

    Returns ``(work_dir, config_path, pytorch_config_path)``.
    """
    work = tmp_path / "dlc-retrain"
    work.mkdir()
    # config.yaml with hrnet_w32 default and full conversion table.
    cfg_path = work / "config.yaml"
    cfg_path.write_text(
        yaml.dump(
            {
                "default_net_type": "hrnet_w32",
                "bodyparts": list(rdr.PROJECT_BODYPARTS),
                "SuperAnimalConversionTables": {
                    "superanimal_topviewmouse": {
                        bp: i for i, bp in enumerate(rdr.PROJECT_BODYPARTS)
                    },
                },
                "project_path": str(work),
            }
        )
    )
    # pytorch_config.yaml with 256x256 input + plausible affine block.
    shuffle_dir = work / "dlc-models-pytorch" / "iteration-0" / "shuffle2" / "train"
    shuffle_dir.mkdir(parents=True)
    pcfg = shuffle_dir / "pytorch_config.yaml"
    pcfg.write_text(yaml.dump(_pytorch_config()))
    return work, cfg_path, pcfg


class TestTrainSaFinetune:
    @pytest.fixture(autouse=True)
    def _without_deeplabcut(self, monkeypatch):
        self.hooks = MagicMock()
        monkeypatch.setattr(rdr, "install_hooks", self.hooks)
        monkeypatch.setattr(rdr, "_create_stratified_split", MagicMock(return_value=True))

    def test_stops_when_the_split_by_recording_fails(self, tmp_path: Path, monkeypatch):
        work, cfg, _ = _make_minimal_project(tmp_path)
        dlc_mock, dlclib_mock = MagicMock(), MagicMock()
        dlc_mock.create_training_dataset.return_value = 2
        dlclib_mock.get_available_models.return_value = ["hrnet_w32"]
        monkeypatch.setitem(sys.modules, "deeplabcut", dlc_mock)
        monkeypatch.setitem(sys.modules, "deeplabcut.modelzoo", dlc_mock.modelzoo)
        monkeypatch.setitem(
            sys.modules,
            "deeplabcut.modelzoo.weight_initialization",
            dlc_mock.modelzoo.weight_initialization,
        )
        monkeypatch.setitem(sys.modules, "dlclibrary", dlclib_mock)
        monkeypatch.setattr(rdr, "_create_stratified_split", MagicMock(return_value=False))
        with pytest.raises(RuntimeError, match="split by recording"):
            rdr._train_sa_finetune(MagicMock(), work, cfg, epochs=120, batch_size=8)
        self.hooks.assert_called_once()
        dlc_mock.train_network.assert_not_called()

    def test_calls_build_weight_init_with_correct_kwargs(self, tmp_path: Path, monkeypatch):
        work, cfg, pcfg = _make_minimal_project(tmp_path)

        # Mock DLC primitives.
        build_weight_init = MagicMock(return_value="WI_OBJECT")
        create_dataset = MagicMock(return_value=2)
        train_network = MagicMock()
        list_models = MagicMock(return_value=["hrnet_w32", "resnet_50"])

        # Patch via sys.modules — `import deeplabcut` inside the function
        # will hit the mock.
        dlc_mock = MagicMock()
        dlc_mock.create_training_dataset = create_dataset
        dlc_mock.train_network = train_network
        dlc_mock.modelzoo.weight_initialization.build_weight_init = build_weight_init
        dlclib_mock = MagicMock()
        dlclib_mock.get_available_models = list_models
        monkeypatch.setitem(sys.modules, "deeplabcut", dlc_mock)
        monkeypatch.setitem(sys.modules, "dlclibrary", dlclib_mock)
        # The "from deeplabcut.modelzoo.weight_initialization import ..."
        # import line goes through deeplabcut.modelzoo so we can use the
        # already-patched dlc_mock attribute path.
        monkeypatch.setitem(
            sys.modules,
            "deeplabcut.modelzoo",
            dlc_mock.modelzoo,
        )
        monkeypatch.setitem(
            sys.modules,
            "deeplabcut.modelzoo.weight_initialization",
            dlc_mock.modelzoo.weight_initialization,
        )

        s3 = MagicMock()
        rdr._train_sa_finetune(s3, work, cfg, epochs=120, batch_size=8)

        # build_weight_init called with the v2 §4.2 signature.
        build_weight_init.assert_called_once()
        kwargs = build_weight_init.call_args.kwargs
        assert kwargs["super_animal"] == "superanimal_topviewmouse"
        assert kwargs["model_name"] == "hrnet_w32"
        assert kwargs["with_decoder"] is True
        assert kwargs["memory_replay"] is False
        assert kwargs["cfg"] == str(cfg)

        # create_training_dataset called with weight_init + net_type.
        create_dataset.assert_called_once()
        cd_kwargs = create_dataset.call_args.kwargs
        assert cd_kwargs["weight_init"] == "WI_OBJECT"
        assert cd_kwargs["net_type"] == "hrnet_w32"

        # train_network kwargs match v2 §4.3 exactly.
        train_network.assert_called_once()
        tn_kwargs = train_network.call_args.kwargs
        assert tn_kwargs["epochs"] == 120
        assert tn_kwargs["save_epochs"] == 10
        assert tn_kwargs["batch_size"] == 8
        new = yaml.safe_load(pcfg.read_text())
        assert new["runner"]["optimizer"]["params"]["lr"] == pytest.approx(5e-5)

    def test_skips_manual_backbone_rewrite(self, tmp_path: Path, monkeypatch):
        work, cfg, pcfg = _make_minimal_project(tmp_path)
        original_pcfg = yaml.safe_load(pcfg.read_text())

        dlc_mock = MagicMock()
        dlc_mock.modelzoo.weight_initialization.build_weight_init = MagicMock(return_value="WI")
        dlc_mock.create_training_dataset = MagicMock(return_value=2)
        dlc_mock.train_network = MagicMock()
        dlclib_mock = MagicMock()
        dlclib_mock.get_available_models = MagicMock(return_value=["hrnet_w32", "resnet_50"])
        for name, mod in [
            ("deeplabcut", dlc_mock),
            ("deeplabcut.modelzoo", dlc_mock.modelzoo),
            ("deeplabcut.modelzoo.weight_initialization", dlc_mock.modelzoo.weight_initialization),
            ("dlclibrary", dlclib_mock),
        ]:
            monkeypatch.setitem(sys.modules, name, mod)

        rdr._train_sa_finetune(MagicMock(), work, cfg, epochs=120, batch_size=8)

        new_pcfg = yaml.safe_load(pcfg.read_text())
        # Backbone block must be unchanged.
        assert new_pcfg["model"]["backbone"] == original_pcfg["model"]["backbone"]

    def test_applies_augmentation_patch(self, tmp_path: Path, monkeypatch):
        work, cfg, pcfg = _make_minimal_project(tmp_path)

        dlc_mock = MagicMock()
        dlc_mock.modelzoo.weight_initialization.build_weight_init = MagicMock()
        dlc_mock.create_training_dataset = MagicMock(return_value=2)
        dlc_mock.train_network = MagicMock()
        dlclib_mock = MagicMock()
        dlclib_mock.get_available_models = MagicMock(return_value=["hrnet_w32", "resnet_50"])
        for name, mod in [
            ("deeplabcut", dlc_mock),
            ("deeplabcut.modelzoo", dlc_mock.modelzoo),
            ("deeplabcut.modelzoo.weight_initialization", dlc_mock.modelzoo.weight_initialization),
            ("dlclibrary", dlclib_mock),
        ]:
            monkeypatch.setitem(sys.modules, name, mod)

        rdr._train_sa_finetune(MagicMock(), work, cfg, epochs=120, batch_size=8)
        new = yaml.safe_load(pcfg.read_text())
        assert new["data"]["train"]["affine"]["rotation"] == 30
        assert new["data"]["train"]["affine"]["scaling"] == [0.7, 1.3]
        assert new["data"]["train"]["gaussian_noise"] == 10.0

    def test_raises_on_missing_conversion_table_entry(self, tmp_path: Path, monkeypatch):
        work, cfg, _ = _make_minimal_project(tmp_path)
        # Drop one bodypart from the conversion table.
        cfg_data = yaml.safe_load(cfg.read_text())
        del cfg_data["SuperAnimalConversionTables"]["superanimal_topviewmouse"]["head_midpoint"]
        cfg.write_text(yaml.dump(cfg_data))

        dlc_mock = MagicMock()
        dlclib_mock = MagicMock()
        dlclib_mock.get_available_models = MagicMock(return_value=[])
        for name, mod in [
            ("deeplabcut", dlc_mock),
            ("dlclibrary", dlclib_mock),
        ]:
            monkeypatch.setitem(sys.modules, name, mod)
        with pytest.raises(ValueError, match="head_midpoint"):
            rdr._train_sa_finetune(MagicMock(), work, cfg, epochs=120, batch_size=8)

    def test_raises_when_sa_model_unavailable(self, tmp_path: Path, monkeypatch):
        work, cfg, _ = _make_minimal_project(tmp_path)
        dlc_mock = MagicMock()
        dlclib_mock = MagicMock()
        dlclib_mock.get_available_models = MagicMock(return_value=["something_else"])
        for name, mod in [
            ("deeplabcut", dlc_mock),
            ("dlclibrary", dlclib_mock),
        ]:
            monkeypatch.setitem(sys.modules, name, mod)
        with pytest.raises(RuntimeError, match="hrnet_w32"):
            rdr._train_sa_finetune(MagicMock(), work, cfg, epochs=120, batch_size=8)

    def test_writes_notes_file(self, tmp_path: Path, monkeypatch):
        work, cfg, _ = _make_minimal_project(tmp_path)
        dlc_mock = MagicMock()
        dlc_mock.modelzoo.weight_initialization.build_weight_init = MagicMock()
        dlc_mock.create_training_dataset = MagicMock(return_value=2)
        dlc_mock.train_network = MagicMock()
        dlclib_mock = MagicMock()
        dlclib_mock.get_available_models = MagicMock(return_value=["hrnet_w32", "resnet_50"])
        for name, mod in [
            ("deeplabcut", dlc_mock),
            ("deeplabcut.modelzoo", dlc_mock.modelzoo),
            ("deeplabcut.modelzoo.weight_initialization", dlc_mock.modelzoo.weight_initialization),
            ("dlclibrary", dlclib_mock),
        ]:
            monkeypatch.setitem(sys.modules, name, mod)
        rdr._train_sa_finetune(MagicMock(), work, cfg, epochs=120, batch_size=8)
        notes_path = work / "_sa_finetune_notes.txt"
        assert notes_path.exists()
        content = notes_path.read_text()
        assert "no memory replay" in content
        assert "epochs: 120" in content


# ---------------------------------------------------------------------------
# Notes helper
# ---------------------------------------------------------------------------


def test_sa_conversion_array_constants():
    """Identity-mapping per v2 plan §3."""
    assert rdr.SA_CONVERSION_ARRAY == [0, 1, 2, 26, 7, 8, 9, 13]


def test_project_bodyparts_order():
    """Conversion array ordering depends on this tuple."""
    assert rdr.PROJECT_BODYPARTS == (
        "nose_tip",
        "left_ear",
        "right_ear",
        "head_midpoint",
        "neck",
        "mid_back",
        "mouse_center",
        "tail_base",
    )


# ---------------------------------------------------------------------------
# infer
# ---------------------------------------------------------------------------


class TestInfer:
    EXP = "20210823_16_59_50_1114353"
    OUT = "dlc-retrain/runs/r1/pose/sub-1114353/ses-20210823T165950/"

    @pytest.fixture
    def network(self, monkeypatch):
        """A network that writes one pose file; ffmpeg succeeds and writes the 30 fps video."""
        monkeypatch.setattr(rdr, "_run", dict(rdr._run))
        rdr.set_run_id("r1", "infer")
        monkeypatch.setattr(rdr, "get_instance_id", lambda: "local")
        dlc = MagicMock()
        dlc.analyze_videos.side_effect = lambda _cfg, _videos, destfolder, **_kw: (
            Path(destfolder) / "pose.h5"
        ).write_text("x")
        monkeypatch.setitem(sys.modules, "deeplabcut", dlc)
        self.returncode = 0

        def ffmpeg(command, **_kw):
            if self.returncode == 0:
                Path(command[-1]).write_text("video")
            return MagicMock(returncode=self.returncode, stderr=b"no codec")

        monkeypatch.setattr(rdr.subprocess, "run", ffmpeg)
        return dlc

    def _s3(self, done: bool = False) -> MagicMock:
        s3 = MagicMock()

        def listing(Bucket, Prefix, **_kw):  # noqa: N803
            if Prefix.endswith("/behav/"):
                return {"Contents": [{"Key": f"{Prefix}overhead-cropped.mp4"}]}
            return {"Contents": [{"Key": f"{Prefix}pose.h5"}]} if done else {}

        s3.list_objects_v2.side_effect = listing
        s3.download_file.side_effect = lambda _b, _k, dest: Path(dest).write_text("video")
        return s3

    def test_writes_to_the_run_only(self, network, tmp_path: Path):
        s3 = self._s3()
        assert rdr.infer(s3, tmp_path / "config.yaml", [self.EXP]) == []
        keys = [c.args[2] for c in s3.upload_file.call_args_list]
        assert f"{self.OUT}pose.h5" in keys
        assert all(k.startswith("dlc-retrain/runs/r1/") for k in keys)
        assert network.analyze_videos.call_args.args[1][0].endswith("_30fps.mp4")

    def test_finished_recording_is_left_out(self, network, tmp_path: Path):
        assert rdr.infer(self._s3(done=True), tmp_path / "config.yaml", [self.EXP]) == []
        network.analyze_videos.assert_not_called()

    def test_failed_conversion_is_a_failure(self, network, tmp_path: Path):
        """The full-rate video must not be used instead."""
        self.returncode = 1
        assert rdr.infer(self._s3(), tmp_path / "config.yaml", [self.EXP]) == [self.EXP]
        network.analyze_videos.assert_not_called()

    def test_unknown_recording_raises(self, network, tmp_path: Path):
        with pytest.raises(ValueError, match="not in the sheet"):
            rdr.infer(self._s3(), tmp_path / "config.yaml", ["nope"])
