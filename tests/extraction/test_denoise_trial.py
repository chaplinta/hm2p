"""Tests for the denoiser trial helpers (synthetic data only)."""

# ruff: noqa: E501  (the fixture below copies lines of SUPPORT's test script unchanged)

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from hm2p.extraction import denoise_trial as dt

# The main block of SUPPORT's src/test.py at the fixed commit (lines 56 to 82).
# The call on the last lines but four has "patch_interval=patch_interval" at the
# start of a continuation line, which is not an assignment to replace.
SUPPORT_TEST_SOURCE = """\
if __name__ == '__main__':
    ########## Change it with your data ##############
    data_file = "./data/Xiaohan/sample/cropped2-2.tif"
    model_file = "./src/GUI/trained_models/bs1.pth" # "./results/saved_models/mytest/model_0.pth"
    output_file = "./results/xiaohan_denoised_0.tif"
    patch_size = [61, 64, 64]
    patch_interval = [1, 32, 32]
    batch_size = 16    # lower it if memory exceeds.
    bs_size = 3    # modify if you changed bs_size when training.
    bp_mode = False
    ##################################################

    model = SUPPORT(in_channels=61, mid_channels=[16, 32, 64, 128, 256], depth=5,\\
            blind_conv_channels=64, one_by_one_channels=[32, 16], last_layer_channels=[64, 32, 16], bs_size=bs_size, bp=bp_mode).cuda()

    model.load_state_dict(torch.load(model_file))

    demo_tif = torch.from_numpy(skio.imread(data_file).astype(np.float32)).type(torch.FloatTensor)
    demo_tif = demo_tif[:, :, :]

    testset = DatasetSUPPORT_test_stitch(demo_tif, patch_size=patch_size,\\
        patch_interval=patch_interval)
    testloader = torch.utils.data.DataLoader(testset, batch_size=batch_size)
    denoised_stack = validate(testloader, model)

    print(denoised_stack.shape)
    skio.imsave(output_file, denoised_stack[(model.in_channels-1)//2:-(model.in_channels-1)//2, : , :], metadata={'axes': 'TYX'})
"""


def _write_bin(path: Path, movie: np.ndarray) -> None:
    movie.astype(np.int16).tofile(path)


class TestReadRegisteredBinary:
    def test_full_frames_are_cropped(self, tmp_path: Path) -> None:
        movie = np.arange(5 * 8 * 10, dtype=np.int16).reshape(5, 8, 10)
        _write_bin(tmp_path / "data.bin", movie)
        got = dt.read_registered_binary(tmp_path / "data.bin", 5, 8, 10, [1, 7], [2, 9])
        np.testing.assert_array_equal(got, movie[:, 1:7, 2:9])
        assert got.dtype == np.int16 and not isinstance(got, np.memmap)

    def test_cropped_frames_are_returned_as_they_are(self, tmp_path: Path) -> None:
        movie = np.arange(5 * 6 * 7, dtype=np.int16).reshape(5, 6, 7)
        _write_bin(tmp_path / "data.bin", movie)
        got = dt.read_registered_binary(tmp_path / "data.bin", 5, 8, 10, [1, 7], [2, 9])
        np.testing.assert_array_equal(got, movie)

    def test_other_sizes_are_refused(self, tmp_path: Path) -> None:
        _write_bin(tmp_path / "data.bin", np.zeros(123, dtype=np.int16))
        with pytest.raises(ValueError, match="expected"):
            dt.read_registered_binary(tmp_path / "data.bin", 5, 8, 10, [1, 7], [2, 9])

    @pytest.mark.parametrize(
        ("yr", "xr"), [([0, 9], [0, 10]), ([3, 3], [0, 10]), ([0, 8], [-1, 4])]
    )
    def test_ranges_outside_the_frame_are_refused(self, tmp_path: Path, yr, xr) -> None:
        _write_bin(tmp_path / "data.bin", np.zeros(5 * 8 * 10, dtype=np.int16))
        with pytest.raises(ValueError, match="do not lie inside"):
            dt.read_registered_binary(tmp_path / "data.bin", 5, 8, 10, yr, xr)


class TestScaling:
    @pytest.mark.parametrize(
        ("max_value", "expected"),
        [(100, 16), (1875, 16), (1876, 15), (4095, 7), (20000, 1), (40000, 1), (0.5, 16)],
    )
    def test_choose_scale(self, max_value: float, expected: int) -> None:
        assert dt.choose_scale(max_value) == expected

    @pytest.mark.parametrize("bad", [0, -3, np.nan, np.inf])
    def test_choose_scale_refuses(self, bad: float) -> None:
        with pytest.raises(ValueError):
            dt.choose_scale(bad)

    @given(st.integers(1, 32767))
    def test_scaled_maximum_fits(self, max_value: int) -> None:
        scale = dt.choose_scale(max_value)
        assert 1 <= scale <= dt.SCALE_MAX
        assert max_value * scale <= max(dt.SCALE_TARGET, max_value)

    def test_to_denoiser_input(self) -> None:
        movie = np.array([[[-5, 0, 10, 3000]]], dtype=np.int16)
        got = dt.to_denoiser_input(movie, 16)
        assert got.dtype == np.uint16
        np.testing.assert_array_equal(got, [[[0, 0, 160, dt.INT16_MAX]]])

    def test_to_suite2p_int16(self) -> None:
        same, bad = dt.to_suite2p_int16(np.array([1, -2], dtype=np.int16))
        assert bad == 0 and same.dtype == np.int16
        got, bad = dt.to_suite2p_int16(np.array([0, 40000, 12], dtype=np.uint16))
        np.testing.assert_array_equal(got, [0, dt.INT16_MAX, 12])
        assert bad == 1
        got, bad = dt.to_suite2p_int16(
            np.array([1.4, 1.6, -40000.0, np.nan, np.inf], dtype=np.float32)
        )
        np.testing.assert_array_equal(got, [1, 2, -32768, 0, 0])
        assert got.dtype == np.int16 and bad == 3

    @given(st.lists(st.floats(-1e6, 1e6, allow_nan=False), min_size=1, max_size=30))
    @settings(max_examples=50, deadline=None)
    def test_to_suite2p_int16_rounds_within_range(self, values: list[float]) -> None:
        arr = np.array(values, dtype=np.float64)
        got, bad = dt.to_suite2p_int16(arr)
        inside = (np.rint(arr) >= -32768) & (np.rint(arr) <= 32767)
        np.testing.assert_array_equal(got[inside], np.rint(arr[inside]).astype(np.int16))
        assert bad == int((~inside).sum())


class TestFrames:
    def test_common_frame_range(self) -> None:
        dropped = {"control": (0, 0), "support": (30, 30), "fast": (0, 0)}
        assert dt.common_frame_range(1000, dropped) == (30, 970)
        assert dt.common_frame_range(10, {}) == (0, 10)

    def test_common_frame_range_refuses(self) -> None:
        with pytest.raises(ValueError, match="no frame"):
            dt.common_frame_range(60, {"support": (30, 30)})
        with pytest.raises(ValueError, match="negative"):
            dt.common_frame_range(60, {"x": (-1, 0)})

    def test_trim_to_common(self) -> None:
        full = np.arange(100)
        common = (30, 70)
        np.testing.assert_array_equal(dt.trim_to_common(full, (0, 0), common), np.arange(30, 70))
        # an arm that lacks its first 30 frames: its frame 0 is input frame 30
        np.testing.assert_array_equal(
            dt.trim_to_common(full[30:70], (30, 30), common), np.arange(30, 70)
        )
        with pytest.raises(ValueError, match="does not cover"):
            dt.trim_to_common(full[:50], (0, 50), common)
        with pytest.raises(ValueError, match="does not cover"):
            dt.trim_to_common(full[40:], (40, 0), common)


class TestTiff:
    def test_round_trip(self, tmp_path: Path) -> None:
        pytest.importorskip("tifffile")
        movie = np.random.default_rng(0).integers(0, 3000, (7, 6, 5)).astype(np.int16)
        path = tmp_path / "sub" / "movie.tif"
        dt.write_tiff(path, movie)
        got = dt.read_tiff(path)
        np.testing.assert_array_equal(got, movie)
        assert got.dtype == np.int16
        assert dt.single_tiff(tmp_path) == path

    def test_read_refuses_a_single_image(self, tmp_path: Path) -> None:
        tifffile = pytest.importorskip("tifffile")
        tifffile.imwrite(tmp_path / "one.tif", np.zeros((4, 4), dtype=np.uint16))
        with pytest.raises(ValueError, match="not a"):
            dt.read_tiff(tmp_path / "one.tif")

    def test_single_tiff(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            dt.single_tiff(tmp_path)
        (tmp_path / "a" / "b").mkdir(parents=True)
        (tmp_path / "a" / "b" / "x_output.tif").write_bytes(b"")
        (tmp_path / "a" / "other.tif").write_bytes(b"")
        assert dt.single_tiff(tmp_path, "*_output.tif").name == "x_output.tif"
        with pytest.raises(ValueError, match="2 files"):
            dt.single_tiff(tmp_path)


class TestCheckpoints:
    def test_order(self) -> None:
        assert dt.checkpoint_order("support", "model_2.pth") == (2, 2**62)
        assert dt.checkpoint_order("support", "model_2_batch_4000.pth") == (2, 4000)
        assert dt.checkpoint_order("support", "model_0_batch_0.pth") is None
        assert dt.checkpoint_order("support", "model_1_batch_0.pth") == (1, 0)
        assert dt.checkpoint_order("support", "optimizer_2.pth") is None
        assert dt.checkpoint_order("srdtrans", "E_07_Iter_0123.pth") == (7, 123)
        assert dt.checkpoint_order("srdtrans", "para.yaml") is None
        assert dt.checkpoint_order("fast", "movie_Epoch_25.pth") == (25, 2**62)
        with pytest.raises(KeyError):
            dt.checkpoint_order("other", "model_1.pth")

    def test_newest(self) -> None:
        names = [
            "model_0_batch_0.pth",
            "model_0_batch_2000.pth",
            "model_0.pth",
            "model_1_batch_0.pth",
            "model_1_batch_2000.pth",
            "optimizer_1.pth",
        ]
        assert dt.newest_checkpoint("support", names) == "model_1_batch_2000.pth"
        assert dt.newest_checkpoint("support", names[:3]) == "model_0.pth"
        assert dt.newest_checkpoint("srdtrans", ["E_09_Iter_0001.pth", "E_10_Iter_0000.pth"]) == (
            "E_10_Iter_0000.pth"
        )
        assert (
            dt.newest_checkpoint("fast", ["m_Epoch_5.pth", "m_Epoch_10.pth"]) == "m_Epoch_10.pth"
        )
        with pytest.raises(FileNotFoundError):
            dt.newest_checkpoint("support", ["model_0_batch_0.pth", "log.txt"])


class TestSupport:
    def test_train_command(self) -> None:
        cmd = dt.support_train_command("py", Path("/d/in.tif"), "trial", Path("/r"), n_epochs=3)
        assert cmd[:3] == ["py", "-m", "src.train"]
        joined = " ".join(cmd)
        assert "--noisy_data /d/in.tif" in joined and "--results_dir /r" in joined
        assert "--patch_size 61 64 64" in joined and "--patch_interval 1 32 32" in joined
        assert "--input_frames 61" in joined and "--n_epochs 3" in joined
        assert "--unet_channels 16 32 64 128 256" in joined and "--bs_size 3 3" in joined
        assert all(isinstance(c, str) for c in cmd)
        wide = " ".join(dt.support_train_command("py", Path("a"), "t", Path("r"), 1, patch_xy=96))
        assert "--patch_size 61 96 96" in wide and "--patch_interval 1 48 48" in wide

    def test_patch_test_source(self) -> None:
        out = dt.patch_support_test_source(
            SUPPORT_TEST_SOURCE,
            data_file=Path("/w/in.tif"),
            model_file=Path("/w/model_3.pth"),
            output_file=Path("/w/out.tif"),
            patch_xy=96,
            batch_size=8,
        )
        assert "    data_file = '/w/in.tif'\n" in out
        assert "    model_file = '/w/model_3.pth'\n" in out
        assert "    output_file = '/w/out.tif'\n" in out
        assert "    patch_size = [61, 96, 96]\n" in out
        assert "    patch_interval = [1, 48, 48]\n" in out
        assert "    batch_size = 8\n" in out
        # untouched: blind-spot size, network widths, use of batch_size
        assert "    bs_size = 3    # modify" in out
        assert "mid_channels=[16, 32, 64, 128, 256]" in out
        assert "DataLoader(testset, batch_size=batch_size)" in out
        # keyword arguments on continuation lines are not assignments: left alone
        assert "patch_size=patch_size,\\\n        patch_interval=patch_interval)" in out
        assert "cropped2-2.tif" not in out and "bs1.pth" not in out
        assert out.count("\n") == SUPPORT_TEST_SOURCE.count("\n")
        compile(out, "test_hm2p_trial.py", "exec")

    def test_patch_refuses_a_changed_script(self) -> None:
        kwargs = {"data_file": Path("a"), "model_file": Path("b"), "output_file": Path("c")}
        with pytest.raises(ValueError, match="model_file.*found 0"):
            dt.patch_support_test_source(
                SUPPORT_TEST_SOURCE.replace("model_file =", "weights ="), **kwargs
            )
        doubled = SUPPORT_TEST_SOURCE + '    data_file = "again.tif"\n'
        with pytest.raises(ValueError, match="data_file.*found 2"):
            dt.patch_support_test_source(doubled, **kwargs)


class TestSrdtrans:
    def test_commands(self) -> None:
        train = dt.srdtrans_train_command("py", Path("/d"), "trial", n_epochs=4)
        assert train[:2] == ["py", "train.py"]
        joined = " ".join(train)
        assert "--datasets_path /d --datasets_folder trial" in joined
        assert "--n_epochs 4" in joined and "--patch_x 96 --patch_t 96" in joined
        assert "--train_datasets_size 6000" in joined and "--GPU 0" in joined
        test = dt.srdtrans_test_command(
            "py", Path("/d"), "trial", "trial_202612061200", Path("/o")
        )
        joined = " ".join(test)
        assert test[:2] == ["py", "test.py"]
        assert "--denoise_model trial_202612061200" in joined and "--output_path /o" in joined
        assert "--patch_x 96 --patch_t 96" in joined

    @pytest.mark.parametrize(("px", "pt"), [(100, 96), (96, 60), (0, 96)])
    def test_patch_sizes_must_be_multiples_of_eight(self, px: int, pt: int) -> None:
        with pytest.raises(ValueError, match="multiples of 8"):
            dt.srdtrans_train_command("py", Path("/d"), "t", 1, patch_x=px, patch_t=pt)
        with pytest.raises(ValueError, match="multiples of 8"):
            dt.srdtrans_test_command(
                "py", Path("/d"), "t", "m", Path("/o"), patch_x=px, patch_t=pt
            )


class TestFast:
    BASE = {
        "epochs": 100,
        "miniBatch_size": 4,
        "train_folder": "/elsewhere",
        "mode": "train",
        "save_freq": 25,
        "seed": 123,
        "lr": 0.0001,
        "withGT": True,
    }

    def test_config(self) -> None:
        cfg = dt.fast_train_config(self.BASE, Path("/w/fast/movie"), epochs=20, save_every=5)
        assert cfg["train_folder"] == "/w/fast/movie" and cfg["mode"] == "train"
        assert cfg["epochs"] == 20 and cfg["save_freq"] == 5 and cfg["miniBatch_size"] == 4
        assert cfg["withGT"] is False and cfg["data_type"] == "3D"
        assert cfg["seed"] == 123 and cfg["lr"] == 0.0001  # kept from the repository file
        assert self.BASE["train_folder"] == "/elsewhere"  # the input is not changed
        json.dumps(cfg)

    def test_config_refuses(self) -> None:
        with pytest.raises(ValueError, match="exceeds epochs"):
            dt.fast_train_config(self.BASE, Path("/w"), epochs=3, save_every=5)
        with pytest.raises(ValueError, match="positive"):
            dt.fast_train_config(self.BASE, Path("/w"), epochs=0, save_every=0)

    def test_commands(self) -> None:
        assert dt.fast_train_command("py", Path("/c.json")) == [
            "py",
            "main.py",
            "--config_path",
            "/c.json",
        ]
        assert dt.fast_test_command("py", Path("/k/config.json"), Path("/t")) == [
            "py",
            "main.py",
            "--config_path",
            "/k/config.json",
            "--test_path",
            "/t",
        ]

    def test_reported_error(self) -> None:
        assert dt.fast_reported_error("Epoch 1\nSaved: x\nTest End\n") is None
        assert dt.fast_reported_error("start\n  Error: CUDA out of memory\n") == (
            "Error: CUDA out of memory"
        )


class TestSuite2pAndStorage:
    def test_overrides(self) -> None:
        assert dt.registration_overrides() == {"io": {"delete_bin": False}}
        assert dt.arm_overrides() == {"run": {"do_registration": 0}}
        assert dt.arm_overrides(register_again=True) == {"run": {"do_registration": 1}}

    def test_trial_prefix(self) -> None:
        assert dt.trial_prefix("2026-12-smoke", "20211102_15_11_34_1115465") == (
            "denoise-trial/2026-12-smoke/20211102_15_11_34_1115465/"
        )
        for bad in ("", "a/b", "../x", "a b"):
            with pytest.raises(ValueError):
                dt.trial_prefix(bad, "exp")
            with pytest.raises(ValueError):
                dt.trial_prefix("tag", bad)

    def test_constants(self) -> None:
        assert set(dt.REPOSITORIES) == set(dt.METHODS)
        for url, commit in dt.REPOSITORIES.values():
            assert url.startswith("https://github.com/") and len(commit) == 40
        assert dt.CONTROL_ARM not in dt.METHODS
