"""Trial of self-supervised denoisers on one registered two-photon movie.

Helpers for a one-session comparison of three denoisers. The movie is
registered once with the Stage 1 settings, cropped to the region that is
valid in every frame and written as one TIFF stack. Each denoiser is trained
on that stack and applied to it. Every version of the movie (not denoised,
and one per denoiser) then goes through the same ROI detection.

This module holds the parts that do not need a GPU or the denoisers
themselves: reading the registered binary, intensity scaling, the command
lines and configuration files of the three tools, and the choice of
checkpoint. The tools are run as external programs from clones of their
repositories at fixed commits; none of their code is part of this package.
``scripts/pipeline/run_denoise_trial.py`` calls these helpers on the GPU machine.

The denoisers are not part of the pipeline. Nothing here is used by Stages
0 to 6.

References:
    Eom et al. 2023. "Statistically unbiased prediction enables accurate
    denoising of voltage imaging data." Nature Methods.
    doi:10.1038/s41592-023-02005-8
    https://github.com/NICALab/SUPPORT

    Li et al. 2023. "Spatial redundancy transformer for self-supervised
    fluorescence image denoising." Nature Computational Science.
    doi:10.1038/s43588-023-00568-2
    https://github.com/cabooster/SRDTrans

    Wang et al. 2025. "Real-time self-supervised denoising for high-speed
    fluorescence neural imaging." Nature Communications.
    doi:10.1038/s41467-025-64681-8
    https://github.com/FDU-donglab/FAST
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

METHODS: tuple[str, ...] = ("support", "srdtrans", "fast")
"""Denoisers in the trial, in the order they are run."""

CONTROL_ARM = "control"
"""Name of the version of the movie that is not denoised."""

STORED_ARM = "stored"
"""Name of the Suite2p run on the raw frames with the settings of October 2026."""

REPOSITORIES: dict[str, tuple[str, str]] = {
    "support": (
        "https://github.com/NICALab/SUPPORT.git",
        "9fba0f415b35106d7d7b9c0144e72917329f0575",  # pragma: allowlist secret
    ),
    "srdtrans": (
        "https://github.com/cabooster/SRDTrans.git",
        "e88de278ac1d09ad2b9678a21d565a2258afcd36",  # pragma: allowlist secret
    ),
    "fast": (
        "https://github.com/FDU-donglab/FAST.git",
        "6f92663f7a36589507cac57c8d24cfd8adbce7b1",  # pragma: allowlist secret
    ),
}
"""Repository URL and commit of each tool (the heads on 2026-12-06)."""

SUPPORT_INPUT_FRAMES = 61
"""Frames SUPPORT reads per prediction; its test script drops 30 at each end."""

SUPPORT_UNET_CHANNELS: tuple[int, ...] = (16, 32, 64, 128, 256)
"""Channel widths that SUPPORT's ``src/test.py`` builds the network with."""

INT16_MAX = 32767
SCALE_TARGET = 30000
SCALE_MAX = 16


# ---------------------------------------------------------------------------
# Movie handling
# ---------------------------------------------------------------------------


def read_registered_binary(
    bin_path: Path,
    n_frames: int,
    ly: int,
    lx: int,
    yrange: Sequence[int],
    xrange: Sequence[int],
) -> np.ndarray:
    """Read Suite2p's registered binary, cropped to the valid region.

    The binary is int16, frame after frame. Its frame size is taken from
    the file size: full frames (``ly`` by ``lx``) are cropped to ``yrange``
    and ``xrange``; a file that already holds cropped frames is returned as
    it is. Any other size is an error.

    Args:
        bin_path: Path to ``data.bin``.
        n_frames: Number of frames in the file.
        ly: Full frame height in pixels.
        lx: Full frame width in pixels.
        yrange: First row and one past the last row that are valid in every
            frame after registration.
        xrange: The same for columns.

    Returns:
        ``(n_frames, yrange[1] - yrange[0], xrange[1] - xrange[0])`` int16
        array (a copy, not a view of the file).

    Raises:
        ValueError: if the file size matches neither frame size or the
            ranges do not lie inside the frame.
    """
    y0, y1 = int(yrange[0]), int(yrange[1])
    x0, x1 = int(xrange[0]), int(xrange[1])
    if not (0 <= y0 < y1 <= ly and 0 <= x0 < x1 <= lx):
        raise ValueError(f"ranges {yrange}, {xrange} do not lie inside a {ly} x {lx} frame")
    size = Path(bin_path).stat().st_size
    full = n_frames * ly * lx * 2
    cropped = n_frames * (y1 - y0) * (x1 - x0) * 2
    if size == full:
        movie = np.memmap(bin_path, dtype=np.int16, mode="r", shape=(n_frames, ly, lx))
        return np.array(movie[:, y0:y1, x0:x1])
    if size == cropped:
        movie = np.memmap(bin_path, dtype=np.int16, mode="r", shape=(n_frames, y1 - y0, x1 - x0))
        return np.array(movie)
    raise ValueError(
        f"{bin_path} has {size} bytes; expected {full} (full frames) or {cropped} (cropped frames)"
    )


def choose_scale(max_value: float, target: int = SCALE_TARGET, max_scale: int = SCALE_MAX) -> int:
    """Whole-number factor that spreads the movie over the int16 range.

    Two of the tools write whole numbers. Multiplying the input by a factor
    first keeps detail below one count of the original movie in their
    output. The factor is the largest whole number, at most ``max_scale``,
    that keeps ``max_value`` at or below ``target``; it is 1 if the movie
    already exceeds the target.

    Raises:
        ValueError: if ``max_value`` is not a positive finite number.
    """
    if not np.isfinite(max_value) or max_value <= 0:
        raise ValueError(f"movie maximum must be positive and finite, got {max_value}")
    return int(max(1, min(max_scale, target // int(np.ceil(max_value)))))


def to_denoiser_input(movie: np.ndarray, scale: int) -> np.ndarray:
    """Registered movie as the uint16 stack given to every denoiser.

    Values below zero (possible after registration) are set to zero, the
    movie is multiplied by ``scale`` and limited to the int16 maximum, so
    that the same numbers can later be read by Suite2p without halving
    (Suite2p halves uint16 input; the arms are written as int16).
    """
    out = np.clip(movie.astype(np.int32), 0, None) * int(scale)
    return np.clip(out, 0, INT16_MAX).astype(np.uint16)


def to_suite2p_int16(movie: np.ndarray) -> tuple[np.ndarray, int]:
    """Round a movie to int16 for Suite2p and count the values that were limited.

    Returns:
        The int16 movie and the number of values outside the int16 range
        (or not finite) before limiting. Values that are not finite become 0.
    """
    m = np.asarray(movie)
    if m.dtype == np.int16:
        return m, 0
    if m.dtype.kind in "iu":
        bad = int(np.count_nonzero((m < -INT16_MAX - 1) | (m > INT16_MAX)))
        return np.clip(m, -INT16_MAX - 1, INT16_MAX).astype(np.int16), bad
    finite = np.isfinite(m)
    rounded = np.rint(np.where(finite, m, 0.0))
    bad = int(np.count_nonzero(~finite | (rounded < -INT16_MAX - 1) | (rounded > INT16_MAX)))
    return np.clip(rounded, -INT16_MAX - 1, INT16_MAX).astype(np.int16), bad


def common_frame_range(n_frames: int, dropped: Mapping[str, tuple[int, int]]) -> tuple[int, int]:
    """Frames of the input that every arm holds.

    Args:
        n_frames: Frames in the denoiser input.
        dropped: Per arm, the number of frames it lacks at the start and at
            the end (SUPPORT drops 30 and 30; the others none).

    Returns:
        ``(start, stop)`` in input frames.

    Raises:
        ValueError: if no frame is left or a count is negative.
    """
    if any(a < 0 or b < 0 for a, b in dropped.values()):
        raise ValueError(f"dropped frame counts must not be negative: {dict(dropped)}")
    start = max((a for a, _ in dropped.values()), default=0)
    stop = n_frames - max((b for _, b in dropped.values()), default=0)
    if stop <= start:
        raise ValueError(f"no frame is common to all arms ({n_frames} frames, {dict(dropped)})")
    return start, stop


def trim_to_common(
    movie: np.ndarray, dropped: tuple[int, int], common: tuple[int, int]
) -> np.ndarray:
    """Cut one arm's movie to the common frame range.

    Args:
        movie: The arm's movie; its first frame is input frame ``dropped[0]``.
        dropped: Frames this arm lacks at the start and at the end.
        common: ``(start, stop)`` from :func:`common_frame_range`.

    Raises:
        ValueError: if the movie does not cover the common range.
    """
    start, stop = common
    first = start - dropped[0]
    last = stop - dropped[0]
    if first < 0 or last > movie.shape[0]:
        raise ValueError(
            f"movie of {movie.shape[0]} frames starting at input frame {dropped[0]} "
            f"does not cover frames {start} to {stop}"
        )
    return movie[first:last]


def write_tiff(path: Path, movie: np.ndarray) -> None:
    """Write a ``(frames, y, x)`` stack as one TIFF file (BigTIFF above 2 GiB)."""
    import tifffile

    path.parent.mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(path, movie, bigtiff=movie.nbytes > 2**31, photometric="minisblack")


def read_tiff(path: Path) -> np.ndarray:
    """Read a TIFF stack as ``(frames, y, x)``."""
    import tifffile

    movie = np.asarray(tifffile.imread(path))
    if movie.ndim != 3:
        raise ValueError(f"{path} is not a (frames, y, x) stack: shape {movie.shape}")
    return movie


def single_tiff(folder: Path, pattern: str = "*.tif") -> Path:
    """The one TIFF under ``folder`` that matches ``pattern`` (searched recursively).

    Raises:
        FileNotFoundError: if there is none.
        ValueError: if there is more than one.
    """
    found = sorted(Path(folder).rglob(pattern))
    if not found:
        raise FileNotFoundError(f"no file matching {pattern} under {folder}")
    if len(found) > 1:
        raise ValueError(f"{len(found)} files match {pattern} under {folder}: {found[:3]}")
    return found[0]


# ---------------------------------------------------------------------------
# Checkpoints
# ---------------------------------------------------------------------------

_CHECKPOINT_PATTERNS: dict[str, tuple[re.Pattern[str], ...]] = {
    # SUPPORT: model_<epoch>.pth after an epoch, model_<epoch>_batch_<i>.pth inside one
    "support": (
        re.compile(r"^model_(?P<epoch>\d+)\.pth$"),
        re.compile(r"^model_(?P<epoch>\d+)_batch_(?P<step>\d+)\.pth$"),
    ),
    "srdtrans": (re.compile(r"^E_(?P<epoch>\d+)_Iter_(?P<step>\d+)\.pth$"),),
    "fast": (re.compile(r"^.*_Epoch_(?P<epoch>\d+)\.pth$"),),
}


def checkpoint_order(method: str, name: str) -> tuple[int, int] | None:
    """Training progress of a checkpoint file name, or None if it is not one.

    The result orders checkpoints of one run: ``(epoch, step)``. A SUPPORT
    file written after a whole epoch sorts after every file written inside
    that epoch. A SUPPORT file written at batch 0 of epoch 0 holds the
    untrained network and is not counted as a checkpoint.

    Raises:
        KeyError: for an unknown method.
    """
    for pattern in _CHECKPOINT_PATTERNS[method]:
        m = pattern.match(name)
        if m is None:
            continue
        epoch = int(m.group("epoch"))
        if "step" not in m.groupdict():
            # end of an epoch: after any step inside it
            return epoch, 2**62
        step = int(m.group("step"))
        if method == "support" and epoch == 0 and step == 0:
            return None
        return epoch, step
    return None


def newest_checkpoint(method: str, names: Iterable[str]) -> str:
    """The checkpoint with the most training among ``names``.

    Raises:
        FileNotFoundError: if no name is a checkpoint of ``method``.
    """
    ranked = [(order, n) for n in names if (order := checkpoint_order(method, n)) is not None]
    if not ranked:
        raise FileNotFoundError(f"no {method} checkpoint among {sorted(names)[:5]}")
    return max(ranked)[1]


# ---------------------------------------------------------------------------
# SUPPORT
# ---------------------------------------------------------------------------


def support_train_command(
    python: str,
    data: Path,
    exp_name: str,
    results_dir: Path,
    n_epochs: int,
    patch_xy: int = 64,
    batch_size: int = 16,
    n_cpu: int = 4,
    checkpoint_every_batches: int = 2000,
) -> list[str]:
    """Command that trains SUPPORT on one TIFF (run inside its repository).

    The network widths are those its test script builds
    (:data:`SUPPORT_UNET_CHANNELS`), so that the trained weights load there.
    The patch is 61 frames by ``patch_xy`` by ``patch_xy`` pixels with a
    spatial step of half a patch; it has to fit inside the cropped frame.
    """
    half = patch_xy // 2
    return [
        python, "-m", "src.train",
        "--exp_name", exp_name,
        "--noisy_data", str(data),
        "--results_dir", str(results_dir),
        "--n_epochs", str(n_epochs),
        "--input_frames", str(SUPPORT_INPUT_FRAMES),
        "--patch_size", str(SUPPORT_INPUT_FRAMES), str(patch_xy), str(patch_xy),
        "--patch_interval", "1", str(half), str(half),
        "--batch_size", str(batch_size),
        "--unet_channels", *[str(c) for c in SUPPORT_UNET_CHANNELS],
        "--bs_size", "3", "3",
        "--n_cpu", str(n_cpu),
        "--checkpoint_interval", "1",
        "--checkpoint_interval_batch", str(checkpoint_every_batches),
    ]  # fmt: skip


def patch_support_test_source(
    source: str,
    *,
    data_file: Path,
    model_file: Path,
    output_file: Path,
    patch_xy: int = 64,
    batch_size: int = 16,
) -> str:
    """Text of SUPPORT's ``src/test.py`` with its fixed settings replaced.

    That script takes no arguments: the input, the weights, the output and
    the patch sizes are assignments in its main block. Each of those
    assignments (a line of the form ``name = value``) is replaced, keeping
    its indentation. The blind-spot size
    and network widths are left as the script has them (3, and
    :data:`SUPPORT_UNET_CHANNELS`), which is what
    :func:`support_train_command` trains with.

    Raises:
        ValueError: if one of the assignments is not found exactly once, so
            that a changed script is noticed and not run half-patched.
    """
    half = patch_xy // 2
    values = {
        "data_file": repr(str(data_file)),
        "model_file": repr(str(model_file)),
        "output_file": repr(str(output_file)),
        "patch_size": repr([SUPPORT_INPUT_FRAMES, patch_xy, patch_xy]),
        "patch_interval": repr([1, half, half]),
        "batch_size": repr(int(batch_size)),
    }
    out = source
    for name, value in values.items():
        # a statement "name = value"; a keyword argument on a continuation line
        # ("patch_interval=patch_interval)") has no spaces round the sign
        pattern = re.compile(rf"^(?P<indent>[ \t]*){name} = [^\n]*$", re.MULTILINE)
        found = pattern.findall(out)
        if len(found) != 1:
            raise ValueError(
                f"expected one assignment of {name} in SUPPORT's test script, found {len(found)}"
            )
        replacement = r"\g<indent>" + f"{name} = {value}".replace("\\", "\\\\")
        out = pattern.sub(replacement, out)
    return out


# ---------------------------------------------------------------------------
# SRDTrans
# ---------------------------------------------------------------------------


def _check_srdtrans_patch(patch_x: int, patch_t: int) -> None:
    if patch_x % 8 or patch_t % 8 or patch_x <= 0 or patch_t <= 0:
        raise ValueError(
            f"SRDTrans patch sizes must be positive multiples of 8: {patch_x}, {patch_t}"
        )


def srdtrans_train_command(
    python: str,
    datasets_path: Path,
    folder: str,
    n_epochs: int,
    patch_x: int = 96,
    patch_t: int = 96,
    train_patches: int = 6000,
    gpu: str = "0",
) -> list[str]:
    """Command that trains SRDTrans on the TIFFs in ``datasets_path/folder``.

    Run inside its repository: checkpoints go to ``pth/<folder>_<time>/``
    there, one per epoch. The folder must hold TIFF files only.
    """
    _check_srdtrans_patch(patch_x, patch_t)
    return [
        python, "train.py",
        "--datasets_path", str(datasets_path),
        "--datasets_folder", folder,
        "--n_epochs", str(n_epochs),
        "--GPU", gpu,
        "--train_datasets_size", str(train_patches),
        "--patch_x", str(patch_x),
        "--patch_t", str(patch_t),
    ]  # fmt: skip


def srdtrans_test_command(
    python: str,
    datasets_path: Path,
    folder: str,
    model_folder: str,
    output_path: Path,
    patch_x: int = 96,
    patch_t: int = 96,
    gpu: str = "0",
) -> list[str]:
    """Command that applies the last SRDTrans checkpoint in ``pth/<model_folder>``.

    The patch sizes have to equal those used in training. The output is a
    TIFF named ``*_output.tif`` under ``output_path``, in the data type of
    the input, with the frame count of the input.
    """
    _check_srdtrans_patch(patch_x, patch_t)
    return [
        python, "test.py",
        "--datasets_path", str(datasets_path),
        "--datasets_folder", folder,
        "--denoise_model", model_folder,
        "--output_path", str(output_path),
        "--GPU", gpu,
        "--patch_x", str(patch_x),
        "--patch_t", str(patch_t),
    ]  # fmt: skip


# ---------------------------------------------------------------------------
# FAST
# ---------------------------------------------------------------------------


def fast_train_config(
    base: Mapping[str, Any],
    train_folder: Path,
    epochs: int,
    save_every: int = 1,
    window_frames: int = 4,
    train_frames: int = 2000,
    gpu: str = "0",
) -> dict[str, Any]:
    """FAST's ``params.json`` for training on the TIFFs in ``train_folder``.

    Starts from the file in the repository (``base``) and sets the keys
    that the run depends on. ``window_frames`` is the number of frames the
    network reads and writes at once (``miniBatch_size`` in FAST).
    Weights are saved every ``save_every`` epochs; FAST writes nothing if
    training stops before the first save.

    Raises:
        ValueError: if ``save_every`` exceeds ``epochs`` or a count is not
            positive.
    """
    if min(epochs, save_every, window_frames, train_frames) <= 0:
        raise ValueError("epochs, save_every, window_frames and train_frames must be positive")
    if save_every > epochs:
        raise ValueError(f"save_every ({save_every}) exceeds epochs ({epochs}): nothing is saved")
    cfg = dict(base)
    cfg.update(
        {
            "train_folder": str(train_folder),
            "mode": "train",
            "epochs": int(epochs),
            "save_freq": int(save_every),
            "miniBatch_size": int(window_frames),
            "train_frames": int(train_frames),
            "gpu_ids": gpu,
            "data_type": "3D",
            "denoising_strategy": "FAST",
            "data_extension": "tif",
            "withGT": False,
            "batch_size": 1,
        }
    )
    return cfg


def fast_train_command(python: str, config_path: Path) -> list[str]:
    """Command that trains FAST from a configuration file (run inside its repository)."""
    return [python, "main.py", "--config_path", str(config_path)]


def fast_test_command(python: str, saved_config: Path, test_folder: Path) -> list[str]:
    """Command that applies trained FAST weights to the TIFFs in ``test_folder``.

    ``saved_config`` is the ``config.json`` that training writes beside the
    weights.
    """
    return [python, "main.py", "--config_path", str(saved_config), "--test_path", str(test_folder)]


def fast_reported_error(output: str) -> str | None:
    """The error line in FAST's output, if any.

    FAST catches every exception, prints ``Error: ...`` and exits with
    status 0, so its exit status says nothing.
    """
    for line in output.splitlines():
        if line.strip().startswith("Error:"):
            return line.strip()
    return None


# ---------------------------------------------------------------------------
# Suite2p arms and storage
# ---------------------------------------------------------------------------


def registration_overrides() -> dict[str, Any]:
    """Suite2p settings for the registration run: Stage 1 settings, binary kept."""
    return {"io": {"delete_bin": False}}


def arm_overrides(register_again: bool = False) -> dict[str, Any]:
    """Suite2p settings for detection on one arm of the trial.

    The arms are already registered and cropped, so registration is
    switched off unless ``register_again`` is set.
    """
    return {"run": {"do_registration": 1 if register_again else 0}}


def trial_prefix(tag: str, exp_id: str) -> str:
    """S3 key prefix of one trial run (in the derivatives bucket).

    Raises:
        ValueError: if ``tag`` or ``exp_id`` holds anything but letters,
            digits, ``-`` and ``_``.
    """
    for value in (tag, exp_id):
        if not re.fullmatch(r"[A-Za-z0-9_-]+", value):
            raise ValueError(f"not usable in a key prefix: {value!r}")
    return f"denoise-trial/{tag}/{exp_id}/"
