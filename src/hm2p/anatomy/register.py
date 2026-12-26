"""Brain registration to Allen CCFv3 atlas via brainreg.

Registers serial2p whole-brain volumes to the Allen Mouse Brain Common
Coordinate Framework v3 (CCFv3) using the BrainGlobe brainreg tool.

References
----------
Tyson et al. 2022. "Accurate determination of marker location within
whole-brain microscopy images." Scientific Reports.
doi:10.1038/s41598-021-04676-9

Wang et al. 2020. "The Allen Mouse Brain Common Coordinate Framework."
Cell. doi:10.1016/j.cell.2020.04.007
"""

from __future__ import annotations

import subprocess
from collections.abc import Sequence
from pathlib import Path

import structlog

logger = structlog.get_logger(__name__)


def find_signal_channels(brains_dir: Path, channel: str = "green") -> list[Path]:
    """List the volumes of one channel in the folder of sorted brains.

    The folder is flat: one TIFF per brain and channel, for example
    ``ds_TC_1118213_221201_123256_25_25_ch03_chan_3_green.tif``. It also holds a
    ``green/`` subfolder with a second copy of the green volumes, so
    subfolders are not searched.

    Args:
        brains_dir: Folder with the downsampled whole-brain TIFFs.
        channel: Channel name to look for in the file name (case-insensitive).

    Returns:
        Sorted paths. Empty if there are none.
    """
    return sorted(
        p
        for p in brains_dir.iterdir()
        if p.is_file()
        and p.suffix.lower() in (".tif", ".tiff")
        and p.stem.lower().endswith(channel.lower())
    )


def run_brainreg(
    signal_path: Path,
    output_dir: Path,
    voxel_size: tuple[float, float, float] = (25.0, 25.0, 25.0),
    orientation: str = "psl",
    atlas: str = "allen_mouse_25um",
    additional: Sequence[Path] = (),
) -> Path:
    """Run brainreg registration on one whole-brain TIFF.

    Calls the ``brainreg`` CLI via :func:`subprocess.run`.  The output
    directory is created if it does not exist.

    Args:
        signal_path: Volume that is registered to the atlas.
        output_dir: Directory where brainreg writes its output.
        voxel_size: Isotropic voxel dimensions in micrometres (X, Y, Z).
        orientation: Three-letter BrainGlobe orientation code. brainreg cannot
            detect a mirrored volume, so a wrong left/right letter swaps the
            hemispheres without an error.
        atlas: BrainGlobe atlas name.
        additional: Further channels of the same brain, warped with the
            transform found for *signal_path*.

    Returns:
        The *output_dir* path (same as the input argument).

    Raises:
        FileNotFoundError: If *signal_path* does not exist.
        subprocess.CalledProcessError: If brainreg exits with non-zero status.
    """
    if not signal_path.exists():
        raise FileNotFoundError(f"Signal file not found: {signal_path}")

    output_dir.mkdir(parents=True, exist_ok=True)

    vx, vy, vz = voxel_size
    cmd: list[str] = [
        "brainreg",
        str(signal_path),
        str(output_dir),
        "-v",
        str(vx),
        str(vy),
        str(vz),
        "--orientation",
        orientation,
        "--atlas",
        atlas,
        "--save-original-orientation",
    ]
    if additional:
        cmd += ["--additional", *(str(p) for p in additional)]

    logger.info(
        "running_brainreg",
        signal=str(signal_path),
        output=str(output_dir),
        voxel_size=voxel_size,
        orientation=orientation,
        atlas=atlas,
    )

    subprocess.run(cmd, check=True)

    logger.info("brainreg_complete", output=str(output_dir))
    return output_dir


def batch_register(
    brains_dir: Path,
    output_dir: Path,
    voxel_size: tuple[float, float, float] = (25.0, 25.0, 25.0),
    orientation: str = "psl",
    channel: str = "green",
) -> list[dict]:
    """Register every brain in the folder of sorted brains.

    Runs brainreg on each volume of *channel* directly in *brains_dir*. The
    output goes to a subfolder of *output_dir* named after the file. A brain that
    fails is recorded and the others are still run.

    Args:
        brains_dir: Folder with the downsampled whole-brain TIFFs (see
            :func:`find_signal_channels`).
        output_dir: Parent folder for the registration outputs.
        voxel_size: Voxel dimensions in micrometres.
        orientation: Three-letter BrainGlobe orientation code.
        channel: Channel to register.

    Returns:
        One dict per brain with keys ``signal_path``, ``output_dir``, ``status``
        (``"success"`` or ``"error"``) and, on failure, ``error``.
    """
    signal_paths = find_signal_channels(brains_dir, channel)
    if not signal_paths:
        logger.warning("no_brain_volumes", brains_dir=str(brains_dir), channel=channel)
        return []

    results: list[dict] = []
    for signal_path in signal_paths:
        out = output_dir / signal_path.stem
        result: dict = {"signal_path": str(signal_path), "output_dir": str(out)}
        try:
            run_brainreg(signal_path, out, voxel_size=voxel_size, orientation=orientation)
            result["status"] = "success"
        except (OSError, subprocess.CalledProcessError) as exc:
            result["status"] = "error"
            result["error"] = str(exc)
            logger.error("batch_register_error", signal=str(signal_path), error=str(exc))
        results.append(result)

    logger.info(
        "batch_register_complete",
        total=len(results),
        success=sum(1 for r in results if r["status"] == "success"),
        errors=sum(1 for r in results if r["status"] == "error"),
    )
    return results
