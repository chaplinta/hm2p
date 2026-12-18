"""Alternate scan lines of a raw two-photon movie, brought back into line.

The microscope scans lines in both directions. If the detector signal is read
out with a slightly wrong delay, the lines scanned one way lie to the side of
the lines scanned the other way, and vertical edges look like a comb. In the
recordings of 2022 the two sets of lines are 1.0 to 1.5 px apart, in those of
2021 0.1 to 0.8 px (measured 2026-12-17).

In six sessions the frames, too, were scanned alternately from top to bottom
and from bottom to top (``y.bidirectional`` in the ``_XYT.ini``). A row is
then scanned to the right in one frame and to the left in the next, and the
offset changes sign from frame to frame. One constant per recording
(Suite2p's ``do_bidiphase``) cannot describe this, so the offset is measured
for frames of even and odd number separately.

The offset is measured by cross-correlating each row with the mean of its two
neighbours, which were scanned the other way. The frames must be raw: motion
correction moves frames up and down and mixes the two sets of rows.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

MAX_OFFSET_PX = 6.0
OFFSET_STEP_PX = 0.01
MAX_SPATIAL_FREQ = 0.25  # cycles per pixel; finer detail is mostly noise
EDGE_ROWS = 12
PAD_PX = 8


def line_offset(frames: np.ndarray, row_step: int = 1) -> float:
    """Sideways offset (px) of the odd rows relative to the even rows.

    Positive when the odd rows lie to the right.

    Parameters
    ----------
    frames
        ``(n, Ly, Lx)`` raw frames in which a given row was always scanned in
        the same direction.
    row_step
        Distance to the rows compared with. 1 compares rows scanned in
        opposite directions; 2 compares rows scanned in the same direction
        and has to give 0 (a check of the method).
    """
    x = np.asarray(frames, dtype=np.float64)
    if x.ndim != 3 or x.shape[1] < 2 * row_step + 3:
        raise ValueError(f"need (n, Ly, Lx) frames with enough rows, got {x.shape}")
    edge = EDGE_ROWS if x.shape[1] > 4 * EDGE_ROWS else 0
    rows = np.arange(edge + row_step, x.shape[1] - edge - row_step)
    window = np.hanning(x.shape[2])

    def spectrum(a: np.ndarray) -> np.ndarray:
        return np.asarray(np.fft.rfft((a - a.mean(axis=-1, keepdims=True)) * window))

    cross = spectrum(x[:, rows]) * np.conj(
        spectrum((x[:, rows - row_step] + x[:, rows + row_step]) / 2)
    )
    odd = rows % 2 == 1
    total = cross[:, odd].sum(axis=(0, 1)) + np.conj(cross[:, ~odd]).sum(axis=(0, 1))
    freq = np.fft.rfftfreq(x.shape[2])
    total[(freq > MAX_SPATIAL_FREQ) | (freq == 0)] = 0
    if not np.abs(total).any():
        return 0.0
    shifts = np.arange(-MAX_OFFSET_PX, MAX_OFFSET_PX + OFFSET_STEP_PX / 2, OFFSET_STEP_PX)
    score = np.real(total[None] * np.exp(2j * np.pi * freq[None] * shifts[:, None])).sum(axis=1)
    return float(shifts[int(score.argmax())])


def measure_offsets(
    movie: np.ndarray, n_windows: int = 12, window: int = 60
) -> tuple[float, float]:
    """``(offset in frames of even number, offset in frames of odd number)``, in px.

    The median over *n_windows* short stretches spread over the recording.
    """
    n = movie.shape[0]
    size = min(window, n)
    starts = np.unique(np.linspace(0, n - size, min(n_windows, max(1, n // size))).astype(int))
    values: dict[int, list[float]] = {0: [], 1: []}
    for start in starts:
        block = np.asarray(movie[start : start + size])
        for parity in (0, 1):
            sub = block[(parity - start) % 2 :: 2]
            if len(sub):
                values[parity].append(line_offset(sub))
    even = float(np.median(values[0]))
    return even, float(np.median(values[1])) if values[1] else even


def realign(frames: np.ndarray, offsets: tuple[float, float], first_frame: int = 0) -> np.ndarray:
    """*frames* with odd and even rows moved towards each other by half the offset.

    Both sets of rows are interpolated (Fourier shift, ends mirrored), so that
    neither is smoother than the other. The type of *frames* is kept.
    """
    x = np.asarray(frames)
    n, _, lx = x.shape
    pad = min(PAD_PX, lx - 1)
    wide = np.pad(x.astype(np.float64), ((0, 0), (0, 0), (pad, pad)), mode="reflect")
    width = wide.shape[2]
    freq = np.fft.rfftfreq(width)
    spec = np.fft.rfft(wide)
    half = np.array([offsets[(first_frame + i) % 2] / 2 for i in range(n)])
    phase = np.exp(2j * np.pi * freq[None, :] * half[:, None])
    spec[:, 1::2] *= phase[:, None]
    spec[:, 0::2] *= np.conj(phase)[:, None]
    out = np.fft.irfft(spec, width)[:, :, pad : pad + lx]
    if np.issubdtype(x.dtype, np.integer):
        info = np.iinfo(x.dtype)
        out = np.clip(np.rint(out), info.min, info.max)
    return np.asarray(out.astype(x.dtype))


def read_tiff_pages(path: Path) -> np.ndarray:
    """All pages of a TIFF as ``(n, Ly, Lx)``.

    The microscope writes every frame as a page without saying that the pages
    belong together, and ``tifffile.imread`` then returns the first one only.
    """
    import tifffile

    with tifffile.TiffFile(path) as tif:
        n = len(tif.pages)
        first = tif.pages[0].asarray()
        if n < 2 or first.ndim != 2:
            raise ValueError(f"{path}: expected a movie, got {n} page(s) of shape {first.shape}")
        out = np.empty((n, *first.shape), dtype=first.dtype)
        for i, page in enumerate(tif.pages):
            out[i] = page.asarray()
    return out


def realign_tiff(src: Path, dst: Path, chunk: int = 500) -> dict[str, float]:
    """Write *src* with its scan lines realigned to *dst*; *src* is only read.

    Returns
    -------
    dict
        ``offset_even_frames``, ``offset_odd_frames`` (px, measured in *src*)
        and ``left_even_frames``, ``left_odd_frames`` (measured in *dst*).
    """
    import tifffile

    src, dst = Path(src), Path(dst)
    if src.resolve() == dst.resolve():
        raise ValueError("the realigned movie must not replace the raw one")
    movie = read_tiff_pages(src)
    offsets = measure_offsets(movie)
    dst.parent.mkdir(parents=True, exist_ok=True)
    out = np.empty(movie.shape, dtype=movie.dtype.newbyteorder("="))
    for start in range(0, movie.shape[0], chunk):
        out[start : start + chunk] = realign(movie[start : start + chunk], offsets, start)
    left = measure_offsets(out)
    tifffile.imwrite(dst, out, bigtiff=True, photometric="minisblack")
    log.info("%s: offsets %.2f / %.2f px, after %.2f / %.2f", src.name, *offsets, *left)
    return {
        "offset_even_frames": offsets[0],
        "offset_odd_frames": offsets[1],
        "left_even_frames": left[0],
        "left_odd_frames": left[1],
    }
