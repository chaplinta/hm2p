"""Image crops and ROI outlines for the page on soma and dendrite ROIs of one neuron.

``reports/qc/qc-somadend.html`` shows, for every soma that was given one or more dendrite ROIs
from the timing of their calcium transients (``scripts/main_findings/somadend/``), the part of
the Suite2p summary images that holds those ROIs, with their outlines, so that a process
between soma and dendrite can be looked for by eye. The functions here cut that part out of an
image (:func:`crop_box`, :func:`crop_u8`) and trace the outline of an ROI (:func:`outlines`).

Suite2p: Pachitariu M, Stringer C, Dipoppa M, et al. 2017. "Suite2p: beyond 10,000 neurons
with standard two-photon microscopy." bioRxiv. doi:10.1101/061507.
https://github.com/MouseLand/suite2p
"""

from __future__ import annotations

import base64

import numpy as np
import numpy.typing as npt


def crop_box(
    ypix: npt.ArrayLike,
    xpix: npt.ArrayLike,
    shape: tuple[int, int],
    margin: int = 12,
    min_size: int = 64,
) -> tuple[int, int, int, int]:
    """Box ``(y0, y1, x0, x1)`` around a set of pixels, end-exclusive, inside the frame.

    The bounding box of the pixels is widened by ``margin`` on every side and then, about its
    centre, to at least ``min_size`` in each direction. A box that would leave the frame is
    moved back into it; it is never larger than the frame.
    """
    y, x = np.asarray(ypix, dtype=np.int64).ravel(), np.asarray(xpix, dtype=np.int64).ravel()
    if y.size == 0:
        raise ValueError("no pixels")
    out = []
    for v, n in ((y, int(shape[0])), (x, int(shape[1]))):
        lo, hi = int(v.min()) - margin, int(v.max()) + 1 + margin
        short = min_size - (hi - lo)
        if short > 0:
            lo, hi = lo - short // 2, hi + short - short // 2
        size = min(hi - lo, n)
        lo = min(max(lo, 0), n - size)
        out += [lo, lo + size]
    return out[0], out[1], out[2], out[3]


def crop_u8(
    img: npt.ArrayLike, box: tuple[int, int, int, int], low: float = 1.0, high: float = 99.8
) -> dict:
    """The part ``box`` of an image as 8-bit grey values, base64-encoded row by row.

    Grey 0 is the ``low`` and 254 the ``high`` percentile of the finite values of the crop;
    255 marks pixels without a value (outside the part of the frame an image covers). Returns
    ``b64``, ``w`` and ``h``.
    """
    y0, y1, x0, x1 = box
    a = np.asarray(img, dtype=np.float64)[y0:y1, x0:x1]
    ok = np.isfinite(a)
    q = np.full(a.shape, 255, dtype=np.uint8)
    if ok.any():
        lo, hi = np.percentile(a[ok], [low, high])
        span = hi - lo if hi > lo else 1.0
        q[ok] = np.round(254 * np.clip((a[ok] - lo) / span, 0, 1)).astype(np.uint8)
    return {
        "b64": base64.b64encode(np.ascontiguousarray(q).tobytes()).decode("ascii"),
        "w": int(a.shape[1]),
        "h": int(a.shape[0]),
    }


def outlines(
    ypix: npt.ArrayLike, xpix: npt.ArrayLike, box: tuple[int, int, int, int]
) -> list[list[list[float]]]:
    """Outline of an ROI as closed polygons ``[[x, y], ...]`` in the coordinates of a crop.

    The polygons run along the edges of the ROI's pixels. A pixel in column ``c`` and row
    ``r`` of the crop covers ``c`` to ``c + 1`` and ``r`` to ``r + 1``, as on a canvas. An ROI
    in several pieces, or with a hole, gives several polygons. Pixels outside the box are left
    out; an ROI wholly outside it gives an empty list.
    """
    from skimage.measure import find_contours

    y0, y1, x0, x1 = box
    y = np.asarray(ypix, dtype=np.int64).ravel() - y0
    x = np.asarray(xpix, dtype=np.int64).ravel() - x0
    keep = (y >= 0) & (y < y1 - y0) & (x >= 0) & (x < x1 - x0)
    if not keep.any():
        return []
    mask = np.zeros((y1 - y0 + 2, x1 - x0 + 2))  # one empty pixel all round closes every outline
    mask[y[keep] + 1, x[keep] + 1] = 1.0
    # level 0.5 lies half-way between pixel centres, that is on the pixel edges
    return [
        [[round(float(c) - 0.5, 2), round(float(r) - 0.5, 2)] for r, c in poly]
        for poly in find_contours(mask, 0.5)
    ]
