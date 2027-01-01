"""Tests for hm2p.qc.somadend (synthetic arrays only)."""

from __future__ import annotations

import base64

import numpy as np
import pytest

from hm2p.qc.somadend import crop_box, crop_u8, outlines


def test_crop_box_adds_the_margin_and_reaches_the_smallest_size():
    assert crop_box([40, 49], [100, 119], (200, 300), margin=5, min_size=10) == (35, 55, 95, 125)
    y0, y1, x0, x1 = crop_box([40, 49], [100, 119], (200, 300), margin=5, min_size=64)
    assert (y1 - y0, x1 - x0) == (64, 64)
    assert y0 <= 35 and y1 >= 55 and x0 <= 95 and x1 >= 125  # still holds the pixels and margin
    assert abs((y0 + y1) / 2 - 45) <= 1 and abs((x0 + x1) / 2 - 110) <= 1  # about their centre


def test_crop_box_stays_inside_the_frame():
    assert crop_box([0, 3], [296, 299], (200, 300), margin=10, min_size=40) == (0, 40, 260, 300)
    # a frame smaller than the smallest size: the whole frame
    assert crop_box([5], [5], (30, 50), margin=4, min_size=64) == (0, 30, 0, 50)
    with pytest.raises(ValueError):
        crop_box([], [], (30, 50))


def test_crop_u8_scales_between_percentiles_and_marks_missing_pixels():
    img = np.arange(100.0).reshape(10, 10)
    img[0, 0] = np.nan
    out = crop_u8(img, (0, 10, 0, 10), low=0, high=100)
    q = np.frombuffer(base64.b64decode(out["b64"]), dtype=np.uint8).reshape(out["h"], out["w"])
    assert (out["w"], out["h"]) == (10, 10)
    assert q[0, 0] == 255 and q[0, 1] == 0 and q[9, 9] == 254
    assert np.all(np.diff(q.ravel()[1:].astype(int)) >= 0)
    part = crop_u8(img, (2, 5, 3, 9))
    assert (part["w"], part["h"]) == (6, 3)
    flat = crop_u8(np.full((4, 4), 7.0), (0, 4, 0, 4))
    assert set(base64.b64decode(flat["b64"])) == {0}
    empty = crop_u8(np.full((4, 4), np.nan), (0, 4, 0, 4))
    assert set(base64.b64decode(empty["b64"])) == {255}


def _area(poly):
    x, y = np.array(poly).T
    return 0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))


def test_outlines_follow_the_pixel_edges_in_crop_coordinates():
    yy, xx = np.mgrid[20:24, 30:36]  # 4 rows, 6 columns
    polys = outlines(yy.ravel(), xx.ravel(), (15, 40, 25, 60))
    assert len(polys) == 1
    x, y = np.array(polys[0]).T
    assert polys[0][0] == polys[0][-1]  # closed
    # the outline of a rectangle of pixels cuts its corners, so it lies half a pixel inside
    assert x.min() == pytest.approx(5.0) and x.max() == pytest.approx(11.0)
    assert y.min() == pytest.approx(5.0) and y.max() == pytest.approx(9.0)
    assert _area(polys[0]) == pytest.approx(24.0 - 4 * 0.125)


def test_outlines_of_separate_pieces_and_of_pixels_outside_the_box():
    y = np.r_[np.full(3, 5), np.full(3, 12)]
    x = np.r_[np.arange(3), np.arange(3) + 10]
    assert len(outlines(y, x, (0, 20, 0, 20))) == 2
    # the second piece lies outside this box
    assert len(outlines(y, x, (0, 8, 0, 8))) == 1
    assert outlines([50], [50], (0, 8, 0, 8)) == []
    # a single pixel at the corner of the box still closes
    one = outlines([0], [0], (0, 8, 0, 8))
    assert len(one) == 1 and one[0][0] == one[0][-1]
