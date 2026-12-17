"""Tests for hm2p.analysis.cells."""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from hm2p.analysis.cells import DEND, SOMA, counted_cells


def test_counts_kept_rois_of_the_wanted_type():
    types = np.array([0, 0, 1, 2, 0], dtype=np.uint8)
    keep = np.array([True, False, True, False, True])
    assert counted_cells(types, keep).tolist() == [True, False, False, False, True]
    assert counted_cells(types, keep, types=(SOMA, DEND)).tolist() == [
        True,
        False,
        True,
        False,
        True,
    ]


def test_older_files_without_the_flag_count_every_soma_and_warn(caplog):
    assert counted_cells([0, 1, 0], None).tolist() == [True, False, True]
    assert "no roi_keep" in caplog.text


def test_lengths_must_agree():
    with pytest.raises(ValueError, match="roi_keep has length 2"):
        counted_cells([0, 0, 0], [True, True])


@given(st.lists(st.tuples(st.integers(0, 2), st.booleans()), max_size=40))
def test_never_counts_an_artefact_or_a_dropped_roi(rois):
    types, keep = [r[0] for r in rois], [r[1] for r in rois]
    out = counted_cells(np.array(types, dtype=int), np.array(keep, dtype=bool), types=(0, 1))
    assert out.shape == (len(rois),)
    assert all(t != 2 and k for t, k, o in zip(types, keep, out, strict=True) if o)
