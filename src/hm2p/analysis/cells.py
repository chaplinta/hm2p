"""Which ROIs count as cells in the analysis.

Every ROI goes through stages 4 and 5. Counts, comparisons between cell types
and population analyses use the ROIs selected here: ROIs of the wanted type
that are not marked as a second outline or a piece of a soma, and not a soma
the classifier is unsure of (``roi_keep`` in ``ca.h5`` and ``sync.h5``, from
:func:`hm2p.extraction.roi_flags.keep_rois`). Cells without transients are
included: they are cells, and leaving them out would raise the fraction of
tuned cells.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable

import numpy as np
import numpy.typing as npt

log = logging.getLogger(__name__)

SOMA, DEND, ARTEFACT = 0, 1, 2  # roi_types codes of ca.h5 and sync.h5


def counted_cells(
    roi_types: npt.ArrayLike,
    roi_keep: npt.ArrayLike | None,
    types: Iterable[int] = (SOMA,),
) -> np.ndarray:
    """Boolean mask of the ROIs that count.

    Parameters
    ----------
    roi_types
        ``roi_types`` of ``ca.h5`` or ``sync.h5`` (0 soma, 1 dendrite, 2 artefact).
    roi_keep
        ``roi_keep`` of the same file. None for files written before it
        existed: then every ROI of the wanted type counts, with a warning.
    types
        Wanted types; soma only by default.

    Raises
    ------
    ValueError
        If the two arrays differ in length.
    """
    kinds = np.asarray(roi_types).astype(np.int64).ravel()
    wanted = np.isin(kinds, list(types))
    if roi_keep is None:
        log.warning("no roi_keep in this file: duplicates and doubtful somas are counted")
        return wanted
    keep = np.asarray(roi_keep).astype(bool).ravel()
    if keep.size != kinds.size:
        raise ValueError(f"roi_keep has length {keep.size}, roi_types {kinds.size}")
    return wanted & keep
