# ROI classifier: soma, dendrite, artefact

Every ROI that Suite2p finds gets one of three labels at the end of stage 1. This file
says how the label is made, which rules the labelling follows and how the model is
fitted. The dated record of the reviews and refits is in
[qc-reports.md](qc-reports.md), sections of 14, 16 and 18 December 2026; the commands are
in section 5.3 of [runbook.md](runbook.md).

## Labels

| Label | Code in `roi_class.npy` | Code in `roi_types` of `ca.h5` |
| --- | --- | --- |
| artefact | 0 | 2 |
| soma | 1 | 0 |
| dendrite | 2 | 1 |

The two codes differ; `hm2p.calcium` recodes them. `roi_class_prob.npy` holds the three
probabilities. `iscell.npy` is overwritten so that the Suite2p GUI shows the somata as
cells; what Suite2p wrote is kept in `iscell_suite2p.npy`.

Which ROIs count as cells in the analysis is a separate rule (`roi_keep`,
`hm2p.extraction.roi_flags`, `hm2p.analysis.cells`): somata and dendrites count, except
second outlines or pieces of a soma and somata with a probability below 0.8. Cells
without transients count. The main findings take one ROI per cell
([reports/main-findings/README.md](../reports/main-findings/README.md)).

## Rules for a label

- The label says what the ROI looks like and how it behaves, not whether the cell is
  active: a quiet soma is a soma.
- A round bright spot with clear transients is a dendrite. A dendrite that crosses the
  single imaging plane looks like this.
- Dim patches, the rim of a bright cell, sprawling outlines and traces of noise are
  artefacts.
- A corrected label goes into a training table. It is never kept as a list of ROI
  numbers, because another Suite2p run gives other ROIs.

## Model

`hm2p.extraction.roi_classify` applies an XGBoost model to 26 features per ROI, from the
mask (`ypix`, `xpix`, `lam`, `med`) and the traces
(`hm2p.extraction.soma_features.FEATURE_COLUMNS`). All shape features are computed from
the mask, not read from `stat.npy`, because Suite2p 0.12 and 1.1 define several of them
differently. Frames marked in `hm2p_frame_mask.npy` are left out of the trace features.

`scripts/pipeline/fit_roi_classifier.py` fits the model from three tables in
`sourcedata/trackers/suite2p/`, 12,670 ROIs in all (1,133 soma, 1,289 dendrite, 10,248
artefact):

| Table | ROIs | Labels |
| --- | --- | --- |
| `roi_classifier_training.csv` | 3,762 of the legacy Suite2p runs | legacy curation |
| `roi_classifier_training_reviewed.csv` | 4,347 of the run of 2026-12-13 | every ROI looked at, 2026-12-16 |
| `roi_classifier_training_reviewed_2026-12-18.csv` | 4,561 of the run of 2026-12-18 | taken over where the ROI is the same structure, the others looked at |

Every row is used, missing values are replaced by the column medians, the three classes
have equal total weight, and the seed is fixed. The hyperparameters are those of a search
of June 2026 and are written in `hm2p.extraction.roi_classifier_fit`.

## Accuracy

With each mouse left out of every table in turn and scored on its ROIs in the run of
2026-12-18, F1 is 0.89 for somata, 0.74 for dendrites and 0.95 for artefacts. The
reference is the reviewed labels, set by one reader who could see the label of the
classifier.

Acceptance criteria, used on the ROI page (`reports/qc/qc-rois.html`): macro F1 of at
least 0.85, no class below 0.7, and fewer than 5 % of artefacts labelled soma.

## References

* Chen T, Guestrin C. 2016. "XGBoost: A Scalable Tree Boosting System." KDD 2016.
  [doi:10.1145/2939672.2939785](https://doi.org/10.1145/2939672.2939785).
  https://github.com/dmlc/xgboost
* Pachitariu M et al. 2017. "Suite2p: beyond 10,000 neurons with standard two-photon
  microscopy." bioRxiv. [doi:10.1101/061507](https://doi.org/10.1101/061507).
  https://github.com/MouseLand/suite2p
