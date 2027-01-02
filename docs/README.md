# Documentation index

Which document to read, and which ones describe the pipeline as it is now. Sorted
on 2026-12-31 from the first lines and headings of each file; a file listed as a
plan or a record was not checked line by line.

**Start with [runbook.md](runbook.md).** It gives every step from the raw data to
the reports, with commands, environments, checks and known traps.

A document listed under "Plans" or "Reviews and records" is kept as history. Do not
follow it as an instruction: many name files, pages and tools that no longer exist
(the Streamlit app under `frontend/`, removed on 2026-12-25; CaImAn; pre-commit
hooks).

When a document is added, renamed or goes out of date, change this index in the same
pull request.

## How to run things (current)

| Document | Subject |
| --- | --- |
| [runbook.md](runbook.md) | All steps, end to end |
| [qc-reports.md](qc-reports.md) | Building the nine QC pages; what each page checks; sign-off sheet. From "Findings, first full run" on it is a dated record of the runs and of what they found |
| [reports/main-findings/README.md](../reports/main-findings/README.md) | The main findings page: data, unit of analysis, record of the results. The order of the scripts and the commands are in section 7 of the runbook |
| [dlc-retraining.md](dlc-retraining.md) | Labelling frames, training DeepLabCut, promoting a run |
| [dlc-pipeline.md](dlc-pipeline.md) | The EC2 machines for DeepLabCut: GPU checks, monitoring, troubleshooting |
| [injection-sites.md](injection-sites.md) | Injection sites in the atlas: method and commands |
| [aws-setup.md](aws-setup.md) | AWS account, IAM, buckets, one-time setup. Sections 7 and 7.5 (AWS Batch, ECR) describe a setup that was not made |
| [manual-installs.md](manual-installs.md) | Tools that need an environment of their own (CASCADE, FISSA, keypoint-MoSeq) |
| [contributing.md](contributing.md) | Branches, pull requests, checks, citation rule |
| [testing-strategy.md](testing-strategy.md) | How tests are written and run; what CI does |

## Reference (current)

| Document | Subject |
| --- | --- |
| [../ARCHITECTURE.md](../ARCHITECTURE.md) | Stages, Suite2p settings, source layout, HDF5 files, S3 layout |
| [data-guide.md](data-guide.md) | Raw file formats, the metadata sheets, legacy processing. Its sizes for the upload are plan values; the measured ones are in data-provenance.md |
| [data-provenance.md](data-provenance.md) | Audit of the raw data on S3 against Dropbox (2026-11-21), and how to repeat it |
| [dlc-champion-model.md](dlc-champion-model.md) | How the DeepLabCut model in use is declared and how files record it. Sections 5, 6 and 9 describe the removed app |
| [hd-computation.md](hd-computation.md) | Head direction, perspective correction, speed, turning speed |
| [maze-route.md](maze-route.md) | Route through the maze, junctions, measures of a route |
| [calcium-transients.md](calcium-transients.md) | The calcium event detector and its stored tables |
| [soma-classifier.md](soma-classifier.md) | Soma, dendrite and artefact labels. The classifier in use is the one fitted by `scripts/fit_roi_classifier.py`; the rule-based scorer and the curation sheet described first are not in use |
| [stats-strategy.md](stats-strategy.md) | Rules for statistical tests on nested data |
| [camera-specs.md](camera-specs.md) | Camera, lenses, maze dimensions |
| [reference-papers.md](reference-papers.md) | Papers and how each is used |
| [rsc-cell-types.md](rsc-cell-types.md) | Literature on cell types of retrosplenial cortex |

## Results

| Document | Subject |
| --- | --- |
| [reports/main-findings/main-findings.html](../reports/main-findings/main-findings.html) | Main findings: results of 2026-12-28, tests over cells of 2026-12-30, cell types on every analysis and the model of each cell of 2026-12-31, all counted ROIs in four signals of 2027-01-01, strategy of exploration and activity at the junctions of 2027-01-02, all analyses of activity with one ROI per cell of 2027-01-02 |
| [reports/qc/](../reports/qc/) | The nine QC pages: eight collected 2026-12-28, and `qc-somadend.html` (soma and dendrite ROIs of one neuron) of 2027-01-01 |
| [reports/patching/](../reports/patching/) | Slice recordings and cell shape, reviews of 2026-12-25 and 26 |
| [results-penk-vs-nonpenk.md](results-penk-vs-nonpenk.md), `.html` | Earlier summary of the cell-type comparison. Its in vivo numbers come from before the stage 1 re-run of 2026-12-13 and were not computed again |
| [manuscripts/](manuscripts/) | Behaviour manuscript material of May to November 2026, from before the December re-runs |
| [figures/](figures/) | Figures of the autumn 2026 analyses, from before the December re-runs |
| `../reports/`, `../research_notes/` | Notes on Penk+ coding with literature, October 2026 |

## Plans

Proposals and designs. Several were carried out and the code has since moved on;
several were never carried out.

| Document | Subject | Status |
| --- | --- | --- |
| [../PLAN.md](../PLAN.md) | Original design of the pipeline | Carried out; its status section is out of date |
| [analysis-plan.md](analysis-plan.md) | Stage 6 activity and tuning | Carried out; names removed modules |
| [plan-penk-vs-nonpenk.md](plan-penk-vs-nonpenk.md) | Cell-type comparison plan and log | Run in autumn 2026, before the re-runs |
| [neural-hypotheses.md](neural-hypotheses.md), [hypotheses.md](hypotheses.md), [new-hypotheses.md](new-hypotheses.md) | Hypothesis lists | Open lists |
| [plan-behaviour-science.md](plan-behaviour-science.md), [plan-behaviour-science-tier2.md](plan-behaviour-science-tier2.md), [plan-tier2-analysis.md](plan-tier2-analysis.md), [plan-advanced-behaviour-analysis.md](plan-advanced-behaviour-analysis.md) | Behaviour in the dark | Run in May 2026 |
| [plan-controller-switch-behaviour.md](plan-controller-switch-behaviour.md), [plan-coverage-supplementary-methods.md](plan-coverage-supplementary-methods.md), [plan-map-engagement-neural.md](plan-map-engagement-neural.md) | Further behaviour and population analyses | Code exists; the files still say "nothing implemented" |
| [plan-moseq-syllable-analysis.md](plan-moseq-syllable-analysis.md) | Syllables in the behaviour manuscript | Written before the syllable fit in use |
| [maze-exploration-ideas.md](maze-exploration-ideas.md), [maze-memory-planning.md](maze-memory-planning.md), [population-maze-decoding.md](population-maze-decoding.md) | Maze analyses | Notes; the last two describe analyses run in October 2026 |
| [superanimal-integration-plan.md](superanimal-integration-plan.md), [superanimal-fine-tune-plan-v2.md](superanimal-fine-tune-plan-v2.md), [superanimal-fine-tune-design.md](superanimal-fine-tune-design.md), [plan-stratified-split.md](plan-stratified-split.md) | DeepLabCut fine-tuning | Carried out; dlc-retraining.md describes what is used |
| [champion-enforcement-redesign.md](champion-enforcement-redesign.md), [sync-pipeline-design.md](sync-pipeline-design.md) | Model checks; sync diagnostics | Partly carried out; the app pages they describe are gone |
| [perspective-correction-plan.md](perspective-correction-plan.md) | Perspective correction | Carried out; values replaced, see hd-computation.md |
| [patching-port-plan.md](patching-port-plan.md) | Port of the slice-recording analysis | Carried out; the code no longer follows it |
| [denoise-trial.md](denoise-trial.md) | Denoiser trial on one session | Code written; full run not made |
| [roi-classifier-plan.md](roi-classifier-plan.md), [neuropil-analysis-plan.md](neuropil-analysis-plan.md), [rastermap-plan.md](rastermap-plan.md) | ROI classifier with a labelling page; neuropil as a signal; Rastermap | Not carried out in this form |

## Reviews and records

| Document | Subject |
| --- | --- |
| [roi-classification-report.md](roi-classification-report.md), [neuropil-literature-review.md](neuropil-literature-review.md) | Background reports |
| [kpms-quality-report.md](kpms-quality-report.md), [kpms-improvement-report.md](kpms-improvement-report.md), [wandb-kpms-report.md](wandb-kpms-report.md) | The syllable fit of June 2026 (not the fit in use) |
| [hrnet-diagnosis.md](hrnet-diagnosis.md), [architecture-review-dlc-pipeline.md](architecture-review-dlc-pipeline.md), [superanimal-integration-notes-datascientist.md](superanimal-integration-notes-datascientist.md), [superanimal-integration-notes-leaddev.md](superanimal-integration-notes-leaddev.md), [superanimal-plan-review-ds.md](superanimal-plan-review-ds.md) | DeepLabCut reviews of April 2026 |
| [devops-review.md](devops-review.md), [observability-improvements.md](observability-improvements.md), [qa-review-2026-05-02.md](qa-review-2026-05-02.md) | Reviews of scripts and code, April and May 2026 |
| [movement-0.17-migration.md](movement-0.17-migration.md) | Upgrade of the `movement` library |
| [old-vs-new-comparison.md](old-vs-new-comparison.md), [research-landscape.md](research-landscape.md), [navigraph-evaluation.md](navigraph-evaluation.md) | Comparisons with the legacy pipeline and with other tools, March and April 2026 |
| [requirements-status.md](requirements-status.md) | Requirements checklist of March 2026; out of date |
| [frontend-design.md](frontend-design.md) | Design of the removed Streamlit app |
| `../scripts/RELAUNCH_DLC.md` | Instructions of March 2026 for a DeepLabCut run; do not follow |

## Other

| Document | Subject |
| --- | --- |
| [architecture-slides.md](architecture-slides.md), `architecture-presentation.pptx` | Slides; mostly the state of May 2026 |
| [aws-credit-proposal.md](aws-credit-proposal.md), `.txt` | Application for AWS credits |
| `data-provenance/` | Tables behind data-provenance.md |
| [../papers/recent-papers.md](../papers/recent-papers.md) | Papers of 2024 to 2026 that bear on the project, by question |
| `../papers/reviews/` | Summaries of single papers. The PDFs are not in git; local copies are in `data/papers/` |

The daily literature scans (`papers/biorxiv-scans/`) were replaced by `recent-papers.md`.

Older documents name files under `old-pipeline/` and `old-penk-patching/`. Those were copies
of the repositories `hm2p-analysis` and `penk-patching` and were removed in January 2027; the
paths are the same in the originals (`/Users/tristan/Neuro/hm2p-analysis`,
`/Users/tristan/Neuro/penk-patching`).
