# Documentation index

**Start with [runbook.md](runbook.md).** It gives every step from the raw data to the
reports, with commands, environments, checks and known traps, and lists in section 10
what is still open.

Every document here describes the project as it is. There are no plan, notes or review
files; those of 2026 were removed in January 2027 and are in the git history (tag
`pre-step-cleanup-documents`). When a document is added, renamed or goes out of date,
change this index in the same pull request.

## How to run things

| Document | Subject |
| --- | --- |
| [runbook.md](runbook.md) | All steps, end to end; state of the stored data; open points |
| [qc-reports.md](qc-reports.md) | Building the nine QC pages; what each page checks; sign-off sheet. From "Findings, first full run" on it is a dated record of the runs and of what they found |
| [../reports/main-findings/README.md](../reports/main-findings/README.md) | The main findings page: data, unit of analysis, record of the results |
| [dlc-retraining.md](dlc-retraining.md) | DeepLabCut: labelling frames, training, promoting a run, how files record the model |
| [injection-sites.md](injection-sites.md) | Injection sites in the atlas: method and commands |
| [aws-setup.md](aws-setup.md) | AWS account, IAM, buckets, one-time setup |
| [manual-installs.md](manual-installs.md) | Tools that need an environment of their own (CASCADE, FISSA, keypoint-MoSeq) |
| [contributing.md](contributing.md) | Branches, pull requests, checks, citation rule |
| [testing-strategy.md](testing-strategy.md) | How tests are written and run; what CI does |

## Reference

| Document | Subject |
| --- | --- |
| [architecture.md](architecture.md) | Stages, Suite2p settings, source layout, HDF5 files, S3 layout |
| [data-guide.md](data-guide.md) | Raw file formats, the metadata sheets, legacy processing |
| [data-provenance.md](data-provenance.md) | Audit of the raw data on S3 against Dropbox (2026-11-21), and how to repeat it; tables in `data-provenance/` |
| [hd-computation.md](hd-computation.md) | Head direction, perspective correction, speed, turning speed |
| [maze-route.md](maze-route.md) | Route through the maze, junctions, measures of a route |
| [calcium-transients.md](calcium-transients.md) | The calcium event detector and its stored tables |
| [soma-classifier.md](soma-classifier.md) | Soma, dendrite and artefact labels: rules, model, accuracy |
| [sync.md](sync.md) | Synchronisation: diagnostics, status codes, report |
| [stats-strategy.md](stats-strategy.md) | Rules for statistical tests on nested data, and controls |
| [camera-specs.md](camera-specs.md) | Camera, lenses, maze dimensions |
| [denoise-trial.md](denoise-trial.md) | Denoiser trial on one session; the full run was not made |

## Science

| Document | Subject |
| --- | --- |
| [hypotheses.md](hypotheses.md) | Every hypothesis with its status and where it was tested |
| [penk-allen-atlas.md](penk-allen-atlas.md) | Penk in layer 2/3 of RSP in the Allen cell type atlases |
| [rsc-cell-types.md](rsc-cell-types.md) | Literature on cell types of retrosplenial cortex |
| [reference-papers.md](reference-papers.md) | Papers whose methods or results are used, and where |
| [../papers/recent-papers.md](../papers/recent-papers.md) | Papers of 2024 to 2026 that bear on the project, by question |
| [../papers/reviews/](../papers/reviews/) | Summaries of single papers and two literature reviews. The PDFs are not in git; local copies are in `data/papers/` |

## Results

| Page | Subject |
| --- | --- |
| [../reports/main-findings/main-findings.html](../reports/main-findings/main-findings.html) | Main findings |
| [../reports/qc/](../reports/qc/) | The nine QC pages |
| [../reports/patching/](../reports/patching/) | Slice recordings and cell shape |

Older records name files under `old-pipeline/` and `old-penk-patching/`. Those were copies
of the repositories `hm2p-analysis` and `penk-patching` and were removed in January 2027;
the paths are the same in the originals (`/Users/tristan/Neuro/hm2p-analysis`,
`/Users/tristan/Neuro/penk-patching`).
