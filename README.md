# hm2p: two-photon imaging of retrosplenial cortex in freely moving mice

Code, reports and documentation of an experiment in which mice explore a maze while
calcium activity is recorded in retrosplenial cortex (RSP) with a head-mounted two-photon
microscope. Overhead video gives position and head direction. The room lights go on and
off every minute; with the lights off the room is completely dark.

Two populations of RSP neurons that do not overlap are compared:

| Population | Labelling | `celltype` |
| --- | --- | --- |
| **Penk+** | Penk-Cre mouse with virus ADD3: GCaMP only where Cre is expressed | `penk` |
| **Penk⁻CamKII+** | Penk-Cre mouse with virus 344: Cre blocks expression, which leaves CamKII+ cells without Penk | `nonpenk` |

Questions:

1. How are the two populations tuned to head direction, position and movement?
2. Does head-direction tuning follow visual landmarks or self-motion when the lights go off?
3. Do the two populations differ in either?

The data are 26 recordings: two-photon imaging of one plane at about 9.6 Hz, with somata
and dendrites in the same plane, and video at about 100 frames per second, both timed by
the same acquisition board.

## Where to look

| You want | Go to |
| --- | --- |
| The results | [reports/main-findings/main-findings.html](reports/main-findings/main-findings.html) (download and open in a browser; [README](reports/main-findings/README.md)) |
| Data quality, recording by recording | the nine pages in [reports/qc/](reports/qc/) ([what they check](docs/qc-reports.md)) |
| Slice recordings and cell shape | [reports/patching/](reports/patching/) |
| How to run or repeat a step | [docs/runbook.md](docs/runbook.md) |
| Which document covers what | [docs/README.md](docs/README.md) |
| Hypotheses and their status | [docs/hypotheses.md](docs/hypotheses.md) |
| Raw file formats and the metadata sheets | [docs/data-guide.md](docs/data-guide.md) |
| File formats between stages, source layout, S3 layout | [docs/architecture.md](docs/architecture.md) |
| Statistical rules | [docs/stats-strategy.md](docs/stats-strategy.md) |

## Folders

```text
docs/             documents; docs/README.md is the index
reports/          report pages (HTML): main-findings/, qc/, patching/
src/hm2p/         library code: the stages, the measures on the QC pages, anatomy, patching
scripts/
  pipeline/       one script per stage
  aws/            EC2 launchers, AWS setup
  labelling/      tools for the DeepLabCut labels
  reports/        build of the QC pages
  main_findings/  analysis scripts and build of the main findings page
  anatomy/        injection sites, Penk expression in the Allen atlas data
  patching/       slice recordings and cell shape
tests/            unit tests
metadata/         sheets filled in by hand: imaging/, patching/
sourcedata/       Suite2p settings, ROI classifier, DeepLabCut labels, lens calibration,
                  injection sites in the atlas, video crop and scale files
config/           pipeline parameters
papers/           summaries of papers, and recent papers that bear on the project
data/, results/   local working folders and copies of S3 data (not in git)
```

## The pipeline

| Stage | What it does | Tool | Output |
| --- | --- | --- | --- |
| 0 | Times of camera and imaging frames and of the lights, from the acquisition file | nptdms | `timestamps.h5` |
| 1 | Registration, ROI detection, labels soma / dendrite / artefact | Suite2p 1.1, XGBoost | `suite2p/plane0/` |
| 2 | Eight points on the mouse in every video frame | DeepLabCut 3, fine-tuned from SuperAnimal TopViewMouse | pose files |
| 3 | Head direction, position, speed, turning speed, movement state | movement | `kinematics.h5` |
| 3b | Movement syllables | keypoint-MoSeq | `syllables.npz` |
| 4 | Neuropil subtraction, dF/F0, calcium events, expected spikes per frame | FISSA, CASCADE | `ca.h5` |
| 5 | Behaviour resampled to the imaging frames | | `sync.h5` |
| 6 | Activity and tuning of every ROI, with tests by shifts in time | | `analysis.h5` |

The stages run one after the other on short-lived AWS machines or locally; the data lie in
AWS S3 (`hm2p-rawdata`, `hm2p-derivatives`). The reports are built on a Mac from local
copies. [docs/runbook.md](docs/runbook.md) has the command, the machine, the inputs and
outputs and the checks of every step; its section 2 says which run made the files that
are stored now, and section 10 lists what is still open.

A recording enters the pipeline through a row in `metadata/imaging/experiments.csv` and a row for
the mouse in `metadata/imaging/animals.csv`.

## Working on the code

- [CLAUDE.md](CLAUDE.md) has the rules of the project, [docs/contributing.md](docs/contributing.md)
  the way changes are made: a branch and a pull request for each, never a push to `main`.
- Tests use synthetic data only. CI runs them with a limit of 90 % coverage of `src/hm2p`,
  and ruff, mypy, bandit, vulture and a secret scan.
- A change to how a step is run is written into the runbook in the same pull request.
- The source data on Dropbox and the legacy repository `hm2p-analysis` are never changed.

## Tools

- **Suite2p**: Pachitariu et al. 2017. "Suite2p: beyond 10,000 neurons with standard
  two-photon microscopy." bioRxiv. doi:10.1101/061507
- **FISSA**: Keemink et al. 2018. "FISSA: A neuropil decontamination toolbox for calcium
  imaging signals." Scientific Reports 8:3493. doi:10.1038/s41598-018-21640-2
- **CASCADE**: Rupprecht et al. 2021. "A database and deep learning toolbox for
  noise-optimized, generalized spike inference from calcium imaging." Nature Neuroscience
  24:1324-1337. doi:10.1038/s41593-021-00895-5
- **DeepLabCut, SuperAnimal TopViewMouse**: Ye et al. 2024. "SuperAnimal pretrained pose
  estimation models for behavioral analysis." Nature Communications 15:5165.
  doi:10.1038/s41467-024-48792-2. https://github.com/DeepLabCut/DeepLabCut
- **keypoint-MoSeq**: Weinreb et al. 2024. "Keypoint-MoSeq: parsing behavior by linking
  point tracking to pose dynamics." Nature Methods 21:1329-1339.
  doi:10.1038/s41592-024-02318-2
- **movement**: https://movement.neuroinformatics.dev
