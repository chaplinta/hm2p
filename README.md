# hm2p — Head-Direction & Two-Photon Analysis Pipeline

Cloud-based analysis pipeline for freely-moving mouse experiments combining
**two-photon calcium imaging** with **overhead behavioural video tracking**.

---

## What This Is

Mice explore a q-rose maze while we record:

- **2P calcium imaging** (~9.6 Hz, GCaMP) of **retrosplenial cortex (RSP)** and nearby cortex — a region with prominent head-direction cells
- **Overhead video** (~100 fps) of the mouse, synchronised to imaging via DAQ
- **Periodic light stimulus** — 1 min on / 1 min off visual landmark manipulation throughout each session

Two genetically-defined, non-overlapping RSP populations are compared:

| Population | Labelling strategy | `celltype` |
| --- | --- | --- |
| **Penk+ RSP neurons** | Penk-Cre mouse + ADD3 virus (Cre-ON: only Penk+ cells express GCaMP7f) | `"penk"` |
| **CamKII+ non-Penk RSP neurons** | Penk-Cre mouse + virus 344 (Cre-OFF intersectional: Cre blocks expression in Penk+ cells, leaving only non-Penk CamKII+ cells labelled) | `"nonpenk"` |

The overhead room lights cycle **1 min on / 1 min off**. Light off = **total darkness** —
all visual landmarks are removed. This tests whether RSP HD cells use visual vs
path-integration cues to maintain their directional tuning.

The primary scientific goals are:

1. Characterise **HD tuning** in Penk+ vs CamKII+ RSP neurons
2. Determine whether each population anchors HD to **visual or idiothetic cues**
3. Decode HD at population level and compare coding strategies between cell types

From these raw recordings, this pipeline extracts:

| Output | Where used |
| --- | --- |
| Head direction (HD) | Head-direction cell characterisation |
| Position (x, y mm) | Place cell mapping |
| Speed, AHV | Movement-state gating |
| Per-ROI dF/F0 | Calcium signal quality control |
| Calibrated spike rates (CASCADE) | Neural-behavioural correlation |
| Synchronised neural + behav dataset | All downstream analyses |

This is a **ground-up rewrite** of the legacy `hm2p-analysis` pipeline.
The new pipeline is cloud-first, fully unit-tested, and uses pluggable
backends for both calcium extraction and pose tracking.

---

## Repository Map

```text
hm2p-v2/
├── README.md          ← you are here
├── CLAUDE.md          ← rules for AI agents and for the code (auto-loaded by Claude Code)
├── ARCHITECTURE.md    ← stages, source layout, HDF5 files, S3 layout
├── PLAN.md            ← original design of the pipeline (its status section is out of date)
├── docs/
│   ├── runbook.md     ← how every step is run, from raw data to the reports — start here
│   ├── README.md      ← index of the documents: which are current, which are history
│   ├── qc-reports.md  ← the QC pages: building them, what they check, record of the runs
│   └── …              ← methods, reference, plans, reviews (see docs/README.md)
├── reports/           ← the report pages (HTML); reports/README.md lists them
│   ├── main-findings/ ← the main findings page and its README
│   ├── qc/            ← the nine QC pages
│   └── patching/      ← slice recordings and cell shape
├── src/hm2p/          ← library code of every stage, the QC measures, anatomy, patching
├── scripts/           ← one script per stage, EC2 launchers, report builders, analyses
│   └── main_findings/ ← analysis scripts and build of the main findings page
├── tests/             ← unit tests (≥ 90% coverage of src/hm2p required)
├── metadata/          ← animals.csv, experiments.csv, sign-off sheet, injection sites
├── sourcedata/        ← Suite2p settings and ROI classifier, DeepLabCut labels, lens calibration
├── config/            ← pipeline parameters (pipeline.yaml)
├── workflow/          ← Snakemake rules; used only by the CI dry-run
├── docker/            ← kpms.Dockerfile is used; the others are not
├── papers/            ← summaries of papers, and recent papers relevant to the project
├── results/, data/    ← local working folders and copies of S3 data (not in git)
```

---

## Pipeline at a Glance

```text
Raw Data (Dropbox → S3)
  │
  ▼ Stage 0 — Ingest & Validate
  │  Check files, upload to S3, parse TDMS DAQ → timestamps.h5
  │
  ├──────────────────────────────────┐
  ▼                                  ▼
Stage 1 — 2P Extraction          Stage 2a — DLC Training (GPU, 24h max)
  Suite2p (default) or CaImAn      Fine-tune SuperAnimal on labelled frames
  ROI detection, F traces           → derivatives/dlc_training/models/
  → derivatives/ca_extraction/      │
                                     ▼
                                   Stage 2b — DLC Inference
                                     DeepLabCut (default) / SLEAP / LightningPose
                                     Keypoint tracking (8 body parts)
                                     → derivatives/pose/
  │                                  │
  ▼ Stage 4 — Calcium Processing   Stage 3 — Kinematics
  │  Neuropil subtraction             movement library
  │  dF/F0, CASCADE spike inference   HD, position, speed, AHV
  │  → derivatives/calcium/ca.h5     → derivatives/movement/kinematics.h5
  │                                  │
  └──────────────┬───────────────────┘
                 ▼
            Stage 5 — Synchronisation
              Resample behaviour → imaging frame times
              → derivatives/sync/sync.h5
                 │
                 ▼
            Stage 6 — Analysis
              Activity and tuning per ROI, with significance tests
              → derivatives/analysis/analysis.h5
                 │
                 ▼
            Reports
              QC pages (reports/qc/) · main findings page (reports/main-findings/)
```

Stage 3b (keypoint-MoSeq syllables) runs beside Stage 3 and feeds Stage 5. The
commands, the machines and the checks of every step are in
[docs/runbook.md](docs/runbook.md).

Suite2p and DeepLabCut are the extractor and the tracker in use. Each stage reads
the files of the one before it, so another tool could replace one of them, but none
is set up: `experiments.csv` has no `extractor` or `tracker` column.

---

## Key Design Decisions

| Decision | Choice | Why |
| --- | --- | --- |
| Calcium extraction | **Suite2p** 1.1 with the settings of the legacy pipeline | Comparable with the legacy ROIs ([ARCHITECTURE.md](ARCHITECTURE.md)) |
| Spike inference | **CASCADE** (Rupprecht et al. 2021) | Expected spikes per frame; pre-trained GCaMP models |
| Neuropil subtraction | **FISSA** for every session | Decision of 2026-12-18 ([docs/qc-reports.md](docs/qc-reports.md)); needs an environment of its own |
| Pose tracking | **DeepLabCut** 3, fine-tuned from SuperAnimal TopViewMouse | [docs/dlc-retraining.md](docs/dlc-retraining.md) |
| Kinematics API | **movement** (SWC/UCL) | Unified xarray output; all trackers supported |
| Behavioural syllables | **keypoint-MoSeq** | Zero-label; runs in a Docker image of its own |
| Data standard | **NeuroBlueprint** folder names | BIDS-inspired |
| Intermediate format | **HDF5** | Fast random access; laid out so that pynapple can load it |
| Running the stages | one script per stage, on short-lived EC2 machines or locally | [docs/runbook.md](docs/runbook.md) |

The pipeline code does not import roiextractors, pynapple or Snakemake for its runs:
the first two were design choices for a common reading layer and for analysis by a
user, and the Snakemake rules under `workflow/` are used only by a CI dry-run.

---

## Data Organisation

We follow the **NeuroBlueprint** data standard:

```text
hm2p/
├── rawdata/
│   └── sub-{animal_id}/
│       └── ses-{YYYYMMDD}T{HHMMSS}/     ← full timestamp (multiple sessions/day)
│           ├── funcimg/                  ← 2P TIFF stacks + .meta.txt
│           └── behav/                    ← .mp4 video + meta/ folder
│
├── sourcedata/
│   ├── trackers/                         ← DLC model weights + labeled frames
│   ├── calibration/                      ← camera .npz lens calibrations
│   └── metadata/                         ← animals.csv, experiments.csv
│
└── derivatives/
    ├── ca_extraction/                    ← Suite2p / CaImAn native outputs
    ├── pose/                             ← DLC / SLEAP / LP outputs
    ├── movement/                         ← kinematics.h5 (HD, position, speed, AHV)
    ├── calcium/                          ← ca.h5 (dF/F0, spike rates)
    └── sync/                             ← sync.h5 (neural + behav aligned)
```

Data lives on **AWS S3** (`s3://hm2p-rawdata/`, `s3://hm2p-derivatives/`). The raw
data were uploaded with `scripts/upload_to_s3.py` and checked against the source
([docs/data-provenance.md](docs/data-provenance.md)).

The keys in the derivatives bucket are not exactly those above: there is no
`derivatives/` level, `timestamps.h5` is under `movement/`, `kinematics.h5` and the
syllables are under `kinematics/`, and `analysis/` holds the Stage 6 files. The table
in section 1 of [docs/runbook.md](docs/runbook.md) gives the key of every output.

---

## Compute Requirements

Where each stage is run today:

| Stage | Machine | Time for 26 sessions (run of December 2026) |
| --- | --- | --- |
| 0 — DAQ parse | Mac or devcontainer | not recorded |
| 1 — Suite2p | one EC2 c5.2xlarge (no GPU) | 1 h 36 min |
| 2a — DLC training | one EC2 g5.2xlarge | 96 min |
| 2b — DLC inference | three EC2 g5.xlarge | at most 6 h each |
| 3 — Kinematics | one EC2 c5.4xlarge, or locally | not recorded |
| 3b — Syllables | one EC2 c5.4xlarge | about 10 h |
| 4 — FISSA traces, then CASCADE | EC2 c5.2xlarge, then c5.4xlarge | 6 h, then 27 min |
| 5, 6 — Sync, analysis | one EC2 c5.4xlarge, or locally | about 1 min per session for Stage 6 |
| Reports | Mac | about 2.5 h for the annotated tracking videos |

The machines are started by launcher scripts, run on demand and terminate
themselves. `config/compute.yaml` and the Snakemake profiles are not read by any run.
The times of Stage 3b and of the videos come from the times of the output files, not
from a log.

---

## Neuroscientist's Guide

### What you need to run a session

1. Raw session folder on Dropbox with:
   - `*_XYT.tif` (2P TIFF stack, from SciScan → raw2tif)
   - `*.meta.txt` (experiment metadata)
   - `*-di.tdms` (DAQ timing pulses)
   - `*.mp4` (overhead behavioural video)
   - `meta/meta.txt` (video crop/scale/ROI)

2. Session registered in `metadata/experiments.csv`: `exp_id` (e.g.
   `20220804_13_52_02_1117646`, which ends in the animal id), `lens`, `orientation`,
   `bad_2p_frames`, `bad_behav_times`, `primary_exp`, `exclude`.

3. Animal registered in `metadata/animals.csv`

See [docs/data-guide.md](docs/data-guide.md) for a full description of all
raw file formats, field meanings, and the mapping to NeuroBlueprint paths.

### Outputs you get per session

After running all stages you have:

| File | Contents |
| --- | --- |
| `timestamps.h5` | Precise camera + imaging frame times from DAQ |
| `kinematics.h5` | HD, position (mm), speed (cm/s), AHV (deg/s), movement state |
| `syllables.npz` | Movement syllable of every video frame (keypoint-MoSeq) |
| `ca.h5` | dF/F0, calcium events, CASCADE expected spikes per frame, ROI labels |
| `sync.h5` | All of the above aligned to imaging frames — the analysis-ready file |
| `analysis.h5` | Tuning and significance tests per ROI |

The datasets of each file are listed in [ARCHITECTURE.md](ARCHITECTURE.md).

The `sync.h5` file loads directly into **pynapple** for analysis:

```python
import pynapple as nap, h5py

with h5py.File("sync.h5") as f:
    t      = f["frame_times"][:]
    spikes = nap.TsdFrame(t=t, d=f["spikes"][:].T)   # ROIs × time → TsdFrame
    hd     = nap.Tsd(t=t, d=f["hd_deg"][:])
    speed  = nap.Tsd(t=t, d=f["speed_cm_s"][:])

# Time-aware restriction to active periods only:
active_ep     = nap.IntervalSet(...)
spikes_active = spikes.restrict(active_ep)
```

### Running the pipeline

[docs/runbook.md](docs/runbook.md) gives every step with its command, from the raw
data to the QC pages and the main findings page. [docs/aws-setup.md](docs/aws-setup.md)
covers the one-time AWS setup (account, IAM role, buckets).

---

## For Developers / AI Agents

- See [docs/runbook.md](docs/runbook.md) for how every step is run, checked and
  rebuilt, and [docs/README.md](docs/README.md) for which document is current.
- See [CLAUDE.md](CLAUDE.md) for coding standards, version pins, unit testing
  requirements (≥ 90% coverage), rules for reading/writing data, and the rule that
  documents are updated with the code.
- See [ARCHITECTURE.md](ARCHITECTURE.md) for source layout, HDF5 schemas, and
  interface contracts between modules.
- [PLAN.md](PLAN.md) is the original design of the pipeline. Its status section is
  out of date.

### Quick rules

- **Never modify** `/Users/tristan/Neuro/hm2p-analysis/` (legacy code) or Dropbox data
- All new code goes in `src/hm2p/`; all tests in `tests/`
- Tests use **synthetic data only** — never read real data files in tests
- Use `hypothesis` for numerical functions, `pandera` for schema validation
- CI runs ruff, mypy, bandit, vulture, a secret scan and the tests on every pull request (see `docs/contributing.md`)
- A change to how a step is run or checked is written into `docs/runbook.md` in the same pull request

### Claude Code scientific skills

18 curated skills from [K-Dense-AI/claude-scientific-skills](https://github.com/K-Dense-AI/claude-scientific-skills)
are available for Claude Code agents working on this project. Skills provide domain-specific
knowledge for matplotlib, seaborn, plotly, scikit-learn, statsmodels, pymc, and more.

See the **Claude Code Scientific Skills** section in [CLAUDE.md](CLAUDE.md) for setup
instructions (local macOS and devcontainer).

---

## Status

State on 2026-12-31. All 26 sessions have been through every stage; the table says
which run made the files that are stored now. The dated record of each run is in
[docs/qc-reports.md](docs/qc-reports.md), and section 2 of
[docs/runbook.md](docs/runbook.md) is kept current.

| Component | State |
| --- | --- |
| Raw data on S3 | 504 files, 99.5 GB; audit of 2026-11-21 |
| Stage 0 — DAQ times | 26/26, March 2026 |
| Stage 1 — Suite2p and ROI labels | 26/26, run of 2026-12-18 with the scan-line correction; classifier refitted the same day |
| Stage 2 — DeepLabCut | model `dlc-20261227-hrnetw32-snap180`, promoted 2026-12-27 |
| Stage 3 — Kinematics | 26/26, 2026-12-27 |
| Stage 3b — Syllables | one fit over 26 sessions, 2026-12-27/28 |
| Stage 4 — FISSA traces and CASCADE spikes | 26/26, 2026-12-26/27 |
| Stage 5 — Sync | 26/26, 2026-12-28 (25 `OK`, one `OK_WITH_WARNINGS`) |
| Stage 6 — Analysis | 26/26, 2026-12-27 |
| QC pages (`reports/qc/`, nine HTML pages) | collected and built 2026-12-28 |
| Main findings page ([reports/main-findings/](reports/main-findings/README.md)) | results of 2026-12-28, tests over cells added 2026-12-30 |
| Sign-off sheet (`metadata/qc_signoff.csv`) | every row `not_checked` |
| Slice recordings and cell shape (`reports/patching/`) | reviews of 2026-12-25 and 26 |
| Unit tests | about 5,250 test functions; CI requires 90 % coverage of `src/hm2p` |
| Not done | NWB export; AWS Batch and the Snakemake workflow as a way to run the stages |

---

## References

- **CASCADE**: Rupprecht et al. (2021) *Nature Neuroscience* — calibrated spike inference ([manual install](docs/manual-installs.md))
- **FISSA**: Keemink et al. (2018) *Scientific Reports* — neuropil subtraction ([manual install](docs/manual-installs.md))
- **keypoint-MoSeq**: Weinreb et al. (2024) *Nature Methods* — gold standard zero-label AR-HMM behaviour segmentation ([manual install](docs/manual-installs.md))
- **VAME**: Luxem et al. (2022) *Nature Communications* — zero-label VAE syllables ([manual install](docs/manual-installs.md))
- **CEBRA**: Schneider et al. (2023) *Nature* — joint neural-behavioural embeddings ([manual install](docs/manual-installs.md))
- **NEMOS**: Flatiron Institute — GLM encoding models for neural data
- **pynapple**: Viejo et al. — unified timeseries interface for systems neuroscience
- **movement**: Neuroinformatics.dev (SWC/UCL) — unified kinematics from pose tracking
- **roiextractors**: CatalystNeuro — unified API for calcium imaging extractors
- **NeuroBlueprint**: neuroblueprint.neuroinformatics.dev
- **DataShuttle**: datashuttle.neuroinformatics.dev
