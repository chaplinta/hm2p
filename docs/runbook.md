# Runbook: from raw data to the reports

How the pipeline is run today, from the raw recordings to the two final products:

- the data-quality pages, `reports/qc/qc-*.html` (nine pages);
- the main findings page, `reports/main-findings/main-findings.html`.

For each step this document gives the command, where it runs, what it reads and
writes, the checks that follow it, and what is easy to get wrong. Methods and
results are described in other documents; [README.md](README.md) in this folder
lists them and says which are current.

Checked against the code on 2026-12-31. The commands were read from the argument
parsers of the scripts and from the logs of the runs of December 2026. None was
run for this document. Where a command or a fact could not be confirmed it says so,
and section 10 collects those points.

**Keep this document current.** A change to a step, a command-line option, a path,
an environment or a check is made here in the same pull request as the code (rule
in `CLAUDE.md`).

---

## 1. Map

```text
Dropbox (source, read-only) ── upload_to_s3.py ──► s3://hm2p-rawdata/rawdata/

  TDMS                    TIFF                        cropped overhead video
   │                       │                                  │
   ▼                       ▼                                  ▼
Stage 0                 Stage 1                            Stage 2
timestamps.h5           Suite2p + ROI labels               DeepLabCut: label, train,
(movement/)             (ca_extraction/)                   run, promote (pose/)
   │                       │                                  │
   │                       ▼                                  ▼
   │                    Stage 4                            Stage 3  kinematics.h5
   │                    FISSA, dF/F, events,               Stage 3b syllables.npz
   │                    then CASCADE (calcium/ca.h5)       (kinematics/)
   │                       │                                  │
   └───────────────────────┴───────────────┬──────────────────┘
                                           ▼
                                  Stage 5  sync.h5      (sync/)
                                           ▼
                                  Stage 6  analysis.h5  (analysis/)
                                           ▼
                 QC pages (reports/qc/)          Main findings (reports/main-findings/)
```

Every stage is a script under `scripts/`. A stage runs either on a short-lived EC2
machine started by a launcher script, or directly on a machine that has AWS
credentials. Stage outputs live in `s3://hm2p-derivatives/`; the reports are built on
the Mac from local copies.

| Step | Entry point | Runs on | Output (`s3://hm2p-derivatives/`) | Needs |
| --- | --- | --- | --- | --- |
| Raw upload | `upload_to_s3.py` | Mac | `s3://hm2p-rawdata/rawdata/{sub}/{ses}/` | Dropbox source |
| 0 DAQ | `run_stage0_daq.py` | Mac or container | `movement/{sub}/{ses}/timestamps.h5` | raw TDMS |
| 1 Suite2p | `launch_suite2p_ec2.py --align-scan-lines` | EC2 c5.2xlarge | `ca_extraction/{sub}/{ses}/suite2p/plane0/` | raw TIFF, stage 0 |
| ROI classifier | `fit_roi_classifier.py` | Mac | model files in git (`sourcedata/trackers/suite2p/`) | training tables in git |
| 2 labels | `interactive_label.py`, `upload_dlc_labels.py` | Mac | `dlc-retrain/labeled-data/` | raw video |
| 2a training | `launch_dlc_finetune_ec2.py --train-only` | EC2 g5.2xlarge | `dlc-retrain/runs/<run-id>/models/` | labels |
| 2b inference | `launch_dlc_finetune_ec2.py --infer-only` | EC2 g5 | `dlc-retrain/runs/<run-id>/pose/` | 2a |
| 2 promotion | `promote_finetuned_pose.py` | Mac | `pose/{sub}/{ses}/`, `dlc-champion.json` | 2b |
| 3 kinematics | `launch_downstream_cpu.py --stages 3` | EC2 c5.4xlarge | `kinematics/{sub}/{ses}/kinematics.h5` | promotion, stage 0 |
| 3b syllables | `launch_kpms_ec2.py` | EC2 c5.4xlarge | `kinematics/{sub}/{ses}/syllables.npz` | promotion |
| 4 traces | `launch_stage4_fissa_ec2.py --sessions …` | EC2 c5.2xlarge | `calcium/{sub}/{ses}/ca.h5` | stages 0 and 1 |
| 4 spikes | `launch_cascade_ec2.py` | EC2 c5.4xlarge | `spikes` added to `ca.h5` | stage 4 traces |
| 5 sync | `launch_downstream_cpu.py --stages 5` | EC2 or local | `sync/{sub}/{ses}/sync.h5` | 3, 3b, 4 with spikes |
| 6 analysis | `launch_downstream_cpu.py --stages 6` | EC2 or local | `analysis/{sub}/{ses}/analysis.h5` | 5 |
| QC pages | `make_qc_reports.py`, `render_tracking_qc_videos.py`, `build_qc_reports_html.py` | Mac | `reports/qc/` in git | all stages |
| Main findings | `scripts/main_findings/` | Mac | `reports/main-findings/` in git | 3, 3b, 4, 6 |

`{sub}` is `sub-<animal_id>` and `{ses}` is `ses-<YYYYMMDD>T<HHMMSS>`. A session id
`20220804_13_52_02_1117646` is `sub-1117646/ses-20220804T135202`. The bucket has no
`derivatives/` level, and `timestamps.h5` is under `movement/` while `kinematics.h5`
is under `kinematics/`.

## 2. State of the stored data (2026-12-31)

| Data | Made by | Record |
| --- | --- | --- |
| Raw data on S3 | upload of March 2026; audit of 2026-11-21 (504 files, 99.48 GB of session data) | [data-provenance.md](data-provenance.md) |
| `timestamps.h5` | stage 0, March 2026 | section 10, point 7 |
| `ca_extraction/` | stage 1 of 2026-12-18, commit `5b8487f`, Suite2p 1.1.0, with `--align-scan-lines`; labels and flags replaced after the classifier refit of the same day | [qc-reports.md](qc-reports.md), "Scan-line offset and its correction" and the section after it |
| `pose/`, `dlc-champion.json` | run `20261226-locref-lr5e-5`, promoted 2026-12-27 as `dlc-20261227-hrnetw32-snap180` | [dlc-retraining.md](dlc-retraining.md) |
| `calcium/` | FISSA run of 2026-12-26 (commit `075b87c`, all 26 sessions), then CASCADE | [qc-reports.md](qc-reports.md), "Corrections to stages 4 and 6" |
| `kinematics/*.h5` | stage 3 of 2026-12-27 (tag `20261227-stage3`) | [qc-reports.md](qc-reports.md), "Pages rebuilt after the DeepLabCut retraining" |
| `syllables.npz` | keypoint-MoSeq fit of 2026-12-27/28: kappa 1e5, 10 components, 200 + 50 iterations, confidence 0.7 | `kinematics/kpms_summary.json` on S3 |
| `sync/`, `analysis/` | stages 5 and 6 of 2026-12-27 (tag `20261227-stage56`); stage 5 again on 2026-12-28 (tag `20261228-stage5b`) once the syllables were there | same section |
| QC pages | collected and built 2026-12-28 | same section |
| Main findings | results of 2026-12-28; tests over cells added 2026-12-30; tuning to turning speed, the comparison of the cell types on every analysis and the model of each cell added 2026-12-31; its test replaced and properties of the cells without behaviour added 2026-12-31; population decoding, six further analyses and the soma and dendrite ROIs of one neuron added 2027-01-01 | [reports/main-findings/README.md](../reports/main-findings/README.md), "Record of the results" |

## 3. Before running anything

- **Ask first.** No script, job, EC2 launch or S3 operation is run without the
  explicit permission of the owner of the project (`CLAUDE.md`).
- **All 26 recordings go through every stage.** `exclude` and `primary_exp` in
  `metadata/experiments.csv` are for the analysis, not for the pipeline.
- **Nothing on S3 is deleted.** Both buckets keep earlier versions of an object. A
  stage re-run overwrites its keys; the earlier files stay as previous versions.
  Before the re-runs of December 2026 the current object versions were listed first
  (`results/stage3-run-2026-12-26/*-versions-before.json`, not in git). No committed
  script does this.
- **An EC2 machine runs the code on GitHub, not the local checkout.** Every launcher
  clones `github.com/chaplinta/hm2p` at `--branch` (default `main`). Push the branch
  first and pass `--branch` if the code is not on `main` yet.
- **Where the session sheet is read.** A stage script reads
  `metadata/experiments.csv` of the checkout it runs in. On EC2 that is the cloned
  branch, so an unpushed change to the sheet is not seen. Two launchers read the
  local sheet when the machine is started: `launch_suite2p_ec2.py` (session list and
  `bad_2p_frames`) and `launch_stage4_fissa_ec2.py` (session list).
- **The sheets on S3 follow git.** `s3://hm2p-rawdata/sourcedata/metadata/` holds
  copies of `animals.csv` and `experiments.csv`. When a sheet changes in the
  repository, also when a change is reverted, upload it at once and compare the ETag
  with the local MD5.
- **Use `--dry-run` first.** Every launcher prints the start-up script of the
  machine without starting it; stage scripts print what they would process.
- **Launchers keep a state file with the id of the machine** in the checkout
  (`results/stage1/`, `results/stage4/`, `results/downstream/`,
  `results/dlc-retrain/`; `~/.hm2p-kpms-ec2.json` for keypoint-MoSeq). `--status`,
  `--progress` and `--terminate` work only from the checkout that started the
  machine, with the same `--tag`. The DeepLabCut launcher finds its machine by the
  EC2 tags and works from any checkout.
- **Exit code 0 is not success.** Stage scripts end with a summary of sessions done,
  skipped and failed. Stages 0, 3, 5 and 6 and `run_cascade.py` exit 1 only when a
  session ends in an error. A skipped session (missing input) counts as success, so
  it passes the test of `launch_downstream_cpu.py` that every session returned 0.
  Read the summary and the log of each session.
- **`--session` does not mean the same thing everywhere.**

  | Script | `--session` takes |
  | --- | --- |
  | `run_stage0_daq.py`, `run_cascade.py` | 0-based row of `experiments.csv` (`exp_index` minus 1) |
  | `run_stage3_kinematics.py`, `run_stage5_sync.py` | `exp_id`, or the 0-based row |
  | `run_stage6_analysis.py` | `exp_id` only |
  | `run_zdrift.py` | index into the sessions that have a z-stack |
  | launchers (`--sessions`) | one or more `exp_id` |

- **Existing outputs are skipped.** Stages 3, 5 and 6 skip a session whose output is
  on S3 unless `--force` is given; `launch_downstream_cpu.py` passes `--force`.
- **Try a change on local files first.** `run_stage3_kinematics.py --local-out DIR`
  writes `<exp_id>.kinematics.h5` to a folder and uploads nothing;
  `run_stage5_sync.py --local-out DIR --kinematics-dir DIR` and
  `run_stage6_analysis.py --local-out DIR --sync-dir DIR` read those files.

## 4. Machines, environments, credentials

### 4.1 Mac and devcontainer

| | Mac | Devcontainer |
| --- | --- | --- |
| Used for | git, EC2 launches, labelling (napari), QC pages, main findings, unit tests, anything that reads Dropbox | unit tests and linters as CI runs them, stage scripts that only need S3 |
| Cannot | run mypy (not installed) | start EC2 machines ([aws-setup.md](aws-setup.md), section 8: the firewall blocks IAM calls, which the launchers make); reach `drive.switch.ch` (CASCADE models); about 8 GB of memory; image has no `aws` command and no `ffmpeg` package |
| AWS identity | `[default]` of `~/.aws` unless `AWS_PROFILE` is set | `AWS_PROFILE=hm2p-agent` |
| Source data | Dropbox paths | read-only mounts under `/data/` and `/legacy/` (`.devcontainer/devcontainer.json`) |

`.venv/` in the repository belongs to the devcontainer (Linux) and does not run on
the Mac. Running `uv sync` or `uv run` in project mode on the Mac rebuilds it for
macOS and breaks the container ([aws-setup.md](aws-setup.md), section 8). On the Mac
use the environments below by their full path.

### 4.2 Python environments

| Environment | Where | For | How it is made |
| --- | --- | --- | --- |
| `.venv/` | devcontainer | tests, ruff, mypy, stage scripts | `uv sync --extra dev` at every container start |
| `results/venv-qc/` | Mac, Python 3.12 | QC pages, main findings, unit tests, launchers | no recipe was recorded (section 10, point 11) |
| script environments | Mac | DeepLabCut labelling scripts | `uv run --script scripts/<name>.py`; each script names its packages |
| `results/venv-brainrender/` | Mac | 3D injection-site figures | [injection-sites.md](injection-sites.md) |
| `results/venv-dlc/`, `results/venv-kpms/` | Mac | local trials of DeepLabCut 3.0.3 and keypoint-MoSeq 0.6 | no recipe was recorded; no step of this runbook needs them |
| `.venv-cascade/` + `.cascade-src/` | devcontainer | CASCADE on a local machine | [manual-installs.md](manual-installs.md) |
| built on the EC2 machine | EC2 | every launched stage | written in the launcher's start-up script (`--dry-run` prints it) |

`hm2p` is not installed in `results/venv-qc/`. Run scripts from the repository root
as files, with the package on the path:

```bash
PYTHONPATH=src results/venv-qc/bin/python scripts/<script>.py
```

`results/venv-qc/` holds, among others: boto3, h5py, movement 0.18, nptdms, numpy,
pandas, pandera, scipy, scikit-learn, scikit-image, statsmodels, xgboost, plotly,
opencv (headless), imageio-ffmpeg, hmmlearn, tifffile, pytest, hypothesis, moto and
coverage. It has no ruff, mypy, pytest-cov, pynapple, roiextractors or torch.

### 4.3 AWS

- Region `ap-southeast-2`. Buckets `hm2p-rawdata` (versioned; objects move to
  infrequent-access storage after 30 days, so each download of raw data has a
  retrieval charge per GB) and `hm2p-derivatives` (versioned).
- Profile `hm2p-agent`: S3 and EC2, no IAM. `make_qc_reports.py` uses it by name
  (`HM2P_AWS_PROFILE` overrides). Stage scripts and launchers take the default
  credentials of the shell.
- Launchers look up the instance profile `hm2p-ec2-role` through IAM before they
  start a machine, and stop if they cannot find it. That call needs IAM read access,
  which `hm2p-agent` is documented not to have, so launches are made from the Mac
  with an identity that has it (section 10, point 12).
- EC2 machines use the instance profile `hm2p-ec2-role`, key pair `hm2p-suite2p`
  and the security group `hm2p-suite2p-sg`. They are on-demand, terminate on
  shutdown, shut down when the job ends, and have a time limit (`--max-hours` where
  the launcher has it). Logs and progress files go to S3.
- One-time account setup is in [aws-setup.md](aws-setup.md).

### 4.4 Local folders (not in git)

| Folder | Content | Read by |
| --- | --- | --- |
| `data/s3/hm2p-derivatives/` | partial copy of the derivatives bucket, same keys | default mirror of `render_tracking_qc_videos.py`; `movement/` is read by `scripts/main_findings/build_sync.py` |
| `data/s3/hm2p-rawdata/` | the 26 cropped overhead videos, same keys (3 GB) | QC frame viewer, annotated videos, syllable clips |
| `results/stage1/full-2026-12-18/` | stage 1 outputs, `sub-*/ses-*/suite2p/plane0/` | QC ROI page, `neighbours/brain_movement.py` |
| `results/rerun-2026-12-26/` | stage 3, 3b, 4 and 6 outputs of the December re-run | main findings scripts (section 7) |
| `results/qc/root-2026-12-28/` | mirror assembled for the QC collection (section 6) | `make_qc_reports.py --local-root` |
| `results/qc/videos/` | annotated tracking videos (1.9 GB) | `qc-tracking.html` |
| `results/qc/{cache,data,assets}/` | collected QC data | `build_qc_reports_html.py` |
| `results/main-findings/` | results of the main findings scripts | `build.py --from-results` |
| `results/anatomy/`, `results/patching_review/` | injection-site tables and figures; slice-recording tables | `scripts/main_findings/prep_static.py` |

How these folders were filled was not recorded as commands (section 10, point 13).
`data/s3/hm2p-derivatives/` is out of date in parts: its `dlc-champion.json` names
the model of May 2026 and its `pose/` holds the earlier pose files.

Several of these folders also hold one-off helper scripts that were written during
a run and never committed. Section 10, point 5 lists the ones a repeat run would
need.

---

## 5. The stages

Commands are written for the Mac. In the devcontainer, stage scripts and tests are
run with `uv run python` in place of `PYTHONPATH=src results/venv-qc/bin/python`;
EC2 machines are started from the Mac.

### 5.0 Raw data to S3 (done once, March 2026)

```bash
PYTHONPATH=src results/venv-qc/bin/python scripts/upload_to_s3.py --dry-run
```

- Mac only: the Dropbox paths are written in the script. `--session EXP_ID` limits
  it to one recording; `--yes` skips the cost prompt. It also copies
  `metadata/*.csv` and `sourcedata/calibration/*.npz`.
- Check: `./scripts/verify_s3_upload.sh` (Mac; compares with Dropbox). The full
  audit and how to repeat it are in [data-provenance.md](data-provenance.md).
- 44 files of the source folders were left out on purpose and exist only on Dropbox
  (same document).
- A new recording also needs a row in `metadata/experiments.csv` and its animal in
  `metadata/animals.csv` ([data-guide.md](data-guide.md)).

### 5.1 Stage 0: DAQ times

```bash
PYTHONPATH=src results/venv-qc/bin/python scripts/run_stage0_daq.py --dry-run
PYTHONPATH=src results/venv-qc/bin/python scripts/run_stage0_daq.py
```

- Reads `*-di.tdms`, the maze `*.meta.txt` and `*_XYT.ini` of each session from
  `hm2p-rawdata`; writes `movement/{sub}/{ses}/timestamps.h5`.
- The script has no `--profile`; it uses the credentials of the shell.
- No check runs in the script. The timing is checked on `qc-sync.html`.
- Recording 20221018_10_56_17 has one imaging pulse more than TIFF frames; stages 4
  and 5 trim it.

### 5.2 Stage 1: Suite2p, ROI labels, flags

```bash
PYTHONPATH=src results/venv-qc/bin/python scripts/launch_suite2p_ec2.py --align-scan-lines --dry-run
PYTHONPATH=src results/venv-qc/bin/python scripts/launch_suite2p_ec2.py --align-scan-lines
PYTHONPATH=src results/venv-qc/bin/python scripts/launch_suite2p_ec2.py --progress
```

- **`--align-scan-lines` is required.** It is off by default, and the stored outputs
  were made with it. A run without it is not comparable with them.
- One c5.2xlarge, no GPU; 1 h 36 min for 26 sessions on 2026-12-18.
- `--sessions EXP_ID …` limits the run. `--out-prefix NAME --tag NAME` writes a trial
  beside the real outputs; a trial prefix that already holds objects is refused.
- Settings are those of the legacy pipeline (`docs/architecture.md`, "Stage 1 settings
  (Suite2p)"). `config/pipeline.yaml` does not change them. Suite2p is pinned to
  1.1.0 in the launcher.
- A session without `timestamps.h5` fails: the frame rate comes from it.
- After Suite2p, the same run labels every ROI as soma, dendrite or artefact with
  the classifier in git and writes the ROI flags and the frame mask.
- Outputs per session: the Suite2p files, `roi_class.npy`, `roi_class_prob.npy`,
  `hm2p_roi_flags.npz`, `hm2p_frame_mask.npy`, `hm2p_stage1.json`. The registered
  movie (`data.bin`) is not kept.
- The upload does not remove files of an earlier run that this run does not write
  (for example `zdrift_meanimg.h5`).
- Label codes differ between files: `roi_class.npy` has 0 artefact, 1 soma,
  2 dendrite; `roi_types` in `ca.h5` has 0 soma, 1 dendrite, 2 artefact.
- Check: the Suite2p page can be built from stage 1 alone,
  `make_qc_reports.py --reports rois --rois-stage1-only` (section 6).
- A new stage 1 run changes the ROIs. Stages 4, 5 and 6 must be run again, and the
  reviewed training labels of the classifier describe the earlier ROIs.

### 5.3 ROI classifier

The classifier (XGBoost) is fitted from three tables of features and reviewed labels
in `sourcedata/trackers/suite2p/` (12,670 rows; each table has a `.sha256`).

```bash
PYTHONPATH=src results/venv-qc/bin/python scripts/fit_roi_classifier.py --check
PYTHONPATH=src results/venv-qc/bin/python scripts/fit_roi_classifier.py
```

- `--check` fits again and compares with the stored model without writing. Without
  it the model files are rewritten: `roi_classifier_xgb.ubj`, `.json` and
  `roi_classifier_medians.npy`, all in git.
- Rules for labels: [soma-classifier.md](soma-classifier.md) and the dated sections
  of [qc-reports.md](qc-reports.md). Corrections go into the training tables, never
  into a list of ROI numbers.
- `scripts/train_roi_classifier.py` is the model search of June 2026 and is not how
  the model is fitted. It writes to `results/roi-classifier-search/`; until
  2026-12-31 it wrote into the folder of the model files in use.
- Putting a refitted model onto existing stage 1 outputs, without running Suite2p
  again, has no committed script (section 10, point 15).

### 5.4 Stage 2: DeepLabCut

The full procedure, with the labelling rules, is in
[dlc-retraining.md](dlc-retraining.md). In short:

1. **Label on the Mac**, on a branch (the labeller commits the label files itself).

   ```bash
   uv run --script scripts/interactive_label.py
   uv run --script scripts/check_training_labels.py
   uv run --script scripts/upload_dlc_labels.py --dry-run
   uv run --script scripts/upload_dlc_labels.py
   ```

2. **Train** on one GPU machine, with whole recordings held out for the test. A run
   id can be trained once.

   ```bash
   PYTHONPATH=src results/venv-qc/bin/python scripts/launch_dlc_finetune_ec2.py --train-only \
       --run-id <run-id> --test-sessions <exp_id> <exp_id> <exp_id> <exp_id> --dry-run
   ```

   Defaults: 200 epochs, learning rate 5e-5, g5.2xlarge, 12 h limit. The run in use
   took 96 min. The scores are written by the machine to
   `dlc-retrain/runs/<run-id>/models/_per_bodypart_eval.json`.

3. **Run the network on all 26 videos.** The work can be split over machines with
   `--part infer-1 --sessions …`; a session already in the run prefix is skipped.

   ```bash
   PYTHONPATH=src results/venv-qc/bin/python scripts/launch_dlc_finetune_ec2.py --infer-only \
       --run-id <run-id> --dry-run
   ```

   The machine converts each cropped overhead video with `ffmpeg -r 30` before the
   network runs on it. A video that cannot be converted fails the recording.

4. **Compare with the model in use, then promote.**

   ```bash
   PYTHONPATH=src results/venv-qc/bin/python scripts/promote_finetuned_pose.py --run-id <run-id> --dry-run
   PYTHONPATH=src results/venv-qc/bin/python scripts/promote_finetuned_pose.py --run-id <run-id>
   ```

   Promotion copies the pose files of the run to `pose/{sub}/{ses}/` and writes
   `dlc-champion.json`; the previous manifest goes to `dlc-champion-history/`. Until
   this step nothing that later stages read has changed.

5. **Run stages 3, 3b, 5 and 6 again**, then render the annotated videos and build
   the QC pages (sections 5.5 to 5.9 and 6).

Points that are easy to miss:

- Pass `--branch` if the training code is not on `main`. The run in use was made
  from a branch that was merged afterwards.
- The id of the model in use contains the **date of promotion**
  (`dlc-<date>-<network>-snap<n>`). Declaring the same model again on another day
  gives a new id, and every file made with the old id then counts as out of date.
- Stages 3 and 3b choose the pose file by the snapshot number in its name. A later
  run whose best snapshot has the same number replaces the file on promotion.
- A frame of the 30 fps copy is not frame `i × 100 / 30` of the camera. Use
  `hm2p.pose.video_frames` to map frames and times.
- The comparison of a new run with the model in use, and the check of the new pose
  files, were made with scripts that are not in git (section 10, point 15). No pass
  criterion for promotion is written down.
- `launch_dlc_ec2.py`, `launch_dlc_parallel.py` and `promote_dlc_model.py` belong to the runs of March to May 2026 (section 9).

### 5.5 Stage 3: kinematics

```bash
PYTHONPATH=src results/venv-qc/bin/python scripts/launch_downstream_cpu.py --tag <tag> --stages 3 --dry-run
PYTHONPATH=src results/venv-qc/bin/python scripts/launch_downstream_cpu.py --tag <tag> --stages 3
PYTHONPATH=src results/venv-qc/bin/python scripts/launch_downstream_cpu.py --tag <tag> --status
```

- One c5.4xlarge with the package versions of `uv.lock`, eight sessions at a time.
  A tag can be used once. Logs: `_downstream_logs/<tag>/` in the bucket.
- The same stage can be run where there are credentials:
  `scripts/run_stage3_kinematics.py --force` (all sessions) or with
  `--session <exp_id>`.
- Reads per session: the pose file of the model in use, `timestamps.h5`,
  `rawdata/{sub}/{ses}/behav/meta.txt` (maze corners, crop, camera centre), and the
  columns `orientation`, `bad_behav_times` and `lens` of the session sheet. Settings
  come from `config/pipeline.yaml`.
- The orientation of the maze is worked out by `hm2p.kinematics.maze_frame`. The
  `orientation` column is never passed to `kinematics.compute.run` directly
  (`CLAUDE.md`, "orientation column").
- The scale in mm per pixel comes from the maze outline and the maze size of
  500 × 350 mm, not from the `mm_per_pix` value of `meta.txt`.
- No lens calibration file is read: the videos were undistorted by the legacy video
  step. The lens gives the height of the camera for the perspective correction.
- The file is not validated when it is written; stage 5 validates it when it reads
  it. The attributes of the file (`maze_inside_frac`, the `*_reason_frac_*` values,
  `frame_times_source`) and `qc-movement.html` are the check.
- Methods: [hd-computation.md](hd-computation.md); the plausibility rules are in
  [qc-reports.md](qc-reports.md), "Movement metrics".

### 5.6 Stage 3b: syllables (keypoint-MoSeq)

```bash
PYTHONPATH=src results/venv-qc/bin/python scripts/launch_kpms_ec2.py --dry-run
PYTHONPATH=src results/venv-qc/bin/python scripts/launch_kpms_ec2.py
```

- One fit over all 26 sessions; there is no run for a single session. The machine
  builds `docker/kpms.Dockerfile` and runs `scripts/run_kpms.py` in it. The fit of
  December took about 10 h (from the times of the files; not logged).
- The launcher's default `--kappa` is 1e5, the value of the stored fit. Until
  2026-12-31 the default was 1e6, the value of the fit that failed the bout-length
  criteria. `run_kpms.py` run by hand still defaults to 1e6.
- The launcher passes a confidence cut-off of 0.7. `run_kpms.py` run by hand
  defaults to 0.9. The retrained network gives lower confidence values, which is
  why 0.7 is used.
- Outputs: `kinematics/{sub}/{ses}/syllables.npz` and
  `syllables.provenance.json`, `kinematics/kpms_model/`,
  `kinematics/kpms_summary.json`, `kinematics/kpms_status.json`.
- `--s3-prefix` writes a trial fit elsewhere, so that it does not replace the
  stored syllables.
- Check: `kpms_status.json`, then `qc-syllables.html` and its four acceptance
  criteria.

### 5.7 Stage 4: calcium

Two jobs, in this order.

**Traces** (registration again, FISSA, dark level, dF/F, events, transients):

```bash
PYTHONPATH=src results/venv-qc/bin/python scripts/launch_stage4_fissa_ec2.py --sessions <all 26 exp_ids> --dry-run
PYTHONPATH=src results/venv-qc/bin/python scripts/launch_stage4_fissa_ec2.py --sessions <all 26 exp_ids>
PYTHONPATH=src results/venv-qc/bin/python scripts/launch_stage4_fissa_ec2.py --progress
```

- **A re-run of every session needs `--sessions` with all 26 ids.** `--all-fixed`
  processes only the sessions that have no FISSA `ca.h5` yet.
- One c5.2xlarge, about 6 h for 26 sessions. The machine builds two environments:
  one for the pipeline with Suite2p 1.1.0, and one for FISSA (which needs
  scikit-learn below 1.2), used through `scripts/fissa_bridge.py`.
- Stage 1 does not keep the registered movie, so the job registers the raw movie
  again with the stored settings, repeating the scan-line correction recorded in
  `hm2p_stage1.json`. It must use the Suite2p version and the instance type of
  stage 1. Each session is compared with the stage 1 result before any trace is
  written, and is rejected if it differs ([aws-setup.md](aws-setup.md), "Stage 4").
- `--sessions <exp_id> --validate-only` makes that comparison alone.
  `--out-prefix calcium_trial/<name> --tag <name>` writes a trial.
- FISSA is used as it is, for dF/F and for spikes (decision of 2026-12-18). dF/F
  amplitudes and spike rates are therefore not comparable between cells in absolute
  terms.

**Spikes** (CASCADE), after the traces:

```bash
PYTHONPATH=src results/venv-qc/bin/python scripts/launch_cascade_ec2.py --dry-run
PYTHONPATH=src results/venv-qc/bin/python scripts/launch_cascade_ec2.py
```

- One c5.4xlarge, 27 min. It adds `spikes` (expected spikes per frame) to each
  `ca.h5` and uploads it to the same key.
- A session that already has `spikes` is skipped unless `--overwrite` is given. The
  traces job writes a new `ca.h5` without `spikes`, so after it no flag is needed.
- One model, `Global_EXC_10Hz_smoothing200ms`, is used for all sessions, including
  the GCaMP8f animal 1115816. The model files are copies at
  `s3://hm2p-derivatives/models/cascade/`.
- The Cascade source is cloned from GitHub without a pinned commit.
- The prediction is made in chunks of 24 ROIs (`--chunk`). Until 2026-12-31
  `run_cascade.py` ignored the option, so every stored run used 24 although the
  launcher passed 64; the option now takes effect and the launcher's default is 24.
- `run_cascade.py` exits 1 when a session ends in an error, and the completion
  marker `calcium/_cascade_done.json` then says `failed`. A marker written before
  2026-12-31 says `ok` whether or not a session failed; the counts are in the
  summary at the end of `calcium/_cascade.log`.

Other points:

- **Do not run `scripts/run_stage4_calcium.py`.** It is the path of October 2026
  without FISSA, and with `--force` it would write over the FISSA files.
- `scripts/rerun_stage4_precomputed.py --sessions …` makes everything after the
  neuropil step again from the FISSA traces already in `ca.h5`, without
  registration. It uploads over the stored file (`--no-upload` keeps it local). Its
  output has no `spikes`; CASCADE must follow.
- `scripts/run_transients.py` was a one-off of 2026-12-22; stage 4 now writes the
  transient tables itself ([calcium-transients.md](calcium-transients.md)).
- `config/pipeline.yaml` holds stage 4 keys that these scripts do not read.
- After the run of 2026-12-18 the files were downloaded and compared with stage 1
  (registration, labels, `roi_keep`, raw F, frame counts) with a script that is not
  in git (section 10, point 15). The pages are `qc-spikes.html` and `qc-events.html`.

### 5.8 Stage 5: synchronisation

```bash
PYTHONPATH=src results/venv-qc/bin/python scripts/launch_downstream_cpu.py --tag <tag> --stages 5 6 --dry-run
PYTHONPATH=src results/venv-qc/bin/python scripts/launch_downstream_cpu.py --tag <tag> --stages 5 6
```

- Run it only when stage 3, stage 3b **and CASCADE** are finished. The script does
  not test for this: a `ca.h5` without `spikes` gives a `sync.h5` without them with
  status `OK`, and syllables of an earlier fit are attached if their length matches.
  In December stage 5 was run a second time for this reason.
- Reads `kinematics.h5`, `ca.h5`, `timestamps.h5`, `syllables.npz`; writes
  `sync/{sub}/{ses}/sync.h5`. Syllables are added to the copy of `kinematics.h5`
  that stage 5 reads; the `kinematics.h5` on S3 has no `syllable_id`.
- It refuses a `kinematics.h5` that was made with another model than the one in
  `dlc-champion.json`.
- `kinematics.h5` and the output are validated in the run; `ca.h5` is not validated as a
  whole. The result is written to
  the file as `sync_status` and `sync_diag/*`. A session that cannot be synchronised
  gets a file with a `FAILED_*` status and no data, and the script still exits 0.
- The script does not read `config/sync.yaml`; the same values are defaults in
  `hm2p.sync.diagnostics`.
- Stored result: 25 sessions `OK`, 20221018_10_56_17 `OK_WITH_WARNINGS`.
- Check used in December: `results/rerun-2026-12-26/verify_sync.py` (not in git),
  then `qc-sync.html`.

### 5.9 Stage 6: analysis

- Launched with stage 5 above, or alone with `--stages 6`. On a machine with
  credentials: `scripts/run_stage6_analysis.py --force`.
- Reads `sync.h5`; writes `analysis/{sub}/{ses}/analysis.h5` for the signals `dff`,
  `events` and `spikes`, 2,000 shuffles. About one minute per session.
- A session with a `FAILED_*` sync gets a file that holds the reason.
- **Nothing compares `analysis.h5` with the model in use.** Stage 6 copies the model
  id from `sync.h5`.
- Check used in December: `results/rerun-2026-12-26/verify_analysis.py` (not in
  git): every file complete, same ROIs as `sync.h5`, model id as expected.
- `scripts/launch_stage6_ec2.py` is the earlier launcher for stage 6 alone. It does
  not install the locked package versions. `launch_downstream_cpu.py` imports
  constants from it.

### 5.10 What to run again after a change

| Changed | Run again, in this order |
| --- | --- |
| DeepLabCut training or labels | 2a, 2b, promotion, 3, 3b, 5, 6, annotated videos, QC pages, main findings |
| Pose files only (2b) | promotion, 3, 3b, 5, 6, annotated videos, QC pages, main findings |
| Stage 3 code or settings | 3, 5, 6, annotated videos, QC pages (movement, behaviour, tracking, sync), main findings |
| Syllable fit | 3b, 5, QC page (syllables), main findings |
| Stage 1, or the ROI classifier applied to stored outputs | 4 traces, CASCADE, 5, 6, QC pages (rois, spikes, events, sync), main findings |
| Stage 4 code | 4 traces, CASCADE, 5, 6, QC pages (spikes, events, sync), main findings |
| Stage 6 code | 6, main findings |
| `exclude` or `Notes` in the session sheet | build of the QC pages only (no new collection); main findings from step 1 |
| Sign-off sheet | build of the QC pages only |

Stage 4 does not depend on the pose files. Every file made from pose data carries
the id of the model (`dlc_champion_id`). `hm2p.pose.select.is_session_current()`
compares it with `dlc-champion.json`; the tracking, movement, behaviour and syllables
pages show the result.

After a re-run, set the rows of that stage in `metadata/qc_signoff.csv` back to
`not_checked` ([qc-reports.md](qc-reports.md), "Sign-off sheet").

---

## 6. QC pages

Details of every check are in [qc-reports.md](qc-reports.md). The build has three
steps and runs on the Mac.

**1. A local mirror of the stage outputs.** The collection reads S3, or a folder with
the same keys as the bucket. The collection of 2026-12-28 used
`results/qc/root-2026-12-28/`:

```text
results/qc/root-2026-12-28/
  ca_extraction  -> results/stage1/full-2026-12-18      (link)
  calcium        -> results/rerun-2026-12-26/calcium    (link)
  movement       -> data/s3/hm2p-derivatives/movement   (link)
  pose/ kinematics/ sync/ analysis/                     (downloaded)
  dlc-champion.json  dlc-champion-history/  dlc-retrain/runs/<run-id>/models/
```

and `data/s3/hm2p-rawdata/` for the cropped overhead videos. Without a mirror the
collection downloads from S3 (profile `hm2p-agent`), about 140 MB of video per
session for the tracking page.

**2. Annotated tracking videos**, before the tracking page is collected (the page
compares the model id beside each video with the model in use):

```bash
PYTHONPATH=src results/venv-qc/bin/python scripts/render_tracking_qc_videos.py --all --skip-existing \
    --mirror results/qc/root-2026-12-28 --raw-root data/s3/hm2p-rawdata
```

The videos go to `results/qc/videos/` and exist only on the machine that made them.
About 2.5 h for 26 sessions (from the times of the files). The default `--mirror` is
`data/s3/hm2p-derivatives`, which holds earlier pose files; name the mirror.

**3. Collect, then build.**

```bash
PYTHONPATH=src results/venv-qc/bin/python scripts/make_qc_reports.py --refresh \
    --local-root results/qc/root-2026-12-28 --raw-root data/s3/hm2p-rawdata
PYTHONPATH=src results/venv-qc/bin/python scripts/build_qc_reports_html.py
```

- The collection writes `results/qc/data/<page>.json` and `results/qc/assets/`; the
  build writes `reports/qc/qc-<page>.html` and `reports/qc/assets/`. `--reports` limits
  both to some pages.
- **The cache is keyed by session only.** After a stage has been run again, collect
  with `--refresh`, or the old summaries are used.
- **`--sessions` writes a data file with those sessions only**, and the build then
  removes the page assets of the others. To refresh one session, collect it with
  `--sessions <exp_id> --refresh` and then collect again without `--sessions`.
- **Build where the collected data are.** The build takes every page from
  `results/qc/data/` of the checkout it runs in. A checkout with old data files
  writes old pages. On 2026-12-28 the collection was made in the worktree
  `results/wt-app`; the main checkout holds only a `sync.json` of 2026-12-18.
  For a page without a data file, `--from-pages` takes the data from the built page.
- `--offline` never contacts S3. `--no-tracking-frames` leaves out the frame viewer;
  on a refresh that removes it from the page.
- The build needs plotly, which is in `results/venv-qc/`.
- **The page `qc-somadend.html`** (soma and dendrite ROIs of one neuron, added
  2027-01-01) is not collected by `make_qc_reports.py`. Its data come from the
  analysis under `scripts/main_findings/somadend/`; the commands are in section 7.
  It loads the traces of a soma from `reports/qc/assets/somadend/` when the soma is
  opened. The link to it in the row of pages at the top is added to another page
  when that page is next built; on 2027-01-01 only this page was built.

**4. Rewrite the summaries.** The "Summary and assessment" at the top of each page is
text in `scripts/templates/qc_<page>.html` with its date. It is not computed. After
a new collection, read the page and rewrite it, then build again.

**5. Read, sign off, commit.** The pages are opened as files (`reports/qc/qc-*.html`).
The header of a page gives the collection date, the build date and commit, and the
model in use. Sign-off rows are edited by hand in `metadata/qc_signoff.csv` and need
a build only. The built pages and `reports/qc/assets/` are committed (174 MB in all; a
full rebuild rewrites nearly all of it).

Where things are defined:

| What | Where |
| --- | --- |
| The measures of a page | `src/hm2p/qc/<page>.py` (unit-tested); a change needs a new collection |
| Warning and problem levels | the `flag:` functions in `scripts/templates/qc_<page>.html`; a change needs a build only |
| "Exclude flag vs checks" column | `QC.excludeCol` in `scripts/templates/qc_common.js` |
| Session flags and notes | read from `metadata/experiments.csv` at build time |

## 7. Main findings page

[reports/main-findings/README.md](../reports/main-findings/README.md) describes the page, the unit of
analysis and the results. The order of the scripts and the commands are here only.

Three ways to make the page again:

| What changed | What to run |
| --- | --- |
| text, style or charts | `build.py` ("Building the page" below) |
| title of a key finding, or a finding added or taken out | its entry in `finding_scores.py` (order, category, confidence, interest), then `build.py`; the build stops until they agree |
| one analysis | its scripts, then the later scripts that read its tables (7.2), then `build.py --from-results` |
| a stage output, or everything is to be computed again | 7.1 if in a worktree, then all of 7.2 |

### 7.1 Preparing a git worktree

A new worktree has no interpreter, stage outputs or stored results, because `data/` and
most of `results/` are not in git. Link the inputs into it, from the root of the worktree.
`D` is the checkout that holds the data:

```bash
D=/Users/tristan/Neuro/hm2p-v2
mkdir -p results/stage1 results/qc data/s3/hm2p-derivatives
for p in results/venv-qc results/rerun-2026-12-26 results/stage1/full-2026-12-18 \
  results/anatomy results/patching_review results/qc/root-2026-12-28 \
  results/dlc-retrain-2026-12-26 data/s3/hm2p-derivatives/movement; do
  ln -s "$D/$p" "$p"
done
```

Run on 2027-01-01: every input of the table below was reached through the links, with 26
files per stage, and the interpreter took `hm2p` from the worktree.

- Leave `HM2P_ROOT` unset. Code, session sheet and outputs are then those of the worktree,
  and the results stored in the other checkout stay as they are.
- Do not link `results/main-findings/`: the scripts would write over the stored results.
  To build the page from the stored results without computing anything, run
  `HM2P_ROOT=$D` with `build.py --from-results`; it only reads from there and writes the
  page of the worktree.
- **`HM2P_ROOT` with the scripts that compute** reads the session sheet from that checkout
  and writes the results into it. Most scripts also put `$HM2P_ROOT/scripts/main_findings`
  first on the module path, so the helper modules (`cell_level.py`, `signals.py`,
  `roi_groups.py`, the `*_stats.py` files) come from that checkout and not from the
  worktree; `prep_static.py` takes `hm2p` from there too. The scripts of `somadend/` take
  their helpers from the worktree. Use it only when both checkouts hold the same code.
- `git worktree remove` deletes files that git ignores without a warning, the new
  `results/main-findings/` included. Copy what is to be kept first. The links go; what they
  point to stays.

### 7.2 Computing everything again, in order

The order was read from the files each script reads and writes (2027-01-01). Each script
has been run, but the whole list has not been run from an empty folder in one go. Start
with an empty `results/main-findings/` (a worktree has none; in the main checkout move the
folder aside first), because several scripts reuse files they find there.

```bash
export PYTHONPATH=src
PY=results/venv-qc/bin/python
S=scripts/main_findings
mkdir -p results/main-findings/{behaviour,data,states,tuning,walls,passes}

# 1. synchronised files, one ROI per cell, behaviour, syllables, static inputs
$PY $S/build_sync.py
$PY $S/roi_set/compute.py 6
$PY $S/roi_set/soma_pairs.py
$PY $S/behaviour/compute.py
$PY $S/syll/compute.py
$PY $S/prep_static.py

# 2. activity and tuning per cell
$PY $S/deconv/compute.py
$PY $S/states/activity_by_state.py
$PY $S/states/light_switch.py
$PY $S/tuning/cells.py
$PY $S/tuning/controls.py
$PY $S/tuning/light_dark_events.py
$PY $S/walls/compute.py
$PY $S/passes/compute.py
HM2P_SIGNAL=dff $PY $S/passes/compute.py
HM2P_SIGNAL=deconv $PY $S/passes/compute.py
HM2P_SIGNAL=events $PY $S/passes/compute.py
$PY $S/robust/compute.py
$PY $S/robust/raw_light_step.py

# 3. summaries of step 2
$PY $S/states/summarise.py
$PY $S/tuning/groups.py
$PY $S/tuning/ld_summary.py
$PY $S/walls/summarise.py
$PY $S/passes/summary.py
$PY $S/robust/summarise.py
$PY $S/extra.py

# 4. tables that the comparison of the cell types reads
$PY $S/neighbours/compute.py
$PY $S/neighbours/summarise.py
$PY $S/neighbours/brain_movement.py
$PY $S/frames/compute.py
$PY $S/frames/cross_half.py
$PY $S/egocentric/compute.py
$PY $S/turning/compute.py
$PY $S/turning/summarise.py

# 5. model of each cell
$PY $S/encoding/pilot.py 7 all
$PY $S/encoding/pilot_summary.py all
$PY $S/encoding/cells.py 8
$PY $S/encoding/cells_summary.py
$PY $S/encoding/shared.py 8
$PY $S/encoding/shared_summary.py
$PY $S/encoding/page_data.py
$PY $S/encoding/peeks.py 8

# 6. comparison of the cell types
$PY $S/celltype/basic.py
$PY $S/celltype/compare.py

# 7. head direction decoded from the population
$PY $S/decoding/decode.py 8
$PY $S/decoding/summarise.py
$PY $S/decoding/page_data.py

# 8. the six analyses of 2027-01-01
$PY $S/exposure/compute.py
$PY $S/exposure/page_data.py
$PY $S/hd_precision/compute.py
$PY $S/hd_precision/page_data.py
$PY $S/darkness/measures.py
$PY $S/darkness/page_data.py
$PY $S/sampling/measures.py
$PY $S/sampling/page_data.py
$PY $S/population/residuals.py 8
$PY $S/population/structure.py 8
$PY $S/population/summary.py
$PY $S/population/page_data.py
$PY $S/timescales/autocorrelation.py
$PY $S/timescales/residual.py
$PY $S/timescales/population.py
$PY $S/timescales/summarise.py
$PY $S/timescales/page_data.py

# 9. soma and dendrite ROIs of one neuron
$PY $S/somadend/pairs.py 6
$PY $S/somadend/events.py 6

# 10. calcium events, speed, tuning strength, light effect by cell type, and the controls
$PY $S/responses/events.py
$PY $S/responses/speed.py
$PY $S/responses/tuning.py
$PY $S/responses/conditions.py
$PY $S/responses/behaviour.py
$PY $S/responses/controls.py
$PY $S/responses/roi_tests.py
$PY $S/responses/page_data.py

# 11. strategy of exploration; the four scripts after routes.py can run at the same time
$PY $S/strategy/routes.py
$PY $S/strategy/choices.py
$PY $S/strategy/homebase.py
$PY $S/strategy/sequences.py
$PY $S/strategy/deliberation.py
$PY $S/strategy/tests.py
$PY $S/strategy/page_data.py

# 12. activity at the junctions of the maze
$PY $S/junctions/activity.py
$PY $S/junctions/tests.py
$PY $S/junctions/page_data.py

# 13. the page
$PY $S/build.py --from-results
```

- **Build once, at the end.** `build.py --from-results` stops if any file of its list is
  missing, so it cannot run before steps 1 to 12 are complete.
- **`roi_set/compute.py` decides which ROIs are analysed** (one per cell;
  [reports/main-findings/README.md](../reports/main-findings/README.md), "Unit of analysis"). Every script that takes
  ROIs stops without `roi-set/rois.csv`. After a change to its criteria run everything that counts
  ROIs again (steps 2 to 8, 10 and 12, without the behaviour-only folders `exposure/`,
  `hd_precision/`, `darkness/` and `sampling/`), with the stored parts of the next section
  removed first. Only the fits of the model of each cell can be kept, for recordings whose cell
  bodies did not change: they use cell bodies alone (checked on 2027-01-02 on one recording).
  Then read every changed sentence of the page: `build.py` stops at the statements it has a check
  for, and not all have one. `soma_pairs.py` only makes pictures. `somadend/` (step 9) does not use the set.
- **Read the output for `FAILED`.** `encoding/pilot.py`, `cells.py`, `shared.py` and
  `peeks.py`, `population/residuals.py` and `structure.py` and `decoding/decode.py` print
  `FAILED` for a recording that stops, go on with the others and end with exit code 0.
  `build_sync.py` must report 26 files made; the analyses of the cells use 23 recordings,
  and `exposure/`, `hd_precision/`, `darkness/` and `strategy/` 25.
- **A missing table is not always an error.** `signals.py` leaves out the deconvolved
  signal without `deconv/`; `encoding/page_data.py`, `celltype/compare.py` and
  `timescales/summarise.py` leave out parts without a message when a table of an earlier
  step is missing. Keep to the order.
- **`responses/` needs the tables of steps 2 and 4** (`robust/`, `tuning/pvalues.csv`,
  `turning/per-roi.csv`) and the syllables of the December fit. On the Mac `events.py` takes
  11 s, `speed.py` 17 s, `conditions.py` 30 s, `behaviour.py` 3 s and the others 2 to 4 minutes
  each, with 5 or 6 processes.
- **`strategy/` needs `behaviour/behaviour.json`** and the links in `kin-flat/`; `routes.py` stops
  if the route it derives is not the one in that file. `choices.py` takes 50 s, `sequences.py` 30 s
  and `tests.py` 45 s, with 5 processes each; the others take a few seconds.
- **`junctions/` needs the tables of `strategy/routes.py`** (`passes.csv`, `peeks.csv`,
  `stays.csv`), the links in `kin-flat/` and `ops.npy` of Suite2p. `activity.py` takes 85 s and
  `tests.py` 75 to 100 s, with 5 and 6 processes. `activity.py <number>` runs one recording and
  writes nothing.
- **Time.** On 2027-01-02 steps 2 to 8, 10 and 12 without `deconv/` and the behaviour-only
  folders took 52 minutes on the Mac with up to seven processes at a time, scripts that do not
  read each other's tables side by side, and most fits of `encoding/` kept. The longest were
  `egocentric/compute.py` (22 min), `neighbours/summarise.py` (13 min), `walls/compute.py` (9 min),
  `robust/compute.py` (8 min) and `passes/compute.py` (7 to 8 min for each of the four signals),
  measured while the others ran. In the earlier runs, one script after the other, the steps whose
  time was recorded add up to about 65 minutes, of which `encoding/pilot.py` is 26. No time was recorded for `build_sync.py`, `behaviour/`,
  `syll/`, `prep_static.py` and `deconv/`. The results take about
  4.5 GB.
- **Compare with the earlier results.** Nothing tests the numbers. With the earlier folder
  still in place, `diff -rq results/main-findings/data $D/results/main-findings/data` (and
  the same for `behaviour/behaviour.json`) lists the data files of the page that changed.
  Look up in the record of the README whether the change is expected.
- Scripts of the folder that are not in the list do not supply the page:
  `egocentric/{summarise,map_structure,population_maps,preferred_allbins,check}.py`,
  `frames/{summarise,signed}.py`, `neighbours/table.py`, `passes/past_summary.py`,
  `robust/first_looks_by_group.py`, `tuning/preferred_direction.py`, and
  `somadend/qc_page.py`, which supplies `reports/qc/qc-somadend.html`. `turning/compute.py`
  with `HM2P_TURN_RESID=1` is not needed for the page either.

### 7.3 Inputs and notes on single steps

**Inputs on disk.** Nothing is read from S3. All paths are under the repository root,
or under `HM2P_ROOT` if that is set.

| Path | Content | Used by |
| --- | --- | --- |
| `results/rerun-2026-12-26/kinematics/sub-*/ses-*/kinematics.h5` | stage 3 | `build_sync.py` |
| `results/rerun-2026-12-26/kin-flat/<exp_id>.kinematics.h5` | links to the same 26 files | behaviour, syllables, walls, passes, frames, `strategy/routes.py`, `junctions/activity.py` |
| `results/rerun-2026-12-26/calcium/sub-*/ses-*/ca.h5` | stage 4 with spikes | `build_sync.py` |
| `results/rerun-2026-12-26/analysis/sub-*/ses-*/analysis.h5` | stage 6 | `tuning/`, `somadend/pairs.py` |
| `results/rerun-2026-12-26/syllables/sub-*/ses-*/syllables.npz` | stage 3b, the fit of December | `syll/compute.py`, `responses/conditions.py`, `responses/behaviour.py` |
| `data/s3/hm2p-derivatives/movement/sub-*/ses-*/timestamps.h5` | stage 0 | `build_sync.py` |
| `results/stage1/full-2026-12-18/sub-*/ses-*/suite2p/plane0/` | `ops.npy`, `stat.npy`, `F.npy`, `hm2p_roi_flags.npz` | `neighbours/brain_movement.py`, `turning/compute.py` with `HM2P_TURN_RESID=1`, `encoding/shared.py`, `celltype/basic.py`, `responses/conditions.py` and `controls.py`, `junctions/activity.py` (`ops.npy`), `somadend/pairs.py` (`stat.npy`, `F.npy` and the flags), `somadend/qc_page.py` (`ops.npy`, `stat.npy`) |
| `results/anatomy/`, `results/patching_review/`, `~/.brainglobe/allen_mouse_25um_v1.2` | injection sites, slice recordings, atlas | `prep_static.py` |
| `results/qc/root-2026-12-28/pose/sub-*/ses-*/*.h5`, `results/qc/root-2026-12-28/dlc-champion.json` | DeepLabCut output of the model in use (the copy made for the QC pages) and the declaration of that model | `hd_precision/compute.py` |
| `results/dlc-retrain-2026-12-26/lr5e-5/models/_per_bodypart_eval.json` | predicted and labelled keypoint positions on the labelled frames, written by the training run of the model in use | `hd_precision/compute.py` |

`results/rerun-2026-12-26/kinematics/*/*/syllables.npz` are the syllables of the
earlier fit; the page uses the files under `syllables/`.

**The scripts make their own `sync.h5`.** `build_sync.py` runs stage 5 on the local
files into `results/main-findings/sync/`, without syllables. These files differ from
the `sync.h5` on S3 in that respect, and in one behaviour dataset in 7 of 26
recordings (`results/main-findings/check_s3_sync.log`; the reason was not recorded).

**Running.**

```bash
PYTHONPATH=src results/venv-qc/bin/python scripts/main_findings/<folder>/<script>.py
```

- Run each script as a file from the repository root; scripts import their
  neighbours by plain name.
- Create `results/main-findings/` and its folders `behaviour`, `data`, `states`,
  `tuning`, `walls` and `passes` first. Most scripts do not create their output
  folder. The scripts of `turning/`, `encoding/`, `celltype/` and `decoding/` create theirs,
  and so does the first script of each of the six analyses of 2027-01-01 (below; read from
  the scripts); `celltype/compare.py` and every `page_data.py` also write into `data/`.
- `robust/summarise.py` reads two things that are easy to leave out (read from the
  script; both are in the order of 7.2):
  - `robust/raw-step.csv`, made by `robust/raw_light_step.py`;
  - `passes/cells-dff.csv`, `cells-deconv.csv` and `cells-events.csv`, made by
    `passes/compute.py` with `HM2P_SIGNAL=dff`, `HM2P_SIGNAL=deconv` and
    `HM2P_SIGNAL=events` (`HM2P_SIGNAL=onsets` is needed only for
    `passes/past_summary.py`).
- **Results of an earlier run are reused.** `build_sync.py` skips a `sync.h5` that
  exists, and `egocentric/compute.py` skips finished parts. The scripts of the model
  of each cell read finished jobs back: `encoding/pilot.py` from `encoding/parts/`,
  `encoding/cells.py` from `encoding/cells-parts/`, `encoding/shared.py` from
  `encoding/shared-parts/`. `decoding/decode.py` reads `decoding/parts/`, and
  `population/residuals.py` skips a recording whose `population/residuals-{exp_id}.npz`
  exists. After a stage has been run again, or after a change to the code of the model,
  start from an empty `results/main-findings/`, or move `sync/`, the `parts/`,
  `cells-parts/` and `shared-parts/` folders, `decoding/frames-*.npz` and
  `population/residuals-*.npz` to the Trash before computing.
- **The model of each cell** (`encoding/`, added 2026-12-31) runs in this order, as
  run on the Mac on that day; the first argument is the number of worker processes:

  ```bash
  PYTHONPATH=src results/venv-qc/bin/python scripts/main_findings/encoding/pilot.py 7 all
  PYTHONPATH=src results/venv-qc/bin/python scripts/main_findings/encoding/pilot_summary.py all
  PYTHONPATH=src results/venv-qc/bin/python scripts/main_findings/encoding/cells.py 8
  PYTHONPATH=src results/venv-qc/bin/python scripts/main_findings/encoding/cells_summary.py
  PYTHONPATH=src results/venv-qc/bin/python scripts/main_findings/encoding/shared.py 8
  PYTHONPATH=src results/venv-qc/bin/python scripts/main_findings/encoding/shared_summary.py
  PYTHONPATH=src results/venv-qc/bin/python scripts/main_findings/encoding/page_data.py
  ```

  - Time on the Mac on 2026-12-31, read from the seconds each job reports: `pilot.py 7 all`
    about 26 min, `cells.py 8` about 6 min, `shared.py 8` about 3 min.
  - `pilot.py` without `all` runs four recordings and names its tables `pilot-…`;
    the page needs the tables named `all-…`.
  - `cells.py` and `shared.py` take the ridge strength of each recording and signal
    from `encoding/all-recordings.csv`, which `pilot.py 7 all` writes. Without that
    file they use fixed values (0.001 for the spike rate, 0.01 for calcium events)
    and print no warning.
  - `shared.py` reads `stat.npy` and `F.npy` of the Suite2p run (table above) and
    stops for a recording whose `F.npy` is not the `F_raw` of its `sync.h5`.
  - `cells.py` and `shared.py` also fit each recording to the cell bodies of another
    mouse (the next recording in `experiments.csv` of a different animal) as a check
    of the test; those rows have `data` = `other`.
  - `decoding/decode.py 8` (about 6 minutes) decodes head direction from all ROIs of each
    recording and writes `decoding/sessions.csv`, `decoding/info.csv` and one
    `decoding/frames-{exp_id}.npz` per recording. It keeps the table of each recording
    under `decoding/parts/` and reads it from there in a later run, so after a change
    to the script move `parts/` and the `frames-*.npz` files to the Trash first.
    `decoding/summarise.py` (about 30 seconds) reads those files and writes
    `per-session.csv`, `summary.csv`, `celltype.csv` and `timecourse.csv` beside them.
    `decoding/page_data.py` writes `data/decoding.json` from those tables; `build.py`
    reads it and stops without it.
  - `encoding/peeks.py 8` (about a minute and a half) reads the times of the peeks from
    `behaviour/behaviour.json` and writes `encoding/peeks-rois.csv`, which
    `celltype/compare.py` reads when it is there.
  - `page_data.py` writes `data/encoding.json`; it needs `all-summary.csv`,
    `cells-summary.csv`, `shared-summary.csv` and the per-cell tables beside them.
- **Soma and dendrite ROIs of one neuron** (`somadend/`, added 2027-01-01; a first
  look with its own section on the page and its own QC page). Run on the Mac on that
  day, from a worktree: `pairs.py 6` took 25 s and `events.py 6`
  20 s. The argument is the number of worker processes (6 without it):

  ```bash
  PYTHONPATH=src results/venv-qc/bin/python scripts/main_findings/somadend/pairs.py 6
  PYTHONPATH=src results/venv-qc/bin/python scripts/main_findings/somadend/events.py 6
  PYTHONPATH=src results/venv-qc/bin/python scripts/main_findings/somadend/qc_page.py
  PYTHONPATH=src results/venv-qc/bin/python scripts/build_qc_reports_html.py --reports somadend
  ```

  - `pairs.py` reads `sync.h5` of `build_sync.py`, `analysis.h5`, and `stat.npy`,
    `F.npy` and `hm2p_roi_flags.npz` of the Suite2p run. It stops for a recording
    whose `F.npy` is not the `F_raw` of its `sync.h5`. It creates
    `results/main-findings/somadend/` and writes `pairs.csv` there.
  - `events.py` reads `pairs.csv` and `sync.h5` and writes `events.csv`,
    `pair-events.csv`, `soma-events.csv` and `summary.json` beside it, and
    `data/somadend.json` for the main findings page (it does not create `data/`). It
    stops when no pair meets the criteria of `somadend_stats.passes`.
  - `qc_page.py` reads those tables, `sync.h5`, and `ops.npy` and `stat.npy` of the
    Suite2p run, and writes `results/qc/data/somadend.json` and
    `results/qc/assets/somadend/` (one file per soma; files of an earlier collection
    there are removed first). The build then writes `reports/qc/qc-somadend.html` and
    `reports/qc/assets/somadend/`. `make_qc_reports.py` does not collect this page.
  - `HM2P_SOMADEND_REJECTED=1` before `pairs.py` adds the rejected ROIs with
    cell-like calcium events as candidate dendrites.
  - The run of 2027-01-01 was made from a worktree with `HM2P_ROOT` set to the checkout
    that holds the data. For the scripts of `somadend/` the helper modules then come from
    the worktree; for most other folders they do not (7.1). The QC build takes its data
    from the checkout it runs in, so with `HM2P_ROOT` it needs
    `--data-dir <HM2P_ROOT>/results/qc/data`; with the links of 7.1 it does not.
- **The comparison of the cell types** (`celltype/compare.py`, about 75 s) reads the
  per-cell tables of the other folders and writes `data/celltype.json`. For every
  measure over cells it also runs the bootstrap with the cell types given to the mice
  in every other way (`cell_level.group_shuffle_check`), which is most of its run
  time. Fibre type is not used in it. The page also takes comparisons of the cell
  types from `tuning/groups.py` (`data/groups.json`) and `robust/summarise.py`
  (`data/robust.json`, about 2 min); both compare one value per mouse without fibre
  type. It needs
  `celltype/basic-cells.csv` and `celltype/basic-classifier.csv`, which
  `celltype/basic.py` writes from `sync.h5` and the Suite2p files (about one minute),
  and stops without them. Run it after every
  script whose table it reads, the model included. It leaves out the rows of the
  model without a message when `encoding/cells-rois.csv` or
  `encoding/shared-rois.csv` is missing; the page then lists fewer comparisons.
- **The six analyses of 2027-01-01** (`exposure/`, `hd_precision/`, `darkness/`,
  `sampling/`, `population/`, `timescales/`). Each was written and run on its own branch
  on the Mac on that day and is described in its entry of the README; the order below is
  the one its scripts need, read from the scripts and from the rows their sessions wrote
  in the record of the README. Only `build.py` was run on the branch that put them on the
  page.

  ```bash
  PYTHONPATH=src results/venv-qc/bin/python scripts/main_findings/exposure/compute.py
  PYTHONPATH=src results/venv-qc/bin/python scripts/main_findings/exposure/page_data.py
  PYTHONPATH=src results/venv-qc/bin/python scripts/main_findings/hd_precision/compute.py
  PYTHONPATH=src results/venv-qc/bin/python scripts/main_findings/hd_precision/page_data.py
  PYTHONPATH=src results/venv-qc/bin/python scripts/main_findings/darkness/measures.py
  PYTHONPATH=src results/venv-qc/bin/python scripts/main_findings/darkness/page_data.py
  PYTHONPATH=src results/venv-qc/bin/python scripts/main_findings/sampling/measures.py
  PYTHONPATH=src results/venv-qc/bin/python scripts/main_findings/sampling/page_data.py
  PYTHONPATH=src results/venv-qc/bin/python scripts/main_findings/population/residuals.py 8
  PYTHONPATH=src results/venv-qc/bin/python scripts/main_findings/population/structure.py 8
  PYTHONPATH=src results/venv-qc/bin/python scripts/main_findings/population/summary.py
  PYTHONPATH=src results/venv-qc/bin/python scripts/main_findings/population/page_data.py
  PYTHONPATH=src results/venv-qc/bin/python scripts/main_findings/timescales/autocorrelation.py
  PYTHONPATH=src results/venv-qc/bin/python scripts/main_findings/timescales/residual.py
  PYTHONPATH=src results/venv-qc/bin/python scripts/main_findings/timescales/population.py
  PYTHONPATH=src results/venv-qc/bin/python scripts/main_findings/timescales/summarise.py
  PYTHONPATH=src results/venv-qc/bin/python scripts/main_findings/timescales/page_data.py
  ```

  - `exposure/compute.py` reads `behaviour/behaviour.json`, so `behaviour/compute.py`
    has to have run.
  - `darkness/measures.py` reads `behaviour/behaviour.json` and the tables
    `hd_precision/by-light.csv` and `hd_precision/after-switch.csv`, so it runs after
    `hd_precision/compute.py`.
  - `hd_precision/compute.py` reads the pose files and the evaluation of the model in the
    table of inputs above, and stops if a kinematics or pose file is of another model
    than `dlc-champion.json` names.
  - `population/residuals.py` fits the model of each cell again to keep its held-out
    prediction, with the ridge strength from `encoding/all-recordings.csv`
    (`encoding/pilot.py 7 all`), and writes one `population/residuals-{exp_id}.npz` per
    recording. It compares its held-out variance with `encoding/cells-rois.csv`, so
    `encoding/cells.py` has to have run. It also reads the positions of the ROIs from the Suite2p `stat.npy` (table
    above; it stops if the stored run is not that of `sync.h5`) and the size of a pixel of
    each recording from `population/pixel-size.csv` beside the script.
    `population/structure.py` reads the `residuals-{exp_id}.npz` files and writes one
    `population/components-{exp_id}.npz` per recording with three or more cell bodies.
    The first argument of both is the number of worker processes.
  - `timescales/residual.py` reads `population/residuals-{exp_id}.npz` and
    `timescales/population.py` reads `population/components-{exp_id}.npz` as well, so
    both run after `population/residuals.py` and `population/structure.py`.
  - The exposure, head-direction and darkness analyses use 25 recordings: the 23 of the
    page and the two left out for imaging quality alone. The others use the 23.
  - Every `page_data.py` reads only the tables of its own folder and writes
    `data/<folder>.json`. Run it again after any change to the tables or to the numbers
    its section needs.
- Sessions: `exclude == 1` in `metadata/experiments.csv` removes 3 of the 26
  recordings from the results. `primary_exp` does not filter anything.
- ROIs: cell bodies and dendrites are the ROIs with `roi_keep`
  (`hm2p.analysis.cells.counted_cells`), reduced to one ROI per cell by
  `roi_set/compute.py`; the groups, the control included, are defined in
  `scripts/main_findings/roi_groups.py`.

**Building the page.**

```bash
PYTHONPATH=src results/venv-qc/bin/python scripts/main_findings/build.py --from-results
```

- Without `--from-results` the page is built again from the data blocks inside the
  existing page: text, style and charts change, results do not.
- A data block that the page does not hold yet is read from its result file, so a new
  analysis can be added to the page without `--from-results`; the build prints which
  block that was (added 2027-01-01 for `data/somadend.json`).
- With `--from-results` the build reads every file listed in `FILES` of `build.py`
  from `results/main-findings/` and stops if one is missing; since 2026-12-31 these
  include `data/celltype.json`, `data/encoding.json` and `data/decoding.json`, and since
  2027-01-01 `data/somadend.json` and the data files of the six analyses above
  (`data/exposure.json`, `darkness.json`, `sampling.json`, `hd_precision.json`,
  `population.json`, `timescales.json`).
- The sections of those six analyses are not written in `build.py`: it imports
  `section(J)` from `<folder>/page_section.py` of each and places what it returns
  (`CHAR_KEYS` in `build.py`; [reports/main-findings/README.md](../reports/main-findings/README.md),
  "Changing the page"). Such a function also stops the build when one of its sentences no
  longer agrees with its data file; change the sentence in that `page_section.py`.
- The build stops (`SystemExit`) when a sentence of the page no longer agrees with
  the numbers. Change the sentence in `build.py`, not the test.
- Nothing compares the numbers of a rebuilt page with the committed page.

**Static inputs.**

- Injection sites: [injection-sites.md](injection-sites.md), "Running" and
  "Three-dimensional figures". The registered volumes are on Dropbox.
- Slice recordings and cell shape, in this order (the third adds columns that
  `prep_static.py` reads):

  ```bash
  PYTHONPATH=src results/venv-qc/bin/python scripts/patching_review_ephys.py
  PYTHONPATH=src results/venv-qc/bin/python scripts/patching_review_morph.py
  PYTHONPATH=src results/venv-qc/bin/python scripts/patching_review_stats.py
  PYTHONPATH=src results/venv-qc/bin/python scripts/patching_review_report.py
  ```

  The first three read the recordings from Dropbox (default `--data-root`, read
  only) and write `results/patching_review/`; the last writes
  `reports/patching/*.html`. `scripts/run_patching*.py` and
  `config/patching.yaml` are an earlier path and are not used for the page.

## 8. Tests and continuous integration

- Tests are in `tests/`, with the layout of `src/hm2p/`, and `tests/scripts/` for
  functions of the scripts. They use small synthetic arrays, never data files.
- A pull request runs two workflows:
  - `ci.yml`: all extras installed from `uv.lock`, `pytest`, then coverage of
    `src/hm2p` at 90 % or more; and a Snakemake dry-run on a mock session.
  - `lint.yml`: ruff check and format on `src/` and `tests/`, mypy on `src/`,
    bandit, vulture, and a secret scan of the changed files.
- `scripts/` is not linted, type-checked or counted in the coverage. Its functions
  are tested by `tests/scripts/`.

In the devcontainer, as CI runs them:

```bash
uv run pytest
uv run ruff check src/ tests/
uv run ruff format --check src/ tests/
uv run mypy src/
```

On the Mac:

```bash
PYTHONPATH=src results/venv-qc/bin/python -m pytest tests/<path> -p no:cacheprovider
~/.local/bin/ruff check src/ tests/
~/.local/bin/ruff format --check src/ tests/
```

`results/venv-qc/` has no pytest-cov, so `--cov` does not work there, and tests that
need Suite2p are skipped outside CI. mypy runs only in CI and in the container.

See [testing-strategy.md](testing-strategy.md) and [contributing.md](contributing.md).

## 9. Scripts and tools that are not the current path

| Do not use for a run | Why | Use |
| --- | --- | --- |
| `workflow/` (Snakemake), `make dry-run`, `scripts/test_one_session.sh` | Only the CI dry-run uses it. The rules cover stages 0 to 5 on local files, with the fixed neuropil coefficient, without the model check, and with another folder layout than S3 | the scripts of section 5 |
| `hm2p` command (`src/hm2p/cli.py`) | no runner calls it; `hm2p calcium` only prints a message | the scripts of section 5 |
| `config/compute.yaml` | no code reads it | launcher options |
| `workflow/config/pipeline.yaml` | read by Snakemake only; differs from `config/pipeline.yaml` | `config/pipeline.yaml` |
| `Makefile` targets `install`, `dry-run`, `docker-build`, `ecr-push` | pip install without the lock file; images for Python 3.11 | section 4.2 |
| `docker/cpu.Dockerfile`, `gpu.Dockerfile`, `cascade.Dockerfile`, `scripts/ecr_push.sh`, `scripts/aws_batch_setup.sh` | AWS Batch was never set up; only `docker/kpms.Dockerfile` is used | launchers |
| `scripts/run_stage4_calcium.py` | stage 4 without FISSA | `launch_stage4_fissa_ec2.py` |
| `scripts/run_downstream_pipeline.py`, `scripts/poll_pipeline_health.py` | earlier runner of stages 3, 5, 6; no launcher calls it | `launch_downstream_cpu.py` |
| `scripts/launch_dlc_ec2.py`, `launch_dlc_parallel.py`, `promote_dlc_model.py` | DeepLabCut runs of March to May 2026; they write straight into `pose/` | section 5.4 |
| `scripts/compare_models.py`, `compute_bodypart_rmse.py` | map video frames with `i × 30 / 100`, which is wrong by several frames | scores written by the training machine |
| `scripts/render_dlc_videos.py`, `render_exemplar_clips.py`, `render_crowd_movies.py` | made media for the removed Streamlit app | `render_tracking_qc_videos.py`; the syllable clips are made by `make_qc_reports.py` |
| `scripts/train_roi_classifier.py`, `train_soma_classifier.py`, `metadata/roi_curation.csv` | earlier classifiers; the first is the model search of June 2026 | `fit_roi_classifier.py` |
| `scripts/compute_max_projections.py` | needs `data.bin`, which is not kept | nothing; no step reads its output |
| `scripts/label_frames.py`, `select_hard_frames.py` | earlier labelling scripts | [dlc-retraining.md](dlc-retraining.md) |
| `scripts/select_labelling_frames.py` | extracts other frames than the ones it scores (section 10, point 10) | `select_frames_image_clustering.py` |

The scripts `run_celltype_*`, `celltype_extra_*`, `make_penk_*`, `make_rsp_*`,
`build_penk_report_html.py`, `build_rsp_*`, `run_behaviour_*` and the other `run_*`
analysis scripts produced the results pages and manuscripts of the autumn of 2026.
Those results came before the stage 1 re-run of 2026-12-13 and were not computed
again. The main findings page replaces them.

Some launchers outside the path of section 5 can still write the operator's access
key into the start-up script of the machine when the instance profile is not found:
`launch_allen_penk_ec2.py`, `launch_batch_ec2.py`, `launch_celltype_runner_ec2.py`,
`fetch_cascade_model_ec2.py`, `launch_dlc_ec2.py`, `launch_dlc_parallel.py`.

## 10. Open points

The only list of things still to do or to decide for the pipeline; there are no plan or
notes files beside it. Take a point out when it is done. Open points of the results are in
[reports/main-findings/README.md](../reports/main-findings/README.md), hypotheses not yet
tested in [hypotheses.md](hypotheses.md).

**To decide**

1. **Fall in fluorescence over a recording.** The raw ROI fluorescence falls by more
   than 40 % over the session in 7 of 26 recordings (collected 2026-10-07, "Raw F end
   / start" on `reports/qc/qc-spikes.html`). Correct it, leave out part of the
   recording, or add time as a covariate where early and late periods are compared.
2. **Denoiser.** The trial on one session is written and the full run was not made
   ([denoise-trial.md](denoise-trial.md)).
3. **Criterion for promoting a DeepLabCut run.** None is written down, and going back to
   an earlier model has never been tried ([dlc-retraining.md](dlc-retraining.md)).
4. **NWB files** for depositing the data. Nothing is written.

**To do**

5. **Access key of `hm2p-agent`.** It was to be replaced after the first cloud runs;
   whether that was done is not recorded.
6. **Sign-off sheet.** Every row of `metadata/qc_signoff.csv` is `not_checked`. Its
   columns `output_key` and `output_last_modified_utc` describe the files before the
   re-runs of December; no code reads them.
7. **Stage 0 has not been repeated since March 2026.** The stored `timestamps.h5` of all
   26 sessions have neither the line clock nor the diagnostics that `hm2p.ingest.daq`
   has written since 2026-05-01, so the checks that use them have never been made on the
   stored data ([sync.md](sync.md), section 2.1).
8. **`analysis.h5` of another DeepLabCut model is not refused.** Stage 5 refuses such a
   `kinematics.h5`; stage 6 only copies the model id.
9. **No test opens a built page**, and nothing compares a rebuilt main findings page with
   the committed one.
10. **Labelling scripts.** `select_labelling_frames.py` takes the row number of the 30 fps
    pose file as the frame number of the 100 fps video, and reads the first fine-tuned
    pose file, which need not be the model in use. `restore_labeled_pngs.py` takes the
    wrong video for 20220804_13_52_02_1117646, one of two recordings of that mouse on that
    day. `prepare_retrain_frames.py` replaces the frame list of a recording instead of
    adding to it. `--eval-only` of the training writes over the scores and loses the
    division into training and held-out frames.

**Not recorded, or only on one machine**

11. **`results/venv-qc/` has no recipe.** Section 4.2 lists what it holds.
12. **Which AWS identity starts the machines.** The launchers start EC2 instances, read
    the instance profile through IAM and pass the role. The profile used on the Mac and
    its permissions are not written down.
13. **How the local folders of section 4.4 were filled.** They are copies of S3
    prefixes with the same keys, plus the links of `kin-flat/` and of
    `results/qc/root-2026-12-28/`. No script makes them.
14. **Launch commands are not logged.** Those of the December runs were reconstructed
    from start-up scripts, state files and logs.
15. **Helper scripts that exist only in `results/`**:
    - after stage 1: `results/stage1/reapply_classifier.py`, `apply_flags.py`,
      `rerun-2026-12-18/upload_labels.py` (put a refitted classifier onto stored
      outputs and upload the labels), `write_legacy_labels.py`
      (`hm2p_legacy_label.npy`, read by the ROI page), and the scripts that built the
      reviewed training table of 2026-12-18;
    - after stage 2: `results/dlc-retrain-2026-12-26/score_pose.py`,
      `compare_heldout.py`, `check_pose.py`;
    - after stage 4: `results/stage4/run-2026-12-18/verify.py`,
      `results/stage4/check_ca.py`;
    - after stages 3, 5 and 6: `results/rerun-2026-12-26/compare_kin.py`,
      `verify_sync.py`, `verify_analysis.py`.
