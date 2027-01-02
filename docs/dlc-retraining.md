# DeepLabCut: labels, training and the model in use

Stage 2 of the pipeline: which labelled frames exist, how to add labels, how the network
is trained and run on the videos, how a run becomes the model in use, and how every later
file records that model. The commands in short form, and all other stages, are in
[runbook.md](runbook.md) (stage 2: section 5.4).

Checked against the code on 2027-01-02. The commands were read from the argument parsers
of the scripts; none was run for this document.

## Overview

| Step | Where | Script | Result |
| --- | --- | --- | --- |
| Choose frames | Mac | `select_frames_image_clustering.py`, `prepare_retrain_frames.py` | `retrain_frames/` |
| Label, check | Mac | `interactive_label.py`, `check_training_labels.py` | `CollectedData_tristan.{csv,h5}` |
| Upload the labels | Mac | `upload_dlc_labels.py` | `dlc-retrain/` on S3 |
| Train (2a) | EC2 GPU | `launch_dlc_finetune_ec2.py --train-only` | `dlc-retrain/runs/<run-id>/models/` |
| Run on the videos (2b) | EC2 GPU | `launch_dlc_finetune_ec2.py --infer-only` | `dlc-retrain/runs/<run-id>/pose/` |
| Promote | Mac | `promote_finetuned_pose.py` | `pose/`, `dlc-champion.json` |

S3 paths without a bucket are in `s3://hm2p-derivatives/`. A run writes only under
`dlc-retrain/runs/<run-id>/`. Nothing that later stages read changes before the
promotion, and no step deletes anything on S3.

The network is the SuperAnimal-TopViewMouse HRNet-W32 (Ye et al. 2024), trained further
on the labelled frames of this project with DeepLabCut 3.0.3 (Mathis et al. 2018).

**The run in use.** `dlc-20261227-hrnetw32-snap180` is run `20261226-locref-lr5e-5`:

- 200 epochs at learning rate 5e-5 on one g5.2xlarge (96 min), from the branch
  `feat/dlc-location-refinement`, which was merged afterwards.
- 985 labelled frames: 828 for training, 157 from four recordings held out
  (20211028_11_25_50_1115465, 20220408_15_01_57_1116663, 20221115_13_27_42_1118213,
  20221116_14_31_12_1118320).
- Median distance from the labelled place on the held-out frames: 2.7 px (about 2 mm);
  95 % of points within 8 px (`reports/qc/qc-tracking.html`, 2026-12-28).
- A second run with learning rate 1e-5 was trained beside it and not promoted.
- Three g5.xlarge machines ran the network on the videos (limit 6 h each). The run was
  promoted on 2026-12-27 and replaced `dlc-20260529-hrnetw32-snap100`.
- The tracking page's assessment of 2026-12-28: no further training is needed.

## Keypoints

Eight keypoints are labelled and tracked. All eight exist in SuperAnimal TopViewMouse, so
training starts from weights for every one of them.

| Keypoint | SuperAnimal keypoint (index) | Used for |
| --- | --- | --- |
| `nose_tip` | `nose` (0) | head direction (nose to neck), exploration |
| `left_ear` | `left_ear` (1) | head direction (perpendicular to the ear vector) |
| `right_ear` | `right_ear` (2) | head direction (perpendicular to the ear vector) |
| `head_midpoint` | `head_midpoint` (26) | rigid reference on the skull (2P headstage) |
| `neck` | `neck` (7) | head direction when an ear or the nose is hidden |
| `mid_back` | `mid_back` (8) | body axis and position |
| `mouse_center` | `mouse_center` (9) | body position, speed |
| `tail_base` | `tail_base` (13) | body orientation |

The mapping is the block `SuperAnimalConversionTables` in the project's `config.yaml`.
Training stops if a keypoint is missing from it. `head_midpoint` comes from the MausHaus
part of TopViewMouse-5K, mice with a head-mounted cable.

## Labels and images

The DeepLabCut project is `sourcedata/trackers/dlc/hm2p-retrain-tristan-2026-03-20/`:

```text
config.yaml                            keypoints, SuperAnimal mapping, list of videos
labeled-data/<video_stem>/
  CollectedData_tristan.csv            labels (x, y per keypoint and frame)
  CollectedData_tristan.h5             the same labels; training and the checks read this
  frame_000606.png                     image (usually a link into retrain_frames/)
```

On 2027-01-02 it holds 985 labelled frames from all 26 recordings, 26 to 50 per
recording. The number in `frame_000606.png` is the frame of the camera video (about
100 frames per second), not the frame of the 30 fps copy that the network runs on.

Fifteen recordings also have a second pair of label files one folder deeper
(`<video_stem>/<video_stem>/`). Training and the checks read only the first level.

The path of the project is written into every labelling script. A project with another
name or date would be uploaded (`upload_dlc_labels.py` takes the last one by name) but
not opened by the labeller.

### What git holds and what is protected

| Files | In git | If lost |
| --- | --- | --- |
| `CollectedData_*.csv`, `CollectedData_*.h5`, `config.yaml` | yes | cannot be made again except from git |
| `sourcedata/trackers/dlc/frame_lists/<sub>_<ses>.json` | yes | frame numbers extracted per recording |
| `retrain_frames/<sub>_<ses>/*.png` | no (two files excepted) | extract again, below |
| `labeled-data/*/*.png` | no | extract again or link again, below |

Do not delete `retrain_frames/` or the images under `labeled-data/` (rule in
`CLAUDE.md`). Extracting them again means downloading about 140 MB of video per
recording. The images are in the checkout in which they were extracted; a new clone or a
git worktree does not have them. Copies are kept in the backup folder named in
`CLAUDE.md`; look there first.

### Restoring the images

The frame numbers are in git, and extraction with OpenCV gives the same image each time:
images extracted again were identical to the originals by MD5.

1. Extract every frame listed in `sourcedata/trackers/dlc/frame_lists/` into `retrain_frames/`. The
   lists include all 985 labelled frames. Existing images are left alone.

   ```bash
   PYTHONPATH=src results/venv-qc/bin/python scripts/labelling/restore_retrain_pngs.py
   ```

2. Open the labeller once and leave it with `q`. While it builds its menu it links the
   images into `labeled-data/`, and replaces links that point to another recording.

   ```bash
   uv run --script scripts/labelling/interactive_label.py
   ```

`scripts/labelling/restore_labeled_pngs.py` starts from the label files instead and does both steps
at once, but **it takes the wrong video for 20220804_13_52_02_1117646**. It finds the
recording by date and animal, and that animal was recorded twice on 2022-08-04, so the
images would come from the recording of 11:21. Use it only when that folder needs no
images. The script of step 1 extracts from the correct video but links both recordings
into one folder, which step 2 corrects.

Neither script changes a label file. Restore the images before uploading labels: training
needs them on S3.

## Before labelling

**Environment.** Each labelling script names the packages it needs in its first lines,
and `uv run --script` keeps a separate environment for it. Nothing has to be installed.
The first start of the labeller downloads DeepLabCut and napari. Run the scripts from the
repository root on the Mac, in the checkout that has the images.

**Branch.** The labeller commits the label files by itself, on whatever branch is checked
out. `main` is protected, so make a branch first and open a pull request afterwards. The
commit takes everything that is staged, so stage nothing else before you start.

```bash
git switch -c feat/dlc-labels
```

## Choosing frames

Take most frames from the recordings with the worst tracking: `reports/qc/qc-tracking.html`
lists the recordings worst first and shows frames. Mix the conditions: lights on and off,
near walls and in open corridor, turning, running and still.

**By appearance.** The camera frames of a recording are grouped by how they look, and one
frame is taken from each group that has no labelled frame yet.

```bash
uv run --script scripts/labelling/build_pca_cache.py                                             # once
uv run --script scripts/labelling/select_frames_image_clustering.py --per-session 50 --dry-run
uv run --script scripts/labelling/select_frames_image_clustering.py --per-session 50
```

`--per-session` is the total per recording, counting the frames already listed in
`sourcedata/trackers/dlc/frame_lists/`. The lists hold 40 to 50 frames each, so the default of 30
selects nothing. `--session <exp_id>` limits it to one recording.

**By hand.** Give the recording and the camera frame numbers:

```bash
uv run --script scripts/labelling/prepare_retrain_frames.py sub-XXXXX/ses-YYYYMMDDTHHMMSS 606 2093 8793
```

It downloads the video (with the `aws` command), extracts the frames, copies them into
`labeled-data/` and opens the labeller for that recording. A row of a pose file is not a
camera frame number: take the entry of that row in
`hm2p.pose.video_frames.source_frames(n_rows, 100)`. The script writes
`sourcedata/trackers/dlc/frame_lists/<sub>_<ses>.json` with the new frames only and **replaces the
earlier list**. Put the earlier frame numbers back from git before you commit.

**By tracking quality: do not use until it is corrected.**
`scripts/labelling/select_labelling_frames.py --extra 10` scores each row of the pose file by low
confidence, jumps and unusual posture. Two faults in it, found by reading the code on
2027-01-02:

- It uses the row number of the pose file (30 fps) as the frame number of the camera
  video (about 100 fps). The image it saves is not the scored frame: it was taken at
  about a third of the time of that frame.
- It reads the first fine-tuned pose file in the folder. Promotion leaves the files of
  earlier models there, so this need not be the model in use.

The selection scripts find the folder in `labeled-data/` by date and animal. For the two
recordings of 2022-08-04 the images may be linked into the wrong folder; opening the
labeller corrects the links.

## Labelling

### Where to click

Labels follow the SuperAnimal TopViewMouse convention: the centre of each body part, not
its edge.

| Keypoint | Where to click |
| --- | --- |
| `nose_tip` | Tip of the snout |
| `left_ear` | Centre of the mouse's anatomical left ear (on the left of the image when the nose points up) |
| `right_ear` | Centre of the right ear |
| `head_midpoint` | Rear edge of the 2P headstage base, on the midline; the most reliably visible point |
| `neck` | Base of the skull, between the ears and `mid_back` |
| `mid_back` | Midline of the back, just behind the shoulders |
| `mouse_center` | Geometric centre of the body |
| `tail_base` | Where the tail meets the body, not the tip of the tail |

- **Hidden but clear from the rest of the body: label it.** For example, if the nose is
  under the headstage but the ears and head midpoint make its position unambiguous, label
  it. The network then learns to place hidden points.
- **Ambiguous: leave it out.** For example a curled-up mouse whose body parts cannot be
  told apart.
- **Be consistent.** Place hidden parts the same way every time.
- **Walls are clear acrylic.** Label body parts seen through them.
- **Skip the whole frame** if the mouse is out of view or the image is very blurred.
  Frames without any label are left out of the training.

### Labelling in napari

```bash
uv run --script scripts/labelling/interactive_label.py
```

The menu lists every recording with its number of images and labels. Type a number to
open one, `a` to go through all of them, `q` to finish. In the napari window:

1. Choose the keypoint in the drop-down list, then the "add points" tool (the + in the
   layer controls), and click on the image. Repeat for all eight keypoints.
2. Move to the next frame with the slider at the bottom or the arrow keys.
3. Save with Ctrl+S or the save button, then close the window to return to the menu.

Zoom with the scroll wheel. Drag a point to move it; select it and press Delete to remove
it. Existing labels are loaded and can be edited.

The labeller commits only the two label files of each recording. Commit
`sourcedata/trackers/dlc/frame_lists/*.json` yourself. Before opening a recording it deletes a
`CollectedData_tristan.h5` that cannot be read or has the wrong layout, and DeepLabCut
makes a new one; look at the difference in git if it reports this.

### Checking the labels

```bash
uv run --script scripts/labelling/check_training_labels.py                 # every frame that fails a check
uv run --script scripts/labelling/check_training_labels.py --min-failed 2  # the clearest cases first
uv run --script scripts/labelling/render_labeled_frames.py --output-dir review_frames   # labels drawn on the images
```

The first script lists frames with exchanged ears, unusual ear distance or body length, a
head midpoint or neck in the wrong place, keypoints out of order along the body, or ears
at very different distances from the midline (`hm2p.pose.label_checks`). A listed frame is
one to look at, not necessarily an error: a curled or rearing mouse fails several checks.
It changes nothing; correct labels in napari.

Near-duplicates, optional:

```bash
uv run --script scripts/labelling/find_duplicate_labels.py --clusters 100          # frames that look alike
uv run --script scripts/labelling/find_similar_labels.py --max-dist 10 --dry-run   # frames with the same pose
```

The first needs the cache of `build_pca_cache.py` and saves pictures of the pairs to
`retrain_frames/_duplicates/`. The second compares the label positions. Do not use
`find_similar_labels.py --delete`: it removes images from `retrain_frames/` and labels
from the label files.

### Uploading the labels

```bash
uv run --script scripts/labelling/upload_dlc_labels.py --dry-run
uv run --script scripts/labelling/upload_dlc_labels.py
```

This copies `config.yaml` and `labeled-data/` to `dlc-retrain/`. The "labeled frames" it
prints are the images it finds, not the labels: a count of 0 means that the images are
missing. Files that were removed locally stay on S3.

## Training

Ask before any launch (`CLAUDE.md`), and use `--dry-run` first: it prints the start-up
script of the machine and starts nothing. Launches are made from the Mac.

```bash
PYTHONPATH=src results/venv-qc/bin/python scripts/aws/launch_dlc_finetune_ec2.py --train-only \
    --run-id <run-id> --test-sessions <exp_id> <exp_id> <exp_id> <exp_id> --dry-run
```

| Option | Default | Meaning |
| --- | --- | --- |
| `--run-id` | none, required | name of the run; a run id can be trained once |
| `--test-sessions` | four chosen by the script | recordings held out (`exp_id`) |
| `--epochs` | 200 | the learning rate falls tenfold at epochs 160 and 190 (80 and 110 up to 120 epochs) |
| `--lr` | 5e-5 | learning rate before the first fall |
| `--branch` | `main` | branch of the GitHub repository that the machine clones |
| `--instance-type` | `g5.2xlarge` | 120 GB disk |
| `--max-hours` | 12 | the machine shuts down after this time in any case |
| `--part` | `train`, `infer` or `eval` | name of the log folder of this machine; no `/` |

- **Code that is not on GitHub does not run.** Push the branch first and name it if the
  code is not on `main`.
- **Without `--train-only` the same machine goes on to run the network on all videos.**
- **Weights are uploaded only after training and scoring have finished.** A training run
  stopped by the time limit leaves no weights on S3.

### Settings

They are in `scripts/pipeline/run_dlc_retrain.py` and `hm2p.pose.dlc_finetune`; DeepLabCut's own
file for a run is `pytorch_config.yaml` under `models/` of the run.

- **Start.** SuperAnimal-TopViewMouse HRNet-W32 weights, output layer included. Batch
  size 8, batch-normalisation statistics fixed.
- **Location refinement is on.** The network finds keypoints on a grid of 4 px (about
  3 mm); refinement adds the offset within the grid cell (Insafutdinov et al. 2016;
  Mathis et al. 2018). Before December 2026 it was off, and all positions were multiples
  of 4 px.
- **Learning rate.** It is written where DeepLabCut reads it (`runner.optimizer`). Values
  under `train_settings` are ignored; before December 2026 a rate of 5e-5 was given there
  and the default of 1e-5 was used.
- **No memory replay and no detector.** Memory replay (Ye et al. 2024) adds the
  SuperAnimal network's own predictions for unlabelled keypoints. Earlier runs asked for
  it without effect, because DeepLabCut needs bounding boxes for it that this type of
  network does not give.
- **Changes to the training images.** Rotation up to 30°, scale 0.7 to 1.3, shift, noise,
  motion blur, and brightness (15 %) and contrast (10 %) in half of them. Images are not
  mirrored, which would exchange the ears.

DeepLabCut is pinned to 3.0.3 because `hm2p.pose.dlc_finetune` replaces functions inside
it. Test those changes before raising the version.

### Recordings held out

Whole recordings are held out, because neighbouring frames of one recording are alike. If
none are named, the script takes the four recordings (`primary_exp` 1, `exclude` 0) whose
mix of postures is closest to that of all labelled frames. That choice depends on the
labels and on the session sheet, so **name the same recordings to compare two runs**.

DeepLabCut scores the held-out frames every 10 epochs and keeps the best snapshot by that
score. The held-out recordings have therefore also chosen the snapshot, and their error
may be lower than the error on a new recording.

## The GPU machine

What the start-up script does (`scripts/aws/ec2_utils.py`):

1. Starts the time limit, and a status file that is written every minute.
2. Installs PyTorch from the CUDA index, then `deeplabcut==3.0.3`, then PyTorch from the
   CUDA index again in case DeepLabCut replaced it with the CPU version.
3. Tests CUDA with a tensor. If that fails the machine shuts down.
4. Starts the GPU log (every 30 s) and the watchdog: when the GPU shows 0 % in 60
   readings in a row (30 min) during processing, the machine shuts down, because
   DeepLabCut is then probably running on the CPU.
5. Clones the repository and runs `scripts/pipeline/run_dlc_retrain.py`.

The watchdog is active from the start of the training to the start of the scoring, and
from the first video to the end of the run. The machine terminates on shutdown, so no
stopped machine or disk is left. It uses S3 through the instance profile `hm2p-ec2-role`;
the start-up script holds no credentials. `HF_HUB_DISABLE_XET=1` is set because downloads
of the SuperAnimal weights hung in `ap-southeast-2` without it.

### Monitoring

```bash
PYTHONPATH=src results/venv-qc/bin/python scripts/aws/launch_dlc_finetune_ec2.py --status
PYTHONPATH=src results/venv-qc/bin/python scripts/aws/launch_dlc_finetune_ec2.py --progress \
    --run-id <run-id> --part train
PYTHONPATH=src results/venv-qc/bin/python scripts/aws/launch_dlc_finetune_ec2.py --terminate <instance-id>
```

`--status` lists the running machines with their run and part. Files in
`dlc-retrain/runs/<run-id>/logs/<part>/`:

| File | Content | Written |
| --- | --- | --- |
| `_retrain_progress.json` | current step; for videos the numbers done and failed | at each step |
| `_gpu_run_log.txt` | full log | every 5 min and at the end |
| `_gpu_monitor.csv` | GPU load, memory, temperature | every 5 min and at the end |
| `_heartbeat.json` | uptime, load, free disk and memory | every minute |
| `_diagnostics.log` | what the Python process is doing, for a run that hangs | every minute |
| `_inference_errors.json` | errors per recording; an empty list if none | after the videos |

### Troubleshooting

- **The log says "GPU utilization 0%".** DeepLabCut ran on the CPU, or a download hung.
  The log should contain `CUDA tensor test: OK`; `_diagnostics.log` shows where the
  process was.
- **Stopped at the time limit.** For videos, start again with the same run id and
  `--infer-only --sessions …` for the missing recordings. For training, use a new run id
  or the same one if nothing is under its `models/`, with a higher `--max-hours`.
- **The launcher stops.** "no labels on S3": run `upload_dlc_labels.py`. "already
  trained": use another run id. "instance profile … not found": the AWS identity cannot
  read IAM ([runbook.md](runbook.md), section 4.3).
- **Two warnings need no action** (both are in the log of the run in use):
  `default_net_type was 'resnet_50'; rewriting to 'hrnet_w32'`, and
  `data.train.input_size = None; expected [256, 256]`. That run was trained on crops of
  448 × 448 px.
- **When changing the training code.** DeepLabCut's example
  `testscript_superanimal_transfer_learning.py` uses arguments that `train_network` no
  longer has since version 3.0, and `video_inference_superanimal(..., video_adapt=True)`
  fails on folder paths (DeepLabCut issue #2742).

## Running the network on the videos

```bash
PYTHONPATH=src results/venv-qc/bin/python scripts/aws/launch_dlc_finetune_ec2.py --infer-only \
    --run-id <run-id> --dry-run
```

To split the work over machines, start each with its own `--part infer-1`, `infer-2`, …
and its own `--sessions <exp_id> …`. All 26 recordings are run, whatever their flags in
the session sheet.

- A recording that has any file under `pose/` of the run is left out, so an interrupted
  run can be continued. A recording whose upload was cut off also counts as done.
- A recording that fails does not stop the others; the script then ends with exit code 1.
  Read `_inference_errors.json`.
- `config.yaml` is read from `dlc-retrain/` as it is at that time, not from the run. Do
  not change the keypoints between training and this step.

### Frame rate

Each overhead video (about 100 fps) is converted with `ffmpeg -r 30`, and the network
runs on the copy. A video that cannot be converted fails.

- **Frame `i` of the copy is not camera frame `i × 100 / 30`.** ffmpeg does not spread
  the kept frames evenly; the difference is about four camera frames (40 ms). Use
  `hm2p.pose.video_frames` to map frames and times.
- **These settings assume 30 fps** and have to be changed with the frame rate:
  `POSE_VIDEO_FPS` in `hm2p.pose.video_frames`, and in `hm2p.kinematics.compute` the
  median filter of the positions (`median_filter_dataset`, 3 frames, about 100 ms; keep
  `window = round(0.1 * fps)`) and the two filters of head direction
  (`_unwrap_and_smooth`, 5 frames each).

## Comparing models

Compare a new run with the model in use before promoting it. No pass criterion is written
down, and no committed script makes the whole comparison.

**1. Error on the held-out recordings.** Train the new run with the four recordings held
out that are listed under "Overview". The training machine writes:

| File in the run | Content |
| --- | --- |
| `models/_per_bodypart_eval.json` | error of every labelled keypoint, per frame, and a summary per keypoint |
| `_eval_results.json`, `models/eval/*.csv` | DeepLabCut's own scores, training and held-out frames apart |

- **The summary under `bodyparts` includes the training frames.** In the run in use the
  median over its training frames is 1.2 px, against 2.7 px on the held-out frames. Use
  the entries of `per_frame` with `split` equal to `"test"`;
  `hm2p.qc.tracking.heldout_errors` does this, and the tracking page shows the result for
  the model in use.
- **Do not run `--eval-only` on a run whose scores you need.** It does not load the
  division into training and held-out frames, so it marks every frame `unknown`, and it
  writes over `_per_bodypart_eval.json`.

**2. The pose files of all 26 recordings.** Few recordings have held-out labels, so
compare the new files with those in use. In December 2026 this was done per recording for
the number of frames, missing coordinates, the distance between old and new positions,
the share of frames below likelihood 0.5, jumps of more than 30 px, and keypoints far
from the rest of the body.

The scripts of that comparison (`score_pose.py`, `compare_heldout.py`, `check_pose.py`)
are only in `results/dlc-retrain-2026-12-26/`, not in git. `score_pose.py` also scores
pose files against the labels; it matches a labelled camera frame to the pose frame made
from it or from a frame next to it, and leaves the others out.

**Errors reported before December 2026 are too large.** The scripts of that time (removed
since) mapped camera frames to pose frames with `i × 30 / 100`, which is wrong by about four
camera frames, so part of the error they reported is movement of the mouse.

## Promoting a run

```bash
PYTHONPATH=src results/venv-qc/bin/python scripts/pipeline/promote_finetuned_pose.py --run-id <run-id> --dry-run
PYTHONPATH=src results/venv-qc/bin/python scripts/pipeline/promote_finetuned_pose.py --run-id <run-id>
```

The script stops without writing unless every recording of `metadata/imaging/experiments.csv` has
exactly one `.h5` file in the run and all were made by one network. It then copies the
files to `pose/{sub}/{ses}/` and declares the model (next section).

- The files of earlier models stay in `pose/` beside the new ones.
- A file is replaced only if the new one has the same name, that is, if the best snapshot
  of both runs has the same number. The bucket keeps the earlier version of the object.
- **Promotion puts every later file out of date** until the stages under "What to run
  again" have been run.

## The model in use

One file names the model for the whole project: `s3://hm2p-derivatives/dlc-champion.json`.
It is written by `promote_finetuned_pose.py` through `scripts/pipeline/declare_dlc_champion.py`.
Training does not write it.

| Field | Content |
| --- | --- |
| `champion_id` | `dlc-{YYYYMMDD}-{network}-snap{N}`, for example `dlc-20261227-hrnetw32-snap180` |
| `model_name`, `architecture`, `snapshot` | read from the names of the pose files |
| `training_run_id` | the run id |
| `training_s3_prefix` | folder of the weights and scores; the tracking page reads the scores there |
| `promoted_at`, `training_date` | time and date of the declaration, UTC (`training_date` is not the date of training) |
| `promoted_by_git_sha`, `promoted_by_ec2_instance` | commit of the checkout; machine, or `unknown` on the Mac |
| `notes`, `note` | text from the script (`Run <run-id>`); text given by hand with `--note` |

The previous file is copied to `dlc-champion-history/<its champion_id>.json`, and a line
(time, id, machine, commit) is added to `dlc-champion-history/promotions.log`.

**The date in the id is the date of the declaration**, not of training. Declaring the same
model again on another day gives a new id, and every file made with the earlier id then
counts as out of date. `declare_dlc_champion.py` can be run by hand, for example to add a
note; `--dry-run` shows the id first.

**Choosing the pose file.** Code that reads pose files takes the one of the model in use
with `select_champion_h5_s3` or `select_champion_h5` (`hm2p.pose.select`). They compare
only the snapshot number in the id with the one in the file name, and raise
`ChampionMismatchError` if no file fits. `select_best_dlc_h5` and
`select_best_dlc_h5_s3` are older functions with fallbacks; do not use them in new code.

### Going back to an earlier model

No procedure has been tried. What the code gives:

- An earlier run under `dlc-retrain/runs/` can be promoted again with
  `promote_finetuned_pose.py`.
- A model from before December 2026 has no such folder. Its pose files are still in
  `pose/` unless a later run had the same snapshot number. It can be declared with the
  values from `dlc-champion-history/`:

  ```bash
  PYTHONPATH=src results/venv-qc/bin/python scripts/pipeline/declare_dlc_champion.py \
      --model-name <model_name> --architecture HrnetW32 --snapshot <N> \
      --training-run-id <training_run_id> --training-s3-prefix <training_s3_prefix> \
      --note "<reason>" --dry-run
  ```

  `--training-s3-prefix` defaults to `dlc-retrain/models/`, the folder used before
  December 2026.
- Either way the model gets a new id with the date of that day, so all later stages have
  to be run again, also where files made with that model still exist.

## How files record the model

Every file made from pose data carries the id of the model it was made with,
`dlc_champion_id`.

| File | Written by | Where the id comes from |
| --- | --- | --- |
| `kinematics.h5` | stage 3 | `dlc-champion.json`, after the pose file was chosen by it |
| `syllables.provenance.json` | stage 3b | `dlc-champion.json` |
| `sync.h5` | stage 5 | copied from `kinematics.h5`, also into files with a `FAILED_*` status |
| `analysis.h5` | stage 6 | copied from `sync.h5` |
| `results/qc/videos/tracking-<exp_id>.provenance.json` | `render_tracking_qc_videos.py` | `dlc-champion.json` of the local mirror |

In the three HDF5 files it is an attribute of the root, beside `dlc_model_name` and
`dlc_snapshot`. `timestamps.h5`, `ca_extraction/` and `ca.h5` do not depend on the pose
and have no such attribute.

### Recognising a stale file

A file is stale when its `dlc_champion_id` differs from the `champion_id` in
`dlc-champion.json`. Use `hm2p.pose.select.is_session_current(attrs, champion)` and do
not write the comparison again. It takes the attributes of the file and the content of
`dlc-champion.json`, and returns `(is_current, reason)`. A file without an id, with the id
`"unknown"` or with another id is not current. If no model is declared there is nothing to
compare with, and every file counts as current.

Stale files are not deleted or hidden; the next run of the stage writes over them. What
the code does with them:

| Step | Behaviour |
| --- | --- |
| Stage 3 | a recording without a pose file of the model in use ends in an error |
| Stage 3b | such a recording is left out of the fit with an error in the log; the fit goes on with the others |
| Stage 5 | refuses a `kinematics.h5` of another model; does not compare the syllables |
| Stage 6 | does not compare; copies the id |
| `render_tracking_qc_videos.py` | refuses a recording whose `kinematics.h5` is of another model |
| QC pages | tracking, movement, behaviour and syllables show the state per recording |
| Main findings | only `scripts/main_findings/hd_precision/compute.py` compares |

## What to run again

After a promotion: stages 3, 3b, 5 and 6 for all 26 recordings, the annotated videos, the
QC pages and the main findings page. Stage 4 does not depend on the pose. The order is in
[runbook.md](runbook.md), section 5.10, and the commands in sections 5.5 to 7. Then update
"The run in use" in this document and section 2 of the runbook.

## Scripts that are not the current path

`label_frames.py` is an earlier labelling window; `interactive_label.py` is the one in use.
The launchers of March and April 2026, which ran without fine-tuning and wrote straight into
`pose/`, and the promotion script that wrote `promoted.json` files are removed (section 9 of
the [runbook](runbook.md)).

## References

- Mathis A, Mamidanna P, Cury KM, et al. 2018. "DeepLabCut: markerless pose estimation of
  user-defined body parts with deep learning." *Nature Neuroscience* 21:1281–1289.
  doi:[10.1038/s41593-018-0209-y](https://doi.org/10.1038/s41593-018-0209-y).
  Code: <https://github.com/DeepLabCut/DeepLabCut>.
- Ye S, Filippova A, Lauer J, Schneider S, Vidal M, Qiu T, Mathis A, Mathis MW. 2024.
  "SuperAnimal pretrained pose estimation models for behavioral analysis." *Nature
  Communications* 15:5165.
  doi:[10.1038/s41467-024-48792-2](https://doi.org/10.1038/s41467-024-48792-2).
  Code: <https://github.com/DeepLabCut/DeepLabCut>. Weights:
  [SuperAnimal-TopViewMouse on HuggingFace](https://huggingface.co/mwmathis/DeepLabCutModelZoo-SuperAnimal-TopViewMouse).
- Insafutdinov E, et al. 2016. "DeeperCut: A Deeper, Stronger, and Faster Multi-Person
  Pose Estimation Model." *ECCV 2016*.
  doi:[10.1007/978-3-319-46466-4_3](https://doi.org/10.1007/978-3-319-46466-4_3).
