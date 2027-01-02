# DLC Retraining Workflow

Guide for manually labelling frames and retraining the DLC pose model.

## Overview

The hm2p project uses DeepLabCut's SuperAnimal TopViewMouse model for pose
estimation. When tracking quality is poor for certain sessions, the model can
be fine-tuned on manually labelled frames. This document covers the full
workflow from frame selection to retraining.

## Bodyparts

8 bodyparts are labelled and tracked:

| Bodypart | SuperAnimal | Purpose |
|---|---|---|
| `nose_tip` | `nose` | HD estimate (nose→neck midline), exploration |
| `left_ear` | `left_ear` | Primary HD (ear vector perpendicular) |
| `right_ear` | `right_ear` | Primary HD (ear vector perpendicular) |
| `head_midpoint` | *(custom)* | Skull reference (rigid, high-contrast 2P headstage) |
| `neck` | `neck` | HD fallback (nose→neck axis), head-body dissociation |
| `mid_back` | `mid_back` | Dorsal midline just behind shoulders |
| `mouse_center` | `mouse_center` | Geometric centre of body, position/speed |
| `tail_base` | `tail_base` | Body orientation |

5 head keypoints (nose, ears, head_midpoint, neck) enable robust HD fusion
with confidence-weighted fallback when individual points are occluded.

**`head_midpoint` is SuperAnimal-TopViewMouse keypoint #26.** Earlier
versions of this doc said `head_midpoint` had "no SuperAnimal equivalent" —
that was incorrect. The SA-TVM model is trained on TopViewMouse-5K which
includes the MausHaus dataset (head-mounted-cable mice), so the SA model
has seen this exact keypoint. The `SuperAnimalConversionTables` block in
`config.yaml` carries the identity-to-identity mapping for all 8 project
bodyparts:

| Project bodypart | SA-TVM index | Notes |
|---|---|---|
| `nose_tip` | 0 | |
| `left_ear` | 1 | |
| `right_ear` | 2 | |
| `head_midpoint` | 26 | Maps to SA-TVM `head_midpoint` (MausHaus origin). |
| `neck` | 7 | |
| `mid_back` | 8 | |
| `mouse_center` | 9 | |
| `tail_base` | 13 | |

This identity-mapping enables the SuperAnimal memory-replay fine-tune path
(`scripts/run_dlc_retrain.py --sa-finetune`) to warm-start from SA-TVM
weights for every bodypart, including `head_midpoint`.

## Before you start

**How to run the scripts.** Each labelling script names the packages it needs in
its first lines, and `uv run --script` keeps a separate environment for it. Nothing
has to be installed or activated beforehand. The first run of the labeller downloads
DeepLabCut and napari (a few minutes). Run everything from the repository root on
the Mac:

```bash
uv run --script scripts/interactive_label.py
```

Until November 2026 these scripts used the shared environment `~/.venv-hm2p`. The
shell setting `UV_PROJECT_ENVIRONMENT` pointed every uv project on the Mac at it, and
a run of another project rebuilt it without DeepLabCut and napari. The scripts no
longer use it.

**Work on a branch.** The interactive labeller commits the label files to git by
itself, on whatever branch is checked out. `main` is protected, so make a branch
first and open a pull request afterwards. (The script's closing message suggests
`git push origin main`; that does not work.)

```bash
git switch -c feat/dlc-labels
```

## Labelling conventions

Labels follow the **SuperAnimal TopViewMouse** convention. Label the **centre**
of each body part, not its edge.

| Keypoint | Where to click |
|---|---|
| `nose_tip` | Tip of the snout |
| `left_ear` | Centre of the mouse's anatomical left ear (on the left of the image when the nose points up) |
| `right_ear` | Centre of the right ear |
| `head_midpoint` | Rear edge of the 2P headstage base, on the midline; the most reliably visible point |
| `neck` | Base of the skull, between the ears and `mid_back` |
| `mid_back` | Midline of the back, just behind the shoulders |
| `mouse_center` | Geometric centre of the body |
| `tail_base` | Where the tail meets the body, not the tip of the tail |

- **Hidden but clear from the rest of the body: label it.** For example, if the
  nose is under the headstage but the ears and head midpoint make its position
  unambiguous, label it. This teaches the model to predict through occlusion.
- **Ambiguous: leave it out.** For example a curled-up mouse whose body parts
  cannot be told apart.
- **Be consistent.** Guess hidden parts the same way every time.
- **Walls are clear acrylic.** Label body parts seen through them.
- **Skip the whole frame** if the mouse is out of view or the image is very
  blurred.

## How many frames, and which

- At least 50 frames from 3 to 5 recordings for a first retraining; 100 to 200
  from 5 to 10 recordings is better.
- Take most of them from the recordings with the worst tracking:
  `reports/qc/qc-tracking.html` lists the recordings worst first and shows frames.
- Mix the conditions: lights on and off, near walls and in open corridor,
  turning, running and still.
- After retraining, look at the tracking page again and add frames where it is
  still poor.

## Step 1: Select frames

Both scripts read from S3, skip frames that look like ones already labelled, and
only print their choice with `--dry-run`.

**By tracking quality** (the frames the current model finds hardest):

```bash
uv run --script scripts/select_labelling_frames.py --extra 10 --dry-run   # 10 more per recording
uv run --script scripts/select_labelling_frames.py --extra 10
```

Every frame is scored by low confidence, jumps from frame to frame, and unusual
posture. All keypoints count the same unless `--bodypart-weights
nose_tip:3,left_ear:2` is given. Chosen frames are at least 30 frames apart
(`--min-spacing`) and differ in place and pose. `--session <exp_id>` limits it
to one recording.

**By appearance** (to cover what the videos look like):

```bash
uv run --script scripts/build_pca_cache.py                                             # once
uv run --script scripts/select_frames_image_clustering.py --per-session 30 --dry-run   # up to 30 in total per recording
uv run --script scripts/select_frames_image_clustering.py --per-session 30
```

The video frames are grouped by appearance; frames are taken from groups that
have no labelled frame yet.

Both save the images to `retrain_frames/`. To extract frames you have picked
yourself, `scripts/prepare_retrain_frames.py sub-XXXXX/ses-YYYYMMDDTHHMMSS 606
2093 8793` also writes `metadata/retrain_frames/<session>.json` and opens the labeller
for that session.

## Step 2: Label

```bash
uv run --script scripts/interactive_label.py
```

The menu lists every recording with its number of frames and labels. Type a
number to open one, `a` to go through all of them, `q` to finish. In the napari
window:

1. Choose the keypoint in the drop-down list.
2. Choose the "add points" tool (the + in the layer controls) and click on the
   image.
3. Repeat for all 8 keypoints.
4. Move to the next frame with the slider at the bottom or the arrow keys.
5. Save with Ctrl+S or the save button, then close the window to return to the
   menu.

Zoom with the scroll wheel. Drag a point to move it; select it and press Delete
to remove it. Existing labels are loaded and can be edited.

Labels are saved as:

```
sourcedata/trackers/dlc/hm2p-retrain-<experimenter>-<date>/
  config.yaml
  labeled-data/<video_stem>/
    CollectedData_<experimenter>.csv   # <-- human annotations
    CollectedData_<experimenter>.h5    # <-- human annotations
    frame_000606.png                   # <-- regenerable, not in git
    frame_002093.png
    ...
```

## Step 3: Check the labels

```bash
uv run --script scripts/check_training_labels.py                 # every frame that fails a check
uv run --script scripts/check_training_labels.py --min-failed 2  # the clearest cases first
```

It lists frames with exchanged ears, unusual ear distance or body length, a head
midpoint or neck in the wrong place, keypoints out of order along the body, or
ears at very different distances from the midline (`hm2p.pose.label_checks`). A
listed frame is one to look at, not necessarily an error: a curled or rearing
mouse fails several checks. It changes nothing; correct labels in step 2.

To look at all labels drawn on their frames:

```bash
uv run --script scripts/render_labeled_frames.py --output-dir review_frames
```

## Step 4: Look for near-duplicates (optional)

```bash
uv run --script scripts/find_duplicate_labels.py --clusters 100              # frames that look alike
uv run --script scripts/find_similar_labels.py --max-dist 10 --dry-run       # frames with the same pose
```

The first groups the video frames by appearance into 100 groups; two labelled
frames in one group are probably redundant, and pictures of the pairs are saved
to `retrain_frames/_duplicates/`. The second compares the label positions.
`find_similar_labels.py --delete` removes images and labels; do not use it
without a copy of the label files.

## Step 5: Upload the labels and retrain

```bash
uv run --script scripts/upload_dlc_labels.py --dry-run   # check first
uv run --script scripts/upload_dlc_labels.py             # upload to S3

```

Then train and run the network as described under "SuperAnimal fine-tuning". Read
"Pipeline dependency" below first: every later stage has to be re-run.

## Version control strategy

### What is tracked in git (small, irreplaceable)

| File | Why |
|---|---|
| `metadata/retrain_frames/*.json` | Frame indices + session + video name |
| `sourcedata/trackers/dlc/hm2p-retrain-*/config.yaml` | DLC project config, bodypart definitions |
| `sourcedata/trackers/dlc/hm2p-retrain-*/labeled-data/*/CollectedData_*.csv` | Human annotations (x,y coords per bodypart per frame) |
| `sourcedata/trackers/dlc/hm2p-retrain-*/labeled-data/*/CollectedData_*.h5` | Human annotations (binary format) |

### What is NOT in git (large, regenerable)

| File | How to regenerate |
|---|---|
| `retrain_frames/*.png` | `prepare_retrain_frames.py` re-extracts from S3 video + frame indices |
| `labeled-data/*/*.png` | Same PNGs, copied from `retrain_frames/` |

### Recovery procedure

If PNGs are lost (e.g. after a fresh clone), regenerate them:

```bash
# every labelled frame of every recording (reads the videos from S3)
uv run --script scripts/restore_labeled_pngs.py
```

This extracts the image of every frame named in the `CollectedData_*.h5` files
(from git) and links it into the DLC project's `labeled-data/` directory. It does
not change the label files.

**Verified:** Re-extracted PNGs are bit-for-bit identical to the originals
(same md5 hash). The frame extraction from mp4 via OpenCV is deterministic.

## Pipeline dependency

After retraining, DLC inference re-runs on all 26 sessions. This invalidates
all downstream stages:

```
DLC Training (Stage 2a) --> DLC Inference (Stage 2b) --> Kinematics (Stage 3) --> MoSeq (Stage 3b) --> Sync (Stage 5) --> Analysis (Stage 6)
```

Stage 4 (Calcium) is independent and does not need re-running.

## SuperAnimal fine-tuning

`scripts/run_dlc_retrain.py --sa-finetune` starts from the SuperAnimal-TopViewMouse
HRNet-W32 weights, output layer included, and trains on the labelled frames.

> Ye S, Filippova A, Lauer J, Schneider S, Vidal M, Qiu T, Mathis A,
> Mathis MW. 2024. "SuperAnimal pretrained pose estimation models for
> behavioral analysis." *Nature Communications* 15:5165.
> doi:[10.1038/s41467-024-48792-2](https://doi.org/10.1038/s41467-024-48792-2).
> Code: https://github.com/DeepLabCut/DeepLabCut.
> Weights: [SuperAnimal-TopViewMouse on HuggingFace](https://huggingface.co/mwmathis/DeepLabCutModelZoo-SuperAnimal-TopViewMouse).

Settings (`hm2p.pose.dlc_finetune`), changed on 2026-12-26:

- **Location refinement is on.** The network finds keypoints on a grid of 4 px (about
  3 mm); refinement adds the offset within the grid cell (Insafutdinov et al. 2016,
  doi:10.1007/978-3-319-46466-4_3; Mathis et al. 2018, doi:10.1038/s41593-018-0209-y).
  It was described before but never switched on, so all earlier positions are
  multiples of 4 px.
- **The learning rate is set where DeepLabCut reads it.** The 5e-5 given before was
  ignored and 1e-5 used.
- **No memory replay** (Ye et al. 2024). It had been requested but had no effect,
  because DeepLabCut needs bounding boxes for it that this network does not give.
- Images are not mirrored, which would exchange the ears.

### Procedure

```bash
# 1. Train on a GPU machine; hold out whole recordings for the test.
python scripts/launch_dlc_finetune_ec2.py --train-only --run-id 20261226-a \
    --test-sessions 20211028_11_25_50_1115465 20220408_15_01_57_1116663
# 2. Scores: dlc-retrain/runs/<run-id>/models/_per_bodypart_eval.json
# 3. Run the network on all 26 videos (can be split over machines with
#    --part infer-1 --sessions ...).
python scripts/launch_dlc_finetune_ec2.py --infer-only --run-id 20261226-a
# 4. Make these pose files the ones in use.
python scripts/promote_finetuned_pose.py --run-id 20261226-a --dry-run
python scripts/promote_finetuned_pose.py --run-id 20261226-a
# 5. Run stages 3, 3b, 5 and 6 again.
```

A run writes to `dlc-retrain/runs/<run-id>/` only. Nothing on S3 is deleted, and the
pose files in use change only in step 4.

Every launch prints the start-up script of the machine with `--dry-run` and starts
nothing. The machine clones the repository from GitHub at `--branch` (default `main`),
so push the branch first and name it if the code is not on `main`. On the Mac the
launcher and the promotion are run with
`PYTHONPATH=src results/venv-qc/bin/python` ([runbook.md](runbook.md), section 4.2).
The commands for step 5, and the QC videos and pages that follow, are in sections
5.5 to 5.9 and 6 of the runbook.

**The run in use.** The model `dlc-20261227-hrnetw32-snap180` is run
`20261226-locref-lr5e-5`: 200 epochs at learning rate 5e-5 on one g5.2xlarge (96 min),
four recordings held out (20211028_11_25_50_1115465, 20220408_15_01_57_1116663,
20221115_13_27_42_1118213, 20221116_14_31_12_1118320), from the branch
`feat/dlc-location-refinement`, which was merged afterwards. A second run with learning
rate 1e-5 was trained beside it and not promoted. The network was run on the videos by
three g5.xlarge machines, and the run was promoted on 2026-12-27. The two runs were
compared, and the new pose files checked against the earlier ones, with scripts that
are kept only in `results/dlc-retrain-2026-12-26/` (not in git).

**The id of the model carries the date of promotion**, not of training. Declaring the
same model again on another day gives a new id, and every file made with the earlier
id then counts as out of date.

### Notes from the plan of May 2026

The three sections below were written for the first fine-tuning plan and are kept
for the record. Since 2026-12-26 they are partly out of date:

- A run writes to `dlc-retrain/runs/<run-id>/` and no longer writes over `pose/`, so
  the archive step under "Follow-ups" is not needed before a run. Promotion replaces
  a pose file only when the new best snapshot has the same number as the one in use;
  earlier versions of the objects stay in the bucket.
- The annotated videos for QC are made by `scripts/render_tracking_qc_videos.py`,
  not `scripts/render_dlc_videos.py`.
- Pitfalls 2, 3 and 5 concern the detector and memory replay. The training in use
  has neither (`detector_name=None`, `memory_replay=False` in
  `scripts/run_dlc_retrain.py`).

### Recommended manual QC step

Before declaring a passed verdict final, render a labelled video for one
held-out dark-condition session under each model (baseline + candidate)
via `scripts/render_dlc_videos.py` and compare side-by-side. Architect
notes (open question #6) recommend this. There is no code-level enforcement.

### Follow-ups (not implemented this rollout)

- **Auto-archive baseline predictions** before the SA-finetune run
  overwrites `pose/{sub}/{ses}/*.h5`. Currently operator-driven:
  ```bash
  aws s3 sync s3://hm2p-derivatives/pose/ \
              s3://hm2p-derivatives/pose-archive/<baseline_champion_id>/
  ```
  Architect open-question #4: candidate for a follow-up commit so
  `compare_models.py --mode predict` can resolve the baseline prefix
  without operator action.
- **Pre-render two labelled videos** before promotion: out of scope
  for this rollout (architect open-question #2).

### Pitfalls (from architect §6 and Ye 2024 §"Discussion")

1. **256x256 input mismatch.** The SA-TVM HRNet was trained at 256x256
   crops. `_train_sa_finetune` warns (does not abort) when the SA
   shuffle's `pytorch_config.yaml` `data.train.input_size` differs.
2. **Detector name fallback.** `dlclibrary.list_available_detectors()`
   may list either `fasterrcnn_resnet50_fpn_v2` (DLC ≥ 3.0 default) or
   `fasterrcnn_resnet50_fpn`. The SA path probes both and picks the v2
   variant first.
3. **SA detector multi-animal-trained.** The SA detector was trained on
   TopViewMouse-5K which includes TriMouse (3-mouse occluded scenes).
   Top-down inference returns nothing if the detector returns no bbox.
   `probe_sa_detector_bbox_rate` (in `hm2p.pose.finetune`) flags this
   as a soft pre-flight — fewer than 90% bbox-positive frames should
   prompt re-training just the detector before the full SA fine-tune.
4. **80/20 vs 95/5 split.** The paper's tables are computed on 95/5;
   this project uses 80/20. Compare *relative gains* (SA vs ImageNet
   on the same hm2p holdout), not absolute RMSE against paper tables.
5. **Memory-replay backward cost is ~3×.** Wall-clock is still cheaper
   than 400-epoch ImageNet because epochs reduce 400 → 120, but
   per-iteration VRAM cost is higher. `g4dn.xlarge` (16 GB VRAM) at
   `batch_size=8` is sufficient. EBS root bumps to 120 GB.
6. **Stale DLC example script.**
   `examples/testscript_superanimal_transfer_learning.py` in the DLC
   repo uses pre-3.0 `superanimal_name=` / `superanimal_transfer_learning=`
   kwargs that no longer exist on `train_network`. Do not copy from it.
7. **DLC issue #2742.** `video_inference_superanimal(..., video_adapt=True)`
   fails on folder paths. The SA path uses `deeplabcut.analyze_videos`
   on individual file paths instead — same as the legacy ImageNet path.
