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

**Which Python.** On the Mac, use the labelling environment `~/.venv-hm2p`, not
`uv run`: the repository's `.venv` belongs to the devcontainer and `uv run` on
the Mac would rebuild it. The commands in steps 1 to 5 are for the Mac, run from
the repository root:

```bash
export PYTHONPATH=src
PY=~/.venv-hm2p/bin/python
```

**Install the labelling window** (once). On 2026-12-25 this environment had
neither DeepLabCut nor napari, so the labeller does not start until this is
done:

```bash
uv pip install --pre "deeplabcut[gui]" --python ~/.venv-hm2p/bin/python
```

**Work on a branch.** The interactive labeller commits the label files to git by
itself, on whatever branch is checked out. `main` is protected, so make a branch
first and open a pull request afterwards. (The script's closing message suggests
`git push origin main`; that does not work.)

```bash
git switch -c feat/dlc-labels
```

**Do not let a crash cost labels.** `scripts/prepare_retrain_frames.py` opens the
labelling window itself, and while it is open it moves the label folders of all
other recordings to `/tmp/dlc-label-stash`, first deleting any folder of the same
name there. If it is interrupted, move those folders back before anything else;
macOS clears `/tmp`. `scripts/interactive_label.py` does not move folders and is
the one to use.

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
  `docs/qc/qc-tracking.html` lists the recordings worst first and shows frames.
- Mix the conditions: lights on and off, near walls and in open corridor,
  turning, running and still.
- After retraining, look at the tracking page again and add frames where it is
  still poor.

## Step 1: Select frames

Both scripts read from S3, skip frames that look like ones already labelled, and
only print their choice with `--dry-run`.

**By tracking quality** (the frames the current model finds hardest):

```bash
$PY scripts/select_labelling_frames.py --extra 10 --dry-run   # 10 more per recording
$PY scripts/select_labelling_frames.py --extra 10
```

Every frame is scored by low confidence, jumps from frame to frame, and unusual
posture. All keypoints count the same unless `--bodypart-weights
nose_tip:3,left_ear:2` is given. Chosen frames are at least 30 frames apart
(`--min-spacing`) and differ in place and pose. `--session <exp_id>` limits it
to one recording.

**By appearance** (to cover what the videos look like):

```bash
$PY scripts/build_pca_cache.py                                             # once
$PY scripts/select_frames_image_clustering.py --per-session 30 --dry-run   # up to 30 in total per recording
$PY scripts/select_frames_image_clustering.py --per-session 30
```

The video frames are grouped by appearance; frames are taken from groups that
have no labelled frame yet.

Both save the images to `retrain_frames/`. To extract frames you have picked
yourself, `scripts/prepare_retrain_frames.py sub-XXXXX/ses-YYYYMMDDTHHMMSS 606
2093 8793` also writes `metadata/retrain_frames/<session>.json`; read the warning
above first.

## Step 2: Label

```bash
$PY scripts/interactive_label.py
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
$PY scripts/check_training_labels.py                 # every frame that fails a check
$PY scripts/check_training_labels.py --min-failed 2  # the clearest cases first
```

It lists frames with exchanged ears, unusual ear distance or body length, a head
midpoint or neck in the wrong place, keypoints out of order along the body, or
ears at very different distances from the midline (`hm2p.pose.label_checks`). A
listed frame is one to look at, not necessarily an error: a curled or rearing
mouse fails several checks. It changes nothing; correct labels in step 2.

To look at all labels drawn on their frames:

```bash
$PY scripts/render_labeled_frames.py --output-dir review_frames
```

## Step 4: Look for near-duplicates (optional)

```bash
$PY scripts/find_duplicate_labels.py --clusters 100              # frames that look alike
$PY scripts/find_similar_labels.py --max-dist 10 --dry-run       # frames with the same pose
```

The first groups the video frames by appearance into 100 groups; two labelled
frames in one group are probably redundant, and pictures of the pairs are saved
to `retrain_frames/_duplicates/`. The second compares the label positions.
`find_similar_labels.py --delete` removes images and labels; do not use it
without a copy of the label files.

## Step 5: Upload the labels and retrain

```bash
$PY scripts/upload_dlc_labels.py --dry-run   # check first
$PY scripts/upload_dlc_labels.py             # upload to S3

# Launch GPU retraining on EC2, then inference on all 26 sessions.
# Read "Pipeline dependency" below first: every later stage has to be re-run.
$PY scripts/launch_dlc_finetune_ec2.py
```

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
~/.venv-hm2p/bin/python scripts/restore_labeled_pngs.py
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

## SuperAnimal fine-tuning (memory-replay path)

`scripts/run_dlc_retrain.py --sa-finetune` runs an alternative training
path that warm-starts from the SuperAnimal-TopViewMouse HRNet-W32 release
weights via DeepLabCut's
`build_weight_init` + `create_training_dataset(weight_init=...)` API.
The legacy ImageNet HRNet path (`--sa-finetune` not set) remains the
default; SA fine-tuning is opt-in.

### Method

> Ye S, Filippova A, Lauer J, Schneider S, Vidal M, Qiu T, Mathis A,
> Mathis MW. 2024. "SuperAnimal pretrained pose estimation models for
> behavioral analysis." *Nature Communications* 15:5165.
> doi:[10.1038/s41467-024-48792-2](https://doi.org/10.1038/s41467-024-48792-2).
> Code: https://github.com/DeepLabCut/DeepLabCut.
> Weights: [SuperAnimal-TopViewMouse on HuggingFace](https://huggingface.co/mwmathis/DeepLabCutModelZoo-SuperAnimal-TopViewMouse).

The memory-replay protocol uses the SA model's own zero-shot predictions
(confidence > 0.7) as pseudo-labels for the SA-TVM channels we did not
label. This prevents catastrophic forgetting of those channels and lets
the encoder + decoder keep learning from the full 27-channel signal
while we train only on the 8 channels we care about (Ye 2024 Methods
§"Memory replay fine tuning"; Fig. 1d).

### When to use it

Use `--sa-finetune` when expecting better OOD generalisation (small
high-curvature keypoints like nose, ambiguous boundary keypoints like
tail). The legacy ImageNet path stays competitive once enough labels
exist; the SA path's relative gain shrinks with data per Ye 2024
Tables S3-S4. Both shuffles can coexist on the same DLC project — the
SA path lives on a parallel shuffle, so the legacy snap-110 stays in
place until the operator promotes the SA model.

### Operating procedure

```bash
# Step 0 — sanity (run once on EC2):
uv run python -c "
import dlclibrary
print(dlclibrary.list_available_models())
print(dlclibrary.list_available_detectors())
"

# Step 1 — labels already on S3 (no change to existing flow).
uv run python scripts/upload_dlc_labels.py

# Step 2 — launch SA fine-tune. Defaults: 120 epochs, batch_size 8,
# lr 5e-5, frozen BN. EBS root volume bumps to 120 GB.
uv run python scripts/launch_dlc_finetune_ec2.py --sa-finetune

# Step 3 — after the EC2 run self-terminates and pose-finetuned/
# lands on S3, run the comparison locally:
uv run python scripts/compare_models.py \
    --baseline-id  dlc-20260430-hrnetw32-snap110 \
    --candidate-id <new id; from dlc-champion.json> \
    --labels-dir   sourcedata/trackers/dlc/hm2p-retrain-tristan-2026-03-20/labeled-data/ \
    --output       verdict.json --upload-s3

# Exit code: 0 = passes the v2 §4.6 promotion gate, keep the new
# champion. 2 = gate failed; roll back via declare_dlc_champion.py
# with the previous champion's identifiers (the prior manifest is
# archived under dlc-champion-history/).
```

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
