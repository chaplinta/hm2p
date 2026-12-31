# DLC Pipeline — Training (Stage 2a) and Inference (Stage 2b)

The procedure (label, train, run on the videos, promote) is in
[dlc-retraining.md](dlc-retraining.md) and, in short, in section 5.4 of
[runbook.md](runbook.md). This document describes the machine. It was checked
against `scripts/launch_dlc_finetune_ec2.py` and `scripts/ec2_utils.py` on
2026-12-31.

## Hard Requirements

1. **GPU enforced** — CUDA verified at startup. If not available, instance
   terminates immediately. GPU utilization monitored every 30s.
2. **GPU watchdog** — if GPU utilization stays at 0% for 30 minutes (60 readings)
   during processing, instance terminates (DLC fell back to CPU).
3. **Hard timeout** — instance terminates after `--max-hours` regardless
   (default 12).
4. **Auto-terminate on completion** — `InstanceInitiatedShutdownBehavior=terminate`.
   No stopped instances accruing EBS costs.
5. **Continuous monitoring** — GPU utilization CSV and run logs uploaded to
   S3 every 5 minutes. Training progress visible via `--progress`.

## Instance Types

| Task | Instance | Seen in the run of 2026-12-26/27 |
|------|----------|-----------------------------------|
| Training (200 epochs) | g5.2xlarge (default) | 96 min |
| Inference (26 sessions) | g5.xlarge, three machines (`--instance-type g5.xlarge --part infer-N --sessions …`) | limit of 6 h each |

## Scripts

| Script | Purpose |
|--------|---------|
| `scripts/ec2_utils.py` | Shared bash snippets: GPU guard, timeout, PyTorch install |
| `scripts/launch_dlc_finetune_ec2.py` | Start a machine for training (`--train-only`), for the videos (`--infer-only`) or for the scores (`--eval-only`) |
| `scripts/run_dlc_retrain.py` | On the machine: training, scores, inference |
| `scripts/prepare_retrain_frames.py` | Local: download video, extract frames, open labeling GUI |
| `scripts/upload_dlc_labels.py` | Local: upload labeled data to S3 |
| `scripts/promote_finetuned_pose.py` | Local: copy the pose files of a run to `pose/` and declare the model |

`scripts/launch_dlc_ec2.py` and `scripts/launch_dlc_parallel.py` are the launchers
of March and April 2026 (SuperAnimal without fine-tuning). They write straight into
`pose/` and are not used.

The machine clones the repository from GitHub at `--branch` (default `main`). Code
that is not pushed does not run there.

## PyTorch CUDA Installation

DLC 3 with PyTorch is installed in a fixed order so that it does not end up on the
CPU (`PYTORCH_CUDA_INSTALL_SNIPPET` in `ec2_utils.py`):

1. Install PyTorch from the CUDA index: `pip install torch --index-url .../cu121`
2. Install `deeplabcut==3.0.3` with its dependencies. The version is pinned because
   `hm2p.pose.dlc_finetune` changes DeepLabCut internals.
3. Install PyTorch from the CUDA index again, in case step 2 replaced it.
4. **Hard verify**: run a CUDA tensor test. Abort if it fails.

`HF_HUB_DISABLE_XET=1` is set because downloads of the SuperAnimal weights hung in
`ap-southeast-2` without it.

## GPU Monitoring

The launcher includes:

- `nvidia-smi --format=csv -l 30` logging to `/var/log/gpu_monitor.csv`
- S3 upload every 5 minutes
- Watchdog process: if GPU utilization = 0% for 60 consecutive readings
  (30 min) during active processing, terminate instance

Processing code touches `/tmp/gpu_processing_active` before DLC calls
and removes it after, so the watchdog doesn't trigger during
download/upload phases.

## Frame Rate and Median Filter

DLC inference runs on video subsampled to **30fps** (from ~100fps raw).
The downstream median filter window is set to **3 frames**, giving
~100ms temporal smoothing. This approximates the old pipeline which
used 5 frames at 100fps (50ms).

**If the inference frame rate changes**, update the median filter window
to maintain approximately 100ms smoothing (`window = round(0.1 * fps)`):

| Location | Parameter |
|----------|-----------|
| `src/hm2p/kinematics/compute.py` → `median_filter_dataset()` | `window` default |
| `src/hm2p/kinematics/compute.py` → `compute_kinematics()` | `median_filter_dataset(ds, window=...)` call |
| `scripts/render_dlc_videos.py` → `_apply_median_filter()` | `window` default |
| `scripts/render_dlc_videos.py` → `_apply_pipeline_filter()` | `window` default |

## Workflow

```
1. Label frames locally:
   uv run --script scripts/prepare_retrain_frames.py sub/ses 606 2093 ...

2. Upload labels to S3:
   uv run --script scripts/upload_dlc_labels.py

3. Train, run on the videos, promote: see "Procedure" in docs/dlc-retraining.md

4. Monitor progress:
   python scripts/launch_dlc_finetune_ec2.py --progress --run-id <run-id> --part train
```

## Troubleshooting

**Instance terminated with "GPU utilization 0%":**
DeepLabCut fell back to CPU. Check the GPU log on S3. Likely cause: PyTorch
was installed without CUDA. Verify the install log shows `CUDA tensor test: OK`.

**Instance terminated at the time limit:**
Training or inference took too long. Check
`dlc-retrain/runs/<run-id>/logs/<part>/_gpu_run_log.txt` on S3 for the last
processed session. Re-run with `--infer-only --sessions ...` for the missing
ones; recordings already in the run prefix are skipped.

**"No labeled data on S3":**
Run `upload_dlc_labels.py` first. Check that `config.yaml` exists at
`s3://hm2p-derivatives/dlc-retrain/config.yaml`.
