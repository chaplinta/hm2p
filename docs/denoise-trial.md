# Denoiser trial (one session)

Status: code written 2026-12-06; not yet run. The trial is not a pipeline
stage and changes no stored output.

## Question

Whether a self-supervised denoiser applied to the registered two-photon
movie yields more usable ROIs or better event detection, without distorting
transients or adding shared signal between ROIs. Imaging is at about 9.8 Hz,
so a GCaMP transient rises within about one frame; methods that predict a
frame from its neighbours in time can blunt such transients.

## Methods compared

| Arm | Method | How training pairs are formed |
| --- | --- | --- |
| control | none | |
| support | SUPPORT | pixels around each pixel in the same frame, and neighbouring frames (61-frame window) |
| srdtrans | SRDTrans | neighbouring pixels (spatial redundancy) |
| fast | FAST | neighbouring pixels and neighbouring frames (4-frame window) |

Each tool is run from a clone of its repository at a fixed commit
(`hm2p.extraction.denoise_trial.REPOSITORIES`), in its own Python
environment. All three are licensed GPL-3.0; none of their code is in this
repository. All three need an NVIDIA GPU.

## Design

1. Suite2p registers the raw movie with the Stage 1 settings and keeps the
   registered binary. This run also repeats the stored detection.
2. The registered movie is cropped to the region valid in every frame
   (`yrange`, `xrange`), multiplied by a whole-number factor (two tools
   write whole numbers) and written as one TIFF.
3. Each denoiser is trained on that TIFF and applied to it. Training stops
   at a time limit and the newest checkpoint is used.
4. All arms are cut to the frames they have in common (SUPPORT returns no
   output for the first and last 30 frames), written as int16 and passed
   through the same Suite2p detection, with registration off, and the same
   ROI classifier.

The control arm differs from the stored Stage 1 output (cropped frame,
scaled intensity, no registration step in the detection run), so arms are
compared with the control arm, not with the stored ROIs.

## Measures (`hm2p.qc.denoise`)

No clean reference movie exists. Each measure compares a denoised movie with
the registered movie in a way that does not depend on single-frame noise.

| Measure | Function | Reading |
| --- | --- | --- |
| Shape of the average transient | `event_triggered_average`, `shape_change` | peak ratio below 1 or a wider transient: blunting |
| Removed part against kept part | `residual_signal_correlation` | near 0 if only noise was removed |
| Stripes in the mean-image difference | `stripe_fraction` | share of variance in row or column means |
| Pairwise correlation at coarse time bins | `binned_rank_correlation`, `correlation_shift` | should not change |
| Noise level of dF/F | `noise_level` | should fall |
| ROIs found | `match_rois` | ROIs gained and lost against the control arm |

Correlations are Spearman rank correlations, used as descriptions. Any
comparison between arms across ROIs uses the Wilcoxon signed-rank test.

## Running it

`scripts/launch_denoise_trial_ec2.py` starts one `g5.xlarge` instance that
runs `scripts/run_denoise_trial.py` and terminates itself. Results go to
`s3://hm2p-derivatives/denoise-trial/<tag>/<exp_id>/`; both scripts refuse a
prefix that already holds an object. S3 access is through the instance
profile only.

```bash
python scripts/launch_denoise_trial_ec2.py --tag smoke-1 --smoke --dry-run
```

`--smoke` uses the first 2,000 frames and ten minutes of training per tool.

## Not verified before the first run

- That Suite2p 1.1.0 keeps the registered binary with `io.delete_bin =
  False` and runs detection with `run.do_registration = 0`.
- The command lines of the three tools: they were written from the source at
  the fixed commits, not run. SUPPORT's `src/test.py` takes no arguments; the
  run script writes a copy with its fixed settings replaced
  (`patch_support_test_source`), and refuses if one of them is not found.
- GPU memory and training time of each tool for a 126 x 192 pixel movie.
- The package versions in each tool's environment on the instance.

## Observation on the stored Stage 1 run

The stored Suite2p settings have `tau = 1.5` (the value for GCaMP6s): the
Stage 1 launcher passes `indicator="GCaMP6s"` for every session, while the
animals express GCaMP7f or GCaMP8f. The trial uses the same value so that
its arms are comparable with the stored run. Whether Stage 1 should be
re-run with the indicator of each animal is a separate question.

## References

- Eom et al. 2023. "Statistically unbiased prediction enables accurate
  denoising of voltage imaging data." Nature Methods.
  doi:10.1038/s41592-023-02005-8. <https://github.com/NICALab/SUPPORT>
- Li et al. 2023. "Spatial redundancy transformer for self-supervised
  fluorescence image denoising." Nature Computational Science.
  doi:10.1038/s43588-023-00568-2. <https://github.com/cabooster/SRDTrans>
- Wang et al. 2025. "Real-time self-supervised denoising for high-speed
  fluorescence neural imaging." Nature Communications.
  doi:10.1038/s41467-025-64681-8. <https://github.com/FDU-donglab/FAST>
- Rupprecht et al. 2021. "A database and deep learning toolbox for
  noise-optimized, generalized spike inference from calcium imaging." Nature
  Neuroscience. doi:10.1038/s41593-021-00895-5.
  <https://github.com/HelmchenLabSoftware/Cascade>
- Pachitariu et al. 2017. "Suite2p: beyond 10,000 neurons with standard
  two-photon microscopy." bioRxiv. doi:10.1101/061507.
  <https://github.com/MouseLand/suite2p>
