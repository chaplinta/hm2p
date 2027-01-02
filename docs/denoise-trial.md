# Denoiser trial (one session)

Status: code written 2026-12-06; three short runs done (see "Short runs"), the
last with all three tools working; the full run has not been made. The trial is not a pipeline stage and changes no
stored output.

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

1. Suite2p registers the raw movie with the Stage 1 settings (the legacy ops
   file and overrides, see `docs/architecture.md`) and keeps the registered binary.
2. The registered movie is cropped to the region valid in every frame
   (`yrange`, `xrange`), multiplied by a whole-number factor (two tools
   write whole numbers) and written as one TIFF.
3. Each denoiser is trained on that TIFF and applied to it. Training stops
   at a time limit and the newest checkpoint is used.
4. All arms are cut to the frames they have in common (SUPPORT returns no
   output for the first and last 30 frames), written as int16 and passed
   through the same Suite2p detection, with registration off, and the same
   ROI classifier.

One more Suite2p run on the raw frames, the arm `stored`, uses the settings
of the runs of October 2026 (profile `"2026-10"`), which produced the ROIs on
S3. It shows how the ROIs change with the Stage 1 settings alone. Its ROIs are
in full-frame coordinates and use every frame.

The denoised arms are compared with the control arm, which has the same
frames, crop, scaling and detection settings.

## Criteria (agreed 2026-12-12)

A tool fails if, against the control arm, any of these holds:

- the peak of the average transient falls by more than 10 %
  (`shape_change`, peak ratio below 0.9);
- stripes are visible in what it removed;
- the median pairwise correlation between ROIs at coarse time bins rises by
  more than 0.05 (`correlation_shift`).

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

`scripts/aws/launch_denoise_trial_ec2.py` starts one `g5.xlarge` instance that
runs `scripts/pipeline/run_denoise_trial.py` and terminates itself. Results go to
`s3://hm2p-derivatives/denoise-trial/<tag>/<exp_id>/`; both scripts refuse a
prefix that already holds an object. S3 access is through the instance
profile only.

```bash
python scripts/aws/launch_denoise_trial_ec2.py --tag smoke-1 --smoke --dry-run
```

`--smoke` uses the first 2,000 frames and ten minutes of training per tool.

## Short runs

`--smoke`: the first 2,000 frames, ten minutes of training per tool, and 300
SRDTrans patches per epoch (SRDTrans saves its weights once per epoch).

**smoke-1, 2026-12-06** (27 min on one `g5.xlarge`). Ran as intended: set-up
of the instance and the three environments, Suite2p 1.1.0 with
`io.delete_bin = False` (registered binary kept) and with
`run.do_registration = 0` on the arms, cropping (142 x 200 pixels for these
frames, factor 14), FAST training and denoising (18 epochs in ten minutes,
about 32 s per epoch, 1.7 GB of GPU memory, all 2,000 frames returned),
detection on the control and FAST arms, upload, self-termination. Failed:
SUPPORT and SRDTrans stopped at import (`six` and `matplotlib` missing from
their environments), so their command lines did not run. ROI counts from
2,000 frames are not comparable with a full session and are not a result.

Changes after smoke-1: `six` added to the SUPPORT environment; `matplotlib`,
`pyyaml` and a pinned `torchvision` to the SRDTrans environment; an import
check per tool right after its environment is built, which prints
`IMPORT CHECK FAILED: <tool>` and lets the run continue; SRDTrans patches per
epoch as an option of both scripts.

**smoke-2, 2026-12-12** (34 min). All three import checks passed. SRDTrans
trained (30 epochs of 300 patches in 9 min, about 17 iterations per second)
and denoised in 23 s, returning all 2,000 frames; FAST as in smoke-1; detection
ran on the control, SRDTrans and FAST arms. SUPPORT trained (about 39 batches
per second at batch size 16) but was not applied: the copy of its test script
was refused because `patch_interval` matched twice, once as the assignment and
once as a keyword argument at the start of a continuation line
(`patch_interval=patch_interval)`).

Change after smoke-2: only lines of the form `name = value` are replaced in
SUPPORT's test script; the unit test now uses the script's real main block.

**smoke-3, 2026-12-12** (35 min). All three tools trained and denoised, and
detection ran on all four arms. SUPPORT: ten minutes of training (stopped at
the limit in its eighth epoch), 52 s to denoise 2,000 frames; its output
lacks the first and last 30 frames as expected, so all arms were cut to
frames 30 to 1,970. One value of the SUPPORT movie was above the int16 range
and was limited. Peak GPU memory about 2.1 GB (sampled once a minute).

Rates measured in the short runs, on one A10G: SUPPORT about 39 batches per
second at batch size 16 (2,910 batches per epoch for 2,000 frames); SRDTrans
about 17 patches per second; FAST about 32 s per epoch.

**smoke-4, 2026-12-12** (40 min), the first run with the legacy Stage 1
settings. Suite2p 1.1.0 ran with them on the raw frames from registration to
ROI classification: `settings.npy` of that run holds the decay time 0.7 s,
32 x 32 blocks, shift limit 0.3, two-step registration with the raw binary
kept, denoising in 16 x 16 blocks, 20,000 bins, at least 100 neuropil pixels
and the legacy classifier file. On the same 2,000 raw frames it found 238
ROIs, against 165 with the settings of October 2026 (arm `stored`); 115 are
the same ROI in both (mask overlap of at least 0.3). The three tools trained
and denoised. Detection on the four cropped arms failed with "no ROIs were
found": the arms run with registration off, and with `keep_movie_raw` set
Suite2p then writes the frames to the raw binary only, so the registered
binary stayed empty.

Change after smoke-4: `run_suite2p` does not keep the raw movie when
registration is off.

## Not verified yet

- Training time of the three tools on a full session (18,000 frames); the
  short runs trained for ten minutes on 2,000 frames, so their movies and ROI
  counts say nothing about how the tools compare.

## Stage 1 settings in the short runs

The three short runs (smoke-1 to smoke-3) used the settings of October 2026
for registration and detection, because the default had not yet been changed
to the legacy settings. The full run uses the legacy settings; a short run
with them comes first.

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
