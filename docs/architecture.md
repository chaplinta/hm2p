# Architecture

What the pipeline is made of: stages, Suite2p settings, source layout, file formats and
S3 layout. How each stage is run, with commands and checks, is in
[runbook.md](runbook.md); section 1 there has the diagram of the whole chain. All data
lie in AWS S3. Each stage is one script, started on an EC2 machine by a launcher script
or run directly.

## Stages

| Stage | Name | Compute | Output | Notes |
| --- | --- | --- | --- | --- |
| 0 | Ingest & DAQ | CPU | `movement/…/timestamps.h5` | TDMS → frame times, light pulses |
| 1 | 2P Extraction | CPU | `ca_extraction/…/suite2p/plane0/` | Suite2p 1.1 with the legacy settings, then the ROI classifier and ROI flags |
| 2a | DLC Training | GPU (12 h limit by default) | `dlc-retrain/runs/<run-id>/models/` | Fine-tune SuperAnimal TopViewMouse on manually labelled frames |
| 2b | DLC Inference | GPU | `dlc-retrain/runs/<run-id>/pose/`, copied to `pose/` on promotion | On a 30 fps copy of the cropped overhead video; depends on 2a |
| 3 | Kinematics | CPU | `kinematics/…/kinematics.h5` | HD, position, speed, AHV, movement state, light_on, bad_behav |
| 3b | Syllables | CPU | `kinematics/…/syllables.npz` | keypoint-MoSeq (AR-HMM), one fit over all sessions |
| 4 | Calcium Processing | CPU | `calcium/…/ca.h5` | Registration again → FISSA → dark level → dF/F → events and transients |
| 4b | CASCADE | CPU | `ca.h5` (spikes) | Expected spikes per imaging frame; a separate job after Stage 4 |
| 5 | Synchronisation | CPU | `sync/…/sync.h5` | Resample behaviour and syllables to imaging frame times |
| 6 | Analysis | CPU | `analysis/…/analysis.h5` | HD and place tuning, significance by time shifts, for dF/F, events and spikes |

The output column gives the key in `s3://hm2p-derivatives/` (`…` is `{sub}/{ses}`).

Stage 4b is separated from Stage 4 because CASCADE can be re-run independently
(e.g. with a different model) without repeating neuropil subtraction or dF/F computation.
The traces job writes a `ca.h5` without `spikes`; `scripts/launch_cascade_ec2.py`
(which runs `scripts/run_cascade.py`) adds them.

**Dependency chain:** Stage 2a (DLC Training) → Stage 2b (DLC Inference) → promotion → Stage 3 and Stage 3b → Stage 5 → Stage 6. Stage 4 / 4b
are independent of pose data and do not need re-running when pose is updated. Stage 5
needs Stage 3, Stage 3b and Stage 4b. The table of what to run again after a change is
in section 5.10 of [runbook.md](runbook.md).

## Stage 1 settings (Suite2p)

Stage 1 runs Suite2p with the settings of the legacy pipeline: the file
`sourcedata/trackers/suite2p/ops_default.npy` and the values the legacy code
set on top of it (`utils/s2p.py`, `create_ops_std`, in the repository `hm2p-analysis`). The legacy
pipeline ran Suite2p 0.12.0 with a flat `ops` dictionary; this pipeline runs
Suite2p 1.1 with nested settings. `hm2p.extraction.run_suite2p.legacy_settings`
places each value where Suite2p 1.1 reads the quantity that the legacy key
controlled in 0.12.0. A test checks that every key of the file is either
mapped or listed with the reason it is not.

| Quantity | Legacy value | Suite2p 1.1 setting |
| --- | --- | --- |
| Decay time | 0.7 s (code; the file has 1.0) | `tau` |
| Frame rate | per session | `fs`, from `timestamps.h5` |
| ROI diameter | 12 px | `diameter` |
| Rigid shift limit | 0.3 of the frame | `registration.maxregshift` |
| Non-rigid block | 32 x 32 px | `registration.block_size` |
| Non-rigid shift limit | 5 px | `registration.maxregshiftNR` |
| Two-step registration | on, raw binary kept | `registration.two_step_registration`, `db.keep_movie_raw` |
| Reference frames | 300 | `registration.nimg_init` |
| Edge taper | 3 x `smooth_sigma` (0.12 used `spatial_taper` for one-photon data only) | `registration.spatial_taper` = 3.45 |
| Detection | sparse mode | `detection.algorithm = "sparsery"` |
| Denoising before detection | on, blocks of half the registration block | `detection.denoise`, `detection.block_size` = (16, 16) |
| Binned frames | at most 20,000 | `detection.nbins` |
| Temporal high-pass | 100 bins | `detection.highpass_time` |
| Neuropil high-pass | 25 px | `detection.sparsery_settings.highpass_neuropil` |
| Iterations | 250 x 100 | `detection.sparsery_settings.max_ROIs` = 25,000 |
| Overlap limit | 0.75 | `detection.max_overlap` |
| Neuropil | coefficient 0.7, inner radius 2 px, at least 100 px | `extraction.*` |
| Bad frames | `bad_2p_frames` of `experiments.csv` | `bad_frames.npy` in the data folder |
| Suite2p classifier | `classifier_soma.npy` | `classification.classifier_path` |

Deconvolution is off (Stage 4 infers spikes), and the ROI classifier of this
pipeline (soma, dendrite, artefact) replaces Suite2p's cell labels after the
run. The legacy pipeline ran a second pass for dendrites with a second
classifier; this pipeline classifies the ROIs of one pass.

Each run writes `hm2p_stage1.json` beside the Suite2p outputs with the
settings profile and the bad-frame ranges. Stage 4 registers the movie again
with the stored `settings.npy`, `db.npy` and those ranges.

**Scan lines (optional).** With `align_scan_lines=True` Stage 1 first writes a
copy of the raw movie in which alternate scan lines are brought into line
(`hm2p.extraction.scan_lines`), runs Suite2p on the copy and records the
measured offsets in `hm2p_stage1.json`; Stage 4 repeats the step from that
record. Off by default. See "Scan-line offset and its correction" in
`docs/qc-reports.md`.

**The runs of October 2026 did not use these settings.** Their settings were
written by hand and described as matching the legacy ones: decay time 1.5 s
(the launcher passed GCaMP6s for every session), block 96 x 96, shift limit
0.15, one registration step, no denoising, 5,000 binned frames, at least 350
neuropil pixels, no bad-frame list, Suite2p's builtin classifier. They are
kept as the profile `"2026-10"`, so that those runs can be repeated; outputs
without `hm2p_stage1.json` were made with it. This was found on 2026-12-06 and
the default changed on 2026-12-12. Stage 1 was run again with the legacy settings
on 2026-12-13, and on 2026-12-18 with the scan-line step as well; the outputs on S3
are those of 2026-12-18 (`docs/qc-reports.md`). A later Stage 1 run has to pass
`--align-scan-lines` to be comparable with them.

**No Cellpose prior.** Earlier versions of this document described a Cellpose
anatomical prior for ROI detection (`anatomical_only = 2`). Suite2p 1.1 has no
such setting; Cellpose is selected with `detection.algorithm = "cellpose"`.
The value was stored in the settings and ignored, so detection in the runs of
October 2026 was activity-based (`sparsery`), as it is now.

Reference: Pachitariu et al. 2017. "Suite2p: beyond 10,000 neurons with
standard two-photon microscopy." bioRxiv. doi:10.1101/061507.
https://github.com/MouseLand/suite2p

## Source layout

Listing of 2026-12-31. The analysis, maze, QC, anatomy and patching packages are
summarised; their modules say what they do in the first line of their docstring.

```text
hm2p-v2/
├── src/hm2p/                      # library code, with unit tests under tests/
│   ├── session.py                 # Session dataclass, registry loading from the metadata sheets
│   ├── config.py                  # Pydantic settings loaded from config/pipeline.yaml
│   ├── constants.py               # colour constants for plots
│   ├── cli.py                     # `hm2p` command; not used by any run (docs/runbook.md, section 9)
│   ├── ingest/                    # Stage 0
│   │   ├── daq.py                 #   TDMS → timestamps.h5
│   │   └── validate.py            #   raw file completeness per session
│   ├── extraction/                # Stage 1
│   │   ├── run_suite2p.py         #   Suite2p run with the legacy settings; calls the two below
│   │   ├── scan_lines.py          #   alternate scan lines brought into line (optional step)
│   │   ├── roi_classify.py        #   soma / dendrite / artefact labels from the stored model
│   │   ├── roi_flags.py           #   ROI flags and frame mask
│   │   ├── roi_classifier_fit.py  #   fit of the classifier from its training tables
│   │   ├── roi_training_data.py   #   training table from the legacy Suite2p folders
│   │   ├── soma_features.py       #   per-ROI features (shape and activity)
│   │   ├── soma_classifier.py, curation.py   # earlier classifier and curation sheet; not in use
│   │   ├── zdrift.py              #   z-drift from the z-stacks (12 sessions; no page reads it)
│   │   └── denoise_trial.py       #   denoiser trial on one session; not a stage
│   ├── pose/                      # Stage 2
│   │   ├── dlc_finetune.py        #   settings and hooks of the DeepLabCut fine-tuning in use
│   │   ├── select.py              #   model in use (dlc-champion.json), pose file selection, is_session_current
│   │   ├── video_frames.py        #   which camera frame each frame of the 30 fps video shows
│   │   ├── label_checks.py        #   checks on the training labels
│   │   ├── quality.py             #   tracking diagnostics (jumps, ear swaps, posture)
│   │   ├── retrain.py, dedup.py   #   frame extraction and duplicate detection for labelling
│   │   ├── finetune.py            #   comparison helpers of the first fine-tuning plan
│   │   └── preprocess.py, run.py  #   meta.txt reader; dispatch for the Snakemake rule (not the path used)
│   ├── kinematics/                # Stages 3 and 3b
│   │   ├── compute.py             #   pose → HD, position, speed, AHV, light, bad_behav → kinematics.h5
│   │   ├── maze_frame.py          #   maze outline, orientation and camera centre in the video frame
│   │   ├── perspective.py         #   perspective correction by keypoint height
│   │   ├── plausibility.py        #   rules under which HD or position is not reported
│   │   ├── movement_states.py     #   still / on the spot / travelling
│   │   └── syllables.py           #   keypoint-MoSeq helpers; syllable_id into an HDF5 file
│   ├── calcium/                   # Stage 4
│   │   ├── run.py                 #   whole stage: neuropil → dark level → dF/F → events → ca.h5
│   │   ├── neuropil.py, fissa_masks.py   # FISSA (in use) and fixed coefficient (earlier)
│   │   ├── dark_level.py          #   detector offset from the recording itself
│   │   ├── dff.py                 #   baselines and dF/F0
│   │   ├── transients.py          #   calcium transients used by the analysis
│   │   ├── events.py              #   Voigts & Harnett and SD-threshold event masks
│   │   ├── spikes.py              #   CASCADE wrapper
│   │   ├── deconv.py              #   first-order deconvolution (main findings scripts)
│   │   └── qc.py                  #   per-ROI quality measures
│   ├── sync/                      # Stage 5
│   │   ├── align.py               #   behaviour resampled to imaging frames → sync.h5
│   │   ├── diagnostics.py         #   sync status and diagnostics
│   │   └── report.py, validate.py #   aggregator and shim used by the Snakemake rules only
│   ├── analysis/                  # Stage 6 and the functions behind the analysis scripts
│   │   ├── run.py, save.py        #   Stage 6: analysis of one cell for every signal → analysis.h5
│   │   ├── cells.py               #   which ROIs count as cells (counted_cells)
│   │   ├── tuning.py, significance.py, information.py, comparison.py   # HD and place tuning, shift tests
│   │   ├── mixed_stats.py         #   tests that respect the nesting in mice; hierarchical bootstrap
│   │   ├── egocentric.py, encoding.py, maze_geometry.py, …   # further analyses; see module docstrings
│   │   └── cache.py               #   DuckDB cache; no importer and no tests
│   ├── maze/                      # maze graph, discretisation, route, junctions, route measures
│   ├── qc/                        # per-session summaries behind each QC page (one module per page)
│   ├── anatomy/                   # injection sites in the atlas, registration checks, 3D figures
│   ├── patching/                  # slice recordings and morphology
│   └── io/
│       ├── hdf5.py                #   HDF5 read/write and pandera schemas of every stage file
│       ├── s3.py                  #   S3 helpers
│       └── aws_cost.py            #   cost estimate and confirmation prompt
├── scripts/                       # entry points; the ones in use are listed in docs/runbook.md
│   ├── run_stage0_daq.py, run_stage3_kinematics.py, run_stage5_sync.py, run_stage6_analysis.py
│   ├── run_stage4_fissa.py, fissa_bridge.py, run_cascade.py, rerun_stage4_precomputed.py
│   ├── run_dlc_retrain.py, run_kpms.py                     # run on the EC2 machine
│   ├── launch_suite2p_ec2.py, launch_dlc_finetune_ec2.py, launch_stage4_fissa_ec2.py,
│   │   launch_cascade_ec2.py, launch_kpms_ec2.py, launch_downstream_cpu.py   # EC2 launchers
│   ├── promote_finetuned_pose.py, declare_dlc_champion.py  # make a DeepLabCut run the one in use
│   ├── fit_roi_classifier.py                               # ROI classifier
│   ├── interactive_label.py, select_*.py, check_training_labels.py, upload_dlc_labels.py, …   # labelling (Mac)
│   ├── make_qc_reports.py, render_tracking_qc_videos.py, build_qc_reports_html.py   # QC pages
│   ├── templates/                 # HTML, CSS and JavaScript of the QC pages
│   ├── main_findings/             # analysis scripts and build of the main findings page
│   ├── make_injection_report.py, render_injection_sites.py, patching_review_*.py   # static inputs of that page
│   ├── upload_to_s3.py, verify_s3_upload.sh                # raw data upload and check
│   ├── setup_*.py, ec2_utils.py, ec2_constants.py          # AWS one-time setup and shared launcher parts
│   └── …                          # earlier runners and the analysis scripts of autumn 2026 (runbook, section 9)
├── tests/                         # mirrors src/hm2p/; tests/scripts/ for functions of the scripts
├── metadata/                      # animals.csv, experiments.csv, qc_signoff.csv, injection tables
├── sourcedata/
│   ├── trackers/suite2p/          # ops_default.npy, classifiers, ROI classifier model and training tables
│   ├── trackers/dlc/              # DeepLabCut project: config and label files (images not in git)
│   └── calibration/               # lens calibration files
├── config/
│   ├── pipeline.yaml              # stage 3 settings are read from here; other keys are not read by the runs
│   ├── sync.yaml                  # read by the Snakemake rule only; the same values are code defaults
│   ├── patching.yaml              # scripts/run_patching.py
│   └── compute.yaml               # not read by any code
├── workflow/                      # Snakemake rules for stages 0 to 5; used by the CI dry-run only
├── docker/                        # kpms.Dockerfile is built by launch_kpms_ec2.py; the others are not used
├── docs/                          # docs/README.md is the index
├── reports/                       # report pages (HTML); reports/README.md lists them
└── results/, data/                # local working folders and copies of S3 data; not in git
```

## File formats (HDF5)

All files between stages are HDF5. Arrays are time-first
(C-contiguous). Timestamps are float64
seconds since session start. Units and session_id are stored as HDF5 attributes.

### `timestamps.h5` (Stage 0 output)

```text
/session_id              (str attr)
/frame_times_camera      (N,) float64 — camera frame timestamps, seconds since session start
/frame_times_imaging     (T,) float64 — 2P frame timestamps (SciScan line clock → frame end)
/fps_camera              (float attr) — nominal camera frame rate
/fps_imaging             (float attr) — nominal imaging frame rate
/light_on_times          (L,) float64 — lighting pulse-on timestamps
/light_off_times         (L,) float64 — lighting pulse-off timestamps
```

### `kinematics.h5`

S3 path: `kinematics/{sub}/{ses}/kinematics.h5`

Attributes stored on the root group:
- `session_id`, `tracker`, `confidence_threshold`, `gap_fill_frames`,
  `scale_mm_per_px`, `orientation_deg`, `speed_active_threshold_cm_s`
- `move_state_*`: the limits of the movement-state rule, the meaning of the
  codes (`move_state_codes`) and the share of frames in each state
  (`move_state_frac_still` etc.)
- `orientation_deg` is the rotation stage 3 applied (the part of the sheet
  orientation the tracked video does not already have, plus the tilt of the
  maze); `sheet_orientation_deg`, `remaining_turn_deg`, `video_turned`,
  `maze_roi_source`, `maze_corners_px` (video frame, maze order) and
  `maze_inside_frac` record how the maze frame was derived
  (`hm2p.kinematics.maze_frame`; absent in files written before 2026-12-04)
- `max_dist_from_centre_mm`, `off_animal_rejected_frac_<keypoint>` — limit of
  the off-animal keypoint filter and the fraction of frames it removed per
  pipeline keypoint (absent in files written before 2026-12-04)
- `plausibility` (`on` or `off`), `plausibility_<limit>` — whether the rules
  for implausible values were applied and with which limits
  (`hm2p.kinematics.plausibility`, `pose_plausibility` in
  `config/pipeline.yaml`); `hd_reason_frac_<reason>`,
  `head_reason_frac_<reason>`, `body_reason_frac_<reason>` — fraction of
  frames per reason (`ok`, `too_few`, `disagree`, `excursion`, `speed`)
  (absent in files written before 2026-12-04)
- `dlc_model_name`, `dlc_snapshot` — provenance from the DLC h5 filename
- `dlc_champion_id` — stable project-wide champion identifier; see
  [dlc-retraining.md](dlc-retraining.md)

```text
/frame_times         (N,) float64 — camera frame timestamps in seconds since session start
/hd_deg              (N,) float32 — fused head direction, degrees (unwrapped, camera rate)
/hd_ears             (N,) float32 — HD from ear vector (QC)
/hd_nose_head        (N,) float32 — HD from nose→head_midpoint vector (QC)
/hd_nose_neck        (N,) float32 — HD from nose→neck vector (QC)
/hd_head_neck        (N,) float32 — HD from head→neck vector (QC)
/hd_confidence       (N,) float32 — confidence of fused HD estimate
/hd_reason           (N,) uint8   — why hd_deg is not reported in a frame (0 ok, 1 too few
                                    estimates, 2 estimates disagree, 3 jump and back, 4 over limit)
/head_reason         (N,) uint8   — the same for the head position
/body_reason         (N,) uint8   — the same for the body position
/x_head_mm           (N,) float32 — head x position, mm
/y_head_mm           (N,) float32 — head y position, mm
/speed_head_cm_s     (N,) float32 — head speed, cm/s
/x_body_mm           (N,) float32 — body centroid x position, mm
/y_body_mm           (N,) float32 — body centroid y position, mm
/speed_body_cm_s     (N,) float32 — body centroid speed, cm/s
/x_maze              (N,) float32 — body x position, maze units (0–7)
/y_maze              (N,) float32 — body y position, maze units (0–5)
/ahv_deg_s           (N,) float32 — angular head velocity, deg/s; positive = counter-clockwise seen from above (turn to the left)
/active              (N,) bool    — frame-by-frame speed at or above the threshold (changes every few frames)
/move_state          (N,) uint8   — 0 still, 1 on the spot, 2 travelling, 255 unknown (hm2p.kinematics.movement_states)
/speed_head_smooth_cm_s (N,) float32 — head speed after a Savitzky-Golay filter on position, cm/s
/speed_body_smooth_cm_s (N,) float32 — body speed after the same filter, cm/s
/net_displacement_cm (N,) float32 — distance between body positions 1 s before and after the frame, cm
/light_on            (N,) bool    — overhead light state (1 min on / 1 min off cycle)
/bad_behav           (N,) bool    — head-mount stuck artefact mask
/x_mm                (N,) float32 — alias for x_body_mm (backward compat)
/y_mm                (N,) float32 — alias for y_body_mm (backward compat)
/speed_cm_s          (N,) float32 — alias for speed_body_cm_s (backward compat)
/bp_{kp}_x_maze      (N,) float32 — per-bodypart x in maze coords (one dataset per keypoint)
/bp_{kp}_y_maze      (N,) float32 — per-bodypart y in maze coords (one dataset per keypoint)
/syllable_id         (N,) int16   — OPTIONAL: keypoint-MoSeq syllable index (-1 = unassigned)
/syllable_prob       (N, S) float32 — OPTIONAL: posterior over S syllables
```

Maze coordinate system: the Rosenberg maze is 7 × 5 units. Maze units are derived from
pixel positions via scale calibration and video ROI crop metadata.

### `ca.h5`

S3 path: `calcium/{sub}/{ses}/ca.h5`

Attributes: `session_id`, `fps_imaging`

```text
/frame_times         (T,) float64 — imaging frame timestamps in seconds since session start
/bad_frames          (T,) bool    — PMT dropout / bad frame mask
/roi_ids             (R,) int32   — ROI indices (Suite2p indexing)
/roi_types           (R,) uint8   — 0=soma, 1=dend, 2=artefact
/roi_keep            (R,) bool    — counts as a cell in the analysis (analysis/cells.py)
/dff                 (R, T) float32 — dF/F0 per ROI per frame
/spikes              (R, T) float32 — CASCADE expected spikes per imaging frame (× fps = spikes/s; written by Stage 4b)
/event_masks         (R, T) float32 — Voigts & Harnett binary event mask
/event_masks_sd      (R, T) float32 — SD-threshold events (Zong et al. 2022)
/transients/*        (N,) one row per transient: roi, peak_frame, onset_frame, end_frame,
                     onset_time, peak_time, end_time, amplitude, base, half_decay_s,
                     width_s, rise_s, cut (hm2p.calcium.transients; docs/calcium-transients.md)
/transients_roi/*    (R,) per ROI: count, noise_sd, resting_level, threshold
/transient_masks     (R, T) bool — frames from the onset to the end of a transient
/deconv              (R, T) float32 — Suite2p deconvolved spikes (raw spks.npy)
/deconv_norm         (R, T) float32 — deconv normalised per ROI by max value
/snr                 (R,) float32 — signal-to-noise ratio per ROI
```

### `sync.h5`

S3 path: `sync/{sub}/{ses}/sync.h5`

`sync/align.py` passes all kinematics.h5 datasets through unchanged (resampled to imaging
rate) and appends all ca.h5 datasets verbatim. Field names are therefore identical to those
in kinematics.h5 and ca.h5. Attributes are inherited from ca.h5 with `session_id` overridden.

Root attributes include the DLC provenance triplet copied from kinematics.h5:
`dlc_model_name`, `dlc_snapshot`, `dlc_champion_id`. See
[dlc-retraining.md](dlc-retraining.md). The stage 3 settings
`plausibility`, `max_dist_from_centre_mm`, `sheet_orientation_deg`,
`remaining_turn_deg` and `maze_inside_frac` are copied as well (absent when
the kinematics were written before 2026-12-04).

Behaviour is read at the middle of the scan of each imaging frame, half a frame
period (about 52 ms) before `frame_times`, which is the last scan line
(`hm2p.sync.align.scan_midpoints`). Wrapped angles (`hd_ears`, `hd_head_neck`,
`hd_nose_head`, `hd_nose_neck`) are interpolated along the shorter way round and
stored in 0 to 360.

`hd_reason`, `head_reason` and `body_reason` (uint8) are resampled as
categories, not interpolated: a code is non-zero exactly where `hd_deg`,
`x_head_mm` or `x_body_mm` is missing at imaging rate.

Key datasets at imaging rate T (all kinematics signals resampled from camera rate N):

```text
/frame_times         (T,) float64 — imaging frame timestamps in seconds (last scan line, as in ca.h5)
/hd_deg              (T,) float32 — fused HD resampled to imaging rate, degrees
/ahv_deg_s           (T,) float32 — AHV resampled to imaging rate, deg/s
/x_mm                (T,) float32 — body x position, mm (alias for x_body_mm)
/y_mm                (T,) float32 — body y position, mm (alias for y_body_mm)
/x_body_mm           (T,) float32 — body centroid x position, mm
/y_body_mm           (T,) float32 — body centroid y position, mm
/speed_cm_s          (T,) float32 — body speed, cm/s (alias for speed_body_cm_s)
/x_maze              (T,) float32 — body x in maze units
/y_maze              (T,) float32 — body y in maze units
/active              (T,) bool    — frame-by-frame speed flag (nearest-neighbour resampled)
/move_state          (T,) uint8   — movement state code of the nearest camera frame
/light_on            (T,) bool    — overhead light state (nearest-neighbour resampled)
/bad_behav           (T,) bool    — head-mount stuck mask (nearest-neighbour resampled)
/bp_{kp}_x_maze      (T,) float32 — per-bodypart x in maze coords
/bp_{kp}_y_maze      (T,) float32 — per-bodypart y in maze coords
/dff                 (R, T) float32 — dF/F0, copied from ca.h5
/spikes              (R, T) float32 — CASCADE expected spikes per imaging frame, copied from ca.h5
/event_masks         (R, T) float32 — Voigts & Harnett events, copied from ca.h5
/event_masks_sd      (R, T) float32 — SD-threshold events, copied from ca.h5
/transients/*, /transients_roi/*, /transient_masks — copied from ca.h5
/deconv              (R, T) float32 — Suite2p deconvolved spikes, copied from ca.h5
/deconv_norm         (R, T) float32 — normalised deconv, copied from ca.h5
/roi_types           (R,) uint8   — 0=soma, 1=dend, 2=artefact
/roi_keep            (R,) bool    — counts as a cell in the analysis (analysis/cells.py)
```

Note: `syllable_id` and `syllable_prob` are also resampled and included when
Stage 3b (MoSeq) has been run.

### `analysis.h5` (Stage 6 output)

Root attributes: `session_id`, `n_rois`, `n_frames`, `fps`,
`signal_types_available`, the DLC provenance triplet, and the stage 3
settings `plausibility`, `max_dist_from_centre_mm`, `sheet_orientation_deg`,
`remaining_turn_deg` copied from `sync.h5` (absent when the kinematics were
written before 2026-12-04).

```text
/roi_types                                 (R,) uint8 — 0=soma, 1=dend, 2=artefact
/roi_keep                                  (R,) bool  — counts as a cell (analysis/cells.py)
/params                                    (attrs)    — bin sizes, smoothing, shuffles, alpha
/{signal}/activity/{metric}                (R,) float32 — event rate, mean signal per condition
/{signal}/hd/bin_centers                   (B,) float32 — degrees
/{signal}/hd/{condition}/tuning_curves     (R, B) float32
/{signal}/hd/{condition}/{metric}          (R,) — mvl, preferred_direction, tuning_width,
                                                  p_value, significant
/{signal}/hd/comparison/{metric}           (R,) — correlation, pd_shift, mvl_ratio (dark / light)
/{signal}/place/{condition}/{metric}       (R,) — spatial_info, spatial_coherence, sparsity,
                                                  p_value, significant
/{signal}/place/comparison/correlation     (R,) — light against dark map, on one grid
/{signal}/gain/{metric}                    (R,) — light against dark peak and range
/{signal}/junction/{metric}                (R,) — activity and mvl at junctions and corridors
```

`{signal}` is `dff`, `events` or `spikes` (`analysis.run.signals_to_analyse`;
`deconv` and `deconv_norm` only where they are not all zero), `{condition}` is
`all`, `light` or `dark`. `significant` is `p_value` below `alpha` for that cell
alone, without correction for the number of cells. A session whose `sync.h5` has a
`FAILED_` status gets a file with only the attributes `session_id`,
`skipped_reason` and `sync_status`.

The DLC provenance triplet is `dlc_model_name`, `dlc_snapshot`, `dlc_champion_id`,
from the `sync.h5` that was the input to Stage 6.

## S3 layout

`{sub}` is `sub-{animal_id}`, `{ses}` is `ses-{YYYYMMDD}T{HHMMSS}`. Both buckets keep
earlier versions of an object.

```text
s3://hm2p-rawdata/
  rawdata/{sub}/{ses}/funcimg/        TIFF, TDMS, meta, ini
  rawdata/{sub}/{ses}/behav/          cropped overhead video, meta.txt
  sourcedata/metadata/                copies of animals.csv and experiments.csv
  sourcedata/calibration/             lens calibration files
  sourcedata/zstacks/, sourcedata/brains-sorted/

s3://hm2p-derivatives/                (no derivatives/ level)
  movement/{sub}/{ses}/timestamps.h5                  Stage 0
  ca_extraction/{sub}/{ses}/suite2p/plane0/           Stage 1
  dlc-retrain/                                        labels; runs/<run-id>/{models,pose,logs}
  pose/{sub}/{ses}/                                   pose files of the model in use (and earlier ones)
  dlc-champion.json, dlc-champion-history/            the model in use and its predecessors
  kinematics/{sub}/{ses}/kinematics.h5                Stage 3
  kinematics/{sub}/{ses}/syllables.npz                Stage 3b (with syllables.provenance.json)
  kinematics/kpms_model/, kinematics/kpms_summary.json
  calcium/{sub}/{ses}/ca.h5                           Stage 4 (spikes added by CASCADE)
  sync/{sub}/{ses}/sync.h5                            Stage 5
  analysis/{sub}/{ses}/analysis.h5                    Stage 6 (and illumination.h5)
  models/cascade/                                     copies of the CASCADE models
  _downstream_logs/<tag>/                             logs of launch_downstream_cpu.py
```

The stage scripts read and write these keys directly. The local folders that mirror
them for the reports are described in section 4.4 of
[runbook.md](runbook.md).

## Choices

| Subject | Choice | Reason |
| --- | --- | --- |
| Extraction | Suite2p 1.1; its files are read directly | Comparable with the legacy outputs |
| Pose files and kinematics | movement | One reading layer for all major trackers |
| Syllables | keypoint-MoSeq | No labels needed; runs in its own Docker image because of its numpy pins ([manual-installs.md](manual-installs.md)) |
| Files between stages | HDF5 | Random access, attributes stored with the data |
| Running the stages | One script per stage | Snakemake with AWS Batch was the first plan and was never used for a run |
| Packages | uv | Also on the EC2 machines |
