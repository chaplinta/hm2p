# Synchronisation: diagnostics, status codes and report

Reference for the synchronisation diagnostics of stages 0, 5 and 6 and for the keys they
store. Where this file and the code differ, the code decides.

Code and tests cite the sections by number. The numbers are therefore those of the first
version, and the sections that were removed leave gaps. How stage 5 is run is in
[runbook.md](runbook.md), section 5.8; the signals in `sync.h5` are in
[architecture.md](architecture.md); the checks of the QC page `qc-sync.html`, which are
computed independently of this module, are in [qc-reports.md](qc-reports.md).

---

## 1. Modules

### 1.1 `src/hm2p/sync/diagnostics.py`

Functions on arrays of pulse times in seconds. Only `load_config` reads a file.

| Function | Returns |
| --- | --- |
| `load_config(path=None)` | thresholds (section 3.3) |
| `channel_scalars(times, fps_nominal, *, cfg=None)` | `ChannelScalars` of one pulse train |
| `drift_slope(times, fps_nominal=None)` | `(slope_ppm, r2)` |
| `cross_channel_scalars(cam, img)` | `CrossChannelScalars`, camera against imaging |
| `light_scalars(light_on, light_off, duration_s)` | `LightScalars` |
| `build_scalars(...)` | `SyncScalars`, all of the above for one session |
| `classify(scalars, *, cfg=None)` | `(status, warnings, failures)` (section 3) |
| `scalars_to_diag_attrs(scalars)` | the `sync_diag/` values (section 2.2) |
| `code_message(code)` | text for a warning or failure code |

Definitions:

- **Inter-pulse interval (ISI):** difference between successive pulse times. Centre and
  spread are the median and the median absolute deviation (MAD, not scaled), which single
  missing or duplicate pulses hardly change (Tukey 1977).
- **CV:** MAD / median of the ISI, not SD / mean.
- **ISI outliers:** |ISI − median| > 5 × MAD. If the MAD is 0, the limit is 10⁻⁶ × median.
- **Drift:** with *b* the least-squares slope of pulse time on pulse index and *f* the
  nominal rate (`fps_camera` or `fps_imaging` of `timestamps.h5`), drift in parts per
  million is (*b* − 1/*f*) / (1/*f*) × 10⁶. Without a nominal rate the median ISI takes the
  place of 1/*f*; stage 5 always gives the rate. R² is computed and not stored.
- **Overlap:** min(`cam[-1]`, `img[-1]`) − max(`cam[0]`, `img[0]`), at least 0.
- **Start offset:** `img[0]` − median imaging ISI − `cam[0]`. An imaging time is that of the
  last scan line, so the first frame began one frame period before `img[0]`.
- **End offset:** `img[-1]` − `cam[-1]`.
- **Light period:** median interval between successive light-on edges.
- **Light duty cycle:** fraction of the time from 0 to the longer of the camera and imaging
  durations with the lights on.
- **Light state at t = 0:** on if the first edge is light-off, off if it is light-on.

### 1.2 `src/hm2p/ingest/daq.py` (stage 0)

`parse_tdms()` reads the TDMS file with nptdms (<https://github.com/adamreeve/npTDMS>),
finds the rising edges and sets t = 0 at the first camera pulse. The thresholds are 0.9 for
the camera and the lights and 0.5 for the line clock; a light-off edge is a rising edge of
1 − signal. The time of an imaging frame is that of its last scan line, i.e. every
`y_pix`-th line-clock pulse.

| Condition | What stage 0 does |
| --- | --- |
| No camera pulse | `ValueError` |
| No line-clock pulse | `ValueError` |
| Number of line-clock pulses not a multiple of `y_pix` | drops the incomplete last frame; stores the number of lines left over as `sci_lines_truncated_n` |
| Different numbers of light-on and light-off edges | stores both as they are; stage 5 compares them |
| Digital channel that does not reach 0 or 1 | stores minimum and maximum; stage 5 checks them (section 3.2) |

### 1.3 `src/hm2p/sync/align.py` (stage 5)

`run()` does the following, in this order:

1. Reads the model id and the stage 3 settings from the attributes of `kinematics.h5`.
2. Reads `timestamps.h5`, `kinematics.h5` and `ca.h5`. `scripts/run_stage5_sync.py` passes
   the file at `movement/{sub}/{ses}/timestamps.h5`. Without a path, `run()` looks for
   `timestamps/{sub}/{ses}/timestamps.h5` beside the `movement/` folder that holds
   `kinematics.h5`.
3. Cuts imaging times that have no dF/F column.
4. Computes the scalars and the status (section 3).
5. If there are dF/F columns without a time, sets the status to
   `FAILED_FRAME_COUNT_MISMATCH`.
6. With a `FAILED_*` status, writes a `sync.h5` that holds only attributes: status, codes,
   scalars, model id and stage 3 settings. `run()` returns normally, and the script uploads
   the file and exits 0.
7. Otherwise resamples the behaviour, adds the arrays of `ca.h5` and writes the full file.
   If `kinematics.h5` or `ca.h5` was missing and no failure was found, it writes an
   attributes-only file with `FAILED_NO_TIMESTAMPS` instead.

Behaviour is sampled at the middle of the scan of each imaging frame, half a median frame
period before the stored `frame_times`:

| Signal | Resampling |
| --- | --- |
| Continuous signals, `hd_deg` (unwrapped) | linear |
| `hd_ears`, `hd_head_neck`, `hd_nose_head`, `hd_nose_neck` (wrapped) | linear along the shorter way round, stored in 0 to 360° |
| `light_on`, `bad_behav`, `active`, `syllable_id`, `move_state` | nearest camera frame |
| `hd_reason`, `head_reason`, `body_reason` | nearest camera frame, made non-zero exactly where the resampled signal is missing |

`bad_frames` is `bad_behav` OR `bad_imaging_frames` (the latter if `ca.h5` has it).

Stage 5 validates `kinematics.h5` and the full `sync.h5`, including the shape of `dff`. It
does not validate `timestamps.h5`, `ca.h5` as a whole, or an attributes-only file.

`src/hm2p/sync/validate.py` holds an earlier set of checks with its own fixed thresholds.
No stage calls it.

### 1.4 `src/hm2p/sync/report.py` (stage 5b)

`build_report(sync_dir, output_path)` goes through `<sync_dir>/<sub>/<ses>/sync.h5`, reads
the attributes only, writes one row per file to a parquet file (section 2.3) and returns the
table, sorted by `exp_id`. A session without a `sync.h5` has no row. It is called by
`workflow/rules/sync_report.smk` and by tests, and by no script. The QC page reads the
attributes of `sync.h5` itself (`hm2p.qc.sync.stored_status`).

---

## 2. Stored keys

`tdms_diag/…` and `sync_diag/…` are attributes of the file root whose names contain a slash.
There is no HDF5 group of either name.

### 2.1 `timestamps.h5`

Besides `frame_times_camera`, `frame_times_imaging`, `light_on_times`, `light_off_times` and
the attributes `session_id`, `fps_camera` and `fps_imaging`, stage 0 writes:

| Key | Type | Meaning |
| --- | --- | --- |
| `line_clock_times` | dataset (M,) float64 | time of every line-clock pulse |
| `tdms_diag/cam_min`, `tdms_diag/cam_max` | float | range of the camera trigger channel |
| `tdms_diag/sci_min`, `tdms_diag/sci_max` | float | range of the line-clock channel |
| `tdms_diag/light_min`, `tdms_diag/light_max` | float | range of the light channel |
| `tdms_diag/sci_lines_truncated_n` | int | line-clock pulses after the last complete frame |
| `tdms_diag/tdms_sample_rate_hz` | float | 1 / `wf_increment` of the camera channel; 0 if the property is absent |
| `tdms_diag/y_pix` | int | scan lines per frame, from the SciScan `.ini` file |

`validate_timestamps_h5` requires these keys only with `require_diagnostics=True`. No stage
calls it; the tests do.

The stored files were written in March 2026 without the keys of this table:
`line_n_pulses` is 0 in all 26 `sync.h5` (`reports/qc/qc-sync.html`). The warning
`non_saturated_digital` is not evaluated for them.

### 2.2 `sync.h5`

| Attribute | Type | Meaning |
| --- | --- | --- |
| `sync_status` | string | one of the 7 codes of section 3.1 |
| `sync_warnings` | string, JSON array | warning codes (section 3.2), `[]` if none |
| `sync_failures` | string, JSON array | entries `"<code>: <values>"`, `[]` unless the status is `FAILED_*` |
| `sync_status_version` | string | `"1.0"` |
| `frame_times_reference` | string | `last scan line of the frame` (full file only) |
| `behaviour_sampled_at` | string | `middle of the scan of the frame` (full file only) |

Scalars, all with the prefix `sync_diag/`, stored as 64-bit integers or floats:

| Name | Type | Meaning |
| --- | --- | --- |
| `cam_n_pulses`, `img_n_pulses`, `line_n_pulses` | int | number of camera pulses, imaging frame times, line-clock pulses |
| `cam_duration_s`, `img_duration_s` | float | last minus first time |
| `cam_isi_median_ms`, `img_isi_median_ms`, `line_isi_median_ms` | float | median ISI |
| `cam_isi_mad_ms`, `img_isi_mad_ms` | float | MAD of the ISI |
| `cam_isi_cv`, `img_isi_cv` | float | MAD / median |
| `cam_drift_slope_ppm`, `img_drift_slope_ppm` | float | drift against the nominal rate |
| `cam_n_isi_outliers`, `img_n_isi_outliers` | int | ISI outliers |
| `cam_min_isi_ms` | float | shortest ISI (the imaging value is used in section 3.2 and not stored) |
| `n_tiff_frames` | int | attribute of that name in `ca.h5` (from the Suite2p `ops.npy`); without it the number of dF/F columns; −1 without `ca.h5` |
| `pulse_count_diff` | int | `img_n_pulses` − `n_tiff_frames` |
| `pulse_count_diff_after_off_by_one` | int | the same, with +1 set to 0 |
| `s2p_off_by_one_fix_applied` | int | 1 if exactly one extra imaging time was cut, by stage 5 or by stage 4 (`n_extra_imaging_times` in `ca.h5`) |
| `cross_overlap_s` | float | overlap of camera and imaging |
| `cross_start_offset_ms` | float | start offset; −0.7 to −0.6 ms in the 26 stored files |
| `cross_end_offset_ms` | float | end offset |
| `light_n_on`, `light_n_off` | int | numbers of light edges |
| `light_period_median_s`, `light_period_mad_s` | float | light period and its MAD; NaN with fewer than two light-on edges |
| `light_duty_cycle` | float | fraction of the time with the lights on |
| `light_first_state_at_t0` | int | 1 lights on at t = 0, 0 lights off, −1 no edges; 0 in the 26 stored files, where the lights first go on at about 60 s |
| `kin_pose_decimation_ratio` | float | camera pulses per pose frame (3.33 for the 30 fps videos) |
| `kin_pose_decimation_uniform` | int | 0 if stage 3 spread the pose frames evenly because it could not match them to camera frames (`frame_times_source` = `even`), else 1 |

A missing float is NaN. A missing frame-count difference is −9999. Without `timestamps.h5`
the counts are 0, `n_tiff_frames` is −9999, and the two pose values keep their defaults
(1.0 and 1).

`validate_sync_h5` rejects a file without `sync_status` or with a `sync_status_version`
other than `"1.0"`; such a file has to be made again with stage 5. With a `FAILED_*` status
it asks for the attributes only.

### 2.3 `sync_report.parquet`

| Columns | Type |
| --- | --- |
| `exp_id`, `sub`, `ses`, `sync_status`, `sync_warnings`, `sync_failures`, `dlc_champion_id`, `read_error` | string |
| the 32 `sync_diag/` scalars of section 2.2, without the prefix | integer or float |

`exp_id` is put together from the folder names. `read_error` is empty if the attributes were
read. For a file that cannot be opened, or that has no `sync_status`, it holds the reason,
and the scalars are −9999 or NaN. `validate_sync_report_parquet` in `src/hm2p/io/hdf5.py`
checks the columns; `build_report` does not call it.

---

## 3. `sync_status`

### 3.1 Status codes

The first line that applies gives the status. Thresholds are in section 3.3.

| Order | Status | Condition | Failure code |
| --- | --- | --- | --- |
| 1 | `FAILED_NO_TIMESTAMPS` | `timestamps.h5` missing or unreadable | `no_timestamps` |
| 2 | `FAILED_NO_PULSES` | `cam_n_pulses` = 0 or `img_n_pulses` = 0 | `no_pulses` |
| 3 | `FAILED_FRAME_COUNT_MISMATCH` | \|`pulse_count_diff_after_off_by_one`\| > 5, if the TIFF frame count is known | `frame_count_mismatch` |
| 4 | `FAILED_TEMPORAL_OVERLAP` | `cross_overlap_s` / `img_duration_s` < 0.95 | `temporal_overlap_hard` |
| 5 | `FAILED_TRUNCATED_CAMERA` | `cam_duration_s` / `img_duration_s` < 0.5 | `truncated_camera` |
| 6 | `OK_WITH_WARNINGS` | any warning of section 3.2 | |
| 7 | `OK` | none of the above | |

- The overlap is taken relative to the imaging duration, so a camera that runs on after
  imaging does not lower it.
- The overlap cannot be longer than the camera recording. With these thresholds line 4
  therefore applies whenever line 5 would, and line 5 is not reached from pulse times.
- `align.run()` also sets `FAILED_FRAME_COUNT_MISMATCH` for any dF/F column without a time,
  and `FAILED_NO_TIMESTAMPS` if `kinematics.h5` or `ca.h5` is missing (section 1.3).
- The light edges never lead to a `FAILED_*` status: they do not affect the alignment of
  calcium and behaviour.

### 3.2 Warnings

Any one of these gives `OK_WITH_WARNINGS`. They are stored in this order. They are not
evaluated when a failure of section 3.1 applies.

| Code | Condition |
| --- | --- |
| `frame_count_off_by_one` | `pulse_count_diff` = 1 |
| `frame_count_minor_mismatch` | \|`pulse_count_diff_after_off_by_one`\| from 1 to 5 |
| `missing_tiff_frame_count` | TIFF frame count not known |
| `high_camera_jitter` | `cam_isi_cv` > 0.02 |
| `high_imaging_jitter` | `img_isi_cv` > 0.005 |
| `linear_drift_camera` | \|`cam_drift_slope_ppm`\| > 100 |
| `linear_drift_imaging` | \|`img_drift_slope_ppm`\| > 100 |
| `duplicate_pulses_camera` | shortest camera ISI < 0.25 × median |
| `duplicate_pulses_imaging` | shortest imaging ISI < 0.25 × median |
| `non_saturated_digital` | camera, line-clock or light channel with maximum < 0.95 or minimum > 0.05 |
| `light_period_drift` | \|`light_period_median_s` − 120\| > 10 |
| `light_count_mismatch` | \|`light_n_on` − `light_n_off`\| > 1 |
| `non_uniform_pose_decimation` | `kin_pose_decimation_uniform` = 0 |
| `cross_start_offset_high` | \|`cross_start_offset_ms`\| > 50 |
| `s2p_off_by_one_fix_applied` | `s2p_off_by_one_fix_applied` = 1 |
| `temporal_overlap_low` | `cross_overlap_s` / `img_duration_s` from 0.95 to below 0.99 |

A session with one imaging pulse more than TIFF frames carries both
`frame_count_off_by_one` and `s2p_off_by_one_fix_applied`.

### 3.3 `config/sync.yaml`

```yaml
hard:                               # beyond these: FAILED_*
  frame_count_diff_max: 5           # |imaging pulses - TIFF frames|, +1 counted as 0
  temporal_overlap_min_frac: 0.95   # overlap / imaging duration
  truncation_min_frac: 0.5          # camera duration / imaging duration
warn:                               # beyond these: OK_WITH_WARNINGS
  cv_cam_max: 0.02                  # MAD / median of the camera ISI
  cv_img_max: 0.005                 # MAD / median of the imaging ISI
  drift_ppm_max: 100
  light_period_tolerance_s: 10.0
  cross_start_offset_ms_max: 50.0
  temporal_overlap_warn_frac: 0.99  # overlap / imaging duration
  digital_saturation_margin: 0.05   # maximum < 1 - margin or minimum > margin
  duplicate_pulse_isi_frac: 0.25    # shortest ISI / median
  isi_outlier_mad_k: 5.0            # outlier count only, no warning
light:
  expected_period_s: 120.0          # lights 60 s on, 60 s off
  expected_first_state: auto        # not read by the code
```

The same values are the defaults in `diagnostics._DEFAULT_CONFIG`. `load_config(path)` takes
them for every key the file does not have, and for all keys without a path. Only
`workflow/rules/sync.smk` passes the file. `scripts/run_stage5_sync.py`,
`scripts/main_findings/build_sync.py` and `hm2p sync` pass no path, so a change to the file
alone has no effect on them.

---

## 5. Stage 6 and failed sessions

### 5.2 Check before the analysis

`scripts/run_stage6_analysis.py` calls `check_sync_status()` of `src/hm2p/analysis/run.py` on
each `sync.h5`:

| `sync_status` | Stage 6 |
| --- | --- |
| `OK`, `OK_WITH_WARNINGS` | analyses the session |
| `FAILED_*` | writes an `analysis.h5` with only the attributes `session_id`, `skipped_reason` and `sync_status` |
| attribute missing, or file unreadable | the same, with `NO_STATUS` or `READ_ERROR` as `sync_status` |

`skipped_reason` holds the status and the first entry of `sync_failures`. No code reads it at
present. A session without a `sync.h5` is skipped and gets no file.

`--include-failed-sync` turns the check off. Stage 5 writes no signals for a failed session,
so the analysis of such a file then ends in an error.

`exclude` in `metadata/experiments.csv` has no effect on stages 5 and 6.

---

## 6. Tests

### 6.1 Synthetic pulse trains

`tests/sync/conftest.py` has three functions that make pulse trains for the unit tests:

- `synthetic_clean_pulse_train(rng, fps, duration_s, jitter_ms=0.5)`: intervals of 1/`fps`
  with Gaussian jitter of SD `jitter_ms` on each interval.
- `synthetic_drifted_pulse_train(rng, fps, duration_s, drift_ppm)`: equal intervals of
  (1 + `drift_ppm` × 10⁻⁶) / `fps`, no jitter.
- `synthetic_corrupted_pulse_train(rng, fps, duration_s, *, missing_idxs=(),
  duplicate_idxs=())`: a train without jitter from which pulses are removed, or in which a
  second pulse is added 1 µs after an existing one.

`write_synthetic_timestamps_h5`, `write_synthetic_kinematics_h5`, `write_synthetic_ca_h5` and
`write_synthetic_sync_h5` in the same file write small input files. None of them reads
session data.

---

## Reference

- Tukey, J. W. 1977. *Exploratory Data Analysis* — MAD and median for outlier-robust
  dispersion.
