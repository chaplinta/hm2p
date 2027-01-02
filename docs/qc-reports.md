# Data-quality reports

Standalone HTML pages for checking the processing of every session, and one
that describes the behaviour in the maze. Each
page embeds its data and Plotly.js, so it opens offline from `file://`. The
pages link to each other and must stay in the same folder (`reports/qc/`).

| Page | Stage checked | Input on S3 (`hm2p-derivatives`) |
| --- | --- | --- |
| `qc-tracking.html` | 2b pose tracking | DeepLabCut `.h5` of the model in use (`dlc-champion.json`) in `pose/{sub}/{ses}/` |
| `qc-movement.html` | 3 kinematics | `kinematics/{sub}/{ses}/kinematics.h5` |
| `qc-behaviour.html` | none: route through the maze, from the stage 3 output | `kinematics/{sub}/{ses}/kinematics.h5`, `metadata/imaging/experiments.csv` |
| `qc-syllables.html` | 3b keypoint-MoSeq | `kinematics/{sub}/{ses}/syllables.npz` (+ provenance, `kinematics/kpms_model/`) |
| `qc-rois.html` | 1 Suite2p run and ROI classification | `ca_extraction/{sub}/{ses}/suite2p/plane0/*.npy`, `calcium/{sub}/{ses}/ca.h5` |
| `qc-spikes.html` | 4 calcium processing | `calcium/{sub}/{ses}/ca.h5` |
| `qc-events.html` | 4 calcium event detection | `calcium/{sub}/{ses}/ca.h5` |
| `qc-somadend.html` | none: dendrite ROIs given to a soma ROI from the timing of their calcium transients (stages 1 and 4) | local tables of `scripts/main_findings/somadend/`, `sync.h5`, `ca_extraction/{sub}/{ses}/suite2p/plane0/{ops,stat}.npy` |
| `qc-sync.html` | 0 and 5 synchronisation | `movement/{sub}/{ses}/timestamps.h5`, `kinematics/{sub}/{ses}/kinematics.h5`, `sync/{sub}/{ses}/sync.h5`, `metadata/imaging/experiments.csv` |

All 26 sessions are included regardless of `exclude` / `primary_exp`; those
flags are shown as labels. A session whose input is missing is listed with the
error instead of being dropped.

## Building

The whole procedure, with the local mirror that the collection of 2026-12-28 used,
the order of the steps and the things that go wrong, is in section 6 of
[runbook.md](runbook.md). In short, on the Mac, from the repository root:

```bash
# 1. annotated tracking videos (before the tracking page is collected)
PYTHONPATH=src results/venv-qc/bin/python scripts/reports/render_tracking_qc_videos.py --all --skip-existing --mirror <mirror>
# 2. read the stage outputs, summarise, cache
PYTHONPATH=src results/venv-qc/bin/python scripts/reports/make_qc_reports.py --refresh --local-root <mirror> --raw-root data/s3/hm2p-rawdata
# 3. write reports/qc/*.html
PYTHONPATH=src results/venv-qc/bin/python scripts/reports/build_qc_reports_html.py
```

`--reports rois --classifier-reference` adds the leave-one-session-out reference of
the classifier to the Suite2p page. The build needs plotly.

`make_qc_reports.py` only reads from S3 (profile `hm2p-agent`, override with
`HM2P_AWS_PROFILE`). Per-session summaries are cached in
`results/qc/cache/{report}/` (gitignored), so an interrupted run resumes;
`--refresh` ignores the cache, `--sessions` restricts to given `exp_id`s. The
report data go to `results/qc/data/{report}.json`.

The cache is keyed by session only: after a stage has been run again, collect with
`--refresh`. A collection with `--sessions` writes a data file that holds those
sessions only, and the build then removes the page assets of the other sessions;
collect once more without `--sessions` before building. The build reads
`results/qc/data/` of the checkout it runs in, so build where the data were
collected.

`--local-root DIR` (or `HM2P_DERIVATIVES_MIRROR`) points at a local mirror of
the derivatives bucket with the same keys; an object found there is read from
disk and not fetched from S3. With `--offline`, S3 is not contacted at all and
an object missing from the mirror counts as absent. `--raw-root DIR` (or
`HM2P_RAWDATA_MIRROR`) does the same for the raw-data bucket; it is read for
the cropped overhead videos (`rawdata/{sub}/{ses}/behav/*.camera-cropped.mp4`)
behind the frame viewer of the tracking page and the clips of the syllables
page.

`build_qc_reports_html.py` reads `metadata/imaging/qc_signoff.csv` each time it runs
and embeds the rows of the page's stage, so recording a sign-off needs a
rebuild of the page but not a new collection.

The session flags a page shows (`exclude`, `primary_exp`, `Notes`) are sheet
entries too. The build reads them from `metadata/imaging/experiments.csv` each time
and replaces the values stored with the collected data, so a change of a flag
needs a rebuild only. For a page whose collected data file is no longer on
disk, `--from-pages` takes the data from the built page in `reports/qc/` and
writes the page again with the current flags and sign-off rows; the measured
values on such a page are those of its last collection. All six pages were
rebuilt this way on 2026-12-19 after the flag changes of sessions
20210920_11_09_37 and 20221117_13_20_31 and the new notes of the three
sessions once noted as camera sync problems.

Code: per-session summaries in `src/hm2p/qc/` (pure functions, unit-tested);
templates in `scripts/reports/templates/qc_*.html` with shared helpers in
`qc_common.css` / `qc_common.js`.

## What each page checks

The pages use the full width of the window; the summary and the reading notes
flow into two or three columns on wide windows. Every page opens with a dated
"Summary and assessment" section: a written assessment of what the stage
needs (whether the DLC model needs more training, what the Suite2p stage
needs, whether the synchronisation is sound, whether stage 3 needs changing,
whether stage 4 needs re-running, whether the syllable fit needs redoing),
with the evidence on the page that it rests on. It is prose in the page
template (`scripts/reports/templates/qc_<page>.html`), not computed, and must be
revised when the data change. Every page has the sign-off column. Every page
except the behaviour page also has the "Exclude flag vs checks" column, a
worst-first session order, a per-session box of the checks at problem and
warning level, and a "Sign-off criteria" section. The behaviour page describes
the route through the maze: it has no check levels, lists the sessions by date
and shows the sign-off of the movement stage. On the syllables page each
acceptance criterion that is not met is a check at warning level, and meeting
at most one of the four is a check at problem level (agreed 2026-12-02).

### Tracking

Raw DeepLabCut output before filtering. DLC 3 (PyTorch) likelihoods are not
calibrated probabilities (typically 0.1–0.5 for correct detections), so no
fixed likelihood cut-off is used to score a session. The page shows per-keypoint
likelihood distributions with the 25th percentile (the kinematics stage's
cut-off until 2026-10; it now applies a fixed cut-off, 0.5 by default, read
from `kinematics.h5`), a 10 s timeline, the lowest-confidence
stretches to check in the video, and checks from `hm2p.pose.quality`:

| Check | Definition | Warning / problem |
| --- | --- | --- |
| Jumps | frame-to-frame displacement > 150 cm/s; the page reports the fraction of frames in which any keypoint jumps, the sign-off judges each keypoint separately (see "Pass criteria: tracking") | > 0.5 % / > 2 % of frames |
| Kept but off the mouse | keypoint with likelihood at or above the stage 3 cut-off and more than 100 mm from the `mouse_center` keypoint (`hm2p.qc.tracking.confident_off_animal`); reported per keypoint, for the head-direction keypoints together and for the body-position keypoints together, as a fraction of all frames | none agreed (added 2026-11-29) |
| Ear swaps | left ear on the minority side of the nose→neck axis within the session | > 1 % / > 5 % |
| Left ear side | fraction of frames with the left ear on the positive side; must fall on the same side of 50 % as most sessions (catches whole-session left/right mislabelling) | — / other side |
| Ear-distance, body-length outliers | > 3 robust SD (3 × 1.4826 MAD) from session median, or NaN | > 2 % / > 10 % |
| Nose-to-tail order | keypoints out of anatomical order along the body axis | > 5 % / > 15 % |
| Dark − light likelihood | median over keypoints | < −0.03 / < −0.08 |
| Brightness step at light switch | median over switches of (brightness 20 s after − 20 s before), lights-on minus lights-off sign, relative to the median brightness (from `analysis/…/illumination.h5`) | > 2 % / > 5 % either way |

Also on the page:

- **Session order, sign-off and verdict columns.** The cross-session table is
  sorted worst first (checks at problem level, then at warning level) and shows
  each session's row of the sign-off sheet. Selecting a session lists its checks
  at problem and warning level in words.
- **Jumps per keypoint.** A second cross-session table with the jump fraction
  of each of the eight keypoints, each scored against the same levels.
- **Files that go with the pose file.** Frame counts of the pose file,
  `kinematics.h5` and the DLC meta file; whether the model id stored in
  `kinematics.h5` and in the file beside the annotated video
  (`results/qc/videos/tracking-<exp_id>.provenance.json`) equals the model in use; the
  pixel size of the video DLC ran on. A mismatch counts
  as a check at problem level.
- **Frame viewer.** Per session about 15 still frames: the lowest-ranked frame
  in each of the eight low-confidence 10 s bins, the middle of the two longest
  ear-swap runs, the two largest jumps (for an out-and-back error, the frame
  where the keypoint is displaced) and three random reference frames, at least
  1 s apart (`hm2p.qc.frames.select_review_frames`). The frames are taken from
  the raw overhead video resampled with `ffmpeg -i … -r 30` (constant frame
  rate), which is how `scripts/pipeline/run_dlc_retrain.py` made the DLC input; they are
  used only when the resampled frame count equals the pose file's; otherwise the
  session has no still frames and the page says so. The page draws the
  raw keypoints over the frame (filled at likelihood ≥ the pipeline cut-off,
  0.5 from `kinematics.h5` attrs, open below), the skeleton, and the stage 3
  head and body position and head direction mapped back into video pixels by
  undoing the stage 3 scale, orientation rotation (rotation centre = mean of
  all raw keypoint positions, as in `apply_orientation_rotation`) and
  perspective correction (`hm2p.kinematics.perspective.undo_perspective`).
  Clicking a
  row of the low-confidence table opens its frame. Frames are a lazily loaded
  asset, `results/qc/assets/tracking/frames-<sub>_<ses>.json` (grey JPEG,
  quality 70, full 832 × 608 resolution; ~1 MB per session). Collecting them
  downloads each raw video (~140 MB) and decodes it once (~3 min per session);
  `--no-tracking-frames` skips this.
- **Displacement trace.** Largest frame-to-frame displacement per keypoint (or
  over all keypoints) in 2 s bins, log scale, with the jump threshold.
- **Video brightness.** Mean frame brightness at 1 Hz with the DAQ light
  epochs.
- **DLC model.** `dlc-champion.json`, the list of the models used so far
  (`dlc-champion-history/promotions.log`), and the error on labelled frames
  that were left out of the training, per keypoint: number of points, median,
  95th percentile, and the share further than 20 px from the labelled place
  (`hm2p.qc.tracking.heldout_errors`, from `models/_per_bodypart_eval.json` of
  the training run named in `dlc-champion.json`).

#### Annotated tracking videos

Added 2026-12-02. `scripts/reports/render_tracking_qc_videos.py` renders one H.264
video per session (832 x 704, tracking frame rate, about 50 to 200 MB) into
`results/qc/videos/tracking-<exp_id>.mp4`. The folder is not in git. The
tracking page plays the video of the selected session from that folder when
the page is opened from the repository (`reports/qc/qc-tracking.html`), and moves
it to the moment of a still frame chosen in the frame viewer.

Each frame shows the eight keypoints the pipeline uses (filled: kept by
stage 3; ring: below the likelihood cut-off), keypoints kept by stage 3 but
more than 100 mm from the body centre (red, with a line from the body centre,
their names and a red border), and the stage 3 head position and head
direction. A strip under the picture covers the whole session: red where
keypoints are off the mouse, darker where the lights are off, and a band where
`bad_behav` is set (`hm2p.qc.tracking_video`).

When `kinematics.h5` records a limit of the stage 3 filter for keypoints off
the mouse (attribute `max_dist_from_centre_mm`), a keypoint that passes the
likelihood cut-off and is removed by that filter is drawn as an amber cross,
named in an amber line under the picture and marked in amber on the strip. It
is then no longer counted as "kept but off the mouse". `--kinematics` reads
the stage 3 outputs of one session from another file, for a trial run that
has not been uploaded.

The pose file and `kinematics.h5` are read from a local mirror of the
derivatives bucket (`--mirror`) and the background from a local copy of the
cropped overhead video (`--raw-root`), resampled with `ffmpeg -r 30` as it was
for DeepLabCut, so frame *n* of the annotated video is frame *n* of the pose
file. Until 2026-12-27 the background was `labelled_pipeline_30fps.mp4`
(416 x 304, with the points of the earlier rendering drawn in). The head
position is drawn where it is in the image, that is with the perspective
correction of stage 3 undone. Beside each video a `.provenance.json` file records
the model id, the frame counts and the counts of drawn errors. A session takes
4 to 5 min with three running side by side on the Mac.

### Movement metrics

Frame timing (gaps > 2× median interval), head direction and position missing
after filtering (warning > 2 %, problem > 10 %), agreement of the separate
head-direction estimators stored in `kinematics.h5` with the ear-based estimate
(nose-neck median |Δ| warning > 20°, problem > 40°), implausible speed
(> 100 cm/s) and AHV (> 1500 °/s), head vs body speed, filtered vs raw maze
position, occupancy, and whether the session was computed with the DeepLabCut
model in use. Since 2026-12-28 also the share of time in each movement state
(still, on the spot, travelling, unknown; `move_state` in `kinematics.h5`) and
the number of state changes. A two-minute excerpt around a light switch shows the traces.
`bad_behav` intervals are drawn as red bars on the session timeline and the
excerpt.

Added 2026-11-29 (`hm2p.qc.movement._head_body`, `axis_agreement`), with the
sign-off column, the exclude-flag column and a worst-first order:

| Check | Definition | Warning / problem |
| --- | --- | --- |
| Head > 100 mm from body | stage 3 head position more than 100 mm from stage 3 body position (keypoints off the animal that passed the likelihood cut-off) | > 0.5 % / > 2 % |
| HD vs body axis | head direction against the body-to-head vector in mm coordinates: whether HD − θ ("direct") or HD + θ ("mirrored") is concentrated, θ = atan2(Δy, Δx), and its circular mean | — / frame differs from the majority of sessions, or offset > 30° from theirs |
| HD opposite to travel | body faster than 10 cm/s: head direction more than 135° from the direction of travel | > 10 % / > 20 % |
| HD vs maze frame | as HD vs body axis, with the direction of travel in maze coordinates (`x_maze`, `y_maze`) | — / differs from the majority |

The levels of these four checks and the statuses on the page were agreed on
2026-11-29. In the 2026-11-29 build, head direction relates to the mm
coordinates in the same way in all 26 sessions (mirrored, offset near 180°),
and to the maze coordinates in that way only in the 16 sessions with
`orientation = 0`; the 10 sessions with `orientation` 90 or 180 show four other
relations (direct near 180°, direct near −90°, direct near 90°, mirrored near
−90° or 10°).

#### Maze frame and orientation (fixed 2026-12-04)

The differences in "HD vs maze frame" above had one cause. The videos the
tracker ran on were made by the legacy pre-processing, which had already
turned the video of the seven sessions with `orientation = 90` by 90 degrees
counter-clockwise (they show the maze in its standard orientation: wide
inner block at the top, two small blocks at the bottom). Stage 3 turned the
keypoints by the `orientation` value a second time, and used the maze
corners of `meta.txt` as stored, in four different orders and two different
frames. The three sessions with `orientation = 180` are different: their
video was not turned and shows the maze turned by 180 degrees, and a second
defect (the tilt estimate returned −90° for their corner order) made the
applied rotation 90° in two of them.

`hm2p.kinematics.maze_frame` now puts the maze outline and the camera centre
into the frame of the tracked video (corners from the `_raw` fields minus the
crop offset, turned with the video where the crop is taller than wide) and
works out the rotation still to apply: nothing for `orientation = 90`, 180
degrees for `orientation = 180`, plus the tilt of the maze (under 1°).
Keypoints, corners and camera centre are turned about one centre.

Evidence, from the pose files and `meta.txt` of all 26 sessions:

- The tracked video is wider than high in every session, and so is the range
  of the body centre. In the seven turned sessions the crop recorded in
  `meta.txt` is taller than wide (for example 672 × 832 for a 832 × 672
  video).
- The maze is symmetric left to right and not top to bottom, so the fraction
  of body-centre positions inside the maze polygon tests the frame. With the
  outline turned counter-clockwise with the video it is 99.9 to 100 % in the
  seven turned sessions (8 to 44 % with the crop-frame corners unturned;
  88 to 96 % turned by a further 180 degrees). In the three sessions with
  `orientation = 180` it is 95.4 to 99.1 % as the video shows the maze and
  99.8 to 99.9 % turned by 180 degrees.
- One session (20221003_14_36_54) holds a 4 × 4 px placeholder in the `_raw`
  corner fields; its outline is taken from the stored corners with x and y
  exchanged back.

Result of a local re-run of stage 3 for all 26 sessions (2026-12-04, not
uploaded, with the filter for keypoints off the mouse): 98.4 to 100 % of
body positions inside the maze polygon before clipping (99.5 % or more in
all sessions but the excluded 20220804_13_52_02), and "HD vs maze frame" is
the same in all 26 sessions (mirrored, offset within 18° of 180°).

Not settled by these data: whether the turn of the `orientation = 180`
sessions is a turn of the camera or of the maze in the room. In both cases
the maze coordinates and head direction are now in the frame of the maze in
its standard orientation.

`kinematics.h5` records `orientation_deg` (the rotation applied),
`sheet_orientation_deg`, `remaining_turn_deg`, `video_turned`,
`maze_roi_source`, `maze_corners_px` and `maze_inside_frac`. Two columns on
the page read these attributes (no level set): "Removed as off the mouse"
(largest per-keypoint fraction of frames removed by the stage 3 filter) and
"Body inside maze". Files written before this change show a dash.

#### Implausible speeds (rules added 2026-12-04)

After the filter for keypoints off the mouse and the maze frame fix, most
sessions still had angular head velocity above 1500 °/s in 0.1 to 0.5 % of
frames and a few had body speed above 100 cm/s. Over all 26 sessions there
were 2,894 events above 1000 °/s; in 81 % of them head direction changed by
more than 100 degrees, and 46 % of those were followed within 3 s (median
0.13 s) by a jump back.

**What the video shows.** Frame strips of the cropped 100 fps video were
made around 22 sampled events in each of two sessions (20220804_11_21_59,
the kept session with the most events, and 20210920_11_09_37, in which the
cable often lies over the animal). None of the events was a clear fast turn
of the head. They were:

- head and tail exchanged on a stretched animal (all head keypoints move to
  the tail end together, so the separate head-direction estimates agree);
- head keypoints placed on the body, or the nose on the cable;
- the animal partly out of view: at the dark left edge of the arena, behind
  a wall, rearing, or under the cable;
- a curled animal, where head and body keypoints lie close together.

In these frames the keypoints pass the likelihood cut-off and lie on the
animal, so neither earlier filter removes them.

**Rules** (`hm2p.kinematics.plausibility`, applied in
`hm2p.kinematics.compute`). They do not correct a frame; they set the value
to NaN and record the reason per frame in `hd_reason`, `head_reason` and
`body_reason` (0 reported, 1 too few estimates or keypoints, 2 estimates
disagree, 3 jump and back, 4 over a limit).

1. *Agreement.* Head direction is the confidence-weighted circular mean of
   the estimates that agree. The estimate furthest from the mean is dropped
   while it is more than 30 degrees from it; at least two estimates must
   remain within 30 degrees of the mean. Two against two is not reported. A
   frame that has only one estimate is reported as that estimate.
2. *Jump and back.* A jump is a change of head direction of more than
   100 degrees within 3 frames. Where head direction returns to within
   60 degrees of its value before the jump, by a second jump, no more than
   3 s later, the frames in between are not reported. A jump that is not
   reversed in that time is left alone: it cannot be decided which side of
   it is wrong.
3. *Support.* Body position needs two of its three keypoints. Head position
   is reported from one estimate.
4. *Limits.* What is still above 1500 °/s (head direction), 100 cm/s (body
   position) or 150 cm/s (head position) is not reported, with two frames
   either side.

The limits are the fields of `PlausibilityLimits`, set under
`pose_plausibility` in `config/pipeline.yaml` (`null` switches the rules
off) and recorded in `kinematics.h5` as `plausibility` and
`plausibility_<limit>`, with the fraction of frames per reason as
`hd_reason_frac_<reason>`, `head_reason_frac_<reason>` and
`body_reason_frac_<reason>`. `scripts/pipeline/run_stage3_kinematics.py` takes
`--no-plausibility` and `--limit NAME=VALUE` for comparisons.

**Trial** (2026-12-04, stage 3 run locally for all 26 sessions, nothing
uploaded). Three versions were compared: no rules; a strict version that
required two agreeing estimates in every frame for head direction and two
of three estimates for head position; and the default above, which accepts
a lone estimate.

Percentage of frames over the 26 sessions (median; largest session):

| | No rules | Strict | Default |
| --- | --- | --- | --- |
| Angular head velocity above 1500 °/s | 0.133; 0.478 | 0.000; 0.002 | 0.000; 0.000 |
| Angular head velocity above 1000 °/s | 0.33; 1.13 | 0.04; 0.11 | 0.04; 0.11 |
| Body speed above 100 cm/s | 0.002; 0.429 | 0.000; 0.000 | 0.000; 0.000 |
| Head speed above 150 cm/s | 0.004; 0.696 | 0.000; 0.000 | 0.000; 0.000 |
| Head direction missing | 0.56; 6.65 | 3.42; 14.51 | 3.22; 10.12 |
| Head position missing | 0.70; 9.71 | 3.00; 20.35 | 0.73; 9.72 |
| Body position missing | 0.03; 4.83 | 0.10; 5.82 | 0.10; 5.82 |

The strict version was run before the limits were applied repeatedly; one
frame in one session stayed above 1500 °/s.

With the default rules no session has a frame above 1500 °/s, 100 cm/s
(body) or 150 cm/s (head); without rules all 26 sessions have frames
above 1500 °/s. Of the 6,182 frames above 1000 °/s without rules, 5,102
(82.5 %; 54.5 to 93.6 % per session) are not reported with the default
rules, and of the 588 frames with body speed above 100 cm/s, 570 (96.9 %)
are not.

Head direction not reported with the default rules, by reason (median and
range over sessions, % of frames): no usable estimate 0.56 (0.01 to 6.65;
these frames are missing without the rules as well), estimates disagree
1.49 (0.26 to 3.50), jump and back 0.91 (0.17 to 2.50), over the limit
0.05 (0.00 to 0.27).

The strict version and the default remove the same fast frames. The
strict version loses more: head direction in sessions where the nose is
often hidden (20210923_15_05_14: 10.0 against 5.0 %; 20211028_10_22_38:
14.5 against 7.9 %), and head position in every session (median 3.0
against 0.7 %). The default was chosen for that reason (decision of
2026-12-04).

By the levels agreed for "Head direction missing" (warning above 2 %,
problem above 10 %), 20 sessions are above 2 % with the default rules (4
without rules) and one is above 10 % (20220531_11_06_13, 10.1 %; 6.7 % of
its frames have no usable estimate without the rules). The levels were
agreed before the rules existed and have not been revisited.

Effect on the other outputs: the fraction of frames classed as active
falls by at most 1.2 points (median 69.0 to 68.6 %), and the mean body
speed by at most 1.2 cm/s (20220804_13_52_02, excluded; 0.7 cm/s in
20220531_11_06_13; under 0.3 cm/s in all other sessions).

Per session, % of frames missing (sorted by head direction with the
default rules):

| # | Session | Excluded | HD: no rules | HD: strict | HD: default | Head position: no rules | strict | default |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 13 | 20220531_11_06_13_1117217 |  | 6.65 | 11.05 | 10.12 | 7.05 | 10.15 | 7.88 |
| 5 | 20211028_10_22_38_1114356 | yes | 4.68 | 14.51 | 7.88 | 9.71 | 20.35 | 9.72 |
| 19 | 20220804_13_52_02_1117646 | yes | 1.85 | 12.89 | 6.87 | 5.79 | 17.75 | 7.35 |
| 2 | 20210920_11_09_37_1114356 |  | 0.85 | 8.22 | 6.72 | 1.98 | 9.57 | 2.10 |
| 7 | 20211029_13_50_08_1115465 |  | 1.64 | 6.88 | 6.06 | 2.36 | 6.75 | 2.44 |
| 17 | 20220802_15_06_53_1117646 |  | 2.96 | 6.37 | 5.65 | 3.23 | 5.91 | 3.28 |
| 18 | 20220804_11_21_59_1117646 |  | 0.74 | 5.98 | 5.04 | 1.28 | 4.08 | 1.93 |
| 3 | 20210923_15_05_14_1114356 |  | 2.77 | 10.03 | 4.97 | 6.65 | 9.88 | 6.73 |
| 15 | 20220608_15_27_32_1117217 |  | 1.66 | 5.37 | 4.82 | 1.92 | 4.19 | 2.21 |
| 4 | 20210924_16_09_21_1114356 |  | 1.03 | 6.95 | 3.90 | 3.44 | 8.21 | 3.45 |
| 6 | 20211028_11_25_50_1115465 |  | 0.98 | 4.40 | 3.82 | 1.29 | 5.38 | 1.29 |
| 21 | 20221004_10_42_58_1118023 |  | 0.63 | 3.98 | 3.47 | 1.08 | 3.94 | 1.08 |
| 8 | 20211102_15_11_34_1115465 |  | 0.12 | 3.54 | 3.46 | 0.13 | 0.61 | 0.14 |
| 26 | 20221117_13_20_31_1118317 | yes | 0.53 | 3.27 | 2.97 | 0.78 | 1.19 | 0.78 |
| 1 | 20210823_16_59_50_1114353 |  | 0.15 | 3.02 | 2.92 | 0.16 | 0.91 | 0.16 |
| 14 | 20220601_13_53_18_1117217 |  | 0.27 | 3.29 | 2.82 | 0.50 | 2.80 | 0.68 |
| 10 | 20211216_14_36_39_1115816 |  | 0.42 | 3.02 | 2.72 | 0.56 | 3.19 | 0.69 |
| 16 | 20220608_16_22_06_1116994 |  | 0.28 | 2.60 | 2.51 | 0.33 | 1.25 | 0.35 |
| 9 | 20211203_15_10_27_1115464 |  | 0.32 | 2.44 | 2.17 | 0.34 | 0.86 | 0.34 |
| 20 | 20221003_14_36_54_1118020 |  | 0.10 | 2.14 | 2.01 | 0.13 | 0.92 | 0.13 |
| 23 | 20221018_10_56_17_1117788 |  | 0.15 | 2.11 | 1.74 | 0.59 | 1.49 | 0.59 |
| 24 | 20221115_13_27_42_1118213 |  | 0.15 | 1.53 | 1.40 | 0.18 | 0.62 | 0.18 |
| 12 | 20220411_16_45_08_1116663 |  | 0.15 | 1.41 | 1.32 | 0.15 | 0.50 | 0.15 |
| 22 | 20221010_11_43_35_1118018 |  | 0.01 | 1.28 | 1.22 | 0.07 | 1.13 | 0.07 |
| 11 | 20220408_15_01_57_1116663 |  | 0.59 | 1.21 | 1.04 | 0.61 | 1.09 | 0.64 |
| 25 | 20221116_14_31_12_1118320 |  | 0.19 | 1.26 | 0.97 | 0.32 | 1.08 | 0.32 |

Video check with the default rules, same 22 sampled events per session:
in 20210920_11_09_37 the fast frames are not reported in all 22 strips
(in one, two frames with the nose on the cable before the jump stay). In
20220804_11_21_59, of the 12 strips looked at, the fast frames are not
reported in 8; in 2 nothing is removed (a curled or rearing animal whose
head direction changes at up to about 1000 °/s, below the limits and
without a jump back); in 1, two wrong frames after the removed stretch
stay; 1 was missing without the rules.

**What the rules do not do.**

- A jump that is not followed by a jump back within 3 s stays, with the
  frames after it (seen for a curled animal, and for two frames with the
  nose on the cable before a jump).
- A few correctly tracked frames next to a removed stretch are removed with
  it (padding, and the frames between a jump and its reversal).
- Steps between two consecutive reported frames that correspond to more
  than 1500 °/s remain (median 16 per session, at most 40; 152 and 463
  without rules): the stored
  angular head velocity is a smoothed central difference and is below the
  limit there, or is itself missing next to a gap.
- Single-frame steps of the body position of more than 3.3 cm (100 cm/s
  between two frames) remain in small numbers; the stored body speed is
  smoothed and below the limit. One cause is the body position changing
  when one of its three keypoints is missing in a frame.

Times (corrected on 2026-12-25; the stored files are older). An imaging time
stamp is the last scan line of its frame, so stage 5 now reads the behaviour at
the middle of the scan, half a frame period (52 ms) earlier. Before that it was
read at the stamp, and the pose frames were 40 ms late at the start of a
recording and right at the end (`docs/hd-computation.md`, "Time of each frame").
A check that uses neither rule: the brain image moves when the head turns. The
lag between turning speed and image movement (rank correlation against lag,
averaged over the 26 recordings, peak read per quarter of the recording) drifted
by -20 ms from the first to the last quarter with the old times (95 % interval
-30 to -8, bootstrap over recordings) and by 4 ms (-7 to 18) with the new ones.
The imaging frame in which the lights switch is the right one at 809 of 809
switches (370 before; the others were one frame early).

Stages 5 and 6 (prepared 2026-12-04; run on files with these gaps on 2026-12-06, see
"Re-run of stages 3, 5 and 6").
Stage 5 interpolates a signal linearly between the two camera frames either
side of an imaging frame, so an imaging frame next to a missing camera
frame is missing as well. The three reason arrays are resampled as
categories (`hm2p.sync.align.resample_reason_to_imaging_rate`): the code of
the nearest camera frame, or of the other camera frame where the nearest
one is reported and the interpolated signal is missing, so that in
`sync.h5` a code is non-zero exactly where its signal (`hd_deg`,
`x_head_mm`, `x_body_mm`) is missing. `sync.h5` carries the stage 3 settings
`plausibility`, `max_dist_from_centre_mm`, `sheet_orientation_deg`,
`remaining_turn_deg` and `maze_inside_frac` from `kinematics.h5`, and
`analysis.h5` the first four from `sync.h5`; a file without them was made
from kinematics written before these changes.

Frames without head direction in stage 6 (fixed 2026-12-05). The functions
that bin head direction (`compute_hd_tuning_curve` and with it the shuffle
test, gain, stability and junction measures; head-direction occupancy;
noise correlations; the template and population-vector decoders; mutual
information and synergy; the population-vector correlation) digitised the
angle and clipped the bin index. `np.digitize` puts NaN after the last
edge, so a frame without head direction was counted in the last bin (350
to 360 degrees) with its activity. The files on S3 were made with this
defect: in the three sessions examined the last bin held 8, 52 and 98 such
frames beside 318, 335 and 211 frames that belong there. With the stage 3
rules above it would have held 196, 731 and 766. All these functions now
leave out frames in which head direction is not finite
(`hm2p.analysis.tuning.frames_with_hd`), and the per-cell analysis counts
only such frames towards the minimum of 100 frames for a head-direction
result. Functions that use head direction without binning it
(`inout_auroc`, `egocentric`, `maze_memory`, `maze_geometry`,
`population_maze`, `maze_dynamics`, `topology`, `rastermap_analysis`) were
not examined; there a NaN propagates into the result and is not counted in
a bin.

For a trial that writes nothing to S3, `scripts/pipeline/run_stage5_sync.py` takes
`--local-out <dir>` (saves `<exp_id>.sync.h5` there) and
`--kinematics-dir <dir>` (reads the files of
`run_stage3_kinematics.py --local-out`), and `scripts/pipeline/run_stage6_analysis.py`
takes `--local-out <dir>` and `--sync-dir <dir>`. The input options are
refused without `--local-out`, so a file made from local inputs is never
uploaded.

The movement page shows the reasons as columns ("HD: no usable estimate",
"HD: estimates disagree", "HD: jump and back", "HD: over the AHV limit",
"Head position not reported", "Body position not reported"; no level set)
and the limits in the per-session box. The annotated tracking videos
(`scripts/reports/render_tracking_qc_videos.py --kinematics`) mark the frames that
are not reported in grey on the timeline and name the reason under the
picture.

Also on the page:

- **Trajectory map.** Every third frame (10 Hz) of the filtered body position
  (`x_maze`, `y_maze`) over the 23 maze cells, coloured by speed (capped at the
  95th percentile), head direction (cyclic scale) or light state, with the raw
  position (`x_maze_raw`) as an optional overlay and `bad_behav` frames marked.
  Lazily loaded asset `results/qc/assets/movement/traj-<sub>_<ses>.json`
  (~0.45 MB per session).
- **Bout durations.** Active and inactive bouts (runs of the frame-wise
  `active` state, outside `bad_behav`), lights on vs off, on a log time axis.
  Bouts that touch a light switch, a `bad_behav` interval or the session edge
  are censored and counted separately (`hm2p.qc.movement.bout_lengths`).

### Syllables

Identifies the fit from `syllables.provenance.json` and scores each session
against four acceptance criteria, set in June 2026: median bout 300–500 ms,
20–40 syllables cover 80 % of frames, usage entropy ratio 0.6–0.8, < 5 %
single-frame bouts. The fit of 2026-06-01 (kappa 1e6, 10 components, 100
iterations, no first stage with the autoregressive model alone, no estimate of
the keypoint noise) failed them: two syllables covered about 70 % of frames, 15 %
of bouts were one frame long and the median bout was about 200 ms. In a sweep of
kappa from 1e3 to 1e6, run without that first stage, the median bout stayed
between 67 and 233 ms, so kappa alone was not the cause. The current fit has both
stages. For power-law usage the two usage criteria are only
met together in a narrow range, so a small miss on one of them is not by itself
a reason to reject a fit. Also: usage across sessions, ethogram, per-syllable
median speed and |AHV|, light vs dark usage, and bout-to-bout (not frame-level)
transitions.

**What each syllable is** (`hm2p.qc.syllable_media`; pooled over the sessions
collected in the run). For the most-used syllables covering 95 % of frames (at
most 30), following the grid movies and typical-trajectory plots of
keypoint-MoSeq (Weinreb et al. 2024):

- *Grid movie*: up to 9 bouts, from different sessions where possible, picked
  with a fixed seed (1000 + syllable id) among bouts within 25 % of the
  syllable's median duration. A bout is skipped if its clip overlaps
  `bad_behav` frames or if neck, tail base or body centre have DLC likelihood
  < 0.5 in more than 10 % of its frames. Clips run from 10 frames before onset
  to 10 after offset (at most 75 frames), are cut from the cropped overhead
  video DLC ran on (`*overhead.camera-cropped.mp4`, resampled with
  `ffmpeg -r 30`; no keypoints drawn in), cropped to a 180 mm square around
  `mouse_center` and rotated so tail base → neck at onset points up (fixed for
  the clip), and tiled 3 × 3 at 120 px. An orange border marks the bout. A
  session whose pose coordinates do not fit inside the frame size of the video
  gets no clips.
  Each grid is an H.264 mp4, base64 in
  `results/qc/assets/syllables/syl_<id>.json` (loaded lazily by the page;
  about 60–120 kB each).
- *Average trajectory*: DeepLabCut keypoints of the model in use (likelihood < 0.5 removed, gaps
  ≤ 5 frames interpolated, 5-frame rolling median, via `movement`) in the
  egocentric frame of each bout onset, in mm, averaged over all usable bouts,
  frames −5 to +30. The egocentric frame uses camera-pixel keypoints, not the
  maze-frame keypoints in kinematics.h5 (reflected in some sessions).
- *Turn rate*: mean angular velocity of the neck → nose direction in the camera
  image, + = counter-clockwise seen from above (left turn). The left/right ear
  order in the camera image is checked per session; a session where it is
  reversed in > 80 % of frames would be flagged and its x axis and turn sign
  flipped.
- *Occupancy*: syllable frames per 0.25-cell bin of `x_maze`, `y_maze`, and the
  same divided by the occupancy of all good frames.

Per-session inputs are cached in `results/qc/cache/syllables_media/`
(`<exp_id>.json` + `.npz`); grid movies are re-rendered only when the bout
selection changes (or with `--refresh`). The video is read sequentially rather
than by seeking.
Options: `--no-syllable-media`, `--no-syllable-clips`, `--tmp-dir` (where the
video and tile clips are written while rendering).

### Cell classification

Reference accuracy: leave-one-session-out predictions on the manually labelled
legacy sessions in `/data/s2p`, refitting with the champion's training recipe (hyper-parameters, balanced class weights, training-fold medians for
missing features) (`hm2p.qc.rois.cv_reference`); confusion matrix, per-class
precision/recall/F1, calibration, checked against the acceptance criteria in
`docs/soma-classifier.md` (macro F1 ≥ 0.85, each class ≥ 0.7, < 5 % artefacts
called soma). Per session: class counts, ambiguous ROIs (max probability
< 0.6), agreement between `roi_class.npy` and `ca.h5` `roi_types` (different
integer codes, recoded), whether re-applying the current model to recomputed
features reproduces the stored labels, ROI outlines on the mean image, and each
of the 26 features against the manual-label distributions (domain shift).

Suite2p inspection (`hm2p.qc.roi_assets`), loaded per session from
`reports/qc/assets/rois/<sub>_<ses>.js` when a session is selected:

- ROI map background: mean, enhanced mean (`meanImgE`), maximum projection or
  correlation image (`Vcorr`) at full resolution. `max_proj` and `Vcorr` are
  stored by Suite2p cropped to `ops["yrange"]` / `ops["xrange"]` and are placed
  back at that offset, so they line up with the ROI pixel coordinates.
- Selected ROI: a 41 × 41 px close-up with the Suite2p pixel weights (`lam`),
  the `stat.npy` fields (npix, radius, aspect_ratio, compact, skew, std,
  footprint), the `iscell.npy` probability (stage 1 overwrites `iscell.npy`
  with the classifier output, so this equals P(soma)) and the `ca.h5` `roi_qc` metrics
  with pass / fail against the thresholds in `hm2p.calcium.qc`.
- Traces of the soma and dendrite ROIs only (artefacts are not stored): Suite2p
  F and Fneu, FISSA `F_corr`, dF/F and CASCADE expected spikes per frame, with
  dark epochs shaded. Stored as int16; when the session would exceed
  `TRACE_BUDGET_BYTES` (2.5 MB) the traces are averaged over the smallest
  number of frames that fits, which the page states.
- `roi_qc` distributions by predicted class with the thresholds, and the
  registration offsets (`xoff`, `yoff`) and `corrXY` per frame.

Cached summaries from before the asset existed have no `asset` key; re-collect
with `python scripts/reports/make_qc_reports.py --reports rois --refresh` (the page
then shows the downscaled inline mean image only).

#### ROI browser

Added 2026-12-02. A section of the Suite2p page that steps through every ROI
of every session (6,884 in the 2026-11-05 collection): the ROI on the mean,
enhanced, maximum or correlation image, its trace, and its Suite2p and signal
statistics. The ROI type (all, soma, dendrite, artefact) and the order
(session then ROI index, or least certain first across sessions) are chosen
on the page; Previous / Next or the arrow keys step (Shift: ten at a time),
and stepping past the end of a session opens the next one.

Soma and dendrite ROIs use the full traces of the session asset. The other
ROIs use a second lazily loaded asset per session,
`results/qc/assets/rois_all/<sub>_<ses>.json` (built to
`reports/qc/assets/rois_all/`): dF/F in one-second means with 8-bit precision
(`hm2p.qc.roi_assets.lowres_traces`), about 15 MB for the 5,842 such ROIs.

#### Suite2p run (session checks)

Added 2026-11-29 (`hm2p.qc.suite2p.suite2p_checks`, from `ops.npy`, `stat.npy`,
`F.npy`, the ROI classes and the frame count and imaging rate in `ca.h5`). The
first table on the page lists the sessions worst first with the sign-off
status.

| Check | Definition | Warning / problem |
| --- | --- | --- |
| Soma ROIs | number of ROIs classified soma | < 10 / < 5 |
| Soma failing signal checks | soma ROIs outside a calcium-stage display threshold (event SNR, decay τ, neuropil correlation, active fraction; not bleaching) | > 25 % / > 50 % |
| Frame counts | `F.npy` frames = `ops["nframes"]`; `ca.h5` frames = `F.npy` frames | — / not equal |
| Frame rate | `ops["fs"]` within 1 % of the imaging rate in `ca.h5` | — / differs |
| Bad frames | `ops["badframes"]`, frames Suite2p excluded from detection | > 1 % / > 5 % |
| Low-correlation frames | `ops["corrXY"]` below half the session median | > 5 % / > 10 % |
| Shift, large shifts, drift, largest step | rigid offset relative to the session median; fraction above 10 px; distance between median offsets of 60 s blocks (any two, and consecutive) | shown, no level |
| Raw F change | median over soma and dendrite ROIs of raw F, less the detector offset (`dark_level` in `ca.h5`), in the last 10 % of frames relative to the first 10 % | < −30 % / < −40 % |
| Overlapping pairs | soma or dendrite ROI pairs sharing more than half of the smaller ROI's pixels | ≥ 1 / — |

The levels were agreed on 2026-11-29. Suite2p wrote no z-position
estimate for these runs (`zcorr.npy` is empty), so drift in depth is not
scored; `zdrift_meanimg.h5` exists for 12 of the 26 sessions and is not read by
the page.

### Spike extraction

Per ROI: robust noise SD (MAD of frame differences), SNR (99th percentile /
noise), V&H and SD-threshold event rates and their frame-level Jaccard overlap,
CASCADE mean rate (Hz: CASCADE outputs expected spikes per frame, multiplied
here by the frame rate; existing ca.h5 files carry a `spikes_units`
attribute "spikes/s", which is incorrect, and `scripts/pipeline/run_cascade.py` now
writes "expected spikes per frame"), Spearman correlation of spikes
with dF/F, fraction of V&H
events containing CASCADE spikes, fraction of spike mass inside events, F0 drift
(last / first 5 %), fraction of frames with F below F0, plus the stored
`roi_qc` metrics. Per session: soma-mean dF/F and spike rate over time, pairwise
correlations, and the fraction of soma ROIs failing each threshold in
`hm2p.calcium.qc`. A 90 s trace viewer per ROI shows dF/F with both event masks
and the CASCADE rate, and the whole-session F with its F0 baseline.

Added 2026-11-29: the sign-off column, the exclude-flag column and a
worst-first order, and these session checks:

| Check | Definition | Warning / problem |
| --- | --- | --- |
| Soma ROIs | soma ROIs in `ca.h5` | < 10 / < 5 |
| Neuropil method, F0 method, CASCADE model | `neuropil_method`, `f0_method`, `spikes_model` in `ca.h5` | — / differs from most sessions |
| Recorded and present | dF/F denominator recorded; CASCADE spikes and both event masks present | — / not |
| CASCADE rate | session median over soma ROIs | > 3 Hz / > 10 Hz |
| Soma failing signal checks | soma ROIs outside at least one `hm2p.calcium.qc` threshold other than the bleaching slope | > 25 % / > 50 % |

These levels and the statuses on the page were agreed on 2026-12-02; the
other levels (SNR, Jaccard, events with spikes, spike–dF/F ρ, raw F
end / start) are those already listed above. In the 2026-11-29 build all 26
sessions carry the same neuropil method (FISSA), F0 method (rolling) and
CASCADE model.

### Synchronisation

Added 2026-11-29 (`hm2p.qc.sync.summarise_sync`). The page recomputes the
checks from the pulse times and the stored arrays, independently of the status
stage 5 writes into `sync.h5` (`hm2p.sync.diagnostics`), and shows that status
beside them.

| Check | Definition | Warning / problem |
| --- | --- | --- |
| Stored status | `sync_status` in `sync.h5` | — / a FAILED status |
| Other stored warnings | `sync_warnings` without `cross_start_offset_high` (every stored file carried it until the re-run of 2026-12-28; now none does) | any / — |
| Pulses − frames | imaging pulses in `timestamps.h5` minus frames in `sync.h5` | 1 / more than 1 |
| Imaging frames with camera | imaging frame times inside the camera pulse train | — / below 100 % |
| Imaging start | first imaging frame time minus first camera pulse, in imaging frame periods | more than 0.5 from 1 / — |
| Camera after imaging | last camera pulse minus last imaging frame | > 60 s / negative |
| Pose vs camera | pose frames / 30 fps minus camera pulses / camera rate | > 102 ms / > 300 ms |
| Largest interval deviation | largest absolute difference between a pulse interval and the median | camera > 2 ms, imaging > 10 ms / camera > 5 ms, imaging > 50 ms |
| Missing or duplicate pulses | intervals above 1.5 or below 0.5 of the median | — / any |
| Light half-period | median time between switches | more than 1 s from 60 s / — |
| `light_on` away from a switch | stored flag differs from the state given by the switch times more than one frame from a switch | — / any frame |
| Unmasked annotated 2P frames | frames in `bad_2p_frames` of `experiments.csv` not flagged in `sync.h5` | — / any |
| `bad_behav`, sync − sheet | seconds flagged in `sync.h5` minus seconds annotated in `bad_behav_times` inside the imaging window | > 5 s, or not annotated (`?`) / — |
| Light step lag | lag of the step in the mean neuropil trace at the light switches | shown where measurable, no level |

The levels were agreed on 2026-11-29.

Every page with a sign-off column (tracking, Suite2p, synchronisation) also has
an "Exclude flag vs checks" column: a session with `exclude = 0` and a check at
problem level on that page, or with `exclude = 1` and none, is marked.

Limits: the camera is infrared and does not record the room lights, so nothing
in these data ties a video frame to the DAQ clock other than the camera pulses.
The step in the neuropil trace at the light switches is large enough to time in
5 of 26 sessions and can be delayed by a response of the tissue, so it is shown
as a coarse check only.

### Maze route

Added 2026-12-23 (`hm2p.qc.behaviour.summarise_behaviour`). This page is a
description of the behaviour, not a check of a stage, and has no warning or
problem levels. It shows the sequence of maze squares the head visited
(`hm2p.maze.route`), the passes through the seven T-junctions
(`hm2p.maze.junctions`) and measures of both for the whole recording, its
thirds and the frames with the lights on and off
(`hm2p.maze.route_measures`). Its sign-off column shows the row of the
`movement` stage, whose output the route is made from. The rule, the checks
against video and the first description are in
[maze-route.md](maze-route.md).

The comparisons of parts of the recording over animals are computed when the
data are collected, over the recordings not marked `exclude` at that time; a
rebuild with `--from-pages` keeps them as they were.

## Findings, first full run (2026-10-06, all 26 sessions)

The dated sections from here on give scripts by their present path. Until 2 January 2027
they were directly in `scripts/`, without the subfolder.

Code fixes for 1–3 are on branch `feat/qc-reports`; the stored data still
need re-running.

1. **Head direction: the ear estimate pointed backwards.**
   `_ear_perpendicular_angle` was ~180° from the nose-neck, nose-head and
   head-neck estimates and from travel direction while running (median
   |HD − travel| 157° vs ~20° for nose-neck). The fused `hd_deg` averaged
   opposite vectors: per session (median) 15 % of frames on the backward side
   and 17 % 45–135° off; while running it was further from travel than
   nose-neck alone (median 31° vs 20°). Fixed in `kinematics/compute.py`
   (also the head-body angle, which read +90° for a straight mouse). Stage 3,
   5 and 6 outputs predate the fix.
2. **ROI classifier and Suite2p ran at 29.97 Hz.** Stage 1 on EC2 had no
   timestamps.h5, so `fps_from_timestamps` fell back to 29.97 Hz (imaging is
   9.64–9.77 Hz) for Suite2p and for `classify_session`. Re-applying the
   model at 29.97 Hz reproduces every stored label; at the imaging rate 71 of
   4023 labels change (soma 463 → 467, dendrite 392 → 442). The fallback is
   removed and `classify_session` now requires `fps`.
3. **CASCADE units.** The stored `spikes` array is the expected number of
   spikes per frame, not spikes/s. Labels, rate conversions (× fps) and count
   conversions (plain sums) are fixed; results that use a fixed spike-count
   threshold (`sp_fraction_bins_active`, `sp_isi_cv_s`) change on re-run.
4. **Two dF/F scales.** The 9 sessions with the original FISSA run (all
   Penk+, up to 2021-12-03) have median F0 45–180; the 17 reprocessed through
   the EC2 FISSA bridge in 2026-06 have median F0 0.3–9, so their dF/F noise
   is ~6× higher (0.20–0.67 vs 0.05–0.14). CASCADE rate follows the noise
   (Spearman ρ = 0.83 across sessions); V&H event rate does not (ρ = 0.19).
   All Penk⁻CamKII+ sessions are in the reprocessed group, so amplitude- and
   noise-sensitive measures remain confounded with processing.
   Checked 2026-10-07 on one session per group (sub-1115465/ses-20211029T135008,
   sub-1117646/ses-20220804T112159): the two groups use different neuropil
   methods although both are labelled `neuropil_method=fissa`. In the original
   group `F_corr = F_raw − a·Fneu` exactly (per-cell a ≈ 0.3, intercept 0,
   R² = 1.000), i.e. coefficient subtraction, most likely the
   `subtract_estimated_coefficient` fallback taken when FISSA raised. The
   bridge group is FISSA output (baseline ≈ 0, a ≈ 1.06, R² = 0.86), so its
   dF/F relative to its own F0 is inflated 10–40×.
5. **Syllables** (κ = 10⁶, 4 PCs, AR-only 50 + 200 iterations): 3–10
   syllables cover 80 % of frames in every session (criterion 20–40); median
   bout 600–1100 ms in 20 of 26 (criterion 300–500 ms); 3 sessions do not
   match the kinematics length. `pca_variance.json` was never saved (fixed in
   `run_kpms.py`).
6. **Classifier reference** (leave-one-session-out, 3762 labelled ROIs,
   23 sessions): macro F1 0.824; soma F1 0.87; dendrite F1 0.64 (precision
   0.58: 116 of 3212 artefacts predicted as dendrite). Fails the dendrite
   criterion (≥ 0.7); artefacts labelled soma 1.5 % (passes).
7. **Tracking** is good in most sessions: ear side consistent in all
   sessions, no light/dark likelihood difference. Worst included session
   20220804_11_21_59 (13 % frames with a jump, 13 % out of nose-to-tail
   order, 11 % body-length outliers).
8. **Baseline drift:** soma F0 falls by > 40 % over the session (end/start
   < 0.6) in 13 of 26 sessions, down to 0.05.

## Re-run and second QC pass (2026-10-07)

Previous S3 outputs are kept under `s3://hm2p-derivatives/_backup_2026-10-07/`
(`calcium/`, `kinematics/`, `sync/`, `analysis/`).

What was re-run:

- **Stage 4, all 26 sessions, FISSA for all.** The 9 original sessions went
  through the EC2 FISSA bridge (`launch_stage4_fissa_ec2.py --sessions`,
  FISSA 1.0.0); two (sub-1115465 ses-20211028T112550, ses-20211102T151134)
  passed the registration alignment gate only at 0.85 (median Spearman 0.898
  and 0.888), the same threshold used for sub-1118317 ses-20221117T132031 in
  2026-06. The 17 bridge sessions were re-derived from their stored FISSA
  traces (`scripts/pipeline/rerun_stage4_precomputed.py`). All 26: ROIs classified at
  the imaging frame rate; dF/F = (F_corr − F0(F_corr)) / F0(F_raw);
  `dff_denominator` attribute set.
- **CASCADE** on the new dF/F (stored array: expected spikes per frame).
- **Stage 3** (head-direction fix), **Stage 5** and **Stage 6**.

Second QC pass:

| Measure | Before | After |
| --- | --- | --- |
| Soma dF/F noise SD, Penk+ / Penk⁻CamKII+ (median over sessions) | 0.17 / 0.45 | 0.023 / 0.022 |
| Spearman, session noise vs CASCADE rate | 0.83 (p = 2×10⁻⁷) | 0.36 (p = 0.07) |
| Fused HD within 45° of the ear estimate | 4–13 % of frames | 99.8–99.9 % |
| Running: median \|HD − travel direction\| (2 sessions) | 30–32° | 21–22° |
| \|AHV\| > 1500 °/s (median over sessions) | 2.0 % | 0.07 % |
| ROI labels changed by re-classifying at the imaging rate | 71 / 4023 | 0 / 4023 |

Open points:

- **HD missing in 4–21 % of frames (median 12 %).** The per-keypoint
  confidence cut-off `quantile:0.25` discards each keypoint's lowest 25 % of
  frames by construction; for the current DLC model that cut-off is at
  likelihood 0.87–0.95 (median likelihood 0.96–1.00). A fixed threshold would
  keep more frames; not changed (affects all downstream results).
- **CASCADE rates are lower (0.01–0.24 Hz per soma).** FISSA dF/F is relative
  to the raw-trace baseline, which includes neuropil, so transient amplitudes
  are smaller than with coefficient subtraction; CASCADE is calibrated on dF/F
  amplitude, so absolute rates are likely underestimated, uniformly across
  sessions. In 3 sessions fewer than 60 % of V&H events contain ≥ 0.5 expected
  spikes (20210924, 20211216, 20220608_16_22).
- **Raw fluorescence falls by > 40 % over the session in 7 sessions**
  (bleaching or focus drift).
- **Syllables unchanged** (κ = 10⁶ fit still fails the bout-length and usage
  criteria); a κ sweep needs `launch_kpms_ec2.py` changes so trial fits do
  not overwrite `syllables.npz`.
- **Suite2p detection ran with fs = 29.97 Hz** (no timestamps.h5 on EC2);
  ROI sets were not re-detected.

## Re-run of stages 3, 5 and 6 (2026-12-05 and 2026-12-06)

Stages 3, 5 and 6 were run again for all 26 sessions with the stage 3 changes
described under "Movement metrics" (filter for keypoints off the mouse, maze
frame, implausible speeds) and the stage 6 change for frames without head
direction. Stage 3b (syllables) reads the pose files and was not re-run;
stage 4 does not depend on pose data.

| Step | Date (UTC) | Where | Output |
| --- | --- | --- | --- |
| Copy of the previous files | 2026-12-05 | S3, server side | `_backup_2026-12-05/{kinematics,sync,analysis}/`, 173 objects, 3.7 GB, same name, size and ETag as the originals |
| Stage 3 | 2026-12-05 | local, commit `38dc75b`, locked package versions | 26 `kinematics.h5` |
| Stage 5 | 2026-12-06 | local, commit `38dc75b` | 26 `sync.h5` |
| Stage 6 | 2026-12-06 | EC2 `c5.4xlarge`, commit `38dc75b`, 500 shuffles | 26 `analysis.h5` |

The bucket has versioning switched on, so the overwritten objects are also
kept as previous versions.

Checks after each step (files downloaded again and compared):

- Stage 3: the 26 files equal the files of the local trial of 2026-12-04 in
  every dataset and attribute.
- Stage 5: in all 26 files only stage 3 outputs changed; frame times, dF/F,
  light, `bad_behav`, `bad_frames` and syllable ids are identical to the
  previous files; the three reason arrays are non-zero exactly where their
  signal is missing; no frame is above a speed limit. Head direction is
  missing in a median of 3.6 % of imaging frames (1.2 to 8.2 %).
- Stage 6: 25 of 26 files have the datasets, ROI count, frame count, signal
  types and shuffle count of the previous file. For 20220608_16_22_06_1116994
  the previous file was out of date (42 ROIs and four signal types against 446
  ROIs and six in the current `ca.h5`). Two sessions equal the local trial
  output in all 402 datasets and a third in 398, with four p-value arrays
  differing by at most 0.006.

Change in the analysis over the 25 comparable sessions (6,438 ROIs),
head-direction and place tuning over all moving frames, shuffle test at 0.05:

| Result | Before | After | In both |
| --- | --- | --- | --- |
| Head-direction tuned, dF/F | 732 | 717 | 615 |
| Head-direction tuned, events | 352 | 361 | 318 |
| Place tuned, dF/F | 470 | 445 | 264 |

Of the 279 ROIs with a head-direction p-value below 0.01 before, 274 are
significant after. The lower overlap of place tuning on dF/F has not been
examined.

Preferred directions shift by about -90 degrees in the seven sessions with
`orientation = 90`, as expected from the maze frame change. They shift by
+90 degrees in 20211028_11_25_50 and 20220608_15_27_32 and not at all in
20211029_13_50_08, although all three have `orientation = 180`: the previous
`kinematics.h5` of the first two recorded `orientation_deg = 90`. Head
direction at the imaging rate differs by 90 degrees between the previous and
the new file in those two sessions. The cause of the value 90 in the
previous run has not been traced.

The tracking, movement and synchronisation pages were built again on
2026-12-11 from the new files. No check of the tracking page changed (it
reads the tracker output); its frame viewer keeps the frame images collected
on 2026-11-05 and draws the stage 3 head position and direction from the new
`kinematics.h5`. No check of the synchronisation page changed. The annotated
tracking videos were rendered on 2026-12-02 from the previous stage 3 output.
The rows for the movement and sync stages in `metadata/imaging/qc_signoff.csv` carry
the new upload times; all were `not_checked`.

To return to the previous files, copy `_backup_2026-12-05/<stage>/` back over
`<stage>/` for the stage in question and every stage after it.

## Re-run of stage 1 with the legacy Suite2p settings (2026-12-13)

Stage 1 was re-run for all 26 sessions with the settings of the legacy
pipeline (the legacy ops file and the legacy code's overrides; see
"Stage 1 settings (Suite2p)" in `docs/architecture.md`), in Suite2p 1.1.0. The
outputs of the runs of October 2026 under `ca_extraction/` were deleted
first, and after the run the outputs made from the earlier ROIs
(`calcium/`, `sync/`, `analysis/` except `illumination.h5`,
`celltype_programme/`, `sync_report/`). The bucket keeps previous versions,
so the deleted objects remain as non-current versions.

Counts over the 26 sessions, October 2026 against the re-run: 6,884 and
4,347 ROIs; 484 and 477 soma; 558 and 612 dendrite; 5,842 and 3,258
artefact. Of the 484 earlier soma ROIs, 397 are soma again (mask overlap of
at least 0.3 after removing the displacement between the two runs' mean
images), 16 are dendrite, 43 artefact and 28 have no counterpart.

The Suite2p page was rebuilt from the stage 1 outputs alone
(`scripts/reports/make_qc_reports.py --reports rois --rois-stage1-only`). In that
mode `ca.h5` is not read: the traces are a preview (`F - 0.7 Fneu` with the
rolling baseline of stage 4, `hm2p.qc.suite2p.preview_traces`), the frame
times come from `timestamps.h5`, and the stage 4 signal checks are absent.
The page gained:

- **All ROIs of one session**: every ROI as a tile (image, outline, the
  pixels of the ROI beside the other ROIs in view, and the dF/F trace), and
  a raster of the dF/F of all soma and dendrite ROIs with the mean trace.
- **Correlated neighbours**: pairs of soma or dendrite ROIs with centres
  within 20 px whose one-second dF/F means have a correlation coefficient of
  0.7 or more (`correlated_neighbours`). The coefficient describes how alike
  two traces are and is not used as a test. Such a pair may be one cell
  detected as two ROIs.
- **Activity in common**: the largest share of ROIs above 3 robust SD in the
  same second, the seconds with half or more above it, and the median
  Spearman correlation over all pairs (`population_synchrony`).

No level is agreed for the new measures. The assessment written from the
page is in its "Summary and assessment" section.

The spikes page (`reports/qc/qc-spikes.html`) and the three results pages
(Penk+ against Penk⁻CamKII+, all cells, maze exploration) described outputs of
the earlier ROIs and were removed; the spikes page is a short notice until stage 4 has
been run again. The sync page is kept: its checks concern timing and do not
depend on the ROIs. `metadata/roi_curation.csv` refers to the earlier ROIs
and does not apply to the new ones (removed on 2 January 2027).

## ROI classifier from a saved table; ROI flags and frame mask (2026-12-14)

**Classifier.** The model of June 2026 had been fitted on all 3,762 legacy
ROIs by a script that read the legacy Suite2p folder, and neither the
features nor the library versions were kept. The features and labels are now
a table in the repository
(`sourcedata/trackers/suite2p/roi_classifier_training.csv`, rebuilt from the
legacy folder with `scripts/pipeline/fit_roi_classifier.py --build-table`; its column
medians equal those stored with the June model), and
`scripts/pipeline/fit_roi_classifier.py` fits the model from it: every row, class
weights, the hyperparameters of the June search, seed 42, one thread. The
model is stored in XGBoost's own format with the table's checksum and the
library versions. `--check` refits and compares with the stored model (0 of
3,762 labels differ). The refit differs from the June model in 15 of the
3,762 training labels; XGBoost 2.1 to 3.2 give the same refit on the same
machine, so the difference comes from the machine the June model was fitted
on, which is not reproducible. Re-applied to the stage 1 outputs of
2026-12-13, 115 of 4,347 labels change (soma 477 to 466, dendrite 612 to
620). Stage 1 now also keeps the `iscell.npy` Suite2p wrote, as
`iscell_suite2p.npy`; the run of 2026-12-13 predates this.

**Legacy runs against the re-run.** All 26 legacy soma runs store the
settings the re-run used (tau 0.7, block 32 x 32, shift limit 0.3, two-step
registration, denoise, 20,000 binned frames, 100 iterations, at least 100
neuropil pixels, the soma classifier file). 4,413 legacy ROIs against 4,347;
2,946 pairs with a mask overlap of at least 0.3. Of 311 ROIs accepted as
soma in the legacy curation 308 are found (289 soma, 6 dendrite, 13
artefact); of 239 accepted as dendrite 213 are found (172 dendrite, 11 soma,
30 artefact). The legacy runs marked 1 or 2 bad frames (56 in
20221018_10_56_17): the `bad_2p_frames` list was not in effect there.

**Flags** (`hm2p.extraction.roi_flags`, written by stage 1 as
`hm2p_roi_flags.npz`; labels and ROIs are not changed): `low_prob` (soma
probability below 0.8), `low_skew` (soma trace skewness below 1), `part_of`
(the soma an ROI is a piece of; rule revised on 2026-12-16, below), `unit` (ROIs joined by a trace correlation of 0.7 or
more, or as pieces), `keep` (soma or dendrite that count as cells; rule changed on
2026-12-17, below).
Counts are in the page's summary.

**Frame mask** (`hm2p_frame_mask.npy`): frames Suite2p marked bad (which
include the `bad_2p_frames` list) and frames whose correlation with the
reference image, smoothed over 2 s, is below half the session median. Stage
4 adds them to `bad_imaging_frames` of `ca.h5`, stage 5 already combines
those with `bad_behav` into `bad_frames` of `sync.h5`, and stage 6 now
leaves `bad_frames` out (it used `bad_behav` alone).

## Classifier inputs, piece rule and relabel suggestions (2026-12-16)

**Inputs.** The classifier is trained on Suite2p 0.12 runs and applied to
Suite2p 1.1 runs. Read in the source of both versions
(`suite2p/detection/stats.py`): `solidity` is not in the 1.1 `stat`, so every
new ROI got the default 1.0; the 0.12 `overlap` also counts ROIs removed
before the run ended; `npix_norm` is relative to the mean of the first 100
ROIs in 0.12 and to the median in 1.1; `compact` has a lower limit of 1 in
1.1 only. `hm2p.extraction.soma_features.mask_shape_features` now computes
all shape inputs from `ypix`, `xpix`, `lam` and `med`, and `skew` and `std`
are computed from the traces. For 1,093 ROIs found in both runs (mask overlap
0.7 or more) the largest median shift of any input is 0.18 of its
interquartile range, from 1.39. The skewness of the same ROI differs little
between versions (0.08).

Trace inputs and flags leave out the frames of `hm2p_frame_mask.npy`
(`roi_flags.frames_to_use`). In 20221018_10_56_17 one jump in the masked end
of the recording had given about 30 ROIs a skewness near 100.

The training table was rebuilt from the legacy folder with the same code and
the model refit with the same hyperparameters. Leave-one-session-out F1:
artefact 0.962, soma 0.865, dendrite 0.642 (0.964, 0.883, 0.659 with the
earlier inputs). Change in soma F1, resampling sessions: median -0.017, 95 %
interval -0.036 to -0.001. Labels of the 2026-12-13 run: 201 of 4,347 change;
474 soma, 592 dendrite, 3,281 artefact.

**Piece rule** (`roi_flags.pieces_of_soma`). Of two soma ROIs that are one
cell, the one with the higher soma probability is kept (before: the larger).
A piece is a rim, a fragment or an edge of a soma by mask overlap, convex
hulls and trace agreement; a process that leaves or crosses a soma is not.
The limits were set by looking at the 156 overlapping pairs of the 26
sessions. 25 ROIs are pieces, 390 soma and 579 dendrite are kept (36, 349 and
601 before).

**Joining ROIs.** Suite2p joins ROIs only by hand in its GUI (suggestions at
a trace correlation of 0.8 and a mean pixel distance of 100 px). In 29 pairs
taken for one cell, joining the masks gave one compact body in 7 (solidity
0.8 or more, at most 1.5 times the size of the kept soma, trace correlation
0.5 or more). Shared pixels are left out of both Suite2p traces (median 45 %
of the kept soma); stage 4 uses whole masks, so the kept soma has them again.

**Review of all ROIs.** All 4,347 ROIs were looked at as image crops with
outline and trace; the review would change 277 labels (139 dendrite to
artefact, 66 soma to artefact, 52 artefact to dendrite, 10 artefact to soma,
9 soma to dendrite, 1 dendrite to soma). One reader (Claude), with the legacy
label and the classifier's label visible. Rule (2026-12-17): a round bright
spot with clear transients is a dendrite, because a dendrite that crosses the
single imaging plane looks like this. Dim patches, noise traces and the edge
of a bright cell are not covered by it.

**Reviewed labels as training data (2026-12-17).** The reviewed labels are not
stored as corrections of ROI numbers, because another Suite2p run gives other
ROIs. Their features and labels are a second training table
(`roi_classifier_training_reviewed.csv`), and the classifier is fitted on both
tables (8,109 rows). Compared with the classifier fitted on the legacy table
alone:

| Test | soma F1 | dendrite F1 | artefact F1 |
| --- | --- | --- | --- |
| Other ROIs, same sessions (run of October 2026, 1,307 ROIs that are the same cell) | 0.907 to 0.919 | 0.690 to 0.764 | 0.859 to 0.887 |
| change, 95 % interval over animals | 0.002 to 0.023 | 0.040 to 0.105 | 0.017 to 0.040 |
| Animals left out of the training, this run | 0.886 to 0.907 | 0.749 to 0.764 | 0.950 to 0.953 |
| change, 95 % interval over animals | -0.001 to 0.045 | -0.005 to 0.032 | -0.001 to 0.006 |
| Animals left out of the training, legacy labels | 0.856 to 0.875 | 0.620 to 0.652 | 0.961 to 0.961 |

The reference in the first four rows is the reviewed labels. Labels of the run
of 2026-12-13 with this classifier: 421 soma, 584 dendrite, 3,342 artefact
(215 of the 277 changes followed, 20 other labels changed); 397 soma and 578
dendrite count as cells (next paragraph). These ROIs are in the training data, so their
probabilities are optimistic and the low-probability flag marks only 11.

**Which ROIs count as cells (2026-12-17).** In counts, comparisons and
population analyses an ROI counts if it is a soma or dendrite, is not a second
outline or piece of a soma (19 ROIs), and is not a soma with a probability
below 0.8 (11 ROIs). Soma without transients (16 ROIs) count: they are cells,
and leaving them out would raise the fraction of tuned cells. Every ROI goes
through stages 4 and 5 and has results in `analysis.h5`.

Stage 4 writes the rule's result as `roi_keep` into `ca.h5`
(`roi_flags.read_keep`), stage 5 copies it into `sync.h5`, stage 6 stores it
with `roi_types` at the root of `analysis.h5`. Analysis scripts select cells
with `hm2p.analysis.cells.counted_cells`. Several ROIs of one neuron (`unit`)
are still counted separately.

## Scan-line offset and its correction (2026-12-17)

The microscope scans lines in both directions (`x.bidirectional = TRUE` in all
26 sessions). In the raw frames the lines scanned one way lie to the side of
the lines scanned the other way. Measured on 480 raw frames per session
(cross-correlation of each row with the mean of its two neighbours,
`hm2p.extraction.scan_lines.line_offset`):

| Recordings | Sessions | Offset, median (range) |
| --- | --- | --- |
| 2021 (10 Penk+) | 10 | 0.31 px (0.10 to 0.76) |
| 2022 (8 Penk+, 8 Penk⁻CamKII+) | 16 | 1.30 px (1.00 to 1.55), opposite sign |

- Rows scanned in the same direction (two rows apart) give an offset of 0 in
  every session.
- In the six sessions with `y.bidirectional = TRUE` (20211102, 20220408,
  20221018, 20221115, 20221116, 20221117) the sign alternates from frame to
  frame, and in no other session.
- The delay value stored with each recording is 1437 in all 26 sessions. The
  offset changes by about 1.6 px between the last session of 2021
  (2021-12-16) and the first of 2022 (2022-04-08). The cause of the change is
  not known.
- Neither the legacy Suite2p runs nor the runs of 2026 corrected the offset
  (`do_bidiphase` off). All Penk⁻CamKII+ sessions are from 2022, so the size
  of the offset differs between the two cell types.

**Correction.** `hm2p.extraction.scan_lines.realign_tiff` measures one offset
per recording for frames of even number and one for frames of odd number,
moves odd and even rows towards each other by half the offset each (Fourier
shift) and writes a copy of the movie; the raw file is only read. Stage 1
runs Suite2p on the copy when `run_suite2p(..., align_scan_lines=True)`
(`launch_suite2p_ec2.py --align-scan-lines`), removes the copy and records the
offsets in `hm2p_stage1.json`. Stage 4 repeats the realignment from that
record before it registers the movie again. The option is off by default.

**Not corrected.** The offset is not the same across the width of the image:
in the middle third it differs from the mean of the outer thirds by a median
of 0.72 px in 2021 and 0.69 px in 2022. One shift per recording removes the
difference between the years and leaves this part, about 0.5 px in the middle
of the image by calculation from these numbers (not measured on corrected
frames). A shift that varies across the width was not added (decision of
2026-12-18).

**Trial on two sessions** (`ca_extraction_trial/lines-2/`, Stage 1 with and
without the correction, same settings):

| | 20220411_16_45_08 | 20221115_13_27_42 |
| --- | --- | --- |
| Offset before, even / odd frames | -1.39 / -1.39 px | -1.52 / +1.53 px |
| Offset after | 0.01 px or less | 0.01 px or less |
| Mean image sharpness | +19 % | +16 % |
| Trace correlation, ROIs with the same label (median) | 0.990 | 0.979 |
| Signal-to-noise, same ROIs | +3.2 % | +4.0 % |
| Soma, classifier fitted without these two animals | 31 → 34 | 31 → 31 |
| Dendrite, same classifier | 49 → 51 | 20 → 25 |

Of the 31 soma of each uncorrected run, 29 are soma in the corrected run. With
the stored classifier the dendrite counts rise more (50 → 61, 31 → 37); that
classifier was trained on the ROIs of the uncorrected runs of these sessions,
so the comparison with it favours those runs' labels.

**All 26 sessions (2026-12-18).** Stage 1 was run again for every session with
`--align-scan-lines` from commit `5b8487f` (one c5.2xlarge instance, 1 h 36 min,
about 3.6 min per session; 26 completed, none failed). The outputs replaced
those of 2026-12-13 under `ca_extraction/` as new versions; the earlier
versions remain stored. Each session's `hm2p_stage1.json` records the measured
offsets and the offset left after the correction.

| | Previous run | This run |
| --- | --- | --- |
| ROIs | 4,347 | 4,561 |
| Soma (counted in the analysis) | 421 (397) | 444 (401) |
| Dendrite (counted) | 584 (578) | 671 (660) |
| Artefact | 3,342 | 3,446 |

- Offsets measured on the whole recording: 0.12 to 0.82 px in the sessions of
  2021, 1.10 to 1.59 px in those of 2022, alternating in sign by frame in six
  sessions. Offset left after the correction: 0.01 px or less in every session.
- Of the 421 soma of the previous run, 401 are soma again, 7 dendrite, 10
  artefact and 3 were not found (masks aligned by the displacement of the mean
  images, overlap of 0.3 or more).
- Registration: session drift differs by at most 1.0 px; the fraction of bad
  frames is unchanged. The correlation with the reference image rises in
  all 16 sessions of 2022 (1 to 9 %, median 6 %) and by 1 % or less in 2021.
- Dendrite labels rise by 7 % in the sessions of 2021 and by 22 % in those of
  2022. The 43 soma and 172 dendrite ROIs at places with another label or no ROI
  in the previous run were looked at as image crops by one reader: about a
  quarter of those soma look like cell bodies (23 of the 43 are below P 0.8 and
  are not counted), and roughly half of those dendrites are elongated
  processes. The classifier was not refitted; its reviewed training labels
  describe the ROIs of the previous run.
- Frame masks and ROI flags are written by Stage 1. `hm2p_legacy_label.npy` was
  matched again to the new ROIs: of the 311 legacy soma, 295 are soma, 6
  dendrite, 8 artefact and 2 were not found.

## Review of the run of 2026-12-18 and second refit of the classifier (2026-12-18)

The ROIs of the Stage 1 run with the scan-line correction were given reviewed
labels, and the classifier was fitted again with them as a third training
table (`sourcedata/trackers/suite2p/roi_classifier_training_reviewed_2026-12-18.csv`,
4,561 rows; 12,670 rows over the three tables).

**How the labels were set.**

| ROIs | Label |
| --- | --- |
| 3,195 the same structure as an ROI of the run of 2026-12-13 (mask overlap of 0.5 or more after removing the displacement of the mean images, and correlation of the one-second traces of 0.9 or more; or the same place and the label artefact in both), classifier label equal to that ROI's reviewed label | reviewed label of that ROI; not looked at again |
| 226 the same structure, classifier label different from the reviewed label | looked at; reviewed label kept in 221, changed in 5 |
| 109 soma or dendrite labels with no counterpart | looked at |
| 1,031 artefact labels with no counterpart | looked at; 19 are dendrites and 4 soma |

Reviewed labels: 412 soma, 537 dendrite, 3,612 artefact. The review used the
rules of 2026-12-16 and 2026-12-17 (a round bright spot with clear transients
is a dendrite; dim patches, rims of bright cells and sprawling outlines are
artefact). It was done by one reader with the classifier's label and, where
there was one, the earlier reviewed label visible.

**Classifier of 2026-12-17 on this run** (not trained on these ROIs, but on
the ROIs of the same sessions in the run of 2026-12-13), against the reviewed
labels: F1 0.93 soma, 0.80 dendrite, 0.96 artefact; 671 dendrite labels where
the review gives 537.

**Effect of the third table.**

- Animals left out of every table in turn (16 folds), scored on the left-out
  animal's ROIs of this run: soma F1 0.893 without and 0.892 with the third
  table, dendrite 0.740 and 0.741, artefact 0.948 and 0.947. The 95 % intervals
  of the changes over animals include zero (soma -0.016 to 0.015, dendrite
  -0.019 to 0.025). The third table does not improve the classifier on animals
  it has not seen.
- On this run, now part of the training data, the refitted classifier agrees
  with the review for 4,444 of 4,561 ROIs. The 117 that differ are ROIs the
  review calls artefact: 102 are labelled dendrite and 15 soma.

**Labels of the run after the refit:** 427 soma (405 counted in the analysis),
639 dendrite (634 counted), 3,495 artefact. 179 of 4,561 labels changed. The
label and flag files under `ca_extraction/` were replaced as new versions on
2026-12-18; the frame masks did not change.

**Seen in the review.** Six ROIs of 20211216_14_36_39 are made of horizontal
stripes although the line offset of that session is 0.01 px after the
correction; all are in the artefact class.

## Stages 4, 5 and 6 on the run of 2026-12-18

After the Stage 1 run with the scan-line correction and the second refit of the
classifier, the later stages were run again for all 26 sessions on 2026-12-18.
`calcium/`, `sync/` and `analysis/` on S3 had been empty since 2026-12-13 (apart
from the 26 `illumination.h5` files), so nothing was overwritten.

| Stage | Where | Time | Result |
| --- | --- | --- | --- |
| 4, FISSA | one c5.2xlarge, commit `6b8c696` | 6 h 16 min (median 13.9 min per session) | 26 done, none rejected or failed |
| 4, CASCADE | one c5.4xlarge, commit `e244713` | 27 min | 26 done |
| 5, sync | local, commit `e244713` | about 20 min | 26 done, all `OK_WITH_WARNINGS` |
| 6, analysis | one c5.4xlarge, 13 sessions at a time, commit `db1aab9` | 2 h 30 min | 26 done |

Checks made on the downloaded files:

- **Stage 4.** The repeated motion correction equals that of Stage 1 in every
  session (shift and mean-image difference 0; largest trace error 1.2e-5 SD over
  all 4,561 ROIs), including the realignment of the scan lines. Labels,
  `roi_keep`, raw F, frame counts and the frame mask equal the Stage 1 files;
  dF/F is finite; `spikes` has the shape of dF/F, is finite and not negative.
  Session-median spike rate of counted soma: 0.03 to 0.24 Hz (median 0.12).
  In 20221018_10_56_17 `frame_times` has one entry more than the traces (one
  imaging pulse more than TIFF frames); Stage 5 trims it.
- **Neuropil method.** FISSA is used as it is (decision of 2026-12-18). The
  99th percentile of dF/F is 0.30 to 0.34 of its value with a fixed coefficient
  of 0.7 in soma and 0.20 in dendrites, by a factor that differs between ROIs,
  so dF/F amplitudes and spike rates are not comparable between cells in
  absolute terms. The factor does not differ between cell types or fibres.
- **Stage 5.** Frame times and every behaviour signal are identical to the run
  of 2026-12-06. dF/F, spikes, `roi_types` and `roi_keep` equal the Stage 4
  files. `bad_frames` is a bad-behaviour frame or a bad imaging frame. The three
  sessions once noted as camera sync problems carry the same single warning as
  the others.
- **Stage 6.** ROI and frame counts, six signal types, `roi_types` and
  `roi_keep` equal to the sync files; no missing tuning strength in counted
  ROIs.

The spikes and sync pages were rebuilt from these files on 2026-12-19. The
upload times in `metadata/imaging/qc_signoff.csv` were not updated.

The stored movement flag `active` (body speed at or above the Stage 3
threshold, frame by frame) changes a median of 1,650 times per session. It is
not a description of movement bouts.

## Movement states (2026-12-19)

**Why.** The speed stored by stage 3 is the gradient of a position that has
passed only a 3-point median filter. At about 33 camera frames per second,
tracking jitter of 1 to 2 mm per frame is 3 to 6 cm/s of speed, so the stored
`active` flag (speed at or above a threshold) changes state about 7,000 times
per session at camera rate, and a fixed cut-off on that speed (stage 6 uses
2.5 cm/s) classes many frames in which the animal moves its head or turns as
not moving. `movement` 0.18.0 has no bout or state detector.

**Rule.** `hm2p.kinematics.movement_states` gives each camera frame one of
three states from two measures, both taken from positions smoothed with a
Savitzky-Golay filter (0.33 s, order 2) and differentiated against the frame
times (frame intervals alternate between 0.03 and 0.04 s):

| State | Definition | Code in `move_state` |
| --- | --- | --- |
| still | head speed below 1.5 cm/s | 0 |
| on the spot | not still; body positions 1 s before and 1 s after the frame less than 1.5 cm apart | 1 |
| travelling | not still; those positions 1.5 cm or more apart | 2 |
| unknown | head or body position missing for more than 0.5 s within the windows used | 255 |

Runs of one state shorter than 0.5 s join the state before them. The limits
are in `config/pipeline.yaml` (`movement_state`) and are stored as attributes
of `kinematics.h5` with the share of frames in each state. `kinematics.h5`
also holds the two smoothed speeds and the net displacement
(`speed_head_smooth_cm_s`, `speed_body_smooth_cm_s`, `net_displacement_cm`).
Stage 5 carries `move_state` to imaging rate as the code of the nearest camera
frame. `speed_cm_s` and `active` are unchanged. Stage 6 does not read the
state; it still selects frames by the 2.5 cm/s cut-off.

**How the limits were chosen.** 57 clips of 3 s from four sessions (both
fibres, both cell types) were labelled by eye in halves of 1.5 s as still,
head or posture movement, turning on the spot, or travelling, before any
model output was looked at: 108 labelled half-clips (46 still, 16 head or
posture, 12 turning, 34 travelling). A half-clip counts as agreeing when the
state of most of its frames equals its label, with head or posture movement
and turning both counted as on the spot.

| Method | Agreement |
| --- | --- |
| Rule above, default limits | 85 of 107 (79 %) |
| Rule, displacement window 1 s | 69 to 73 % over the limits tried |
| Gaussian hidden Markov model, three states, same measures at 10 Hz | 68 % |

The limits were chosen on the same clips, so 79 % is not a held-out figure.
Agreement is 76 to 79 % for still limits of 1.0 to 1.75 cm/s and travel limits
of 1.25 to 2.0 cm. By label: still 37 of the 45 scored, head or posture 8 of 16 (6 called
still), turning 7 of 12, travelling 33 of 34. The rule does not separate head
movement from turning, and neither did the hidden Markov model. The fixed
cut-off of stage 6 applied to the stored speed classes 29 of the 62 half-clips
in which the animal is not still as not moving.

**On the four sessions** (stage 3 files of 2026-12-05, frames outside
`bad_behav`): still 6 to 39 % of frames, on the spot 18 to 21 %, travelling
36 to 74 %, unknown 0.2 to 8.7 %; 469 to 754 changes of state per session,
median run 1.5 to 1.7 s. Mean inferred spike rate of the counted soma (run of 2026-12-18), as a
ratio to the session mean: still 0.29 to 0.62, on the spot 0.90 to 1.14,
travelling 1.05 to 1.68.

**Limits.** The boundary between on the spot and travelling is located to
about 1 s, because net displacement is measured over 2 s; the boundary
between still and not still follows head speed and is located to about the
smoothing window. One labeller, four sessions. Stage 6 does not read the state.

**All 26 sessions.** Stages 3 and 5 were run again on 2026-12-19, so
`kinematics.h5` and `sync.h5` on S3 hold the state. Every dataset and
attribute those files held before is unchanged; stage 6 was not run again.
Over sessions (frames outside `bad_behav`): still median 29 % of frames (6 to
69), on the spot 15 % (10 to 28), travelling 52 % (12 to 80), unknown 1.2 %
(0 to 12.8); a median of 529 changes of state per session against 6,880 of
the stored flag. Mean inferred spike rate of the counted soma as a ratio to
the session mean, in the 25 sessions that have counted soma: still median
0.44 (0.14 to 0.71), on the spot 1.01 (0.69 to 1.57), travelling 1.37 (1.05
to 2.26).

## Event detection checks (2026-12-21)

`reports/qc/qc-events.html` checks the calcium events of stage 4 (`event_masks`:
the percentile noise model of Voigts & Harnett 2020, onset at noise probability
0.2, kept if one frame reaches 0.05) on every soma and dendrite ROI. The
measures are in `hm2p.qc.events`; `scripts/reports/make_qc_reports.py --reports events`
collects them and writes two 60 s example stretches per ROI to
`results/qc/assets/events/`.

Measures per ROI:

- the level the smoothed trace has to reach for an event to be kept, divided by
  the frame-to-frame noise (MAD of first differences over √2, on frames where
  the FISSA trace is above zero);
- CASCADE bursts (runs above 0.05 expected spikes per frame holding at least one
  expected spike) that do not touch an event, and events with fewer than 0.5
  expected spikes;
- the detector applied to `F_raw - 0.7 * Fneu_raw` and to its mirror image with
  the noise model of the upright trace. Downward deflections cannot be calcium
  events, so the ratio of the two counts estimates the share of false events
  (the control of Dombeck et al. 2010). The FISSA trace has no noise below its
  floor and cannot be used for it;
- event length, and the time from the onset frame to the steepest rise.

Findings on the stage 4 run of 2026-12-18, counted ROIs of the 23 sessions that
are not excluded (393 soma, 616 dendrites, 44,033 events):

- The detector sets its noise level from percentiles of the trace, so the level
  rises with the activity of the cell: a median of 3.2 times the noise in soma
  (10th to 90th percentile 2.0 to 10.0) and 2.1 in dendrites, with a rank
  correlation of +0.82 (soma) and +0.61 (dendrites) with the CASCADE rate.
- The number of events per soma is close to constant. By quarter of CASCADE
  rate the median is 32, 38, 46 and 39 events against 17, 36, 58 and 97 CASCADE
  bursts; the two counts correlate at ρ 0.32 across soma (0.65 across
  dendrites).
- 33 % of CASCADE bursts in soma and 22 % in dendrites lie outside every event
  (median 44 % in the most active quarter of soma).
- The mirror image gives 8.4 % as many events as the plain trace in soma and
  3.7 % in dendrites. 10 % of soma events and 13 % of dendrite events hold fewer
  than 0.5 expected spikes (median 30 % in the least active quarter of soma).
- The median soma event lasts 2.8 s; 3.2 % last more than 10 s. Long events are
  bursts of several transients joined into one, or a slow baseline shift in a
  noisy ROI.
- The onset frame is a median of 0.31 s (3 frames) before the steepest rise,
  because the detector smooths over 3 frames in both directions.

Event rates are therefore not comparable between cells or conditions that
differ in activity. The detector was not changed. The levels on the page (bursts
outside events above 25 % / 50 %, events without spikes above 20 % / 40 %,
mirror ratio above 10 % / 20 %) are proposals and have not been agreed.

Not on the page: the docstring of `hm2p.calcium.events.detect_events_sd`
attributes "2 SD for 0.3 s" to Zong et al. 2022; that paper uses dF/F above
twice the local baseline SD for more than 0.75 s (after Low et al. 2014). The
SD-threshold events were not examined beyond their count (a median of 112 per
soma).

## Corrections to stages 4 and 6 (2026-12-26)

Code changes from the review of 2026-12-24. The stored files have them since the
stages were run again on 2026-12-27.

### Stage 4

**Dark level.** Without light the detector still reports a constant number of counts.
dF/F divides by the resting brightness, so an offset left in makes dF/F too small, most
in dim cells and by a factor that differs between recordings. No recording with the
laser off is available, so the offset is estimated from each recording
(`hm2p.calcium.dark_level`): the variance of an ROI trace grows in proportion to the
light it receives (photon transfer; Janesick 2007, doi:10.1117/3.725073), and the
line through all ROIs (Theil-Sen; Sen 1968) meets zero variance at the offset. The
darkest pixels of the mean image are the upper limit. `ca.h5` records `dark_level`,
`dark_level_from_noise` and `dark_level_darkest_pixels`.

Noise that does not depend on the light would make the estimate too low. Split into halves of
the frames or of the ROIs, the estimates agree within about 1 to 3 counts, except in
20221115_13_27_42 (11 and 21 counts from the two halves of the ROIs).

Local run of all 26 recordings with the stored FISSA traces (counted soma):

| | 2021 (10 recordings) | 2022 (16 recordings) |
| --- | --- | --- |
| Dark level, counts | 29 to 52 | 8 to 18 |
| dF/F after / before (99th percentile, median cell) | 1.24 to 1.58 | 1.16 to 2.80 |

The median over recordings is 1.46. The raw traces, FISSA traces, labels and `keep`
flags are identical to the stored files, and the number of transients is almost unchanged
(24,279 against 24,256), because the detector measures against the noise of the same
trace. Amplitudes, areas and anything in units of dF/F change, and differently between
recordings. CASCADE takes dF/F as its input, so the spike rates have to be made again.

**Imaging times.** Times without a frame are trimmed at the end (at most five; more is
an error). One recording, 20221018_10_56_17, has one.

**Deconvolution.** `deconv` and `deconv_norm` are left out when Suite2p's `spks.npy` is
all zero, as in every recording here.

### Stage 6

**Shuffle test.** The significance of a tuning measure is the share of circularly
shifted copies of the signal that reach it (Zong et al. 2022). The signal was shifted
over the whole recording and the measure taken from the selected frames (moving, and
lights on or off). Cells are more active in moving frames with the
lights on, so the shifted copies had fewer events in those frames than the
observed signal, and tuning measures rise as events fall. The signal is now
shifted among the selected frames only. The boundary, angle and wall-distance tests
of `hm2p.analysis.egocentric` had the same design and are changed in the same way.

Share of counted soma with p of 0.05 or less (393 soma, 23 recordings, files made with the
corrected stages 3 and 5; the same tests with the behaviour of another animal's
recording should give 5 %):

| Signal | Frames | Head direction | Another animal | Place | Another animal |
| --- | --- | --- | --- | --- | --- |
| events | all | 18.6 % | 5.2 % | 30.0 % | 6.5 % |
| events | light | 17.0 % | 5.8 % | 23.4 % | 7.5 % |
| events | dark | 12.2 % | 6.6 % | 20.1 % | 6.7 % |
| spikes | all | 23.4 % | 6.0 % | 26.5 % | 6.1 % |
| spikes | light | 21.1 % | 5.6 % | 22.1 % | 6.6 % |
| spikes | dark | 14.0 % | 7.1 % | 19.8 % | 6.3 % |

"Another animal" is the mean over six partner recordings per recording. Before the
change, 1.3, 1.5 and 6.7 % (all, light, dark) passed for head direction with another
animal's behaviour (events). The earlier statement that more cells are tuned in the
dark than in the light came from the test. After Benjamini-Hochberg correction over
the 393 soma, 51 are left for head direction and 58 for place (spikes, all frames);
with one partner recording each, none is left for another animal's behaviour.

A cell that passes for place can owe it to head direction, speed or the walls, and the
reverse; the test treats each on its own.

**Place maps.** All conditions of a recording use one grid (`place_bin_edges`); the grids
used to start at the lowest position of each condition's own frames, so light and dark
maps were compared bin by bin at different places. Smoothing is 3 cm as documented; it
was 3 bins, 7.5 cm, which is about the width of a corridor.

**Signals.** `dff`, `events` and `spikes` are analysed. `deconv` and `deconv_norm` are all
zero in these files, and the events of the SD detector are not used, because its
threshold is not a noise level in FISSA traces that are exactly zero in part of the
frames.

**Other.** Frames without a speed no longer count as stationary. The number of
shuffles is 2,000 (it was 500, which could not give a p value below 0.002); all shifts
are computed at once with a Fourier transform, and a recording takes about one minute
on one core instead of about an hour. A session
whose synchronisation failed gets a file with the reason instead of results.

## Pages rebuilt after the DeepLabCut retraining (2026-12-28)

DeepLabCut was retrained with location refinement on and run on all 26
recordings on 2026-12-27 (`docs/dlc-retraining.md`), and stages 3, 3b, 4, 5 and
6 were run again. All eight pages were collected from those files and every
summary was rewritten. The annotated videos were rendered again from the clean
overhead video. The videos of 2026-12-02 are kept beside the new ones on the
machine that has them (`results/qc/videos-before-retraining/`, not in git).

What differs from the pages before:

| Page | Before | Now |
| --- | --- | --- |
| Tracking: sessions with a check at problem level | 7 | 0 |
| Tracking: keypoint above the cut-off but off the mouse, highest session | 25.9 % of frames | 0.19 % |
| Tracking: worst keypoint of any session, jumps | 5.3 % of frames | 0.37 % |
| Movement: head direction missing, median over sessions | 3.2 % of frames | 0.16 % |
| Sync: sessions with stored status `OK` | 0 | 25 |
| Syllables: median bout, range over sessions | 167 to 533 ms | 600 to 1000 ms |
| Syllables: single-frame bouts, highest session | 18 % | 4 % |

Points that came up while the pages were read:

- **Dim ROIs.** The CASCADE rate of an ROI rises as its brightness above the
  detector offset falls: a median of 0.22 Hz in soma above 50 counts and 0.47 Hz
  below 5. Five soma and 17 dendrites that count in the analysis are below 5
  counts, in five sessions (eight of them in 20221003_14_36_54). Nothing is
  excluded for it.
- **Bursts without an event.** The events page now describes the transients
  that the analyses use (`docs/calcium-transients.md`); before, it described the
  percentile detector. 39 % of the CASCADE bursts in soma lie outside every
  event. They are small.
- **Raw F change.** It is now taken above the detector offset, so the fall is
  larger than on the earlier page: twelve sessions fall by more than 40 %. In
  20221010_11_43_35 the ROIs are so close to the offset that the value (−79 %)
  is not reliable.
- **Tracking warnings.** Ear distance, body length and nose-to-tail order
  compare a frame with the session's median posture. In 77 of 80 flagged frames
  looked at (eight in each of the ten sessions at warning level) the keypoints
  are on the right body parts.

## Soma and dendrite ROIs of one neuron (2027-01-01)

`reports/qc/qc-somadend.html` is a page of another kind than the eight above: it does
not check a stage, it shows the result of an analysis so that it can be judged by
eye. The analysis gives a dendrite ROI to a soma ROI of the same recording when at
least half of the dendrite's calcium transients start within 0.3 s of one of the
soma, more often than in any of 1,000 surrogates with the dendrite onsets redrawn
inside windows of 5 s (interval jitter, Amarasingham et al. 2012). Methods, limits
and results are in [reports/main-findings/README.md](../reports/main-findings/README.md), entry
`somadend/`; the classes of transients follow Francioni et al. 2019 and
Beaulieu-Laroche et al. 2019.

What the page shows:

- **Overview.** Dendrite ROIs by the largest share of their transients paired with
  one soma; the classes of transients of the pairs with intervals; the comparison of
  the tuning of transients seen in one ROI alone with that of the joint ones.
- **Contact sheet.** One card per soma with a dendrite (68): the same part of the
  Suite2p enhanced mean image and of the maximum projection, 12 pixels around the
  ROIs and at least 64 pixels wide, each scaled between its 1st and 99.8th percentile,
  with the outlines of the soma and of its dendrites (`hm2p.qc.somadend`). The cards
  can be ordered and limited to one recording.
- **One soma.** The two images larger, the table of its pairs, and the dF/F traces
  of the soma and its dendrites over the whole recording in units of their noise SD,
  with every transient marked by class. The traces are loaded when a soma is opened
  (`reports/qc/assets/somadend/<exp_id>_s<soma>.js`).
- **All pairs** (132), sortable, with the checks at warning or problem level, and
  the recordings with their counts.

Warning levels (set by the author of the analysis on 2027-01-01, not agreed; they say
where to look): fewer than 70 % of the dendrite's transients paired; fewer than 15
paired transients; a second soma with 30 % (warning) or 50 % (problem) of the
dendrite's transients; criteria not met in each half of the recording alone; rank
correlation of the sizes of the paired transients zero or negative; median onset lag
above 100 ms; outlines 2 pixels or less apart.

Built on 2027-01-01 (branch `feat/soma-dendrite-pairs`, on commit `ede29c2`), run on
the Mac from a worktree with `HM2P_ROOT` set to the checkout that holds the data:

```bash
PYTHONPATH=src results/venv-qc/bin/python scripts/main_findings/somadend/pairs.py 6
PYTHONPATH=src results/venv-qc/bin/python scripts/main_findings/somadend/events.py 6
PYTHONPATH=src results/venv-qc/bin/python scripts/main_findings/somadend/qc_page.py
PYTHONPATH=src results/venv-qc/bin/python scripts/reports/build_qc_reports_html.py --reports somadend --data-dir <HM2P_ROOT>/results/qc/data
```

Checks made: 5 unit tests of `hm2p.qc.somadend` and one of the page in
`tests/scripts/test_build_qc_reports_html.py`; the page opened in a browser, no
script errors; the image crops compared with the frame size, the valid region and
the ROI pixels of six somata. Only this page was built, so the other eight pages do
not yet link to it. The "Summary and assessment" was written from a reading of about
60 of the 68 cards and of two somata in the viewer.

## Sign-off sheet

`metadata/imaging/qc_signoff.csv` records the outcome of the manual check of each
session at each stage. It has one row per session and stage (26 sessions x 6
stages = 156 rows). The sheet was created on 2026-11-28 with every row
`not_checked`. It is filled in by hand by the person who looked at the data.

| Column | Content |
| --- | --- |
| `exp_index`, `exp_id` | Session, as in `metadata/imaging/experiments.csv` |
| `stage` | `tracking`, `suite2p`, `sync`, `movement`, `spikes` or `syllables` |
| `status` | See below |
| `date_checked` | Date of the check, `YYYY-MM-DD`; empty while `not_checked` |
| `output_key` | Key in `s3://hm2p-derivatives` of the stage output the row refers to |
| `output_last_modified_utc` | Upload time of that object when the row was written or last checked |
| `notes` | Free text: what was seen, which caveat applies, why a session failed |

| Stage | Output checked | Report page |
| --- | --- | --- |
| `tracking` | DLC pose file (`pose/.../*.h5`) | `reports/qc/qc-tracking.html` |
| `suite2p` | Suite2p ROIs (`ca_extraction/.../suite2p/plane0/stat.npy` and the files beside it) | `reports/qc/qc-rois.html` |
| `sync` | `sync/.../sync.h5` | `reports/qc/qc-sync.html` |
| `movement` | `kinematics/.../kinematics.h5` | `reports/qc/qc-movement.html`, `reports/qc/qc-behaviour.html` |
| `spikes` | `calcium/.../ca.h5` | `reports/qc/qc-spikes.html`, `reports/qc/qc-events.html`; `reports/qc/qc-somadend.html` reads the rows of this stage but shows no sign-off |
| `syllables` | `kinematics/.../syllables.npz` | `reports/qc/qc-syllables.html` |

Status values:

- `not_checked`: nobody has looked at this output.
- `pass`: checked, no problem found.
- `pass_with_caveat`: usable; the limitation is written in `notes`.
- `fail`: not usable as it is; the reason is written in `notes`. A fix or a
  re-run is expected.
- `exclude`: the session cannot be used at this stage and no fix is expected.

Rules:

- A row refers to one version of an output. If the stage is re-run, the
  object's upload time changes and the row goes back to `not_checked` with the
  new `output_last_modified_utc`.
- A stage downstream of a `fail` or `exclude` row is not signed off before the
  upstream row is resolved (order: `tracking` and `suite2p`, then `sync`, then
  `movement`, `spikes`, `syllables`).
- For `sync`, a session is marked `exclude` only if it cannot be synchronised.
  A note carried over from the earlier pipeline (for example "Camera sync
  problem" for sessions 13, 14 and 21) is not a reason by itself.
- The `exclude` and `primary_exp` columns of `metadata/imaging/experiments.csv` are
  changed only on the outcome recorded here.
- The pass criteria of each stage are agreed before that stage is checked and
  are added below at that point. Set so far: tracking, suite2p, sync, movement, spikes, syllables.

### Pass criteria: tracking

Agreed 2026-11-29. The checks and their warning and problem levels are those in
the table under "Tracking" above, with one change: **jumps are judged per
keypoint, for each of the eight keypoints**, not on the fraction of frames in
which any keypoint jumps. The any-keypoint fraction is the union over eight
keypoints; it exceeds 2 % in 13 of the 26 sessions, while 7 sessions exceed
2 % on at least one single keypoint. All eight keypoints enter stage 3
(`hm2p.kinematics.compute`): head direction is a confidence-weighted circular
mean of five estimates built from `nose_tip`, `left_ear`, `right_ear`,
`head_midpoint` and `neck`; position is the mean of `mid_back`, `mouse_center`
and `tail_base`.

| Status | Condition |
| --- | --- |
| `pass` | No check at problem level, and in the frames flagged by the report the keypoints are on the animal |
| `pass_with_caveat` | A check at warning level, or a problem-level check confined to stretches that are masked downstream (for example `bad_behav`); the check and the stretch are written in `notes` |
| `fail` | A problem-level check across the session (jumps on any single keypoint, ear swaps, ear distance, body length, nose-to-tail order, left-ear side, dark − light likelihood, brightness step, or a file that does not match), or a wrong crop or scale |
| `exclude` | The video is not usable |

The status is set by the person who looked at the session; the levels are a
guide to where to look, not an automatic verdict.

The checks are computed on the raw DeepLabCut output. Stage 3 removes
low-likelihood points, interpolates short gaps and applies a median filter
before it computes head direction and position, so fewer jumps reach
`kinematics.h5` than are counted here. What remains is checked at the
`movement` stage.

One check counts errors that the stage 3 likelihood cut-off does not remove:
"kept but off the mouse" (table under "Tracking"). It was added on 2026-11-29,
after the frame viewer showed single keypoints placed on a few fixed spots at
the edge of the arena with likelihood above the cut-off. The 100 mm distance
is a fixed constant: in the sessions without flags a confident nose is within
about 90 mm of the body centre in 99.9 % of frames. No warning or problem level
has been agreed for it, so it does not count towards a session's number of
checks at problem or warning level.

#### Stage 3 filter for keypoints off the mouse (added 2026-12-04)

Stage 3 now removes these placements itself. After the likelihood cut-off and
before the gap fill, `hm2p.kinematics.compute.reject_off_animal_keypoints`
sets to missing every keypoint that lies more than
`pose_max_dist_from_centre_mm` (default 100 mm, `config/pipeline.yaml`; `null`
switches the filter off) from the centre of its frame. The centre is the
per-axis median of the eight pipeline keypoints that passed the likelihood
cut-off. The median is used, and not the `mouse_center` keypoint, because a
misplaced `mouse_center` would otherwise lead to the rejection of the seven
correctly placed keypoints. Frames with fewer than three such keypoints are
not filtered. The existing gap fill (up to 5 frames) and 3-frame median then
run as before, so short removals are interpolated and longer ones leave head
direction or position missing.

`kinematics.h5` records the limit as the attribute `max_dist_from_centre_mm`
(`"none"` when switched off) and, for each pipeline keypoint, the fraction of
frames the filter removed as `off_animal_rejected_frac_<keypoint>`.

The check "kept but off the mouse" on the tracking page still measures from
`mouse_center` and does not yet read these attributes; the annotated videos
do (see "Annotated tracking videos"). Files written before
this change have no such attribute and were not filtered. The 26 files on S3
were written with the filter on 2026-12-05 (see "Re-run of stages 3, 5 and
6"); stage 3b reads the pose files and was not affected.

The report page is the record of these checks: `reports/qc/qc-tracking.html`
applies the levels above, lists the sessions worst first and shows the sign-off
status. On the page built on 2026-11-29, 7 sessions have at least one check at
problem level, 15 have warnings only and 4 have none; the files that go with
the pose file match in all 26 sessions.

The per-session summaries on that page were collected on 2026-11-05 (the pose
files have not changed since 2026-05-29). The file checks were added on
2026-11-29 from the local mirror of `s3://hm2p-derivatives`, without a new
collection from S3.

Two properties of `labelled_30fps.mp4` to allow for when it is viewed with the
pose file:

- Every labelled video is 416 x 304 pixels. The videos DLC ran on have eight
  different sizes (768 to 896 pixels wide, 608 to 672 high; `frame_dimensions`
  in the `_meta.pickle` beside each pose file), and 6 of the 26 are 832 x 608.
  Pose coordinates are in the pixels of the DLC input video, so the labelled
  video has to be scaled by `width / 416` in x and `height / 304` in y, which
  differ in 20 sessions.
- It has one frame (17 sessions) or two frames (9 sessions) fewer than the pose
  file.

## References

- Mathis A, Mamidanna P, Cury KM, et al. 2018. "DeepLabCut: markerless pose estimation of user-defined body parts with deep learning." Nature Neuroscience 21:1281–1289. doi:10.1038/s41593-018-0209-y. https://github.com/DeepLabCut/DeepLabCut
- Weinreb C, Pearl JE, Lin S, et al. 2024. "Keypoint-MoSeq: parsing behavior by linking point tracking to pose dynamics." Nature Methods 21:1329–1339. doi:10.1038/s41592-024-02318-2. https://github.com/dattalab/keypoint-moseq
- Chen T, Guestrin C. 2016. "XGBoost: a scalable tree boosting system." Proceedings of KDD 2016, 785–794. doi:10.1145/2939672.2939785. https://github.com/dmlc/xgboost
- Voigts J, Harnett MT. 2020. "Somatic and dendritic encoding of spatial variables in retrosplenial cortex differs during 2D navigation." Neuron 105:237–245. doi:10.1016/j.neuron.2019.10.016.
- Amarasingham A, Harrison MT, Hatsopoulos NG, Geman S. 2012. "Conditional modeling and the jitter method of spike resampling." Journal of Neurophysiology 107(2):517–531. doi:10.1152/jn.00633.2011.
- Francioni V, Padamsey Z, Rochefort NL. 2019. "High and asymmetric somato-dendritic coupling of V1 layer 5 neurons independent of visual stimulation and locomotion." eLife 8:e49145. doi:10.7554/eLife.49145.
- Beaulieu-Laroche L, Toloza EHS, Brown NJ, Harnett MT. 2019. "Widespread and Highly Correlated Somato-dendritic Activity in Cortical Layer 5 Neurons." Neuron 103(2):235–241.e4. doi:10.1016/j.neuron.2019.05.014.
- Zong W, Obenhaus HA, Skytøen ER, et al. 2022. "Large-scale two-photon calcium imaging in freely moving mice." Cell 185:1240–1256. doi:10.1016/j.cell.2022.02.017.
- Rupprecht P, Carta S, Hoffmann A, et al. 2021. "A database and deep learning toolbox for noise-optimized, generalized spike inference from calcium imaging." Nature Neuroscience 24:1324–1337. doi:10.1038/s41593-021-00895-5. https://github.com/HelmchenLabSoftware/Cascade
- Savitzky A, Golay MJE. 1964. "Smoothing and differentiation of data by simplified least squares procedures." Analytical Chemistry 36:1627–1639. doi:10.1021/ac60214a047. Implementation: `scipy.signal.savgol_filter`.
- Mukamel EA, Nimmerjahn A, Schnitzer MJ. 2009. "Automated analysis of cellular signals from large-scale calcium imaging data." Neuron 63:747–760. doi:10.1016/j.neuron.2009.08.009.
- Janesick JR. 2007. "Photon Transfer." SPIE Press. doi:10.1117/3.725073.
- Sen PK. 1968. "Estimates of the regression coefficient based on Kendall's tau." Journal of the American Statistical Association 63:1379–1389. doi:10.1080/01621459.1968.10480934. Implementation: `scipy.stats.theilslopes`.
- Dombeck DA, Harvey CD, Tian L, Looger LL, Tank DW. 2010. "Functional imaging of hippocampal place cells at cellular resolution during virtual navigation." Nature Neuroscience 13:1433–1440. doi:10.1038/nn.2648
