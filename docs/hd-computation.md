# Head Direction Computation

How head direction (HD) is computed from DLC pose tracking keypoints
in the hm2p pipeline (Stage 3 — Kinematics).

## Overview

HD is computed by fusing up to four angular estimates from the 5 head
keypoints, combined per frame by a **confidence-weighted circular mean**
(`compute_hd_multi`). Each estimate is weighted by the mean DLC confidence
of its keypoints. The system falls back gracefully when
keypoints are occluded (e.g. nose hidden behind the 2P implant).

## Head keypoints

```
                  nose_tip
                    ●
                   / \
                  /   \
     left_ear ● ── ● ── ● right_ear
                   |
              head_midpoint
                   |
                   ● neck
```

| Keypoint | Role in HD |
|---|---|
| `nose_tip` | Front of head — used in estimates 2 and 3 |
| `left_ear` | Primary HD estimate (ear perpendicular) |
| `right_ear` | Primary HD estimate (ear perpendicular) |
| `head_midpoint` | Rigid skull reference — used in estimate 2 |
| `neck` | Head-body junction — used in estimate 3 |

## The estimates

Stage 3 uses estimates 1, 2, 3 and 5. Estimate 4 exists only in the older
`compute_head_direction`, which no stage calls.

### Estimate 1: Ear perpendicular (primary)

The direction perpendicular to the line connecting the two ears.

```
            nose (facing up)
               ↑
               |  ← HD direction (perpendicular to ear line)
               |
   L_ear ●─────┼─────● R_ear
               |
              body
```

**Formula:** `atan2(left_ear_x - right_ear_x, left_ear_y - right_ear_y)`

This is the classic method used in most freely-moving HD studies. It works
well when both ears are clearly visible. Fails when one ear is occluded
(e.g. mouse against a wall, or ear hidden under the implant wiring).

### Estimate 2: Nose → implant axis

The direction from the implant (rear of skull) to the nose (front of head).
This is the head midline.

```
         nose_tip
            ●
            ↑  ← HD direction
            |
            ● head_midpoint
```

**Formula:** `atan2(nose_x - implant_x, nose_y - implant_y)`

The implant is rigidly fixed to the skull and always visible (high-contrast
metal/ceramic). This estimate is robust when ears are ambiguous but fails
when the nose is occluded behind the implant (certain head-down poses).

### Estimate 3: Nose → neck axis

The direction from the neck (base of skull) to the nose.

```
         nose_tip
            ●
            ↑  ← HD direction
            |
            ● neck
```

**Formula:** `atan2(nose_x - neck_x, nose_y - neck_y)`

Fallback when the implant keypoint is unreliable. Less precise than
estimate 2 because the neck is softer tissue (slight movement relative
to skull), but still useful when other estimates are unavailable.

### Estimate 4: Ear midpoint → nose

Direction from the midpoint of the two ears to the nose.

```
         nose_tip
            ●
            ↑  ← HD direction
            |
    L_ear ●─●─● R_ear
         midpoint
```

**Formula:** `atan2(nose_x - mid_x, nose_y - mid_y) - 90°`

Combines ear and nose information. Useful when one ear is slightly
off but both still above threshold — the midpoint averages out
single-ear noise.

### Estimate 5: Neck → implant axis

Direction from neck to implant (head axis without requiring nose).

```
    head_midpoint
            ●
            ↑  ← HD direction
            |
            ● neck
```

**Formula:** `atan2(implant_x - neck_x, implant_y - neck_y) - 90°`

Works when the nose is completely hidden (head-down poses, grooming).
The implant and neck are both rigid/semi-rigid landmarks that are
rarely occluded simultaneously.

## Fusion: confidence-weighted circular mean

Each estimate is weighted by the **mean DLC confidence** of the keypoints
involved. Estimates that disagree with the others are left out first
(`docs/qc-reports.md`, "Implausible speeds").

1. For each estimate, compute weight = mean(confidence of keypoints)
2. Convert each to a weighted unit vector: `w × (cos θ, sin θ)`
3. Sum the weighted vectors
4. Take the angle of the resultant: `atan2(Σ w·sin θ, Σ w·cos θ)`

```
    Est 1 (ears, conf=0.98):        0.98 × (0.71, 0.71)
    Est 2 (implant→nose, conf=0.95): 0.95 × (0.68, 0.73)
    Est 3 (neck→nose, conf=0.60):    0.60 × (0.72, 0.69)
    Est 4 (earmid→nose, conf=0.95):  0.95 × (0.70, 0.71)
    Est 5 (neck→implant, conf=0.60): 0.60 × (0.69, 0.72)
    ──────────────────────────────────────────
    Weighted sum → Fused HD ≈ 45.1°
```

High-confidence estimates dominate. When the nose is behind the implant
(low nose confidence), estimates 2, 3, and 4 get low weight and the
fusion naturally relies on the ears (estimate 1) and neck→implant
(estimate 5). When no confidence data is available (legacy pose files),
all estimates get equal weight (w=1).

## Fallback chain

```
All 5 head keypoints available:
  → Circular mean of 3 estimates (most robust)

Nose occluded (behind implant):
  → Ear perpendicular only (estimate 1)

One ear occluded (against wall):
  → Nose→implant + nose→neck (estimates 2 + 3)

Only ears available (legacy 5-bodypart pose data):
  → Ear perpendicular only (backwards compatible)

Both ears + implant missing (rare):
  → Nose→neck only (estimate 3)

All head keypoints NaN:
  → NaN for that frame
```

## Post-processing

After computing the fused wrapped angle (0–360°) per frame:

1. **Unwrap** the frames that have a value: remove the 360° steps.
2. **Fill gaps** by a straight line in the unwrapped angle, so that the
   filters below see a continuous signal. (Until 2026-12-25 gaps were filled in
   the wrapped angle, which went the long way round where the head crossed
   0/360 during a gap and bent the frames beside it.)
3. **Median filter**, 3 frames.
4. **Savitzky-Golay filter**, 5 frames, order 2 (Schafer 2011. "What is a
   Savitzky-Golay filter?" IEEE Signal Process. Mag. 28(4):111-117.
   doi:10.1109/MSP.2011.941097).
5. **Restore the gaps**: frames without a value stay without one.

movement's filters work on positions, not on a single angle over time, so scipy
is used here.

## Camera rotation correction

Before HD computation all keypoints are turned so that the maze lies the same
way in every session (`hm2p.kinematics.maze_frame`): by 180° in the three
sessions with `orientation = 180`, and by the small tilt of the maze in the
image. The tracked videos of the sessions with `orientation = 90` already have
that turn.

## Time of each frame

The tracker ran on 30 fps copies of the 100 fps videos (`ffmpeg -r 30`). Frame
`n` of such a copy shows camera frame `ceil((n - 1.4) / 0.3)` (0, 1, 2 for the
first three), and it gets the time of that camera frame
(`hm2p.pose.video_frames`; checked by frame checksums on the two videos at hand).
Until 2026-12-25 the pose frames were spread evenly over the recording, which put
them about 40 ms late at the start and right at the end.

## Perspective, camera height and scale

Keypoints above the floor appear displaced away from the camera centre. They are
moved back by `hm2p.kinematics.perspective`, which needs the height of each
keypoint and of the camera:

- *Keypoints.* All parts of the head, the neck and the mid back lie within 2 mm
  of each other, the body centre 4 mm and the tail base 9 mm lower (measured from
  the displacement itself, all 26 recordings).
- *Camera.* About 514 mm above the floor with the 4 mm lens and 907 mm with the
  6 mm lens, from the scale and the focal length.
- *Scale.* From the maze outline in the image and the size of the maze in the
  laser-cut drawing (500 x 347 mm), not from the hand measurement in `meta.txt`,
  which varies by 3 % between recordings of the same maze.

Until 2026-12-25 the nose, the head midpoint and the neck were not corrected at
all (the table held `nose` instead of `nose_tip` and lacked the other two), the
ears were taken to be 40 mm high, and the camera 700 mm high for both lenses.
Head direction was hardly affected, because the ears moved together and the other
three stayed together; head position was, by up to about 1 cm at the far end of
the maze.

## Zero and sign

In the frame of the tracked video (x to the right, y down), after the turn
stage 3 applies for the session's orientation:

| Head facing | `hd_deg` (wrapped) |
| --- | --- |
| left of the image (-x) | 0 |
| down the image (+y) | 90 |
| right of the image (+x) | 180 |
| up the image (-y) | 270 |

That is `hd_deg = 180 - atan2(dy, dx)` for a head pointing along `(dx, dy)` in
image or maze coordinates. Head direction therefore increases when the head
turns counter-clockwise as seen from above, taking the video as an unmirrored
view: **positive `ahv_deg_s` is a turn to the left**, negative a turn to the
right.

Checked on 2026-12-23 against the turns of the maze route
(`docs/maze-route.md`, check 5), whose left and right were named from video:
in passes through a junction that do not come out of a dead end, head
direction rises in 87 % of 1,431 left turns and falls in 92 % of 1,643 right
turns, and left turns rise more often than right turns in 26 of 26 recordings.
The relation of head direction to the direction of travel in maze coordinates
is the same in all 26 recordings (movement page, "HD vs maze frame").

Until 2026-12-23 `hm2p.analysis.ahv` described positive AHV as clockwise,
`ahv_modulation_index` returned the clockwise and counter-clockwise means
exchanged, and `hm2p.analysis.event_aligned.turn_events` labelled positive
onsets `turn_right`. Tables made before then by
`scripts/run_celltype_hypotheses.py` (event types `turn_left`, `turn_right`)
have the two exchanged. The value of `ahv_asymmetry_index` is unchanged; it
is positive when the rate is higher in turns to the left. No pipeline stage
stores these labels: `kinematics.h5`, `sync.h5` and `analysis.h5` are not
affected.

## Output

The final HD signal is stored as:
- `kinematics.h5:/hd_deg` — unwrapped, in degrees, float32
- `sync.h5:/hd_deg` — same, aligned to imaging frames

---

## Head position, body position and speed

- *Head position* (`x_head_mm`, `y_head_mm`): confidence-weighted mean of the head
  midpoint, the centroid of nose and ears, and the midpoint of nose and neck
  (`compute_head_position`).
- *Body position* (`x_body_mm`, `y_body_mm`; also stored as `x_mm`, `y_mm`):
  confidence-weighted mean of mid back, body centre and tail base
  (`compute_body_position`).
- *Speed* (`speed_head_cm_s`, `speed_body_cm_s`; `speed_cm_s` is the body speed):
  3-frame median of the position, then the gradient over the frame times
  (`compute_speed_from_position`).
- *Movement state* (`move_state`): `docs/qc-reports.md`, "Movement states".

`compute.py` also holds functions for posture angles (head against body, neck)
and for speeds averaged over keypoints. No stage calls them.

## Angular head velocity (AHV)

AHV is the time derivative of the **fused HD signal** — so it benefits
from all the confidence-weighted fusion described above. A cleaner HD
signal (less frame-to-frame jitter) produces a cleaner AHV.

**Formula:** gradient of the smoothed, unwrapped HD over the frame times
(`compute_ahv`).

**Output:** `kinematics.h5:/ahv_deg_s` — degrees/second, float32.
Positive = leftward rotation, negative = rightward.

---

## Implementation

Source: `src/hm2p/kinematics/compute.py`

Key functions:
- `compute_hd_multi()` — the four estimates and their fusion
- `_ear_perpendicular_angle()`, `_vector_angle_deg()` — the single estimates
- `_unwrap_and_smooth()` — unwrap, fill gaps, median and Savitzky-Golay filter
- `compute_head_position()`, `compute_body_position()` — positions in mm
- `compute_speed_from_position()`, `compute_ahv()` — speed and turning speed

Tests: `tests/kinematics/test_compute.py`
