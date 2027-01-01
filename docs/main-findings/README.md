# Main findings report

[main-findings.html](main-findings.html) is an interactive page on the main findings of the
project as of 28 December 2026, with the tests over cells added on 30 December and the
comparison of the cell types on every analysis and the model of each cell added on
31 December ("Record of the results" below). It is one self-contained file: open it in a
browser.

It starts with an executive summary (title, abstract, key findings with how firm each one is,
and a summary table of the differences between the two cell types) and has sections on the
injection sites, behaviour in the maze, movement syllables, activity with movement and light,
tuning to head direction and place, walls and junctions, a model of each cell, Penk+ against
Penk⁻CamKII+ neurons, slice recordings and cell shape. The last section lists limits and
methods. The abstract is a summary of this page, not of a paper.

## Data

The maze results come from the re-run of stages 3 to 6 with the DeepLabCut model
`dlc-20261227-hrnetw32-snap180`. The slice recordings, reconstructions and injection sites are
those of the reviews of 25 and 26 December ([patching-review](../patching-review/),
[injection-sites.md](../injection-sites.md)). Methods and their sources are described in
[qc-reports.md](../qc-reports.md), [stats-strategy.md](../stats-strategy.md),
[maze-route.md](../maze-route.md) and [calcium-transients.md](../calcium-transients.md).

The control is a subset of the regions of interest that the classifier rejected (neither
cell body nor dendrite). Rejected regions whose calcium events are like those of cells
(event signal-to-noise of 3 or more, decay between 0.2 and 4 s, five or more events) are
probably cells or their processes and are left out, as are rejected regions with no calcium
event at all. The control is the rest: 1,167 of 2,872 (decision of 31 December 2026;
`scripts/main_findings/roi_groups.py`).

## Unit of analysis

Results in which a cell is its own control are given over cells: lights on against off, moving
against still, a map from the same against the other light, activity around a move against what
the movement state gives, and a share of cells against chance. Each cell is divided by its own
mean. The estimate is the mean over cells in one condition divided by the mean in the other
(or a share of cells, or bits per event pooled over cells). The ratio of the means is used and
not the ratio of each cell, because a region with few calcium events often has all of them in
one condition, which makes its own ratio zero or infinite. The 95 % interval and the p value
come from a hierarchical bootstrap that draws mice and then cells within each mouse
(`hm2p.analysis.mixed_stats.hierarchical_bootstrap`, used through
`scripts/main_findings/cell_level.py`; see [stats-strategy.md](../stats-strategy.md)). The
number of mice that show an effect is given beside each result.

Comparisons between Penk+ and Penk⁻CamKII+ neurons, between cell bodies and control regions,
and of behaviour compare mice, with one value per mouse.

`celltype/compare.py` compares the two cell types on the main measures of every analysis, those
on the page and the first looks below, from the per-cell tables the other scripts have written.
Each measure has three p values (decision of 31 December 2026; before that the test per mouse
within fibre type was the primary one):

- **Over cells, the primary test**: difference of the means over cell bodies, with the mice and
  then the cells of each cell type resampled (`cell_level.group_difference_test`).
- **Cell types shuffled over mice**: the same cell-level difference, divided by the standard
  deviation of its bootstrap values, against every other way of giving the cell types to the
  mice (1,364 ways for 11 against 4 mice; `cell_level.group_shuffle_check`). This is an exact
  permutation test of the cell-level difference in which the mice are exchanged. The same
  function gives `false_positive`, the share of the shuffled labellings in which the
  bootstrap gives p < 0.05, as a check that the bootstrap keeps its level with four mice in
  one group.
- **Per mouse**: one value per mouse (mean over its cell bodies of all its recordings, five or
  more), exact permutation of the cell type over mice (`mouse_level.py`).

The fibre type of a recording is not used when the cell types are compared (decision of
31 December 2026), here and in `robust/summarise.py`, `tuning/groups.py`, `turning/summarise.py`
and the summaries of `encoding/`. A mouse recorded with both fibre types is one mouse. The
comparisons of cell bodies with control ROIs and of behaviour still take that mouse once per
fibre type. The page lists every comparison in its section on the cell types, with p values
that are not corrected, and states how many remain after the Benjamini-Hochberg correction
over all of them.

Result of the check on 31 December 2026, 181 measures: with the cell types shuffled over mice
the bootstrap gives p < 0.05 in 3.9 % of cases on average (median 3.2 %; 10th to 90th
percentile of the measures 0.9 % to 7.8 %; largest 14 %). It is above 5 % mostly in measures
that differ strongly between mice, among them those with the smallest p values (brightness
12 %, irregularity of the intervals 13 %, effect of movement on events 10 %); for those the p
value against the shuffles is the safer one. Over cells 9 measures are below 0.05, against the
shuffles 12, per mouse 5; none remains after correction. Taking the fibre type out changed one
result: the larger effect of light in Penk-negative CamKII+ mice had p = 0.007 per mouse within
fibre type and has p = 0.076 per mouse without it (0.52 over cells).

`celltype/basic.py` (31 December 2026) gives every cell body a set of properties that need no behaviour:
timing and shape of the calcium events, how irregular they are in time, the course of the spike
rate over seconds, how far a cell follows the other cell bodies of its recording, its response
at the switches of the lights, and the size and shape of the ROI (helpers in
`celltype_stats.py`, with unit tests). `celltype/compare.py` tests each of them like every
other measure. The script also asks whether the properties together tell the cell type of a
mouse left out of the fit (logistic regression, area under the curve over mice, tested by
giving the mice other cell types at random). The size of a calcium event and the spike rate
depend on the background correction of each ROI, so those two are not comparable between cells
in absolute terms; the properties of timing do not have this limit. The first section of the page has a short
table of the differences with the most support and of the main measures in which none was
found; the build stops if a measure no longer belongs in the group the table puts it in. A new analysis should add its main measure
there.

Benjamini & Hochberg 1995. "Controlling the false discovery rate: a practical and powerful
approach to multiple testing." J R Stat Soc B 57(1):289-300.
doi:10.1111/j.2517-6161.1995.tb02031.x

Saravanan et al. 2020. "Application of the hierarchical bootstrap to multi-level data in
neuroscience." Neurons, Behavior, Data analysis, and Theory 3(5). PMID 33644783, PMCID
PMC7906290; preprint doi:10.1101/819334.
Code: <https://github.com/soberlab/Hierarchical-Bootstrap-Paper>

## Activity signals

Four signals are compared (`scripts/main_findings/signals.py`): the spike rate estimated by
CASCADE, dF/F0, calcium events, and deconvolved dF/F0. Suite2p's own deconvolution is switched
off in this pipeline, so the synchronised files hold no deconvolved trace.
`deconv/compute.py` makes one with the same method (non-negative first-order model, no
sparsity penalty; `hm2p.calcium.deconv`) from dF/F0 after the FISSA correction, with a decay
time constant of 0.4 s, the median measured in the counted cell bodies. It differs from what
Suite2p would store in that it starts from the FISSA trace and not from Suite2p's own
neuropil subtraction.

Friedrich et al. 2017. "Fast online deconvolution of calcium imaging data." PLoS
Computational Biology 13(3): e1005423. doi:10.1371/journal.pcbi.1005423
Code: <https://github.com/j-friedrich/OASIS>

`robust/compute.py` and `robust/summarise.py` repeat the main measures for each signal, for
cell bodies, dendrites and the control regions. They also repeat the tuning tests with the
number of calcium events held fixed. `passes/compute.py`
runs on another signal when `HM2P_SIGNAL` is set. It also makes two tests of the past, for
cell bodies, control regions and behaviour, with the lights on and off: whether activity
after a junction differs by the arm the mouse came from, given the junction and the arm it
leaves by (`passes/from-cells.csv`), and whether activity after a corner module differs by
the dead end visited before leaving by the stem (`passes/stem-cells.csv`).
`passes/past_summary.py` summarises both for every signal that has been run, including
event onsets (`HM2P_SIGNAL=onsets`). These tests are not on the page.

## First looks that are not on the page

Three exploratory analyses of 30 December 2026 have their scripts under
`scripts/main_findings/` and write to `results/main-findings/` (not in git). Each is run for
the four signals and for cell bodies, dendrites and rejected regions, and reads only the
local files. They are first looks: none has been repeated on independent data. Of the
analyses listed here only the model of each cell (`encoding/`) is shown on the page, in its
own section and marked as a first look; `encoding/page_data.py` gathers its numbers into
`data/encoding.json`, and the build stops if they no longer support the text of the section. The summaries of `neighbours/`, `frames/` and `egocentric/` still compare
cells with all rejected regions; `robust/first_looks_by_group.py` gives their main measures
for the control regions alone.

- `neighbours/`: is activity in two maze squares alike by straight-line distance or by path
  distance (`hm2p.analysis.maze_geometry`)? Maps come from alternating blocks of time, so
  that two squares of a pair never share a block. `brain_movement.py` tests whether the
  left-or-right turn preference found there is explained by movement of the image, from
  the registration shifts of Suite2p (sideways shifts only; depth was not measured).
- `frames/`: is a direction preference consistent across the maze in the frame of the room,
  of the maze (towards or away from the centre) or of the body (left or right turn)?
  `cross_half.py` asks the plainer question whether a preferred head direction measured in
  one half of the maze holds in the other half, with cells selected in independent frames.
- `egocentric/`: egocentric boundary maps (`hm2p.analysis.egocentric`), their repeatability
  between halves of the recording, and what remains after maze square and head direction.
- `turning/` (31 December 2026): tuning to the signed turning speed of the head, as described
  for angular head velocity in mouse retrosplenial cortex by Keshavarzi et al. 2022. Per ROI:
  activity in left turns minus right turns with maze square, heading quadrant and movement
  state held; the same by band of turning speed; a time-shift test; the difference of one
  half of the recording signed by the preference of the other half; lights on against off;
  and the time course around the turn. `HM2P_TURN_RESID=1` repeats it after movement of the
  image is regressed out of the traces. Helpers in `turning_stats.py`, with unit tests.
  `summarise.py` also compares the two cell types, per mouse (fibre type not used) and over
  cells (`cell_level.group_difference_test`).

- `tuning/preferred_direction.py` (31 December 2026): whether the preferred head directions of
  the tuned ROIs are spread evenly or drawn to the two axes of the maze, against what the
  sampling of head direction alone produces (activity shifted in time).

- `encoding/` (31 December 2026): one Poisson model per cell body predicts its activity in
  every frame from turning speed, heading, place, place by heading, the distance to the walls
  around the head, speed and movement state, and the lights, all at once. Models with and
  without one group of regressors are compared on blocks of time left out of the fit, after
  Hardcastle et al. 2017, so that a variable is credited only with what the others cannot
  explain.
  - `cells.py` is the analysis in use. Each cell is tested on its own held-out time: the gain
    of one model over another in log-likelihood is summed within each block of two light
    cycles, about fifteen per recording, and tested across the blocks with a one-sided
    Wilcoxon signed-rank test (`encoding_stats.block_gains`, `signed_rank_p`), as in
    Hardcastle et al. 2017. It also gives the share of the deviance and of the variance of
    held-out activity that the model accounts for, and the light test: each group within the
    frames with the lights on and within those with them off, and whether a separate curve
    for the lit frames improves the prediction. As a check the model of every recording is
    also fitted to the cell bodies of another mouse, frame for frame; 0.5 to 5.8 % of those
    cells pass for the behaviour and its parts, where 5 % or fewer are expected.
    `cells_summary.py` summarises it and compares the two cell types.
  - A first version of the test shifted the activity of each held-out fold against the
    behaviour 1,000 times. With the behaviour of another mouse it passed about 10 % of the
    cells, with p values piled up at both ends: activity and prediction both vary more with
    the lights on and early in a session, and a shift breaks that. Removing the rhythm of
    the lights or slow drift from the prediction, folds made of unbroken stretches and
    shifts of less than a minute did not change this (tried on eight recordings on
    2026-12-31), so the test was replaced. The shares of cells on the page before the
    replacement were too high (all regressors 88 %, now 67 %; heading 27 %, now 12 %).
  - `shared.py` adds two things. The activity of the other cell bodies of the recording (those
    at least 30 pixels away) as a predictor, alone and with the behaviour, which gives how
    much of a cell's activity is shared with other cells and not explained by the behaviour.
    And shapes that the cells share: the coefficients of all cells are reduced to the K
    patterns they have most in common (fitted without the fold that is then predicted), and
    every cell is fitted again with K weights on those patterns. `shared_summary.py`
    summarises both.
  - `peeks.py` (31 December 2026) asks whether cell bodies respond to peeks: bumps over the time from
    the start of each peek are added to the full model and tested in the same way. Peeks add
    to the prediction in about 10 % of cell bodies, and in 9 to 12 % of the cell bodies of
    another mouse, so no response to peeks is shown; for this sparse regressor the check
    itself is above 5 %.
  - `pilot.py` and `pilot_summary.py` are the first version, which also fitted control ROIs
    and set chance by one shift of the activity per ROI. `cells.py` takes the regressors and
    the ridge strength per recording from it (`pilot.py 7 all` first).
  Helpers in `encoding_stats.py`, with unit tests; the basis functions are those of
  `hm2p.analysis.encoding`.

- `tuning/preferred_direction.py` (31 December 2026): whether the preferred head directions of
  the tuned ROIs are spread evenly or drawn to the two axes of the maze, against what the
  sampling of head direction alone produces (activity shifted in time).

- `encoding/` (31 December 2026; a pilot on four recordings, then all 23): one Poisson model per ROI predicts
  its activity in every frame from turning speed, heading, place, the distance to the walls
  around the head, speed and movement state, and the lights, all at once. Models with and
  without one group of regressors are compared by their log-likelihood on blocks of time left
  out of the fit, after Hardcastle et al. 2017, so that a variable is credited only with what
  the others cannot explain. A second, stricter design gives the model a quarter of a maze
  square as place and a term for every square and heading quadrant. `pilot_summary.py` sets
  each value against control ROIs and against activity shifted in time, and compares the two
  cell types on each group of regressors. `pilot.py 7 all` runs every recording (about half an
  hour; each job is saved under `encoding/parts/`), and `pilot_summary.py all` writes
  `encoding/all-per-roi.csv`, which `celltype/compare.py` reads. Helpers in
  `encoding_stats.py`, with unit tests; the basis functions are those of
  `hm2p.analysis.encoding`.

- `hd_precision/` (1 January 2027): the measurement error of head direction, whether it
  differs between lights on and off, and how much it limits tuning curves and decoding.
  `compute.py` reads three things and stops if one of them is not from the model that
  `results/qc/root-2026-12-28/dlc-champion.json` names: the stage 3 `kinematics.h5` at the
  30 Hz of the tracked video, the unfiltered DeepLabCut output
  (`results/qc/root-2026-12-28/pose/`), and the predicted and labelled positions that the
  training run stored for the labelled frames
  (`results/dlc-retrain-2026-12-26/lr5e-5/models/_per_bodypart_eval.json`; no network is
  run). 25 recordings of 15 mice (11 Penk+, 4 Penk⁻CamKII+): the 23 of the analysis and the
  two left out for imaging quality alone. In 10 of the 25 the periods in which the tether
  held the mouse are not marked. Tables are written to `results/main-findings/hd_precision/`
  (84 s on the Mac). Helpers in `hd_precision_stats.py`, with unit tests. Values below are
  the median over recordings with the range over recordings, unless stated.

  The stored head direction is not the ear vector. Stage 3 takes the likelihood-weighted
  circular mean of those of four estimates that agree within 30° (perpendicular to the
  ears; `head_midpoint` → `nose_tip`; `neck` → `nose_tip`; `neck` → `head_midpoint`),
  removes jumps that are reversed within 3 s and frames above 1,500°/s, and smooths with a
  3-frame median and a Savitzky–Golay filter of 5 frames (`hm2p.kinematics.compute`,
  `hm2p.kinematics.plausibility`).

  - **Against the human labels** (157 labelled frames of the four recordings held out of
    training, four mice). Error per head keypoint: median 2.2 to 2.8 px, root mean square
    2.9 to 5.7 px. The ear vector lies 4.3° from the labelled one (median size; circular SD
    8.1°; none above 45°), `head_midpoint` → `nose_tip` 5.4° (circular SD 16.0°; 3 % above
    45°). The angular SD derived from the pixel error and the distance between the two
    keypoints (28 px between the ears, 19 px from head midpoint to nose; errors of the two
    keypoints taken as independent and equal in all directions:
    `hd_precision_stats.angle_sd_from_point_error`) is 6.6 to 7.7° for the ears and 8.6 to
    13.8° for the nose line, the lower value from the median and the higher from the root
    mean square error. It agrees with the measured one. These errors include that of the
    labeller.
  - **Fast component.** Circular SD of head direction within 1 s of stillness: 0.9° for the
    fused direction (0.3 to 4.0°), 0.9° for the ears, 1.3° for the nose line, 0.9° for the
    ear vector of the unfiltered output. Errors of the network on nearly identical frames
    are correlated and the head can turn while the body is still, so this is the scatter
    from frame to frame and not a bound on the error.
  - **Agreement of the two estimates fixed to the head** (ears minus nose line, both
    present in 99.3 % of frames): circular SD 12.5° (8.0 to 20.0°), median size 7.5°, mean
    −2.4° (−12.9 to 9.9°). Two independent errors of the median sizes found against the
    labels would differ by an SD of about 10°; by the same measure (1.4826 × median size)
    the difference here has 11°. The circular SD is 8 to 10° in the six recordings from
    October 2022 on and 11 to 20° in the 19 before. The estimates through the neck differ from the ears by an SD of 8.8° (nose)
    and 7.5° (head midpoint); they include the posture of the head on the neck.
  - **Part that depends on head direction and place.** The mean difference between the two
    estimates varies with head direction in the maze frame. The part that repeats between
    odd and even light cycles has an SD of 4.2° over the 36 bins of head direction (1.8 to
    12.4°), 2.5° over the 23 squares (0 to 9.5°) and 5.8° over square by head direction
    (3.0 to 17.6°). Over head direction it is a first harmonic of amplitude 4.8° (1.5 to
    13.9°) and a second of 3.2° (1.1 to 10.0°); the second has its maximum at 125 to 170°
    (modulo 180°) in every recording. The fourth harmonic, which could draw preferred
    directions to the two axes of the maze, is 1.2° (0.3 to 2.8°). At least one of the two
    estimates carries this offset. How much of it is in the fused direction is not known:
    there is no reference for it.
  - **Gross errors.** The two estimates differ by more than 45° in 0.45 % of frames (0.07
    to 2.8 %), by more than 90° in 0.03 % (0 to 0.16 %) and by more than 135° in 0.01 %.
    Episodes above 90°: 6 per recording (0 to 37), two frames long (none over 1 s). In
    those frames the fused direction is not reported in 71 %; it is reported and more than
    90° from its value before the episode in at most 0.01 % of all frames of a recording.
    An exchange of head and tail turns all four estimates together and does not show in
    their difference. For that case: with the body moving faster than 10 cm/s the fused
    direction is more than 135° from the direction of travel in 1.1 % of frames (0 to
    7.8 %; the check of the movement QC page, `hm2p.qc.movement.axis_agreement`).
  - **Likelihood.** Below the cut-off of stage 3 (0.5) in 1.2 % of frames for the nose (0.3
    to 8.4 %), 0.1 to 0.2 % for each ear and the head midpoint, 0.02 % for the neck. No
    fused direction in 0.14 % of frames (0.03 to 6.5 %; the largest value is recording
    20220531_11_06_13_1117217). A head keypoint is below the cut-off in 0.7 % of frames
    while still, 2.6 % on the spot and 1.2 % travelling. In the first second after a switch
    of the lights no keypoint is below the cut-off more often than in the rest of that
    light period (any head keypoint after a switch to darkness: −1.2 percentage points, 95 %
    interval −3.0 to 0.04; after a switch to light: −0.4, −1.1 to 0.3), so the change of
    illumination does not disturb the tracking.
  - **Lights on against off** (paired within recording; mean difference, light minus dark,
    with a hierarchical bootstrap over mice and then recordings; 25 recordings, 15 mice; 75
    comparisons, p values not corrected). No difference in the fast component (fused
    direction −0.04°, 95 % interval −0.23 to 0.10), in the SD of the difference between the
    two estimates (−0.11°, −0.52 to 0.34) or its mean (−0.01°, −0.50 to 0.52), in the share
    of frames with a difference above 45° (−0.13 percentage points, −0.33 to 0.07), with a
    head keypoint below the cut-off (−0.6, −2.3 to 0.4) or without a fused direction (−0.4,
    −1.6 to 0.1), and none within a movement state. One comparison of the 75 has p < 0.05:
    with the body faster than 10 cm/s the fused direction is opposite to the direction of
    travel in 0.39 % of frames with the lights on and 0.90 % in darkness (−1.9 percentage
    points, −4.3 to −0.02, p = 0.043; higher in darkness in 9 mice, with the lights on in
    2). One in 75 is no more than chance gives, and the measure cannot tell an exchange of
    head and tail by the network from a mouse that moves backwards. Against the human
    labels the error is not larger in darkness: ear vector 5.3° with the lights on (62
    frames) and 4.0° off (95 frames; p = 0.13, lights permuted within recording), nose line
    6.6° and 4.6° (p = 0.049). `by-light.csv` has every measure per recording with its
    value in light and in darkness, for all frames and within each movement state; its
    columns are described in the docstring of `compute.py`.
  - **Cost for tuning and decoding**, on the frames a tuning curve uses (on the spot or
    travelling). An error of head direction that is independent of the activity multiplies
    the mean vector length of every cell by the mean vector length of the error
    distribution (exp(−σ²/2) for a wrapped normal of SD σ radians).
    - Tracking: 0.977 (0.966 to 0.990) if the whole difference between the two head-fixed
      estimates were error of the direction used, gross errors included; 0.988 if the two
      err independently and equally; 0.990 for the ear vector against the labels. A loss of
      1 to 2 %.
    - Turn of the head over the time course of the signal, from the measured fused
      direction: 0.962 (0.940 to 0.971) for the CASCADE spike rate, taken as a Gaussian of
      SD 0.2 s centred on firing, the smoothing of the ground truth of model
      `Global_EXC_10Hz_smoothing200ms` (median turn 5.3°, 90th percentile 26°); 0.892
      (0.843 to 0.914) for dF/F0, taken as an exponential decay of 0.4 s after firing
      (median turn 9.4°, 90th percentile 48°). Angular head velocity times lag gives 0.94
      and 0.79; it overstates the loss, because the velocity (median 49°/s while moving)
      does not last for the whole lag.
    - The turn of the head costs more than the tracking error in all 15 mice: about five
      to nine times as much for dF/F0 (11 % against 1 to 2 %), two to three times for the
      spike rate (4 %). Neither term differs between lights on and off (dF/F0: −0.003,
      −0.007 to 0.0003).
    - Decoding scored against the measured direction cannot have a median error below
      about 4 to 7° from tracking (7.2° is the median size of the difference between the
      two estimates, 4.3° that of the ear vector against the labels) and, while the mouse
      moves, about 5° (spike rate) to 9° (dF/F0) from the turn of the head, unless the
      decoder allows for the lag.
    - The attenuation is the same for all cells of a recording and does not move a
      preferred direction. The offset that depends on head direction can: the second
      harmonic of 3° compresses head directions around one axis and stretches them around
      the other. Whether this matters for an analysis of preferred directions depends on
      how much of it is in the fused direction, which these data do not give.

  Limits: one labeller and four held-out recordings; no reference for head direction other
  than those labels, so an error common to all keypoints is seen only in the comparison
  with the direction of travel; the time course of each signal is a model (0.4 s decay,
  0.2 s smoothing), not measured per cell, and the error of CASCADE in the timing of
  spikes comes on top.

  **Where the docstring of stage 3 and the code disagree.** The module docstring of
  `src/hm2p/kinematics/compute.py` describes the fused direction as the likelihood-weighted
  circular mean of the four estimates. `run()` as it ran (all 25 files carry the attribute
  `plausibility` = `on` with the default limits) does the following, which the docstring
  does not say. The docstring was not changed on this branch.

  1. Fusion. `compute_hd_multi` replaces the weighted mean by
     `plausibility.robust_circular_fusion`: the estimate furthest from the weighted mean is
     dropped while it is more than 30° from it, down to two estimates; a direction is
     reported when at least two estimates lie within 30° of the mean of those kept, or when
     the frame has only one estimate.
  2. Removal. A jump of more than 100° within 3 frames that returns to within 60° of the
     earlier value inside 3 s is removed (`excursion_mask`), and so are frames with an
     angular head velocity above 1,500°/s, with 2 frames either side (`gate_until_clear`).
     The direction is NaN there and `hd_reason` gives the rule.
  3. Smoothing. The fused direction is unwrapped, passed through a 3-frame median and then
     a Savitzky–Golay filter of 5 frames, order 2. The module docstring does not mention
     it; the docstring and the default of `_unwrap_and_smooth` give a 5-frame median, but
     `compute_hd_multi` calls it with 3.
  4. Angular head velocity. The docstring says gradient of the "median-filtered fused HD";
     `compute_ahv` applies the 3-frame median and the Savitzky–Golay filter once more
     before the gradient.
  5. Perspective. The keypoints are projected to the floor from an assumed height of each
     body part (`correct_dataset_perspective`) after filtering and before the four
     estimates are taken. The docstring does not mention it.
  6. Loading. The docstring names `movement.io.load_dataset()`; the code calls the loader
     of the tracker's format in `movement.io.load_poses`.

  **For the page.** `hd_precision/page_data.py` gathers the tables into
  `results/main-findings/data/hd_precision.json` (it computes nothing new; its docstring
  lists the content). The section is not built on this branch: `build.py`, `page/` and
  the page are unchanged. What follows is the text of the section, the charts and tables,
  and where each number is in the file.

  *Heading.* Head direction is measured to within a few degrees, equally well with the
  lights on and off; the time course of the calcium signal costs more tuning than the
  tracking error

  *Text.*

  > Head direction on this page is the direction stage 3 stores: the mean of up to four
  > estimates from the keypoints of the head and neck that agree with each other to within
  > 30°, smoothed over 5 video frames (0.17 s). On 157 labelled frames of 4 recordings that
  > the network was not trained on, the ear vector lies 4.3° from the one the labeller
  > marked (median size of the error; circular SD 8.1°) and the line from the head midpoint
  > to the nose 5.4° (circular SD 16.0°).
  >
  > In all 25 recordings (15 mice) the two estimates that are fixed to the head, ears and
  > nose line, can be compared in every frame. They differ by 7.5° (median size; circular
  > SD 12.5°, 8.0 to 20.0° over recordings), about what two independent errors of the size
  > found against the labels give. They differ by more than 90° in 0.03 % of frames, in
  > episodes of about two frames, and in 71 % of those frames stage 3 reports no direction.
  > While the mouse is still the stored direction scatters by 0.9° from frame to frame.
  >
  > The difference between the two estimates depends on where the head points in the maze:
  > its first harmonic over head direction has an amplitude of 4.8° and its second of 3.2°,
  > the second with the same phase in every recording; the fourth, which could draw
  > preferred directions to the axes of the maze, has 1.2°. At least one of the two
  > estimates is therefore off by a few degrees in a way that depends on head direction.
  > How much of this is in the stored direction is not known.
  >
  > None of this differs between lights on and off (mean difference light minus dark over
  > 25 recordings, hierarchical bootstrap over mice and then recordings): scatter while
  > still −0.04° (95 % interval −0.23 to 0.10), SD of the difference between the two
  > estimates −0.11° (−0.52 to 0.34), share of frames with a head keypoint below the
  > likelihood cut-off −0.6 percentage points (−2.3 to 0.4). Against the labels the error
  > is not larger in darkness (ear vector 5.3° with the lights on, 4.0° off). The first
  > second after a switch of the lights has no more keypoints below the cut-off than the
  > rest of the period. Of 75 comparisons of light and dark one has p < 0.05, which is no
  > more than chance gives: with the body moving faster than 10 cm/s the stored direction
  > is opposite to the direction of travel in 0.39 % of frames with the lights on and
  > 0.90 % in darkness (p = 0.043; higher in darkness in 9 mice, with the lights on in 2).
  > That is either the network exchanging head and tail or the mouse moving backwards.
  >
  > An error of head direction that is independent of the activity multiplies the mean
  > vector length of every tuning curve by the mean vector length of the error. For the
  > tracking error this factor is 0.977 to 0.990, a loss of 1 to 2 %. More is lost to the
  > activity signal. A calcium signal reports firing late and spread out in time, and in
  > that time the head turns: by 5.3° (median; 90th percentile 26°) over the 0.2 s
  > smoothing of the CASCADE spike rate and by 9.4° (48°) over a 0.4 s decay of dF/F0.
  > The factors are 0.962 and 0.892. In all 15 mice this is more than the tracking error
  > costs.
  >
  > For the results on this page. Tracking error and the lag of the signal lower the tuning
  > of a cell and cannot produce it: the time-shifted activity that sets chance is measured
  > against the same directions. The shares of cells tuned to head direction are therefore
  > not raised by the tracking, and the strength of tuning, as mean vector length, is
  > underestimated by a few per cent for the spike rate and by about a tenth for dF/F0. The
  > time course of calcium events, which the main tests use, was not modelled. The comparison of tuning with the lights on
  > and off is not affected, because both factors are the same in the two conditions
  > (tracking 0.0004, −0.0012 to 0.0018; dF/F0 −0.003, −0.007 to 0.0003). A decoder scored
  > against the stored direction cannot reach a median error below about 4 to 7° because of
  > the tracking, and about 5° (spike rate) to 9° (dF/F0) while the mouse moves, unless it
  > allows for the lag.

  *Where the numbers are in `hd_precision.json`.* `measures.<name>` has `median`, `min`
  and `max` over recordings; `light_dark` is a list with one entry per `measure` and
  `state`. Shares of frames are fractions in the file and per cent in the text.

  | In the text | In the file |
  | --- | --- |
  | 25 recordings, 15 mice; 157 frames, 4 recordings | `n.recordings`, `n.mice`; `labels.n_frames`, `labels.n_recordings` |
  | ear vector 4.3°, SD 8.1°; nose line 5.4°, SD 16.0° | `labels.ears.median_deg`, `.circ_sd_deg`; `labels.nose_head.median_deg`, `.circ_sd_deg` |
  | differ by 7.5°; SD 12.5°, 8.0 to 20.0° | `measures.agree_mad_deg.median`; `measures.agree_sd` |
  | more than 90° in 0.03 %; 71 % not reported | `measures.gross90.median`; `derived.gross90_fused_not_reported` |
  | episodes of two frames | `measures.episode_median_s.median` (0.067 s at 30 Hz) |
  | scatter 0.9° | `measures.still_sd_fused.median` |
  | harmonics 4.8°, 3.2°, 1.2° | `measures.offset_heading_h1_deg`, `_h2_deg`, `_h4_deg` (`median`); phase of the second: `measures.offset_heading_h2_peak_deg` (`min`, `max`) |
  | light minus dark: −0.04°, −0.11°, −0.6 points, with intervals | `light_dark` entries `still_sd_fused`/`still`, `agree_sd`/`all`, `low_any`/`all`: `diff_mean`, `lo`, `hi` |
  | labels 5.3° and 4.0° | `labels.ears.light_median_deg`, `.dark_median_deg` |
  | first second after a switch | `after_switch` entries with `measure` = `low_any` |
  | 75 comparisons, one below 0.05 | `derived.n_light_dark_tests`, `derived.n_light_dark_below_005` |
  | opposite to travel 0.39 % and 0.90 %, p = 0.043, 9 and 2 mice | `light_dark` entry `travel_opposite`/`fast_travel`: `light_median`, `dark_median`, `p`, `mice_higher_dark`, `mice_higher_light` |
  | tracking factor 0.977 to 0.990; loss 1 to 2 % | `measures.mvl_factor_tracking.median`, `labels.ears.mvl_factor`; `derived.loss_tracking` |
  | turn 5.3° (26°) and 9.4° (48°) | `measures.turn_spikes_median_deg`, `turn_spikes_p90_deg`, `turn_dff_median_deg`, `turn_dff_p90_deg` (`median`) |
  | factors 0.962 and 0.892; all 15 mice | `measures.mvl_factor_spikes.median`, `measures.mvl_factor_dff.median`; `derived.mice_time_costs_more` |
  | factors in light and dark: 0.0004 and −0.003 with intervals | `light_dark` entries `mvl_factor_tracking`/`moving`, `mvl_factor_dff`/`moving` |
  | decoding 4 to 7°; 5° and 9° | `labels.ears.median_deg`, `measures.decode_floor_deg.median`; `measures.turn_spikes_median_deg.median`, `measures.turn_dff_median_deg.median` |

  *Charts and tables.*

  1. Error against the human labels. Histogram; x: error of the direction in degrees (−60
     to 60, bins of 5°), y: number of labelled frames; one outline for the ear vector and
     one for the nose line (`labels.frames`).
  2. The two head-fixed estimates per recording. Dots; x: recording in order of date,
     grouped by mouse, y: degrees; two series: circular SD of the difference between the
     estimates, and scatter of the stored direction while still (`recordings`: `agree_sd`,
     `still_sd_fused`).
  3. Difference between the estimates by head direction. Lines; x: head direction in the
     maze frame (0 to 360°, 36 bins), y: ears minus nose line, relative to the mean of the
     recording, in degrees; one thin line per recording and the median as a thick line
     (`by_heading`).
  4. The same difference in the maze. The 23 squares of the maze drawn in place; colour:
     median over recordings of the difference in degrees (`by_square`, `cell` gives the
     column and row of a square). `offset_map` has it by square and head direction for a
     version with one panel per quadrant of head direction.
  5. Lights on against off. Four panels, one dot per recording; x: value in darkness, y:
     value with the lights on, with the line of equality. Panels: scatter while still
     (degrees); SD of the difference between the estimates (degrees); frames with a head
     keypoint below the cut-off (%); frames opposite to the direction of travel (%)
     (`light_dark`: `light`, `dark`, in the order of `recordings`).
  6. Factor on mean vector length. Dots, one per recording; x: three terms (tracking,
     turn of the head over the spike rate, turn of the head over dF/F0), y: factor from 0.8
     to 1 (`recordings`: `mvl_factor_tracking`, `mvl_factor_spikes`, `mvl_factor_dff`).
  7. Table of the error terms. Rows: error against the labels (ear vector, nose line);
     scatter while still; difference between the two estimates (median size, SD); its part
     that depends on head direction, on the square, and on both; difference above 45°, 90°
     and 135°; opposite to the direction of travel; each head keypoint below the cut-off;
     no direction. Columns: median, range over recordings, number of recordings and mice
     (`measures`, `labels`, `n`).
  8. Table of lights on against off. Rows: the measures of chart 5 and the three factors;
     columns: median with the lights on and off, mean difference with 95 % interval, p,
     mice higher in light and in darkness. All 75 comparisons in a table that opens on
     request (`light_dark`).

  *Opening summary.* None of these measures is a finding about the cells, and the two cell
  types were not compared, so nothing belongs in the table of their differences or among
  the key findings. Two sentences would support findings that are there: with "Tuning
  remains in complete darkness", that head direction is tracked equally well with the
  lights on and off; and in the limits and methods at the end, that the error of the
  stored direction has a median size of about 4 to 7° and that the time course of the
  signal lowers mean vector length by about 4 % (spike rate) to 11 % (dF/F0).

Keshavarzi et al. 2022. "Multisensory coding of angular head velocity in the retrosplenial
cortex." Neuron 110(3):532-543.e9. doi:10.1016/j.neuron.2021.10.031

Hardcastle et al. 2017. "A Multiplexed, Heterogeneous, and Adaptive Code for Navigation in
Medial Entorhinal Cortex." Neuron 94(2):375-387.e7. doi:10.1016/j.neuron.2017.03.025

Rupprecht et al. 2021. "A database and deep learning toolbox for noise-optimized, generalized
spike inference from calcium imaging." Nature Neuroscience 24(9):1324-1337.
doi:10.1038/s41593-021-00895-5. Code: <https://github.com/HelmchenLabSoftware/Cascade>

Berens 2009. "CircStat: A MATLAB Toolbox for Circular Statistics." Journal of Statistical
Software 31(10):1-21. doi:10.18637/jss.v031.i10

## Record of the results

| Date | What was computed | Code | Checks |
| --- | --- | --- | --- |
| 2026-12-28 | all sections of the page from the re-run of stages 3 to 6 | `scripts/main_findings/` at that date | listed in the pull requests of that date |
| 2026-12-30 | tests over cells (hierarchical bootstrap) | pull requests 112 and 113 | junction outputs reproduced exactly |
| 2026-12-31 | four signals, control group, first looks; tuning to turning speed; cell types on every analysis; model of each cell with its section on the page | pull requests 114 to 117, 121, 122 | unit tests of the helper modules; the page opened in a browser after each build |
| 2026-12-31 | model of each cell again with the test over blocks of held-out time: `encoding/cells.py 8` (about 6 min), `cells_summary.py`, `shared.py 8` (about 3 min), `shared_summary.py`, `page_data.py`, `celltype/compare.py`, `build.py --from-results`, all run on the Mac | branch `fix/model-chance-test` | 0.5 to 5.8 % of the cells of another mouse pass; 26 unit tests of `encoding_stats.py`; page opened in a browser, no script errors |
| 2026-12-31 | properties of the cell bodies that need no behaviour (`celltype/basic.py`), peeks in the model (`encoding/peeks.py 8`), then `celltype/compare.py` and `build.py --from-results`, all run on the Mac | branch `feat/celltype-basic` | 8 unit tests of `celltype_stats.py`; the seven earlier rows of the calcium signal reproduced exactly from the new table; page opened in a browser, no script errors |
| 2026-12-31 | cell types compared without fibre type and with the cell-level test checked by shuffling the cell types over mice: `celltype/compare.py` (about 75 s), `tuning/groups.py`, `robust/summarise.py` (2 min), `encoding/cells_summary.py`, `shared_summary.py`, `page_data.py`, `turning/summarise.py`, `build.py --from-results`, all run on the Mac | branch `feat/celltype-basic` | 6 new unit tests of `cell_level.group_shuffle_check`; the page opened in a browser, no script errors, 189 rows in the table of every comparison; no mention of a comparison within fibre type left on the page except the note that it was used before |
| 2027-01-01 | measurement error of head direction, lights on against off, and its cost for tuning and decoding (first look, not on the page): `PYTHONPATH=src results/venv-qc/bin/python scripts/main_findings/hd_precision/compute.py` (84 s), then `scripts/main_findings/hd_precision/page_data.py` with the same interpreter (writes `data/hd_precision.json` for the page, which is not built on this branch), both run on the Mac, 25 recordings | branch `feat/hd-precision`, commits `f8b5c55` (`compute.py`) and `3a0ea25` (`page_data.py`) | 16 unit tests of `hd_precision_stats.py`; all 25 `kinematics.h5` and pose files are from model `dlc-20261227-hrnetw32-snap180` and have the same number of frames (the script stops otherwise); the angular error of the ear vector derived from the pixel error (6.6 to 7.7°) agrees with the one measured on the labelled frames (6.4 to 8.1°); a first definition of the check against the direction of travel (head faster than 12 cm/s, more than 90°) gave 11 % because sideways movement of the head counted as travel, and was replaced by the definition of the movement QC page before the run recorded here; every number of the section text for the page compared with `data/hd_precision.json` |

## Changing the page

The page carries its data as JSON blocks. To change text, style or charts, edit
`scripts/main_findings/build.py` or `scripts/main_findings/page/` and run

```bash
python scripts/main_findings/build.py
```

Numbers in the text, the abstract included, are computed from the data.

## What the scripts need

Section 7 of [runbook.md](../runbook.md) lists every input folder and how the stage
outputs get there. In short:

- **Interpreter.** On the Mac, from the repository root, each script as a file:
  `PYTHONPATH=src results/venv-qc/bin/python scripts/main_findings/<folder>/<script>.py`.
  The scripts import their neighbours by plain name, so they are not run with `-m`.
- **Inputs besides `results/rerun-2026-12-26/`.** `build_sync.py` reads
  `data/s3/hm2p-derivatives/movement/` (`timestamps.h5`);
  `neighbours/brain_movement.py` reads the Suite2p files in
  `results/stage1/full-2026-12-18/`; `prep_static.py` reads `results/anatomy/`,
  `results/patching_review/` and the atlas in `~/.brainglobe`. The scripts that read
  the behaviour take it from `results/rerun-2026-12-26/kin-flat/<exp_id>.kinematics.h5`,
  which are links to the files under `kinematics/`.
- **Output folders.** Most scripts do not create their output folder. Create
  `results/main-findings/` with `behaviour`, `data`, `states`, `tuning`, `walls` and
  `passes` before the first run.
- **Two steps the order below leaves out.** `robust/raw_light_step.py` has to run
  before `robust/summarise.py`. `passes/compute.py` has to run four times before
  `robust/summarise.py`: once as it is, and with `HM2P_SIGNAL=dff`,
  `HM2P_SIGNAL=deconv` and `HM2P_SIGNAL=events`.
- **Results of an earlier run are reused.** `build_sync.py` skips a recording whose
  `sync.h5` exists, and `egocentric/compute.py` skips finished parts. After a stage
  has been run again, remove `results/main-findings/sync/` and the `parts/` folders
  before computing.
- **Recordings.** `exclude == 1` in `metadata/experiments.csv` leaves a recording out
  (3 of 26). `primary_exp` is not used.

## Computing the results again

The scripts in `scripts/main_findings/` read local copies of the stage outputs from
`results/rerun-2026-12-26/` and write to `results/main-findings/`. Both folders are
under the repository root, or under `HM2P_ROOT` if that is set, and are not in git. Nothing is
read from or written to S3. Run with `PYTHONPATH=src`, in this order:

1. `build_sync.py`, `behaviour/compute.py`, `syll/compute.py`, `prep_static.py`
2. `deconv/compute.py`, then `states/activity_by_state.py`, `states/light_switch.py`,
   `tuning/cells.py`, `tuning/controls.py`, `tuning/light_dark_events.py`, `walls/compute.py`,
   `passes/compute.py` (once as it is and once each with `HM2P_SIGNAL=dff`,
   `HM2P_SIGNAL=deconv` and `HM2P_SIGNAL=events`), `robust/compute.py`,
   `robust/raw_light_step.py`
3. `states/summarise.py`, `tuning/groups.py`, `tuning/ld_summary.py`, `walls/summarise.py`,
   `passes/summary.py`, `robust/summarise.py`
4. `extra.py`
5. the first looks whose per-cell tables the cell-type comparison reads: `neighbours/compute.py`,
   `neighbours/summarise.py`, `neighbours/brain_movement.py`, `frames/compute.py`,
   `frames/cross_half.py`, `egocentric/compute.py`, `turning/compute.py`, `turning/summarise.py`,
   `encoding/pilot.py 7 all`, `encoding/pilot_summary.py all`, `encoding/cells.py 8`,
   `encoding/cells_summary.py`,
   `encoding/shared.py 8`, `encoding/shared_summary.py`, `encoding/page_data.py`
6. `encoding/peeks.py 8`, `celltype/basic.py`, `celltype/compare.py`, then
   `build.py --from-results`

The commands as they are typed, what each step reads that is easy to miss, and which results
of an earlier run are reused are in section 7 of [the runbook](../runbook.md).

`states/light_switch.py` also writes one row per region to `states/light-move-cells.csv`, and
`passes/compute.py` one row per cell, event and time window to `passes/cell-windows.csv`. The
tests over cells read these two tables and the per-cell tables of the other scripts.

These are analysis scripts around functions of `hm2p`, which have their own tests. Of the
scripts themselves only the helper modules have unit tests (`tests/scripts/test_main_findings_*.py`).
Nothing compares the numbers of a rebuilt page with the page in git.
