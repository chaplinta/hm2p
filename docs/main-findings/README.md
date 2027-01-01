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

- `darkness/` (1 January 2027): whether the removal of visual cues changes behaviour beyond
  the time spent immobile, whether a change is a transient at the switch or lasts, and
  whether it could come from the tracking. `measures.py` (helpers in `darkness_stats.py`,
  with unit tests) reads the local `sync.h5` files through `load_behaviour` of
  `egocentric/compute.py`, the route, peeks and junction passes of `behaviour/behaviour.json`,
  and `hd_precision/by-light.csv` and `after-switch.csv` of the entry `hd_precision/`
  (branch `feat/hd-precision`); it writes tables to `results/main-findings/darkness/`
  (2 to 3 min on the Mac). It has to run after `behaviour/compute.py` and
  `hd_precision/compute.py`.

  25 recordings of 15 mice (11 Penk+, 4 Penk⁻CamKII+): the 23 of the analysis and the two
  left out for imaging quality alone. In 10 of the 25 the periods in which the tether held
  the mouse are not marked. Every difference between light and dark and every contrast of
  the continuous measures was also computed on the other 15 recordings (columns
  `*_tether_known`); the contrasts of the events were not. No result changes sign. Five
  intervals include zero in one set and not in the other; they are named where they occur.
  Frames in `bad_frames` are left out (more than a tenth of the frames in six recordings,
  all with marked tether periods).

  **Method.** A light period is the stretch between two switches of the lights (60.0 s;
  754 complete periods, 23 to 60 per recording, 29 or 30 in 23 of them). A measure is
  computed in every period, and each period is compared with the mean of the two periods
  of the other light either side of it, so that the decline of activity over a recording
  cancels (`darkness_stats.flank_difference`). One light-minus-dark value per recording
  (five or more such periods), mean over recordings, 95 % interval and p from a bootstrap
  over mice and then recordings (`cell_level.cell_test`). Penk+ against Penk⁻CamKII+: one
  value per mouse, exact permutation over mice. Every continuous measure is the mean of a
  value per frame, not a median or a resultant length per minute: those are biased when a
  minute holds few frames, and the number of moving frames differs between light and dark.
  The circular variance of the head-on-body angle is therefore taken about its mean
  direction in the recording. The entropy of the choice at junctions needs more passes
  than a minute holds and is compared between all lit and all dark passes of a recording
  (the values of `behaviour.json`). For the time course, frames are binned by the time
  since the switch (10 s bins to 60 s, and 1 s bins for the first 10 s); events and junction
  passes are pooled over the light periods of all mice, with a bootstrap over mice and
  then light periods. 24 measures were looked at, 11 of them named in the plan of the
  analysis (the others split those by movement state or count events per minute of
  movement); 51 contrasts of the time course were computed for the continuous measures and
  21 for the events. p values are not corrected.

  **What differs between light and dark (light minus dark).**
  - Time still: 35.9 % with the lights on, 41.5 % off; −5.2 points (−10.4 to −0.5;
    p = 0.029; less with the lights on in 12 of 15 mice). Time travelling: 51.0 % against
    45.3 %; +5.2 points (1.4 to 9.6; p = 0.002; 11 of 15). Time moving on the spot: 13.1 %
    against 13.2 % (−0.1 points, −1.8 to 1.7).
  - Peeks: 1.96 against 1.43 per minute; +0.59 (0.31 to 0.93; p = 0.0004; 14 of 15 mice).
    Per minute of movement 2.90 against 2.39; +0.56 (0.10 to 1.08; p = 0.017; 12 of 15).
  - Distance of the head from the midline of the corridor, while moving: 0.1405 against
    0.1334 maze squares; +0.0091 (0.0014 to 0.0171; p = 0.018; 10 of 15 mice; 23
    recordings), which is 0.6 mm in a corridor 71 mm wide. While travelling alone +0.0084
    (0.0021 to 0.0151; 11 of 15 mice; 22 recordings). On the spot in a corridor square
    there are too few frames (3 recordings with a value).

  **What does not.** Head speed while moving 6.35 against 6.14 cm/s (+0.18, −0.08 to
  0.51); absolute angular head velocity while moving 74.7 against 74.4°/s (+0.4, −1.3 to
  2.4); circular variance of the head-on-body angle while moving 0.0315 against 0.0299
  (+0.0012, −0.0013 to 0.0031); each also on the spot and while travelling taken apart
  (head-on-body variance while travelling +0.0012, −0.0004 to 0.0032; in the recordings
  with the tether periods marked +0.0020, 0.0007 to 0.0034).
  Moves between squares 19.8 against 17.3 per minute (+1.8, −0.2 to 3.8; per minute of
  movement +2.2, −0.4 to 4.7); entries of dead ends 2.66 against 2.65 per minute (−0.08,
  −0.51 to 0.33); entropy of the arm taken at a junction 1.006 against 0.997 bits (+0.005,
  −0.084 to 0.081; 23 recordings; +0.053, −0.003 to 0.111 in the 15 recordings with the
  tether periods marked). No measure differs between Penk+ and Penk⁻CamKII+ mice (p from
  0.28 to 1).

  **Transient or sustained.** The three differences are a response to the lights coming
  on.
  - Time still by 10 s from the switch: 29.3, 33.0, 37.2, 37.1, 39.4, 39.0 % in the lit
    minute; 39.0, 42.4, 41.3, 41.2, 42.8, 41.9 % in the dark minute. First 10 s minus last
    30 s of the lit minute: −9.2 points (−13.2 to −5.3; p = 0.0002, the smallest value
    10,000 resamples give; 13 of 15 mice); travelling +5.5 points (1.6 to 9.3); on the spot
    +3.6 points (0.8 to 6.8). The same contrast within the dark minute: −3.0 (−7.8 to 1.7),
    +3.1 (−0.8 to 7.1) and −0.1 (−2.0 to 1.7). Last 30 s, lit minus dark minute: still
    −3.5 points (−9.0 to 1.3), travelling +4.2 (−0.4 to 9.2): a lasting difference of that
    size is neither shown nor excluded.
  - Peeks per minute by 10 s: 2.63, 1.99, 1.85, 1.71, 1.57, 1.60 in the lit minute; 1.41,
    1.27, 1.32, 1.55, 1.44, 1.42 in the dark minute. First 10 s minus last 30 s of the lit
    minute +1.00 (0.39 to 1.60), per minute of movement +1.07 (0.24 to 1.88); last 30 s,
    lit minus dark, +0.15 (−0.23 to 0.51).
  - Distance from the midline while moving: first 10 s minus last 30 s of the lit minute
    +0.0081 squares (0.0013 to 0.0150), while travelling +0.0105 (0.0046 to 0.0162; 13 of
    15 mice); last 30 s, lit minus dark, +0.0023 (−0.0077 to 0.0126).
  - At the switch to darkness nothing changes at this resolution: the first 10 s of the
    dark minute do not differ from its last 30 s in any of the 17 continuous measures or
    in the rate of moves, peeks or dead-end entries, or the entropy at junctions.
  - Second by second after the lights come on: still 28.2 % of the time in the first second
    (41.9 % in the last 10 s of darkness); on the spot 21.1 and 23.4 % in the first two
    seconds and 11.6 to 16.2 % from the fifth; travelling 53.8 to 56.9 % from the third.
    Movement in the first second is slow: head speed 5.54 cm/s (6.2 to 6.5 from the
    fourth second) and absolute angular head velocity 63.3°/s (72.5 to 76.8 from the
    second).
  - Of the 51 contrasts of the continuous measures nine have an interval that excludes
    zero: seven compare the first 10 s of the lit minute with its last 30 s, two the last
    30 s of light with those of darkness, none is at the switch to darkness. Besides those
    above: absolute angular head velocity on the spot is lower in the first 10 s of light
    than in its last 30 s (−6.3°/s, −9.9 to −2.0) and higher in the last 30 s of light than
    of darkness (+4.5°/s, 1.6 to 7.5; 12 of 15 mice), head speed on the spot likewise
    (+0.19 cm/s, 0.01 to 0.38), and absolute angular head velocity while moving is lower in
    the first 10 s of light (−2.5°/s, −4.4 to −0.3). In the 15 recordings with the tether
    periods marked the intervals of the last two and of the share on the spot include zero
    (+0.17 cm/s, −0.05 to 0.38; −2.2°/s, −4.4 to 0.2; +2.7 points, −0.2 to 6.2), and the
    distance from the midline is smaller in the first 10 s of darkness than in its last
    30 s (−0.0107 squares, −0.0249 to −0.0009; all recordings −0.0072, −0.0185 to 0.0017).
    The entropy at junctions from passes pooled over mice is 1.12 to 1.23 bits in every
    bin of both lights. A mouse has a median of 31 passes in one bin (5 to 97), too few for
    its own entropy; 74 of the 180 combinations of mouse, light and bin hold fewer than
    five peeks and 44 fewer than five dead-end entries, so the rates per bin are those of
    the pooled mice only.

  **The tracking.** The entry `hd_precision/` found no measure of tracking precision that
  differs between lights on and off. Here, in frames in which the mouse is still, head
  speed is 0.51 cm/s with the lights on and 0.48 off (+0.03, −0.004 to 0.08), absolute
  angular head velocity 13.4 and 13.0°/s (+0.4, −0.5 to 1.3), and the circular variance
  of the head-on-body angle within 1 s 0.00013 and 0.00019. These are upper limits of what
  the error of the tracking adds, since the head can move a little in a still mouse. If
  the behaviour were the same and only these floors changed, the light-minus-dark
  difference would be +0.003 cm/s for head speed (−0.0002 to 0.007; observed +0.18, −0.08
  to 0.51), +0.08°/s for angular head velocity (−0.08 to 0.26; observed +0.4, −1.3 to
  2.4) and −0.00006 for the head-on-body variance (−0.00015 to 0.00000; observed +0.0012,
  −0.0013 to 0.0031) (`darkness_stats.with_other_floor`, `with_other_jitter`: an error
  independent of the movement adds in squares). For the three measures that jitter
  inflates, what the tracking adds is 0.5 %, 2 % and 1 % of the width of the interval of
  the observed difference, and none of the three differs. The head-on-body angle is more
  than 135° from its mean direction in fewer than 1 in 10,000 moving frames in either
  light (mean over recordings; at most 5 in 10,000 in one recording), so the reversal of
  head direction that `hd_precision/` found more often in the dark does not enter it.
  Where the tracking cannot be excluded:
  - The first second after the lights come on. A shift of all keypoints together when the
    illumination changes would read as slow movement on the spot of a still mouse, and
    neither the likelihoods nor the agreement of the head estimates would show it. In that
    second `hd_precision/` found no more keypoints below the likelihood cut-off (−0.4
    points against the rest of the lit minute, −1.1 to 0.3) and no more disagreement of
    the two head-fixed estimates above 45° (−0.1 points, −0.6 to 0.7). What follows the
    first second is behaviour: travelling needs a displacement of the body of 1.5 cm
    within 2 s, rises from the third second and stays raised for 20 s.
  - The distance from the midline. 0.6 mm is smaller than the error of a head keypoint
    against the human labels (median 2.2 to 2.8 px, `hd_precision/`). The scatter of the
    tracking does not differ between the lights, but a displacement of where the network
    places the head under the two illuminations is not measured by scatter. Against it:
    the difference is present in the first 20 s of the lit minute and absent in its last
    30 s, and a bias tied to the illumination would last for the whole minute.
  - The head-on-body variance, which does not differ on average: over mice its
    light-minus-dark difference follows that of the share of frames with a head keypoint
    below the likelihood cut-off while travelling (Spearman ρ = 0.57, 15 mice, p = 0.027,
    not corrected; the largest of nine such correlations).
  The shares of time still and travelling are not a product of jitter: the floor of head
  speed is a third of the limit of 1.5 cm/s below which a frame is still and differs by
  0.03 cm/s, and the share on the spot, where jitter of a still mouse would appear, is the
  same over the minute.

  **The first minute of every recording.** All recordings begin with 60 s of darkness
  before the first switch. It is not one of the light periods above. In it the mouse is
  still for 8.5 % of the time (41.5 % in the later dark minutes; −33.1 points, −42.1 to
  −23.1; all 15 mice), travels for 79.9 % (45.3 %), moves at 8.17 cm/s while moving (6.14;
  +2.03, 1.50 to 2.60), makes 41.8 moves between squares per minute (17.3) and 8.49
  entries of dead ends (2.65); the rate of peeks is not different (1.80 against 1.43;
  +0.37, −0.52 to 1.20). The blocks "dark" of `behaviour.json` include this minute, and so
  does every comparison in which darkness is all frames with the lights off. Those blocks,
  which also hold the incomplete period at the end of the recording, have a median of 9 %
  more moves per minute than the dark periods used here; the blocks "light" agree with the
  lit periods within 1 % (compared per recording when the tables were checked).

  **Which comparisons on the page this bears on.**
  - Activity with the lights on against off over all frames: the mouse travels for 5.2
    points more of the time and is still for 5.2 points less with the lights on, so part
    of such a difference is that of movement. The page also gives the ratio within still
    and within moving frames, which removes this. Within the moving frames head speed,
    angular head velocity and head-on-body angle agree (intervals above); the frames with
    the lights on have a little more travelling and more peeks in the first 20 s.
  - Activity around the switch of the lights, and the response at the switches among the
    properties of `celltype/basic.py`: when the lights come on the mouse starts to move
    within a second and moves more for about 20 s, so a rise of activity after lights-on
    is not separated from the onset of movement. When the lights go off behaviour does not
    change, so the fall of activity at lights-off has no such counterpart.
  - Tuning with the lights on against off, and the tests of the model of each cell within
    lit and within dark frames: these use moving frames, in which the kinematics do not
    differ. The lit minutes hold about a tenth more moving frames (64.1 % against 58.5 % of
    the time), which matters for a measure that depends on the amount of data and not for
    one computed on equal numbers of events.
  - Decoding of head direction by light, if the error is taken over all frames: 5.2 points
    more of the dark frames are of a still mouse.
  - Any comparison in which darkness is all frames with the lights off: it includes the
    first minute of the recording.

  **For the page.** `darkness/page_data.py` gathers the tables into
  `results/main-findings/data/darkness.json` (keys in its docstring); every number below is
  in that file under the key given. `darkness/page_section.py` holds the section as a
  function `section(J)` of the content of that file: the text below as HTML with its
  tables, the key finding, the sentences for other sections, two items for the list of
  limits and two rows for the table of the cell types. It reads no file, and it stops the
  build when a conclusion of the text is no longer supported by the numbers (unit test on
  made-up numbers in `tests/scripts/test_main_findings_darkness_page_section.py`; called
  once on the file as written on 1 January 2027, when every guard passed). Its
  `html_table` is that of `build.py`, which needs Python 3.12. The build needs
  `darkness.json` in `FILES` of `build.py`, and the order under "Computing the results
  again" needs `darkness/measures.py` and `darkness/page_data.py` after
  `hd_precision/compute.py`; this branch changed neither.

  *Section, in the part on behaviour, after the existing section on the maze.* Heading:
  "When the lights come on the mouse moves more for about 20 s; in steady light and
  darkness it behaves alike".

  > Behaviour in the lit and the dark minutes was compared in 25 recordings of 15 mice
  > (`n_recordings`, `n_mice`; the 23 of the analysis and two left out for imaging quality
  > alone). Each minute was compared with the two minutes of the other light either side
  > of it, which removes the decline of activity over a recording. 24 measures were looked
  > at (`n_measures`), 11 of them planned (`n_primary`); p values are not corrected.
  >
  > With the lights on the mouse is still for 35.9 % of the time against 41.5 % in
  > darkness (−5.2 points, 95 % interval −10.4 to −0.5; 12 of 15 mice) and travels for
  > 51.0 % against 45.3 % (+5.2 points, 1.4 to 9.6; 11 of 15 mice). It peeks into side
  > arms 1.96 times a minute against 1.43 (+0.59, 0.31 to 0.93; 14 of 15 mice), and as much
  > more per minute of movement (+0.56, 0.10 to 1.08). In corridors its head is 0.6 mm
  > further from the midline (0.1 to 1.2 mm; 10 of 15 mice).
  > [`measures.frac_still`, `.frac_travel`, `.peeks_per_min`, `.peeks_per_moving_min`,
  > `.midline_moving`: `light_mean`, `dark_mean`, `est`, `lo`, `hi`, `mice_above`,
  > `mice_below`; millimetres are squares times `mm_per_square`]
  >
  > All three are a response to the lights coming on. In the first 10 s of light the mouse
  > is still for 29.3 % of the time and in the last 10 s for 39.0 %, against 39.0 to 42.8 %
  > throughout the dark minute; the first 10 s of light differ from its last 30 s by −9.2
  > points (−13.2 to −5.3; 13 of 15 mice). Peeks are at 2.63 a minute in the first 10 s of
  > light and at 1.57 to 1.99 afterwards, against 1.27 to 1.55 in darkness. In the last
  > 30 s the lit and the dark minute differ by −3.5 points of time still (−9.0 to 1.3) and
  > by +0.15 peeks a minute (−0.23 to 0.51): a lasting difference is neither shown nor
  > excluded. When the lights go off, no measure changes.
  > [`timecourse.frac_still.s10.light[0].est`, `.light[5].est`, `.dark[*].est`;
  > `contrasts.frac_still.early_on`, `.late`; `events.peeks.per_min.light[*].est`,
  > `.dark[*].est`, `.late`; lights off: `contrasts.*.early_off` and
  > `events.*.*.early_off`]
  >
  > The mouse reacts within a second. In the first second after the lights come on it is
  > still for 28.2 % of the time, against 41.9 % in the last 10 s of darkness; it moves on
  > the spot for 21.1 and 23.4 % of the first two seconds, slowly (head speed 5.54 cm/s,
  > absolute angular head velocity 63.3°/s in the first second, against 6.2 to 6.5 cm/s and
  > 72.5 to 76.8°/s later), and from the third second it travels.
  > [`timecourse.frac_still.s1.light[0].est`, `timecourse.frac_still.s10.dark[5].est`,
  > `timecourse.frac_spot.s1.light[0..1].est`, `timecourse.speed_moving.s1.light[*].est`,
  > `timecourse.ahv_moving.s1.light[*].est`]
  >
  > Nothing else differs. While the mouse moves, head speed is 6.35 against 6.14 cm/s
  > (+0.18, −0.08 to 0.51), absolute angular head velocity 74.7 against 74.4°/s (+0.4, −1.3
  > to 2.4) and the circular variance of the angle of the head on the body 0.0315 against
  > 0.0299 (+0.0012, −0.0013 to 0.0031). Moves between squares (+1.8 per minute, −0.2 to
  > 3.8), entries of dead ends (−0.08 per minute, −0.51 to 0.33) and the entropy of the arm
  > taken at a junction (+0.005 bits, −0.084 to 0.081) do not differ either. No measure
  > differs between Penk+ and Penk⁻CamKII+ mice.
  > [`measures.speed_moving`, `.ahv_moving`, `.headbody_moving`, `.moves_per_min`,
  > `.dead_end_per_min`, `.choice_entropy`; `measures.*.celltype_p`]
  >
  > The tracking does not produce these results. Its precision does not differ between
  > lights on and off (section on the precision of head direction). In frames in which the
  > mouse is still, head speed reads 0.51 cm/s with the lights on and 0.48 off and angular
  > head velocity 13.4 and 13.0°/s; a difference of these floors alone would change head
  > speed while moving by 0.003 cm/s and angular head velocity by 0.08°/s. Two things
  > cannot be excluded: that part of the movement on the spot in the first second after
  > lights-on is a shift of the tracked points with the illumination, and that the 0.6 mm
  > of distance from the midline, which is less than the error of a head keypoint, is one
  > too, although it is gone in the second half of the lit minute.
  > [`tracking.speed_moving.floor_light`, `.floor_dark`, `.diff_from_tracking.est`;
  > `tracking.ahv_moving.*`]
  >
  > Every recording begins with a minute of darkness before the first switch, in which the
  > mouse is still for 8.5 % of the time (41.5 % in later dark minutes) and makes 41.8
  > moves between squares a minute (17.3). It is not part of this comparison. The
  > comparisons of activity between light and dark on this page count it as dark.
  > [`first_minute.frac_still.first_mean`, `.dark_mean`; `first_minute.moves_per_min.*`]
  >
  > What this means for the rest of the page. A difference in activity between light and
  > dark over all frames includes that of 5 points more movement; the comparisons within
  > still and within moving frames do not. A rise of activity when the lights come on
  > coincides with the onset of movement; the fall when they go off has no behavioural
  > counterpart. Tuning and the model are compared between light and dark on moving
  > frames, in which speed, turning and the angle of the head on the body do not differ.

  *Charts and tables.*
  1. Table of all 24 measures (`measures`): rows = measures, the 11 planned ones first;
     columns = mean with the lights on, mean off, difference with 95 % interval, p, mice
     higher with the lights on / off, recordings, and the difference in the recordings
     with the tether periods marked (`est_tether_known`, `lo_tether_known`,
     `hi_tether_known`).
  2. Light against dark per mouse for time still, time travelling, peeks per minute and
     distance from the midline (`measures[name].mice`): x = lights off, lights on; y = the
     measure; one line per mouse, coloured by cell type.
  3. Time course over the light cycle, state shares (`timecourse.frac_still`,
     `.frac_spot`, `.frac_travel`, key `s10`): x = time from lights-off, 0 to 120 s in 10 s
     bins (dark 0 to 60 s, light 60 to 120 s); y = share of the time; mean over recordings
     with the 95 % interval as a band; the lights as a bar on top.
  4. The same axes for peeks per minute (`events.peeks.per_min`, pooled over mice with
     interval) and for the distance from the midline (`timecourse.midline_moving.s10`).
  5. First 10 s after each switch in 1 s bins (`timecourse[name].s1` for `frac_still`,
     `frac_spot`, `frac_travel`, `speed_moving`, `ahv_moving`): x = seconds from the switch,
     0 to 10; y = the measure; one curve after lights-on and one after lights-off, with the
     interval.
  6. Table of the tracking check (`tracking`): rows = head speed, angular head velocity,
     head-on-body variance while moving; columns = observed difference, floor with the
     lights on and off, the difference the floors alone give, each with interval.
  7. Table of the first minute (`first_minute`): rows = the eight measures; columns = first
     minute, later dark minutes, lit minutes, difference with interval.

  *Opening summary and table of the cell types.* One key finding for the opening summary:
  "Behaviour differs between light and darkness for about 20 s after the lights come on
  (less time still, more travelling and peeks); speed, turning and the choice of route do
  not differ", marked as a first look. The existing key
  finding "In the dark, mice peek less into side arms but keep moving" and the heading of
  the behaviour section ("... peek less in the dark") should be reworded: the difference in
  peeks is confined to the first 20 s after lights-on, and the mouse is still for 5 points
  more of the time in the dark. The light-against-dark rows of the existing behaviour
  section count the first minute of the recording as dark. For the table of the two cell
  types there are two rows, time still and peeks per minute, lights on minus off, one value
  per mouse (−5.7 against −4.8 points, p = 0.95; +0.65 against +0.74 per minute, p = 0.66):
  they are measures of the mice, not of cells, and show that the two groups respond to the
  lights alike, so that behaviour does not explain a difference between the groups in the
  effect of light on activity.

Keshavarzi et al. 2022. "Multisensory coding of angular head velocity in the retrosplenial
cortex." Neuron 110(3):532-543.e9. doi:10.1016/j.neuron.2021.10.031

Hardcastle et al. 2017. "A Multiplexed, Heterogeneous, and Adaptive Code for Navigation in
Medial Entorhinal Cortex." Neuron 94(2):375-387.e7. doi:10.1016/j.neuron.2017.03.025

## Record of the results

| Date | What was computed | Code | Checks |
| --- | --- | --- | --- |
| 2026-12-28 | all sections of the page from the re-run of stages 3 to 6 | `scripts/main_findings/` at that date | listed in the pull requests of that date |
| 2026-12-30 | tests over cells (hierarchical bootstrap) | pull requests 112 and 113 | junction outputs reproduced exactly |
| 2026-12-31 | four signals, control group, first looks; tuning to turning speed; cell types on every analysis; model of each cell with its section on the page | pull requests 114 to 117, 121, 122 | unit tests of the helper modules; the page opened in a browser after each build |
| 2026-12-31 | model of each cell again with the test over blocks of held-out time: `encoding/cells.py 8` (about 6 min), `cells_summary.py`, `shared.py 8` (about 3 min), `shared_summary.py`, `page_data.py`, `celltype/compare.py`, `build.py --from-results`, all run on the Mac | branch `fix/model-chance-test` | 0.5 to 5.8 % of the cells of another mouse pass; 26 unit tests of `encoding_stats.py`; page opened in a browser, no script errors |
| 2026-12-31 | properties of the cell bodies that need no behaviour (`celltype/basic.py`), peeks in the model (`encoding/peeks.py 8`), then `celltype/compare.py` and `build.py --from-results`, all run on the Mac | branch `feat/celltype-basic` | 8 unit tests of `celltype_stats.py`; the seven earlier rows of the calcium signal reproduced exactly from the new table; page opened in a browser, no script errors |
| 2026-12-31 | cell types compared without fibre type and with the cell-level test checked by shuffling the cell types over mice: `celltype/compare.py` (about 75 s), `tuning/groups.py`, `robust/summarise.py` (2 min), `encoding/cells_summary.py`, `shared_summary.py`, `page_data.py`, `turning/summarise.py`, `build.py --from-results`, all run on the Mac | branch `feat/celltype-basic` | 6 new unit tests of `cell_level.group_shuffle_check`; the page opened in a browser, no script errors, 189 rows in the table of every comparison; no mention of a comparison within fibre type left on the page except the note that it was used before |
| 2027-01-01 | behaviour with the lights on and off (`darkness/measures.py`, 2 to 3 min), run on the Mac on 25 recordings: `PYTHONPATH=src results/venv-qc/bin/python scripts/main_findings/darkness/measures.py`, then `darkness/page_data.py` in the same way | branch `feat/behaviour-darkness`, commits `58183d0` (`measures.py`) and `63b7387` (`page_data.py`) | 12 unit tests of `darkness_stats.py`; lit values of state shares and event rates equal those of `behaviour.json` (shares within 0.02, rates within 1 % in the median recording), dark values differ because `behaviour.json` counts the first minute and the incomplete last period as dark; switch times equal the dark stretches of `behaviour.json` within one imaging frame (0.10 s); a second run reproduced the summary exactly; `page_section.section` called on `data/darkness.json`: every guard passes and the numbers of its text equal those of this entry; 22 unit tests in all |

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
