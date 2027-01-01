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

- `sampling/` (1 January 2027): which combinations of heading, place, speed and angular head
  velocity each recording samples, how strongly these variables depend on one another, and how
  far heading is fixed by place. Behaviour only, at the imaging frames, in the 23 recordings
  (15 mice: 11 Penk+, 4 Penk⁻CamKII+). `sampling/measures.py` writes
  `results/main-findings/sampling/`; helpers in `sampling_stats.py`, with unit tests.
  - Frames: not bad, head in a maze square, heading, speed, angular head velocity and movement
    state known (median 30 min per recording, range 16 to 61). Everything is given for all such
    frames, for the moving frames (on the spot or travelling; median 17 min, 9 to 30) and for
    lights on and off, the larger of the two thinned at random to the size of the other. In 9
    of the 23 recordings the periods in which the mouse was held by the tether are not marked,
    so such periods are in the frames of those recordings (`tether_marked` in the tables).
  - Method. Heading in 36 bins of 10° in the frame of the maze. Place as the maze square (23),
    as a quarter of a square (92) and as the wall configuration of the square, that is which of
    its sides are open (9 kinds among the 23 squares), so that what this last variable says
    about heading follows from the layout of the corridors alone. H(heading | place) /
    H(heading) is a plug-in estimate from frame counts, which is biased towards dependence
    (Panzeri et al. 2007). It is therefore given beside the same ratio for 500 circular shifts
    of place against heading among the frames used, joined end to end: shifts of at least 60 s,
    without those that pair half of the frames or more with a frame within 10 s of a multiple
    of 120 s away, which keep the phase of the lights. The ratio of the shifts minus the
    observed ratio is the share of the entropy of heading that place accounts for. This
    difference can remove more than the bias (it does where the wall configuration comes out
    above the square, below), so it is the low estimate and the plug-in value the high one.
    Mutual information between each pair of
    heading, square, speed, angular head velocity and movement state is corrected in the same
    way. Speed has 5 bins with edges at 2.47, 4.29, 6.64 and 10.28 cm/s, angular head velocity
    7 bins with edges at ±11, ±39 and ±91 deg/s, the same in every recording: quantiles of the
    moving frames of all recordings pooled. A pass is one stay of the head in a square; a
    return within 1 s of leaving it continues the pass, so that a head held at a doorway is
    one stay. Passes are counted per square and heading quadrant in two ways: in the quadrant
    of the mean heading of the pass, and in every quadrant in which the pass has a frame.
  - Found, moving frames, median over the 23 recordings with the range. Heading as such is
    sampled almost evenly: its entropy is 5.14 bits (5.09 to 5.16) of the 5.17 possible. The
    maze square accounts for 9.0 % of that entropy (5.8 to 11.6 %; 0.46 bits; plug-in 13.4 %,
    shifts 3.8 %) and a quarter of a square for 16.1 % (11.1 to 19.2 %; 0.82 bits; plug-in
    26.8 %, shifts 11.0 %). H(heading | place) / H(heading) without the bias is therefore
    0.91 for the square and 0.84 for the quarter: at a resolution of 10° heading is far from
    fixed by place. Over all frames the values are 9.9 % and 17.6 %.
  - The dependence that is there is that of the corridor layout. The wall configuration alone
    accounts for 8.4 % of the entropy of heading (5.7 to 12.1 %), which is 93 % of what the
    square accounts for (79 to 106 %; above 100 % in 2 recordings because the correction
    removes more for 23 squares than for 9 configurations). It is strongest in the 9 dead-end
    squares: 72 % of the time there (61 to 86 %) falls in one heading quadrant, the one that
    points into the dead end (in 203 of 207 dead-end squares over the recordings), and 1.0 %
    (0 to 6.5 %) in the quadrant that points at the open side, because the head leaves the
    square when the mouse turns round. In the 7 corridor squares 81 % of the time (70 to 87 %)
    falls in two quadrants and in the 7 T-junctions 70 % (63 to 74 %), where 50 % is expected
    for a heading that does not depend on the square.
  - The other pairs, moving frames, mutual information without the bias: speed and angular head
    velocity 0.08 bits (0.04 to 0.12), speed and movement state 0.06, square and movement state
    0.03, square and speed 0.02, heading and speed 0.02 (0.00 to 0.04), square and angular head
    velocity 0.007, heading and movement state 0.006, heading and angular head velocity 0.002,
    angular head velocity and movement state 0.000. Over all frames the movement state carries
    most of the dependence: speed and state 0.50 bits (0.20 to 0.62), speed and angular head
    velocity 0.25, angular head velocity and state 0.23, square and state 0.12 (0.02 to 0.29),
    heading and state 0.06 (0.02 to 0.21).
  - Passes, moving frames: in 7 of the 23 squares (2 to 13) three or more heading quadrants
    have five or more passes each when a pass counts in the quadrant of its mean heading, in
    16 (6 to 23) when it counts in every quadrant in which it has a frame, and in 10 (5 to 21)
    three quadrants have 5 s or more each (for reference: 5 s can be one pass).
  - Lights on against off, equal numbers of frames, moving frames: the square accounts for
    7.5 % of the entropy of heading with the lights on and 9.0 % with them off (means over
    recordings), a difference of -1.5 percentage points (95 % interval -2.6 to -0.5, p = 0.002, hierarchical bootstrap
    over mice and then recordings, `cell_level.mean_difference_test`; larger in the dark in 12
    of 15 mice). For a quarter of a square the difference is -1.3 points (-2.5 to -0.3,
    p = 0.009; 10 of 15 mice), over all frames -1.0 points for the square (-2.0 to 0.1,
    p = 0.064). The number of squares with three sampled quadrants does not differ (3.8
    against 3.2 in half of the frames each; difference 0.6, -0.3 to 1.6, p = 0.19). One
    recording (`20211102_15_11_34_1115465`) has 1,449 moving frames per light condition and
    214 and 278 shifts in place of 500.
  - Cell types and tether, no test (these are properties of the behaviour; values per mouse in
    `mice.csv`): share of the entropy of heading for the square, moving frames, median over
    mice 9.1 % in the 11 Penk+ mice (6.9 to 11.6 %) and 9.0 % in the 4 Penk⁻CamKII+ mice (8.6
    to 10.0 %). Median 9.1 % in the 14 recordings with the tether periods marked and 8.8 % in
    the 9 without.
  - Statement per recording (`statement.csv`): can tuning to heading independent of place be
    estimated? Criterion, fixed before the measures were computed; among the moving frames
    both must hold: (a) in at least 4 squares three or more heading quadrants have five or
    more passes each, a pass counted in the quadrant of its mean heading; (b) a quarter of a
    square leaves at least half of the entropy of heading. The thresholds 4 and one half are
    conventions. (b) holds in all 23 recordings (0.81 to 0.89), so (a) decides: the criterion
    is met in 20 of 23 recordings and in at least one recording of 14 of the 15 mice. Not met:
    `20210924_16_09_21_1114356` (3 squares), `20211102_15_11_34_1115465` (3) and
    `20220608_16_22_06_1116994` (2; the only recording of that mouse), three of the five
    recordings with the least time moving (8.7 to 11.3 min). With a pass counted in every
    quadrant in which it has a frame, (a) holds in all 23.
  - Limit of the statement. Both conditions are necessary conditions on the behaviour. They do
    not show that the nested comparison of the encoding model or the tuning-curve test of
    stage 6 credits a cell tuned to heading with heading and a cell tuned to place with place.
    That takes activity with known tuning, simulated on the behaviour of each recording and
    passed through both analyses. This step of the plan was not done: `CLAUDE.md` forbids
    simulated data outside unit tests, and whether the rule is set aside for it was not
    decided. So it is not established in which recordings the two analyses separate heading
    from place. Two consequences for tuning to head direction follow from the sampling and
    were not measured on activity. In the dead-end squares the heading towards the open side
    is hardly sampled, so a cell with a place field in a dead end and a cell tuned to the
    heading into it can be told apart only by the corridor squares and T-junctions in which
    the same heading occurs. And a tuning curve over head direction that is computed without
    place takes up a difference in activity between the dead ends and the rest of the maze.
  - For the page. The results are to go onto the page (decision of 1 January 2027); the
    section is added to `build.py` in one step with those of the other analyses of that day.
    `sampling/page_data.py` gathers every number below, the statement per recording and the
    values per recording for the charts into `results/main-findings/data/sampling.json`, from
    the tables of `measures.py` alone; the part after this list gives the text, the charts and
    the place of each number in that file.

Panzeri et al. 2007. "Correcting for the sampling bias problem in spike train information
measures." J Neurophysiol 98(3):1064-1072. doi:10.1152/jn.00559.2007

Keshavarzi et al. 2022. "Multisensory coding of angular head velocity in the retrosplenial
cortex." Neuron 110(3):532-543.e9. doi:10.1016/j.neuron.2021.10.031

Hardcastle et al. 2017. "A Multiplexed, Heterogeneous, and Adaptive Code for Navigation in
Medial Entorhinal Cortex." Neuron 94(2):375-387.e7. doi:10.1016/j.neuron.2017.03.025

### For the page: joint sampling of heading and place (`sampling/`)

`sampling/page_section.py` holds the section as a function, `section(J)`, with `J` the content
of `data/sampling.json`. It returns the HTML of the section (text and tables, no charts), the
key finding for the table at the top of the page, one sentence each for the sections on tuning
and on decoding, and two entries for the list of limits; it stops the build when a conclusion
of the text is no longer supported by the numbers. It is wired into `build.py` on the branch
that assembles the page, not here. Where its wording differs from the text below, the
function is what goes onto the page; the charts below are the specification for a later step.

Numbers are written as they stand in `data/sampling.json` of 1 January 2027; on the page each
is to be taken from that file, at the key given in brackets (`M` stands for `conditions.moving`, `A` for
`conditions.all`; a key that ends in a measure has `median`, `min`, `max` and `n`).

**Heading of the section.** The maze square accounts for 9 % of the entropy of heading and a
quarter of a square for 16 %, through the layout of the corridors.

**Text.**

Tuning to head direction and tuning to place can be told apart only as far as the mouse takes
different headings in one place and the same heading in different places. This was measured on
the behaviour alone, at the imaging frames, in 23 recordings of 15 mice (11 Penk+, 4
Penk⁻CamKII+) [`n_recordings`, `n_mice`, `n_mice_by_celltype`], in the frames in which the mouse
moves (median 17 min per recording, 9 to 30 [`M.minutes`]). Heading was taken in 36 bins of 10°
and place as the maze square (23) or a quarter of a square (92). The measure is the share of
the entropy of heading that place accounts for, 1 - H(heading | place) / H(heading). Estimated
from frame counts it is biased towards dependence, so every value is given after the same
share for place shifted in time against heading has been taken off (500 circular shifts of at
least 60 s [`settings.n_shifts`, `settings.min_shift_s`]).

Heading as such is sampled almost evenly: its entropy is 5.14 bits of 5.17 possible (5.09 to
5.16 over recordings [`M.heading_entropy`]). The maze square accounts for 9.0 % of it (5.8 to
11.6 % [`M.place.square.share`]; 13.4 % before the correction and 3.8 % for the shifts
[`M.place.square.plugin`, `.shifts`]) and a quarter of a square for 16.1 % (11.1 to 19.2 %
[`M.place.quarter.share`]; 26.8 % and 11.0 %). Nearly all of this follows from the walls of
the square: which of its sides are open (9 configurations among the 23 squares) accounts for
8.4 % [`M.place.walls.share`], which is 93 % of the value for the square (79 to 106 %
[`M.walls_of_square`]). It is strongest in the 9 dead-end squares, where 72 % of the time (61
to 86 % [`M.dead_end.into`]) is spent with the head within 45° of the direction into the dead
end and 1.0 % (0 to 6.5 % [`M.dead_end.towards`]) within 45° of the direction out of it: the
head has left the square by the time the mouse has turned round. In the corridor squares 81 %
of the time (70 to 87 % [`M.quadrants.corridor.two`]) falls in two of the four heading
quadrants and in the T-junctions 70 % (63 to 74 % [`M.quadrants.t_junction.two`]); 50 % is
expected for a heading that does not depend on the square.

With the lights off the square accounts for more of the entropy of heading than with them on:
9.0 against 7.5 % in equal numbers of frames, a difference of 1.5 percentage points (95 %
interval 0.5 to 2.6, p = 0.002, hierarchical bootstrap over mice and then recordings; larger
in the dark in 12 of 15 mice [`light_dark`, the row with `measure` = `share_square` and
`frames` = `moving`; `est` there is light minus dark]). The value does not differ visibly
between the cell types: 9.1 % in the Penk+ mice and 9.0 % in the Penk⁻CamKII+ mice
[`celltype.penk.share_square`, `celltype.nonpenk.share_square`]; it is a property of the
behaviour and was not tested.

No other pair of the behavioural variables shares more than 0.1 bit while the mouse moves:
speed and angular head velocity 0.08 bits, heading and speed 0.02, heading and angular head
velocity 0.002 [`M.mi.<pair>.corrected`, pairs `speed-ahv`, `heading-speed`, `heading-ahv`].
Over all frames the movement state carries most of the dependence (speed and state 0.50 bits,
square and state 0.12, heading and state 0.06 [`A.mi.<pair>.corrected`]).

Whether a recording samples enough for tuning to heading independent of place to be estimated
was judged by two conditions fixed beforehand, in the moving frames [`criterion`]: at least 4
squares in which three or more heading quadrants have five or more passes each (a pass is one
stay of the head in a square, counted in the quadrant of its mean heading), and at least half
of the entropy of heading left by a quarter of a square. The second holds in all 23 recordings
(0.81 to 0.89 [`statement.met_b`, `statement.entropy_left_quarter`]). The first holds in 20
[`statement.met_a`, `statement.met`]; the other three are among the five recordings with the
least time moving, and one of them is the only recording of its mouse
[`statement.recordings`, `statement.mice_with_a_recording_that_meets_it`]. A recording has a
median of 7 such squares of 23 (2 to 13 [`M.counts.squares_passes`]). Both are necessary
conditions on the behaviour. Whether the model of each cell and the binned tests credit a
cell with the variable it is tuned to was not tested: that takes activity of known tuning,
simulated on the behaviour of each recording [`simulation`].

What this means for the results on the page. The binned test of tuning to head direction takes
no account of place, and the binned test of place none of heading. With heading restricted at
a given place, and to one quadrant in the dead ends, a cell whose activity differs between
places has a tuning curve over head direction that is not flat, and a cell tuned to heading
has a map that is not flat. The cell bodies that pass one binned test therefore include cells
tuned to the other variable, and the binned tests do not say to which of the two a cell is
tuned. The model of each cell holds place, place by heading and the walls while it tests
heading, and is built to separate them; how well it does so in each recording was not tested.
The page already gives the share of the cells of the binned head-direction test that keep
heading in the model (`data/encoding.json`, `binned.hd`). For a decoder of heading
from the activity, the reference is what place alone gives: the maze square carries 0.46 bits
about heading and a quarter of a square 0.82 bits, of 5.14 [`M.place.square.bits`,
`M.place.quarter.bits`], and in the dead ends the square gives the heading to within a
quadrant for 72 % of the time. The decoding results are not in the branch of this analysis;
this sentence is for their section.

**Charts and tables.**

1. Heading by maze square, one recording. The maze drawn as its 23 squares (7 by 5 grid); in
   each square a polar histogram of heading in 36 bins of 10° (angle: heading in the frame of
   the maze; radius: share of the moving time in that square). Two panels: the recording with
   the most and the one with the fewest squares that meet the first condition
   [`examples.most`, `examples.fewest`; per square `heading`, `seconds`, `type`, `open_sides`].
2. Share of the entropy of heading that place accounts for. x: place variable (maze square,
   quarter of a square, wall configuration); y: share in per cent; one point per recording,
   colour by cell type, the median marked. For each recording the value before the correction
   and the value of the shifts with their 2.5th to 97.5th percentile can be shown on hover
   [`recordings[].conditions.moving`: `share_<place>`, `plugin_<place>`, `shifts_<place>`,
   `ratio_<place>_null_lo`, `ratio_<place>_null_hi`].
3. Time in the most occupied heading quadrants, by kind of square. x: dead ends, corridor
   squares, T-junctions, each with the share of the time in the one and in the two most
   occupied quadrants; y: share of the time in per cent, one point per recording; reference
   lines at 25 and 50 % [`recordings[].conditions.moving.quadrants1_<kind>`, `quadrants2_<kind>`].
4. Mutual information between the behavioural variables. A 5 by 5 matrix (heading, maze square,
   speed, angular head velocity, movement state); each cell the median over recordings of the
   mutual information after the correction, in bits; one matrix for the moving frames and one
   for all frames [`conditions.<condition>.mi.<pair>.corrected`].
5. Lights on against off. x: lights on, lights off; y: share of the entropy of heading that the
   maze square accounts for, moving frames, equal numbers of frames; one line per recording,
   colour by mouse; the mean difference with its interval in the caption
   [`recordings[].conditions.moving_light.share_square`, `.moving_dark.share_square`,
   `light_dark`].
6. Squares with three sampled heading quadrants. x: minutes moving; y: number of squares (0 to
   23) in which three or more quadrants have five or more passes; one point per recording,
   colour by cell type; a line at 4, the first condition
   [`statement.recordings[]`: `minutes`, `squares_passes`, `celltype`].
7. Table of the statement per recording: recording, mouse, cell type, tether periods marked or
   not, minutes moving, squares with three sampled quadrants (by the mean heading of a pass and
   by every quadrant in which a pass has a frame), share of the entropy of heading left by a
   quarter of a square, both conditions met or not [`statement.recordings[]`].

**Opening summary of the page.** One key finding, as a limit on the tuning results and not as
a difference between the cell types: head direction and place are only partly separable in
this maze, because the square accounts for 9 % and a quarter of a square for 16 % of the
entropy of heading and in the dead ends the heading out of the dead end is hardly sampled
(1 % of the time there). How firm: measured on
the behaviour of all 23 recordings; its effect on the tuning tests was not measured on
activity. None of the measures belongs in the table of differences between the cell types.

## Record of the results

| Date | What was computed | Code | Checks |
| --- | --- | --- | --- |
| 2026-12-28 | all sections of the page from the re-run of stages 3 to 6 | `scripts/main_findings/` at that date | listed in the pull requests of that date |
| 2026-12-30 | tests over cells (hierarchical bootstrap) | pull requests 112 and 113 | junction outputs reproduced exactly |
| 2026-12-31 | four signals, control group, first looks; tuning to turning speed; cell types on every analysis; model of each cell with its section on the page | pull requests 114 to 117, 121, 122 | unit tests of the helper modules; the page opened in a browser after each build |
| 2026-12-31 | model of each cell again with the test over blocks of held-out time: `encoding/cells.py 8` (about 6 min), `cells_summary.py`, `shared.py 8` (about 3 min), `shared_summary.py`, `page_data.py`, `celltype/compare.py`, `build.py --from-results`, all run on the Mac | branch `fix/model-chance-test` | 0.5 to 5.8 % of the cells of another mouse pass; 26 unit tests of `encoding_stats.py`; page opened in a browser, no script errors |
| 2026-12-31 | properties of the cell bodies that need no behaviour (`celltype/basic.py`), peeks in the model (`encoding/peeks.py 8`), then `celltype/compare.py` and `build.py --from-results`, all run on the Mac | branch `feat/celltype-basic` | 8 unit tests of `celltype_stats.py`; the seven earlier rows of the calcium signal reproduced exactly from the new table; page opened in a browser, no script errors |
| 2026-12-31 | cell types compared without fibre type and with the cell-level test checked by shuffling the cell types over mice: `celltype/compare.py` (about 75 s), `tuning/groups.py`, `robust/summarise.py` (2 min), `encoding/cells_summary.py`, `shared_summary.py`, `page_data.py`, `turning/summarise.py`, `build.py --from-results`, all run on the Mac | branch `feat/celltype-basic` | 6 new unit tests of `cell_level.group_shuffle_check`; the page opened in a browser, no script errors, 189 rows in the table of every comparison; no mention of a comparison within fibre type left on the page except the note that it was used before |
| 2027-01-01 | joint sampling of heading, place, speed and angular head velocity in the 23 recordings (behaviour only; not on the page): `PYTHONPATH=src results/venv-qc/bin/python scripts/main_findings/sampling/measures.py`, run on the Mac (73 s), writes `results/main-findings/sampling/` | branch `feat/behaviour-sampling`, commit `81b8808` | 11 unit tests of `sampling_stats.py`; run twice (commits `1ebaa5a` and `81b8808`, the second with the statement per recording and the time per heading quadrant added): every value the two runs share is identical; frames of the per-square table of one recording add up to the frames of its summary row; corrected mutual information of heading and square agrees with the share of the entropy of heading times that entropy to 0.007 bits (the two use shifts in opposite directions); heading in the corridor squares of one recording has its two modes on the axis of the corridor. The step with simulated activity of known tuning was not run |
| 2027-01-01 | numbers of the behaviour sampling for the page: `PYTHONPATH=src results/venv-qc/bin/python scripts/main_findings/sampling/page_data.py`, run on the Mac (3 s), reads the tables of `measures.py` and writes `results/main-findings/data/sampling.json` (258 kB). The section is not on the page yet | branch `feat/behaviour-sampling`, commit `3481250` | `sampling.json` is the only new file in `data/`; every number of the part "For the page" read back from the file at the key given there and found the same; run twice, the second time with five decimals in place of four, so that a share in per cent with one decimal rounds as the full value |
| 2027-01-01 | section of the page on the behaviour sampling as a function (`sampling/page_section.py`, `section(J)`); `sampling/page_data.py` run once more on the Mac (3 s) after the layout of the maze (heading bins, squares, wall configurations, squares per kind) was added to `data/sampling.json` | branch `feat/behaviour-sampling`, commit `f43a8b6` | 6 unit tests of `page_section.py` on a made-up dict (numbers and signs of the text, and five cases in which the build must stop); `sampling.json` compared with the file before: one new key, `layout`, every other value identical. `section()` was not called on the real file in this branch: that happens in the build of the page |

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
