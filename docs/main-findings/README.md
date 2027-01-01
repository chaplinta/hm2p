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

- `timescales/` (1 January 2027): over what
  time the spike rate of single cell bodies stays autocorrelated, with the behaviour of the same
  recording as reference, and how much of that the behaviour accounts for. 393 counted cell
  bodies, 15 mice (11 Penk+, 4 Penk⁻CamKII+), 23 recordings. Run in this order:
  `timescales/autocorrelation.py` (8 s), `timescales/residual.py` (3 s; needs the files
  `population/residuals-<exp_id>.npz` of the branch `feat/population-structure`),
  `timescales/population.py` (4 s; needs its `population/components-<exp_id>.npz` too),
  `timescales/summarise.py` (about 1 min),
  `timescales/page_data.py`; outputs in `results/main-findings/timescales/` and
  `results/main-findings/data/timescales.json`. Helpers in `timescales_stats.py`, with unit tests.
  - **Method.** Spike rate of CASCADE per frame, bad frames and frames without an estimate left
    out. The mean response over the 120 s light cycle is subtracted (1 s of phase per bin). The
    autocorrelation is computed from pairs of frames within one unbroken stretch of good frames,
    at lags up to 60 s, and read at lags common to all recordings. An exponential with an offset
    is fitted from 1.5 s, to 20 s and to 60 s (Murray et al. 2014). Behaviour: the same for the
    speed of the head and for angular head velocity, signed and unsigned; heading as the mean
    cosine of its change over the lag; the length of every complete stay in a movement state.
    Lights on against off and still against moving use stretches cut to the same lengths.
  - **What the fit can recover** (simulated activity of known time constant in the unit tests,
    fixed before the recordings were analysed). The CASCADE model smooths with a symmetric
    Gaussian of standard deviation 0.2 s (its configuration file and README; no figure is given
    for a further error of the network in time). Shortest time constant 1 s. Longest 30 s with
    lags to 60 s, 10 s with lags to 20 s (stretches of one light condition). One cell needs
    about 400 events; the cell bodies have a median of 48 calcium events in good frames and at
    most 334, so **no time constant is given per cell**: the fit is made on the autocorrelation
    averaged over cells, each with the same weight, and its interval comes from the bootstrap
    over mice and then cells with the fit repeated. The data agree: the time constant fitted to
    one cell in the first half of its recording does not predict that of the second half
    (Spearman 0.09, 243 cells, p = 0.15).
  - **Cell bodies.** The mean autocorrelation is 0.104 [0.088, 0.117] at 1.5 s, 0.043
    [0.031, 0.053] at 3 s, 0.027 [0.017, 0.036] at 5 s, 0.013 [0.006, 0.020] at 10 s and 0.007
    [0.004, 0.011] at 60 s. The fitted time constant is 1.7 s [1.3, 2.1] with lags to 20 s
    (R² 0.98) and 2.2 s [1.5, 3.1] with lags to 60 s (R² 0.95). It is not one time constant: it
    grows with the first lag of the fit (1.4, 1.7, 2.1 and 2.9 s for fits from 1.0, 1.5, 2.0 and
    3.0 s, lags to 20 s), which it does not in the simulation. The onsets of the calcium events,
    which carry no smoothing and nothing of the course of one event, give 3.1 s [1.9, 4.7]
    (lags to 20 s; 3.5 s [2.1, 5.6] to 60 s), and this does not grow with the first lag (3.4,
    3.1, 2.9, 2.4 s). So the events of a cell body are grouped in time over about 3 s; the
    faster part of the autocorrelation of the rate, between 1 and 3 s, cannot be told apart from
    the course of a single event as the spike inference renders it. About 1 % of the variance
    is in fluctuations slower than a minute. Mice with 1,000 events or more (9): 1.5 to 4.6 s.
    The mouse with GCaMP8f (1115816) has 4 counted cell bodies and 144 events, too few for an
    estimate of its own; without it the result is the same (2.2 s [1.5, 3.2]).
  - **Behaviour** (median over the 23 recordings). Speed is not an exponential: its
    autocorrelation falls to 0.45 within 0.5 s and then stays high, 0.27 [0.20, 0.46] at 1.5 s,
    0.20 [0.15, 0.29] at 10 s and 0.12 [0.08, 0.16] at 60 s; the fit from 1.5 s gives 20 s
    [13, 33] but ranges from 4 to 216 s between recordings. Unsigned angular head velocity has
    the same form at a lower level (0.06 at 1.5 s, 0.03 at 60 s). Signed angular head velocity
    is uncorrelated from 1 s on. Heading: the mean cosine of its change is 0.62 [0.54, 0.78]
    at 1.5 s, 0.23 [0.09, 0.50] at 5 s and 0.12 at 10 s; time constant 2.3 s [1.7, 3.7] with
    lags to 20 s (R² 0.98). Median stay: still 1.3 s [1.2, 2.0], on the spot 1.0 s [1.0, 1.1],
    travelling 3.0 s [2.6, 3.5]; 8 % of the stays in still and 10 % of those in travelling last
    longer than 10 s.
  - **Cell bodies against behaviour.** From 1.5 s to 10 s the autocorrelation of the cell bodies
    falls to 12.5 % of its value, that of heading to 20 %, that of speed to 72 %. Per recording
    with 1,000 events or more, the time constant of the cell bodies is 0.23 [0.09, 0.37] of that
    of speed (p = 0.001; 10 recordings, 8 mice, below it in all 8) and 0.85 [0.58, 1.27] of that
    of heading (p = 0.25; 11 recordings). The slow part of speed, over tens of seconds, has no
    counterpart of that size in the cell bodies. Across mice the summed autocorrelation of the
    cell bodies is not related to that of speed (Spearman 0.18, p = 0.57, 13 mice) or of heading
    (0.25, p = 0.42).
  - **What the behaviour accounts for** (part B; `timescales/residual.py`). For every cell body
    task 5 stored the rate that the full encoding model of `encoding/cells.py` predicts on time
    left out of the fit. The cell bodies were matched by ROI index (the same 393). The
    prediction accounts for 2.9 % [2.2, 3.7] of the variance of the rate per frame. The
    covariance between the rate and the prediction one lag apart is the part of the
    autocovariance of the rate that it has in common with the behaviour: 18 % [13, 22] at
    1.5 s, 29 % [19, 36] at 3 s, 37 % [23, 49] at 5 s, 64 % [36, 97] at 10 s, and 34 % [22, 42]
    summed over lags of 1.5 to 10 s (above zero in all 15 mice; ratio of the means over cells,
    bootstrap over mice and then cells). The behaviour, as the model reads it, accounts for a
    minority of the autocorrelation over a few seconds and for more at longer lags; at 60 s
    the share is not determined. The prediction holds the term of the model for slow drift, so
    at long lags what is shared includes drift. The predicted rate itself is slow, like speed
    (its own autocorrelation is 0.39 at 1.5 s and 0.22 at 10 s). What the model leaves has the
    time constant of the rate: 1.8 s [1.3, 2.3] against 1.7 s [1.3, 2.2] on the same frames,
    ratio 1.04 [0.95, 1.14], p = 0.34. This is the time course of the activity the model does
    not explain, not an intrinsic timescale: whatever the model lacks stays in it. The
    autocovariance of the residual alone (87 % of that of the rate) and of the prediction alone
    (54 %) both hold the error of the fitted model and add to more than the whole; they are in
    `summary.csv` but are not the measure to read (docstring of `residual.py`).
  - **Population components** (part B; `timescales/population.py`). For the 20 recordings with
    three or more cell bodies (14 mice) task 5 stored the first three eigenvectors of the
    correlation between the cell bodies in 1 s bins, for the rate and for what the model
    leaves. Their time course was formed per frame (each cell standardised, times the
    loadings) and analysed like a cell. The first component of the rate (14 % of the variance
    of the binned activity, median) stays autocorrelated for longer than the single cell
    bodies: 0.166 [0.111, 0.227] at 1.5 s, 0.061 [0.023, 0.109] at 10 s and 0.033
    [0.007, 0.061] at 60 s, against 0.013 and 0.007 for single cell bodies. Summed over lags of
    1.5 to 10 s: 0.71 against 0.26 s for the cell bodies of the same recordings, difference
    0.45 [0.11, 0.86], p = 0.001, larger in 11 of 14 mice. The decay over seconds has the same
    time constant (1.9 s [1.0, 4.5] against 1.7 s; ratio 1.17 [0.69, 2.41], p = 0.60); with
    lags to 60 s the fit is not stable (7.4 s [1.1, 20.4]) because a slow part is added. The
    second and third components (10 % and 7 %) do not have the slow part (0.018 and 0.015 at
    10 s). Nor does the first component of what the model leaves: 0.015 [-0.004, 0.036] at 10 s
    and 0.002 [-0.024, 0.022] at 60 s, with a time constant of 1.9 s [1.2, 4.1]. The slow
    changes of activity are shared between the cell bodies and follow what the model predicts
    from the behaviour and from slow drift; the grouping of activity over seconds is in single
    cells and in the population alike. The loadings of task 5 for the residual come from its
    rank residual and are applied here to rate minus prediction per frame; its stored time
    courses in 1 s bins are not used, because the bins are not contiguous.
  - **Conditions.** Lights on against off: time constant 1.5 s against 2.1 s, ratio 0.73
    [0.50, 1.09], p = 0.13, longer in darkness in 11 of 14 mice; with lags to 45 s 0.80
    [0.53, 1.24], p = 0.28. Still against moving (lags to 10 s; 249 cell bodies of 10 mice, the
    15 recordings with stretches long enough): 1.8 s against 1.1 s, ratio 1.64 [0.72, 3.68],
    p = 0.24. The autocorrelation summed over lags of 1.5 to 10 s, which needs no fit, is larger
    when still (0.32 against 0.17 s; difference 0.15 [0.03, 0.24], p = 0.024, 8 of 10 mice) and
    does not differ with the lights (-0.03 [-0.07, 0.03], p = 0.32). That sum follows the time
    constant and the share of the variance in the slow part alike. The stays are short, so the
    lags of 5 to 10 s come from few long stretches.
  - **Cell types.** Time constant of Penk⁻CamKII+ against Penk+ cell bodies: 1.74 against
    1.73 s with lags to 20 s (ratio 1.00 [0.52, 1.62]; p = 0.98 over cells, 0.99 with the cell
    types shuffled over mice, 0.71 per mouse) and 1.74 against 2.36 s with lags to 60 s (ratio
    0.74 [0.38, 1.39]; p = 0.32, 0.50, 0.55). No difference in time constant is shown. The
    summed autocorrelation is smaller in Penk⁻CamKII+ cell bodies (0.18 against 0.30 s,
    difference -0.12 [-0.22, -0.01]; p = 0.032 over cells, 0.057 shuffled over mice, 0.11 per
    mouse), in the direction of `ac_2s` of `celltype/basic.py`.
  - **Relation to `celltype_stats.autocorr_at`.** `ac_2s` and `ac_10s` are the height of the
    rank autocorrelation of the rate in 1 s bins at two lags, with the light cycle and slow
    drift left in. The time constant is the rate at which the autocorrelation falls, apart from
    its height and its floor. The two agree in rank over cells (Spearman 0.46 at 2 s, 0.38 at
    10 s, 393 cells).
  - **Limits.** In 9 of the 23 recordings the periods in which the mouse was held by the tether
    are not marked; they count as still there and add to the slow part of speed. The time
    constants of the cell bodies are population averages. The components of the rate and of
    what the model leaves are different weightings of the cells, analysed on different frames
    (all good frames, and the frames of the model), so the two are set side by side, not
    subtracted.
  - **For the page.** Section "Timescales of the activity", after the model of each cell; every
    number from `data/timescales.json` (`results.<name>`: `est`, `lo`, `hi`, `p`, `n_*`).
    - Text: "The spike rate of the cell bodies is autocorrelated over seconds. Averaged over
      393 cell bodies (15 mice) the autocorrelation is `r_cells_1.5s` at 1.5 s, the first lag
      beyond the smoothing of the spike inference, `r_cells_5s` at 5 s and `r_cells_10s` at
      10 s. An exponential fitted from 1.5 s has a time constant of `tau_cells_20` s (lags to
      20 s), but the decay is not a single exponential: the time constant grows with the first
      lag of the fit (`tau_cells_20_from_1s`, `_from_2s`, `_from_3s`). The onsets of the calcium
      events, which are free of the smoothing, give `tau_onsets_20` s whatever the first lag. A
      time constant cannot be given per cell: a cell body has a median of 48 calcium events and
      about 400 are needed. Of the behaviour, heading changes on the same scale
      (`tau_heading_20` s; cell bodies `tau_cells_over_heading` of it), signed angular head
      velocity is uncorrelated beyond 1 s, and speed keeps a slow part over tens of seconds
      (`r_speed_10s` at 10 s, `r_speed_60s` at 60 s; `left_at_10s`) that the cell bodies do not have. The time
      constant does not differ between lights on and off (`tau_light_over_dark_20`), between
      still and moving (`tau_still_over_moving_10`) or between the cell types
      (`celltype_tau_20`). The behaviour, as the model of each cell reads it, accounts for
      `share_shared_1.5s` of the autocovariance at 1.5 s, `share_shared_10s` at 10 s and
      `share_of_area_shared` summed over 1.5 to 10 s, and what the model leaves has the time
      constant of the rate (`tau_residual_over_observed_20`). The first population component
      adds a slow part (`r_population_total_1_10s`, `area_population_minus_cells`) at the same
      time constant (`tau_population_over_cells_20`), which is absent from what the model
      leaves (`r_population_residual_1_60s`)."
    - Chart 1: mean autocorrelation of the cell bodies (`curves.cells`) and of the event onsets
      (`curves.onsets`, own scale) against lag (`lags`, log axis, 0.1 to 60 s), lags below 1.5 s
      shaded, with the fitted exponential (`tau_cells_20`: `amp`, `est`, `offset`).
    - Chart 2: behaviour, mean over recordings: `curves.speed`, `abs_ahv`, `ahv`, `heading`
      against lag, and beside it every curve divided by its value at 1.5 s, with `curves.cells`.
    - Chart 3: one point per recording with 1,000 events or more (`recordings`): time constant
      of the mean over its cell bodies (`tau_cells_s`) against that of heading
      (`tau_heading_s`), coloured by cell type, with the line of equality.
    - Chart 4: `curves.light` and `curves.dark`, and `curves.still` and `curves.moving`,
      against lag from 1.5 to 20 s.
    - Chart 5: `curves.cells_penk` and `curves.cells_nonpenk` against lag, and the time constant
      per mouse (`mice`: `tau_20_s`, mice with `enough_events`) by cell type.
    - Chart 6: share of the stays in each movement state that last longer than a given time
      (`stays.longer` against `stays.seconds`, log y axis).
    - Chart 7: `curves.model_observed`, `curves.model_shared_share` and
      `curves.model_residual_share` against lag (one scale: shares of the variance of the
      rate), and `curves.model_predicted` on its own scale.
    - Chart 8: `curves.population_total_1` to `_3` and `curves.population_residual_1`
      against lag, with `curves.cells`.
    - Table: what the fit can recover (`limits`).
    - Opening summary: one row, marked as a first look (over what time the activity stays
      autocorrelated, against heading and speed, and the share the behaviour accounts for).
      Table of differences
      between the cell types: the time constant belongs with the main measures in which none
      was found (`celltype_tau_20`); the summed autocorrelation (`celltype_area`) goes in the
      table of every comparison.
    - `timescales/page_section.py` holds the section as a function of the JSON
      (`section(J)`: the HTML with tables only, the row for the key findings, the limits and
      the two rows for the table of the cell types). It stops when a sentence no longer agrees
      with the numbers, and when the parts of part B in the JSON (`parts`) are not those of the
      text. Its
      unit test uses a made-up data file; it has not been called on the real JSON.

Keshavarzi et al. 2022. "Multisensory coding of angular head velocity in the retrosplenial
cortex." Neuron 110(3):532-543.e9. doi:10.1016/j.neuron.2021.10.031

Hardcastle et al. 2017. "A Multiplexed, Heterogeneous, and Adaptive Code for Navigation in
Medial Entorhinal Cortex." Neuron 94(2):375-387.e7. doi:10.1016/j.neuron.2017.03.025

Murray et al. 2014. "A hierarchy of intrinsic timescales across primate cortex." Nature
Neuroscience 17(12):1661-1663. doi:10.1038/nn.3862

Rupprecht et al. 2021. "A database and deep learning toolbox for noise-optimized, generalized
spike inference from calcium imaging." Nature Neuroscience 24(9):1324-1337.
doi:10.1038/s41593-021-00895-5. Code: <https://github.com/HelmchenLabSoftware/Cascade>

## Record of the results

| Date | What was computed | Code | Checks |
| --- | --- | --- | --- |
| 2026-12-28 | all sections of the page from the re-run of stages 3 to 6 | `scripts/main_findings/` at that date | listed in the pull requests of that date |
| 2026-12-30 | tests over cells (hierarchical bootstrap) | pull requests 112 and 113 | junction outputs reproduced exactly |
| 2026-12-31 | four signals, control group, first looks; tuning to turning speed; cell types on every analysis; model of each cell with its section on the page | pull requests 114 to 117, 121, 122 | unit tests of the helper modules; the page opened in a browser after each build |
| 2026-12-31 | model of each cell again with the test over blocks of held-out time: `encoding/cells.py 8` (about 6 min), `cells_summary.py`, `shared.py 8` (about 3 min), `shared_summary.py`, `page_data.py`, `celltype/compare.py`, `build.py --from-results`, all run on the Mac | branch `fix/model-chance-test` | 0.5 to 5.8 % of the cells of another mouse pass; 26 unit tests of `encoding_stats.py`; page opened in a browser, no script errors |
| 2026-12-31 | properties of the cell bodies that need no behaviour (`celltype/basic.py`), peeks in the model (`encoding/peeks.py 8`), then `celltype/compare.py` and `build.py --from-results`, all run on the Mac | branch `feat/celltype-basic` | 8 unit tests of `celltype_stats.py`; the seven earlier rows of the calcium signal reproduced exactly from the new table; page opened in a browser, no script errors |
| 2026-12-31 | cell types compared without fibre type and with the cell-level test checked by shuffling the cell types over mice: `celltype/compare.py` (about 75 s), `tuning/groups.py`, `robust/summarise.py` (2 min), `encoding/cells_summary.py`, `shared_summary.py`, `page_data.py`, `turning/summarise.py`, `build.py --from-results`, all run on the Mac | branch `feat/celltype-basic` | 6 new unit tests of `cell_level.group_shuffle_check`; the page opened in a browser, no script errors, 189 rows in the table of every comparison; no mention of a comparison within fibre type left on the page except the note that it was used before |
| 2027-01-01 | timescales: `timescales/autocorrelation.py` (8 s), `residual.py` (3 s) and `population.py` (4 s), both from the files of task 5 in `results/main-findings/population/`, `summarise.py` (about 1 min), `page_data.py`, run on the Mac; page not rebuilt | branch `feat/timescales`, commit `68c86e0` | 21 unit tests of `timescales_stats.py`, which hold the simulation that fixes what the fit recovers, and 15 of `timescales/page_section.py`; 393 cell bodies, 15 mice and 23 recordings as in `celltype/basic-cells.csv`, and the same cell bodies by ROI index in the files of the model and of the components (20 recordings); the autocorrelation on the frames of the model agrees with that on all good frames (0.104 at 1.5 s in both); the fit repeated from 1.0, 2.0 and 3.0 s and on the event onsets; `cells.csv` and `recordings.csv` identical after the preprocessing was moved into a function; every script first run on made-up signals |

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
