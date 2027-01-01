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

- `population/` (1 January 2027): how activity is shared between the simultaneously imaged cell
  bodies, in total and beyond what the model of each cell explains. Not on the page yet; the
  part "For the page" at the end of this entry is what its section should say.

  **What was run.** The counted cell bodies of the 23 recordings (393), and the control ROIs
  (1,167) in the same way as the reference. Dendrites are left out: a dendrite and the cell body
  of one neuron are correlated at any distance. Signal: the spike rate estimated by CASCADE in
  bins of ten frames (1.02 to 1.04 s) with at least half their frames used by the model. The
  size of the signal is not comparable between cells, so every measure is taken on ranks.
  Helpers in `population_stats.py`, with unit tests. All four scripts read local files only.

  - `population/residuals.py 8` (about a minute on the Mac) fits the full strict model of
    `encoding/cells.py` again, with the same design, folds and ridge strength, and saves per
    recording the rate and its held-out prediction for every cell body and control ROI:
    `population/residuals-<exp_id>.npz` (format in the docstring of the script). A recording
    whose file exists is not computed again; remove the files (to the Trash) after a change to
    the model.
  - `population/structure.py 8` (a few minutes) computes the measures below and writes
    `recordings.csv`, `pairs.csv`, `distance.csv`, `cells.csv`, `dimension.csv`, `events.csv`,
    `event-counts.csv` and `components-<exp_id>.npz`.
  - `population/summary.py` (a few minutes) tests them over recordings, conditions and cell
    types and writes `summary.csv`; its printed table was kept as `summary.log`.
  - `population/page_data.py` gathers the tables into `data/population.json` for the page
    (run after `summary.py`; the file of 1 January 2027 is final).
  - `population/page_section.py` is not run on its own: its function `section(J)` turns the
    content of that file into the section of the page (text and tables), the rows for the
    table of key findings, a sentence for the section on the model of each cell, the limits
    and the rows for the table of the two cell types. It stops the build when a sentence
    states something the numbers no longer support. `build.py` is to import it; unit test
    on a made-up dict in `tests/scripts/test_main_findings_population_page_section.py`.

  **Measures.**

  - *Total correlation* of a pair: the Spearman correlation of the two rates over the bins.
  - *Residual correlation after the model*: for each cell the ranks of the held-out prediction
    are regressed out of the ranks of the rate, and the two residual series are correlated (a
    partial rank correlation). It is not a noise correlation: whatever the model lacks
    (movement of the image in depth, behaviour that is not in the model) stays in it. The
    Spearman correlation of rate minus prediction is not used. The rate of a cell body is
    exactly zero in a quarter of the bins (9 to 49 % by recording); in those bins the
    difference is minus the prediction, so its ranks are those of the prediction, and two
    cells whose predictions follow the lights together are correlated through the model
    alone. It was computed for the record (`r_plain` in `pairs.csv`): its median over pairs is
    0.10 (0.07 to 0.13), twice the total correlation.
  - *Pairs*: cell bodies whose centres are at least 30 pixels apart, as in
    `encoding/shared.py`. A pixel is 0.5 µm in x and 0.707 µm in y (`x.pixel.sz` and
    `y.pixel.sz` of the SciScan settings file of each recording, copied to
    `population/pixel-size.csv`), so 30 pixels are 15 to 21 µm, and the image of 224 x 160
    pixels is 112 x 113 µm. The two recordings of 1114356 made at twice the zoom have one and
    two cell bodies. Centres are those of the Suite2p run whose traces are in `sync.h5`
    (`encoding/shared.py::centres`, which stops if it is another run).
  - *Shift null*: one series of each pair is shifted circularly in time, 200 shifts of at least
    60 s. A shift that keeps the phase of the lights (median distance in light phase under 5 s)
    is left out, because it keeps what the cells share through the light cycle.
  - *Distance*: mean correlation in bins of the distance between the centres (µm), against the
    same after the identities of the cells are exchanged (1,000 times).
  - *Sets of nine cell bodies*, each two at least 30 pixels apart, up to 20 random sets per
    recording, so that recordings with different numbers of cells can be compared. Nine and
    not ten: of the 19 recordings with ten or more cell bodies, 11 have ten that are all 30
    pixels apart and 17 have nine. In each set:
    - the participation ratio of the eigenvalues of the correlation matrix, (sum of
      eigenvalues)² / sum of squared eigenvalues (the dimensionality d of Mazzucato et al.
      2016): nine for independent cells, one when all follow one course;
    - the number of leading eigenvalues above the 95th percentile of the eigenvalues of the
      same order in 200 copies in which every cell is shifted on its own (the comparison with
      data without correlations of Horn 1965, with the shifted recording as those data);
    - the share of the variance of a cell, in time left out of the fit, that the other eight
      cells predict through a factor model with k factors (the leave-neuron-out prediction of
      Yu et al. 2009, with the four folds of the model of each cell as the held-out time), for
      k from 1 to 5, and the k at which it stops improving; the same for one shifted copy of
      each set. Holding out cells and time together is, in general form, the
      bi-cross-validation of Owen & Perry 2009;
    - population events: bins in which more of the nine cells have the onset of a calcium
      event than the 99th percentile of the shifted copies (after the high-activity frames of
      Miller et al. 2014). The threshold is two, so an event is three or more cells.
  - *Conditions*: every measure again within the bins with the lights on, with the lights off,
    with the mouse still (movement state 0) and moving (1 or 2), by the majority of the frames
    of a bin. The series are ranked again and the shifts are made within those bins, because a
    correlation depends on the rates and the mice are more active with the lights on. A
    condition needs 200 bins. Nine cells cannot all be 60 s apart within one condition, so for
    the sets the smallest shift between two cells is the number of bins divided by 27, at
    most 60 s (33 to 60 s over all bins, 10 to 54 s within a condition).
  - *Values per recording* come from the 19 recordings with ten or more pairs (384 cell bodies,
    3,584 pairs, 13 mice: 9 Penk+ and 4 Penk⁻CamKII+); the other three recordings with pairs
    have one, one and six. Sets of nine exist in 17 recordings of 12 mice (8 and 4). Intervals
    are 95 %, from the bootstrap over mice and then recordings (`cell_level.cell_test`).

  **What was found.**

  - *Total correlation.* The median over the pairs of a recording is 0.052 (0.039 to 0.065),
    against -0.001 for shifted series; it is above the shifted value in each of the 19
    recordings (p ≤ 0.015 from 200 shifts) and in 13 of 13 mice. Over all 3,592 pairs the
    median is 0.047 (quartiles -0.008 and 0.107).
  - *Residual correlation.* 0.035 (0.024 to 0.054), above the shifted value in 13 of 13 mice.
    The model, which contains the lights and a slow drift, removes a third of the total
    (0.017, 0.007 to 0.026, p = 0.0004).
  - *Control ROIs are at least as correlated as cell bodies.* Total 0.071 (0.053 to 0.091),
    residual 0.048 (0.038 to 0.059); 23 recordings, 15 mice, 28,957 pairs. At the same
    distances cell bodies are 0.015 below the control ROIs in total (-0.034 to 0.001, p = 0.061)
    and 0.012 below after the model (-0.024 to -0.003, p = 0.007), and above them in 2 of 13
    mice. The correlation between cell bodies can therefore not be told apart from signal
    shared across the field of view: neuropil, out-of-focus fluorescence and movement of the
    image.
  - *No dependence on distance.* Mean total correlation of cell bodies at 15 to 30, 30 to 45,
    45 to 60, 60 to 80 and 80 to 160 µm: 0.061, 0.057, 0.054, 0.050 and 0.052, against 0.054 to
    0.056 with the cells exchanged. The rank correlation of the correlation with distance is
    -0.012 per recording (-0.046 to 0.027, p = 0.59), after the model -0.016 (-0.047 to 0.017,
    p = 0.37). Control ROIs: 0.098, 0.086, 0.077, 0.078 and 0.084; -0.013 (-0.043 to 0.012).
    Pairs closer than 30 pixels, left out elsewhere: median 0.091 under 15 pixels (72 pairs)
    and 0.037 from 15 to 30 pixels (314 pairs), so overlap of the ROIs shows only under 15
    pixels.
  - *Nine cell bodies are close to independent.* Participation ratio 7.99 of 9 (7.25 to 8.46)
    against 8.88 for shifted cells, lower in 12 of 12 mice (difference -0.90, -1.63 to -0.43);
    after the model 8.18 against 8.91 (-0.73, -1.50 to -0.28). On average 2.3 eigenvalues
    are above those of shifted cells, before the model (2.0 to 2.6) and after it (1.9 to 2.6). The other eight
    cells predict 5.3 % of the held-out variance of a cell through one shared dimension (2.1
    to 10.2 %; median over recordings 3.0 %), 6.8 % through two, 7.2 % through three and 7.3 %
    through four or five; shifted cells -0.2 %. After the model: 4.2 % (1.3 to 9.3 %; median
    1.4 %), 5.1 % and 5.3 %. The prediction stops improving at 3.1 dimensions (2.7 to 3.5), at
    2.4 after the model, and at 0.3 and 0.2 for shifted cells. One recording differs from the
    rest (`20220531_11_06_13_1117217`: median correlation 0.14, participation ratio 4.6, one
    dimension predicts 28 %); it was not examined further.
  - *Population events are small.* Three or more of nine cell bodies have the onset of a
    calcium event in the same bin 0.41 times per minute (0.32 to 0.49), against 0.19 (0.15 to
    0.23) for shifted cells: 0.69 % of the bins against 0.32 %, more than shifted in 12 of 12
    mice (difference 0.37 points, 0.22 to 0.51). An event has 3.1 active cells on average;
    four cells are active in 0.06 % of the bins and never more than six.
  - *Lights on against off.* The residual correlation above its shifted value is 0.045 with
    the lights off and 0.030 with them on: lower in the light by 0.016 (0.009 to 0.022,
    p = 0.0002), in 11 of 13 mice. For the total correlation 0.058 and 0.048 (difference
    -0.010, -0.020 to 0.000, p = 0.061). The participation ratio after the model is
    correspondingly closer to that of shifted cells in the light (by 0.18, 0.06 to 0.36; 11 of
    12 mice). Population events are more frequent in the light (0.49 against 0.34 per minute),
    as they are for shifted cells: beyond the shifted rate there is no difference (0.08
    points, -0.09 to 0.26, p = 0.35).
  - *Still against moving.* No difference. 16 recordings of 10 mice have 200 still bins; in
    them the residual correlation above shifted is 0.003 lower when moving (-0.020 to 0.012,
    p = 0.70; level when still 0.038) and the total 0.007 lower (-0.024 to 0.008, p = 0.37). Sets of nine have enough still bins in
    10 recordings of 7 mice, with no difference in participation ratio or population events.
  - *Tether.* The periods in which the mouse was held by the tether are not marked in 6 of the
    19 recordings. In the 13 in which they are, the result for the lights is the same
    (residual -0.017, -0.024 to -0.010; total -0.015, -0.025 to -0.003, p = 0.016) and still
    against moving stays without support (residual -0.010, -0.026 to 0.005; total -0.013,
    -0.030 to 0.005).
  - *Penk+ against Penk⁻CamKII+.* No difference in any measure. Median correlation of a cell
    with the other cell bodies of its recording, Penk+ minus Penk⁻CamKII+ over cells (271 and
    121 cells of 11 and 4 mice): total 0.007 (-0.026 to 0.032, p = 0.58; against the cell
    types shuffled over mice p = 0.66, per mouse p = 0.41), residual -0.005 (-0.032 to 0.016,
    p = 0.90; 0.70; 1.0); within the sets of nine 0.009 and -0.003. One value per mouse, 8 against 4 mice, exact
    permutation: participation ratio 0.44 higher in Penk+ (p = 0.37), eigenvalues above
    shifted cells after the model 0.93 more (p = 0.073), population events 0.05 per minute
    more (p = 0.68).

  **What the data do not allow.**

  - The dimensionality of the population. Nine cells bound the participation ratio at nine
    and the number of factors that can be tried at five; a participation ratio of 8 says that
    nine cell bodies are close to independent, not how many dimensions the activity of the
    area has. Two criteria give two to three shared dimensions, but the second and third add
    1.6 and 0.3 points of held-out variance, and the rule "stops improving" gives 0.2 to 0.3
    even for shifted cells.
  - The origin of what is shared, since the control ROIs share as much.
  - Distance beyond one field of view: 112 x 113 µm in one plane, 246 pairs beyond 80 µm.
  - A difference between the cell types smaller than about 0.03, on a level of 0.05, with four
    Penk⁻CamKII+ mice.

  **Relation to the earlier measures.** `celltype_stats.coupling` (`celltype/basic.py`) is the
  rank correlation of a cell with the mean of all other cell bodies of its recording; the
  median over pairs per cell in `population/cells.csv` is its pairwise counterpart, restricted
  to cells 30 pixels away. `peer_unique` of `encoding/shared.py` is what all other cells
  together add to the prediction of a cell beyond the behaviour; the residual correlation is
  that shared activity pair by pair, which gives its dependence on distance and its number
  of dimensions.

  **Files for the analysis of timescales** (branch `feat/timescales`), final as of this entry:
  `population/residuals-<exp_id>.npz` (23 recordings) and `population/components-<exp_id>.npz`
  (20 recordings with three or more cell bodies: the first three eigenvectors of the
  correlation matrix of all cell bodies, total and residual, with their courses in the bins).
  The bins are not contiguous in time. Formats in the docstrings of `residuals.py` and
  `structure.py`.

  **For the page.** Every number below is in `data/population.json` (`results`, one entry per
  row of `summary.csv`; `n` for the counts; `extra` for the few that are in no test).
  `population/page_section.py` writes this text from the file, with tables in place of the
  charts; the charts listed below are the specification for a later step.

  *Text of the section*, as `page_section.py` writes it from the file (the tables are named by
  their titles):

  > **Cell bodies imaged together share little activity, no more than control ROIs at the same
  > distance, and less with the lights on**
  >
  > This is a first look at how activity is shared between the cell bodies of one recording. The
  > spike rate of every counted cell body (CASCADE, bins of about 1 s) was correlated with that of
  > every other cell body whose centre is at least 30 pixels (15 to 21 µm) away, as a Spearman
  > correlation. 19 recordings of 13 mice have 10 or more such pairs (384 cell bodies, 3,584
  > pairs; 9 Penk+ and 4 Penk⁻CamKII+ mice). The control ROIs (1,167) were analysed in the same
  > way. The reference for every value is the same measure after the cells are shifted against
  > each other in time, by at least 60 s and never by a shift that keeps the phase of the lights.
  > Dendrites are left out, because a dendrite and the cell body of one neuron are correlated at
  > any distance.
  >
  > The median correlation over the pairs of a recording is 0.052 (95 % interval 0.039 to 0.065),
  > against −0.001 for shifted cells, and is above the shifted value in 13 of 13 mice. With the
  > held-out prediction of the model of each cell taken out it is 0.035 (0.024 to 0.054; above
  > shifted in 13 of 13 mice): the model, which contains the lights and a slow drift, removes
  > 0.017 (0.007 to 0.026). This residual correlation is not a noise correlation; what the model
  > lacks, such as movement of the image in depth, stays in it. It is taken on ranks: the ranks of
  > the prediction are regressed out of the ranks of the rate, because the rate is exactly zero in
  > 25 % of the bins, where the ranks of rate minus prediction are those of the prediction and
  > give a correlation of 0.10 through the model alone.
  >
  > [Table: How correlated are two ROIs of a recording?]
  >
  > Control ROIs are at least as correlated: 0.071 (0.053 to 0.091) in total and 0.048 (0.038 to
  > 0.059) after the model. At the same distances cell bodies are 0.015 below them in total
  > (−0.034 to 0.001, p = 0.061) and 0.012 below after the model (−0.024 to −0.003, p = 0.007),
  > and above them in 2 of 13 mice. The correlation between cell bodies can therefore not be told
  > apart from signal shared across the field of view: neuropil, out-of-focus fluorescence and
  > movement of the image.
  >
  > The correlation does not depend on the distance between the cell bodies over the 15 to 108 µm
  > of one field of view: its rank correlation with distance is −0.012 per recording (−0.046 to
  > 0.027, p = 0.59), after the model −0.016 (−0.047 to 0.017, p = 0.37). Of the pairs closer than
  > 30 pixels, the 72 under 15 pixels have a median of 0.091 and the 314 from 15 to 30 pixels one
  > of 0.037, so overlap of the ROIs shows only under 15 pixels.
  >
  > [Table: Correlation against distance]
  >
  > *How many dimensions do 9 cell bodies share?*
  >
  > Recordings hold different numbers of cell bodies, and any measure of dimensionality grows with
  > that number, so it was taken in sets of 9 cell bodies that are all at least 30 pixels apart
  > (up to 20 random sets per recording). Such sets exist in 17 recordings of 12 mice (8 Penk+, 4
  > Penk⁻CamKII+). The participation ratio of the eigenvalues of their correlation matrix, which
  > is 9 for independent cells and 1 when all follow one course, is 7.99 (7.25 to 8.46) against
  > 8.88 when every cell is shifted on its own (difference −0.90, −1.63 to −0.43; lower in 12 of
  > 12 mice). 2.3 eigenvalues on average exceed those of shifted cells. In time left out of the
  > fit, the other 8 cells predict 5.3 % of the variance of a cell through one shared dimension
  > (2.1 to 10.2 %; median over recordings 3.0 %), 6.8 % through two and 7.3 % through five; after
  > the model 4.2 % (1.3 to 9.3 %; median 1.4 %) and 5.1 %.
  >
  > Sets of 9 cell bodies are thus close to independent. Three or more of the 9 have the onset of
  > a calcium event in the same bin 0.41 times per minute (0.32 to 0.49), against 0.19 (0.15 to
  > 0.23) for shifted cells: 0.69 % of the bins against 0.32 %, more than shifted in 12 of 12
  > mice. Such an event has 3.1 active cells on average and never more than 6.
  >
  > [Table: Sets of 9 cell bodies]
  >
  > [Table: Cell bodies active in the same second]
  >
  > *Light against dark, still against moving*
  >
  > Each measure was taken again within the bins with the lights on, with the lights off, with the
  > mouse still and with it moving, each against shifts made within the same bins, because a
  > correlation depends on the rates and the mice are more active with the lights on. After the
  > model, cell bodies are less correlated with the lights on than off: 0.030 against 0.045 above
  > the shifted value, a difference of 0.016 (0.009 to 0.022, p < 0.001) seen in 11 of 13 mice,
  > and also in the 13 recordings in which the periods on the tether are marked (0.017, 0.010 to
  > 0.024). The participation ratio after the model is correspondingly closer to that of shifted
  > cells in the light (by 0.18, 0.06 to 0.36). For the total correlation the difference is 0.010
  > (−0.000 to 0.020, p = 0.061). Still against moving shows no difference (after the model
  > −0.003, −0.020 to 0.012, p = 0.70; 16 recordings of 10 mice have enough still bins).
  > Population events are more frequent in the light (0.49 against 0.34 per minute) only as far as
  > the rates are higher: beyond the shifted rate the difference is 0.08 points of the bins (−0.09
  > to 0.26).
  >
  > [Table: Within one condition]
  >
  > *The two cell types*
  >
  > Penk+ and Penk⁻CamKII+ cell bodies do not differ. The median correlation of a cell with the
  > other cell bodies of its recording is 0.056 in Penk+ and 0.049 in Penk⁻CamKII+ cells
  > (difference 0.007, −0.026 to 0.032, p = 0.58; 271 and 121 cells of 11 and 4 mice), after the
  > model 0.033 and 0.038 (−0.005, −0.032 to 0.016, p = 0.90). The participation ratio of 9 cells
  > is 8.23 in Penk+ and 7.79 in Penk⁻CamKII+ mice (8 and 4 mice, p = 0.37).
  >
  > [Table: Penk+ against Penk⁻CamKII+]
  >
  > Sets of 9 cells do not give the dimensionality of the population: they bound the participation
  > ratio at 9 and the number of factors that can be tried at five. What the cell bodies share is
  > small, and it cannot be attributed to the neurons themselves, because the control ROIs share
  > as much.

  *Charts and tables.*

  1. Correlation of the pairs: share of pairs (y) by Spearman r in steps of 0.02 (x, -0.2 to
     0.6), cell bodies and control ROIs, total and residual (`pairs`).
  2. Per recording: median r over pairs (y) for total and residual, with the median of the
     shifted series, recordings ordered by mouse and marked by cell type (x) (`recordings`,
     group `soma`, condition `all`).
  3. Correlation against distance: mean r (y) by distance between centres in µm (x, the five
     bins), cell bodies and control ROIs, each with the value after the cells are exchanged;
     one panel total, one residual (`distance.mean`).
  4. Participation ratio of nine cell bodies per recording (y), observed and shifted joined by
     a line, total and residual (x) (`dimension`, condition `all`).
  5. Held-out prediction: share of the variance of a cell predicted by the other eight (y)
     against the number of shared dimensions, 0 to 5 (x), one line per recording and the mean,
     total and residual (`dimension`, `score_1` to `score_5`).
  6. Number of active cells of nine in a bin (x, 0 to 6) against the share of bins (y,
     logarithmic), observed and shifted (`event_counts.mean`).
  7. Lights: residual correlation above shifted with the lights off (x) against on (y), one
     point per recording, with the diagonal (`recordings`, conditions `dark` and `light`).
  8. Table of the comparison of the cell types: every row of `results` whose section starts
     with "cell types".

  *Opening summary and table of the cell types.* One line for the key findings: cell bodies
  imaged together share little activity (median rank correlation 0.05, no higher than between
  control ROIs at the same distance), and less with the lights on once the model is taken
  out. For the table of differences between the two cell types: the median correlation of a
  cell with the other cell bodies belongs among the main measures in which no difference was
  found. `celltype/compare.py` can read `population/cells.csv` (`exp_id`, `animal`,
  `celltype`, `roi`, `median_total`, `median_residual`, and the same within the sets of nine
  as `median_total_matched`, `median_residual_matched`).

Keshavarzi et al. 2022. "Multisensory coding of angular head velocity in the retrosplenial
cortex." Neuron 110(3):532-543.e9. doi:10.1016/j.neuron.2021.10.031

Hardcastle et al. 2017. "A Multiplexed, Heterogeneous, and Adaptive Code for Navigation in
Medial Entorhinal Cortex." Neuron 94(2):375-387.e7. doi:10.1016/j.neuron.2017.03.025

Mazzucato, Fontanini & La Camera 2016. "Stimuli Reduce the Dimensionality of Cortical Activity."
Front Syst Neurosci 10:11. doi:10.3389/fnsys.2016.00011

Horn 1965. "A rationale and test for the number of factors in factor analysis." Psychometrika
30:179-185. doi:10.1007/BF02289447

Yu et al. 2009. "Gaussian-process factor analysis for low-dimensional single-trial analysis of
neural population activity." J Neurophysiol 102(1):614-635. doi:10.1152/jn.90941.2008

Owen & Perry 2009. "Bi-cross-validation of the SVD and the nonnegative matrix factorization."
Ann Appl Stat 3(2):564-594. doi:10.1214/08-AOAS227

Miller et al. 2014. "Visual stimuli recruit intrinsically generated cortical ensembles." Proc
Natl Acad Sci USA 111(38):E4053-E4061. doi:10.1073/pnas.1406077111

## Record of the results

| Date | What was computed | Code | Checks |
| --- | --- | --- | --- |
| 2026-12-28 | all sections of the page from the re-run of stages 3 to 6 | `scripts/main_findings/` at that date | listed in the pull requests of that date |
| 2026-12-30 | tests over cells (hierarchical bootstrap) | pull requests 112 and 113 | junction outputs reproduced exactly |
| 2026-12-31 | four signals, control group, first looks; tuning to turning speed; cell types on every analysis; model of each cell with its section on the page | pull requests 114 to 117, 121, 122 | unit tests of the helper modules; the page opened in a browser after each build |
| 2026-12-31 | model of each cell again with the test over blocks of held-out time: `encoding/cells.py 8` (about 6 min), `cells_summary.py`, `shared.py 8` (about 3 min), `shared_summary.py`, `page_data.py`, `celltype/compare.py`, `build.py --from-results`, all run on the Mac | branch `fix/model-chance-test` | 0.5 to 5.8 % of the cells of another mouse pass; 26 unit tests of `encoding_stats.py`; page opened in a browser, no script errors |
| 2026-12-31 | properties of the cell bodies that need no behaviour (`celltype/basic.py`), peeks in the model (`encoding/peeks.py 8`), then `celltype/compare.py` and `build.py --from-results`, all run on the Mac | branch `feat/celltype-basic` | 8 unit tests of `celltype_stats.py`; the seven earlier rows of the calcium signal reproduced exactly from the new table; page opened in a browser, no script errors |
| 2026-12-31 | cell types compared without fibre type and with the cell-level test checked by shuffling the cell types over mice: `celltype/compare.py` (about 75 s), `tuning/groups.py`, `robust/summarise.py` (2 min), `encoding/cells_summary.py`, `shared_summary.py`, `page_data.py`, `turning/summarise.py`, `build.py --from-results`, all run on the Mac | branch `feat/celltype-basic` | 6 new unit tests of `cell_level.group_shuffle_check`; the page opened in a browser, no script errors, 189 rows in the table of every comparison; no mention of a comparison within fibre type left on the page except the note that it was used before |
| 2027-01-01 | population structure of the cell bodies: `population/residuals.py 8` (at `e191508`), then `population/structure.py 8` (at `87d17e9`), `population/summary.py` (at `03c51bc`) and `population/page_data.py` (at `fdc93d3`), all run on the Mac; `population/page_section.py` written, not yet called by `build.py` | branch `feat/population-structure` | 12 unit tests of `population_stats.py` and 11 of `population/page_section.py`; `section()` called on the written `data/population.json` passes all its guards and gives the text quoted in the entry; the held-out share of variance per cell agrees with `encoding/cells-rois.csv` to 8e-14 for all 393 cell bodies; 1,167 control ROIs as in `roi_groups.py`; median correlation of shifted series -0.001; held-out prediction for shifted cells -0.2 %; loadings of the 20 component files orthonormal, eigenvalues sum to the number of cells |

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
