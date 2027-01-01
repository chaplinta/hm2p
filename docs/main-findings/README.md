# Main findings report

[main-findings.html](main-findings.html) is an interactive page on the main findings of the
project as of 28 December 2026, with the tests over cells added on 30 December and the
comparison of the cell types on every analysis and the model of each cell added on
31 December, and the soma and dendrite ROIs of one neuron on 1 January 2027 ("Record of the
results" below). It is one self-contained file: open it in a
browser.

It starts with an executive summary (title, abstract, key findings with how firm each one is,
and a summary table of the differences between the two cell types) and has sections on the
injection sites, behaviour in the maze, movement syllables, activity with movement and light,
tuning to head direction and place, walls and junctions, a model of each cell, soma and
dendrite ROIs of one neuron, Penk+ against Penk⁻CamKII+ neurons, slice recordings and cell shape. The last section lists limits and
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
analyses listed here the model of each cell (`encoding/`) and the soma and dendrite ROIs of
one neuron (`somadend/`, since 1 January 2027) are shown on the page, each in its own section
and marked as a first look; `encoding/page_data.py` gathers the numbers of the model into
`data/encoding.json` and `somadend/events.py` those of the pairs into `data/somadend.json`,
and the build stops if they no longer support the text of the section. The summaries of `neighbours/`, `frames/` and `egocentric/` still compare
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

- `decoding/` (1 January 2027): head direction decoded from all ROIs of a recording at once:
  counted cell bodies, counted dendrites and the rejected ROIs with cell-like calcium events
  together, 18 to 155 per recording. The functions are in `decoding_stats.py` (37 unit tests on
  a simulated ring population); `decoding/decode.py 8` runs them on the 23 recordings (about
  6 minutes) and `decoding/summarise.py` tests the results (about 30 seconds). It is on the
  page since 1 January 2027, as the section "Population decoding" and one key finding marked
  as a first look: `decoding/page_data.py` writes `data/decoding.json`, which `build.py`
  reads. The page stops with a message if a sentence of that section no longer agrees with
  the numbers.
  - **Decoders.** Each is fitted on training folds and applied to held-out folds (the folds of
    the encoding model). Bayesian: independent Poisson likelihoods from the tuning curve of
    each ROI (Zhang et al. 1998), 36 bins, spike rate summed over about 1 s; this is the
    headline decoder. Ridge regression onto the cosine and sine of the heading, the penalty
    chosen within the training folds. `cv_decode` takes separate masks for training and test
    frames, so that a decoder fitted with the lights on is tested in darkness on the same
    held-out frames as one fitted in darkness. The decoded minus the actual heading is the
    measure of drift (Ajabi et al. 2023).
  - **References.** The heading shifted in time against the activity (100 shifts); the ROIs of
    a recording of another mouse, frame for frame; the most frequent heading of the training
    frames given to every frame; and the heading decoded from the quarter of the maze square
    the head is in, without activity. For what the activity adds to position, the likelihood
    is combined with that distribution as its prior, with a weight on the likelihood chosen
    within the training folds (`nested_gain_decode`). At full weight the likelihood made the
    decoding worse than the prior alone, because it takes the ROIs as independent.
  - **Accuracy.** Median absolute error 78 degrees (33 to 86 over recordings), against 90
    degrees with the heading shifted and 89 with the ROIs of another mouse: 10.5 degrees better
    than shifted (interval 7.0 to 15.6; 23 of 23 recordings). Per recording it is below the
    shifted values at p <= 0.05 in 15 of 23 and below both references in 11.
  - **Immobility.** A mouse at rest faces one way, and activity is lower at rest. In three
    recordings of mice that were still for 48 to 72 % of the time, the most frequent heading
    alone gives 28 to 54 degrees, as good as the decoder. With the decoders fitted and tested
    only on frames in which the mouse moves, the error is 79 degrees against 90 shifted: 10.8
    degrees better (4.6 to 14.2; 20 of 23 recordings; p <= 0.05 in 12 of 23).
  - **Position.** The quarter of the maze square alone gives 33 degrees, 44 degrees better than
    the activity. The activity adds 0.8 degrees to it (0.1 to 2.5; 18 of 23 recordings), and
    1.4 degrees on moving frames (0.5 to 2.8), which is 2.2 degrees more than with the heading
    shifted (21 of 23). A decoder fitted in the west or east part of the maze gives 71 degrees
    in the same part and 92 degrees in the other (cost 18.8 degrees, 10.4 to 30.3; 22 of 22):
    it does not carry over between parts of the maze.
  - **Which ROIs.** Ten control ROIs (rejected, without cell-like events) decode as well as ten
    of the ROIs used (difference 0.2 degrees, -0.9 to 2.5). Ten cell bodies are 4.2 degrees
    better than ten dendrites (0.4 to 6.8). The error falls from 87 degrees with 5 ROIs to 81
    with 40 and 72 with 120 (7 recordings), and from 80 degrees with a window of 0.1 s to 76
    with 4 s. Removing the tenth of the ROIs that contribute most costs 2.6 degrees more than
    removing a tenth at random; that tenth holds 27 % of the summed contribution.
  - **Light against dark.** With equal training data, a decoder fitted and tested in the dark
    is as accurate as one in the light (difference 0.1 degrees, -4.0 to 6.1; moving frames 4.3,
    -1.0 to 9.0). A decoder fitted in the light and tested in the dark is 1.6 degrees worse
    than one fitted in the dark (-5.3 to 8.0; moving frames 0.0, -1.9 to 4.2); the reverse is
    1.0 degrees (-3.1 to 7.0; moving frames 4.3, -1.2 to 7.9). The error is 5.2 degrees larger
    40 to 60 s after the lights go off than in the first 20 s (1.2 to 8.2), and 4.9 degrees
    after they go on (-2.3 to 6.4): the difference between dark and light is 0.2 degrees (-7.1
    to 12.7). An offset of the error specific to a light cycle (`drift_coherence`) is as large
    in lit cycles (0.39) as in dark ones (0.45; difference 0.03, -0.08 to 0.16), so it follows
    the behaviour within a cycle and is not drift in darkness. With errors near 80 degrees a
    drift of a few tens of degrees would not be seen.
  - **Cell types.** Over all frames the error is lower in Penk+ recordings (71 against 82
    degrees; p = 0.001 over recordings with mice resampled, 0.015 against shuffles of the cell
    types over mice, 0.056 per mouse), also at 18 ROIs. This follows from immobility: the Penk+
    mice were still for 40 % of the time against 23 %. On moving frames the error is 79.4
    against 80.7 degrees (p = 0.66) and the gain over shifted is 3.9 against 4.4 degrees at 18
    ROIs and 6.0 against 7.4 at 40. Of 40 comparisons, the two that remain after
    Benjamini-Hochberg correction are the all-frame error and its value at 18 ROIs. Among the
    measures on moving frames the smallest uncorrected p values are for the gain of the ridge
    decoder (-3.3 against 11.8 degrees; p = 0.022, 0.089, 0.34 in the three tests) and for the
    cost of a decoder fitted in the dark and tested in the light (5.9 against -0.2 degrees;
    p = 0.046, 0.12, 0.14).
  - On the simulation the Bayesian decoder gives 9 degrees for 40 sharply tuned ROIs and 33
    for 100 weakly tuned ones, against 83 shifted; the population-vector decoder of
    `hm2p.analysis.decoder`, which was there before, gives 11 and 29 degrees on the same data.
  Zhang et al. 1998. "Interpreting neuronal population activity by reconstruction: unified
  framework with application to hippocampal place cells." Journal of Neurophysiology
  79(2):1017-1044. doi:10.1152/jn.1998.79.2.1017. Ajabi et al. 2023. "Population dynamics of
  head-direction neurons during drift and reorientation." Nature 615(7954):892-899.
  doi:10.1038/s41586-023-05813-2.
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

- `somadend/` (1 January 2027): which dendrite ROIs belong to a soma ROI of the same image, and
  what their calcium transients have in common. Helpers in `somadend_stats.py`, with 23 unit
  tests on simulated event times. Run on the 23 recordings on 1 January 2027; the results are
  at the end of this entry.
  - `pairs.py` compares every counted soma with every counted dendrite of its recording. The
    onsets of the transients of the two ROIs (`hm2p.calcium.transients`) are paired one to one
    within 0.3 s. The number of coincidences is tested against 1,000 surrogates in which every
    dendrite onset is redrawn inside its own window of 5 s (interval jitter, Amarasingham et
    al. 2012), so that two ROIs that are active in the same seconds for another reason, such
    as movement of the mouse, are not taken for one neuron. The table also holds the lag of
    the paired onsets, the rank correlation of their sizes, the distance between the ROIs and
    whether stage 1 put them in one unit.
  - `events.py` gives each dendrite to the soma with whose transients the largest share of
    its own are paired, if both have 10 transients or more, that share is at least a half,
    and no surrogate has as many coincidences. The share of the soma's transients that are
    paired is not a criterion. The rule was set after the first run of `pairs.py` (below);
    the rule written beforehand asked for half of the transients of both ROIs. For each such
    pair it classes every transient as joint, soma only or dendrite only, as in Francioni et
    al. 2019 and Beaulieu-Laroche et al. 2019. An unpaired transient at which the trace of
    the other ROI rises by 3 noise SDs or more is put in a class of its own (a transient
    below the detection threshold of 5 SDs) and not counted as soma only or dendrite only.
    Because pairs are chosen by a share of paired transients, the shares are also given for
    pairs chosen in alternate light cycles and counted in the other cycles.
  - The same script tests whether the dendrite-only transients of a dendrite occur at the
    head directions and places of its joint transients (onsets while the mouse moves): total
    variation distance between the two histograms, against 2,000 shuffles of the class
    labels within lights on and within lights off; for head direction also how far the
    dendrite-only transients lie at the preferred direction of the joint ones. Pairs with 15
    transients of each class are tested one by one; all pairs with at least one
    dendrite-only and 15 joint transients are tested together, each weighted by its number
    of dendrite-only transients. As a measure of what the pooled test can detect, it is
    repeated 20 times with the dendrite-only transients of every pair put at random times of
    the same recording and state of the lights. Voigts & Harnett 2020 compared the tuning of
    somata and apical dendrites in retrosplenial cortex with soma and dendrite imaged in
    separate planes.
  - Soma-only transients are compared with joint ones in the same way, per soma over all
    the dendrites given to it: joint when paired in at least one of them, soma only when
    unpaired and without a rise in every one. Because soma-only transients are the small
    ones, the comparison is repeated with the labels shuffled within thirds of transient
    size.
  - `qc_page.py` collects the data of the page `docs/qc/qc-somadend.html`: for every soma
    with a dendrite the crop of the Suite2p enhanced mean image and maximum projection with
    the ROI outlines (`hm2p.qc.somadend`), and the traces and classed transients.
    `events.py` also writes `data/somadend.json`, from which `build.py` makes the section
    "Soma and dendrite" of the main findings page and one row of its key findings.
  - Limits: both ROIs lie in one image plane, so only dendrites that run in the plane of
    their soma can be found, and a dendrite ROI can hold signal of other processes. Timing
    alone does not show that two ROIs are one neuron, and no anatomical check has been made.
    A pair can only be found if most of the dendrite's transients coincide with the soma's,
    so the share of dendrite-only transients is that of dendrites chosen for having few. The
    pixel size is not recorded; distances are in pixels. Recordings of one mouse on
    different days can hold the same neurons.
  - Results (23 recordings, 15 mice; 379 somata and 547 dendrites with 10 transients or more,
    11,054 pairs):
    - The largest share of a dendrite's transients paired with those of any soma has two
      modes: below 0.3 in 347 dendrites and 0.8 or more in 72, with fewest between 0.5 and
      0.7 (37). The threshold of a half lies in that gap.
    - 132 dendrites (24 %) are given to 68 somata (18 %), in 21 recordings of 13 mice; 31
      somata have two to seven dendrites. For 129 of the 132 no second soma reaches a half.
      The rule passes in both halves of the recording separately in 106. Stage 1 had put 54
      in one unit. The paired onsets differ by a median of -0.009 s (dendrite minus soma)
      and their sizes are rank-correlated (median rho 0.45, positive in 118 of 129).
    - Closeness of two ROIs does not produce coincidence: of the 709 pairs whose outlines
      touch or lie within 2 pixels, 602 have fewer than a fifth of the dendrite's transients
      paired and 45 meet the rule. Of the 132 pairs, 58 are more than 10 pixels apart.
    - Of the dendrite's transients a median of 81 % are paired (10th to 90th percentile 57
      to 94 %), of the soma's 46 % (20 to 79 %).
    - Classes, pooled over the 132 pairs, with the 95 % interval of the bootstrap over mice
      and pairs: joint 39.3 % (34.8 to 45.2); detected in the soma with a rise below
      threshold in the dendrite 17.4 % (14.9 to 19.6); detected in the dendrite with a rise
      below threshold in the soma 9.4 % (6.2 to 12.6); soma only 29.7 % (21.9 to 36.6);
      dendrite only 4.3 % (3.1 to 5.8). Chosen in one half and counted in the other: 39.1,
      17.1, 9.4, 29.9 and 4.5 %. At random frames the soma trace rises by 3 SDs in 9 % of
      cases and the dendrite trace in 5 % (medians over pairs).
    - Of the soma's transients 45 % are joint, 20 % have a rise below threshold in the
      dendrite and 34 % none; of the dendrite's 74 %, 18 % and 8 %. Soma-only transients are
      small (median 10.7 noise SDs, against 23.5 for the joint ones); dendrite-only
      transients are smaller than the joint ones of the same dendrite by 3.5 SDs (2.3 to
      5.3; 105 pairs, 12 mice).
    - Tuning: two pairs have 15 dendrite-only transients while the mouse moves, and neither
      differs. Pooled over 49 pairs of 10 mice (185 dendrite-only transients), the distance
      between the head directions of dendrite-only and joint transients is 0.580, against
      0.577 (SD 0.019) with the class labels shuffled (p = 0.82); for place 0.673 against
      0.652 (SD 0.017; p = 0.25). The test cannot settle the question: with the
      dendrite-only transients at random times it gives p < 0.05 in 5 of 20 repeats for head
      direction and 4 of 20 for place. Of the 132 dendrites, 20 are tuned to head direction
      in stage 6; 8 of them, in 3 mice, have dendrite-only transients while the mouse moves
      (51). In those the dendrite-only transients lie at the preferred direction of the
      joint ones (alignment 0.185, against 0.125 with the labels shuffled and -0.26 to 0.17
      in the 20 repeats at random times).
    - Soma-only against joint transients, per soma over all its dendrites (68 somata, 13
      mice): 51 % of a soma's transients are joint with at least one dendrite (41 to 61),
      31 % are soma only in every one (23 to 41), and the soma-only ones are smaller by 19
      noise SDs (15 to 24). Pooled over 40 somata of 12 mice (608 soma-only transients while
      the mouse moves), head direction does not differ (distance 0.395 against 0.381, SD
      0.018, with the labels shuffled; p = 0.47; detected at random times in 7 of 20
      repeats). In the 7 tuned somata with such transients (102, 5 mice) the soma-only
      transients lie towards the preferred direction of the joint ones (alignment 0.155,
      against -0.14 to 0.10 at random times). Place differs: distance 0.521 against 0.471
      (SD 0.017; p = 0.004; 9 of 12 mice above their shuffles), about what transients at
      random times give (0.508; detected in 16 of 20). With the labels shuffled within
      thirds of transient size the difference in place is not shown (0.521 against 0.506,
      SD 0.015; p = 0.31), in a test that detects transients at random times in 2 of 20
      repeats. So soma-only transients are spread over the maze differently from joint
      ones, and whether that is more than a difference between small and large transients
      cannot be told.
    - The contact sheets were read on `docs/qc/qc-somadend.html` (about 60 of the 68 cards
      and three somata in the viewer; no score per pair). In the 45 pairs whose outlines
      touch, most dendrite ROIs are elongated and start at the edge of the soma; in the 58
      more than 10 pixels apart no process joining the two was seen in most. Eight somata
      have four to seven dendrites, five of them in the three recordings of mouse 1115465.

Amarasingham et al. 2012. "Conditional modeling and the jitter method of spike resampling."
Journal of Neurophysiology 107(2):517-531. doi:10.1152/jn.00633.2011

Francioni et al. 2019. "High and asymmetric somato-dendritic coupling of V1 layer 5 neurons
independent of visual stimulation and locomotion." eLife 8:e49145. doi:10.7554/eLife.49145

Beaulieu-Laroche et al. 2019. "Widespread and Highly Correlated Somato-dendritic Activity in
Cortical Layer 5 Neurons." Neuron 103(2):235-241.e4. doi:10.1016/j.neuron.2019.05.014

Voigts & Harnett 2020. "Somatic and dendritic encoding of spatial variables in retrosplenial
cortex differs during 2D navigation." Neuron 105:237-245. doi:10.1016/j.neuron.2019.10.016.
Code: <https://github.com/jvoigts/cell_labeling_bhv>

Keshavarzi et al. 2022. "Multisensory coding of angular head velocity in the retrosplenial
cortex." Neuron 110(3):532-543.e9. doi:10.1016/j.neuron.2021.10.031

Hardcastle et al. 2017. "A Multiplexed, Heterogeneous, and Adaptive Code for Navigation in
Medial Entorhinal Cortex." Neuron 94(2):375-387.e7. doi:10.1016/j.neuron.2017.03.025

## Record of the results

| Date | What was computed | Code | Checks |
| --- | --- | --- | --- |
| 2026-12-28 | all sections of the page from the re-run of stages 3 to 6 | `scripts/main_findings/` at that date | listed in the pull requests of that date |
| 2026-12-30 | tests over cells (hierarchical bootstrap) | pull requests 112 and 113 | junction outputs reproduced exactly |
| 2027-01-01 | soma and dendrite ROIs of one neuron: `somadend/pairs.py 6` (25 s), `somadend/events.py 6` (20 s), `somadend/qc_page.py`, then `build_qc_reports_html.py --reports somadend --data-dir <HM2P_ROOT>/results/qc/data` and `build.py` without `--from-results` (the new block read from `data/somadend.json`, every other block from the page); run on the Mac from a worktree with `HM2P_ROOT` set to the checkout that holds the data; outputs in `results/main-findings/somadend/` (`pairs.csv` 12,123 rows, `events.csv` 20,445, `pair-events.csv` 148, `soma-events.csv` 68, `summary.json`), `results/main-findings/data/somadend.json`, `results/qc/data/somadend.json` and `results/qc/assets/somadend/` | branch `feat/soma-dendrite-pairs` (on `ede29c2`) | 23 unit tests of `somadend_stats.py`, 5 of `hm2p.qc.somadend`; the first two scripts run first on two simulated recordings, where the simulated pair was found; the rule for a pair changed after the first run of `pairs.py` (`events.py` was run six times while the tests of tuning were added; the last run is the one recorded); the other 14 data blocks and the text of every other section of the main findings page compared before and after the build and found unchanged; both pages opened in a browser, no script errors |
| 2026-12-31 | four signals, control group, first looks; tuning to turning speed; cell types on every analysis; model of each cell with its section on the page | pull requests 114 to 117, 121, 122 | unit tests of the helper modules; the page opened in a browser after each build |
| 2026-12-31 | model of each cell again with the test over blocks of held-out time: `encoding/cells.py 8` (about 6 min), `cells_summary.py`, `shared.py 8` (about 3 min), `shared_summary.py`, `page_data.py`, `celltype/compare.py`, `build.py --from-results`, all run on the Mac | branch `fix/model-chance-test` | 0.5 to 5.8 % of the cells of another mouse pass; 26 unit tests of `encoding_stats.py`; page opened in a browser, no script errors |
| 2026-12-31 | properties of the cell bodies that need no behaviour (`celltype/basic.py`), peeks in the model (`encoding/peeks.py 8`), then `celltype/compare.py` and `build.py --from-results`, all run on the Mac | branch `feat/celltype-basic` | 8 unit tests of `celltype_stats.py`; the seven earlier rows of the calcium signal reproduced exactly from the new table; page opened in a browser, no script errors |
| 2026-12-31 | cell types compared without fibre type and with the cell-level test checked by shuffling the cell types over mice: `celltype/compare.py` (about 75 s), `tuning/groups.py`, `robust/summarise.py` (2 min), `encoding/cells_summary.py`, `shared_summary.py`, `page_data.py`, `turning/summarise.py`, `build.py --from-results`, all run on the Mac | branch `feat/celltype-basic` | 6 new unit tests of `cell_level.group_shuffle_check`; the page opened in a browser, no script errors, 189 rows in the table of every comparison; no mention of a comparison within fibre type left on the page except the note that it was used before |
| 2027-01-01 | head direction decoded from all ROIs of a recording: `decoding/decode.py 8` (about 6 min), `decoding/summarise.py` (about 30 s), run on the Mac; not on the page | branch `feat/hd-decoding` | 37 unit tests of `decoding_stats.py` on a simulated ring population; a first run of one recording; the first full run was repeated after frames in which the mouse moves and the reference of the most frequent heading were added |
| 2027-01-01 | section on population decoding added to the page: `decoding/summarise.py`, `decoding/page_data.py`, `build.py --from-results`, run on the Mac | branch `feat/hd-decoding` | page opened in a browser: no script errors, the section, its four tables, the key finding, the entry in the contents, the methods and the limits are there; a negative zero and two wordings corrected after reading it |
| 2027-01-01 | page built again after `main` with pull requests 124 and 125 (cell types over cells, population decoding) was merged into the branch of the soma and dendrite ROIs: `build.py` without `--from-results`, on the page of `main`, with the block `somadend` read from `data/somadend.json` | branch `feat/soma-dendrite-pairs`, merge of `main` at `afad1a4` | the 15 data blocks of the page of `main` unchanged; the text of every section unchanged but the executive summary (one more key finding, 17) and the limits and methods (one more item); page opened in a browser, no script errors |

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
7. `decoding/decode.py 8`, `decoding/summarise.py`, `decoding/page_data.py`, then
   `build.py --from-results`
8. `somadend/pairs.py`, `somadend/events.py` (which writes `data/somadend.json`), then
   `build.py --from-results`
9. for the page `docs/qc/qc-somadend.html`: `somadend/qc_page.py`, then
   `scripts/build_qc_reports_html.py --reports somadend`

The commands as they are typed, what each step reads that is easy to miss, and which results
of an earlier run are reused are in section 7 of [the runbook](../runbook.md).

`states/light_switch.py` also writes one row per region to `states/light-move-cells.csv`, and
`passes/compute.py` one row per cell, event and time window to `passes/cell-windows.csv`. The
tests over cells read these two tables and the per-cell tables of the other scripts.

These are analysis scripts around functions of `hm2p`, which have their own tests. Of the
scripts themselves only the helper modules have unit tests (`tests/scripts/test_main_findings_*.py`).
Nothing compares the numbers of a rebuilt page with the page in git.
