# Main findings report

[main-findings.html](main-findings.html) is an interactive page on the main findings of the
project as of 28 December 2026, with the tests over cells added on 30 December and the
comparison of the cell types on every analysis and the model of each cell added on
31 December, and the decoding of head direction, six analyses of the behaviour, the
tracking and the population, and the soma and dendrite ROIs of one neuron added on
1 January 2027 ("Record of the results" below). It is one self-contained file: open it in a
browser.

It starts with an executive summary (title, abstract, key findings in a table that can be sorted
by order, category, confidence, interest and how firm each one is, and a summary table of the differences between the two cell types) and has sections on the
injection sites, behaviour in the maze, movement syllables, exploration over the recordings of
a mouse, behaviour with the lights on and off, the sampling of heading and place, the
measurement error of head direction, activity with movement and light, tuning to head
direction and place, walls and junctions, a model of each cell, the decoding of head direction
from the population, calcium events, speed and tuning strength over all ROIs, the activity
shared between cell bodies, its timescales, the soma and
dendrite ROIs of one neuron, Penk+ against Penk⁻CamKII+ neurons, slice recordings and cell
shape. The last section lists limits and
methods. The abstract is a summary of this page, not of a paper.

## Data

The maze results come from the re-run of stages 3 to 6 with the DeepLabCut model
`dlc-20261227-hrnetw32-snap180`. The slice recordings, reconstructions and injection sites are
those of the reviews of 25 and 26 December ([patching review](../patching/),
[injection-sites.md](../../docs/injection-sites.md)). Methods and their sources are described in
[qc-reports.md](../../docs/qc-reports.md), [stats-strategy.md](../../docs/stats-strategy.md),
[maze-route.md](../../docs/maze-route.md) and [calcium-transients.md](../../docs/calcium-transients.md).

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
`scripts/main_findings/cell_level.py`; see [stats-strategy.md](../../docs/stats-strategy.md)). The
number of mice that show an effect is given beside each result.

Rules of 1 January 2027 for every analysis of activity:

- **Unit:** the ROI, with mice and then ROIs resampled. Comparisons of Penk+ and
  Penk⁻CamKII+ included. Behaviour has no ROIs: recordings within mice are resampled.
- **Which ROIs:** counted cell bodies, counted dendrites and rejected ROIs with cell-like calcium
  events together, one ROI per cell (below), then each kind, unless the question is about one
  kind (for example the coupling of soma and dendrite).
- **Which signals:** calcium events, dF/F0, deconvolved dF/F0 and spikes, always all four. A
  result need not hold in all four; where they disagree, that is stated.
- **No rejected ROIs as a control.** The controls are made from the recorded cells themselves:
  [stats-strategy.md](../../docs/stats-strategy.md), section "Controls".

Rule of 2 January 2027, **one ROI per cell**: of all ROIs that may be one cell exactly one stays,
a soma before a dendrite and a dendrite before a rejected ROI with cell-like events. This holds
for two outlines of one soma, for a soma with its dendrites and processes, and for several
dendrites or processes of a neuron whose soma is not in the image. Until that day all 393 somata,
616 dendrites and 992 cell-like ROIs (2,001) were counted.

- The criteria are in `roi_set_stats.py`: transients that start together (half or more of those
  of the ROI with fewer, more than in any of 1,000 surrogates with jittered onsets), or half of
  the pixels of the smaller ROI shared. They are wider than those of `somadend/`, because here an
  ROI is left out when in doubt. Two somata are taken for one only if they also share a quarter of
  the pixels of the smaller one.
- `roi_set/compute.py` compares every pair of ROIs of each of the 26 recordings and writes
  `roi-set/rois.csv`. `roi_groups.read_groups` reads that table and labels the ROIs that do not
  stay `same_cell`; every script takes its ROIs from there. It stops without the table, or when
  the table is not of the `sync.h5` at hand. `somadend/` asks for the ROIs before the reduction
  (`one_per_cell=False`), because which ROIs belong together is its question.
- **Run of 2 January 2027** (26 recordings, 11 s). In the 23 recordings of the analysis 1,368 of
  2,001 ROIs stay: 391 of 393 somata, 366 of 616 dendrites, 611 of 992 cell-like ROIs. Of the
  250 dendrites that go, 164 go for a soma and 86 for another dendrite; of the 381 cell-like
  ROIs 203 go for a soma, 116 for a dendrite and 62 for another cell-like ROI.
- **How often the criteria err.** Somata more than 30 µm apart cannot be one cell: 2 of 2,923
  such pairs meet the criteria, 1 % of the somata. Pieces of somata that stage 1 leaves out are
  one cell: 14 of 17 meet them. The limit of half of the transients was kept: with 0.4 the two
  figures are 2.3 % and 16 of 17, with 0.6 they are 0 % and 13 of 17 (`roi-set/sweep.csv`).
- **Correlated traces are not a criterion** (decision of 2 January 2027). In the first run a
  correlation of the dF/F0 of 0.7 or more in bins of 1 s was enough as well. 492 linked pairs met
  that criterion alone. Where both ROIs of such a pair had ten or more transients a median of
  24 % coincided, and in the four recordings with most of these pairs the correlation was as high
  outside the transients (0.73 to 0.88): a slow signal shared by ROIs, not the activity of one
  cell. With it 1,255 ROIs would stay (391, 360 and 504). ROIs that share this signal are still
  not independent of each other in dF/F0.
- **Somata that may be one soma.** 271 pairs of somata have their centres within 15 µm; all with
  outlines no more than 3 pixels apart (195 of them) were looked at.
  Nine further pairs meet the criteria but hardly overlap: six are neighbours that touch, each
  with transients that the other does not have, whose signals leak into each other, and three are
  23 to 75 µm apart. Two pairs overlap by 36 % and are linked (ROIs 7 and 22 of
  20211102_15_11_34_1115465, 7 and 29 of 20220601_13_53_18_1117217). The limit of a quarter was
  set after this inspection; the known pieces share 27 % or more. FISSA does not hide
  duplicates: at transients that only one of two touching somata has after FISSA, the raw
  fluorescence of the other (less 0.7 times its surround) does not rise (99th percentile over
  pairs: 1 to 7 % of its rise at its own transients).
- In the excluded recording 20221117_13_20_31_1118317 ROIs 28 and 52 are two outlines of one
  soma that neither stage 1 nor this set finds (4 % of the pixels shared, 0 and 2 transients).
- **Duplicate somata in the pipeline.** The place for them is `pieces_of_soma` in
  `hm2p.extraction.roi_flags` (stage 1), which leaves out 17 pieces in these recordings. It
  misses ROI 22 of 20211102_15_11_34_1115465 because the traces correlate at 0.496 and
  `PIECE_MIN_CORR` is 0.5. With 0.45 the rule gives ROI 22 as well and is otherwise unchanged in
  all 26 recordings (worked out with the functions of stage 1, nothing written). Not changed:
  it would mean writing `roi_keep` again in `ca.h5` and `sync.h5` for one ROI that this set
  already leaves out.
- `roi_set/soma_pairs.py` draws the pairs of somata that may be one soma, to be judged by eye.
- `build.py` stops when a section that counts all kinds of ROI was computed on another set.
- Recordings of one mouse on different days can hold the same cells. This is not looked at; the
  bootstrap over mice takes the ROIs of a mouse as dependent.

The numbers in the entries below and in the record were computed before this rule, on all 2,001
ROIs, unless they say otherwise. The page has the numbers of the run with one ROI per cell
(2 January 2027, record below).

**What that run changed.** Cell bodies are 391 instead of 393, so results on cell bodies alone
hardly move. With all kinds of ROI together no result with p < 0.05 changed its sign in
`responses/`; of its 979 tests with p < 0.001 one is no longer below 0.05 (a test on dendrites).
Statements of the page that were revised:

- *Head direction in the dark.* Fewer ROIs are still tuned with the lights off in all four
  signals (5 to 7 points, p = 0.006 to 0.015). With equal numbers of events the difference in mean
  vector length is no longer shown (0.018, −0.006 to 0.046, p = 0.14, 400 ROIs; before 0.023,
  p = 0.021, 633 ROIs). The finding "Tuning to head direction is weaker in the dark" is now "Fewer
  ROIs are tuned to head direction in the dark".
- *Place maps in light and darkness.* That a map from the other light predicts events less well
  is no longer shown (0.027 bits per event, −0.004 to 0.067, p = 0.088; before p = 0.019).
- *Peeks.* The agreement of peeks with entries of the same arm holds in dF/F0 (0.15, 0.08 to 0.25;
  13 of 13 mice), deconvolved signal and spike rate. With the movement of the image regressed out
  it remains in dF/F0 only (the other two p = 0.056 and 0.061), and it is not shown in dendrites
  (0.06, p = 0.32; before 0.12, p = 0.034).
- *Decoding of head direction.* The gain over shifted heading is as before (11.3°, 23 of 23
  recordings) with a median of 57 ROIs instead of 77. That ten cell bodies decode better than ten
  dendrites is no longer shown (2.9°, −1.1 to 6.5°). A decoder fitted in the dark and tested in the
  light is 2.7° worse on moving frames (0.6 to 8.3°, p = 0.006; before 4.3°, −1.2 to 7.9°); the
  other three comparisons between the lights show no cost.
- *Cell types.* Nothing is left after correction, as before. The difference in `m_cross_light`
  (p = 0.046 before) is gone (p = 0.18).

The analyses made before 1 January do not all meet these rules; what each lacks is in the table
of the section "Exploratory analyses" and in "Review of 1 January 2027" below it. Until they are
computed again, their comparisons of cell bodies with control regions, and of behaviour, have one
value per mouse.

`celltype/compare.py` compares the two cell types on the main measures of every analysis, those
on the page and the exploratory analyses below, from the per-cell tables the other scripts have written.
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

## Exploratory analyses

An analysis is called exploratory here (until 1 January 2027: "first look") when it has been made
once, on the 23 recordings, with its question, settings and the measure that is reported chosen
on the same data. Its p values do not count the alternatives that were tried. Three steps take
an analysis from there to a result:

1. **Same rules for all.** ROI-level tests on all ROIs, one per cell, in the four signals, with controls
   made from the recorded cells ("Unit of analysis" above).
2. **Repeat with everything fixed.** One measure and one set of settings written down first, then
   tested in data that did not serve to choose them. Within the present data: five mice (3 Penk+,
   2 Penk⁻CamKII+) have two or three recordings, 13 in all. The first recording of each of the
   15 mice can serve for the choice and the 8 later recordings for the repeat; or odd and even
   light cycles of every recording.
3. **New recordings**, for anything that is to be stated as confirmed, and for every
   comparison of the cell types, which rests on 4 Penk⁻CamKII+ mice.

| Analysis | On the page | What step 1 still needs |
| --- | --- | --- |
| `encoding/` model of each cell | yes | cell bodies only, spikes and events: fit dendrites and cell-like ROIs, and deconvolved dF/F0; dF/F0 needs another error model, because the Poisson model takes no negative values |
| `decoding/` head direction from the population | yes | all ROIs are in; the references (heading shifted in time, other mouse, light, still frames) exist for spikes only; the test is over recordings, because the error belongs to a population |
| `population/` shared activity | yes | cell bodies and spikes only, compared with rejected ROIs; first numbers for all ROIs and signals are in `responses/` (pairwise correlation) |
| `timescales/` | yes | cell bodies only, spikes and event onsets |
| `exposure/`, `darkness/`, `sampling/`, `hd_precision/`, `strategy/` | yes | nothing: behaviour only |
| `junctions/` activity at the junctions of the maze | yes | nothing: all ROIs, all four signals, control with the behaviour of another mouse; a code spread over many neurons was not tested |
| `somadend/` soma and dendrite of one neuron | yes | events only; the coincidence test needs an equivalent for the continuous signals |
| `turning/` tuning to turning speed | no | a value for all ROIs together is in `responses/`; control with the behaviour of another mouse |
| `neighbours/`, `frames/`, `egocentric/` | no | all ROIs and signals are computed, but compared with all rejected ROIs, the cell-like ones included: group again, replace the control |
| `passes/past_summary.py` activity by the arm the mouse came from | no | cell bodies only |
| `tuning/preferred_direction.py` | no | cell-like ROIs, dF/F0 and deconvolved dF/F0; `responses/tuning.py` has a version for all |

Each analysis reads only the local files. For those on the page, a `page_data.py` (for
`somadend/`, `events.py`) gathers the numbers into a file under `data/`, and the build stops if
they no longer support the text of the section. The entries of the six analyses from
`exposure/` to `population/` were written on their own branches before the page was assembled:
where one says that its section is not on the page yet, that describes its branch at the time,
and "Changing the page" below says how the sections are built.

### Review of 1 January 2027

Every analysis was read for its unit, the ROIs it counts and the signals it tests. No neural
section of the page as it stood met all three rules in what it quotes.

| Section of the page | Unit | ROIs | Signals | To meet the rules |
| --- | --- | --- | --- | --- |
| Movement and light | ROI within cells; per mouse against rejected ROIs | cell bodies | all four | summary only: `robust/activity.csv` holds all ROIs |
| Head direction and place | shares per mouse against rejected ROIs | cell bodies, dendrites in part | events first, others in the checks | summary only; bits per event in the other light: cell-like ROIs to be computed |
| Walls and junctions | per mouse | cell bodies | spikes | compute again |
| Model of each cell | ROI | cell bodies | events, spikes | compute again |
| Population decoding | recording | all three kinds | spikes; others in part | references in the other signals to be computed |
| Shared activity | recording | cell bodies | spikes | compute again |
| Timescales | ROI | cell bodies | spikes, event onsets | compute again |
| Soma and dendrite | pairs of ROIs | as the question asks | events | see above |
| Penk+ against the rest | ROI | cell bodies | all four for activity, tuning and turning; one or two for the others | partly summary, partly compute again |

`responses/` (entry after the next) gives movement, light, tuning, maps and turning for all ROIs in all
four signals, from the stored tables where they hold them.

- `strategy/` (2 January 2027): how do the mice explore the maze: are choices at junctions random
  or biased, do they return to a home base, retrace their steps, search systematically, hesitate?
  Behaviour only: 6,552 junction passes and 13,437 moves in 25 recordings of 15 mice (11 Penk+, 4
  Penk⁻CamKII+). One value per recording, bootstrap over mice and then recordings; 413 tests in 5
  families, exploratory. Helpers in `strategy_stats.py`. `routes.py` derives the route from
  `kinematics.h5` and stops if it differs from `behaviour.json`; `choices.py` fits conditional
  logit models of the next arm, scored on mice or light cycles left out; `homebase.py` compares
  the square with most time in one half of a recording with the other half, other mice and other
  recordings; `sequences.py` compares the route with simulated walks without memory (random; the
  rates of each kind of step; the recording's own step probabilities, 100 walks each);
  `deliberation.py` takes pauses, head movement and peeks; `tests.py` tests all of it.
  Results, difference and 95 % interval:
  - Choices are close to a random walk that rarely turns back: 1.585 bits per choice for a random
    walk, 1.275 with the rate of turning back, 1.194 with the rate of each kind of step. Turn,
    place, time since the last visit and the previous turn add 0.0035 bits (−0.0011 to 0.0075).
    The left-right bias of a recording in odd light cycles does not predict that in even ones
    (rank correlation 0.29, p = 0.18). Turns do not alternate (50 %).
  - Light: coming along the right side of the maze mice turn in towards the centre in 57 % of
    passes with the lights on and 36 % in the dark (+22 points, 15 to 29, 14 of 14 mice, q =
    0.004), without the first light cycle +20, over the whole lit minute and in all three
    orientations of the maze in the image; on the left side +9 (−2 to 20). It fits the extra
    time on the right in the dark (`responses/behaviour.py`); how much of it was not measured. At a corner they turn back
    without entering a dead end in 21 against 12 % (+9, 5 to 13, 14 of 15 mice).
  - Retracing: after a dead end the way back is taken 7 points (5 to 10) less often than in the
    own walk at the first junction, 5 points less at the second, no less from the third on. Dead
    ends entered 4 to 10 entries ago are not avoided, and triplets of dead ends do not repeat.
  - Home base: the square with most time in the first half holds 43 % of the time of its kind of
    square in the second half (30 % by chance, p = 0.014; recordings with tether periods marked
    p = 0.056). Excursions from it do not grow and the way back is not faster.
  - After a peek into an arm ahead that arm is taken in 19 % of cases (28 % of the passes that go
    ahead, 50 % without a peek, 14 of 15 mice). Pauses rise by 13 points from the first to the
    last third of a recording.
  - Cell types: 2 of 112 measures with p < 0.05, smallest q 0.99.
  - Not settled: what the mice see on the right side of the maze; whether the tether sets the
    preferred place in the 10 recordings without marked tether periods.
- `junctions/` (2 January 2027): do the neurons show what `strategy/` found in the behaviour: the
  effect of light at the right side junction, peeks, and the avoidance of the way the mouse came?
  2,001 ROIs in 23 recordings of 15 mice, all four signals, hierarchical bootstrap over ROIs;
  exploratory. Helpers in `junction_stats.py`. `activity.py` measures activity before, at and
  after every pass and every crossing of the head into an arm, compares two kinds of trial within
  the same junction, arm of origin and light condition, and repeats it with the behaviour
  regressed out (speed, turning, head direction with four harmonics, movement state, at 0, 0.5, 1
  and 2 s), with the movement of the image regressed out as well, and with the behaviour of
  another mouse; `tests.py` tests it over ROIs. Results, estimate and 95 % interval, behaviour
  regressed out:
  - Peeks: the difference in activity between the two arms ahead is alike in entries and in peeks.
    Product of the two differences in units of the variance between trials: dF/F0 0.17 (0.10 to
    0.25; 13 of 13 mice), deconvolved 0.14, spike rate 0.16, calcium events 0.05 (p = 0.13);
    between two halves of the entries 0.11 to 0.17; with the behaviour of another mouse −0.04 to
    −0.03. In the
    peeks after which the mouse left by another arm 0.24, 0.20 and 0.15 (spike rate there not above
    the control, p = 0.20). Once the head is back 0.16 in dF/F0 (0.03 to 0.36), 0.07
    and 0.04 in the other two, above the control in none. Mean activity does not differ between
    peeks and entries.
  - The way the mouse had come: two passes with the same movement at the first junction after a
    dead end, entered before by the one or the other arm. 5 to 8 % of ROIs tell them apart, 4 to
    6 % with the behaviour of another mouse: no trace found in single ROIs.
  - The arm taken: 0.5 to 1.5 s after the junction 13 % of ROIs differ in dF/F0, 11 % in the
    deconvolved signal and 9 % in spike rate, against 4 to 5 % with the behaviour of another
    mouse, with the lights on and off alike. In the second before the junction 5 to 6 %, no more
    than the control.
  - Light: activity is higher with the lights on at every junction, no more and no less at the
    right side junction than at the left. Over all squares the rise is smaller on the right half
    (dF/F0 −0.030 SD, p < 0.001), but not demonstrably without the first 20 s after each switch
    (−0.019 SD, p = 0.28).
  - Cell types: in dF/F0 21 % of Penk⁻CamKII+ and 10 % of Penk+ ROIs differ by the arm taken
    (p < 0.001), but the recordings hold 278 and 152 passes (medians). With 60 passes from every
    recording 8 and 7 % (p = 0.17). Of 536
    measures 47 have p < 0.05, smallest q 0.08.
  - Two traps. Regressing behaviour out of calcium events leaves the prediction, with its sign
    turned, in the many trials without an event, and with it differences between arms: 12 % of
    ROIs pass with the behaviour of another mouse. And the share of ROIs that pass grows with the
    number of trials, so cell types are to be compared with equal numbers.
- `responses/`: how do calcium events, activity and tuning change with light and movement, in
  which ROIs, and do the cell types differ? 2,001 ROIs (393 cell bodies, 616 dendrites, 992
  cell-like rejected ROIs) in 23 recordings of 15 mice, all four signals, hierarchical bootstrap
  over ROIs. Settings and code: `events.py`, `speed.py`, `tuning.py`, `conditions.py`,
  `behaviour.py`, `controls.py`; tests in `roi_tests.py` (447 measures, 3,210 tests). Results,
  estimate and 95 % interval:
  - Events are 1.56 (1.39 to 1.69) times as frequent with the lights on and 3.4 (2.6 to 4.1)
    times during movement. Peak 3 % larger with the lights on; rise time, half-decay time and
    width unchanged.
  - Activity rises at the start of movement and falls at its stop in all four signals. During
    movement 15 to 24 % of ROIs rise further with speed (2.5 % by chance).
  - 15 to 22 % of ROIs are tuned to head direction and 20 to 27 % to place; 5 to 6 % pass with
    the behaviour of another mouse. In the dark 5 to 8 percentage points fewer are tuned to head
    direction, in all four signals; no consistent change for place.
  - Penk+ against Penk⁻CamKII+: 32 of 312 tests have p < 0.05, smallest q 0.17. Fewer Penk+
    ROIs rise with angular head velocity in three of four signals (spike rate 19 % against 29 %).
  - Behaviour, 25 recordings: in the dark the mice are still for 42 % of the time against 36 %,
    rest longer, and spend 46 % against 40 % of the time on the right of the maze (not
    explained).
  - Controls in place of rejected ROIs: movement of the image regressed out, behaviour of another
    mouse, downward events, raw trace at the switch of the lights
    ([docs/stats-strategy.md](../../docs/stats-strategy.md), "Controls").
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
  - `qc_page.py` collects the data of the page `reports/qc/qc-somadend.html`: for every soma
    with a dendrite the crop of the Suite2p enhanced mean image and maximum projection with
    the ROI outlines (`hm2p.qc.somadend`), and the traces and classed transients.
    `events.py` also writes `data/somadend.json`, from which `build.py` makes the section
    "Soma and dendrite" of the main findings page and one row of its key findings.
  - Limits: both ROIs lie in one image plane, so only dendrites that run in the plane of
    their soma can be found, and a dendrite ROI can hold signal of other processes. Timing
    alone does not show that two ROIs are one neuron, and no anatomical check has been made.
    A pair can only be found if most of the dendrite's transients coincide with the soma's,
    so the share of dendrite-only transients is that of dendrites chosen for having few. The
    distances are in pixels of the image, 0.5 µm wide and 0.707 µm high
    (`population/pixel-size.csv`; half of that in the two recordings of 1114356 at twice the
    zoom), so 10 pixels are 5 to 7 µm and 30 pixels 15 to 21 µm. Recordings of one mouse on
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
    - The contact sheets were read on `reports/qc/qc-somadend.html` (about 60 of the 68 cards
      and two somata in the viewer; no score per pair). In the 45 pairs whose outlines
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

- `exposure/` (1 January 2027): exploration of the maze over the recordings of a mouse, within
  a recording, and in the two cell types at the first recording. It is a description and not a
  test of an effect of exposure: five mice were recorded more than once. `exposure/compute.py`
  reads the route and the junction passes in `behaviour/behaviour.json` (so
  `behaviour/compute.py` has to have run) and `metadata/imaging/experiments.csv`, creates
  `results/main-findings/exposure/` and writes `recordings.csv` (one row per recording),
  `junctions.csv` (choices per recording and junction), `courses.csv` and `courses.png` (the
  measures by order of recording) and `summary.json`. Helpers in `exposure_stats.py`, with unit
  tests.
  - **Recordings.** 25 recordings of 15 mice (11 Penk+, 4 Penk⁻CamKII+): the 23 used for
    imaging and the two left out for imaging quality alone (`20211028_10_22_38_1114356`,
    `20220804_13_52_02_1117646`); not `20221117_13_20_31_1118317`, in which the mouse stayed on
    one side of the maze. Five mice have two to four recordings (1114356, 1115465, 1116663,
    1117217, 1117646), 2.5 h to 34 days apart; ten have one.
  - **Order of recording is not the number of the exposure.** The recordings of a mouse are
    ordered by date (`hm2p.qc.behaviour.exposure_order`). Of the 15 first recordings, five are
    known to be the first exposure to the maze (Penk+ 1115816, 1116663, 1118023; Penk⁻CamKII+
    1117217, 1118213; for 1117217 the sheet has the "1" on the recording of 1 June 2022, the
    first exposure was 31 May), four are the second or third maze session by the sheet
    (1114353, 1114356, 1115464, 1118320, all Penk+) and six are not known.
  - **Measures**, over the first 25 min of each recording (the recordings last 25 to 61.5 min).
    Time is minutes of route (`hm2p.maze.route`, peeks removed), which leaves out the frames
    marked `bad_behav`: 10 to 25 min of route per recording, fewer than 20 in five. Squares
    visited, of 23; minutes until 12 and until 21 squares had been entered, censored at the
    minutes of route when not reached; moves between squares and entries of a dead end per
    minute; the share of entries of a dead end followed by another entry of the same dead end
    within 60 s of leaving it, whatever is visited between (entries with less than 60 s of
    unbroken route after them are left out); the share of entries that are into the dead end
    entered before, which does not depend on how fast the mouse moves; directness between two
    different dead ends entered one after the other (shortest path through the maze divided by
    the moves made; it would measure learning only if the dead ends had value for the mouse);
    the share of junction passes that leave by the arm they came in by; and two entropies of
    the arm out, given the junction and the arm in, and given the junction alone (the
    transitions at the junction squares; elsewhere the maze fixes the transition). The
    estimate of an entropy falls with the number of passes, so both are computed in 58 passes
    drawn without replacement 200 times, the number of the recording with the fewest, and set
    against a random walk on the maze graph at the same passes
    (`exposure_stats.equalised_entropy`; estimator of `hm2p.maze.route_measures.entropy_bits`,
    references in [maze-route.md](../../docs/maze-route.md)). At 58 passes both are well below their
    values in a whole recording, so they are read against the random walk and against each
    other only.
  - **Each recording.** All 23 squares were visited in 20 of 25 recordings (20 to 22 in the
    others). 12 squares had been entered after a median 0.56 min of route (0.14 to 7.8) and 21
    squares after 2.3 min (1.0 to 18.4; not reached in two: 1117646 on 2 August 2022, 20
    squares in 16.6 min of route, "Restricted by tether" in the sheet, and the fourth recording
    of 1114356, 20 squares in 25 min). Moves between squares 18.5 per min (4.6 to 42.8),
    dead-end entries 2.8 per min (1.1 to 6.8). 38 % of dead-end entries (13 to 69 %) were
    followed by a return to the same dead end within 60 s; in 6 % (0 to 17 %) the dead end
    entered was the one entered before. Directness 0.84 (0.68 to 1.0). The mouse went back by
    the arm it came in by in 6.5 % of junction passes (2.2 to 9.2 %; over all 5,548 passes
    9.8 % at the four corner junctions, 3.7 % at the two side junctions, 2.3 % at the centre).
    Entropy of the arm out given the junction 1.53 bits (1.47 to 1.65) against 1.54 (1.52 to
    1.56) for the random walk: taken junction by junction, without the arm in, the transitions
    are not distinguishable from a random walk. Given the junction and the arm in 0.88 bits
    (0.71 to 0.96) against 1.22 (1.18 to 1.28), lower than the random walk in every recording,
    which is the rarity of going back.
  - **Over the recordings of a mouse** (five mice, first against last recording, 2 to 38 days
    apart). No measure changed in the same direction in all five mice. Moves per minute were
    lower in the last recording in four (1114356 11.2 to 4.6; 1115465 11.5 to 7.2; 1116663
    23.2 to 22.2; 1117646 13.3 to 8.8) and higher in one (1117217 21.4 to 23.2); median change
    −4.3 per min. The time to 21 squares was longer in three (1114356 2.9 to more than 25 min;
    1115465 5.9 to 16.0; 1117217 1.1 to 2.1) and shorter in two (1116663 2.3 to 1.3; 1117646
    more than 16.6 to 12.5). Squares visited: more in two, fewer in one, the same in two.
    Every other measure went up in two or three mice and down in the others. Recordings
    between the first and the last do not lie between them: 1117646 made 41.5 moves per min in
    its second recording and 8.8 in its third, 2.5 h later, nearly the whole range over the
    mice at their first recording (10.1 to 42.8).
    Between mice, 21 squares were reached in 1.1 to 2.3 min at the five known first exposures
    and in 2.3 to 7.0 min in the four first recordings that were a second or third session;
    these are different mice, three of the four recorded in 2021, and the comparison was not
    planned.
  - **Within a recording** (last third minus first third, thirds as on the page, about 10 min
    each; mean over recordings with mice and then recordings resampled, `cell_level.cell_test`;
    15 mice, 25 recordings). Moves per minute fell by 10.1 (95 % interval 6.4 to 15.4; medians
    over mice 25.3 and 14.6), in 15 of 15 mice. Dead-end entries fell by 1.7 per min (1.1 to
    2.4), in 14 of 15. Squares visited in a third fell by 2.5 (0.7 to 4.6; fewer in 9 mice,
    more in 2). Returns to the same dead end within 60 s fell by 0.15 of the entries (0.04 to
    0.25; lower in 11 of 14 mice, 20 recordings with five or more entries in both thirds),
    while entries into the dead end entered before rose by 0.08 (0.01 to 0.17; higher in 10 of
    14, lower in 1): fewer returns fall within 60 s because the mouse moves more slowly, not
    because it returns less. That rise is largest in 1118023 (0.02 to 0.67), whose sheet notes
    a tether that became more restrictive after 20 min. Going back at a junction rose by 0.032
    of the passes (0.008 to 0.059; higher in 11 of 15). Directness (−0.012; −0.056 to 0.035)
    and the entropies (given junction and arm in 0.002, −0.08 to 0.11; given the junction
    0.04, −0.001 to 0.09; 18 recordings of 14 mice with 30 passes in both thirds, each at the
    smaller number of the two) did not change.
  - **The two set beside each other.** The fall of locomotion and of dead-end entries within a
    recording is present in every mouse and is larger (10 moves per min between thirds about
    20 min apart) than the change from the first to the last recording of a mouse (median 4.3
    per min, one of five mice in the other direction). The data show a change over the time
    in a session and no consistent change over sessions. The thirds of a recording differ in
    tiredness and in the pull of the fibre as well as in time spent in the maze, and the last
    third has less route where periods are marked (`bad_behav`).
  - **Cell types.** At the first recording, 11 Penk+ against 4 Penk⁻CamKII+ mice, exact
    permutation of the cell type over mice (`mouse_level.stratified_permutation`): no measure
    separates them. Cliff's delta lies between −0.32 and 0.41 over the eleven measures and p
    between 0.28 and 1.0, not corrected. Medians, Penk+ and Penk⁻CamKII+: moves 18.5 and 23.2
    per min; time to 21 squares 2.3 and 1.2 min; dead-end entries 3.2 and 3.2 per min; going
    back 6.6 and 6.3 % of passes. The four first recordings known to be a later session are
    all of Penk+ mice, so cell type and exposure are not separated here, and with four mice in
    one group only a near-complete separation could have shown. At a known first exposure, 3
    Penk+ (1115816, 1116663, 1118023) against 2 Penk⁻CamKII+ mice (1117217, 1118213), no test
    (the smallest two-sided p of a rank test is 0.2): all five visited all 23 squares; time to
    21 squares 2.3, 2.3 and 1.2 min against 1.1 and 1.3; moves 15.7, 23.2 and 32.7 per min
    against 21.4 and 32.8; dead-end entries 2.9, 4.0 and 3.2 per min against 3.8 and 5.1;
    returns within 60 s 0.33, 0.69 and 0.35 against 0.38 and 0.36.
  - **Tether.** `bad_behav_times` gives periods in 7 of the 25 recordings (2.5 to 15 of the
    first 25 min), is "?" in 10, where the periods in which the mouse was held by the tether
    are not marked, and is empty in 8. The sheet notes restriction by the tether in four
    recordings (1115465 on 28 October 2021, 1117646 on 2 August 2022, 1117788, 1118023).
    Squares visited, the times to 12 and 21 squares and the dead-end measures reflect the
    reach the tether allowed as well as exploration. Four of the five mice recorded more than
    once differ in this between their first and last recording: 1115465, 1116663 and 1117646
    have 6.8 to 8.3 min marked in the first and "?" or nothing in the later ones, and 1117217
    has "?" in the first, its known first exposure, and 2.5 min marked in the last; 1114356 has
    "?" in all four. 1117646 was also recorded with another fibre type from its second
    recording on. `recordings.csv` has the columns `bad_times`, `bad_min` and `tether_note`,
    the other two tables `bad_times`, and the figure marks all three.
  - **Choices made in the analysis**, none of them decided by Tristan; each can be changed in
    `exposure/compute.py`.
    - The thirds are those of the whole recording, as on the page (about 10 min each, 20.5 min
      in the recording of double length), not thirds of the first 25 min. This lets the script
      check its values against the block measures of `behaviour.json`.
    - A return to a dead end within 60 s counts whatever the mouse visits between, the other
      dead end of the same corner included. Because that share falls when the mouse moves more
      slowly, the share of entries into the dead end entered before was added after the first
      run; it does not depend on speed.
    - Moves between squares per minute was added to the measures of the brief, because the
      measures per minute scale with locomotion.
    - A share of fewer than five entries, pairs or passes is not given. This was added after
      the first run, in which the last third of `20211028_10_22_38_1114356` had one junction
      pass and a share of going back of 1. It changes no value of the first 25 min.
    - The change within a recording is the mean over recordings; with the median the interval
      of squares visited is not usable, because many recordings have a change of exactly zero.
  - **What the number of mice does not allow.** Any statement about a change with exposure:
    five mice, of which two start at a known first exposure, one at its third session and two
    at an unknown one, with intervals of hours to weeks. A Spearman correlation over three
    recordings can only take the values ±0.5 and ±1, and a signed-rank test over five mice
    cannot go below a two-sided p of 0.0625; neither is given. Whether the cell types differ
    at first exposure: three against two mice.
  - **For the page.** The page is not changed on this branch. `exposure/page_data.py` gathers
    what the section needs into `results/main-findings/data/exposure.json`, from the four
    tables of `exposure/compute.py`; the names in brackets below are its keys. The section is
    a first look and should be marked as one. `exposure/page_section.py` holds the section as
    a function, `section(J)`, for `build.py` to call with the content of that file: it returns
    the HTML of the section (the text below and five tables, no charts), one sentence for the
    finding "Mice slow down as a recording goes on", two entries for the list of limits and
    one row for the table of the cell types, and it stops the build when a conclusion stated
    in the text no longer holds. It has unit tests on a made-up dict
    (`tests/scripts/test_main_findings_exposure_page_section.py`) and has not been called on
    the real file on this branch. The charts listed below are the specification for a later
    step.
    - *Place and heading.* Part of the section on behaviour, after the thirds of a recording
      and the lights: "Exploration slows within a recording; over the recordings of a mouse it
      shows no consistent change (five mice)".
    - *Text.*
      1. How a mouse covers the maze was described in the first 25 min [`window_min`] of each
         of 25 recordings of 15 mice (11 Penk+, 4 Penk⁻CamKII+) [`n`]: the recordings used for
         imaging and 2 left out for the quality of the imaging alone
         [`n.excluded_for_imaging`]. Time is counted as minutes of route, which leaves out the
         periods marked as bad behaviour. All 23 squares [`n_squares`] were visited in 20 of
         the 25 recordings [`all_squares`], and 21 squares had been entered after a median of
         2.3 min (1.0 to 18.4; not reached in 2) [`each.min_to_90`: `median`, `min`,
         `max_reached`, `not_reached`]. A mouse made 18.5 moves between squares per minute (4.6
         to 42.8) [`each.moves_per_min`] and entered a dead end 2.8 times per minute (1.1 to
         6.8) [`each.dead_entries_per_min`]; 38 % of these entries (13 to 69 %)
         [`each.return_share`] were followed by a return to the same dead end within 60 s
         [`return_s`]. At a junction it went back by the arm it came in by in 6.5 % of passes
         (2.2 to 9.2 %) [`each.back_share`].
      2. Taken junction by junction, without the arm the mouse came in by, the arm out is as
         uncertain as in a random walk on the maze graph: 1.53 against 1.54 bits
         [`each.junction_entropy.median`, `.walk.median`], both estimated in 58 passes per
         recording [`passes_per_entropy`]. Given the arm in as well, the entropy is below that
         of the random walk in all 25 recordings [`each.choice_entropy.below_walk`], 0.88
         against 1.22 bits [`.median`, `.walk.median`], which is the rarity of going back.
      3. Within a recording exploration slows. From the first to the last third, about 10 min
         each [`within.third_min.median`], moves between squares fell by 10.1 per minute (95 %
         interval 6.4 to 15.4; in 15 of 15 mice) and dead-end entries by 1.7 per minute (1.1
         to 2.4; in 14 of 15). Returns to the same dead end within 60 s fell by 0.15 of the
         entries (0.04 to 0.25; in 11 of 14 mice), while entries into the dead end the mouse
         had just left rose by 0.08 (0.01 to 0.17; in 10 of 14): fewer returns fall within
         60 s because the mouse moves more slowly, not because it returns less. Going back at
         a junction rose by 0.03 of the passes (0.01 to 0.06; in 11 of 15). Directness between
         dead ends and the entropy of the choices did not change. [`within.rows`, one row per
         measure: `change`, `lo`, `hi`, `mice_down`, `mice_up`, `n_mice`, `n_recordings`, `p`;
         the test is in `within.test`]
      4. Five mice [`n.recorded_more_than_once`] were recorded two to four times, 2.5 h to 34
         days apart [`courses.gap_hours_min`, `courses.gap_days_max`]. From the first to the
         last recording no measure changed in the same direction in all five. Moves per minute
         were lower in the last recording in 4 of 5 (median change −4.3 per minute), and the
         time to 21 squares was longer in 3 and shorter in 2 [`courses.direction`: `down`,
         `up`, `median_change`]. Two recordings of one mouse can differ as much as two mice:
         one mouse made 41.5 and 8.8 moves per minute in two recordings 2.5 h apart
         [`recordings`, 1117646, order 2 and 3]. This is a description without a test
         [`courses.descriptive`]. Only 2 of the five mice were recorded from their first
         exposure to the maze [`courses.start_known_first`], and five mice do not allow a
         statement about a change with exposure: a rank correlation over three recordings can
         take four values only, and a signed-rank test over five mice cannot give a two-sided
         p below 0.0625.
      5. At the first recording no measure separates the 11 Penk+ from the 4 Penk⁻CamKII+
         mice: exact permutation of the cell type over mice, Cliff's delta between −0.32 and
         0.41, p between 0.28 and 1.0 over 11 measures, not corrected [`celltype.delta`,
         `celltype.p`, `celltype.rows`, `celltype.test`]. The 4 first recordings known to be a
         second or third session in the maze are all of Penk+ mice
         [`first_by_exposure.later`], so cell type and exposure are not separated. At a known
         first exposure, 3 Penk+ and 2 Penk⁻CamKII+ mice, the ranges of the two groups overlap
         in all 11 measures [`known_first`: `penk`, `nonpenk`, `ranges_overlap`]; these are
         too few mice for a test.
      6. Squares visited, the time to cover the maze and the dead-end measures reflect the
         reach the tether allowed as well as exploration. Periods in which the mouse was held
         by the tether are marked in 7 of the 25 recordings, not recorded in 10 ("?" in the
         sheet) and absent in 8 [`tether.states`], and the notes of 4 recordings mention
         restriction by the tether [`tether.notes`]. In 4 of the five mice recorded more than
         once the first and the last recording differ in this
         [`tether.repeated_mice_that_differ`].
    - *Charts.*
      1. Each measure by order of recording. x: order of recording of the mouse, 1 to 4. y:
         the measure in its unit [`measures`: `label`, `unit`], one measure at a time with a
         control to choose it, moves between squares per minute first. One line per mouse
         recorded more than once, one point per mouse recorded once. Colour: cell type.
         Marker shape: `bad_behav_times` with periods given, "?" or empty [`bad_times`]. Ring:
         known first exposure [`exposure`]. A mark at recordings whose notes mention the
         tether [`tether_note`], and at times that were not reached [`half_censored`,
         `most_censored`]. For the two entropies a dashed line at the random walk
         [`choice_entropy_walk`, `junction_entropy_walk`]. Values in `recordings`.
         `results/main-findings/exposure/courses.png` is this chart with all measures.
      2. First against last third of a recording. x: first third, last third. y: the measure.
         One line per mouse (mean of its recordings), colour: cell type. Four panels: moves
         between squares per minute, dead-end entries per minute, returns within 60 s,
         entries into the dead end entered before. Values in `recordings`, columns
         `<measure>_t1` and `<measure>_t3`.
      3. The two cell types at the first recording. x: Penk+, Penk⁻CamKII+. y: the measure,
         with the same control. One point per mouse; filled for a known first exposure, half
         filled for a later session, open where it is not known. Values in
         `celltype.per_mouse`.
    - *Tables.*
      1. The recordings, 25 rows [`recordings`]: mouse, date, cell type, order of recording,
         days since the first recording, exposure (first, later, not known), `bad_behav_times`
         (periods given, "?", empty), minutes marked in the first 25, the note on the tether,
         minutes of route, and the eleven measures, with ">" before a time that was not
         reached.
      2. Within a recording [`within.rows`]: measure, medians of the first and last third,
         change with its interval, mice in which it fell and rose, recordings.
      3. First against last recording of the five mice [`courses.rows`, `courses.direction`]:
         per mouse the days and the values in order, marked as a description without a test.
      4. Cell types at the first recording [`celltype.rows`]: measure, median and range of
         each group, Cliff's delta, p.
    - *Opening summary.* No new key finding. The existing one, "Mice slow down as a recording
      goes on", can take from here that moves per minute fall in 15 of 15 mice. The course
      over recordings is a description of five mice and belongs in this section and in the
      list of limits ("whether exploration changes with repeated exposure to the maze cannot
      be said: five mice were recorded more than once, two of them from their first
      exposure"), not among the key findings.
    - *Table of the differences between the two cell types.* One row under "Light, and the
      behaviour of the mice": moves between squares per minute at the first recording, Penk+
      18.5, Penk⁻CamKII+ 23.2, p per mouse 0.85 [`celltype.rows`, measure `moves_per_min`];
      the two p values over cells do not apply, because there is one value per mouse. Reading:
      no difference found in 11 measures of exploration, 11 against 4 mice, smallest p 0.28.
      The values per mouse are in `celltype.per_mouse`, which are the rows of `recordings.csv`
      with `date_rank` 1.

Rosenberg et al. 2021. "Mice in a labyrinth show rapid learning, sudden insight, and efficient
exploration." eLife 10:e66175. doi:10.7554/eLife.66175 (PMID 34196271).
Code: <https://github.com/markusmeister/Rosenberg-2021-Repository>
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

  **For the page.** Two files prepare the section; neither builds the page, and
  `build.py`, `page/` and the page are unchanged on this branch.

  - `hd_precision/page_data.py` gathers the tables into
    `results/main-findings/data/hd_precision.json`. It computes nothing new except medians
    over recordings and a few differences and counts (`derived`); its docstring lists the
    content.
  - `hd_precision/page_section.py` has `section(J)`, which takes the content of that file
    and returns the section as HTML (`html`), its title for the contents bar (`nav`), two
    sentences for sections already on the page (`support`: head-direction tuning in light
    and darkness; population decoding) and two items for the list of limits (`limits`). It
    reads no file; every number of the text is picked out of `J`. The text is the one of
    this entry, shortened: what the stored direction is, the error against the labels, the
    agreement of the two head-fixed estimates and its dependence on head direction, lights
    on against off, the factors on mean vector length, and what follows for the tuning and
    decoding results of the page. The results that are series are given as tables (by head
    direction, maze square, speed and movement state, and per recording).
  - `section(J)` stops the build when the numbers no longer support a sentence: error
    within a few degrees; no direction reported in most frames with a difference above
    90°; the same phase of the second harmonic in every recording; no difference between
    lights on and off in nine comparisons (interval includes zero); error against the
    labels not larger in darkness; no more keypoints below the cut-off in the first second
    after a switch; one comparison of light and dark below 0.05, the one against the
    direction of travel; the time course of the signal costing more than the tracking
    error, in all mice.
  - One sentence has no guard: that the limits set by tracking and by the turn of the head
    are small against the errors of the population decoder. The errors of the decoder are
    not in `hd_precision.json`.
  - Checked by a unit test on a made-up dict
    (`tests/scripts/test_main_findings_hd_precision_section.py`) and by comparing the
    names the function picks with those in the file. The function was not called on the
    file itself on this branch; the build of the page does that.

  *Charts and tables.* The section has tables only. The charts below are the
  specification for a later step; `hd_precision.json` holds their values.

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

Murray et al. 2014. "A hierarchy of intrinsic timescales across primate cortex." Nature
Neuroscience 17(12):1661-1663. doi:10.1038/nn.3862

Rupprecht et al. 2021. "A database and deep learning toolbox for noise-optimized, generalized
spike inference from calcium imaging." Nature Neuroscience 24(9):1324-1337.
doi:10.1038/s41593-021-00895-5. Code: <https://github.com/HelmchenLabSoftware/Cascade>

Berens 2009. "CircStat: A MATLAB Toolbox for Circular Statistics." Journal of Statistical
Software 31(10):1-21. doi:10.18637/jss.v031.i10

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
| 2027-01-01 | soma and dendrite ROIs of one neuron: `somadend/pairs.py 6` (25 s), `somadend/events.py 6` (20 s), `somadend/qc_page.py`, then `build_qc_reports_html.py --reports somadend --data-dir <HM2P_ROOT>/results/qc/data` and `build.py` without `--from-results` (the new block read from `data/somadend.json`, every other block from the page); run on the Mac from a worktree with `HM2P_ROOT` set to the checkout that holds the data; outputs in `results/main-findings/somadend/` (`pairs.csv` 12,123 rows, `events.csv` 20,445, `pair-events.csv` 148, `soma-events.csv` 68, `summary.json`), `results/main-findings/data/somadend.json`, `results/qc/data/somadend.json` and `results/qc/assets/somadend/` | branch `feat/soma-dendrite-pairs` (on `ede29c2`) | 23 unit tests of `somadend_stats.py`, 5 of `hm2p.qc.somadend`; the first two scripts run first on two simulated recordings, where the simulated pair was found; the rule for a pair changed after the first run of `pairs.py` (`events.py` was run six times while the tests of tuning were added; the last run is the one recorded); the other 14 data blocks and the text of every other section of the main findings page compared before and after the build and found unchanged; both pages opened in a browser, no script errors |
| 2026-12-31 | four signals, control group, first looks; tuning to turning speed; cell types on every analysis; model of each cell with its section on the page | pull requests 114 to 117, 121, 122 | unit tests of the helper modules; the page opened in a browser after each build |
| 2026-12-31 | model of each cell again with the test over blocks of held-out time: `encoding/cells.py 8` (about 6 min), `cells_summary.py`, `shared.py 8` (about 3 min), `shared_summary.py`, `page_data.py`, `celltype/compare.py`, `build.py --from-results`, all run on the Mac | branch `fix/model-chance-test` | 0.5 to 5.8 % of the cells of another mouse pass; 26 unit tests of `encoding_stats.py`; page opened in a browser, no script errors |
| 2026-12-31 | properties of the cell bodies that need no behaviour (`celltype/basic.py`), peeks in the model (`encoding/peeks.py 8`), then `celltype/compare.py` and `build.py --from-results`, all run on the Mac | branch `feat/celltype-basic` | 8 unit tests of `celltype_stats.py`; the seven earlier rows of the calcium signal reproduced exactly from the new table; page opened in a browser, no script errors |
| 2026-12-31 | cell types compared without fibre type and with the cell-level test checked by shuffling the cell types over mice: `celltype/compare.py` (about 75 s), `tuning/groups.py`, `robust/summarise.py` (2 min), `encoding/cells_summary.py`, `shared_summary.py`, `page_data.py`, `turning/summarise.py`, `build.py --from-results`, all run on the Mac | branch `feat/celltype-basic` | 6 new unit tests of `cell_level.group_shuffle_check`; the page opened in a browser, no script errors, 189 rows in the table of every comparison; no mention of a comparison within fibre type left on the page except the note that it was used before |
| 2027-01-01 | head direction decoded from all ROIs of a recording: `decoding/decode.py 8` (about 6 min), `decoding/summarise.py` (about 30 s), run on the Mac; not on the page | branch `feat/hd-decoding` | 37 unit tests of `decoding_stats.py` on a simulated ring population; a first run of one recording; the first full run was repeated after frames in which the mouse moves and the reference of the most frequent heading were added |
| 2027-01-01 | section on population decoding added to the page: `decoding/summarise.py`, `decoding/page_data.py`, `build.py --from-results`, run on the Mac | branch `feat/hd-decoding` | page opened in a browser: no script errors, the section, its four tables, the key finding, the entry in the contents, the methods and the limits are there; a negative zero and two wordings corrected after reading it |
| 2027-01-01 | page built again after `main` with pull requests 124 and 125 (cell types over cells, population decoding) was merged into the branch of the soma and dendrite ROIs: `build.py` without `--from-results`, on the page of `main`, with the block `somadend` read from `data/somadend.json` | branch `feat/soma-dendrite-pairs`, merge of `main` at `afad1a4` | the 15 data blocks of the page of `main` unchanged; the text of every section unchanged but the executive summary (one more key finding, 17) and the limits and methods (one more item); page opened in a browser, no script errors |
| 2027-01-01 | events, speed, tuning strength, conditions, behaviour and controls for all counted ROIs in four signals: the scripts of `responses/`, `roi_tests.py` (4 min), `page_data.py` (1 min), then `build.py`, run on the Mac | branch `docs/regenerate-main-findings`, not committed at the time of the run | unit tests of `responses_stats.py` and `responses/page_section.py`; page opened in a browser: charts drawn, no console errors |
| 2027-01-01 | exploration of the maze over the recordings of a mouse, within a recording and in the two cell types at the first recording (first look, not yet on the page): `PYTHONPATH=src results/venv-qc/bin/python scripts/main_findings/exposure/compute.py` (16 s; its printed tables are kept as `exposure/compute.log`), then `scripts/main_findings/exposure/page_data.py` with the same interpreter, which writes `data/exposure.json` for the page; both run on the Mac | branch `feat/exploration-exposures`, commit `f0dc112` (results first computed at `67b2af7`; the later commits add three constants to `summary.json` and the second script) | 15 unit tests of `exposure_stats.py`; the measures of the first and last third recomputed from `behaviour.json` agree with its block measures (junction passes identical in all 50 thirds, minutes of route within 0.001, dead-end entries within 0.001 per min, moves within 0.005 per min, going back within 0.0001); 25 recordings of 15 mice, 11 and 4 by cell type, as expected; `courses.png` looked at; `recordings.csv`, `courses.csv` and `junctions.csv` identical byte for byte between the run at `67b2af7` and the run at `f0dc112`; every number of the part "For the page" compared with `data/exposure.json` |
| 2027-01-01 | joint sampling of heading, place, speed and angular head velocity in the 23 recordings (behaviour only; not on the page): `PYTHONPATH=src results/venv-qc/bin/python scripts/main_findings/sampling/measures.py`, run on the Mac (73 s), writes `results/main-findings/sampling/` | branch `feat/behaviour-sampling`, commit `81b8808` | 11 unit tests of `sampling_stats.py`; run twice (commits `1ebaa5a` and `81b8808`, the second with the statement per recording and the time per heading quadrant added): every value the two runs share is identical; frames of the per-square table of one recording add up to the frames of its summary row; corrected mutual information of heading and square agrees with the share of the entropy of heading times that entropy to 0.007 bits (the two use shifts in opposite directions); heading in the corridor squares of one recording has its two modes on the axis of the corridor. The step with simulated activity of known tuning was not run |
| 2027-01-01 | numbers of the behaviour sampling for the page: `PYTHONPATH=src results/venv-qc/bin/python scripts/main_findings/sampling/page_data.py`, run on the Mac (3 s), reads the tables of `measures.py` and writes `results/main-findings/data/sampling.json` (258 kB). The section is not on the page yet | branch `feat/behaviour-sampling`, commit `3481250` | `sampling.json` is the only new file in `data/`; every number of the part "For the page" read back from the file at the key given there and found the same; run twice, the second time with five decimals in place of four, so that a share in per cent with one decimal rounds as the full value |
| 2027-01-01 | section of the page on the behaviour sampling as a function (`sampling/page_section.py`, `section(J)`); `sampling/page_data.py` run once more on the Mac (3 s) after the layout of the maze (heading bins, squares, wall configurations, squares per kind) was added to `data/sampling.json` | branch `feat/behaviour-sampling`, commit `f43a8b6` | 6 unit tests of `page_section.py` on a made-up dict (numbers and signs of the text, and five cases in which the build must stop); `sampling.json` compared with the file before: one new key, `layout`, every other value identical. `section()` was not called on the real file in this branch: that happens in the build of the page |
| 2027-01-01 | measurement error of head direction, lights on against off, and its cost for tuning and decoding (first look, not on the page): `PYTHONPATH=src results/venv-qc/bin/python scripts/main_findings/hd_precision/compute.py` (84 s), then `scripts/main_findings/hd_precision/page_data.py` with the same interpreter (writes `data/hd_precision.json` for the page, which is not built on this branch; run again after two numbers were added to it), both run on the Mac, 25 recordings | branch `feat/hd-precision`, commit `f8b5c55` for `compute.py`; `page_data.py` and `page_section.py` as at the tip of the branch | 16 unit tests of `hd_precision_stats.py` and 7 of `page_section.py`; all 25 `kinematics.h5` and pose files are from model `dlc-20261227-hrnetw32-snap180` and have the same number of frames (the script stops otherwise); the angular error of the ear vector derived from the pixel error (6.6 to 7.7°) agrees with the one measured on the labelled frames (6.4 to 8.1°); a first definition of the check against the direction of travel (head faster than 12 cm/s, more than 90°) gave 11 % because sideways movement of the head counted as travel, and was replaced by the definition of the movement QC page before the run recorded here; every number of the section text for the page compared with `data/hd_precision.json` |
| 2027-01-01 | behaviour with the lights on and off (`darkness/measures.py`, 2 to 3 min), run on the Mac on 25 recordings: `PYTHONPATH=src results/venv-qc/bin/python scripts/main_findings/darkness/measures.py`, then `darkness/page_data.py` in the same way | branch `feat/behaviour-darkness`, commits `58183d0` (`measures.py`) and `63b7387` (`page_data.py`) | 12 unit tests of `darkness_stats.py`; lit values of state shares and event rates equal those of `behaviour.json` (shares within 0.02, rates within 1 % in the median recording), dark values differ because `behaviour.json` counts the first minute and the incomplete last period as dark; switch times equal the dark stretches of `behaviour.json` within one imaging frame (0.10 s); a second run reproduced the summary exactly; `page_section.section` called on `data/darkness.json`: every guard passes and the numbers of its text equal those of this entry; 22 unit tests in all |
| 2027-01-01 | population structure of the cell bodies: `population/residuals.py 8` (at `e191508`), then `population/structure.py 8` (at `87d17e9`), `population/summary.py` (at `03c51bc`) and `population/page_data.py` (at `fdc93d3`), all run on the Mac; `population/page_section.py` written, not yet called by `build.py` | branch `feat/population-structure` | 12 unit tests of `population_stats.py` and 11 of `population/page_section.py`; `section()` called on the written `data/population.json` passes all its guards and gives the text quoted in the entry; the held-out share of variance per cell agrees with `encoding/cells-rois.csv` to 8e-14 for all 393 cell bodies; 1,167 control ROIs as in `roi_groups.py`; median correlation of shifted series -0.001; held-out prediction for shifted cells -0.2 %; loadings of the 20 component files orthonormal, eigenvalues sum to the number of cells |
| 2027-01-01 | timescales: `timescales/autocorrelation.py` (8 s), `residual.py` (3 s) and `population.py` (4 s), both from the files of task 5 in `results/main-findings/population/`, `summarise.py` (about 1 min), `page_data.py`, run on the Mac; page not rebuilt | branch `feat/timescales`, commit `68c86e0` | 21 unit tests of `timescales_stats.py`, which hold the simulation that fixes what the fit recovers, and 15 of `timescales/page_section.py`; 393 cell bodies, 15 mice and 23 recordings as in `celltype/basic-cells.csv`, and the same cell bodies by ROI index in the files of the model and of the components (20 recordings); the autocorrelation on the frames of the model agrees with that on all good frames (0.104 at 1.5 s in both); the fit repeated from 1.0, 2.0 and 3.0 s and on the event onsets; `cells.csv` and `recordings.csv` identical after the preprocessing was moved into a function; every script first run on made-up signals |
| 2027-01-01 | the six analyses of that day put on the page: their branches merged into one, then `PYTHONPATH=src results/venv-qc/bin/python scripts/main_findings/build.py --from-results`, run on the Mac; the key finding on peeks in the dark replaced by that of `darkness/` | branch `feat/page-characterisation`, built at the merge `777c863` from the page-data files as the six analyses left them that day | `section(J)` of each of the six called on its data file: each returns a complete section and none of their checks stops; the page opened in a browser at 1,280 px: no script errors, 21 sections, every link target present, 5 key findings added, 7 rows in the new group of the summary of the cell types, 12 entries added to the limits and 11 sentences to five earlier sections; two wide tables and three folded per-recording tables scroll sideways inside their cards. the data blocks of the page are identical to the six final page-data files; the result paragraphs of the six entries above were compared with their sections by number: each main result is on the page, and some ranges and secondary contrasts are in the README only; the unit tests of the main findings (292) pass together. Not done: the numbers of the six sections were not compared again with the tables of the analyses (each was checked on its own branch), and the sections have no charts |
| 2027-01-01 | page built again after `main` with pull request 127 (the six analyses) was merged into the branch of the soma and dendrite ROIs: `build.py` without `--from-results`, on the page of `main`, with the block `somadend` read from `data/somadend.json`; `qc-somadend.html` built again with the pixel size and the number of somata read in the viewer (two, not three) corrected in its text | branch `feat/soma-dendrite-pairs`, merge of `main` at `7b925e1` | the 21 data blocks of the page of `main` unchanged; the text of every section unchanged but the executive summary (one more key finding) and the limits and methods (one more item); the data of the QC page unchanged; page opened in a browser, no script errors |
| 2027-01-01 | page built again from the stored results, nothing computed again: `HM2P_ROOT=/Users/tristan/Neuro/hm2p-v2 PYTHONPATH=src results/venv-qc/bin/python scripts/main_findings/build.py --from-results`, run on the Mac from a worktree prepared as in section 7.1 of the runbook (2 s) | branch `docs/regenerate-main-findings` (on `f55cca1`) | compared with the page of `f55cca1`: all values of the 22 data blocks identical and the text outside the blocks identical; only the order of the blocks in the file differs, because the earlier build had added `somadend` to the blocks of the page; opened in a browser at 1,280 px: no script errors, 22 sections, no broken link, no empty chart |
| 2027-01-02 | strategy of exploration in the maze on 25 recordings: `strategy/routes.py`, then `choices.py`, `homebase.py`, `sequences.py` and `deliberation.py` at the same time (about 1 min), `tests.py` (45 s), `page_data.py`, then `build.py`, run on the Mac; outputs in `results/main-findings/strategy/` and `data/strategy.json`; the key finding of `darkness/`, the abstract, the heading of the behaviour section and one sentence of `responses/` reworded, because the choices at the right side of the maze differ throughout the lit minute | branch `docs/regenerate-main-findings`, not committed at the time of the run | route and junction passes identical to `behaviour.json` in all 25 recordings; the whole chain run a second time, every table and `strategy.json` identical byte for byte; 28 unit tests of `strategy_stats.py` and 19 of `strategy/page_section.py`; page opened in a browser: charts drawn, no console errors |
| 2027-01-02 | activity at the junctions of the maze, 2,001 ROIs in 23 recordings: `junctions/activity.py` (85 s), `junctions/tests.py` (75 to 100 s), `junctions/page_data.py`, then `build.py --from-results`, run on the Mac; `strategy/routes.py` run again before, to write the times of every peek (`t_in`, `t_out`); outputs in `results/main-findings/junctions/` and `data/junctions.json` | branch `docs/regenerate-main-findings`, not committed at the time of the run | the other columns of `peeks.csv` unchanged (860 peeks); every contrast repeated with the trials and behaviour of another mouse, with the movement of the image regressed out, and on the behaviour itself (`behaviour.csv`); head direction regressed out with two and then four harmonics, same results; unit tests: 13 of `junction_stats.py`, 16 of the scripts and 21 of `junctions/page_section.py`; all 449 unit tests of the main findings pass; the 24 data blocks that were on the page before are unchanged; page opened in a browser at 1,280 px and 375 px: charts drawn, no console errors |
| 2027-01-02 | key findings with order, category, confidence and interest, in a table that can be sorted: `build.py --from-results`, run on the Mac; no analysis run again | branch `docs/regenerate-main-findings`, not committed at the time of the run | the 25 data blocks, the text outside the table and the title, result and label of each of the 28 findings identical to the page before; 35 unit tests of `finding_scores.py`; page opened in a browser at 1,280 px and 375 px: every column sorts in both directions, equal values keep the order, reasons shown at the scores, no console errors |
| 2027-01-02 | **one ROI per cell**: every analysis that counts ROIs run again on 1,368 of 2,001 ROIs, on the Mac in a worktree: `roi_set/compute.py 6`, then the scripts of runbook 7.2, steps 2 to 8, 10 and 12, without `deconv/` and the behaviour-only folders, up to seven processes at a time (52 min), then `build.py --from-results`; `tuning/cells.py` and `extra.py` run once more after the number of dendrites per recording was corrected; outputs in `results/main-findings/` of the worktree, those of the main checkout untouched | branch `feat/one-roi-per-neuron`, analyses at `2617f01`, page with the changes of the commit that adds this row | every output of the folders that were run is newer than the start of the run; 23 recordings in each analysis, no `FAILED`. The fits of the model of each cell (`encoding/`) were kept for the recordings whose cell bodies did not change and made again for 20211102_15_11_34_1115465 and 20220601_13_53_18_1117217; those of a third recording, 20210823_16_59_50_1114353, were made again as a check and equal the stored ones (largest difference 2e-15). The 10 data files that do not depend on the set are unchanged. Every changed sentence of the page read against the page before; the checks of `build.py` stopped at six statements, four more were found by reading. 511 unit tests of the main findings pass; page opened in a browser: charts drawn, no console errors |

## Changing the page

The page carries its data as JSON blocks. To change text, style or charts, edit
`scripts/main_findings/build.py` or `scripts/main_findings/page/` and run

```bash
python scripts/main_findings/build.py
```

Numbers in the text, the abstract included, are computed from the data.

The sections of the six analyses of 1 January 2027 (`exposure/`, `darkness/`, `sampling/`,
`hd_precision/`, `population/`, `timescales/`) are not written in `build.py`. Each is a
function, `section(J)` in `scripts/main_findings/<folder>/page_section.py`, which takes the
content of `results/main-findings/data/<folder>.json` and returns the section (text and
tables), its rows for the key findings and for the summary of the cell types, its entries for
the limits, and the sentences meant for sections that were on the page before. It stops the
build when one of its sentences no longer agrees with the numbers. `build.py` calls the six
(`CHAR_KEYS`), places what they return, and sets their cards to the full width. To change the
text of one of these sections, edit its `page_section.py`; a number that is not in its data
file is added in its `page_data.py`, which then has to be run again before a build with
`--from-results`. These sections have tables only: the charts that each entry above lists for
its section are not on the page.

`responses/`, `strategy/` and `junctions/` are built in the same way, but have charts: their code
is at the end of `scripts/main_findings/page/sections.js`, and their cards keep the width they are given.

**Order, category and scores of the key findings.** They are in
`scripts/main_findings/finding_scores.py`, one entry per finding, in the order of the page. The
category is behaviour (the mice alone), neural (activity alone, or with the lights), both
(activity together with behaviour) or misc (injection sites, slice recordings, cell shape).
Confidence (0 to 10) is how sure it is that the finding, as its title states it, is right and would
be found again in new recordings. Interest (0 to 10) is how much it would tell about retrosplenial
cortex or the two cell types if it is right, whatever the confidence. Both are judgements given by
Claude on 2 January 2027 from the evidence on the page, not statistics; each has a reason, which
the page shows beside the score. An entry is recognised by the title of its finding: `build.py`
stops when a finding has no entry, when an entry has no finding, and so also when a title
changes. Read the scores again then, and whenever an analysis behind a finding is run again.

The key finding "In the dark, mice peek less into side arms but keep moving" was taken out
on 1 January 2027 (decision of that day). `darkness/` found the difference in peeks confined
to about 20 s after the lights come on, and the comparison the finding rested on counts the
first, dark minute of each recording, in which the mouse is rarely still. The finding of
`darkness/` stands in its place, and the abstract and the heading of the behaviour section
were reworded to agree; `build.py` stops if that finding changes.
On 2 January 2027 that finding was limited to movement and peeks: `strategy/` found that the way
taken at the right side of the maze differs between light and dark throughout the minute.

## Open points on 2 January 2027

Known gaps, none of them started. The first two were put off on that day.

- **Older sections without rejected ROIs as a control.** The text on movement and light and on
  head direction and place is to be rewritten on the replacement controls, which have been run.
  For walls, the model of each cell, shared activity, timescales and parts of the decoding, other
  ROIs, other signals or a control are still to be computed. Lists: the table of "Review of
  1 January 2027" above, and section "Controls" of [stats-strategy.md](../../docs/stats-strategy.md). The
  key finding "Wall tuning is not specific to cells" rests on that control and has the lowest
  confidence on the page.
- **Soma and dendrite.** The coupling of the pairs has not been compared between lights on and
  off, nor between Penk+ and Penk⁻CamKII+ cells.
- **Junctions.** Whether the population, rather than single ROIs, carries the way the mouse had
  come has not been tested. What the mice can see at the right side of the maze is not known.

## Computing the results again

The commands, in order, with the inputs, the preparation of a git worktree and the checks
are in section 7 of [the runbook](../../docs/runbook.md). That is the only place where the order is
kept. The list that stood here until 1 January 2027 asked for a build of the page in
three places before its last step; such a build stops when the results of the later steps do
not exist yet.

The scripts in `scripts/main_findings/` read local copies of the stage outputs and write to
`results/main-findings/`, which is not in git. Nothing is read from or written to S3.
`exclude == 1` in `metadata/imaging/experiments.csv` leaves a recording out (3 of 26);
`primary_exp` is not used.

`states/light_switch.py` also writes one row per region to `states/light-move-cells.csv`, and
`passes/compute.py` one row per cell, event and time window to `passes/cell-windows.csv`. The
tests over cells read these two tables and the per-cell tables of the other scripts.

These are analysis scripts around functions of `hm2p`, which have their own tests. Of the
scripts themselves only the helper modules have unit tests (`tests/scripts/test_main_findings_*.py`).
Nothing compares the numbers of a rebuilt page with the page in git.
