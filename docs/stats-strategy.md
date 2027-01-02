# Statistical Strategy: Accounting for Non-Independence

## The Problem

Cells are nested within animals. Standard tests (Mann-Whitney U, t-test) treat
each cell as independent, but cells from the same animal share:

- Surgery quality, imaging depth, GCaMP expression level
- Behavioural state, arousal, running speed distribution
- Optical clarity, motion artefacts, neuropil contamination

Treating N=391 cells as independent when they come from N=16 animals inflates
test statistics and produces false positives. This is **pseudoreplication**.

### Data Structure

```
Celltype (fixed, 2 levels: penk, nonpenk)
  └─ Animal (random, 16 levels: 12 penk, 4 nonpenk)
       └─ Session (random, 26 levels: 1-4 per animal)
            └─ Cell/ROI (observation, 391 total)
```

Some animals have multiple sessions (e.g. 1114356 has 4 sessions, 1117217 has 3).
ROIs within a session share the same behavioural epoch, light sequence, and
imaging conditions. ROIs across sessions of the same animal share expression
level, surgical window, and cortical region.

### Current Approach (Naive)

Pool all cells, run Mann-Whitney U. This gives p-values that are **too small**
because the effective sample size is closer to 16 (animals) than 391 (cells).

---

## Proposed Strategy

Three complementary approaches, from simplest to most rigorous. All three
should agree for a result to be considered robust.

### Approach 1: Animal-Level Summary Statistics (Conservative, Primary)

**The simplest correct approach.** Collapse to one value per animal, then
compare celltypes.

1. For each metric (MVL, SI, event rate, etc.), compute the **mean across
   cells** within each animal (or animal-session if treating sessions
   separately).
2. Compare the two groups of animal-level means using a standard unpaired
   test (Mann-Whitney U or permutation test).

**Advantages:**
- Correct by construction — each observation is independent
- No distributional assumptions beyond the test used
- Easy to understand and present

**Disadvantages:**
- Discards within-animal variance (loses power)
- With 12 vs 4 animals, statistical power is limited
- Cannot include covariates (session effects, ROI type)

**Implementation:**

```python
def animal_summary_test(
    df: pd.DataFrame,          # columns: animal_id, celltype, metric
    metric_col: str,
    group_col: str = "celltype",
    animal_col: str = "animal_id",
) -> dict:
    """Collapse to animal means, then Mann-Whitney U."""
    animal_means = df.groupby([animal_col, group_col])[metric_col].mean().reset_index()
    penk = animal_means.loc[animal_means[group_col] == "penk", metric_col]
    nonpenk = animal_means.loc[animal_means[group_col] == "nonpenk", metric_col]
    stat, p = mannwhitneyu(penk, nonpenk, alternative="two-sided")
    return {"statistic": stat, "p_value": p, "n_penk_animals": len(penk),
            "n_nonpenk_animals": len(nonpenk)}
```

**Where to apply:** Every between-celltype comparison in the pipeline —
MVL, spatial information, event rate, speed modulation, tuning width,
light/dark gain, decoder accuracy, etc.

---

### Approach 2: Linear Mixed Model (LMM, Supplementary Only)

**Parametric — use only as a supplementary check, never as the primary test.**
All primary tests must be non-parametric (Approaches 1 and 3). LMM is included
for completeness and because reviewers may expect it, but it assumes normality
of residuals which neural data rarely satisfies.

```
metric ~ celltype + (1 | animal_id)
```

Or with session nested within animal:

```
metric ~ celltype + (1 | animal_id / session_id)
```

Or with covariates:

```
metric ~ celltype * condition + roi_type + (1 | animal_id)
```

**Advantages:**
- Uses all cell-level data (preserves power)
- Properly partitions variance into animal-level and cell-level
- Can include covariates (light condition, ROI type, speed)
- Reports ICC — the fraction of variance due to animal
- Can test interactions (celltype x light condition)

**Disadvantages:**
- Requires normality of residuals (can be relaxed with GLMM)
- With only 4 nonpenk animals, random effect estimates are unstable
- Convergence can fail with too few groups

**Implementation plan:**

Module: `src/hm2p/analysis/mixed_stats.py`

```python
def lmm_celltype_test(
    df: pd.DataFrame,
    metric_col: str,
    fixed: str = "celltype",
    random: str = "animal_id",
    covariates: list[str] | None = None,
) -> dict:
    """LMM: metric ~ celltype [+ covariates] + (1|animal_id)."""
    import statsmodels.formula.api as smf

    formula = f"{metric_col} ~ C({fixed})"
    if covariates:
        formula += " + " + " + ".join(covariates)

    model = smf.mixedlm(formula, data=df, groups=df[random])
    result = model.fit(reml=True)

    # Extract celltype effect
    fe_name = [n for n in result.fe_params.index if fixed in n][0]
    beta = result.fe_params[fe_name]
    p = result.pvalues[fe_name]

    # ICC
    var_animal = result.cov_re.iloc[0, 0]
    var_resid = result.scale
    icc = var_animal / (var_animal + var_resid)

    return {"beta": beta, "se": result.bse_fe[fe_name], "z": result.tvalues[fe_name],
            "p_value": p, "icc": icc, "converged": result.converged}
```

**Key models to fit:**

| Comparison | Formula | Purpose |
|---|---|---|
| HD tuning | `mvl ~ celltype + (1\|animal)` | Do celltypes differ in HD selectivity? |
| Activity | `event_rate ~ celltype + (1\|animal)` | Do celltypes differ in firing rate? |
| Light effect | `mvl ~ celltype * light + (1\|animal)` | Does light removal affect celltypes differently? |
| Speed modulation | `speed_score ~ celltype + (1\|animal)` | Do celltypes differ in speed coding? |

**When LMM fails (convergence):** Fall back to Approach 1.

---

### Approach 3: Cluster Bootstrap Permutation Test (Primary for Nested Data)

**Non-parametric and assumption-free.** Resample at the animal level to
build a null distribution.

1. Compute the observed test statistic (e.g., difference in group means of
   a metric, using all cells).
2. For B=10000 iterations:
   a. Randomly **permute celltype labels at the animal level** (not cell level).
      All cells from animal X stay together; only the animal's celltype assignment
      is shuffled.
   b. Recompute the test statistic.
3. P-value = fraction of permuted statistics ≥ observed.

**Advantages:**
- No distributional assumptions
- Respects the clustering structure exactly
- Works with any test statistic (difference in means, medians, ratios)
- Valid even with very few clusters

**Disadvantages:**
- Computationally expensive (but feasible — 16 animals x 10000 perms is fast)
- With 12 vs 4 animals, the number of unique permutations is C(16,4) = 1820,
  so the minimum achievable p-value is ~1/1820 ≈ 0.0005
- Cannot easily include covariates

**Implementation plan:**

```python
def cluster_permutation_test(
    df: pd.DataFrame,
    metric_col: str,
    group_col: str = "celltype",
    cluster_col: str = "animal_id",
    n_perms: int = 10000,
    stat_func: Callable = lambda a, b: np.mean(a) - np.mean(b),
) -> dict:
    """Permutation test that shuffles group labels at the cluster level."""
    # Observed statistic (pool cells within group)
    penk_vals = df.loc[df[group_col] == "penk", metric_col].dropna().values
    nonpenk_vals = df.loc[df[group_col] == "nonpenk", metric_col].dropna().values
    observed = stat_func(penk_vals, nonpenk_vals)

    # Get unique clusters and their group assignments
    cluster_groups = df.groupby(cluster_col)[group_col].first()
    cluster_ids = cluster_groups.index.values
    n_nonpenk = (cluster_groups == "nonpenk").sum()

    # Permute at cluster level
    null_stats = np.empty(n_perms)
    for i in range(n_perms):
        perm_nonpenk = np.random.choice(cluster_ids, size=n_nonpenk, replace=False)
        perm_penk = np.setdiff1d(cluster_ids, perm_nonpenk)

        a = df.loc[df[cluster_col].isin(perm_penk), metric_col].dropna().values
        b = df.loc[df[cluster_col].isin(perm_nonpenk), metric_col].dropna().values
        null_stats[i] = stat_func(a, b)

    p_value = (np.sum(np.abs(null_stats) >= np.abs(observed)) + 1) / (n_perms + 1)

    return {"observed": observed, "p_value": p_value,
            "null_mean": np.mean(null_stats), "null_std": np.std(null_stats)}
```

---

## Reporting Framework

For each between-celltype comparison, report all three:

| Level | Test | Role |
|---|---|---|
| Cell-level (naive) | Mann-Whitney U | Descriptive — "are the distributions different if we ignore nesting?" |
| Animal-level | Animal-mean Mann-Whitney | **Primary (simple)** — "are animal averages different?" |
| Cluster permutation | Permutation at animal level | **Primary (nested)** — "is the effect robust to non-parametric resampling?" |
| Mixed model | LMM with animal random intercept | Supplementary — parametric check, reports ICC |

**All primary tests must be non-parametric.** LMM is supplementary only.

**Decision rule:** A result is considered robust if:
- Cluster permutation p < 0.05 (FDR-corrected across metrics), **AND**
- Animal-level summary test shows the same direction of effect

LMM results are reported alongside for completeness (ICC is informative)
but do not determine significance.

If only the naive (cell-level) test is significant, the result is flagged as
**potentially confounded by animal** and reported as exploratory.

---

## Light/Dark Within-Cell Comparisons

For paired within-cell comparisons (e.g., "does MVL change from light to dark?"),
the nesting structure is different:

```
metric_light - metric_dark ~ celltype + (1 | animal_id)
```

Or equivalently:

```
metric ~ celltype * condition + (1 | animal_id / cell_id)
```

Here `cell_id` is nested within `animal_id`, and `condition` (light/dark) is
a within-cell repeated measure.

**Approach 1 (simple):** Compute per-cell difference (dark - light), then
use the between-celltype LMM on the differences.

**Approach 2 (full):** Fit a crossed random-effects model with animal and
cell as random intercepts, celltype x condition as fixed effects.

### Hierarchical bootstrap for within-cell results (2026-12-29)

Decision of 2026-12-29: results in which each cell is its own control (lights
on against off, moving against still, a map from the same against the other
light condition, activity around an event against its baseline) are reported
at the cell level. Comparisons between Penk+ and Penk⁻CamKII+ stay at the
animal level (sections above), because cell type is fixed per animal.

The statistic, by default the median of the per-cell differences, is computed
over all cells. Its interval and p value come from a two-level bootstrap:
animals are resampled with replacement, then cells within each drawn animal
with replacement, so that cells of one animal are not treated as independent.
Collapsing to one value per animal also controls the false-positive rate but
loses power; the hierarchical bootstrap keeps the rate within its bound and
retains more power (Saravanan et al. 2020).

Implemented in `hm2p.analysis.mixed_stats.hierarchical_bootstrap()`: 10,000
resamples by default, percentile interval, two-sided p as twice the smaller
of the fractions of resampled statistics at or below and at or above the null
value. A drawn animal keeps its own number of cells, so animals with more
cells carry more weight, as in the statistic. The test is non-parametric; the
mixed models above remain supplementary.

Report with each result: the cell-level estimate and interval, the number of
cells and animals, and the per-animal values (how many animals show the
effect in the same direction). With about 15 animals the percentile interval
can be narrower than its nominal level, so the per-animal values are part of
the result and not an optional extra.

Statistics in use on the main-findings page (`scripts/main_findings/cell_level.py`):

| Result | Statistic over cells | Null value |
| --- | --- | --- |
| Lights on against off; one movement state against another | Mean over cells in one condition divided by the mean in the other, each cell divided by its own mean | 1 |
| Activity around a move against what the movement state gives | Median of the per-cell difference | 0 |
| Map from the same against the other light; lights on against off, in bits per event | Difference of the scores pooled over the events of all cells | 0 |
| Share of cells tuned with the lights on against off | Mean of the per-cell difference of the two flags | 0 |
| Share of cells that differ by the upcoming arm | Share of cells | 0.05 |
| Share of ROIs tuned with the number of calcium events held fixed (15 drawn at random, five times) | Mean over ROIs of the share of draws with p < 0.05 | 0.05 |
| Maps from separate halves of the recording, same against other light | Median, and mean, of the per-cell difference in rank correlation | 0 |
| An effect in dF/F0, which has no meaningful zero | Mean over cells of the difference between two conditions in units of the cell's own standard deviation | 0 |

A ratio is taken of the means and not per cell. A region with few calcium
events often has all of them in one condition, so its own ratio is zero or
infinite, and the median of such ratios does not describe the population:
for calcium events in rejected regions, moving against still, 35 % of the
regions had every event during movement, and the median per-region ratio was
6.4 against 3.2 for the ratio of the means (2026-12-30).

Comparisons of a rate between groups of regions need a signal without a
noise floor. For the spike rate and the deconvolved trace, the ratio between
two conditions is closer to 1 in regions with little signal, because part of
the estimated rate is noise that follows neither condition. Calcium events
do not have this problem; a ratio in events is equal in cell bodies and in
rejected regions where the two rate-like signals show a difference
(2026-12-31, `scripts/main_findings/robust/`).

The two cell types are compared over cells (decision of 2026-12-31): the
difference of the means over cells, with the mice of each cell type resampled
and then the cells of each drawn mouse (`cell_level.group_difference_test`).
Cell type is fixed per mouse, so the spread between mice of one type is the
yardstick for a difference between types, and one group has four mice. The
bootstrap is therefore checked on the data themselves
(`cell_level.group_shuffle_check`): the cell types are given to the mice in
every other way with the group sizes kept (1,364 ways for 11 against 4 mice)
and the bootstrap is run for each. On 2026-12-31, over 181 measures, it gave
p < 0.05 in 3.9 % of the shuffled labellings on average (median 3.2 %; 10th to
90th percentile of the measures 0.9 % to 7.8 %), so it does not exceed its
nominal level on average in this design. It does exceed it in single measures
that differ strongly between mice (up to 14 %). For that reason two further p
values are reported beside it: the exact permutation p value of the
cell-level difference over the labellings of the mice (same function), and an
exact permutation test on one value per mouse
(`scripts/main_findings/mouse_level.py`).

The fibre type of a recording is not used when the cell types are compared
(decision of 2026-12-31). Before that date the test with one value per mouse
under one fibre type, permuted within fibre type, was the primary one.

Saravanan et al. 2020. "Application of the hierarchical bootstrap to
multi-level data in neuroscience." Neurons, Behavior, Data analysis, and
Theory 3(5). PMID 33644783, PMCID PMC7906290; preprint doi:10.1101/819334.
Code: <https://github.com/soberlab/Hierarchical-Bootstrap-Paper>

---

## One ROI per cell (2027-01-02)

ROIs of one cell are not independent samples, and a bootstrap over mice and then ROIs does not
know that two ROIs of a mouse are one cell. Of all ROIs of a recording that may be one cell
exactly one is analysed: a soma before a dendrite before a rejected ROI with cell-like events.
Two ROIs may be one cell when their transients coincide more than jittered ones do (Amarasingham
et al. 2012. "Conditional modeling and the jitter method of spike resampling." Journal of
Neurophysiology 107(2):517-531. doi:10.1152/jn.00633.2011), when their dF/F0 correlates at 0.7 or
more, or when their outlines overlap by half. Criteria and code:
`scripts/main_findings/roi_set_stats.py`; the set is made by `roi_set/compute.py` and read by
`roi_groups.read_groups`, so a new script gets it without further steps. The choice looks at the
timing of transients and at the image, not at behaviour or tuning. Only the analysis of
soma-dendrite pairs (`somadend/`) uses the ROIs before this reduction.

---

## Controls (2027-01-01)

Rule of 1 January 2027: rejected ROIs are never used as a control. Until then the main findings
compared cells with 1,167 rejected ROIs that have calcium events but not cell-like ones. That
comparison does not answer what it was used for. The group is chosen by its activity (few
events, or events with an unusual decay), so part of any difference from cells is built in; its
event numbers and noise differ from those of cells, and with them the chance to pass a test; and
it may still hold processes of cells. Rejected ROIs with cell-like events (992) are counted with
the cells.

Every control is made from the traces of the counted cell bodies, counted dendrites and
rejected ROIs with cell-like events, in all four signals
(`scripts/main_findings/responses/controls.py`):

| Question | Control |
| --- | --- |
| Does the test find a relation where there can be none? | The same traces with the behaviour of another mouse, frame for frame. Event numbers, event shape and slow changes stay as they are. The share of ROIs that pass is the false positive rate on these data |
| Is one ROI related to the behaviour more than by chance? | Circular shifts of its own activity (20 s or more) |
| Do more events, and not better tuning, make more ROIs pass? | Equal numbers of events (`robust/compute.py`, `responses/tuning.py`) |
| Is it movement of the image? | The measure on what is left of each trace after regression on the registration shifts. This also takes away true activity that goes with movement |
| Are the events fluctuations of the trace? | The event detector on dF/F0 turned upside down, in the same conditions (Dombeck et al. 2007) |
| Is the effect of light room light on the detector? | Speed of the change: added light reaches its full size in the first whole frame after a switch, on and off; the change of the raw trace of the ROI and of its surround is measured there |

The behaviour of another mouse is no control for an effect of light, because the light schedule
is the same in all recordings.

Two points found with these controls (`scripts/main_findings/junctions/`, 2 January 2027):

- Regressing behaviour out of calcium events produces differences between conditions: in a trial
  without an event what is left is the prediction itself with its sign turned. 12 % of ROIs then
  pass at p < 0.05 with the behaviour of another mouse. Read such shares against that control and
  not against 5 %.
- The share of ROIs that pass a test grows with the number of trials. Compare mice, recordings or
  cell types with the same number of trials from every recording.

Where rejected ROIs were used, and what takes their place:

| Analysis | Replacement | State on 1 January 2027 |
| --- | --- | --- |
| Activity with movement and light (`states/`, `robust/`, `robust/raw_light_step.py`) | image movement regressed out, downward events, speed of the change after a switch | run for all ROIs and signals (`responses/controls.py`); page text still to be changed |
| Head direction and place (`tuning/`, `robust/`, `tuning/preferred_direction.py`) | behaviour of another mouse, image movement regressed out, equal events | run for all ROIs and signals; page text still to be changed |
| Walls and junctions (`walls/`, `passes/past_summary.py`) | behaviour of another mouse | computed for the cell bodies in `walls/` (columns `mm_*`), spikes only; other ROIs and signals to be run |
| Model of each cell (`encoding/`) | activity of another mouse | in use already; the first version (`pilot.py`) used rejected ROIs |
| Population decoding (`decoding/`) | heading shifted in time and ROIs of another mouse (in use); decoding from the shifts of the image alone | the last one to be written |
| Shared activity (`population/`) | image movement held constant; partner trace shifted by one light cycle | run for the pairwise correlation of all ROIs and signals (`responses/conditions.py`); the other measures of `population/` and the page text still to be changed |
| Turning (`turning/`) | image movement regressed out (`HM2P_TURN_RESID=1`, in use); behaviour of another mouse | the last one to be written |
| `frames/`, `egocentric/`, `neighbours/` | behaviour of another mouse, image movement regressed out | to be written |

Dombeck et al. 2007. "Imaging large-scale neural activity with cellular resolution in awake,
mobile mice." Neuron 56(1):43-57. doi:10.1016/j.neuron.2007.08.003

## Multiple Comparisons

Apply Benjamini-Hochberg FDR correction across all metrics tested within
each comparison family:

- **Family 1:** HD tuning metrics (MVL, tuning width, PD, SI, Rayleigh p) — 5 tests
- **Family 2:** Activity metrics (event rate, mean dF/F, event amplitude) — 3 tests
- **Family 3:** Behavioural modulation (speed score, AHV score) — 2 tests
- **Family 4:** Light/dark metrics (gain, PD shift, tuning correlation) — 3 tests
- **Family 5:** Morphology metrics (all morph_* columns) — 35 tests

Report both uncorrected and FDR-corrected p-values.

---

## Effect Sizes

Always report effect sizes alongside p-values:

- **Cohen's d** (or Hedges' g for unequal groups): standardized mean difference
- **Common language effect size (CLES)**: probability that a random Penk+ cell
  has a higher value than a random Penk⁻CamKII+ cell
- **ICC**: intraclass correlation from LMM — quantifies the animal confound

---

## Implementation Plan

1. **New module:** `src/hm2p/analysis/mixed_stats.py`
   - `animal_summary_test()` — Approach 1
   - `lmm_celltype_test()` — Approach 2
   - `cluster_permutation_test()` — Approach 3
   - `run_all_comparisons()` — orchestrator that runs all three for a metric list
   - `comparison_summary_table()` — DataFrame with all results side by side

2. **Integration:** `src/hm2p/analysis/run.py`
   - After per-cell analysis, build a pooled DataFrame with columns:
     `animal_id, session_id, celltype, roi_idx, roi_type, mvl, si, event_rate, ...`
   - Call `run_all_comparisons()` on this DataFrame
   - Save results to `analysis/population_stats.h5` or `.csv`

3. **Frontend:** Update comparison pages to show:
   - Naive p-value (current, kept for reference)
   - LMM p-value + ICC (primary)
   - Cluster permutation p-value (confirmatory)
   - Animal-level dot plots overlaid on cell-level box plots

4. **Tests:** `tests/analysis/test_mixed_stats.py`
   - Synthetic data with known ICC to verify LMM recovers it
   - Permutation test with shuffled labels gives p ≈ 0.5
   - Permutation test with real effect gives p < 0.05
   - Edge cases: single animal per group, all cells from one animal

---

## Power Considerations

With 12 Penk+ animals and 4 Penk⁻CamKII+ animals:
- Animal-level tests have effective N = 16 (severely limited)
- Cluster permutation: minimum p ≈ 0.0005 (C(16,4) = 1820 unique permutations)
- LMM gains power by using cell-level variance, but random effect estimates
  are unstable with only 4 nonpenk animals

**Interpretation guidance:** Null results may reflect low power rather than
absence of effect. Report confidence intervals alongside p-values.

---

## Additions for the Penk+ vs Penk⁻CamKII+ programme (2026-09-23)

See [plan-penk-vs-nonpenk.md](plan-penk-vs-nonpenk.md). Implemented in
`src/hm2p/analysis/mixed_stats.py` and `src/hm2p/analysis/heterogeneity.py`:

- `lmm_celltype_test()` — Approach 2 (supplementary LMM with ICC); returns
  `available=False` when statsmodels is not installed.
- `loao_between_group()` — leave-one-animal-out direction check. A difference
  is reported only if its sign survives dropping each Penk⁻CamKII+ animal in
  turn.
- `equipment_matched_subset()` — restrict to fibre/lens configurations present
  in both groups before repeating any test.
- `variance_ratio_test()` / `heterogeneity.variance_ratio_permutation()` —
  dispersion comparison with an animal-level permutation null, reported next to
  every location test because Penk⁻CamKII+ is a mixture of types.
- `heterogeneity.energy_distance_test()`, `loao_classifier()`,
  `classifier_permutation_test()` — omnibus tests of distinguishability that do
  not pre-specify an axis; nulls permute cell-type labels at the animal level.
- `fdr_correct()` no longer requires statsmodels (numpy Benjamini-Hochberg
  fallback with identical results).

Patching data (2026-12-26): only one of the six mice has both cell types (3 Penk+,
6 Penk⁻). `hm2p.patching.statistics.cluster_permutation_comparison()` compares the
types inside such mice with an exact rank permutation test; `within_animal=False`
permutes one label per mouse and cannot separate cell type from mouse. Both report
the smallest p they could give (`p_min`: 0.024 for 3 against 6 cells).
`animal_level_comparison()` needs six mice with both types. The cell-level
Mann-Whitney table is descriptive only.
