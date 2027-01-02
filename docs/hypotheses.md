# Hypotheses

This is the register of the project's hypotheses: what was predicted, how it is measured,
whether it has been tested and what came out. It replaces the separate lists of 2026
(numbers H-N1 to H-N13, H-NEW-1 to H-NEW-10, and H1 to H10 of the plan for the comparison of
the cell types). Section 14 translates the former numbers.

- **Tests and controls:** [stats-strategy.md](stats-strategy.md). The unit is the ROI,
  with one ROI per cell, and a hierarchical bootstrap over mice and then ROIs. Controls
  are made from the recorded cells themselves.
- **Results:** [main findings page](../reports/main-findings/main-findings.html) and its
  [README](../reports/main-findings/README.md), which holds the methods, the intervals and
  the record of the runs.

Penk+ cells are labelled by a Cre-ON virus in Penk-Cre mice, Penk⁻CamKII+ cells by a
Cre-OFF virus. In vivo there are 11 Penk+ and 4 Penk⁻CamKII+ mice with 23 recordings in
the analysis. Lights off means total darkness.

## 1. How to read the tables

Each hypothesis has one of these statuses:

| Status | Meaning |
| --- | --- |
| **Tested, on the main findings page** | Computed on the data in use. The section of the page is named in italics |
| **Tested on data from before December 2026, not repeated** | Computed before stage 1 was run again on 13 December 2026. The numbers do not hold for the data in use |
| **Not tested** | No analysis was found |
| **Not established from the documents** | Code exists, but no outcome is written down |

"Tested" does not mean "supported"; the outcome says which.

- **Two sets of ROIs.** Since 2 January 2027 one ROI per cell is counted: 1,368 ROIs (391
  cell bodies, 366 dendrites, 611 cell-like ROIs). Numbers marked † are those of the
  README for all 2,001 ROIs counted until then. The page shows slightly different values
  for them, with the same sign and the same conclusion. Numbers without a mark are for one
  ROI per cell, or for the behaviour of the mice.
- **Intervals** are 95 % intervals. "Four signals" are calcium events, dF/F0, deconvolved
  dF/F0 and the CASCADE spike rate (Rupprecht et al. 2021).
- **Cell types.** Pairs of values are Penk+ against Penk⁻CamKII+. Up to three p values are
  given: over cells, with the cell types shuffled over mice, and with one value per mouse.
  They are not corrected. Of 181 measures compared over cell bodies 11 have p < 0.05,
  where about 9 are expected by chance, and none remains after correction.
- **Earlier data.** "September 2026" is the first run of the cell-type plan (450 cell
  bodies), "November 2026" the run of `scripts/test_hypotheses.py` (469 cell bodies, 15
  mice, 23 recordings; `results/hypotheses/`). Two p values there are the test per mouse
  and the permutation of whole mice.

The numbers H1.1 to H7.1 are unchanged, because code and documents cite them. Hypotheses
from the other lists continue the numbering of their theme. Some scripts and the files in
`results/hypotheses/` use a few of these numbers for something else; see section 14.

## 2. Activity with movement and light

| No. | Hypothesis | Measure | Status and outcome | Former numbers |
| --- | --- | --- | --- | --- |
| H1.1 | Activity is higher when the mouse moves than when it is still | Ratio of the means, moving to still, per ROI | **Tested, on the main findings page** (*activity*, *responses*). Supported: calcium events 3.4 times† as frequent (2.6 to 4.1); spike rate of cell bodies 2.4 times (1.9 to 2.8), 15 of 15 mice | H-N9 |
| H1.2 | Activity is higher with the lights on than in darkness | Ratio of the means, lights on to off, per ROI | **Tested, on the main findings page** (*activity*, *responses*). Supported: calcium events 1.56 times† as frequent (1.39 to 1.69); spike rate of cell bodies 1.44 times (1.29 to 1.60), 15 of 15 mice | H-N9 |
| H1.3 | The effect of movement depends on the light | (Moving − still) with the lights on, minus the same with them off | **Tested, on the main findings page** (*responses*). Supported as a difference: moving minus still is larger with the lights on in all four signals (events by 0.44 of the mean, 0.24 to 0.59; p < 0.001; 13 or 14 of 15 mice). As a ratio the effect of light is alike when still (events 1.51 times) and moving (1.56 times) | H-N9, theme 2 of the H-NEW list |
| H1.4 | The cell types differ in their level of activity | Spike rate; calcium events per minute | **Tested, on the main findings page** (*types*). Not shown in cell bodies: 0.296 against 0.304 Hz (p = 0.90), 1.96 against 2.04 events per minute (p = 0.72) | Plan H2 |
| H1.5 | The cell types differ in how much activity rises with movement | Ratio moving to still | **Tested, on the main findings page** (*types*). Calcium events of cell bodies rise 2.9 against 1.9 times (p = 0.002, 0.038, 0.050), the same direction in all four signals; does not remain after correction. Penk+ mice were still for more of the recording (34.5 against 21.3 %) | Plan H4 |
| H1.6 | The interaction of movement and light (H1.3) differs between the cell types | Contrast of H1.3, Penk+ against Penk⁻CamKII+ | **Tested, on the main findings page** (*responses*). Not shown in any signal (p = 0.10 to 0.35 over ROIs) | H-N9 |

## 3. Head direction tuning

| No. | Hypothesis | Measure | Status and outcome | Former numbers |
| --- | --- | --- | --- | --- |
| H2.1 | RSP contains cells tuned to head direction | Share of ROIs whose mean vector length exceeds that with activity shifted in time (p < 0.05) | **Tested, on the main findings page** (*tuning*, *responses*). Supported, weak: 15 to 22 %† of ROIs by signal, against 5 to 6 %† with the behaviour of another mouse. In the encoding model heading adds to the prediction in 12 % of cell bodies | H-N1 |
| H2.2 | The cell types differ in the share of tuned cells or the strength of tuning | Share tuned; mean vector length above chance | **Tested, on the main findings page** (*types*, *responses*). Not shown: 19.6 against 19.2 % of cell bodies (p = 0.93); over all ROIs p = 0.22 to 0.86 for the share and 0.43 to 0.94 for the vector length, by signal | H-N2 |
| H2.3 | The cell types differ in the width of tuning | Width of the tuning curve of tuned ROIs | **Tested, on the main findings page** (*responses*). Not shown: curves of Penk+ ROIs are 6 to 11° narrower, p = 0.57 (events), 0.35 (dF/F0), 0.033 (deconvolved) and 0.25 (spike rate), smallest q 0.40 | H-N2 |
| H2.4 | Preferred directions cover all directions evenly | Distribution over tuned ROIs, against what the sampling of head direction in the maze gives | **Not established from the documents.** `scripts/main_findings/tuning/preferred_direction.py` (31 December 2026) makes this test against the two axes of the maze; its outcome is in neither the README nor the page | H-N2 |
| H2.5 | Some cells have a preferred direction that depends on the arm of the maze and not one for the whole maze, more in one cell type | Share of cells whose preferred direction in one zone differs by more than 45° from that in the whole maze | **Not tested.** Related, *types*: a direction measured in one half of the maze does not hold in the other half (projection on it −0.030 and −0.011, where 0 is no agreement; p = 0.48 between the cell types), which an absence of stable tuning would give as well | H-NEW-5 |
| H2.6 | Tuning is sharper when the mouse moves faster, more so in Penk+ cells | Mean vector length by band of speed, with equal sampling of head direction | **Not tested** | H-NEW-7 |

## 4. Head direction and activity in light and darkness

| No. | Hypothesis | Measure | Status and outcome | Former numbers |
| --- | --- | --- | --- | --- |
| H3.1 | Tuning to head direction is weaker in darkness | Share tuned and mean vector length, lights on against off | **Tested, on the main findings page** (*responses*). Supported in part: 5 to 7 points fewer ROIs are tuned in the dark in all four signals (p = 0.006 to 0.015). With equal numbers of events the difference in mean vector length is not shown (0.018, −0.006 to 0.046, p = 0.14, 400 ROIs). In the data of November 2026 the uncorrected vector length was higher in the dark (p = 0.012), and no difference was shown with matched sampling of head direction (p = 0.12) | H-N3 |
| H3.2 | The preferred direction shifts between light and darkness | Angle between preferred directions from separate halves of the recording, across light conditions minus within one | **Tested, on the main findings page** (*responses*). Shown in the spike rate only: 7.3° (2.6 to 12.9, p = 0.002; 56° across against 49° within); dF/F0 3.7° (p = 0.082), deconvolved 4.1° (p = 0.12), events 3.3° (p = 0.18) | H-N3 |
| H3.3 | The tuning curve keeps its shape in darkness | Rank correlation of curves from separate halves, within a light condition and across | **Tested, on the main findings page** (*responses*). Lower across than within by 0.037 in the spike rate (p < 0.001) and 0.029 in the deconvolved signal (p = 0.002), not shown in dF/F0 (p = 0.18) and events (p = 0.35). The criterion first set (> 0.5) cannot be applied, because the correlation within one condition is only 0.09 to 0.15 | H-N3 |
| H3.4 | **Central hypothesis.** The tuning of one cell type depends more on visual cues than that of the other | H3.1 and H3.2, Penk+ against Penk⁻CamKII+ | **Tested, on the main findings page** (*responses*, *types*). Not shown: loss of tuned ROIs in the dark 5 against 4, 5 against 10, 5 against 9 and 6 against 8 points (events, dF/F0, deconvolved, spike rate; p = 0.13 to 0.81); change of vector length p = 0.43 to 0.67; change of preferred direction p = 0.20 to 0.60 | H-N4 |
| H3.5 | The cell types differ in how much activity changes with the light | Ratio of spike rate, lights on to off | **Tested, on the main findings page** (*types*). Not shown over cell bodies: 1.41 against 1.50 times (p = 0.48). Per mouse 1.30 against 1.45 times (p = 0.076); the raw fluorescence of the neuropil rises by 0.7 against 4.5 % (p = 0.034 per mouse), so this can be a difference between the groups of mice | H-N9, light composite (section 13) |
| H3.6 | In darkness the represented head direction drifts away from the true one (compare Ajabi et al. 2023), sooner or faster in one cell type | Error of the population decoder against time since lights-off, compared with time since lights-on | **Tested, on the main findings page** (*decoding*). Not shown: growth of the error in the dark minus in the light 0.2°† (−7.1 to 12.7); by cell type 6.8 against 5.1° (p = 0.70). With errors near 80° a drift of a few tens of degrees would not be seen. Drift of single cells was not measured | H-N5, H-NEW-1 |
| H3.7 | Drift within a dark minute is not monotonic: it is followed by partial re-anchoring | Preferred direction or decoding error in parts of the dark minute | **Not tested** | H-NEW-9 |
| H3.8 | The state of the population at lights-off predicts how far it then drifts | Population vector before lights-off against later decoding error | **Not tested** | H-NEW-10 |
| H3.9 | The cell types differ in their response at the switches of the lights and in how fast tuning recovers after lights-on | Change of activity around the switch; tuning against time since lights-on | **Tested, on the main findings page** (*types*). Spike rate of cell bodies at lights-on +0.49 against +0.36 of the mean (p = 0.49), at lights-off −0.09 against −0.32 (p = 0.060, 0.044, 0.034); does not remain after correction. Recovery of tuning was tested in September 2026 only (p > 0.33 and > 0.29) | H-N6, H-NEW-6, plan H5 |
| H3.10 | The peak of the HD tuning curve (gain) differs between light and darkness, and the change differs between the cell types | Height of the peak, lights on against off; gain index | **Tested on data from before December 2026, not repeated.** November 2026: higher in the light by 0.012 over cells (p < 0.0001); cell types p = 0.28 and 0.39. Per recording, July 2026: −0.006 (p = 0.56), and with matched sampling p = 0.54 and 0.87 | H-N12 |

## 5. Behaviour in the maze

| No. | Hypothesis | Measure | Status and outcome | Former numbers |
| --- | --- | --- | --- | --- |
| H4.1 | The two groups of mice move differently | Time still, speed, angular head velocity | **Tested, on the main findings page** (*types*, *responses*). Not shown: still 34.5 against 21.3 % of the recording (p = 0.34 per mouse); median speed while moving 5.1 against 5.4 cm/s (p = 0.53); median angular head velocity 48.3 against 48.5°/s (p = 0.96) | None |
| H4.2 | The two groups of mice explore the maze differently | Moves between squares, squares visited, dead ends, choices at junctions | **Tested, on the main findings page** (*exposure*, *strategy*). Not shown: 11 measures at the first recording (p = 0.28 to 1.0); of 112 measures of strategy 2 have p < 0.05, smallest q 0.99 | None |
| H4.3 | Mice behave differently in darkness | Time still, speed, peeks, entropy of choices, routes; lights on against off | **Tested, on the main findings page** (*darkness*, *strategy*). Supported in part: still for 35.9 against 41.5 % of the time (−5.2 points, −10.4 to −0.5) and 0.59 more peeks per minute (0.31 to 0.93) with the lights on, both confined to about 20 s after lights-on. On the right side of the maze mice turn in towards the centre in 57 against 36 % of passes (14 of 14 mice). Head speed, angular head velocity, dead-end entries and entropy of the arm taken do not differ. Coverage of the maze, June 2026 data: 0.400 against 0.337 (p = 0.0003) | None |
| H4.4 | The change of behaviour with the light differs between the two groups of mice | Measures of H4.3, lights on minus off, by group | **Tested, on the main findings page** (*darkness*). Not shown for any measure (p = 0.28 to 1) | None |
| H4.5 | The cell types differ in how visual input changes their activity beyond HD tuning | Light effect; correlation between ROIs, lights on minus off; distance between light and dark states in an embedding | **Tested, on the main findings page** (*responses*). Not shown: light effect p = 0.22 to 0.75 by signal; change of the correlation between ROIs p = 0.61 (events) and 0.99 (spike rate). The embedding (CEBRA) was not computed | None |
| H4.6 | Mice whose coverage of the maze falls most in darkness have the HD tuning that darkness disrupts most | Spearman correlation over mice | **Not tested** | Behaviour plan H7 |
| H4.7 | The more of the maze a mouse covers in an epoch, the better head direction is decoded in it | Spearman correlation of coverage and decoding error over epochs of 1 min (prediction below −0.3) | **Not tested** | H-N11 |

## 6. Place

| No. | Hypothesis | Measure | Status and outcome | Former numbers |
| --- | --- | --- | --- | --- |
| H5.1 | RSP cells carry information about place | Share of ROIs whose spatial information exceeds that with activity shifted in time | **Tested, on the main findings page** (*tuning*, *responses*, *model*). Supported, weak: 20 to 27 %† of ROIs by signal; 26 % of cell bodies (events). In the encoding model place adds in 22 % and place by heading in 29 % of cell bodies. Heading and place are only partly separable in this maze (*sampling*) | H-N1 |
| H5.2 | The cell types differ in spatial tuning | Share tuned; spatial information | **Tested, on the main findings page** (*types*, *responses*). Not shown: 26.9 against 25.0 % of cell bodies (p = 0.75); over all ROIs p = 0.19 to 0.99 by signal | Plan H10 |
| H5.3 | Spatial tuning is weaker in darkness | Share tuned, lights on against off; prediction by the map from the other light condition | **Tested, on the main findings page** (*responses*). No consistent change of the share tuned over the signals. A map from the other light condition predicts events less well by 0.027 bits per event (−0.004 to 0.067, p = 0.088) | H-N3 (place) |
| H5.4 | Activity depends on how long ago a place was visited, differently in the two cell types | Familiarity of squares; time since the last visit of a dead end | **Tested on data from before December 2026, not repeated.** Cell types, September 2026: p > 0.34. Time since the last visit of a dead end had an effect in October 2026 that was due to immediate re-entries; it was not detected in November | Plan H10 |

## 7. Population decoding

The decoder in use takes the tuning curves as means of independent Poisson likelihoods,
with the distribution of heading as prior and its weight chosen in the training data.

| No. | Hypothesis | Measure | Status and outcome | Former numbers |
| --- | --- | --- | --- | --- |
| H6.1 | Head direction can be decoded from the population (prediction: error below 30°) | Median absolute error on held-out data, against heading shifted in time | **Tested, on the main findings page** (*decoding*). Above chance, far from the prediction: 78 against 90°†; 11.3° better than with shifted heading, 23 of 23 recordings. The quarter of a maze square alone gives 33°, and a decoder fitted in one part of the maze does not carry over to the other (92 against 71°†) | H-N7 |
| H6.2 | Decoding is worse in darkness | Error, lights off minus on, with equal training data | **Tested, on the main findings page** (*decoding*). Not shown: 0.1°† (−4.0 to 6.1). A decoder fitted in the dark and tested in the light is 2.7° worse on moving frames (0.6 to 8.3, p = 0.006); the other three comparisons between the lights show no cost | H-N7 |
| H6.3 | Decoding differs between the cell types | Error on frames in which the mouse moves | **Tested, on the main findings page** (*decoding*). Not shown: 79.4 against 80.7°† (p = 0.66). Over all frames the error is lower in Penk+ recordings, which follows from their longer immobility | H-N7, plan H7 |
| H6.4 | Decoding from Penk⁻CamKII+ cells holds up better in darkness | Error, lights off minus on, by cell type; cost of a light-fitted decoder in the dark | **Tested, on the main findings page** (*decoding*). Not shown: 3.6 against 1.0° (p = 0.51); cost 2.5 against 0.2° (p = 0.34) | H-NEW-2 |
| H6.5 | Population activity lies on a ring that follows head direction (Chaudhuri et al. 2019), more clearly in one cell type | Angle in the plane of the first principal components against head direction | **Tested on data from before December 2026, not repeated.** September 2026: correlation near 0 in both, cell types p > 0.22 and > 0.45 | Plan H7 |

## 8. Agreement between signals

| No. | Hypothesis | Measure | Status and outcome | Former numbers |
| --- | --- | --- | --- | --- |
| H7.1 | The results agree between the activity signals | Direction and test in calcium events, dF/F0, deconvolved dF/F0 and spike rate | **Tested, on the main findings page** (*responses*, *checks*). Supported for movement, light, tuning and the loss of tuned ROIs in the dark, which have the same sign in all four. The effect of light on the correlation between ROIs has opposite signs in events and spike rate | None |

## 9. Turning and speed

| No. | Hypothesis | Measure | Status and outcome | Former numbers |
| --- | --- | --- | --- | --- |
| H8.1 | Activity is graded with running speed and with angular head velocity (compare Keshavarzi et al. 2022) | Rank correlation with speed during movement, and with angular head velocity; contribution of turning speed to the encoding model | **Tested, on the main findings page** (*responses*, *model*). Supported in a minority: 15 to 24 %† of ROIs rise with speed (2.5 % by chance); turning speed adds to the model in 17 % of cell bodies, and in 18 % within the dark frames alone. With speed held constant 15 to 20 % of ROIs rise with angular head velocity in dF/F0, deconvolved signal and spike rate, but no more than by chance in calcium events (2.4 %) | H-N8 |
| H8.2 | The cell types differ in their coding of angular head velocity, and in its change in darkness | Share of ROIs that rise with angular head velocity; difference between left and right turns in the held-out half, lights on minus off | **Tested, on the main findings page** (*responses*, *types*). Fewer Penk+ ROIs rise with angular head velocity in three of four signals (spike rate 19 against 29 %†), smallest q 0.17†; in cell bodies alone not shown (p = 0.14 to 0.80). Change of the left–right difference with the light: p = 0.022 (spike rate), 0.057, 0.26 and 0.42 in the others, smallest q 0.39 | H-N8, H-NEW-4, plan H3 |
| H8.3 | Turning and speed predict the activity of Penk+ cells best, heading and light that of Penk⁻CamKII+ cells | Share of cell bodies in which a group of regressors improves the prediction of held-out activity (Hardcastle et al. 2017) | **Tested, on the main findings page** (*model*, *types*). Calcium events: speed and movement 45.6 against 27.7 % (p = 0.019, 0.037, 0.106), place by heading 24.1 against 40.3 % (p = 0.023, 0.038, 0.106), heading 9.6 against 17.6 % (p = 0.20), lights 27.8 against 30.3 % (p = 0.68). None remains after correction | Plan H8 |
| H8.4 | Penk+ cells respond at the onset of head turns, as strongly in darkness as in the light | Calcium events aligned to the onset of turns (angular head velocity above threshold after at least 0.5 s below it), by light condition, against activity shifted in time at matched speed | **Not tested.** H8.1 and H8.2 cover angular head velocity as a graded variable only | Role 5 of the coding candidates |

## 10. Cell types: properties of the activity and shared activity

| No. | Hypothesis | Measure | Status and outcome | Former numbers |
| --- | --- | --- | --- | --- |
| H9.1 | The calcium events of the cell types differ in shape and timing | Width, half-decay time, intervals between events | **Tested, on the main findings page** (*types*). Width 0.53 against 0.47 s (p = 0.28) and half-decay time 0.36 against 0.30 s (p = 0.125) do not differ. Intervals are more irregular in Penk+ cell bodies (coefficient of variation 1.29 against 1.08; p = 0.003, 0.037, 0.106); does not remain after correction. The longer and rarer events of Penk+ cells of September 2026 rest on the earlier data | Plan H2 |
| H9.2 | Penk+ cells respond at the onset of movement and then fall, Penk⁻CamKII+ cells stay active | Response at the onset against the later level; decay at rest | **Tested on data from before December 2026, not repeated.** September 2026: p > 0.49 and > 0.06. Related, *responses*: the rise at the start and the fall at the stop of movement do not differ between the cell types (p = 0.19 to 0.80), nor does the time constant of the activity (*timescales*, p = 0.98) | Plan H4 |
| H9.3 | Penk+ cells signal that the mouse is running and not how fast | Step between still and running; correlation with speed within runs | **Tested on data from before December 2026, not repeated.** November 2026: 59 against 45 % of cells step up when the mouse runs, 10 against 6 % follow graded speed. See H1.5 and H8.1 for the data in use | Plan, follow-up of October 2026 |
| H9.4 | The cell types differ in how varied their cells are, or can be told apart from several measures together | Dispersion over cells; classifier tested on a mouse left out | **Tested on data from before December 2026, not repeated.** September 2026: Penk⁻CamKII+ cells less dispersed (ratio 0.77, p = 0.002); classifier 0.69 balanced accuracy (p = 0.055), 0.45 once each recording was centred. Related, *types*: properties that need no behaviour tell the cell type of a left-out mouse (area under the curve 0.98, p = 0.004), by signal size and ROI (0.84) and not by timing (0.73, p = 0.11) | Plan H6 |
| H9.5 | Penk+ cells follow the activity of the other cells of the recording more closely (population coupling, Okun et al. 2015) and lead it | Rank correlation between cell bodies, before and after the encoding model; lag | **Tested, on the main findings page** (*types*, *population*). Not shown: correlation with the mean of the other cell bodies 0.148 against 0.110 (p = 0.20); difference in the median correlation between pairs 0.007 (−0.026 to 0.032, p = 0.58), after the model −0.005 (p = 0.90). Lead and lag were not analysed on these data | Plan H9 |
| H9.6 | Penk+ cells carry information in joint activity: pairs are active together more often than their rates predict, and assemblies recur at places or events in the maze | Coincident events against onsets jittered by ±5 s, with equal rates; assemblies | **Not tested.** H9.5 covers the correlation between pairs only | Role 3 of the coding candidates |
| H9.7 | The Penk+ population marks the episode, such as the light epoch or the time within the recording, better than position or head direction, and changes faster over the recording | Decoding of the epoch; similarity of the population vector against the time between epochs (Rubin et al. 2015) | **Tested on data from before December 2026, not repeated.** October 2026 (`hm2p.analysis.temporal_context`, CASCADE spikes): activity changes slowly over the recording in both cell types (about 35 % of cells in each, 5 % expected). The epoch is decoded above chance in Penk+ recordings (by 0.12, p = 0.001 over mice), but in no single recording beyond a control that keeps the slow change. No measure differs between the cell types (q ≥ 0.31) | Role 2 of the coding candidates |

## 11. Dendrites and neuropil

| No. | Hypothesis | Measure | Status and outcome | Former numbers |
| --- | --- | --- | --- | --- |
| H10.1 | Dendrites are less tuned to head direction than cell bodies, and lose more of their tuning in darkness | Share tuned and mean vector length above chance, by kind of ROI | **Tested, on the main findings page** (*responses*). Not shown: dendrites are tuned 0.4 to 4.6 points less often (p = 0.26 to 0.89); vector length 0.019 lower in the spike rate (p = 0.051) and 0.016 in the deconvolved signal (p = 0.053). The change with the light has not been compared between the two kinds | H-N section 5.1, 5.2 |
| H10.2 | A difference between the cell types depends on the compartment | Penk+ against Penk⁻CamKII+ within cell bodies and within dendrites | **Tested, on the main findings page** (*responses*). No difference in the share tuned to head direction in cell bodies (p = 0.39 to 0.99) or dendrites (p = 0.57 to 1.0). The interaction itself was not tested | H-N section 5.3 |
| H10.3 | The neuropil is tuned to head direction, its tuning falls more in darkness than that of cell bodies, and differs between the two groups of mice | Tuning of the neuropil trace; change with the light in a cell body and in the neuropil around it | **Tested on data from before December 2026, not repeated.** November 2026: the change of vector length with the light in a cell body goes with that in its neuropil (Spearman 0.149, p = 0.0012, 469 cell bodies). Whether the neuropil itself is tuned, and whether it differs between the groups (`scripts/run_neuropil_hd_control.py`), is not established from the documents | H-N10, H-NEW-3 |
| H10.4 | The ratio of HD information in the neuropil to that in the cell body differs between the cell types | Information of the neuropil over that of the cell body | **Not tested** | H-NEW-8 |

## 12. Junctions, memory and syllables

| No. | Hypothesis | Measure | Status and outcome | Former numbers |
| --- | --- | --- | --- | --- |
| H11.1 | Activity and HD tuning at junctions differ from those in corridors | Activity; mean vector length; lights on against off at junctions | **Tested on data from before December 2026, not repeated.** November 2026: activity alike in dF/F (p = 0.73), higher at junctions in spikes (by 0.0015, p = 0.009); vector length lower at junctions by 0.052 (p < 0.0001), without a control for the sampling of head direction. At junctions it was higher in the dark by 0.041 over cells (p = 0.0014), not shown per recording (p = 0.29) or with matched sampling (p = 0.17 and 0.13, July 2026) | H-N13 |
| H11.2 | Activity before a junction predicts the arm the mouse takes, differently in the two cell types | Share of ROIs that differ by the coming arm within the same junction and arm of origin | **Tested, on the main findings page** (*junctions*, *walls*). Not shown: 5 to 6 %† of ROIs in the second before the junction, no more than with the behaviour of another mouse; cell types 4.8 against 2.5 % of cell bodies (p = 0.52). After the junction 9 to 13 %† differ by the arm taken, against 4 to 5 %† | Plan H10, maze ideas 3.4 |
| H11.3 | Activity carries the way the mouse has come | Passes with the same movement at the first junction after a dead end, entered before by one or the other arm | **Tested, on the main findings page** (*junctions*). Not shown in single ROIs: 5 to 8 %† tell them apart, 4 to 6 %† with the behaviour of another mouse. Not tested for the population | Maze memory and planning |
| H11.4 | Population activity carries the next dead end, the distance still to go, and the origin and destination of a trip | Cross-validated decoding and partial rank correlation, against activity shifted in time | **Tested on data from before December 2026, not repeated.** Not supported: positive results of October 2026 were explained by posture and direction of travel; in November planning and distance to go were not detected even before those controls. Too few repeated trips to test origin and destination (text in `scripts/templates/rsp_maze_report.html`) | Maze memory and planning (`mazemem`) |
| H11.5 | Activity at a move scales with how improbable the move is, given the mouse's own habits | Negative log probability of the move under a first-order Markov model (maze of Rosenberg et al. 2021) | **Not tested** | Maze ideas 3.9 |
| H12.1 | Activity differs between movement syllables, more in one cell type | Share of ROIs that differ between syllables beyond movement state and speed | **Tested, on the main findings page** (*responses*). Supported: 23 to 39 % of ROIs (5 % expected). Cell types not shown (p = 0.11 to 0.88; spike rate 41 against 33 %, p = 0.27) | Plan H4, plan H10 |
| H12.2 | The syllable in the second before a T-junction predicts the turn, more so in the light | Mutual information between syllable and turn, with the arm of origin held constant (syllables of Weinreb et al. 2024) | **Not tested** | Syllable plan M3 |

## 13. Composite scores and proposed experiments

### Composite scores of the cell-type comparison

Fixed on 2 October 2026 (`scripts/run_celltype_composites.py`). For each measure the
median over the cells of a mouse is taken, with the sign set so that higher means more
coupled, and ranked over the 15 mice; the score of a mouse is the mean of its ranks. The
test is one-sided in the stated direction, by exact permutation of the cell types over the
mice (1,365 assignments), with each mouse left out in turn.

| Score | Direction | Measures |
| --- | --- | --- |
| Running coupling | Penk+ higher | Movement modulation (dF/F); correlation with fast against slow movement in corridors (spikes); speed during events; share of events while active; step between still and running (spikes) |
| Light coupling | Penk⁻CamKII+ higher | Share of events with the lights on; light modulation; late rise after lights-on; early fall after lights-off; loss of modulation by angular head velocity in the dark at matched speed; part of the encoding model due to the light |

Outcome: p = 0.037 (running) and 0.009 (light) on 2 October 2026, p = 0.12 and 0.10 after
the run of November 2026; not computed since. The measures were chosen after the first
results had been seen, so only new mice can confirm them. The single measures on the data
in use are H1.5, H3.5, H3.9 and H8.3.

The index of visual dependence proposed for H3.4 (sum of z scores of the loss of vector
length, the shift of the preferred direction and the loss of correlation between the
tuning curves) has no recorded outcome.

### Proposed experiments

1. More Penk⁻CamKII+ mice (4 so far against 11), with the composite scores as defined
   above as the confirmatory test.
2. The same promoter and indicator for both cell types, or two colours in one mouse. At
   present virus and cell type cannot be separated.
3. Head-fixed imaging on a treadmill with controlled visual flow, to separate running from
   visual input.
4. Slice recordings of both cell types in the same slices, from 2 or 3 more mice.
5. In tissue: *Penk* with *Cxcl14* (RNAscope), for the relation to the low-rheobase
   neurons of superficial RSP.

Manipulation of cholinergic input and imaging under an opioid antagonist were also named.

### Slice recordings (in vitro)

The results are kept apart from the work in vivo: [ephys](../reports/patching/ephys.html),
[morphology](../reports/patching/morphology.html). The hypothesis (plan H1) was that Penk+
cells are the low-rheobase neurons of Brennan et al. 2020. It is not supported: in the one
mouse with both types (3 Penk+ and 6 Penk⁻ cells) input resistance and rheobase do not
differ. In that mouse Penk+ cells reach more spikes per step (20 against 14.5, p = 0.024)
and have a lower spike threshold (p = 0.048). No difference in shape was found in 28
reconstructed cells.

## 14. Former numbers

| List | Former number → number here |
| --- | --- |
| H-N (neural hypotheses) | H-N1 → H2.1, H5.1; H-N2 → H2.2, H2.3, H2.4; H-N3 → H3.1, H3.2, H3.3, H5.3; H-N4 → H3.4; H-N5 → H3.6; H-N6 → H3.9; H-N7 → H6.1, H6.2, H6.3; H-N8 → H8.1, H8.2; H-N9 → H1.1, H1.2, H1.3, H1.6, H3.5; H-N10 → H10.3; H-N11 → H4.7; **H-N12 → H3.10**; **H-N13 → H11.1**; sections 5.1 to 5.3 → H10.1, H10.2 |
| H-NEW | H-NEW-1 → H3.6; H-NEW-2 → H6.4; H-NEW-3 → H10.3; H-NEW-4 → H8.2; H-NEW-5 → H2.5; H-NEW-6 → H3.9; H-NEW-7 → H2.6; H-NEW-8 → H10.4; H-NEW-9 → H3.7; H-NEW-10 → H3.8 |
| Cell-type plan, H1 to H10 without a decimal | H1 → slice recordings, section 13; H2 → H1.4, H9.1; H3 → H8.2; H4 → H1.5, H9.2, H12.1; H5 → H3.9; H6 → H9.4; H7 → H6.3, H6.5; H8 → H8.3; H9 → H9.5; H10 → H5.2, H5.4, H11.2, H12.1 |
| Single items | Behaviour plan H7 → H4.6; syllable plan M3 → H12.2; maze ideas 3.4 → H11.2 and 3.9 → H11.5; maze memory and planning → H11.3, H11.4; coding candidates, role 2 → H9.7, role 3 → H9.6 and role 5 → H8.4 |

H-N12 and H-N13 are the names used in `src/hm2p/analysis/run.py`,
`src/hm2p/analysis/save.py` and `tests/analysis/`.

**The same number means something else in some code.** `scripts/test_hypotheses.py`,
`scripts/run_gain_junction_controls.py` and `results/hypotheses/` use these numbers
differently:

| Number there | Meaning there | Here |
| --- | --- | --- |
| H3.4b | Shift of the preferred direction, cell types | H3.4 |
| H4.1a, H4.1b | Speed and fraction of time active, cell types | H4.1 |
| H4.4 | Fraction of time active, light against dark | H4.3 |
| H4.5 | Change of speed with the light, cell types | H4.4 |
| H6.1, H6.2 | Peak of the HD tuning curve, light against dark and cell types (H-N12) | H3.10 |
| H7.1, H7.2, H7.3 | Activity, HD tuning, and HD tuning in light against dark at junctions (H-N13) | H11.1 |

The `scripts/run_celltype_*.py` scripts use H2 to H10 of the cell-type plan; they are not
themes 2 to 10 of this file.

## 15. References

- Ajabi et al. 2023. "Population dynamics of head-direction neurons during drift and
  reorientation." Nature 615(7954):892–899. doi:10.1038/s41586-023-05813-2
- Brennan EKW, Sudhakar SK, Jedrasiak-Cape I, John TT, Ahmed OJ. 2020. "Hyperexcitable
  Neurons Enable Precise and Persistent Information Encoding in the Superficial
  Retrosplenial Cortex." Cell Reports 30:1598–1612. doi:10.1016/j.celrep.2019.12.093
- Chaudhuri R, Gerçek B, Pandey B, Peyrache A, Fiete I. 2019. "The intrinsic attractor
  manifold and population dynamics of a canonical cognitive circuit across waking and
  sleep." Nature Neuroscience 22:1512–1520. doi:10.1038/s41593-019-0460-x
- Hardcastle K, Maheswaranathan N, Ganguli S, Giocomo LM. 2017. "A Multiplexed,
  Heterogeneous, and Adaptive Code for Navigation in Medial Entorhinal Cortex." Neuron
  94:375–387. doi:10.1016/j.neuron.2017.03.025
- Keshavarzi et al. 2022. "Multisensory coding of angular head velocity in the retrosplenial
  cortex." Neuron 110(3):532–543. doi:10.1016/j.neuron.2021.10.031
- Okun M, Steinmetz NA, Cossell L, et al. 2015. "Diverse coupling of neurons to
  populations in sensory cortex." Nature 521:511–515. doi:10.1038/nature14273
- Rosenberg M, Zhang T, Perona P, Meister M. 2021. "Mice in a labyrinth show rapid
  learning, sudden insight, and efficient exploration." eLife 10:e66175.
  doi:10.7554/eLife.66175
- Rubin A, Geva N, Sheintuch L, Ziv Y. 2015. "Hippocampal ensemble dynamics timestamp events in
  long-term memory." eLife 4:e12247. doi:10.7554/eLife.12247
- Rupprecht P, Carta S, Hoffmann A, et al. 2021. "A database and deep learning toolbox for
  noise-optimized, generalized spike inference from calcium imaging." Nature Neuroscience
  24:1324–1337. doi:10.1038/s41593-021-00895-5
- Weinreb C, Pearl JE, Lin S, et al. 2024. "Keypoint-MoSeq: parsing behavior by linking
  point tracking to pose dynamics." Nature Methods 21:1329–1339.
  doi:10.1038/s41592-024-02318-2
