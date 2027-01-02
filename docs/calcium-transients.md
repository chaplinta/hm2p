# Calcium transients: start, peak and end of each event

Stage 4 writes two kinds of calcium events to `ca.h5`:

| Datasets | Detector | Code |
| --- | --- | --- |
| `event_masks`, `noise_probs` | percentile noise model (Voigts & Harnett 2020) | `hm2p.calcium.events` |
| `transients/*`, `transients_roi/*`, `transient_masks` | noise-referenced peaks, measured one by one | `hm2p.calcium.transients` |

The second was added on 2026-12-21. The first is unchanged and still written.
Stage 5 copies both into `sync.h5`.

Stage 6 uses the transients where `sync.h5` has them
(`hm2p.analysis.run.event_inputs`): its `events` signal is `transient_masks`,
and the event rates per condition count the onset of each transient. For a
`sync.h5` without the table it falls back to `event_masks`. `analysis.h5`
records which was used in the root attribute `event_source`.

## Stored data

On 2026-12-22 the table was added to the 26 `ca.h5` files of the stage 4 run of
2026-12-18 with `scripts/pipeline/run_transients.py` (code of commit `2251119`; 99,791
transients; every dataset and attribute that was in the files before is
unchanged) and the files were uploaded as new versions. Stage 5 was then run
again for all 26 sessions: the `sync.h5` files hold the same table, and every
dataset and attribute they had before is unchanged. `analysis.h5` is from
2026-12-18 and does not use the transients until stage 6 is run again.

## Why a second detector

The percentile detector takes its noise level from percentiles of the trace
(40th percentile as the centre, 90th minus 10th as the spread). In an active
cell those percentiles lie inside the activity. On the stage 4 run of
2026-12-18 (393 counted soma and 616 counted dendrites of the 23 sessions not
excluded):

- the level an event has to reach is 2.0 to 10.0 times the frame-to-frame noise
  across soma (10th to 90th percentile) and follows the CASCADE spike rate
  (Spearman ρ +0.82);
- every trace has close to the same share of its frames inside events (median
  8 % in soma), and the number of events per soma is 32, 38, 46 and 39 by
  quarter of CASCADE rate, against 17, 36, 58 and 97 CASCADE bursts of at least
  one expected spike;
- one event often holds several transients (61 % of soma events hold three or
  more expected spikes), and the onset frame is a median of 0.31 s before the
  steepest rise, because the detector smooths over 3 frames in both directions.

Event counts from that detector are therefore not comparable between cells, and
its events have no usable start and end. The checks are on
`reports/qc/qc-events.html` (`hm2p.qc.events`).

## The rule

Per ROI (`hm2p.calcium.transients.detect_transients_single`):

1. **Noise**: median absolute deviation of the frame-to-frame differences of
   dF/F, divided by √2. Frames where the neuropil-corrected trace is at its
   floor (the FISSA trace is exactly 0 in a median of 23 % of frames) and masked
   frames are left out.
2. **Resting level**: the most common value of the trace smoothed with a
   Gaussian of one frame (mode of a histogram with bins of a quarter of the
   noise). The median is not used because it rises in active cells.
3. **Transient**: a peak of the smoothed trace at least `k` noise SDs above the
   resting level that stands out from the trace around it by at least `k` SDs
   (peak prominence, `scipy.signal.find_peaks`). Peaks closer than 0.3 s are one
   transient. A transient is not reported if its largest value is on a masked
   frame, or if its amplitude (below) is less than `k` SDs: a ripple on a
   plateau, or the frames after a single dark frame (0.85 % of the peaks on the
   run of 2026-12-18).
4. **Measures**, on the unsmoothed trace unless stated:

| Dataset in `transients/` | Meaning |
| --- | --- |
| `roi` | row of the ROI in `dff` |
| `base` | level just before the rise: median of the three frames ending at the lowest point of the smoothed trace in the 3 s before the peak (or since the previous peak); not below the resting level |
| `onset_frame`, `onset_time` | where the line through the steepest rise meets the base level (sub-frame) |
| `peak_frame`, `peak_time` | largest value within one frame of the detected peak |
| `amplitude` | peak minus base (dF/F) |
| `half_decay_s` | time from the peak until the smoothed trace is half-way back to base; for a transient of one or two frames, where the smoothed trace is at that level already at the peak, the unsmoothed trace is followed (1.5 % of transients) |
| `end_frame`, `end_time` | first time after the peak that the smoothed trace is down to 20 % of the amplitude above base (or within one noise SD of base, if that is higher) |
| `cut` | the next transient started before the end; `end_*` is NaN |
| `width_s` | full width at half amplitude |
| `rise_s` | onset to peak |

`transients_roi/` holds `count`, `noise_sd`, `resting_level` and `threshold`
per ROI. `transient_masks` is true from the onset to the end of each transient
(to the onset of the next one where `cut`). Times are interpolated from
`frame_times` and share its convention (the time each frame ends); no
correction is made for where in the frame the ROI is scanned, which is up to
one frame period (0.1 s).

The root attributes `transient_threshold_sd` and `transient_method` record the
setting.

## Choice of the threshold

`k` = 5 (`THRESHOLD_SD`; parameter `transient_threshold_sd` of
`hm2p.calcium.run.run`). Downward deflections cannot be calcium transients, so
the same rule applied to the mirror image of a trace about its resting level
counts false transients (the control of Dombeck et al. 2010). The FISSA trace
has no noise below its floor, so the control was run on `F_raw - 0.7 * Fneu_raw`:

| `k` | mirror / upright, soma | dendrites | CASCADE bursts without a transient, soma | transients with < 0.5 expected spikes, soma |
| --- | --- | --- | --- | --- |
| 3.5 | 19 % | 5 % | 4 % | 20 % |
| 4 | 15 % | 4 % | 6 % | 14 % |
| 5 | 10 % | 2 % | 12 % | 6 % |
| 6 | 7 % | 1 % | 19 % | 3 % |

The table was made on 2026-12-21, before stage 4 subtracted the detector offset
from raw F (added 2026-12-26). On the files of 2026-12-27, 39 % of the CASCADE bursts
in counted soma have no transient, against 12 % in the table. These bursts are
small (their dF/F peaks at a median of 3.3 noise SDs), and the number of
transients is about the same as before (24,279 against 24,256 in counted soma).
The threshold was not changed.

At `k` = 5 the mirror ratio is 5 to 6 % in the three less active quarters of
soma and 15 % in the most active quarter. The plain trace of active soma has
downward dips of its own (the fixed neuropil coefficient over-subtracts while
the neuropil is active), so the value there is an upper bound.

With `k` = 5 the number of transients per soma follows the number of CASCADE
bursts (Spearman ρ 0.88; 0.32 for the percentile detector), with a median of 52
transients per soma (10th to 90th percentile 18 to 118).

## Accuracy of the measures

Not in the repository: an exploratory test in which transients of known onset
and decay (rise time constant 0.05 s; decay 0.3, 0.6 or 1.2 s) were added to
the real traces of 136 soma away from their own activity, and detected and
measured with this rule.

- Found: 4 % of transients 5 noise SDs high, 74 to 94 % at 8 SDs (most to least
  active quarter of cells), 94 to 100 % at 12 SDs. The percentile detector
  finds 6 to 92 % at 8 SDs.
- Onset: a median of 0.035 s early; 90 % within 0.07 s for transients of 8 SDs
  or more (the frame period is 0.10 s).
- Half-decay: true 0.25, 0.46 and 0.88 s measured as 0.29, 0.48 and 0.86 s
  (medians at 8 SDs); spread per transient ±0.05 to 0.15 s.
- End (20 % of amplitude): true 0.63, 1.14 and 2.14 s after the onset measured
  as 0.63, 1.10 and 2.01 s (medians at 12 SDs).

All 26 recordings were read on sheets of example traces (up to eight ROIs, two
60 s stretches each). Limits seen:

- a rise shorter than a frame cannot be measured, and decays are 2 to 5 frames
  long, so kinetics are better averaged per cell than read per transient;
- a peak of a single frame is lowered by the one-frame smoothing and can fall
  below the threshold;
- a few ROIs have slowly wandering traces without sharp transients (their FISSA
  trace never reaches its floor); the rule marks their slow humps. A median
  `rise_s` above 1 s is one sign of such an ROI;
- the one GCaMP8f animal (1115816, 4 counted soma) has a median half-decay of
  0.18 s, against 0.29 s over the counted soma of the GCaMP7f animals. Three
  GCaMP7f animals are as low (0.18 to 0.19 s), so a cell's decay does not tell
  the indicators apart. (Until 2026-12-25 the animal sheet had the indicators of
  1115816 and 1116663 exchanged, and this point compared the wrong animal.)

## Adding the table to existing files

Stage 4 writes the table when it runs. For `ca.h5` files that exist already,
`scripts/pipeline/run_transients.py` computes it from the stored dF/F without repeating
neuropil correction or spike inference:

```bash
python scripts/pipeline/run_transients.py --ca-root <dir with sub-*/ses-*/ca.h5> --out-root <new dir>
```

`--in-place` changes the files under `--ca-root`; `--upload` puts each changed
file at `calcium/<sub>/<ses>/ca.h5` in the derivatives bucket as a new version.
Stage 5 has to be run again for the table to reach `sync.h5`.

## References

- Voigts J, Harnett MT. 2020. "Somatic and dendritic encoding of spatial variables in retrosplenial cortex differs during 2D navigation." Neuron 105:237–245. doi:10.1016/j.neuron.2019.10.016. https://github.com/jvoigts/cell_labeling_bhv
- Dombeck DA, Harvey CD, Tian L, Looger LL, Tank DW. 2010. "Functional imaging of hippocampal place cells at cellular resolution during virtual navigation." Nature Neuroscience 13:1433–1440. doi:10.1038/nn.2648
- Mukamel EA, Nimmerjahn A, Schnitzer MJ. 2009. "Automated analysis of cellular signals from large-scale calcium imaging data." Neuron 63:747–760. doi:10.1016/j.neuron.2009.08.009
- Rupprecht P, Carta S, Hoffmann A, et al. 2021. "A database and deep learning toolbox for noise-optimized, generalized spike inference from calcium imaging." Nature Neuroscience 24:1324–1337. doi:10.1038/s41593-021-00895-5. https://github.com/HelmchenLabSoftware/Cascade
