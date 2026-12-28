# Main findings report

[main-findings.html](main-findings.html) is an interactive page on the main findings of the
project as of 28 December 2026. It is one self-contained file: open it in a browser.

It starts with an executive summary (title, abstract, key findings with how firm each one is)
and has sections on the injection sites, behaviour in the maze, movement syllables, activity
with movement and light, tuning to head direction and place, walls and junctions, Penk+ against
Penk⁻CamKII+ neurons, slice recordings and cell shape. The last section lists limits and
methods. The abstract is a summary of this page, not of a paper.

## Data

The maze results come from the re-run of stages 3 to 6 with the DeepLabCut model
`dlc-20261227-hrnetw32-snap180`. The slice recordings, reconstructions and injection sites are
those of the reviews of 25 and 26 December ([patching-review](../patching-review/),
[injection-sites.md](../injection-sites.md)). Methods and their sources are described in
[qc-reports.md](../qc-reports.md), [stats-strategy.md](../stats-strategy.md),
[maze-route.md](../maze-route.md) and [calcium-transients.md](../calcium-transients.md).

Regions of interest that the classifier rejected (neither cell body nor dendrite) serve as a
control for signals shared by the whole image. Some of them may contain real processes.

## Changing the page

The page carries its data as JSON blocks. To change text, style or charts, edit
`scripts/main_findings/build.py` or `scripts/main_findings/page/` and run

```bash
python scripts/main_findings/build.py
```

Numbers in the text, the abstract included, are computed from the data.

## Computing the results again

The scripts in `scripts/main_findings/` read local copies of the stage outputs from
`results/rerun-2026-12-26/` and write to `results/main-findings-2026-12-28/`. Both folders are
under the repository root, or under `HM2P_ROOT` if that is set, and are not in git. Nothing is
read from or written to S3. Run with `PYTHONPATH=src`, in this order:

1. `build_sync.py`, `behaviour/compute.py`, `syll/compute.py`, `prep_static.py`
2. `states/activity_by_state.py`, `states/light_switch.py`, `tuning/cells.py`,
   `tuning/controls.py`, `tuning/light_dark_events.py`, `walls/compute.py`, `passes/compute.py`
3. `states/summarise.py`, `tuning/groups.py`, `tuning/ld_summary.py`, `walls/summarise.py`,
   `passes/summary.py`
4. `extra.py`, then `build.py --from-results`

These are analysis scripts around functions of `hm2p`, which have their own tests. Of the
scripts themselves only the helpers in `page_io.py` have unit tests.
