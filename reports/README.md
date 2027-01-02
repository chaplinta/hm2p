# Report pages

HTML pages that open from disk without a server. A page finds its data and the other
pages by relative paths, so keep the folders as they are.

| Folder | Pages | How they are built |
| --- | --- | --- |
| [main-findings/](main-findings/) | `main-findings.html`: results of the analyses | [main-findings/README.md](main-findings/README.md) and section 7 of [../docs/runbook.md](../docs/runbook.md) |
| [qc/](qc/) | Nine pages on data quality: `qc-tracking.html`, `qc-rois.html`, `qc-sync.html`, `qc-movement.html`, `qc-behaviour.html`, `qc-spikes.html`, `qc-events.html`, `qc-syllables.html`, `qc-somadend.html` | [../docs/qc-reports.md](../docs/qc-reports.md) |
| [patching/](patching/) | `ephys.html`, `morphology.html`: slice recordings and cell shape | `scripts/patching/patching_review_report.py` |
