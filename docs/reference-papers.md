# Reference papers

Papers whose methods or results the project uses, and where. Citations are repeated in the
docstring of each module. Recent papers that bear on the questions of the project are in
[../papers/recent-papers.md](../papers/recent-papers.md).

The PDFs are not in git: they are copyrighted and the repository is public. Local copies
are in `data/papers/` of the main checkout (ignored by git).

## Papers with a summary of their own

| Paper | Used for | Summary |
| --- | --- | --- |
| Zong W et al. 2017. "Fast high-resolution miniature two-photon microscopy for brain imaging in freely behaving mice." Nature Methods 14(7):713-719. doi:10.1038/nmeth.4305 | The microscope of the recordings is based on this design | [summary](../papers/reviews/zong-et-al-2017-summary.md) |
| Zong W et al. 2022. "Large-scale two-photon calcium imaging in freely moving mice." Cell 185(7):1240-1256. doi:10.1016/j.cell.2022.02.017 | Events above a multiple of the noise (`event_masks_sd`, `hm2p.calcium.events`); measures of tuning | [summary](../papers/reviews/zong-et-al-2022-summary.md) |
| Voigts J, Harnett MT. 2020. "Somatic and dendritic encoding of spatial variables in retrosplenial cortex differs during 2D navigation." Neuron 105(2):237-245. doi:10.1016/j.neuron.2019.10.016 | Event detection (`event_masks`, `hm2p.calcium.events`; onset probability 0.3 in place of 0.2). Same area and similar frame rate; there, somata and dendrites were imaged in separate planes | [summary](../papers/reviews/voigts-harnett-2020-summary.md) |
| Pachitariu M et al. 2016. "Suite2p: beyond 10,000 neurons with standard two-photon microscopy." bioRxiv. doi:10.1101/061507 | Registration and ROI detection (stage 1); baseline filter of dF/F0 (`hm2p.calcium.dff`) | [summary](../papers/reviews/pachitariu-et-al-2016-summary.md) |
| Stringer C et al. 2026. "Extracting large-scale neural activity with Suite2p." bioRxiv. doi:10.64898/2026.02.04.703741 | Describes the Suite2p version in use (1.1); measures on the ROI page | [summary](../papers/reviews/stringer-et-al-2026-summary.md) |
| Rosenberg M et al. 2021. "Mice in a labyrinth show rapid learning, sudden insight, and efficient exploration." eLife 10:e66175. doi:10.7554/eLife.66175 | Maze as a graph, sequences of cells, turning rules at junctions (`hm2p.maze`, `scripts/main_findings/strategy/`). Their maze is a binary tree with 63 junctions; this one has 23 cells, 7 T-junctions and 9 dead ends | [summary](../papers/reviews/rosenberg-et-al-2021-summary.md) |
| Zagha E et al. 2022. "The Importance of Accounting for Movement When Relating Neuronal Activity to Sensory and Cognitive Processes." J Neurosci 42(8):1375-1382. doi:10.1523/JNEUROSCI.1919-21.2021 | Why running and turning are in the model of each cell, and why light and dark are compared at matched movement | [summary](../papers/reviews/zagha-et-al-2022-summary.md) |
| Pereira M, Godinho BS, Machens CK, Costa RM, Akam T. 2026. "Flexible route planning and rapid structure learning by mice in complex environments." bioRxiv. doi:10.64898/2026.06.02.729586 | No method taken over: its measures need a cued goal, and these mice explore without one. Avoidance of U-turns as a component of choice | [summary](../papers/reviews/pereira-et-al-2026-summary.md) |

More summaries, of papers on neuropil, movement and imaging, are in
[../papers/reviews/](../papers/reviews/), with a review of the literature on neuropil
([neuropil-literature-review.md](../papers/reviews/neuropil-literature-review.md)) and
notes on enkephalin-expressing excitatory neurons
([enkephalin-excitatory-neurons.md](../papers/reviews/enkephalin-excitatory-neurons.md),
from abstracts only).

## Papers without a summary

### Brennan et al. 2020 — Low-rheobase neurons in superficial RSC

**Citation:** Brennan EKW, Sudhakar SK, Jedrasiak-Cape I, John TT, Ahmed OJ.
2020. "Hyperexcitable Neurons Enable Precise and Persistent Information
Encoding in the Superficial Retrosplenial Cortex." Cell Reports
30(5):1598-1612. doi:10.1016/j.celrep.2019.12.093

**What it describes:** Layer 2/3 of granular RSC is dominated by a small
pyramidal cell with low rheobase, high input resistance, little
spike-frequency adaptation and an intermediate spike width. Models of these
low-rheobase (LR) cells encode sustained head-direction input precisely and
can compute angular head velocity.

**Relevance to hm2p:** The Penk+ ex vivo phenotype shares narrower spikes and a
higher maximal rate with the LR description, but absolute values are far from it,
and the higher input resistance, lower rheobase and smaller dendritic trees
reported earlier did not hold up (corrected 2026-12-25, see
[reports/patching/ephys.html](../reports/patching/ephys.html)).

**Methods used in hm2p from this paper:** LR/RS classification criteria in
`hm2p.patching.lr_classify` (thresholds approximate; verify before
publication).

### Jedrasiak-Cape et al. 2025 — Cholinergic control of RSG cell types

**Citation:** Jedrasiak-Cape I, Rybicki-Kler C, Brooks I, et al. 2025.
"Cell-type-specific cholinergic control of granular retrosplenial cortex
with implications for angular velocity coding across brain states."
Progress in Neurobiology 251:102804. doi:10.1016/j.pneurobio.2025.102804
(bioRxiv doi:10.1101/2024.06.04.597341)

**What it describes:** LR neurons do not fire persistently in response to
cholinergic agonists, unlike all other RSG principal cell types, which lets
them compute angular head velocity independently of brain state.

**Relevance to hm2p:** If Penk+ cells were LR neurons, they would be expected to
respond transiently rather than in a sustained way to the onset of movement, and to
code angular head velocity more strongly.

### Niethard et al. 2021 — Cell-type calcium signatures

**Citation:** Niethard N, Brodt S, Born J. 2021. "Cell-Type-Specific
Dynamics of Calcium Activity in Cortical Circuits over the Course of
Slow-Wave Sleep and Rapid Eye Movement Sleep." Journal of Neuroscience
41(19):4212-4222. doi:10.1523/JNEUROSCI.1957-20.2021

**What it describes:** Frequently firing cell types produce frequent calcium
events with low fluorescence skewness; sparse pyramidal cells produce rare
large events and highly skewed fluorescence distributions.

**Methods used in hm2p from this paper:** Skewness and related
amplitude-invariant trace statistics in `hm2p.analysis.cell_features`.

### Okun et al. 2015 — Population coupling

**Citation:** Okun M, Steinmetz NA, Cossell L, et al. 2015. "Diverse
coupling of neurons to populations in sensory cortex." Nature
521:511-515. doi:10.1038/nature14273

**Methods used in hm2p from this paper:** Population coupling (correlation
of each cell with the mean of the others) in `hm2p.analysis.coupling`.

### Hardcastle et al. 2017 — Multiplexed navigation code, GLM selection

**Citation:** Hardcastle K, Maheswaranathan N, Ganguli S, Giocomo LM. 2017.
"A Multiplexed, Heterogeneous, and Adaptive Code for Navigation in Medial
Entorhinal Cortex." Neuron 94(2):375-387. doi:10.1016/j.neuron.2017.03.025

**Methods used in hm2p from this paper:** Forward model selection with
cross-validated log-likelihood for Poisson encoding models in
`hm2p.analysis.encoding` (selection decided with a paired Wilcoxon test
across folds).

### Chaudhuri et al. 2019 — HD ring manifold

**Citation:** Chaudhuri R, Gerçek B, Pandey B, Peyrache A, Fiete I. 2019.
"The intrinsic attractor manifold and population dynamics of a canonical
cognitive circuit across waking and sleep." Nature Neuroscience
22:1512-1520. doi:10.1038/s41593-019-0460-x

**Methods used in hm2p from this paper:** Ring topology of the HD population
via persistent homology (`ripser`, Tralie et al. 2018 JOSS
doi:10.21105/joss.00925) and a PCA ring score in `hm2p.analysis.topology`.

### Lubba et al. 2019 — catch22 time-series features

**Citation:** Lubba CH, Sethi SS, Knaute P, Schultz SR, Fulcher BD, Jones NS.
2019. "catch22: CAnonical Time-series CHaracteristics." Data Mining and
Knowledge Discovery 33:1821-1852. doi:10.1007/s10618-019-00647-x.
https://github.com/DynamicsAndNeuralSystems/pycatch22

**Methods used in hm2p from this paper:** Optional assumption-free feature
set for the omnibus cell-type separability test in
`hm2p.analysis.cell_features` / `hm2p.analysis.heterogeneity`.

### Schneider et al. 2023 — CEBRA

**Citation:** Schneider S, Lee JH, Mathis MW. 2023. "Learnable latent
embeddings for joint behavioural and neural analysis." Nature 617:360-368.
doi:10.1038/s41586-023-06031-6. https://github.com/AdaptiveMotorControlLab/CEBRA

**Methods used in hm2p from this paper:** Optional behaviour-contrastive
embedding wrapper in `hm2p.analysis.topology` (manual install; see
docs/manual-installs.md).

## Source Code and Data Repositories

| Paper | Repository |
|-------|-----------|
| Zong 2017 | [Protocol Exchange](http://dx.doi.org/10.1038/protex.2017.048) (assembly protocol only) |
| Zong 2022 | [github.com/kavli-ntnu/MINI2P_toolbox](https://github.com/kavli-ntnu/MINI2P_toolbox) (NATEX pipeline, MATLAB) |
| V&H 2020 | [github.com/jvoigts/rotating-2p-image-correction](https://github.com/jvoigts/rotating-2p-image-correction) (brightness correction; event detection in STAR Methods) |
| Pachitariu 2016 | [github.com/MouseLand/suite2p](https://github.com/MouseLand/suite2p) |
| Stringer 2026 | Same repo (Suite2p v1.0+) |
| Rosenberg 2021 | [github.com/markusmeister/Rosenberg-2021-Repository](https://github.com/markusmeister/Rosenberg-2021-Repository) |
| Zagha 2022 | No code repository (review/perspective article) |
| Pereira 2026 | [github.com/pyControl/hardware/tree/master/GridMaze](https://github.com/pyControl/hardware/tree/master/GridMaze) (apparatus design files); [github.com/michaelfsp/pycbm](https://github.com/michaelfsp/pycbm) (hierarchical Bayesian inference) |
