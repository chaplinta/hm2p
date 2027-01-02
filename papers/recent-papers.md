# Recent papers relevant to the project

Papers of 2024 to 2026 that bear on the questions of this project: what retrosplenial
cortex (RSC) neurons code in moving animals, which inputs and cell types they have, what
holds the head direction (HD) signal in the dark, and how two-photon calcium signals are
read. They were picked from the daily bioRxiv searches of 2 April 2026 to 2 January 2027;
papers that only share a keyword with the project are left out. The searches have stopped.

The findings are taken from the abstracts, not from the full papers: read a paper before
citing it for a specific result. Each reference was looked up on bioRxiv, Crossref or
Europe PMC on 2 January 2027, and the journal version is given where one was found.
Longer summaries of single papers are in [reviews/](reviews/).

**Penk.** None of the searches returned a paper on Penk-expressing neurons of the cortex
during navigation or on their HD tuning. The Penk papers they returned concern other
regions (striatum, preoptic area, brainstem) or other questions.

## Retrosplenial coding in moving animals

- **Zhang et al. 2026.** "Retrosplenial cortex exhibits parallel directional codes and
  contributes to medial entorhinal spatial coding in 3D curved-surface navigation."
  Cell Reports. doi:10.1016/j.celrep.2026.118296
  - Two-photon imaging in freely moving mice in a cylindrical arena. RSC held two
    directional codes. In one, preferred directions shifted around the side wall and
    persisted in darkness with lower precision; in the other they stayed the same across
    the wall and were largely kept in darkness.
  - The closest published experiment to ours: same region, same kind of microscope, light
    against dark. Compare its loss of precision in the dark with ours.
- **Laurent et al. 2024.** "Divergent spatial codes in retrosplenial cortex and hippocampus
  support multi-scale representation of complex environments." bioRxiv.
  doi:10.1101/2024.08.22.609122
  - Rats in two or four connected rooms. Classical HD cells kept one preferred direction
    in all rooms; "multidirectional" cells had room-specific directions that followed the
    geometry (rotated by 90° or 180°).
  - The corridors of the rose maze repeat in the same way. A cell of the second kind would
    have several peaks, or a low vector length, when its tuning is pooled over the maze.
- **Yang et al. 2026.** "Anterior and posterior retrosplenial cortex employ distinct
  strategies for egocentric–allocentric transformation in spatial coding." PNAS.
  doi:10.1073/pnas.2600565123
  - Two-photon imaging in freely moving mice. Egocentric boundary coding prevailed in
    anterior RSC; allocentric boundary coding, tied more closely to HD, in posterior RSC.
  - Reference for the proportions of egocentric boundary cells and for cells that combine
    boundary and HD tuning.
- **Wei et al. 2026.** "Anterior and posterior retrosplenial cortex form distinct
  visuospatial circuits in the mouse." Nature Communications.
  doi:10.1038/s41467-026-70762-z
  - Cellular imaging in navigating mice with tracing of the inputs. Anterior neurons had
    sharper position tuning during navigation by touch and preferred fast visual motion;
    posterior neurons had broader position tuning, preferred slow, fine patterns and
    received more visual cortical input.
  - Reference for visual against tactile drive of RSC, which is the contrast between our
    light and dark periods.
- **Chen et al. 2026.** "Distance mapping and variable-specific geometry of goal-relevant
  frames in the retrosplenial cortex." bioRxiv. doi:10.64898/2026.06.01.729188
  - Freely moving rats. Neurons coded the distance to an unmarked goal. HD tuning anchored
    to a landmark was stronger during the task than during foraging. The task-related
    codes persisted with reduced visual input.
  - HD tuning of RSC depends on what the animal is doing; our mice explore without a goal.
- **Saldanha et al. 2026.** "Active pursuit gates egocentric coding in the retrosplenial
  cortex." bioRxiv. doi:10.64898/2026.02.14.705560
  - Neuropixels recordings in rodents chasing bait. Target-coding cells gained egocentric
    and lost HD tuning during pursuit; egocentric boundary coding did not change.
  - The same point as above: tuning strength changes with behaviour, so light and dark
    have to be compared at matched behaviour.
- **Fischer et al. 2024.** "Learning to use landmarks for navigation amplifies their
  representation in retrosplenial cortex." bioRxiv. doi:10.1101/2024.08.18.607457
  - Repeated two-photon imaging of the same neurons during learning. Landmark-related
    activity grew with learning and then stayed stable over days. Uncoupling the treadmill
    from the visual flow changed the responses. A model assigns the effect to burst firing
    through somatodendritic interaction.
  - Bears on the effect of repeated exposure to the maze, and on soma against dendrite.
- **Peters et al. 2026.** "Coordinated representational drift across the mouse cortex."
  bioRxiv. doi:10.64898/2026.05.05.723038
  - More than 110,000 layer 2/3 neurons in four cortical regions over 47 days in a figure-8
    maze. RSC and visual cortex had the highest proportions of spatially tuned neurons, and
    tuning drifted in all regions together.
  - Tuning of one mouse is not expected to be the same in recordings weeks apart.
- **Oh et al. 2026.** "Retrosplenial PV and SST interneurons shape egocentric spatial
  precision and stability." bioRxiv. doi:10.64898/2026.05.10.724096
  - PV interneurons followed self-motion, and silencing them reduced the precision of
    egocentric coding. SST interneurons were tied to boundaries, and silencing them
    disturbed the organisation of the population.
  - Two inhibitory sources through which tuning could differ between Penk+ and
    Penk⁻CamKII+ cells.

## Cell types and inputs of retrosplenial cortex

- **Brooks et al. 2025.** "Unique transcriptomic cell types of the granular retrosplenial
  cortex are preserved across mice and rats despite dramatic changes in key marker genes."
  The Journal of Neuroscience. doi:10.1523/JNEUROSCI.2246-24.2025
  - Low-rheobase neurons of layer 2/3 and the layer 5a cells of the granular RSC together
    make up more than half of its neurons in both species.
  - Reference for placing Penk+ cells among the known excitatory types. The abstract does
    not mention Penk.
- **Jedrasiak-Cape et al. 2025.** "Cell-type-specific cholinergic control of granular
  retrosplenial cortex with implications for angular velocity coding across brain states."
  Progress in Neurobiology. doi:10.1016/j.pneurobio.2025.102804
  - Low-rheobase neurons do not fire persistently under cholinergic agonists, unlike the
    other excitatory types. In models this lets them compute angular head velocity (AHV)
    in any brain state.
  - Predicts a difference in AHV coding between excitatory cell types of RSC.
- **Margetts-Smith et al. 2025.** "Dissection of retrosplenial cortex inputs: ubiquitous
  drive from anterior thalamus." bioRxiv. doi:10.1101/2025.02.06.636939
  - Every recorded pyramidal neuron, granular or dysgranular and in any layer, received
    input from the anterior thalamic nuclei, and it was stronger than the input from
    subiculum or anterior cingulate cortex.
  - Both of our populations probably receive the thalamic HD signal. A difference in HD
    tuning would then have to come from its strength, from other inputs or from the cells.
- **Hijazi et al. 2026.** "Diversity and sensorimotor specialization of head direction cells
  in the mouse thalamus." Current Biology. doi:10.1016/j.cub.2026.05.026
  - Labelled single HD cells of the anterodorsal nucleus. Calretinin-positive cells had
    narrower tuning and lower peak rates. Axons of different cells reached different layers
    of the granular RSC, and cells differed in their response to light, sound and movement.
  - The thalamic HD input to RSC is not uniform, so its targets can differ in tuning.

## What holds the head direction signal: vision and self-motion

- **Secer et al. 2025.** "Dynamic coupling between visual landmark processing in area 29e
  and parahippocampal path integration circuits of the rodent cortex." bioRxiv.
  doi:10.1101/2025.11.11.687899
  - Rats with landmarks and self-motion in conflict. Area 29e stayed coupled to the
    landmarks when other parahippocampal regions lost them, and had strong egocentric
    direction tuning.
  - A possible source of the landmark signal that is missing in our dark periods.
- **Jayakumar et al. 2026.** "Simultaneous path-integration recalibration in head direction
  and place cells." Current Biology. doi:10.1016/j.cub.2026.02.031
  - A lasting conflict between vision and self-motion recalibrated HD and place cells
    together during running, but HD cells did not recalibrate while the animal stood still
    and scanned with its head.
  - Drift of the preferred direction in the dark should be measured separately for
    travelling and for head turns on the spot.
- **Duszkiewicz et al. 2026.** "Visual capture of the head-direction signal in a rat model
  of Fragile X syndrome." bioRxiv. doi:10.64898/2026.11.06.764867
  - In postsubiculum of wild-type rats the HD signal followed a rotated landmark only in
    part, and less with each conflict. In *Fmr1* knockout rats it followed fully, and AHV
    tuning was weaker.
  - Links weak AHV tuning to strong visual control. In our data: whether cells with weak
    AHV tuning lose more HD tuning in the dark.
- **Tian et al. 2026.** "Differential effects of visual and tactile deprivation on spatially
  modulated cells in the medial entorhinal cortex." Nature Communications.
  doi:10.1038/s41467-026-78000-2
  - Miniature two-photon imaging in freely moving mice. Darkness disrupted all spatially
    modulated cell types; with salient tactile landmarks the cells stayed anchored in the
    dark.
  - The walls of the rose maze are tactile landmarks: stable tuning in the dark is not
    evidence of path integration alone.
- **Pak et al. 2026.** "Active locomotion predictively rescues head direction attractor
  dynamics in head-fixed mice." Nature Communications. doi:10.1038/s41467-026-79031-5
  - In head-fixed mice the population HD signal of the thalamus degraded during immobility
    and recovered several hundred milliseconds before locomotion began.
  - Shows that movement state can change the HD signal by itself. The effect was found
    under head fixation and may be smaller in freely moving mice.
- **Stott et al. 2026.** "A canonical input to the head direction compass carries
  predominantly eye movement signals." bioRxiv. doi:10.64898/2026.10.26.761874
  - Neurons of the nucleus prepositus that appear tuned to AHV mostly coded eye movements.
  - Apparent AHV tuning can come from eye movements, which we do not record.
- **Krausse et al. 2025.** "Parallax error indicates simple cue-anchoring in the
  head-direction system." bioRxiv. doi:10.1101/2025.04.25.650191
  - In mice with a single cue the HD signal was biased by the position of the animal, as
    expected from parallax, and less so with several cues.
  - In the light, a decoding error that depends on position in the maze can have this cause.

## Imaging, spike inference and behaviour analysis

- **Yoon et al. 2026.** "High axial resolution is necessary for quantitative two-photon
  calcium imaging of neuronal populations." bioRxiv. doi:10.64898/2026.07.28.741086
  - The same neurons imaged at axial resolutions of 3.6 to 21 µm. Lower resolution reduced
    dF/F0, corrupted tuning and biased pairwise correlations; none of five analysis
    pipelines corrected this.
  - The range covers miniaturised microscopes. Applies to our dF/F0 amplitudes and pairwise
    correlations, also after FISSA.
- **Baruchin et al. 2026.** "Correcting axial-motion artifacts in two-photon calcium imaging
  with suite2p-in-depth." bioRxiv. doi:10.64898/2026.09.25.754364
  - Two corrections for movement along the optical axis. The first uses a z-stack recorded
    separately and the axial profile of each ROI.
  - Our recordings are single planes in moving mice. The second method needs repeated
    volumes and cannot be applied.
- **Rupprecht et al. 2026.** "Spike inference from calcium imaging data acquired with GCaMP8
  indicators." Nature Methods. doi:10.1038/s41592-026-03183-x
  - Isolated spikes of pyramidal neurons were detected reliably with GCaMP8s and 8m, but not
    with GCaMP6, 7f or 8f. CASCADE was tuned and tested on all GCaMP8 variants.
  - Our mice have GCaMP7f (15) or GCaMP8f (1): isolated single spikes are mostly missed.
- **Broussard et al. 2026.** "Precise calcium-to-spike inference using biophysical generative
  models." Nature Methods. doi:10.1038/s41592-026-03381-7
  - The fluorescence decay slows with preceding activity, which causes systematic errors in
    linear inference. The model-based method improves spike timing and detection. The
    preprint measured GCaMP6f, 7f and 8f.
  - An alternative to CASCADE for our indicators, and a caution for deconvolved dF/F0.
- **Wang et al. 2026.** "Subthreshold membrane depolarization powerfully engages
  intracellular calcium dynamics in the awake mammalian brain." bioRxiv.
  doi:10.64898/2026.03.05.709685
  - Voltage and calcium recorded from the same neurons in awake mice. Long subthreshold
    depolarisations came with large calcium rises, isolated spikes with weak ones.
  - Calcium events are not all spikes. Matters most for the comparison of soma and dendrite.
- **Kjellevold-Skallerud et al. 2026.** "Multi-region two-photon calcium imaging in freely
  moving animals." bioRxiv. doi:10.64898/2026.10.27.760324
  - MINI2P-II, a 1.1 g two-photon microscope, with egocentric boundary coding recorded in
    retrosplenial and posterior parietal cortex at the same time.
  - Current state of the method we use, with RSC data from freely moving mice.
- **Stringer et al. 2026.** "Extracting large-scale neural activity with Suite2p." bioRxiv.
  doi:10.64898/2026.02.04.703741
  - Describes and benchmarks the current Suite2p. The reference to cite for stage 1; see
    [the summary](reviews/stringer-et-al-2026-summary.md).
- **Koren Iton et al. 2025.** "NaviGraph: a graph-based framework for multimodal analysis of
  spatial decision-making." bioRxiv. doi:10.1101/2025.05.18.654725
  - Treats a maze as a graph of decision points and paths and relates behaviour and neural
    activity to it.
  - Relevant to the exploration and junction analyses; see
    [the summary](reviews/navigraph-koren-iton-2025-summary.md).
