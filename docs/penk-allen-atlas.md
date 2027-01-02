# Penk in retrosplenial cortex: Allen atlas data

Where Penk is expressed among layer 2/3 intratelencephalic (L2/3 IT) neurons of RSP, from
public data of the Allen Institute. Analysis of October 2026, exploratory. It does not use
any recording of this project.

Made with `scripts/anatomy/allen_penk_query.py` (run on EC2 by `scripts/aws/launch_allen_penk_ec2.py`;
output in `results/allen_penk/`, not in git) and `scripts/anatomy/make_penk_allen.py`, which
computes the summary below (`results/allen_penk/allen.json`).

## Findings

- **Two transcriptomic types hold 83 % of the Penk-expressing cells.** In the 10x data
  23 % of 40,024 RSP L2/3 IT neurons express Penk. The share is 55 % in "L2/3 IT RSP
  Glut_1" and 46 % in "L2/3 IT CTX Glut_2", against 6 % in "L2/3 IT RSP Glut_2", the
  largest type (24,026 cells).
- **More common in dysgranular than in granular RSP**, in all four MERFISH data sets
  (table). Detection differs between gene panels, so only values within a data set can be
  compared.
- **Graded, not on or off.** Among the expressing cells of the 10x data the distribution
  of Penk has one mode (Silverman test, p = 0.63; MERFISH p = 0.20, 0.19, 0.18 and 0.01).
  Supertype accounts for 26 % and cluster for 29 % of the rank variance of Penk
  (Kruskal-Wallis ε²).
- **Anti-correlated with Cxcl14**, the marker of the low-rheobase neurons of superficial
  RSP: Spearman ρ = −0.32 over 10,000 cells, with the number of genes detected per cell
  partialled out. The strongest partial correlations are with Ntm (+0.39) and Grid2
  (−0.42). Of the layer markers, Lamp5 (+0.37), Stard8 (+0.28) and Calb1 (+0.24) rise with
  Penk.
- **RSP is not unusual among cortical areas.** The share of L2/3 IT neurons that express
  Penk is 29 % in ACA, 28 % in PL-ILA-ORB, 26 % in MO-FRP, 23 % in RSP, 16 % in VIS and
  5 % in TEa-PERI-ECT (10x, up to 5,000 cells per area).

| MERFISH data set | RSPd (dysgranular) | RSPv (granular) | RSPagl (lateral agranular) |
| --- | --- | --- | --- |
| C57BL6J-638850 | 78 % of 6,151 | 38 % of 11,400 | 53 % of 3,790 |
| Zhuang-ABCA-1 | 58 % of 4,091 | 24 % of 15,637 | 28 % of 1,792 |
| Zhuang-ABCA-2 | 53 % of 1,762 | 44 % of 6,877 | 29 % of 731 |
| Zhuang-ABCA-3 | 57 % of 3,481 | 17 % of 4,249 | 29 % of 1,372 |

## Intrinsic properties

No Patch-seq data set with RSP cells was found. In mouse motor cortex (Scala et al. 2021,
86 L2/3 IT neurons) Penk goes with a shorter latency to the first spike (ρ = −0.32,
p = 0.003, q = 0.03 over 12 measures). Rheobase (ρ = +0.28, q = 0.05) and spike width
(ρ = −0.24, q = 0.11) do not pass a false discovery rate of 5 %; input resistance,
adaptation and maximal rate show no relation. The slice recordings of this project are in
[../reports/patching/](../reports/patching/).

## References

- Yao Z et al. 2023. "A high-resolution transcriptomic and spatial atlas of cell types in
  the whole mouse brain." Nature 624:317-332. doi:10.1038/s41586-023-06812-z
- Zhang M et al. 2023. "Molecularly defined and spatially resolved cell atlas of the whole
  mouse brain." Nature 624:343-354. doi:10.1038/s41586-023-06808-9
- Scala F et al. 2021. "Phenotypic variation of transcriptomic cell types in mouse motor
  cortex." Nature 598:144-150. doi:10.1038/s41586-020-2907-3
- Brennan EKW et al. 2020. "Hyperexcitable Neurons Enable Precise and Persistent
  Information Encoding in the Superficial Retrosplenial Cortex." Cell Reports
  30(5):1598-1612. doi:10.1016/j.celrep.2019.12.093 (low-rheobase neurons)
