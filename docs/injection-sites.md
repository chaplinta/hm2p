# Injection sites in atlas space

How the serial-2P volumes are used to locate the injection site of each animal,
and what the measures mean. Code: `src/hm2p/anatomy/injection.py` (painted sites),
`src/hm2p/anatomy/site_qc.py` (image measures) and
`scripts/anatomy/make_injection_report.py` (table and figures).

## Input

| File (under `hm2p/brains-reg/<brain>/`) | Content |
| --- | --- |
| `downsampled_standard.tiff` | Green channel, warped to the Allen CCFv3 25 µm atlas |
| `segmentation/atlas_space/regions/summary.csv` | Volume, bounding box and centre of the painted site |
| `segmentation/atlas_space/regions/region_0.csv` | Volume of the painted site in each atlas structure |
| `segmentation/atlas_space/regions/region_0.tiff` | The painted site |

The volumes were registered with brainreg (affine, then free-form) using the green
channel, orientation `psl`. The site was painted by hand in brainglobe-segmentation.

## Coordinates

Atlas coordinates are voxel index × 25 µm, measured from the anterior, dorsal and
right edges of the atlas volume. They are not distances from bregma. The midline is at
ML 5.6875 mm.

brainreg cannot detect a mirrored volume, so left and right depend on the orientation
code. Mounting a brain differently can rotate it but cannot mirror it, so the code is
either right for every brain imaged with the same settings or wrong for all of them.

## Which side

The measurement starts from the centre of the painted site. If no site was painted
(1118018), it starts from the brightest point in RSP on the side given in the `hemisphere`
column of `metadata/imaging/animals.csv`.

1118317 has a site on each side. The right one was painted, and `hemisphere` gives the
left. Which side was imaged is not settled; the table and figures use the painted site.

## Measures

**Expression.** The painted regions do not all follow the edge of the expression, so the
expression is also measured from the image. The image is smoothed (Gaussian, SD 25 µm).
Background is the median of the cortex of the other hemisphere within 2 mm along AP. The
peak is the mean of the brightest cortex voxels within 500 µm of the painted centre, as
many as fill a sphere of 100 µm diameter. The expression is the connected region above
30 % of the peak over background that is nearest to the painted centre.

The level of 30 % was chosen by comparison with the painted sites. At lower levels the
outlines of dim sites run into the background; at 50 % the outlines of uneven sites cover
only their brightest part. The absolute size depends on this choice: the median equivalent
diameter is about 25 % larger at 30 % than at 50 %. Weaker expression extends beyond the
outline.

An outline counts as a distinct spot if it is at most 1 mm long on every axis and at least
half of it is in RSP. Without a distinct spot, position and size are not used in the group
comparison. The same measurement is made on the other hemisphere, starting from its
brightest point in RSP, to find a second injection.

**Registration.** For each brain: overlap of the tissue with the atlas brain (Dice); and
within 1 mm along AP of the site, the similarity to the atlas image (normalised
cross-correlation), the offset of the dorsal surface and the offset of the plane of
symmetry from the atlas midline. Similarity is read on the side without the site, because
expression lowers it on the other side.

**Imaging field.** The two-photon field is 112 × 113 µm (`x.fov`, `y.fov` in the SciScan
`.ini` files), smaller than the sites. Its position within the site was not recorded. The
report gives the horizontal distance from the centre of the expression to the edge of
RSPd, and the share of positions in the expression at which the whole field lies in RSPd.

## Running

Requires the BrainGlobe atlas `allen_mouse_25um` in `~/.brainglobe`. The input files are
only read.

```bash
PYTHONPATH=src python scripts/anatomy/make_injection_report.py --brains-reg "<...>/hm2p/brains-reg"
```

`--figures-only` redraws the group figures without reading the volumes. Output goes to
`results/anatomy/`, which is not tracked by git.

Location and volume of each site are kept in two small tables with one row per animal, for
use in the analysis (columns in [data-guide.md](data-guide.md)). They are written from the
table of the report:

```bash
PYTHONPATH=src python scripts/anatomy/make_injection_report.py --save-sites sourcedata/anatomy
```

## Three-dimensional figures

`scripts/anatomy/render_injection_sites.py` (code in `src/hm2p/anatomy/surfaces.py`) draws the sites
inside the atlas brain with brainrender, with RSPd highlighted, on the side they were painted on. It draws two shapes:

- `expression` - the measured outline described above, around the painted site. An animal
  without a closed spot is left out.
- `painted` - the region painted by hand. It marks the position. The painted volume does
  not follow the measured one (Spearman rho 0.33, n = 15; ratio 0.06 to 5.3), so its size
  is not a measure of the injection.

brainrender is not a dependency of the pipeline; it needs an environment of its own.
`brainglobe-atlasapi` 3 stores atlases in a new format and downloads them again, so the
version is limited to use the atlas already in `~/.brainglobe`.

```bash
uv venv results/venv-brainrender
```

```bash
uv pip install --python results/venv-brainrender/bin/python brainrender "brainglobe-atlasapi>=2.0.1,<3" pandas tifffile scikit-image matplotlib structlog
```

```bash
PYTHONPATH=src results/venv-brainrender/bin/python scripts/anatomy/render_injection_sites.py --brains-reg "<...>/hm2p/brains-reg"
```

Output goes to `results/anatomy/3d/`. The script stops if a site is not drawn at its atlas
position, because brainrender reorders the axes of some kinds of object.

## References

- Tyson et al. 2022. "Accurate determination of marker location within whole-brain
  microscopy images." Scientific Reports. doi:10.1038/s41598-021-04676-9.
  <https://github.com/brainglobe/brainreg>,
  <https://github.com/brainglobe/brainglobe-segmentation>
- Wang et al. 2020. "The Allen Mouse Brain Common Coordinate Framework: A 3D Reference
  Atlas." Cell. doi:10.1016/j.cell.2020.04.007
- Claudi et al. 2021. "Visualizing anatomically registered data with brainrender." eLife.
  doi:10.7554/eLife.65751. <https://github.com/brainglobe/brainrender>
- Lorensen & Cline 1987. "Marching cubes: A high resolution 3D surface construction
  algorithm." SIGGRAPH Computer Graphics. doi:10.1145/37402.37422
