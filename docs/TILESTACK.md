# Slab alignment

The `tilestack` module registers the slabs of a serial-sectioning OCT block to each other. Each slab is an OCT volume of
the scattering coefficient mu_s, stitched from tiles. When the imaging window reaches deeper than the cut step,
neighbouring slabs share tissue. tilestack matches that tissue and places every slab and its tiles. The slabs may be of
uneven thickness and shifted against each other in-plane, and their windows may differ in depth and in depth sampling.
tilestack writes the registered volume and one ITK displacement field per slab. The volume is the mu_s of the slabs,
resampled at their registered positions and otherwise unchanged.

## Usage

```
pip install -e ".[tilestack]"
python -m tilestack BLOCK_JSON OUT_DIR [--layout LATTICE_JSON] [--device cuda|cpu]
```

Run `pip install -e` in the root of a clone ([Installation](../README.md#installation)). The `tilestack` extra adds h5py
for the slab files. tilestack runs on a CUDA GPU or, with `--device cpu`, on the CPU. Matching holds two slabs on the
[working grid](#grid) in that device's memory and needs as much again, or 4 GB where that is more. Building the volume
holds one slab file and about 150 more of its planes, in single precision. `OUT_DIR` needs room for temporary files as
large as the uncompressed volume and [source map](#outputs). In Python,
`run(BLOCK_JSON, OUT_DIR, layout=None, device="cuda")` from `tilestack.run` does the same.

### Slab files

Each slab file is an HDF5 file, such as a MATLAB v7.3 file, with two variables. `M` is mu_s in µm⁻¹, and `res_um` is the
voxel size in µm (x, y, depth). In MATLAB `M` is (x, y, depth), which h5py reads as (z, y, x). The imaging window should
start at least 0.04 mm, and at least one plane, above the cut surface. The depth z counts from the window's first plane.

A plane of `M` shown with x down and y across, `M(:,:,k)` in MATLAB or `M[k].T` in Python, must be the block face seen
from above. Otherwise the volume comes out mirrored. Outside the imaged tiles, `M` must be 0 or NaN. Inside them every
voxel needs its value. Do not mask `M` to the tissue, since a pixel that is 0 at every depth counts as outside the
tiles, and do not add planes of 0 above the water, since the cut surface would be found where the water starts.

The x and y voxel sizes must be equal. They and the size in x and y must be the same for all slabs. Pad a smaller mosaic
with 0 so that its tiles keep their place in the [tile lattice](#tile-lattice). The number of planes, the depth voxel
and the height at which the window starts above the cut may differ between slabs.

### Block JSON

`BLOCK_JSON` describes the block, for example

```json
{
 "slab_file": "/data/block/slab_{:03d}.mat",
 "work": "/data/block/tilestack_work",
 "slabs": [1, 2, 3, 4],
 "neighbours": 2,
 "margin_mm": 0.04,
 "deep_mm": 0.8,
 "deep_a_mm": 1.0
}
```

| key | meaning |
|---|---|
| `slab_file` | slab file path, a Python format string of the slab number |
| `work` | folder for the caches of the run. Each slab is also stored there on the [working grid](#grid), uncompressed, unless its file is already on that grid. |
| `slabs` | slab numbers in cut order, from 0 to 999, with a gap in the numbers where slabs are missing |
| `neighbours` | how many of the next slabs each slab is matched to. Pairs that share no tissue are skipped. |
| `margin_mm` | depth under the cut surface covered by its reflection, not searched or written. When the planes of `M` are thicker than a [working plane](#grid), add one of them, as the cut surface is then found up to about a plane too high. |
| `deep_mm` | last reliable plane, where mu_s measured in a uniform gel starts to rise. The newer slab of a pair is [matched](#matches) down to it, and the source map marks the voxels below it. When the windows differ in depth, take it from the shallowest one. It must lie at least 0.12 mm below every cut surface. |
| `deep_a_mm` | deepest plane that still shows tissue structure, at least `deep_mm`. It is the last plane searched or written. |

All keys are required. `deep_mm` and `deep_a_mm` count from the first plane of `M` and must lie above the last two
[working planes](#grid) of the deepest window. In a slab with a shallower window they end at its last plane but two. A
run stops when the block JSON, the device or a slab file (its size or modification time) differs from those the caches
in `work` were made with. The tilestack code itself is not compared: after a change to it, use an empty `work`.

### Tile lattice

All slabs share one tile lattice of `rows` × `cols` tiles, each W pixels along x and H along y. Tile (r, c) has its
top-left corner at (X0 + c·PX + r·SX, Y0 + r·PY + c·SY). Rows step along y and columns along x. PX and PY are the tile
pitches. SX is the x shift per row, and SY is the y shift per column. The seam of two tiles is taken to lie midway
across their overlap. The `--layout` file gives these values under the same names, all except `rows` and `cols` in
pixels of the slab files. Pixels, rows and columns count from 0.

Without `--layout`, tilestack uses the lattice cached in `work` or reads one from the outline of the slabs'
[coverage masks](#grid). The shifts SX and SY make the outline of a mosaic a staircase: its edge at the lowest x steps
once per tile row, and its edge at the lowest y once per column. This needs at least three rows and three columns, a
complete first row and column whose tiles lie within half a working pixel of the lattice, and |SX| and |SY| between one
working pixel and a tenth of a tile. The mosaic may gain or lose tiles along the block. Where the union of the masks
does not show the lattice, tilestack reads it from the largest mosaic that does and extends it to the tiles of all
slabs. If none shows it, tilestack stops and asks for `--layout`.

Where the lattice is unknown, give one tile over an area that every slab covers, here the middle half of files of
1000 × 800 pixels. The pixels around it go with it, and the slabs are placed without tile translations.

```json
{"X0": 250, "Y0": 200, "PX": 500, "PY": 400, "SX": 0, "SY": 0, "W": 500, "H": 400, "rows": 1, "cols": 1}
```

## Outputs

| file | content |
|---|---|
| `registered_<voxel>um.nii.gz` | the registered volume (float32), at the x-y voxel size of the slab files and the finest of their depth voxel sizes, named by its voxel size in µm, as in `registered_20um` or `registered_10x10x5um` |
| `registered_<voxel>um_source.nii.gz` | the source map (int16): the number of the slab that gives each voxel, plus 1000 below `deep_mm`, or −1 where no slab does |
| `warps/slab_NNN.nii.gz` | the warp, an ITK displacement field in mm (LPS) from the registered volume to the slab file. It does not vary with depth and is stored in two planes. The warps of an earlier run in `OUT_DIR` are removed. |
| `run.json` | the code hash, the device, the block JSON without `work` and the pairs of slabs |

In `run.json`, `pairs` lists the pairs of slabs used. Each entry gives the number of matches, how far the window
(`step_mm`) and the cut surface (`cut_mm`) of the newer slab lie below those of the older one, and the median and 95th
percentile of the in-plane and depth residuals in µm. `skipped` lists the other pairs and why. `unmatched` lists the
consecutive slabs that no match [joins](#placement), with the `step_mm` they were placed at.

The sform and qform of the NIfTI files place the [common-frame](#placement) point (X, Y, Z) at world (X, Y, −Z) mm. The
third world axis points up out of the block face, so the world has the specimen's handedness.

### Applying a warp

To resample a slab, write `M`, or any volume on the same voxels, as a NIfTI with axes (x, y, depth) and the affine
diag(vx, vy, −vz, 1), with (vx, vy, vz) its voxel size in mm. A volume of the same field of view with voxels
(ux, uy, uz) takes diag(ux, uy, −uz, 1) with the offset ((ux − vx)/2, (uy − vy)/2, (vz − uz)/2). For 20 µm slab files,

```
antsApplyTransforms -i slab.nii -r registered_20um.nii.gz -t warps/slab_NNN.nii.gz -o slab_NNN.nii.gz
```

resamples the slab, as does SimpleITK with the warp read as a 64-bit vector image. For `M` the result matches the
registered volume wherever the source map names that slab.

## Method

### Grid

Cut surfaces, matches and placement use a working grid with the same spacing on all axes, the multiple of the x-y voxel
size nearest 20 µm. In-plane, blocks of voxels are averaged. In depth every slab is brought to that spacing, by
averaging planes thinner than it and interpolating thicker ones linearly. The coverage mask is where any plane of the
window is positive.

### Cut surface

The cut surface is the plane where log10 mu_s steps up most over three planes either side, searched down to `deep_mm`.
mu_s is first averaged in-plane over 0.1 mm against speckle. Where no step exceeds 0.2, a factor of 1.6, the surface is
the window's first plane, as when the tissue reaches above the window or the window holds none.

### Matches

The tissue just under the cut surface of a slab was also imaged deeper in the window of the slabs before it. Two slabs
can match when the older window, down to `deep_a_mm`, reaches about 0.15 mm or more below the newer cut.

Three-plane patches of the newer slab, 1.28 mm wide and half a patch apart, start 0.08 to 0.40 mm under its cut surface,
in steps of 0.08 mm, and end no deeper than `deep_mm`. Phase correlation finds them in the older slab, from `margin_mm`
under its cut surface down to `deep_a_mm`. A Gaussian weight on the cross-power spectrum
([Eckstein and Vlachos, 2009](https://doi.org/10.1088/0957-0233/20/5/055401)), with a standard deviation of half the
Nyquist frequency, lowers the influence of the finest detail, where the signal-to-noise ratio is lowest. Peaks are
refined in-plane on an upsampled DFT ([Guizar-Sicairos et al., 2008](https://doi.org/10.1364/OL.33.000156)), and in
depth by a triangle fitted to the correlation in the plane of the peak and the two planes next to it. A match is kept
when its peak exceeds ten standard deviations of the correlation over all in-plane shifts and is not in the first or
last plane searched. A patch at least half of which has a mu_s below 10⁻⁵ µm⁻¹, as in a hole of the tissue, is not
matched.

The shift between the two slabs as a whole is found first, by phase correlation of their log mu_s on 0.08 mm pixels. At
every depth offset between the two windows, the correlations of all pairs of planes that far apart are added up, and the
highest peak, in standard deviations of the correlation, gives the shift. Only the tiles that both slabs have count,
with a weight that falls to 0 over 1 mm towards their outline. A coarse pass with the patches 0.08 and 0.16 mm under the
newer cut starts from that shift and finds the offset between the two slabs, up to about 0.5 mm from it in-plane. The
offsets of its matches along x, y and depth are fitted together, each by a plane over x and y, by RANSAC with a capped
cost ([Torr and Zisserman, 2000](https://doi.org/10.1006/cviu.1999.0832)). A distance of 0.04 mm from the planes in
depth counts as much as one of 0.12 mm in-plane, where tiles can be shifted against each other, and distances are capped
there. A ridge penalty keeps a small group of matches from tilting the planes towards one false match far away. At least
half of the kept matches, at twelve places or more, must lie within that cap.

A dense pass then takes the patches at all depths and searches within ±0.10 mm of the fitted depth and around one
in-plane shift, the median of the coarse matches near the planes. Patches whose fitted depth does not lie inside the
searched part of the older slab, or lies at an end of it, are left out. A tile or piece of tissue more than about 0.3 mm
off that shift, or 0.08 mm off the fitted depth, finds too few matches and goes with the tissue around it.

A pair is skipped, and listed in [`run.json`](#outputs), when the coarse pass fails, when the dense pass keeps fewer
than twelve matches, or when the matches put the newer cut surface more than 0.05 mm above the older one.

tilestack stops when no pair is left, and when the matches show that `res_um` is wrong in depth in one of two slabs.
Where patches at one place match at several depths, the distance from the shallowest match to the deepest should be the
same in both slabs. The run stops when it is more than 15 % longer in the older slab, or more than 15 % shorter, at
three quarters or more of at least twelve such places. A match does not count here when `deep_a_mm` cuts its search
short. An error can go unnoticed where two slabs share little tissue, or when it exceeds a factor of two. An error
common to all slabs shows only in the `step_mm` of consecutive slabs, which then differs from the distance the stage
moved.

### Placement

A point (x, y, z) of slab s, in mm from its first voxel, lies in the common frame at

$$(X, Y, Z) = (x, y, z) + a_s + f_s(X, Y) + e_s[n],$$

with n the tile that holds it. The translation a_s takes up the stage step and block motion. The tile translations
e_s[n] take up stitching errors. The cubic B-spline f_s ([Rueckert et al., 1999](https://doi.org/10.1109/42.796284))
takes up smooth deformation and tilt. It is a function of the placed point, so that all slabs share one grid of control
points, 2.56 mm apart.

All slabs are fitted to the matches together, with a Huber loss minimised by iteratively reweighted least squares. The
in-plane and depth parts are fitted separately. An L1 penalty on each tile translation leaves a tile in place unless the
matches move it, and a fused-L1 penalty ([Tibshirani et al., 2005](https://doi.org/10.1111/j.1467-9868.2005.00490.x)) on
the difference of neighbouring tiles favours moving them together. A penalty on the differences between neighbouring
control points ([Eilers and Marx, 1996](https://doi.org/10.1214/ss/1038425655)) keeps the change of the spline from each
slab to the next smooth. Where part of a cut is too thick for matches, the offset between the two slabs is carried over
from the tissue around it.

The matches only show how the slabs lie relative to each other, and over many slabs their small errors add up to a slow
drift. Each spline is therefore taken relative to a weighted mean of all splines, with weights that fall by a factor of
e every 10 slabs away from it. A deformation that a slab shares with the slabs around it is removed with the drift. The
mean of the translations is set to zero, which only fixes the origin of the common frame.

Two slabs share no tissue when the cut between them is thicker than the depth to which the older slab was imaged. Where
no match joins two consecutive slabs, directly or through other slabs, the window of the newer one is placed by the
median step between the windows of the matched pairs, with the older one's spline and no shift in x or y. The step is
per slab number, so a gap in the numbers makes it larger in proportion. This estimate holds when the stage moves by
about the same distance before every cut, even if the cuts are uneven. If the true step was larger, the newer slab lies
too high and covers part of the older one in the volume. An unmatched slab between two slabs that match each other is
placed between them. tilestack prints a warning for unmatched slabs.

### Volume

Each voxel takes the trilinearly interpolated mu_s of the newest slab that covers it, the one that images it closest
under its cut surface. A slab covers a voxel inside its coverage mask, from `margin_mm` under its cut surface down to
`deep_a_mm`. Where tiles overlap after placement, a voxel comes from the tile whose seams are farthest from it. Where
they move apart, each tile is continued past its seam by up to 1.5 working pixels. Seams are not blended, and voxels
that no slab covers stay 0. The volume's in-plane padding around the slab files is 0.64 mm, or more if a slab moves
further.
