# tilestack: registration of serial-sectioning OCT slabs to each other

tilestack registers the slabs of a serial-sectioning OCT block to each other. Each slab is a block-face OCT volume of
the scattering coefficient mu_s, stitched from a mosaic of tiles and imaged before the next cut. Where the imaging
window, the depth range of a slab, reaches deeper than the cut step, neighbouring slabs image the same tissue. tilestack
matches that tissue and places every slab and every mosaic tile from the matches in one solve. It writes the registered
volume, the mu_s of the slab files resampled at their registered positions with no other change of the values. It also
writes the placement of every slab as an ITK displacement field.

## Method

The [block JSON](#block-json) sets the parameters `neighbours`, `margin_mm`, `deep_mm` and `deep_a_mm`. All other
parameters of the method are fixed in the code.

### Grid

The voxel of the slabs is `res_um` of the [slab files](#slab-files). The cut surfaces, the matches and the placement are
computed on a working grid. It averages the slab files over the whole number of in-plane voxels nearest 20 µm, at least
one, and over as many planes as give the same spacing in depth. That number of planes must be whole, and x and y must
have the same voxel. The working voxel is 20 µm for files at 20, 10 or 5 µm or at 5 × 5 × 2.5 µm. A working pixel is the
in-plane cell of the working grid and a working plane one of its planes. Lengths that set a size, a spacing or a depth on
the grid, such as patch sizes and `margin_mm`, are rounded to whole working pixels or planes. The coverage mask of a slab
is where the middle plane of its window is positive. The registered volume is written at the voxel of the slab files.

### Cut surface

At every working pixel the cut surface lies at the plane where L = log10 mu_s rises most sharply with depth,

$$z_\text{cut} = \arg\max_z \big[\min(L_z, L_{z+1}, L_{z+2}) - \max(L_{z-3}, L_{z-2}, L_{z-1})\big],$$

the maximum taken over the one to three planes above z that the window holds. No single value of L marks the cut surface
everywhere, since the water above it reads brighter the less signal lies under it. A pixel whose cut surface lies more
than 0.06 mm from the median of its 3 × 3 neighbourhood takes that median.

### Correspondences

A match is a pair of points in two slabs that show the same tissue. Each slab is matched to the next `neighbours` slabs.
Of a pair, the newer slab is the one cut later, and the tissue under its cut surface lies deeper in the window of the
older slab. Patches of the newer slab are found in the older slab by phase correlation. A patch is a stack of three
consecutive working planes of L. Its first plane lies 0.08, 0.16, 0.24, 0.32 or 0.40 mm under the median cut surface of
the patch, and its last no deeper than `deep_mm`. The older slab is searched from `margin_mm` under its cut surface down
to `deep_a_mm`. Patches lie where the coverage masks of both slabs cover more than 98 % of them. Each stack is normalised
to zero mean and unit variance and Hann-windowed, and the normalised cross-power spectra of the three pairs of planes are
averaged. The best plane of a patch is the plane of the older slab with the highest correlation peak. Its match is kept
when that peak exceeds 0.12 and the best plane is not at an end of the depth search.

A coarse pass with 2.56 mm patches spaced three quarters of a patch apart, at the first two depths, gives the depth
offset and the in-plane shift of the pair. It searches the older slab no higher than 0.16 mm above the first plane of
the patch. The depth offset is the depth of a point in the older slab minus its depth in the newer slab. It is a linear
function of x and y, fitted to the kept coarse matches and refitted three times. Each refit uses the matches whose
residual from the last fit is less than 6 µm plus three times the median residual of that fit. The shift is the median
in-plane offset of the kept coarse matches, in whole working pixels. A dense pass with 1.28 mm patches spaced half a
patch apart, at all five depths, searches ±0.10 mm around the depth offset, at that shift. In both passes the in-plane
peak is refined on a DFT upsampled twentyfold around it (Guizar-Sicairos et al., Opt. Lett. 33:156, 2008). The depth is
refined by correlation with the older slab interpolated linearly at quarter planes around the best plane.

Two slabs share no usable tissue when fewer than 8 kept coarse matches agree with the depth offset within 0.04 mm. The
same holds when the depth offset at the centre of the slab is not between 0 and `deep_a_mm`. Such a pair is skipped and
listed in [`run.json`](#outputs). tilestack stops when the remaining pairs do not join every slab to the others.

### Placement

The common frame is the frame of the registered volume. A point of slab s lies at (x, y, z) mm in its file, x and y
in-plane and z the depth from the first plane of the window. Voxel (i, j, k) of the file lies at (i·vx, j·vy, k·vz),
(vx, vy, vz) being `res_um` in mm. Slab s places the point in the common frame at

$$(X, Y, Z) = (x, y, z) + a_s + f_s(x, y) + e_s[n],$$

with n the mosaic tile that holds it ([Tile lattice](#tile-lattice)). Each part acts in-plane and in depth. The
translation a_s takes up the stage step and the motion of the block. The smooth deformation f_s, a cubic B-spline over x
and y with 2.56 mm control spacing (Rueckert et al., IEEE Trans. Med. Imaging 18:712, 1999), also carries the slab's
tilt. The tile translation e_s[n] takes up errors in the stitching of the mosaic.

A match says that its two ends land on the same point. Its residual r is the placed newer end minus the placed older
end. All parts of all slabs are solved jointly by minimising

$$\sum_\text{matches} H\big(\lVert r \rVert\big) + \lambda_1 \sum_{s,\,n} \lVert e_s[n] \rVert + \lambda_2 \sum_s \sum_{n \sim n'} \lVert e_s[n] - e_s[n'] \rVert + \frac{\rho}{2} \sum_s \lVert c_s \rVert^2,$$

once for the in-plane components, with ‖·‖ the length of the in-plane vector, and once for depth, with ‖·‖ the absolute
value. H is the Huber loss with threshold 0.005 mm. λ₁ = 0.0006 mm weights an L1 penalty on each tile translation.
λ₂ = 0.015 mm weights a fused-L1 penalty (Tibshirani et al., J. R. Stat. Soc. B 67:91, 2005) between tiles n ~ n′ that
neighbour each other in a row or a column and are both present in the slab. It lets the tiles of a row or a column move
together. ρ = 0.1 weights a ridge on the control values c_s of f_s. All lengths are in mm. The matches fix the slabs only
relative to each other, so the mean of the slab translations is held at zero, and the ridge settles the deformation all
slabs share. Both problems are solved by iteratively reweighted least squares, with 0.001 mm added to each length when
the L1 terms are reweighted. The iterations stop when every parameter changes by less than 0.01 working pixels or
planes, or after 60.

### Volume

Each voxel of the registered volume takes the newest slab that holds it at its registered position. A slab holds a voxel
that lies inside its coverage mask, at least `margin_mm` under its cut surface and no deeper than `deep_a_mm` in its
window. The voxel holds that slab's mu_s, interpolated trilinearly in the slab file. Each slab is resampled tile by
tile. Moved tiles can overlap, and a voxel then takes its slab point from the tile that holds it farthest from the
sides of that tile's lattice cell ([Tile lattice](#tile-lattice)). Only the sides that face a neighbouring tile of the
slab count. The values are not corrected or blended at the seams, and a voxel that no slab holds stays 0. In-plane the
volume covers the slab files with a margin of 0.64 mm on every side. In depth it reaches from above the highest placed
cut surface to below the deepest placed window. tilestack stops when the placement moves a slab by the in-plane margin
or more in x or y.

## Usage

```
pip install -e ".[tilestack]"
python -m tilestack BLOCK_JSON OUT_DIR [--layout LATTICE_JSON]
```

`pip install -e` runs in the root of a clone of the repository ([Installation](../README.md#installation)), and the
`tilestack` extra adds h5py, which reads the slab files. tilestack needs a CUDA GPU. Building the registered volume takes
GPU memory for one slab file and main memory for the source map ([Outputs](#outputs)). The volume is built in a
temporary file in OUT_DIR.

### Slab files

A slab file is a MATLAB v7.3 file with the array `M`, the mu_s of the slab in µm⁻¹, and `res_um`, its voxel in µm (x, y,
depth). h5py reads `M` as (z, y, x), with x the first MATLAB dimension and z growing with depth from the first plane of
the window, above the cut surface. tilestack takes a plane of `M`, shown with x down and y across, to be the block face
seen from above. Outside the imaged tiles, `M` must be 0. All slabs must have the same shape and voxel.

### Block JSON

`BLOCK_JSON` describes the block, for example

```json
{
 "slab_file": "/data/block/slab_{:03d}.mat",
 "work": "/data/block/tilestack_work",
 "slabs": [5, 6, 7, 8],
 "neighbours": 2,
 "margin_mm": 0.06,
 "deep_mm": 0.86,
 "deep_a_mm": 1.12
}
```

| key | meaning |
|---|---|
| `slab_file` | path of the slab files, a Python format string that the slab number fills |
| `work` | folder for the caches of the run (the slabs on the working grid, their cut surfaces and coverage masks, the tile lattice and the matches) |
| `slabs` | slab numbers in cut order |
| `neighbours` | number of following slabs each slab is matched to. It should be the number that still share tissue with a slab, which follows from the depth of the window against the cut step |
| `margin_mm` | depth under the cut surface that holds the surface reflection and is left out of the depth search and the volume, in mm |
| `deep_mm` | end of the reliable planes, where the mu_s of a uniform material such as the embedding gel starts to rise towards the bottom of the window, in mm from the first plane of `M` |
| `deep_a_mm` | deepest plane of a slab that is searched or written to the volume, in mm from the first plane of `M` |

All seven keys are required, and `deep_a_mm` must lie above the last two working planes of the window. The caches hold
only for the settings they were made with, so tilestack records the settings in `work` and stops when a later run in
that folder has other settings.

### Tile lattice

All slabs share one lattice of `rows` × `cols` tiles of size W × H, W along x and H along y. Rows, columns, left and
top refer to a plane shown with x across and y down. Tile (r, c), in row r counted along y and column c counted along
x, has its top-left corner at x = X0 + c·PX + r·SX, y = Y0 + r·PY + c·SY. PX and PY are the pitches along x and y. SX
is the offset in x from one row to the next, and SY the offset in y from one column to the next. Lattice coordinates
give the row and column of a point as real numbers, whole at the tile centres. The lattice cell of a tile is made of the
points whose lattice coordinates round to its row and column. The cells of the outer tiles reach beyond the lattice. A
point belongs to the tile of its lattice cell or, where the slab lacks that tile, to the nearest tile the slab has. A
tile is present in a slab when the slab's coverage mask covers more than 90 % of the PX × PY box around its centre.

`--layout LATTICE_JSON` gives the lattice from the acquisition metadata. It is a JSON with the keys `rows`, `cols`, `W`,
`H`, `X0`, `Y0`, `PX`, `PY`, `SX` and `SY`, all but `rows` and `cols` in pixels of the slab files counted from 0.

Without `--layout`, tilestack takes the lattice cached in `work` or, when `work` has none, reads it from the outline of
the mosaic. The outline is the union of the coverage masks of all slabs. Its left edge, the first covered x at each y,
forms one run of constant x per tile row. Its top edge, the first covered y at each x, forms one run of constant y per
tile column. Runs of at most a tenth of the longest are dropped. A line fitted to the runs of each edge gives X0 and SX,
or Y0 and SY. The starts of the runs after the first give the pitch PY or PX. The run of the outermost row or column,
the one farthest out on its edge, spans the whole tile and gives H or W. The fit needs at least three runs on each edge,
all within a working pixel of the line. On average the runs must step by more than a working pixel from one to the
next. Every run but the outermost must be one pitch long within two working pixels, and the outermost must be shorter
than two pitches. Otherwise tilestack stops with an error that asks for `--layout`. The outline therefore serves only a
mosaic on a regular lattice of at least three rows and three columns, offset by more than a working pixel from one row
or column to the next. Every tile along its left and top edges must be present in at least one slab. Any other mosaic
needs `--layout`.

## Outputs

| file | content |
|---|---|
| `registered_<voxel>um.nii.gz` | the registered volume, float32, at the voxel of the slab files, named by that voxel in µm, for example `registered_20um`, or `registered_5x5x2.5um` when the depth voxel differs from the in-plane voxel |
| `registered_<voxel>um_source.nii.gz` | the source map, int16, with the number of the slab whose mu_s a voxel holds, plus 1000 below `deep_mm`, and −1 where no slab holds it |
| `warps/slab_NNN.nii.gz` | the placement of slab NNN as an ITK displacement field on the in-plane grid of the registered volume, in two planes at its top and bottom since the placement does not change with depth. At each point it holds the displacement in mm, in ITK's LPS convention, to the point of the slab placed there. Where no moved tile holds the point, it takes the displacement of the nearest point that a moved tile holds |
| `run.json` | a hash of the tilestack code, the block JSON without `work`, the number of slab pairs used and the pairs skipped. `residuals.neighbours_k` gives, for the pairs of slabs k apart in `slabs`, the number of matches and the median and 95th percentile of their in-plane and depth residuals in µm |

The sform and qform of the outputs place the common-frame point (X, Y, Z) at world (X, Y, −Z) mm. The third world axis
points up out of the block face, so the world has the specimen's handedness.

### Applying a warp

A warp maps each point of the registered volume to the point of the slab file placed there. To resample a slab onto the
registered volume, write it as a NIfTI with the array of `M` transposed to (x, y, depth) and the affine
diag(vx, vy, −vz, 1). Its voxel (i, j, k) then lies at world (i·vx, j·vy, −k·vz) mm. For slab files at 20 µm,

```
antsApplyTransforms -i slab.nii -r registered_20um.nii.gz -t warps/slab_NNN.nii.gz -o slab_NNN.nii.gz
```

resamples it, and so does SimpleITK with the warp read as a 64-bit vector image in a `DisplacementFieldTransform`. The
resampled slab reproduces the registered volume wherever the source map names that slab.
