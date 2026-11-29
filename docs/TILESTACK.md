# tilestack

tilestack registers the slabs of a serial-sectioning OCT block to each other. Each slab is an OCT volume of the
scattering coefficient mu_s, stitched from tiles. When the imaging window reaches deeper than the cut step, neighbouring
slabs share tissue. tilestack matches that tissue and places every slab and its tiles. It writes the registered volume
and one ITK displacement field per slab. The volume holds the mu_s of the slabs resampled at their registered positions,
with no other change of the values.

## Usage

```
pip install -e ".[tilestack]"
python -m tilestack BLOCK_JSON OUT_DIR [--layout LATTICE_JSON]
```

Run `pip install -e` in the root of a clone ([Installation](../README.md#installation)). The `tilestack` extra adds h5py
for the slab files. tilestack needs a CUDA GPU. Building the volume takes GPU memory for one slab file, main memory for the
source map and a temporary file of the volume's size in `OUT_DIR`.

### Slab files

Slab files are MATLAB v7.3 files with `M`, the mu_s in µm⁻¹, and `res_um`, the voxel in µm (x, y, depth). In MATLAB `M` is
(x, y, depth), which h5py reads as (z, y, x). The window must start above the cut surface, and z is the depth from its first
plane. A plane of `M` shown with x down and y across must be the block face seen from above. Outside the imaged tiles, `M`
must be 0. All slabs must have the same shape and voxel.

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
| `slab_file` | slab file path, a Python format string of the slab number |
| `work` | folder for the caches of the run |
| `slabs` | slab numbers in cut order |
| `neighbours` | number of following slabs each slab is matched to, set to those still sharing its tissue |
| `margin_mm` | depth under the cut surface taken by its reflection, not searched or written |
| `deep_mm` | last reliable plane, where mu_s measured in a uniform gel starts to rise |
| `deep_a_mm` | deepest plane of a slab that is searched or written |

All keys are required. `deep_mm` and `deep_a_mm` count from the first plane of `M`. `deep_a_mm` must lie above the last
two planes of the [working grid](#grid). A run stops when its settings differ from those of the caches in `work`.

### Tile lattice

All slabs share one tile lattice of `rows` × `cols` tiles, each W pixels along x and H along y. Tile (r, c) has its top-left
corner at (X0 + c·PX + r·SX, Y0 + r·PY + c·SY). Rows step along y and columns along x. PX and PY are the tile pitches, SX the
x shift per row and SY the y shift per column. `--layout LATTICE_JSON` holds these values under the same names, all but
`rows` and `cols` in pixels of the slab files counted from 0.

Without `--layout`, tilestack uses the lattice cached in `work` or reads one from the outline of the union of the
[coverage masks](#grid). This needs at least three rows and three columns, a first row and column complete in that union,
and |SX| and |SY| above one working pixel. Otherwise tilestack stops and asks for `--layout`.

## Outputs

| file | content |
|---|---|
| `registered_<voxel>um.nii.gz` | the registered volume, float32, at the voxel of the slab files, named by that voxel in µm (`registered_20um`, `registered_5x5x2.5um`) |
| `registered_<voxel>um_source.nii.gz` | the source map, int16, with the number of the slab that gives each voxel, plus 1000 below `deep_mm`, and −1 where none does |
| `warps/slab_NNN.nii.gz` | the warp, an ITK displacement field (mm, LPS) from the registered volume to the slab file, constant in depth and stored in two planes |
| `run.json` | the code hash, the block JSON without `work`, the number of pairs used, the pairs skipped, and the match residuals in µm per slab distance |

Their sform and qform place the [common-frame](#placement) point (X, Y, Z) at world (X, Y, −Z) mm. The third world axis
points up out of the block face, so the world has the specimen's handedness.

### Applying a warp

To resample a slab, write `M` as a NIfTI with axes (x, y, depth) and the affine diag(vx, vy, −vz, 1), with (vx, vy, vz)
its voxel in mm. For slab files at 20 µm,

```
antsApplyTransforms -i slab.nii -r registered_20um.nii.gz -t warps/slab_NNN.nii.gz -o slab_NNN.nii.gz
```

resamples it, as does SimpleITK with the warp read as a 64-bit vector image. The result matches the registered volume
wherever the source map names that slab.

## Method

### Grid

Cut surfaces, matches and placement use a working grid that averages whole numbers of voxels to the spacing nearest
20 µm. The x and y voxels must be equal, and the depth voxel must divide that spacing. The coverage mask is where the
middle plane of the window is positive.

### Cut surface

The cut surface lies where log10 mu_s steps up most, over three planes either side. Outliers take the median of their
3 × 3 neighbourhood.

### Correspondences

Three-plane patches of the newer slab are found in the older slab by phase correlation. They start 0.08 to 0.40 mm under
the cut surface and end no deeper than `deep_mm`. A coarse pass with 2.56 mm patches finds the pair's in-plane shift and
fits its depth offset as a plane. A dense pass with 1.28 mm patches searches within ±0.10 mm of that plane. Peaks are
refined in-plane on an upsampled DFT (Guizar-Sicairos et al., 2008) and in depth at quarter planes. A pair with too little
shared tissue is skipped and listed in [`run.json`](#outputs). tilestack stops when the remaining pairs do not join every
slab.

### Placement

A point (x, y, z) of slab s, in mm from its first voxel, lies in the common frame at

$$(X, Y, Z) = (x, y, z) + a_s + f_s(x, y) + e_s[n],$$

with n the tile that holds it. The translation a_s takes up the stage step and block motion, and the tile translation
e_s[n] stitching errors. The cubic B-spline f_s, with 2.56 mm control spacing (Rueckert et al., 1999), takes up smooth
deformation and tilt.

All slabs are fitted jointly to the matches with a Huber loss, once in-plane and once in depth, by iteratively
reweighted least squares. An L1 penalty acts on each tile translation and a ridge on the spline values. A fused-L1
penalty (Tibshirani et al., 2005) between neighbouring tiles lets a row or a column move together. The mean slab
translation is held at zero, since the matches fix only relative positions.

### Volume

Each voxel takes the trilinearly interpolated mu_s of the newest slab that holds it inside its coverage mask, between
`margin_mm` under the cut surface and `deep_a_mm`. Where moved tiles overlap, a voxel takes the tile that holds it
farthest from that tile's seams. Seams are not blended, and voxels that no slab holds stay 0. The volume's in-plane
margin around the slab files is 0.64 mm, and tilestack stops when a slab moves that far in x or y.
