# Slab alignment

The `tilestack` module registers the slabs of a serial-sectioning OCT block to each other. Each slab is an OCT volume of
the scattering coefficient mu_s, stitched from tiles. When the imaging window reaches deeper than the cut step,
neighbouring slabs share tissue. tilestack matches that tissue and places every slab and its tiles. It writes the
registered volume and one ITK displacement field per slab. The volume is the mu_s of the slabs, resampled at their
registered positions and otherwise unchanged.

## Usage

```
pip install -e ".[tilestack]"
python -m tilestack BLOCK_JSON OUT_DIR [--layout LATTICE_JSON] [--device cuda|cpu]
```

Run `pip install -e` in the root of a clone ([Installation](../README.md#installation)). The `tilestack` extra adds h5py
for the slab files. tilestack runs on a CUDA GPU or, with `--device cpu`, on the CPU. Building the volume takes memory on
that device for one slab file, main memory for the source map and a temporary file of the volume's size in `OUT_DIR`. In
Python, `run(BLOCK_JSON, OUT_DIR, layout=None, device="cuda")` from `tilestack.run` does the same.

### Slab files

Each slab file is an HDF5 file, such as a MATLAB v7.3 file, with two variables. `M` is mu_s in µm⁻¹, and `res_um` is the
voxel size in µm (x, y, depth). In MATLAB `M` is (x, y, depth), which h5py reads as (z, y, x). The imaging window must start
above the cut surface, and z is the depth from the window's first plane. A plane of `M` shown with x down and y across must
be the block face seen from above. Outside the imaged tiles, `M` must be 0. All slabs must have the same shape and voxel
size.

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
| `work` | folder for the caches of the run |
| `slabs` | slab numbers in cut order |
| `neighbours` | how many of the next slabs each slab is matched to, those that still share its tissue |
| `margin_mm` | depth under the cut surface covered by its reflection, not searched or written |
| `deep_mm` | last reliable plane, where mu_s measured in a uniform gel starts to rise |
| `deep_a_mm` | deepest plane at which a slab still matches a newer one, the last plane searched or written |

All keys are required. `deep_mm` and `deep_a_mm` count from the first plane of `M`. `deep_a_mm` must lie above the last
two planes of the [working grid](#grid), and `deep_mm` inside the window. A run stops when the block JSON, the device or a
slab file (its size or modification time) differs from those the caches in `work` were made with. The tilestack code
itself is not compared: after a change to it, use an empty `work`.

### Tile lattice

All slabs share one tile lattice of `rows` × `cols` tiles, each W pixels along x and H along y. Tile (r, c) has its top-left
corner at (X0 + c·PX + r·SX, Y0 + r·PY + c·SY). Rows step along y and columns along x. PX and PY are the tile pitches. SX is
the x shift per row, and SY is the y shift per column. The `--layout` file gives these values under the same names, all
except `rows` and `cols` in pixels of the slab files counted from 0.

Without `--layout`, tilestack uses the lattice cached in `work` or reads one from the outline of the union of the [coverage
masks](#grid). The shifts SX and SY make the outline a staircase: its edge at the lowest x steps once per tile row, and its
edge at the lowest y once per column. This needs at least three rows and three columns, a first row and column complete in
that union, and |SX| and |SY| above one working pixel. Otherwise tilestack stops and asks for `--layout`.

## Outputs

| file | content |
|---|---|
| `registered_<voxel>um.nii.gz` | the registered volume (float32) at the voxel size of the slab files, named by that size in µm, as in `registered_20um` or `registered_10x10x5um` |
| `registered_<voxel>um_source.nii.gz` | the source map (int16): the number of the slab that gives each voxel, plus 1000 below `deep_mm`, or −1 where no slab does |
| `warps/slab_NNN.nii.gz` | the warp, an ITK displacement field in mm (LPS) from the registered volume to the slab file. It does not vary with depth and is stored in two planes. |
| `run.json` | the code hash, the device, the block JSON without `work`, the number of pairs used and the pairs skipped. For the pairs k slabs apart in `slabs`, `residuals.neighbours_k` gives the number of matches and the median and 95th percentile of their in-plane and depth residuals in µm. |

Their sform and qform place the [common-frame](#placement) point (X, Y, Z) at world (X, Y, −Z) mm. The third world axis
points up out of the block face, so the world has the specimen's handedness.

### Applying a warp

To resample a slab, write `M` as a NIfTI with axes (x, y, depth) and the affine diag(vx, vy, −vz, 1), with (vx, vy, vz)
its voxel size in mm. For slab files at 20 µm,

```
antsApplyTransforms -i slab.nii -r registered_20um.nii.gz -t warps/slab_NNN.nii.gz -o slab_NNN.nii.gz
```

resamples it, as does SimpleITK with the warp read as a 64-bit vector image. The result matches the registered volume
wherever the source map names that slab.

## Method

### Grid

Cut surfaces, matches and placement use a working grid, made by averaging blocks of whole voxels to the spacing nearest
20 µm. The x and y voxel sizes must be equal, and the depth voxel size must divide that spacing. The coverage mask is where
the middle plane of the window is positive.

### Cut surface

The cut surface lies where log10 mu_s steps up most, over three planes either side. A surface pixel more than 0.06 mm off
the median of its 3 × 3 neighbourhood takes that median.

### Matches

The tissue just under the cut surface of a slab was imaged deeper in the window of the slabs before it. Three-plane patches
of the newer slab start 0.08 to 0.40 mm under its cut surface and end no deeper than `deep_mm`. Phase correlation finds them
in the older slab, down to `deep_a_mm`. A coarse pass with 2.56 mm patches finds the pair's in-plane shift and fits its depth
offset as a plane by RANSAC with a capped cost (Torr and Zisserman, 2000). Distances from the plane are capped at 0.04 mm,
and a ridge on the tilt keeps the plane of a small group of matches from tilting towards one false match far away. A dense
pass with 1.28 mm patches searches within ±0.10 mm of that plane. Peaks are refined in-plane on an upsampled DFT
(Guizar-Sicairos et al., 2008), and in depth by fitting the peak over the older slab interpolated at quarter planes. A match
is kept when its correlation peak exceeds 0.12 and the plane of that peak is not at an end of the depth search. A pair is
skipped, and listed in [`run.json`](#outputs), when fewer than eight kept coarse matches lie within 0.04 mm of the plane,
when the plane's depth offset at the slab centre is not between 0 and `deep_a_mm`, or when the dense pass keeps no match.
tilestack stops when the remaining pairs do not join every slab.

### Placement

A point (x, y, z) of slab s, in mm from its first voxel, lies in the common frame at

$$(X, Y, Z) = (x, y, z) + a_s + f_s(x, y) + e_s[n],$$

with n the tile that holds it. The translation a_s takes up the stage step and block motion. The tile translations e_s[n]
take up stitching errors. The cubic B-spline f_s, with 2.56 mm control spacing (Rueckert et al., 1999), takes up smooth
deformation and tilt.

All slabs are fitted to the matches together, with a Huber loss minimised by iteratively reweighted least squares. The
in-plane and depth parts are fitted separately. An L1 penalty on each tile translation leaves a tile in place unless the
matches move it, and a fused-L1 penalty (Tibshirani et al., 2005) on the difference of neighbouring tiles favours moving them
together. The matches fix only relative positions, so the mean slab translation is held at zero, and a ridge on the spline's
control values keeps small any deformation the matches leave free, such as one shared by all slabs.

### Volume

Each voxel takes the trilinearly interpolated mu_s of the newest slab that covers it, the one that images it closest
under its cut surface. A slab covers a voxel inside its coverage mask, from `margin_mm` under its cut surface down to
`deep_a_mm`. Where tiles overlap after placement, a voxel comes from the tile whose seams are farthest from it. Seams are
not blended, and voxels that no slab covers stay 0. The volume's in-plane padding around the slab files is 0.64 mm, and
tilestack stops when a slab moves that far in x or y.
