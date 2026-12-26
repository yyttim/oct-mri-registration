# OCTREG: Annotation-Free Cross-Modality Registration of Serial-Sectioning Optical Coherence Tomography Tissue Blocks into Ex Vivo Human Brain MRI

octreg registers a serial-sectioning optical coherence tomography (OCT) volume of a tissue block to an ex vivo MRI cropped
around it. It finds a 12-parameter affine from any starting orientation, without annotations or a manual start. When the
slabs of a block do not line up, they are first registered to each other and joined into one volume
([Slab alignment](#slab-alignment)).

| sagittal | coronal | axial |
|---|---|---|
| <img src="docs/figures/result/sagittal_oct.png" width="300" alt="registered OCT, sagittal"> | <img src="docs/figures/result/coronal_oct.png" width="208" alt="registered OCT, coronal"> | <img src="docs/figures/result/axial_oct.png" width="208" alt="registered OCT, axial"> |
| <img src="docs/figures/result/sagittal_oct_boundary.png" width="300" alt="registered OCT with the MRI foreground boundary, sagittal"> | <img src="docs/figures/result/coronal_oct_boundary.png" width="208" alt="registered OCT with the MRI foreground boundary, coronal"> | <img src="docs/figures/result/axial_oct_boundary.png" width="208" alt="registered OCT with the MRI foreground boundary, axial"> |
| <img src="docs/figures/result/sagittal_mri.png" width="300" alt="MRI, sagittal"> | <img src="docs/figures/result/coronal_mri.png" width="208" alt="MRI, coronal"> | <img src="docs/figures/result/axial_mri.png" width="208" alt="MRI, axial"> |

The OCT of the [I58 brainstem block](#i58-brainstem-block) through octreg's affine (top), with the boundary of octreg's MRI
foreground ([§1](docs/METHOD.md#1-masks)) in red (middle), and the MRI crop (bottom). On the sagittal and coronal planes the
red line also encloses MRI tissue beyond the cut ends of the block. In the MRI file's world frame, anterior is on the right
of the sagittal plane and right is on the left of the other planes. [bench/figures.py](bench/figures.py) draws the I58 panels
in freeview.

## Installation

octreg needs Python 3.10 or newer and PyTorch. For a GPU, install a CUDA build of PyTorch from
[pytorch.org](https://pytorch.org/get-started/locally/) before `pip install -e .`; on Windows, the PyTorch that pip takes
from PyPI has no CUDA.

```
git clone https://github.com/yyttim/oct-mri-registration
cd oct-mri-registration
pip install -e .
```

`octreg register` and [slab alignment](#slab-alignment) run on a CUDA GPU or, with `--device cpu`, on the CPU. A GPU is
recommended for full-size volumes. Slab alignment needs the `tilestack` extra, which adds h5py
(`pip install -e ".[tilestack]"`). `pip install -e ".[test]"` adds the test dependencies, and `pytest` runs the tests on
synthetic data on the CPU.

## Method

The search and the refinement maximise F ([§2](docs/METHOD.md#2-similarity)), the correlation between the orientation
tensors of OCT and MRI. The tensors are built from normalised gradients n
([Haber and Modersitzki, 2007](https://doi.org/10.1160/ME9046)).

$$F = \mathrm{corr}\big(P(n_\text{OCT}), P(n_\text{MRI})\big), \qquad P(n) = n n^\top$$

Since n is normalised and P(n) = P(−n), F needs no intensity mapping and ignores contrast polarity.

- The OCT specimen mask and the MRI foreground come from histogram thresholds ([§1](docs/METHOD.md#1-masks)).
- For each of 8,000 rotations, the orientation search scores F at every translation by FFT. It keeps 24 poses
  ([§3](docs/METHOD.md#3-orientation-search)). The outline term O is the correlation of the specimen mask with the MRI
  foreground. Where both images show medium around the tissue, half of the 24 are the best by (F + O) / 2.
- Each pose is refined to an affine under a scale and shear prior (λ = 2), and the one with the lowest loss, up to round-off,
  wins ([§4](docs/METHOD.md#4-affine-refinement)).

## Usage

```
octreg register OCT MRI -o OUT [--oct-spacing-um Z,Y,X] [--oct-mask FILE] [--mri-mask FILE]
                [--params FILE] [--device cuda|cpu]
octreg apply --run OUT --moving MOVING --reference REFERENCE -o RESULT [--inverse]
             [--oct-spacing-um Z,Y,X]
```

`register` writes the files below into `OUT`. The OCT can be NIfTI, OME-TIFF, TIFF or NPY, with voxels ≤ 0 read as missing
data, and the MRI is NIfTI. `--oct-spacing-um` gives the OCT voxel size in µm along numpy z, y, x (NIfTI axes k, j, i). A
file without spacing needs it. The MRI crop must hold the whole block, and both files must show the specimen with the same
handedness ([Scope](docs/METHOD.md#scope)). `--oct-mask` and `--mri-mask` replace the specimen mask and the MRI foreground
with mask files, and `--params` reads parameter overrides from a JSON file ([Parameters](docs/METHOD.md#parameters)).

| file | content |
|---|---|
| `T_oct2mri.txt` | the 4×4 affine in mm from the OCT file's world frame to the MRI file's |
| `oct2mri.lta`, `oct2mri_itk.txt` | the same transform for FreeSurfer and ITK, for NIfTI files whose sform and qform give the world frames octreg used ([Scope](docs/METHOD.md#scope)) |
| `oct_in_mri.nii.gz` | the OCT on the MRI grid |
| `mri_in_oct.nii.gz` | the MRI on the OCT base grid (0.15 mm) |
| `qc.png`, `qc_montage.png` | the OCT, the MRI, their checkerboard and the mask outlines, on one or four planes per OCT axis (axis 0, 1, 2: NIfTI i, j, k, or numpy axes 2, 1, 0 of a TIFF or NPY) |
| `result.json` | inputs, parameters, the transform, the scores of every step and the time per step |

In `qc.png` the OCT should lie on the MRI anatomy. Where both images show medium, the red outline of the MRI foreground
should follow the edge of the specimen. If not, check the inputs against [Scope](docs/METHOD.md#scope).

`apply` resamples an OCT-frame volume onto an MRI-frame grid, or the reverse with `--inverse`. It averages the volume
down to about the grid's smallest spacing in blocks of whole voxels, then interpolates linearly. For a label map, use
nearest-neighbour interpolation instead:

```
# labels in the OCT frame, with ANTs or FreeSurfer
antsApplyTransforms -i LABELS -r MRI -t OUT/oct2mri_itk.txt -n NearestNeighbor -o RESULT
mri_vol2vol --mov LABELS --targ MRI --lta OUT/oct2mri.lta --interp nearest --o RESULT

# labels in the MRI frame, with ANTs
antsApplyTransforms -i LABELS -r OCT -t "[OUT/oct2mri_itk.txt,1]" -n NearestNeighbor -o RESULT
```

## Results

### I58 brainstem block

The pair is an OCT volume of the scattering coefficient mu_s at 20 µm and an ex vivo MRI cropped to the block at 0.08 mm.
octreg was developed on it. It has no reference registration.

| MRI | the start | octreg | NiftyReg reg_aladin |
|---|---|---|---|
| <img src="docs/figures/affine/mri_axial.png" width="175" alt="MRI"> | <img src="docs/figures/affine/start_axial.png" width="175" alt="image box centres aligned"> | <img src="docs/figures/affine/octreg_axial.png" width="175" alt="octreg"> | <img src="docs/figures/affine/reg_aladin_axial.png" width="175" alt="NiftyReg reg_aladin"> |
| **greedy** | **elastix** | **mri_robust_register** | **ANTs** |
| <img src="docs/figures/affine/greedy_axial.png" width="175" alt="greedy"> | <img src="docs/figures/affine/elastix_axial.png" width="175" alt="elastix"> | <img src="docs/figures/affine/mri_robust_register_axial.png" width="175" alt="mri_robust_register"> | <img src="docs/figures/affine/ants_axial.png" width="175" alt="ANTs"> |
| **mri_coreg** | **FLIRT** | **SynthMorph** | |
| <img src="docs/figures/affine/mri_coreg_axial.png" width="175" alt="mri_coreg"> | <img src="docs/figures/affine/flirt_axial.png" width="175" alt="FLIRT"> | <img src="docs/figures/affine/synthmorph_axial.png" width="175" alt="SynthMorph"> | |

The MRI, the OCT at the start (image box centres aligned) and the OCT through octreg and eight standard tools at their
documented settings, with the boundary of octreg's MRI foreground in red. All panels show the axial plane of the top
figure, and [BASELINES.md](bench/baselines/BASELINES.md) shows all three planes.

### Test on the data of Costantini et al. (2023)

Costantini et al. registered 7 T MRI to OCT of a block containing Broca's area
([Science Advances 9:eadg3844, 2023](https://doi.org/10.1126/sciadv.adg3844)). The data of this block, I46, are in
[DANDI:000026](https://dandiarchive.org/dandiset/000026/draft). Their registration R is not ground truth. L, an affine
fitted in this repository to the authors' vessel labels alone, lies 0.16 mm from R on average
([bench/i46/README.md](bench/i46/README.md#reference)). Parts of octreg were tuned on these data, so the test is not
held out.

The MRI is cropped around the block as R places it, ten times per condition with a random shift. The distance from R or
L is the mean displacement over the test's specimen mask, a mask of the OCT tissue made by a threshold and morphology. The
table gives octreg's median over the ten crops.

| condition | distance from R (mm) | distance from L (mm) |
|---|---|---|
| 10° FLASH, 3 mm margin | 0.36 | 0.36 |
| 20° FLASH, 3 mm margin | 0.37 | 0.44 |
| 30° FLASH, 3 mm margin | 0.32 | 0.36 |
| 10° FLASH, 6 mm margin | 0.36 | 0.36 |
| 10° FLASH, 12 mm margin | 0.36 | 0.36 |
| 10° FLASH, 3 mm margin, the test's specimen mask as `--oct-mask` | 0.37 | 0.39 |

On one crop, octreg also starts from the OCT turned by 90° and 180° about each array axis and by 10 random rotations. From
every start it ends 0.35 to 0.37 mm from R.

| OCT | OCT with both lines | MRI placed by R | MRI placed by octreg |
|---|---|---|---|
| <img src="docs/figures/i46/enface/flip1_C3_k8_p300_oct.png" width="190" alt="OCT, plane 300"> | <img src="docs/figures/i46/enface/flip1_C3_k8_p300_oct_lines.png" width="190" alt="OCT with both lines"> | <img src="docs/figures/i46/enface/flip1_C3_k8_p300_mri_reference.png" width="190" alt="MRI placed by R"> | <img src="docs/figures/i46/enface/flip1_C3_k8_p300_mri_octreg.png" width="190" alt="MRI placed by octreg"> |

En-face plane 300 of a 10° FLASH crop with a 3 mm margin, the fifth of the ten crops by octreg's distance from R. The
white-matter boundary of the authors' labels is drawn in red as placed by R and in yellow as placed by octreg
([bench/i46/README.md](bench/i46/README.md#pictures)).

| method | header orientation | near R |
|---|---|---|
| the start | 7.02 | 1.18 |
| octreg | 0.36 | |
| octreg, refinement (§4) only | | 0.36 |
| NiftyReg reg_aladin | 8.44 | 3.02 |
| greedy | 14.32 | 11.32 |
| elastix | 7.50 | 4.05 |
| ANTs | 9.28 | 0.84 |
| mri_robust_register | 13.31 | 11.09 |
| mri_coreg | 9.25 | 5.87 |
| FLIRT | 17.26 | 17.83 |
| SynthMorph | 16.49 | 9.80 |
| FLIRT with its ±180° search | 18.60 | |
| ANTs from the antsAI start | 16.96 | |
| greedy with its search | 23.95 | |

Median distance from R (mm) of standard tools at their documented settings, without masks, on the ten crops of 10° FLASH with
a 3 mm margin. The header orientation is the one the file headers give, 122° from R. Each tool starts there with its own
initialisation. The near-R start is the pose without shear closest to R turned by 10° and shifted by 1 mm. The
first row scores the starts themselves, with the image box centres aligned for the header orientation.
[tables.md](bench/results/I46/tables.md) has every number, including runs with the test's specimen mask as the tools' moving
mask. The protocol is in [bench/i46/README.md](bench/i46/README.md).

### Ablations

Each variant of `bench/ablate.py` changes one thing in the method or its input, or two for signed gradients on the negated
OCT. The table gives the median distance from R over the same ten crops for the variants that change it by more than 0.3 mm.

| variant | distance from R (mm) |
|---|---|
| octreg | 0.36 |
| no orientation search (refinement from the header orientation) | 6.53 |
| no refinement (the first search pose) | 0.87 |
| signed gradients instead of the tensor | 1.28 |
| signed gradients on the negated OCT | 8.82 |
| OCT mirrored along one axis | 7.25 |

When the search takes the gradients over the whole specimen mask instead of only the part more than 0.8 mm inside it, two of
the ten crops end 9.42 and 11.61 mm from R ([ablation.json](bench/results/I46/ablation.json)). For the other eleven variants
([tables.md](bench/results/I46/tables.md#ablation)), the distance from R differs from octreg's by at most 0.14 mm on every
crop. The outline term is not computed on these crops, whose MRI is all tissue, so its variants run on I58 only
([bench/README.md](bench/README.md#ablation-on-i58)).

### Reproducing the results

[bench/README.md](bench/README.md) has the commands for I58. [bench/i46/README.md](bench/i46/README.md) has those for the
test. `bench/results/` holds the stored results. A second run with the same GPU and PyTorch build gives byte-identical
affines on I58 and on one test crop ([repeat.json](bench/results/repeat.json)).

## Slab alignment

A serial-sectioning OCT block is imaged one slab at a time. Each slab is a volume stitched from a mosaic of tiles and
imaged before the next cut. When the imaging window reaches deeper than the cut step, neighbouring slabs image some of the
same tissue. The alignment matches that tissue and moves every slab and its tiles into one frame. The slabs may be of
uneven thickness and shifted against each other in-plane, and their windows may differ in depth and in depth sampling.
The result is one volume, which octreg can register to the MRI.

<img src="docs/figures/tilestack/overlap.png" width="700" alt="three slabs seen from the side, a match and the volume">

Three consecutive slabs seen from the side, each imaged from its own cut downwards (left). The same tissue in slabs s, s+1
and s+2 is a match (orange), and the volume takes each depth from the slab that images it closest to its cut (right).

### Method

A point (x, y, z) of slab s, with n the tile that holds it, is placed at

$$(X, Y, Z) = (x, y, z) + a_s + f_s(X, Y) + e_s[n].$$

The translation a_s takes up the stage step and block motion. The tile translations e_s[n] take up stitching errors. The
cubic B-spline f_s ([Rueckert et al., 1999](https://doi.org/10.1109/42.796284)), a function of the placed point, takes
up smooth deformation and tilt. Each part acts in-plane and in depth.

<img src="docs/figures/tilestack/placement.png" width="700" alt="the tiles of one slab and the three parts of the placement">

The tiles of one slab in the x-y plane (top) and the x-z plane (bottom), and how each part of the placement moves them
from the dashed grey position.

- The cut surface of each slab lies where the log of the scattering coefficient mu_s steps up most with depth.
- Phase correlation finds patches from just under each slab's cut surface in the deeper planes of the slabs before it,
  to a fraction of a voxel ([Guizar-Sicairos et al., 2008](https://doi.org/10.1364/OL.33.000156)).
- All slabs are fitted to these matches at once, with a Huber loss and penalties that keep tile translations small,
  favour neighbouring tiles moving together
  ([Tibshirani et al., 2005](https://doi.org/10.1111/j.1467-9868.2005.00490.x)) and keep the change of the spline from
  each slab to the next smooth. A slow drift of the splines along the stack is removed.
- Where a cut is too thick for two slabs to share tissue, the newer slab is placed by the median depth step between the
  windows of the matched pairs.
- Each voxel of the registered volume takes the mu_s of the newest slab that covers it under its cut surface. The value
  is resampled at the registered position and otherwise left as measured.

[docs/TILESTACK.md](docs/TILESTACK.md#method) gives the details.

### Usage

```
python -m tilestack BLOCK_JSON OUT_DIR [--layout LATTICE_JSON] [--device cuda|cpu]
```

The slab files are HDF5 files, such as MATLAB v7.3 files, with the mu_s volume `M` and its voxel size `res_um`.
`BLOCK_JSON` names the slab files. It also sets how many of the next slabs each slab is matched to and which depths are
searched and written. The tile lattice is read from the outline of the mosaic, when it is turned slightly against x and y,
or from a JSON file given with `--layout` ([docs/TILESTACK.md](docs/TILESTACK.md#usage)).

| file | content |
|---|---|
| `registered_<voxel>um.nii.gz` | the registered volume, at the x-y voxel size of the slab files and the finest of their depth voxel sizes |
| `registered_<voxel>um_source.nii.gz` | the source map: the slab that gives each voxel |
| `warps/slab_NNN.nii.gz` | the placement of each slab as an ITK displacement field |
| `run.json` | the settings, the matched pairs of slabs with their cut thickness and residuals, the pairs skipped and why, and the slabs that no match joins |

[docs/TILESTACK.md](docs/TILESTACK.md#outputs) gives the frames, the codes of the source map and how to apply a warp.
