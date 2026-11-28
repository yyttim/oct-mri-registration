# octreg and tilestack

**octreg** registers a serial-sectioning optical coherence tomography (OCT) volume of a tissue block to an ex-vivo MRI cropped
around the block. It finds an affine transform from any starting orientation, with no labels and no manual start.

**tilestack** registers the slabs of a serial-sectioning OCT block to each other and writes them as one registered volume
([below](#tilestack)). Each slab is a block-face OCT volume, stitched from a mosaic of tiles and imaged before the next cut.

| sagittal | coronal | axial |
|---|---|---|
| <img src="docs/figures/result/sagittal_oct.png" width="300" alt="registered OCT, sagittal"> | <img src="docs/figures/result/coronal_oct.png" width="208" alt="registered OCT, coronal"> | <img src="docs/figures/result/axial_oct.png" width="208" alt="registered OCT, axial"> |
| <img src="docs/figures/result/sagittal_oct_boundary.png" width="300" alt="registered OCT with the MRI foreground boundary, sagittal"> | <img src="docs/figures/result/coronal_oct_boundary.png" width="208" alt="registered OCT with the MRI foreground boundary, coronal"> | <img src="docs/figures/result/axial_oct_boundary.png" width="208" alt="registered OCT with the MRI foreground boundary, axial"> |
| <img src="docs/figures/result/sagittal_mri.png" width="300" alt="MRI, sagittal"> | <img src="docs/figures/result/coronal_mri.png" width="208" alt="MRI, coronal"> | <img src="docs/figures/result/axial_mri.png" width="208" alt="MRI, axial"> |

The OCT of the I58 brainstem block registered by octreg onto its MRI crop (top), the same with octreg's MRI foreground
boundary (§1 below) in red (middle), and the MRI (bottom). The planes pass through the centroid of the MRI foreground, and each
panel is a freeview screenshot of the whole crop at one pixel per 0.08 mm voxel. Anterior is on the right of the sagittal
plane, and the subject's right is on the left of the coronal and axial planes.

## Method

The orientation search and the affine refinement of octreg maximise one similarity, the correlation of the
gradient-orientation tensors of the two volumes ([§2 of docs/METHOD.md](docs/METHOD.md#2-similarity)),

$$F = \mathrm{corr}\big(P(n_\text{OCT}),\, P(n_\text{MRI})\big), \qquad P(n) = n n^\top,$$

where n is the normalised image gradient and ⟨P(n), P(n′)⟩ = (n·n′)², the squared product of normalised gradient fields (Haber
and Modersitzki, 2007). P(n) = P(−n), so F needs neither an intensity mapping between OCT and MRI nor their contrast polarity.
As an inner product of six-channel fields, F can be computed at every translation by FFT, as in Cross-Sim-NGF (Öfverstedt et
al., 2022). F runs over the OCT points more than 0.8 mm inside the specimen mask (§1). The MRI tensors are zero outside the MRI
foreground, so OCT tissue placed there lowers F.

- **§1 Masks.** The OCT specimen mask holds the voxels with signal and isotropic texture, each decided by the lower of Otsu's
  threshold and the triangle threshold of its histogram. Isotropic texture separates tissue from doped agarose, which can be as
  bright as tissue but whose section stripes and tile seams vary along one axis only. The MRI foreground is the voxels above a
  histogram valley whose darker class lies mostly outside the convex hull of the brighter voxels. The embedding medium lies
  outside that hull, while white matter under cortex lies inside it.
- **§3 Orientation search.** For each of 8,000 rotations, F is scored at every translation inside the crop. The outline term O,
  the correlation of the OCT specimen mask with the MRI foreground, places a block by its shape. Poses are proposed by F and,
  where both images show medium around the tissue, also by (F + O) / 2. After non-maximum suppression, 24 poses go to §4.
- **§4 Affine refinement.** Every pose is refined on F to a 12-parameter affine under a prior on scale and shear with weight
  λ = 2. The refinement runs on the 0.15 mm base grid with gradient scales from 0.6 down to 0.3 mm. The pose with the lowest
  final loss, 1 − F plus the prior, wins.

[docs/METHOD.md](docs/METHOD.md) gives the equations and the parameters.

## Installation

```
git clone https://github.com/yyttim/oct-mri-registration
cd oct-mri-registration
pip install -e .
```

octreg requires Python 3.10 or newer and PyTorch. A CUDA GPU is recommended for full-size volumes. `pip install -e ".[test]"`
adds the test dependencies, and `pytest` runs the tests on synthetic data on the CPU.

## Usage

```
octreg register OCT MRI -o OUT [--oct-spacing-um Z,Y,X] [--oct-mask FILE] [--mri-mask FILE] [--params FILE] [--device cuda|cpu]
octreg apply --run OUT --moving MOVING --reference REFERENCE -o RESULT [--inverse] [--oct-spacing-um Z,Y,X]
```

`register` writes the outputs below into `OUT`. The OCT can be NIfTI, TIFF, OME-TIFF or NPY, and the MRI is NIfTI. The MRI
crop must hold the whole block, and the two files must show the specimen with the same handedness
([Scope](docs/METHOD.md#scope)). `--oct-spacing-um` gives the OCT voxel spacing in µm along the numpy axes z, y, x (NIfTI axes
k, j, i), which a TIFF or NPY without spacing needs. It replaces the spacing of the OCT file and of an `--oct-mask` file of the
same array shape. `--oct-mask` and `--mri-mask` replace the specimen mask and the MRI foreground of §1 with files whose positive
voxels form the mask. A specimen mask file is kept only where the OCT is positive, and the OCT file itself serves as
`--oct-mask` when it is exactly zero outside the tissue. `--params` reads overrides of the fields of `octreg.params.Params`
from a JSON file ([Parameters](docs/METHOD.md#parameters)).

`apply` resamples an OCT-frame volume onto an MRI-frame reference through the affine, or with `--inverse` an MRI-frame volume
onto an OCT-frame reference through the inverse affine. The same functions are available in Python:
`from octreg.register import register, apply`.

| file | content |
|---|---|
| `T_oct2mri.txt` | 4×4 affine in mm from the world frame of the OCT file to that of the MRI file |
| `oct2mri.lta`, `oct2mri_itk.txt` | the same affine for FreeSurfer and ITK, for NIfTI files whose sform and qform, where set, give the world frame octreg read ([Scope](docs/METHOD.md#scope)) |
| `oct_in_mri.nii.gz` | the OCT on the MRI grid, through the affine |
| `mri_in_oct.nii.gz` | the MRI on the OCT base grid (0.15 mm), through the affine |
| `qc.png`, `qc_montage.png` | the OCT, the MRI through the affine, their checkerboard and the outlines of the MRI foreground (red) and the specimen mask (cyan), on one plane per OCT axis (`qc.png`) or four (`qc_montage.png`) |
| `result.json` | inputs, parameters, the transform, the scores of every step and the time per step |

A registration is judged by eye. The OCT should lie on the same MRI anatomy, and where both images show medium around the
tissue, the MRI foreground boundary should follow the edge of the OCT specimen.

## Results

### I58 brainstem block

The pair is an OCT of 1457 × 2013 × 1595 voxels at 20 µm and an MRI crop of 343 × 489 × 495 voxels at 0.08 mm. There is no
reference registration for it, so the results are shown and not scored. Eight standard registration tools run on the same
pair, each at the setting its documentation gives. The moving image is the OCT box-averaged to the 0.08 mm voxels of the MRI.
FLIRT runs with both headers scaled x10, because its schedule resamples the images to fixed voxel sizes in mm
([bench/baselines](bench/baselines/README.md)).

| MRI | image box centres aligned (the start) | octreg | NiftyReg reg_aladin |
|---|---|---|---|
| <img src="docs/figures/affine/mri_axial.png" width="175" alt="MRI"> | <img src="docs/figures/affine/start_axial.png" width="175" alt="image box centres aligned"> | <img src="docs/figures/affine/octreg_axial.png" width="175" alt="octreg"> | <img src="docs/figures/affine/reg_aladin_axial.png" width="175" alt="NiftyReg reg_aladin"> |
| **greedy** | **elastix** | **mri_robust_register** | **ANTs** |
| <img src="docs/figures/affine/greedy_axial.png" width="175" alt="greedy"> | <img src="docs/figures/affine/elastix_axial.png" width="175" alt="elastix"> | <img src="docs/figures/affine/mri_robust_register_axial.png" width="175" alt="mri_robust_register"> | <img src="docs/figures/affine/ants_axial.png" width="175" alt="ANTs"> |
| **mri_coreg** | **FLIRT** | **SynthMorph** | |
| <img src="docs/figures/affine/mri_coreg_axial.png" width="175" alt="mri_coreg"> | <img src="docs/figures/affine/flirt_axial.png" width="175" alt="FLIRT"> | <img src="docs/figures/affine/synthmorph_axial.png" width="175" alt="SynthMorph"> | |

The axial plane of the figure at the top, with the MRI foreground boundary in red. The panels show the MRI, the OCT in its
header orientation with the image box centres aligned (the start) and the OCT through each affine. Through the SynthMorph
affine only a corner of the OCT reaches this plane, at the lower right. [BASELINES.md](bench/baselines/BASELINES.md) shows
every tool on all three planes, with the scale and determinant of each affine.

### Test on the data of Costantini et al. (2023)

Costantini et al. scanned one fixed human hemisphere with 7 T MRI at 0.15 mm and cut out a block holding Broca's area. They
imaged the block with serial-sectioning OCT and registered the MRI to the OCT with an affine transform
([Science Advances 9:eadg3844, 2023](https://doi.org/10.1126/sciadv.adg3844)). The data are public in
[DANDI:000026](https://dandiarchive.org/dandiset/000026/draft) (sample I46, CC BY 4.0). The reference R is the authors'
registration, not ground truth. L is an affine fitted from the OCT vessel segmentation to the MRI vessel labels alone. It lies
0.16 mm from R on average over the OCT tissue and 0.31 mm at the 95th percentile. Distances from R below about 0.3 mm are
therefore not interpreted. octreg was developed on the I58 pair and parts of it were set with runs on these data, so this is
not a held-out test.

The MRI is cropped around the block as R places it. The conditions are a 3 mm margin on the three 7 T FLASH images, of flip
angles 10°, 20° and 30°, and 6 and 12 mm margins on the 10° FLASH. Each condition has ten crops with a seeded random shift
(crops k = 0 to 9). Every method gets the OCT as released, in which most of the agarose around the block is zero, and octreg
runs at its default parameters with its own masks. The distance from R is the mean displacement from R over the OCT tissue,
the test's specimen mask (`bench/i46/octmask_24um.nii.gz`, made from the OCT by a threshold and morphology). Where distances
from R differ by less than about 0.3 mm, the vessel distance compares the results. It is the median distance from the MRI
vessel labels, placed in the OCT tissue by the transform, to the nearest OCT vessel of the dataset's segmentation. It does not
use R. R was fitted in part to these labels, and L to them alone. Every table entry other than R and L is the median over the
ten crops of a condition, a run without a transform counted as beyond every other ([bench/i46/README.md](bench/i46/README.md)).

| | distance from R (mm) | vessel distance (mm) |
|---|---|---|
| R, the reference | 0 | 0.100 |
| L, an affine fitted to the vessel labels | 0.16 | 0.093 |
| octreg, 10° FLASH, 3 mm margin | 0.36 | 0.155 |
| octreg, 20° FLASH, 3 mm margin | 0.37 | 0.148 |
| octreg, 30° FLASH, 3 mm margin | 0.32 | 0.134 |
| octreg, 10° FLASH, 6 mm margin | 0.36 | 0.156 |
| octreg, 10° FLASH, 12 mm margin | 0.36 | 0.158 |
| octreg, 10° FLASH, 3 mm margin, the test's specimen mask as `--oct-mask` | 0.37 | 0.157 |

On the k = 0 crop of the 10° FLASH with a 3 mm margin, octreg also starts from the OCT turned by 90° and 180° about each array
axis and by 10 random rotations. From every start it ends 0.35 to 0.37 mm from R.

| OCT | OCT with the lines through R and through octreg | MRI through R | MRI through octreg |
|---|---|---|---|
| <img src="docs/figures/i46/enface/flip1_C3_k8_p300_oct.png" width="190" alt="OCT, plane 300"> | <img src="docs/figures/i46/enface/flip1_C3_k8_p300_oct_lines.png" width="190" alt="OCT with the lines through R and through octreg"> | <img src="docs/figures/i46/enface/flip1_C3_k8_p300_mri_reference.png" width="190" alt="MRI through R"> | <img src="docs/figures/i46/enface/flip1_C3_k8_p300_mri_octreg.png" width="190" alt="MRI through octreg"> |

En-face plane 300 of the 627 OCT planes (12 µm in the plane), for the crop at the lower median of the ten distances under
octreg (10° FLASH, 3 mm margin, k = 8). The red line is the white-matter boundary of the authors' manual MRI labels placed
through R, and the yellow line the same boundary placed through octreg. The MRI panels show the crop resampled through each,
with the white matter dark, and every panel is at freeview's default grey window.

The standard tools run on the ten crops of the 10° FLASH with a 3 mm margin, each at the setting its documentation gives. Each
takes its own start from the header orientation. With the image box centres aligned, the header orientation lies 7.0 mm from R
and is turned by 122° from it. FLIRT, ANTs and greedy also run with their own global rotation search.

| method | distance from R (mm) |
|---|---|
| octreg | 0.36 |
| NiftyReg reg_aladin | 8.44 |
| greedy | 14.32 |
| elastix | 7.50 |
| ANTs | 9.28 |
| mri_robust_register | 13.31 |
| mri_coreg | 9.25 |
| FLIRT | 17.26 |
| SynthMorph | 16.49 |
| FLIRT, its search over ±180° | 18.60 |
| ANTs, antsAI start | 16.96 |
| greedy, its search | 23.95 |

The same tools also start near R and at R. The start near R is R turned by 10° and shifted by 1 mm, and the start at R is the
shear-free pose closest to R. The tools run without and with the test's specimen mask as their moving mask. octreg's
refinement (§4) runs alone from the same starts, with its own masks.

| method | near R | near R, moving mask | at R | at R, moving mask |
|---|---|---|---|---|
| the start | 1.18 | 1.18 | 0.09 | 0.09 |
| octreg, §4 alone | 0.36 | | 0.36 | |
| NiftyReg reg_aladin | 3.02 | 3.02 | 2.98 | 2.98 |
| greedy | 11.32 | 1.55 | 7.42 | 0.62 |
| elastix | 4.05 | no transform | 4.04 | no transform |
| ANTs | 0.84 | 0.82 | 0.52 | 0.35 |
| mri_robust_register | 11.09 | 11.60 | 10.40 | 10.47 |
| mri_coreg | 5.87 | 5.90 | 5.91 | 6.09 |
| FLIRT | 17.83 | 17.93 | 20.19 | 16.72 |
| SynthMorph | 9.80 | | 11.06 | |

Distance from R in mm. SynthMorph takes no moving mask, NiftyReg 2.1.2 does not use it, and elastix ends without a transform on
every crop with it. Started at R, octreg's refinement alone, ANTs, and ANTs and greedy with the moving mask differ by less than
0.3 mm in distance from R. Their vessel distances are 0.155, 0.193, 0.170 and 0.183 mm.

[bench/results/I46/tables.md](bench/results/I46/tables.md) gives every number, and [bench/i46/README.md](bench/i46/README.md)
the other OCT planes and the white-matter boundary placed through each standard tool.

### Ablations

Each variant changes one thing in the method or its input (`bench/ablate.py`). The table gives the median of each variant over
the ten crops of the 10° FLASH with a 3 mm margin.

| variant | distance from R (mm) | vessel distance (mm) |
|---|---|---|
| octreg | 0.36 | 0.155 |
| no orientation search: the refinement from the header orientation with the image box centres aligned | 6.53 | 0.243 |
| no refinement: the first search pose | 0.87 | 0.214 |
| only the first search pose refined | 0.36 | 0.155 |
| signed normalised gradients instead of their tensor | 1.28 | 0.202 |
| the same, with the OCT intensities negated | 8.82 | 0.279 |
| no scale and shear prior | 0.47 | 0.148 |
| the scale and shear prior at a quarter of its weight (λ = 0.5) | 0.36 | 0.150 |
| the scale and shear prior at four times its weight (λ = 8) | 0.37 | 0.161 |
| rigid refinement | 0.38 | 0.162 |
| the trace-free tensor n nᵀ − \|n\|² I / 3 instead of n nᵀ | 0.38 | 0.159 |
| F without the subtraction of the means | 0.34 | 0.151 |
| in the search, OCT gradients over the whole specimen mask instead of only its part more than 0.8 mm inside | 0.36 | 0.155 |
| the MRI divided by its Gaussian blur (σ 5 mm) inside the foreground | 0.35 | 0.153 |
| the OCT specimen mask from the signal threshold alone, without the texture rule | 0.35 | 0.154 |
| the OCT voxel size given 5 % too large | 0.42 | 0.163 |
| the OCT voxel size given 5 % too small | 0.48 | 0.173 |
| the OCT array mirrored along one axis, a mirror image of the block | 7.25 | 0.236 |

With the search gradients over the whole specimen mask the median stays at 0.36 mm, but two of the ten crops end 9.42 and
11.61 mm from R. The MRI of all ten crops is all tissue, so the outline term is not computed on them.

| no outline term | signed gradients | signed gradients, OCT negated | no refinement |
|---|---|---|---|
| <img src="docs/figures/ablation/no_outline.png" width="175" alt="no outline term"> | <img src="docs/figures/ablation/signed.png" width="175" alt="signed gradients"> | <img src="docs/figures/ablation/signed_neg.png" width="175" alt="signed gradients, OCT negated"> | <img src="docs/figures/ablation/no_refine.png" width="175" alt="no refinement"> |
| **turned 90°, the start** | **turned 90°, no orientation search** | **turned 90°, octreg** | **the OCT specimen mask from the signal threshold alone** |
| <img src="docs/figures/ablation/turned_start.png" width="175" alt="turned 90°, the start"> | <img src="docs/figures/ablation/turned_no_search.png" width="175" alt="turned 90°, no orientation search"> | <img src="docs/figures/ablation/turned_octreg.png" width="175" alt="turned 90°, octreg"> | <img src="docs/figures/ablation/signal_only.png" width="175" alt="the OCT specimen mask from the signal threshold alone"> |

The sagittal plane of the figure at the top through each variant on I58, with the MRI foreground boundary in red. The three
turned panels start from the OCT turned by 90° about its sectioning axis. [bench/README.md](bench/README.md) shows every
variant of `bench/ablate.py` on I58.

## Reproducing the results

[bench/README.md](bench/README.md) gives the commands of the I58 benchmark, whose data are not distributed with the repository.
[bench/i46/README.md](bench/i46/README.md) gives those of the test on the data of Costantini et al. (2023), from the download
to the tables and figures. The stored results are in `bench/results/`. octreg has no random element. A second run on the same
GPU gives byte-identical affines on I58 and on the k = 0 crop of the test (`bench/repeat.py`).
[bench/results/repeat.json](bench/results/repeat.json) holds the comparison, with the Python, PyTorch, CUDA, GPU and OS of
these runs. Another GPU or PyTorch build can change the order of the floating-point sums, so the affine need not be
byte-identical there.

## tilestack

When the imaging window, the depth range of a slab, reaches deeper than the cut step, neighbouring slabs image the same
tissue. tilestack matches that tissue and moves each slab by a translation, a smooth deformation and a translation of each
mosaic tile, in-plane and in depth, all solved at once. The registered volume holds the raw scattering coefficient mu_s of the
slabs at their registered positions, with no other change of the values. The placement of every slab is written as an ITK
displacement field.

```
pip install -e ".[tilestack]"
python -m tilestack BLOCK_JSON OUT_DIR [--layout LATTICE_JSON]
```

The `tilestack` extra adds h5py, which reads the slab files (MATLAB v7.3), and tilestack needs a CUDA GPU. `BLOCK_JSON` names
the slab files and the settings of the block. tilestack reads the tile lattice, the positions of the mosaic tiles, from the
outline of the mosaic, or takes it from the acquisition metadata with `--layout`. When the outline does not give the lattice,
tilestack stops with an error that asks for `--layout`. [docs/TILESTACK.md](docs/TILESTACK.md) gives the method, the block
JSON, the lattice and the outputs.
