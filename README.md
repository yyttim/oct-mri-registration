# octreg and tilestack

octreg registers a serial-sectioning optical coherence tomography (OCT) volume of a tissue block to an ex-vivo MRI cropped
around it. It finds a 12-parameter affine from any starting orientation, without labels or a manual start.

tilestack registers the slabs of a serial-sectioning OCT block to each other ([below](#tilestack)).

| sagittal | coronal | axial |
|---|---|---|
| <img src="docs/figures/result/sagittal_oct.png" width="300" alt="registered OCT, sagittal"> | <img src="docs/figures/result/coronal_oct.png" width="208" alt="registered OCT, coronal"> | <img src="docs/figures/result/axial_oct.png" width="208" alt="registered OCT, axial"> |
| <img src="docs/figures/result/sagittal_oct_boundary.png" width="300" alt="registered OCT with the MRI foreground boundary, sagittal"> | <img src="docs/figures/result/coronal_oct_boundary.png" width="208" alt="registered OCT with the MRI foreground boundary, coronal"> | <img src="docs/figures/result/axial_oct_boundary.png" width="208" alt="registered OCT with the MRI foreground boundary, axial"> |
| <img src="docs/figures/result/sagittal_mri.png" width="300" alt="MRI, sagittal"> | <img src="docs/figures/result/coronal_mri.png" width="208" alt="MRI, coronal"> | <img src="docs/figures/result/axial_mri.png" width="208" alt="MRI, axial"> |

The OCT of the I58 brainstem block through octreg's affine (top), with the MRI foreground boundary in red (middle), and
the MRI crop (bottom). Anterior is on the right of the sagittal plane, and the subject's right on the left of the others.

## Method

The search and the refinement maximise F ([§2](docs/METHOD.md#2-similarity)), the correlation of the orientation tensors
of OCT and MRI, made from normalised gradients n (Haber and Modersitzki, 2007).

$$F = \mathrm{corr}\big(P(n_\text{OCT}),\, P(n_\text{MRI})\big), \qquad P(n) = n n^\top$$

Since n is normalised and P(n) = P(−n), F needs no intensity mapping and ignores contrast polarity.

- The OCT specimen mask and the MRI foreground come from histogram thresholds ([§1](docs/METHOD.md#1-masks)).
- The orientation search scores F at every translation of each of 8,000 rotations by FFT and keeps 24 poses
  ([§3](docs/METHOD.md#3-orientation-search)). Where both images show medium around the tissue, half of them are the best
  by (F + O) / 2. The outline term O is the correlation of the specimen mask with the MRI foreground.
- Each pose is refined to an affine under a scale and shear prior (λ = 2), and the one with the lowest loss wins
  ([§4](docs/METHOD.md#4-affine-refinement)).

## Installation

```
git clone https://github.com/yyttim/oct-mri-registration
cd oct-mri-registration
pip install -e .
```

octreg requires Python 3.10 or newer and PyTorch. A CUDA GPU is recommended for full-size volumes, and `--device cpu` runs
without one. `pip install -e ".[test]"` adds the test dependencies, and `pytest` runs the tests on synthetic data on the CPU.

## Usage

```
octreg register OCT MRI -o OUT [--oct-spacing-um Z,Y,X] [--oct-mask FILE] [--mri-mask FILE] [--params FILE] [--device cuda|cpu]
octreg apply --run OUT --moving MOVING --reference REFERENCE -o RESULT [--inverse] [--oct-spacing-um Z,Y,X]
```

`register` writes the files below into `OUT`. The OCT can be NIfTI, OME-TIFF, TIFF or NPY, and the MRI is NIfTI.
`--oct-spacing-um` gives the OCT voxel size in µm along numpy z, y, x (NIfTI axes k, j, i), which a file without spacing
needs. The MRI crop must
hold the whole block, and both files must show the specimen with the same handedness ([Scope](docs/METHOD.md#scope)).
`--oct-mask` and `--mri-mask` replace the specimen mask and the MRI foreground with mask files, and `--params` reads
parameter overrides from a JSON file ([Parameters](docs/METHOD.md#parameters)). `apply` resamples an OCT-frame volume onto
an MRI-frame grid, or the reverse with `--inverse`.

| file | content |
|---|---|
| `T_oct2mri.txt` | the 4×4 affine in mm from the OCT file's world frame to the MRI file's |
| `oct2mri.lta`, `oct2mri_itk.txt` | the same transform for FreeSurfer and ITK, for NIfTI files whose sform and qform hold the world octreg read ([Scope](docs/METHOD.md#scope)) |
| `oct_in_mri.nii.gz` | the OCT on the MRI grid |
| `mri_in_oct.nii.gz` | the MRI on the OCT base grid (0.15 mm) |
| `qc.png`, `qc_montage.png` | the OCT, the MRI, their checkerboard and the mask outlines, on one or four planes per axis |
| `result.json` | inputs, parameters, the transform, the scores of every step and the time per step |

In `qc.png` the OCT should lie on the MRI anatomy. Where both images show medium, the red outline of the MRI foreground
should follow the edge of the specimen.

## Results

### I58 brainstem block

octreg was developed on this pair. It has no reference registration, so its results are shown and not scored.

| MRI | image box centres aligned (the start) | octreg | NiftyReg reg_aladin |
|---|---|---|---|
| <img src="docs/figures/affine/mri_axial.png" width="175" alt="MRI"> | <img src="docs/figures/affine/start_axial.png" width="175" alt="image box centres aligned"> | <img src="docs/figures/affine/octreg_axial.png" width="175" alt="octreg"> | <img src="docs/figures/affine/reg_aladin_axial.png" width="175" alt="NiftyReg reg_aladin"> |
| **greedy** | **elastix** | **mri_robust_register** | **ANTs** |
| <img src="docs/figures/affine/greedy_axial.png" width="175" alt="greedy"> | <img src="docs/figures/affine/elastix_axial.png" width="175" alt="elastix"> | <img src="docs/figures/affine/mri_robust_register_axial.png" width="175" alt="mri_robust_register"> | <img src="docs/figures/affine/ants_axial.png" width="175" alt="ANTs"> |
| **mri_coreg** | **FLIRT** | **SynthMorph** | |
| <img src="docs/figures/affine/mri_coreg_axial.png" width="175" alt="mri_coreg"> | <img src="docs/figures/affine/flirt_axial.png" width="175" alt="FLIRT"> | <img src="docs/figures/affine/synthmorph_axial.png" width="175" alt="SynthMorph"> | |

The MRI, the OCT at the start and the OCT through octreg and eight standard tools at their documented settings, with the
MRI foreground boundary in red. All panels show the axial plane of the top figure, and
[BASELINES.md](bench/baselines/BASELINES.md) shows all three planes.

### Test on the data of Costantini et al. (2023)

Costantini et al. registered 7 T MRI to OCT of a block holding Broca's area
([Science Advances 9:eadg3844, 2023](https://doi.org/10.1126/sciadv.adg3844)), with the data of sample I46 in
[DANDI:000026](https://dandiarchive.org/dandiset/000026/draft). Their registration R, fitted in part to the vessels, is
not ground truth. L, an affine fitted to the vessels alone, lies 0.16 mm from R on average and 0.31 mm at the 95th
percentile. Distances from R below about 0.3 mm are therefore not interpreted. Parts of octreg were set with runs on these
data, so the test is not held out.

The MRI is cropped around the block as R places it, ten times per condition with a random shift. The distance from R is the
mean displacement over the test's specimen mask, a mask of the OCT tissue made by a threshold and morphology. The vessel
distance is the median distance from the MRI vessel labels that the transform places in the OCT tissue to the nearest OCT
vessel. Entries other than R and L are medians over the ten crops.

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

On one crop, octreg also starts from the OCT turned by 90° and 180° about each array axis and by 10 random rotations. From
every start it ends 0.35 to 0.37 mm from R.

| OCT | OCT with the lines through R and through octreg | MRI through R | MRI through octreg |
|---|---|---|---|
| <img src="docs/figures/i46/enface/flip1_C3_k8_p300_oct.png" width="190" alt="OCT, plane 300"> | <img src="docs/figures/i46/enface/flip1_C3_k8_p300_oct_lines.png" width="190" alt="OCT with the lines through R and through octreg"> | <img src="docs/figures/i46/enface/flip1_C3_k8_p300_mri_reference.png" width="190" alt="MRI through R"> | <img src="docs/figures/i46/enface/flip1_C3_k8_p300_mri_octreg.png" width="190" alt="MRI through octreg"> |

En-face plane 300 of a 10° FLASH crop with a 3 mm margin, the crop at octreg's lower median distance from R. The red and
yellow lines are the white-matter boundary of the authors' labels through R and through octreg.

| method | header orientation | near R | near R, moving mask | at R | at R, moving mask |
|---|---|---|---|---|---|
| the start | 7.02 | 1.18 | 1.18 | 0.09 | 0.09 |
| octreg | 0.36 | | | | |
| octreg's refinement (§4) alone | | 0.36 | | 0.36 | |
| NiftyReg reg_aladin | 8.44 | 3.02 | 3.02 | 2.98 | 2.98 |
| greedy | 14.32 | 11.32 | 1.55 | 7.42 | 0.62 |
| elastix | 7.50 | 4.05 | no transform | 4.04 | no transform |
| ANTs | 9.28 | 0.84 | 0.82 | 0.52 | 0.35 |
| mri_robust_register | 13.31 | 11.09 | 11.60 | 10.40 | 10.47 |
| mri_coreg | 9.25 | 5.87 | 5.90 | 5.91 | 6.09 |
| FLIRT | 17.26 | 17.83 | 17.93 | 20.19 | 16.72 |
| SynthMorph | 16.49 | 9.80 | | 11.06 | |
| FLIRT, its search over ±180° | 18.60 | | | | |
| ANTs, antsAI start | 16.96 | | | | |
| greedy, its search | 23.95 | | | | |

Median distance from R (mm) of standard tools at their documented settings on the ten crops of 10° FLASH with a 3 mm margin.
The header orientation is that of the file headers, turned 122° from R, and each tool starts from it with its own
initialisation. Near R is R turned 10° and shifted 1 mm, and at R is R itself, each as the closest shear-free pose. The first
row is each start itself, for the header orientation with the image box centres aligned. The moving mask is the test's
specimen mask, which SynthMorph does not take and NiftyReg 2.1.2 ignores.

Started at R, four results differ by less than 0.3 mm in distance from R, so the vessel distance compares them. It is 0.155
mm for octreg's refinement alone, 0.193 mm for ANTs, and 0.170 and 0.183 mm for ANTs and greedy with the moving mask.
[tables.md](bench/results/I46/tables.md) gives every number and [bench/i46/README.md](bench/i46/README.md) the protocol.

### Ablations

Each variant of `bench/ablate.py` changes one thing in the method or its input. The table gives medians over the same ten
crops.

| variant | distance from R (mm) | vessel distance (mm) |
|---|---|---|
| octreg | 0.36 | 0.155 |
| no orientation search | 6.53 | 0.243 |
| no refinement (the first search pose) | 0.87 | 0.214 |
| only the first search pose refined | 0.36 | 0.155 |
| signed gradients instead of the tensor | 1.28 | 0.202 |
| the same, OCT intensities negated | 8.82 | 0.279 |
| no scale and shear prior | 0.47 | 0.148 |
| prior weight λ = 0.5 | 0.36 | 0.150 |
| prior weight λ = 8 | 0.37 | 0.161 |
| rigid refinement | 0.38 | 0.162 |
| trace-free tensor n nᵀ − \|n\|² I / 3 | 0.38 | 0.159 |
| F without the mean subtraction | 0.34 | 0.151 |
| search gradients over the whole specimen mask, not only 0.8 mm inside it | 0.36 | 0.155 |
| MRI divided by its Gaussian blur | 0.35 | 0.153 |
| specimen mask from the signal threshold alone | 0.35 | 0.154 |
| OCT voxel size 5 % too large | 0.42 | 0.163 |
| OCT voxel size 5 % too small | 0.48 | 0.173 |
| OCT mirrored along one axis | 7.25 | 0.236 |

With the search gradients over the whole specimen mask, two of the ten crops end 9.42 and 11.61 mm from R. The outline
term is not computed on any of the ten crops, whose MRI is all tissue. [bench/README.md](bench/README.md) shows every
variant on I58.

## Reproducing the results

[bench/README.md](bench/README.md) gives the commands for I58, whose data are not distributed, and
[bench/i46/README.md](bench/i46/README.md) those for the test. `bench/results/` holds the stored results. A second run with
the same GPU and PyTorch build gives byte-identical affines on I58 and on one test crop
([repeat.json](bench/results/repeat.json)).

## tilestack

When the imaging window reaches deeper than the cut step, neighbouring slabs of a serial-sectioning OCT block image some of
the same tissue. tilestack matches that tissue and places every slab and its mosaic tiles. It writes the registered volume
and an ITK displacement field per slab. The volume holds the slabs' scattering coefficient mu_s, resampled at their
registered positions with no other change.

```
pip install -e ".[tilestack]"
python -m tilestack BLOCK_JSON OUT_DIR [--layout LATTICE_JSON]
```

It needs a CUDA GPU and the `tilestack` extra (h5py for the MATLAB v7.3 slab files). [docs/TILESTACK.md](docs/TILESTACK.md)
gives the details.
