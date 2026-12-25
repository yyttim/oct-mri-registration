# Test on DANDI:000026 sub-I46

This test compares octreg and eight standard tools with the registration of Costantini et al. (2023, [doi
10.1126/sciadv.adg3844](https://doi.org/10.1126/sciadv.adg3844)) between 7 T MRI and serial-sectioning OCT. The reference R
is their registration, from [github.com/neuroscales/biccn-broca-I46](https://github.com/neuroscales/biccn-broca-I46). Sample
I46, one block of one specimen, is in [DANDI:000026](https://dandiarchive.org/dandiset/000026/draft) (CC BY 4.0). The
conditions vary the MRI crop and contrast. Parts of octreg were tuned on these data, so the test is not held out. The
[README](../../README.md#test-on-the-data-of-costantini-et-al-2023) shows the results, and
[tables.md](../results/I46/tables.md) has the full tables.

## Data

| what | DANDI path | content |
|---|---|---|
| OCT | `sub-I46/ses-OCT/micr/sub-I46_ses-OCT_sample-BrocaAreaS01_OCT.ome.tiff` | 627 × 1271 × 1230 voxels (plane, y, x), uint8, 12 µm in the plane, 19 slabs of 33 planes |
| OCT vessels | `derivatives/sub-I46/ses-OCT/vessel/ves_seg.tif` | vessel segmentation of OCT planes 0 to 560 |
| MRI | `derivatives/EPIC/sub-I46/ses-MRI/anat/sub-I46_ses-MRI_flip-{1,2,3}_VFA.nii.gz` | 7 T FLASH, flip angles 10°, 20° and 30°, 0.15 mm |
| T1 map | `derivatives/EPIC/sub-I46/ses-MRI/anat/sub-I46_T1map.nii.gz` | T1 map of the three FLASH images, used only to compare grey/white contrast |
| labels | `derivatives/Labels/sub-I46/ses-MRI/anat/sub-I46_ses-MRI_space-EPIC_label-{vessels,infrasupra}_dseg.nii.gz` | manual MRI labels of vessels (255), white matter (1), infragranular (2) and supragranular (3) cortex |

The authors' files, from their repository at commit `b36e398cc42db4ca89ecc121818255bd96fc67ad`, are
`results/mri2oct/affine.lta`, `results/mri/recon2raw.lta` and the fields `results/oct2lsfm/svf.08.nii.gz` to `svf.23.nii.gz`
of their OCT to light-sheet fluorescence microscopy (LSFM) registration. `bash bench/i46/fetch.sh [DEST]` downloads them and
the DANDI files, about 11 GB, into `DEST/sub-I46/{oct,mri,labels,costantini_repo/results}`. DEST defaults to
`$OCTREG_DANDI000026_DIR` ([bench/README.md](../README.md#data-layout)). The test uses the DANDI:000026 draft as downloaded
on 2026-10-15, and `fetch.sh` checks the files against `checksums.txt`.

The test's OCT world is the TIFF array frame (x, y, plane) with spacing 0.012, 0.012 and 0.01515 mm. The last is the paper's
500 µm slab thickness divided by the 33 planes of a slab. The MRI arrays are voxel aligned but carry two headers that differ
by a 120° rotation of the voxel axes. All are read with the flip-1 header, whose world is the test's MRI world.

## Reference

R maps the test's OCT world to its MRI world through the TIFF index, the authors' OCT header, their affine A
(`results/mri2oct/affine.lta`) and `results/mri/recon2raw.lta`. They fitted A with local intensity correlation,
grey- and white-matter Dice and a distance between vessel segmentations (their `scripts/registration/mri2oct_affine.sh`).

`common.py` rebuilds the authors' OCT header from the OCT→LSFM fields of 16 of the 19 slabs
([reference_check.json](../results/I46/reference_check.json)). The fields leave two choices open, which the data fix. The
chosen axis orientation correlates the OCT best with each FLASH image. With the 20° FLASH it gives 0.39, and the best other
orientation gives 0.19. The chosen placement, svf.08 on OCT planes 0 to 32, puts 15.8 % of the OCT vessels within 0.15 mm of
an MRI vessel label. No other placement puts more than 5.9 % there.

R is the authors' registration, not ground truth. L, an affine that `labelfit.py` fits from the OCT vessel segmentation to
the MRI vessel labels alone, lies 0.155 mm from R on average. The fit starts at R, but a search over 20,000 rotations of
both handednesses that does not use R ends at the same L, and its next distinct candidate, 13.8 mm away, fits the labels
worse ([reference_check.json](../results/I46/reference_check.json), `search`).

## Inputs

Every run gets the OCT as released, in which most of the agarose is zero (`oct_noise` in
[context.json](../results/I46/context.json)). The exceptions are the `--near-zeroed` control and the ablation variants that
change the OCT. Through R one OCT voxel spans 12.46, 11.82 and 14.48 µm of the MRI along x, y and depth, where the OCT's JSON
sidecar gives 12 µm on every axis ([reference_check.json](../results/I46/reference_check.json)).

`python bench/i46/prepare.py --mask` makes the test's specimen mask [`octmask_24um.nii.gz`](octmask_24um.nii.gz) from the OCT
alone. It is the largest component of the smoothed OCT above 40, after morphology and hole filling. It leaves out the first
six OCT planes, which hold tissue but are cleared by the closing at the face of the array, and the last nine, which hold
almost no signal. Sampled at every eighth OCT voxel along each axis, it gives the 843,465 tissue points.

The 10° FLASH (flip1), with the strongest grey/white contrast under the authors' layer labels, is the primary image.

Each crop is a box of MRI voxels that spans the 0.5 to 99.5 percentiles of the tissue points placed by R, plus a margin m.
The box is then moved off centre by a random shift of up to s mm per axis, drawn from `default_rng(4600 + k)` for crop k. C3
(m = 3 mm, s = 2 mm) uses all three FLASH images. C6 (m = 6 mm, s = 5 mm) and C12 (m = 12 mm, s = 10 mm) use only the 10°
FLASH. Each condition has ten crops per image, k = 0 to 9, named as in flip1_C3_k0.

## Runs

octreg runs on all 50 crops at its default parameters with its own masks
([§1 of METHOD.md](../../docs/METHOD.md#1-masks)). On the flip1_C3 crops it also runs with the test's specimen mask as
`--oct-mask`.

Eight standard tools ([standard_tools.py](../baselines/standard_tools.py)) register the OCT, box-averaged to 0.15 mm, at
their documented setting and without a mask. They run on the flip1_C3 crops, flip2_C3_k0 and flip3_C3_k0, 96 runs. FLIRT runs
with normmi rather than its default corratio, and gets both headers scaled x10 because its schedule resamples to fixed voxel
sizes in mm. antsRegistrationSyN.sh runs without a fixed seed, while antsAI and greedy use one. Each converted transform is
checked against the tool's own resampling ([convention check](../results/I46/tables.md#convention-check)). A run without a
readable transform is a tool error.

| tool | setting (start) | own search | moving mask | header alignment (near R, at R) |
|---|---|---|---|---|
| NiftyReg reg_aladin | defaults (image centres) | | `-fmask`, which NiftyReg 2.1.2 ignores | `-nac` |
| greedy | NMI, rigid then affine (`-ia-image-centers`) | `-search 1000 any 20` | `-mm` | `-ia-identity` |
| elastix | model-zoo rigid and affine files, Mattes MI (geometric centre) | | `-mMask` | `AutomaticTransformInitialization` false |
| ANTs | `antsRegistrationSyN.sh -t a`, Mattes MI (centre of mass) | antsAI start | `-x NULL,mask` | `-i Identity` |
| FreeSurfer mri_robust_register | `--cost NMI`, rigid then `--affine` (default start) | | `--maskmov` | `--noinit` |
| FreeSurfer mri_coreg | `--dof 6` then 12 (brute-force start) | | `--mov-mask` | `--regheader` |
| FSL FLIRT | normmi, dof 6 then 12, headers x10 (default search) | `-searchrx -180 180 -searchry -180 180 -searchrz -180 180` | `-inweight` | `-usesqform` |
| SynthMorph | `-m affine` | | no mask option | the same command |

The further runs use the flip1_C3 crops. The start near R of crop k is R turned by 10° about a random axis through the tissue
centre and shifted by 1 mm in a random direction. The axis and the direction come from `default_rng(4700 + k)`. The start at
R is R itself. ANTs, elastix and greedy read the qform, which cannot hold a shear. Both starts are therefore written into the
moving image's header in their closest shear-free form.

| option of `baselines.py` | runs |
|---|---|
| `--search` | the three tools that have a global rotation search, with that search on |
| `--mask` | the seven tools with a moving-mask option, with the test's specimen mask as that mask |
| `--near` | every tool from the start near R |
| `--near-mask` | the seven tools from the start near R with the moving mask, written with the header of the start |
| `--near-zeroed` | every tool from the start near R, on the moving OCT zeroed outside the test's specimen mask |
| `--atR` | every tool from the start at R |
| `--atR-mask` | the seven tools from the start at R with the moving mask |

The last four rows are controls. octreg's refinement alone ([§4 of METHOD.md](../../docs/METHOD.md#4-affine-refinement)) also
runs from both starts of each crop with its own masks.

The start test runs octreg on flip1_C3_k0 from the OCT turned by 90° and 180° about each array axis and by 10 random
rotations (seed 4646). The ablation runs the variants of `bench/ablate.py` ([README](../../README.md#ablations)) on the
flip1_C3 crops, where the outline term is not computed ([§2 of METHOD.md](../../docs/METHOD.md#2-similarity)). Its outline
variants run on I58 only ([bench/README.md](../README.md#ablation-on-i58)).

## Metrics

The distance from R of a result T is the mean |Tx − Rx| over the tissue points x. The rotation from R is the angle of the
rotation in the polar decomposition of T R⁻¹. A result that mirrors the OCT is marked `mirrored` and has no rotation. The
median, p95 and maximum of |Tx − Rx| are also stored. Medians are taken over the ten crops of a condition. A run with no
transform counts as worse than every other run. `tier` in the JSON files is the band of the distance from R: ≤ 0.30 mm,
≤ 1 mm, beyond 1 mm, or a tool error.

Each result also stores a vessel distance. T⁻¹ places the MRI vessel labels in the OCT, and the vessel distance is the median
distance from them to the nearest OCT vessel. Only labels more than 0.15 mm inside the test's specimen mask and within OCT
planes 0 to 560 count. With fewer than 50 such labels it is null.

## Pictures

`figures.py` draws crop flip1_C3_k8. Of the ten flip1_C3 crops, it ranks fifth by the distance from R of octreg with its own
masks. The panels show en-face OCT planes 102, 300 and 498 at one screen pixel per two voxels. The line is the white-matter
boundary of the authors' labels, a surface made by mri_mc and mris_smooth. lta_convert writes each transform as an LTA file,
and freeview uses it to place the line and the MRI crop. Outside the OCT tissue the line continues through the MRI, and it
runs along the crop edge where the white matter reaches it. The grey windows are freeview's defaults
([figures.json](../../docs/figures/i46/figures.json)).

| OCT plane | OCT | OCT with both lines | MRI placed by R | MRI placed by octreg |
|---|---|---|---|---|
| 102 | <img src="../../docs/figures/i46/enface/flip1_C3_k8_p102_oct.png" width="175" alt="OCT, plane 102"> | <img src="../../docs/figures/i46/enface/flip1_C3_k8_p102_oct_lines.png" width="175" alt="OCT with both lines, plane 102"> | <img src="../../docs/figures/i46/enface/flip1_C3_k8_p102_mri_reference.png" width="175" alt="MRI placed by R, plane 102"> | <img src="../../docs/figures/i46/enface/flip1_C3_k8_p102_mri_octreg.png" width="175" alt="MRI placed by octreg, plane 102"> |
| 300 | <img src="../../docs/figures/i46/enface/flip1_C3_k8_p300_oct.png" width="175" alt="OCT, plane 300"> | <img src="../../docs/figures/i46/enface/flip1_C3_k8_p300_oct_lines.png" width="175" alt="OCT with both lines, plane 300"> | <img src="../../docs/figures/i46/enface/flip1_C3_k8_p300_mri_reference.png" width="175" alt="MRI placed by R, plane 300"> | <img src="../../docs/figures/i46/enface/flip1_C3_k8_p300_mri_octreg.png" width="175" alt="MRI placed by octreg, plane 300"> |
| 498 | <img src="../../docs/figures/i46/enface/flip1_C3_k8_p498_oct.png" width="175" alt="OCT, plane 498"> | <img src="../../docs/figures/i46/enface/flip1_C3_k8_p498_oct_lines.png" width="175" alt="OCT with both lines, plane 498"> | <img src="../../docs/figures/i46/enface/flip1_C3_k8_p498_mri_reference.png" width="175" alt="MRI placed by R, plane 498"> | <img src="../../docs/figures/i46/enface/flip1_C3_k8_p498_mri_octreg.png" width="175" alt="MRI placed by octreg, plane 498"> |

R's line is red and octreg's yellow. White matter is dark in the MRI panels.

| R | octreg | NiftyReg reg_aladin | greedy | ANTs |
|---|---|---|---|---|
| <img src="../../docs/figures/i46/enface/flip1_C3_k8_p300_oct_line_reference.png" width="110" alt="OCT plane 300 with the line placed by R"> | <img src="../../docs/figures/i46/enface/flip1_C3_k8_p300_oct_line_octreg.png" width="110" alt="OCT plane 300 with the line placed by octreg"> | <img src="../../docs/figures/i46/enface/flip1_C3_k8_p300_oct_line_reg_aladin.png" width="110" alt="OCT plane 300 with the line placed by NiftyReg reg_aladin"> | <img src="../../docs/figures/i46/enface/flip1_C3_k8_p300_oct_line_greedy.png" width="110" alt="OCT plane 300 with the line placed by greedy"> | <img src="../../docs/figures/i46/enface/flip1_C3_k8_p300_oct_line_ants.png" width="110" alt="OCT plane 300 with the line placed by ANTs"> |
| **mri_robust_register** | **mri_coreg** | **FLIRT** | **SynthMorph** | **elastix** |
| <img src="../../docs/figures/i46/enface/flip1_C3_k8_p300_oct_line_mri_robust_register.png" width="110" alt="OCT plane 300 with the line placed by mri_robust_register"> | <img src="../../docs/figures/i46/enface/flip1_C3_k8_p300_oct_line_mri_coreg.png" width="110" alt="OCT plane 300 with the line placed by mri_coreg"> | <img src="../../docs/figures/i46/enface/flip1_C3_k8_p300_oct_line_flirt.png" width="110" alt="OCT plane 300 with the line placed by FLIRT"> | <img src="../../docs/figures/i46/enface/flip1_C3_k8_p300_oct_line_synthmorph.png" width="110" alt="OCT plane 300 with the line placed by SynthMorph"> | <img src="../../docs/figures/i46/enface/flip1_C3_k8_p300_oct_line_elastix.png" width="110" alt="OCT plane 300 with the line placed by elastix"> |
| **FLIRT with its ±180° search** | **ANTs from the antsAI start** | **greedy with its search** |  |  |
| <img src="../../docs/figures/i46/enface/flip1_C3_k8_p300_oct_line_flirt_search.png" width="110" alt="OCT plane 300 with the line placed by FLIRT with its ±180° search"> | <img src="../../docs/figures/i46/enface/flip1_C3_k8_p300_oct_line_ants_antsai.png" width="110" alt="OCT plane 300 with the line placed by ANTs from the antsAI start"> | <img src="../../docs/figures/i46/enface/flip1_C3_k8_p300_oct_line_greedy_search.png" width="110" alt="OCT plane 300 with the line placed by greedy with its search"> |  |  |

Plane 300 with the boundary in red, placed by each transform. For greedy, FLIRT, SynthMorph and the three searches no
line shows, because the boundary they place misses this plane inside the OCT field of view.

## Running

The commands run from the repository root, with the tools of [bench/baselines/INSTALL.md](../baselines/INSTALL.md) installed.

```
export OCTREG_DANDI000026_DIR=/path/to/dandi-000026          # bench/paths.py gives the other roots
bash bench/i46/fetch.sh                                       # needs the DANDI client (pip install dandi), curl and sha256sum
python bench/i46/prepare.py --mask                            # the test's specimen mask octmask_24um.nii.gz, as committed
python bench/i46/prepare.py                                   # inputs and crops -> crops.json, context.json
python bench/i46/reference_check.py                           # the checks of the reference and L -> reference_check.json
python bench/i46/prepare.py --context                         # context.json again, with the 4x4 of L
python bench/i46/run.py                                       # 60 octreg runs, one at a time, scored -> octreg.json
python bench/i46/baselines.py prepare                         # and with --search, --mask, --near, --near-mask, --near-zeroed,
                                                              #   --atR or --atR-mask for the further runs
bash "${OCTREG_PROJECT_ROOT:-.}/bench_runs/I46/baselines/queue.sh"   # baselines_<kind>/queue.sh for those
python bench/i46/baselines.py octreg --near                   # octreg's refinement from the start near R (and with --atR)
python bench/i46/baselines.py collect                         # -> baselines.json (with a kind option: baselines_<kind>.json)
python bench/i46/analyses.py ablate                           # the ablation
python bench/i46/analyses.py starts                           # the start test
python bench/i46/analyses.py collect                          # -> ablation.json, starts.json
python bench/i46/summarise.py                                 # -> tables.md
python bench/i46/figures.py                                   # -> docs/figures/i46
RUNS=${OCTREG_PROJECT_ROOT:-.}/bench_runs/I46                 # octreg once more on the k = 0 crop, against the stored run
python bench/repeat.py $RUNS/inputs/oct.nii.gz $RUNS/inputs/crops/flip1_C3_k0.nii.gz --run $RUNS/runs/flip1_C3_k0 -o $RUNS/repeat/flip1_C3_k0
```

`python bench/i46/run.py collect --runs DIR -o FILE` scores a folder of the 60 runs and stops if one is missing, incomplete
or from other octreg code. On Windows the commands run in Git Bash, and the scripts start the Linux tools in WSL. The runs go
to `<project root>/bench_runs/I46` ([bench/README.md](../README.md#data-layout)).

## Stored results

| file in `bench/results/I46` | content |
|---|---|
| `octreg.json` | each run with its affine, distances from R and L, vessel distance, the scores of the search pose, the candidates and the §4 loss (key `L`) |
| `baselines.json`, `baselines_search.json` | the standard-tool runs and those with their own search, with the affine, distances, vessel distance and convention check |
| `baselines_mask.json`, `baselines_near.json` | the moving-mask runs, and the near-R runs with their start `H` and octreg's refinement (`octreg_near`) |
| `baselines_near_mask.json`, `baselines_near_zeroed.json`, `baselines_atR.json`, `baselines_atR_mask.json` | the four controls, `baselines_atR.json` with octreg's refinement from the start at R (`octreg_atR`) |
| `starts.json`, `ablation.json` | the start test, with the start and search pose of each run scored against R, and the ablation |
| `reference_check.json` | the stages of `reference_check.py`, with the 96 rebuilt OCT headers (`frame`) and the label-only fits (`labels`, L is `A12`) |
| `crops.json` | the box, shift and centre offset of every crop |
| `context.json` | tissue point count, grey/white contrast of each image, the 4×4 of R and of L, R's vessel distance, and the number of 2×2×2-voxel OCT blocks more than 0.3 mm outside the specimen mask with the share of them that holds a non-zero voxel (`oct_noise`) |
| `tables.md` | the tables of `summarise.py` |
