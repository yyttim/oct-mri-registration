# Test on DANDI:000026 sub-I46

This test compares octreg and eight standard registration tools with the registration of Costantini et al. (2023), "A
cellular resolution atlas of Broca's area" (Science Advances 9:eadg3844, [doi
10.1126/sciadv.adg3844](https://doi.org/10.1126/sciadv.adg3844)). They scanned one fixed human hemisphere with 7 T MRI at
0.15 mm and cut out a block holding Broca's area. They imaged the block with serial-sectioning OCT and registered the MRI to
the OCT with an affine transform. The data of sample I46 are public in
[DANDI:000026](https://dandiarchive.org/dandiset/000026/draft) ("Human brain cell census for BA 44/45", CC BY 4.0). The
authors' affine, from their code repository
[github.com/neuroscales/biccn-broca-I46](https://github.com/neuroscales/biccn-broca-I46), is the reference R. The test has one
block of one specimen, and its conditions vary the placement of the MRI crop and the MRI contrast. Parts of octreg were set
with runs on these data, so this is not a held-out test. The
[README](../../README.md#test-on-the-data-of-costantini-et-al-2023) presents the results, and
[bench/results/I46/tables.md](../results/I46/tables.md) gives every number.

## Data

| what | DANDI path | content |
|---|---|---|
| OCT | `sub-I46/ses-OCT/micr/sub-I46_ses-OCT_sample-BrocaAreaS01_OCT.ome.tiff` | 627 × 1271 × 1230 voxels (plane, y, x), uint8, 12 µm in the plane, 19 slabs of 33 planes, a block of about 14.8 mm along x, 15.3 mm along y and 9.5 mm deep |
| OCT vessels | `derivatives/sub-I46/ses-OCT/vessel/ves_seg.tif` | the dataset's vessel segmentation of OCT planes 0 to 560 |
| MRI | `derivatives/EPIC/sub-I46/ses-MRI/anat/sub-I46_ses-MRI_flip-{1,2,3}_VFA.nii.gz` | 7 T FLASH, flip angles 10°, 20° and 30°, 0.15 mm |
| T1 map | `derivatives/EPIC/sub-I46/ses-MRI/anat/sub-I46_T1map.nii.gz` | the T1 map of the three FLASH images (flip angles 10°, 20° and 30° in its JSON sidecar), used only to compare the grey/white contrast of the MRI images (Inputs) |
| labels | `derivatives/Labels/sub-I46/ses-MRI/anat/sub-I46_ses-MRI_space-EPIC_label-{vessels,infrasupra}_dseg.nii.gz` | manual MRI labels: vessels (255), white matter (1), infragranular (2) and supragranular (3) cortex |

The authors' registration files come from their repository at commit `b36e398cc42db4ca89ecc121818255bd96fc67ad`. They are
`results/mri2oct/affine.lta`, `results/mri/recon2raw.lta` and the fields of their registration of the OCT to light-sheet
fluorescence microscopy (LSFM), `results/oct2lsfm/svf.08.nii.gz` to `svf.23.nii.gz`. `bash bench/i46/fetch.sh [DEST]`
downloads them and the DANDI files with their JSON sidecars, about 11 GB. The files go into `sub-I46/oct`, `sub-I46/mri`,
`sub-I46/labels` and `sub-I46/costantini_repo/results` of DEST, by default `$OCTREG_DANDI000026_DIR`, the folder the other
scripts read ([bench/README.md](../README.md#data-layout)). DANDI:000026 has no published version. The test uses the draft as
downloaded on 2026-10-15, and `fetch.sh` ends by checking the download against the SHA-256 sums of those files in
`checksums.txt`.

The test reads the OCT in its array frame, (x, y, z) = TIFF (x, y, plane), with spacing 0.012, 0.012 and 0.01515 mm. The
depth spacing is the 500 µm slab divided by its 33 planes. This frame is the OCT world of the test. The arrays of the MRI
files are voxel aligned. The 10° and 30° FLASH share one header. The 20° FLASH, the T1 map and the labels share another,
which differs from it by a 120° rotation of the voxel axes (a signed cyclic permutation). Every MRI file is therefore read
with the header of the 10° FLASH (flip-1), whose world is the MRI world of the test.

## Reference

R maps the OCT world of the test to its MRI world. The authors' OCT header, applied to the TIFF index, takes the OCT world of
the test to their OCT world. Their affine A (`results/mri2oct/affine.lta`) maps that to their MRI recon world, in the
convention of their nitorch code. `recon2raw` (`results/mri/recon2raw.lta`) maps the recon world to the world of the flip-1
header. The authors fitted A as one affine for the whole block (`scripts/registration/mri2oct_affine.sh` of their
repository). Its loss combines a local intensity correlation inside an OCT mask, a Dice of grey- and white-matter
segmentations and a distance between vessel segmentations.

The authors' OCT header is not published. `common.py` rebuilds it from the OCT→LSFM fields, one for each of 16 of the 19
slabs, whose lattices give the depth axis, the in-plane axes and the position of the block. The data fix the two choices this
leaves open (`reference_check.py`, [reference_check.json](../results/I46/reference_check.json)). The orientation (the sign of
the depth axis, and the order and signs of the in-plane axes) is the one under which the OCT intensity correlates best with
each FLASH image. With the 20° FLASH the correlation is 0.39, against at most 0.19 for any other orientation. The placement of
the fields along the depth (svf.08 on OCT planes 0 to 32) is the one under which the most OCT vessels lie within 0.15 mm of an
MRI vessel label. Under it 15.8 % of the OCT vessels lie that close, against at most 5.9 % for any other choice.

R is the authors' registration, not ground truth. An affine fitted to the OCT vessel segmentation and the MRI vessel labels
alone (`labelfit.py`) is called L here. Its distance from R (Metrics) is 0.155 mm on average and 0.31 mm at the 95th
percentile. Distances from R below about 0.3 mm are therefore not interpreted.

## Inputs

- **OCT.** The OME-TIFF as released, in the OCT world above. The dataset's metadata give 12 µm on every axis. Through R one
  voxel of this frame spans 12.46, 11.82 and 14.48 µm of the MRI along x, y and z (`labels.reference.spacing_um` in
  [reference_check.json](../results/I46/reference_check.json)). Most of the agarose around the block is zero in the 8-bit
  OCT. Of the 2 × 2 × 2 voxel blocks more than 0.3 mm outside the test's specimen mask below, 32 % are not zero
  ([context.json](../results/I46/context.json)). Every method gets this OCT, except in the `--near-zeroed` control, which
  zeroes it outside that mask.
- **Specimen mask of the test.** [`octmask_24um.nii.gz`](octmask_24um.nii.gz) in this folder, one voxel per 2 × 2 × 2 OCT
  voxels, with its header in the OCT world. `python bench/i46/prepare.py --mask` makes it from the OCT alone. It thresholds
  the 2 × 2 × 2 means, smoothed by a 3 × 3 × 3 box filter, at an intensity of 40 and keeps the largest component after
  morphology and hole filling. It leaves out the first six and the last nine OCT planes (91 and 136 µm). Sampled at every
  eighth OCT voxel (96 × 96 × 121 µm), it gives the 843,465 tissue points of the metrics (context.json). The runs below that
  name it get it as a mask.
- **MRI.** The three FLASH images. The 10° FLASH, which has the strongest grey/white contrast measured with the authors' layer
  labels (context.json), is the primary image.
- **Crops.** octreg expects the MRI cropped around the block. Each crop is an axis-aligned box on the MRI voxel grid around
  the 0.5 and 99.5 percentiles of the tissue points placed by R, with a margin m on every face. A random shift of up to s mm
  per axis (numpy `default_rng(4600 + k)` for crop k) moves the box, so the block is not centred. The main condition C3
  (m = 3 mm, s = 2 mm) uses all three FLASH images, and C6 (m = 6 mm, s = 5 mm) and C12 (m = 12 mm, s = 10 mm) the 10°
  FLASH. Each condition has ten crops on each of its images, k = 0 to 9, and the shift of crop k has the same direction in
  all three conditions. A crop is named by its image (flip1, flip2 and flip3 for the 10°, 20° and 30° FLASH), condition and
  k, for example flip1_C3_k0.

## Runs

**octreg.** octreg 3.2.0 runs at its default parameters, `octreg register OCT CROP -o RUN`, on every crop with its own masks,
the specimen mask and MRI foreground of [§1 of METHOD.md](../../docs/METHOD.md#1-masks) (50 runs). On the C3 crops of the
10° FLASH it also runs with the test's specimen mask as `--oct-mask` (10 runs).

**Standard tools.** Eight tools run at the setting their documentation gives, without a mask. The moving image is the OCT
box-averaged to 0.15 mm, the fixed image the crop. Every tool runs on the C3 crops k = 0 to 9 of the 10° FLASH and on the C3
k = 0 crops of the 20° and 30° FLASH, 96 runs. FLIRT gets both headers scaled x10, because its schedule resamples the images
to fixed voxel sizes in mm. antsRegistrationSyN.sh runs without a fixed random seed, so its metric sampling can differ between
runs, while antsAI and greedy run with one. Each transform is converted to OCT world → MRI world and checked against the
tool's own resampling of the OCT (the [convention check](../results/I46/tables.md#convention-check) of tables.md). A run that
ends without a readable transform is a tool error. [standard_tools.py](../baselines/standard_tools.py) holds the commands and
[INSTALL.md](../baselines/INSTALL.md) the versions.

| tool | setting (start) | own search | moving mask | start from the header |
|---|---|---|---|---|
| NiftyReg reg_aladin | defaults (image centres) | | `-fmask`, which NiftyReg 2.1.2 ignores | `-nac` |
| greedy | NMI, rigid then affine (`-ia-image-centers`) | `-search 1000 any 20` | `-mm` | `-ia-identity` |
| elastix | model-zoo rigid and affine files, Mattes MI (geometric centre) | | `-mMask` | `AutomaticTransformInitialization` false |
| ANTs | `antsRegistrationSyN.sh -t a`, Mattes MI (centre of mass) | antsAI start | `-x NULL,mask` | `-i Identity` |
| FreeSurfer mri_robust_register | `--cost NMI`, rigid then `--affine` (default start) | | `--maskmov` | `--noinit` |
| FreeSurfer mri_coreg | `--dof 6` then 12 (brute-force start) | | `--mov-mask` | `--regheader` |
| FSL FLIRT | normmi, dof 6 then 12, headers x10 (default search) | `-searchrx -180 180 -searchry -180 180 -searchrz -180 180` | `-inweight` | `-usesqform` |
| SynthMorph | `-m affine` | | no mask option | the same command |

**Further tool runs.** They run on the C3 crops of the 10° FLASH, each tool with its options in the last three columns of the
table above. The start near R of crop k is R turned by 10° about a random axis through the centre of the OCT tissue and
shifted by 1 mm in a random direction. The axis and the direction come from numpy `default_rng(4700 + k)`. ANTs, elastix and
greedy read the qform of the moving image, which cannot hold the shear of R. The moving image therefore carries as its header
the shear-free pose, a rotation and a scale per axis, closest to that start over the tissue points. The start at R is the
shear-free pose closest to R.

| option of `baselines.py` | runs |
|---|---|
| `--search` | the three tools that have a global rotation search, with that search on |
| `--mask` | the seven tools with a moving-mask option, with the test's specimen mask as that mask |
| `--near` | every tool from the start near R |
| `--near-mask` | the seven tools from the start near R with the moving mask, written with the header of the start |
| `--near-zeroed` | every tool from the start near R, on the moving OCT zeroed outside the test's specimen mask |
| `--atR` | every tool from the start at R |
| `--atR-mask` | the seven tools from the start at R with the moving mask |

The last four rows are controls. octreg's refinement alone ([§4 of METHOD.md](../../docs/METHOD.md#4-affine-refinement)) runs
with its own masks from the start near R and from the start at R of each crop. `baselines.py octreg --near` and `--atR` run it
through `bench/ablate.py --only no_search --start`, and its rows are `octreg_near` and `octreg_atR`.

**Start test and ablation** (`analyses.py`). The start test runs octreg on flip1_C3_k0 from the OCT turned about the centre of
its image box. The turns are 90° and 180° about each array axis and 10 rotations drawn uniformly on SO(3) (scipy
`Rotation.random`, seed 4646). The variants of `bench/ablate.py` ([README](../../README.md#ablations) lists them), each with
one change to the method or its input, run on the C3 crops of the 10° FLASH. Both use octreg's own masks. The MRI foreground
covers these crops, so the outline term is not computed there ([§2 of METHOD.md](../../docs/METHOD.md#2-similarity)), and the
two outline variants run on the I58 brainstem block only ([bench/README.md](../README.md)).

## Metrics

An estimate T and the reference R both map the OCT world to the MRI world.

- **Distance from R:** |T x − R x| over the tissue points x. It is the mean unless named otherwise. The results also give its
  median, p95 and maximum, the angle and axis of the rotation in the polar decomposition of T R⁻¹ and the mean distance from L.
- **Medians:** over the ten crops of a condition, shifted boxes around the same block. A run without a transform counts as
  beyond every other.
- **Vessel distance:** the median distance from the MRI vessel labels, placed in the OCT by T⁻¹, to the nearest OCT vessel of
  the dataset's segmentation. It counts the labels more than 0.15 mm inside the test's specimen mask and within the segmented
  OCT planes 0 to 560. octreg does not use the vessels. R was fitted in part to the MRI vessel labels, and L to the vessels
  alone. Where distances from R differ by less than about 0.3 mm, the vessel distance compares the results.

## Pictures

`figures.py` draws flip1_C3_k8, the crop at the lower median of octreg's ten distances on the C3 crops of the 10° FLASH. The
panels are en-face OCT planes, as Costantini et al. show their OCT. The planes are 102, 300 and 498 of the released OCT, each
the fourth plane of its slab, 14.76 × 15.25 mm at one screen pixel per two OCT voxels. The line is the white-matter boundary
of the authors' manual MRI labels, made a surface by mri_mc and mris_smooth -n 3 -nw. lta_convert writes each transform as an
LTA file, and freeview places the surface and resamples the MRI crop through it (nearest neighbour, its default). Outside the
OCT tissue the line continues through the MRI, and where the white matter reaches the edge of the crop it runs along that
edge. The grey windows are freeview's defaults for the OCT and the crop ([figures.json](../../docs/figures/i46/figures.json)).

| OCT plane | OCT | OCT with the lines through R and through octreg | MRI through R | MRI through octreg |
|---|---|---|---|---|
| 102 | <img src="../../docs/figures/i46/enface/flip1_C3_k8_p102_oct.png" width="175" alt="OCT, plane 102"> | <img src="../../docs/figures/i46/enface/flip1_C3_k8_p102_oct_lines.png" width="175" alt="OCT with the lines through R and through octreg, plane 102"> | <img src="../../docs/figures/i46/enface/flip1_C3_k8_p102_mri_reference.png" width="175" alt="MRI through R, plane 102"> | <img src="../../docs/figures/i46/enface/flip1_C3_k8_p102_mri_octreg.png" width="175" alt="MRI through octreg, plane 102"> |
| 300 | <img src="../../docs/figures/i46/enface/flip1_C3_k8_p300_oct.png" width="175" alt="OCT, plane 300"> | <img src="../../docs/figures/i46/enface/flip1_C3_k8_p300_oct_lines.png" width="175" alt="OCT with the lines through R and through octreg, plane 300"> | <img src="../../docs/figures/i46/enface/flip1_C3_k8_p300_mri_reference.png" width="175" alt="MRI through R, plane 300"> | <img src="../../docs/figures/i46/enface/flip1_C3_k8_p300_mri_octreg.png" width="175" alt="MRI through octreg, plane 300"> |
| 498 | <img src="../../docs/figures/i46/enface/flip1_C3_k8_p498_oct.png" width="175" alt="OCT, plane 498"> | <img src="../../docs/figures/i46/enface/flip1_C3_k8_p498_oct_lines.png" width="175" alt="OCT with the lines through R and through octreg, plane 498"> | <img src="../../docs/figures/i46/enface/flip1_C3_k8_p498_mri_reference.png" width="175" alt="MRI through R, plane 498"> | <img src="../../docs/figures/i46/enface/flip1_C3_k8_p498_mri_octreg.png" width="175" alt="MRI through octreg, plane 498"> |

The line through R is red and the line through octreg yellow. The white matter is dark in the MRI panels.

| R | octreg | NiftyReg reg_aladin | greedy | ANTs |
|---|---|---|---|---|
| <img src="../../docs/figures/i46/enface/flip1_C3_k8_p300_oct_line_reference.png" width="110" alt="OCT plane 300 with the line through R"> | <img src="../../docs/figures/i46/enface/flip1_C3_k8_p300_oct_line_octreg.png" width="110" alt="OCT plane 300 with the line through octreg"> | <img src="../../docs/figures/i46/enface/flip1_C3_k8_p300_oct_line_reg_aladin.png" width="110" alt="OCT plane 300 with the line through NiftyReg reg_aladin"> | <img src="../../docs/figures/i46/enface/flip1_C3_k8_p300_oct_line_greedy.png" width="110" alt="OCT plane 300 with the line through greedy"> | <img src="../../docs/figures/i46/enface/flip1_C3_k8_p300_oct_line_ants.png" width="110" alt="OCT plane 300 with the line through ANTs"> |
| **mri_robust_register** | **mri_coreg** | **FLIRT** | **SynthMorph** | **elastix** |
| <img src="../../docs/figures/i46/enface/flip1_C3_k8_p300_oct_line_mri_robust_register.png" width="110" alt="OCT plane 300 with the line through mri_robust_register"> | <img src="../../docs/figures/i46/enface/flip1_C3_k8_p300_oct_line_mri_coreg.png" width="110" alt="OCT plane 300 with the line through mri_coreg"> | <img src="../../docs/figures/i46/enface/flip1_C3_k8_p300_oct_line_flirt.png" width="110" alt="OCT plane 300 with the line through FLIRT"> | <img src="../../docs/figures/i46/enface/flip1_C3_k8_p300_oct_line_synthmorph.png" width="110" alt="OCT plane 300 with the line through SynthMorph"> | <img src="../../docs/figures/i46/enface/flip1_C3_k8_p300_oct_line_elastix.png" width="110" alt="OCT plane 300 with the line through elastix"> |
| **FLIRT, its search over ±180°** | **ANTs, antsAI start** | **greedy, its search** |  |  |
| <img src="../../docs/figures/i46/enface/flip1_C3_k8_p300_oct_line_flirt_search.png" width="110" alt="OCT plane 300 with the line through FLIRT, its search over ±180°"> | <img src="../../docs/figures/i46/enface/flip1_C3_k8_p300_oct_line_ants_antsai.png" width="110" alt="OCT plane 300 with the line through ANTs, antsAI start"> | <img src="../../docs/figures/i46/enface/flip1_C3_k8_p300_oct_line_greedy_search.png" width="110" alt="OCT plane 300 with the line through greedy, its search"> |  |  |

OCT plane 300 with the line placed in red through each transform, the standard tools at their documented setting and with
their own search. For greedy, FLIRT, SynthMorph and the three searches the boundary does not cross this plane inside the OCT
field of view, so their panels show no line.

## Running

From the repository root, with the tools and FreeSurfer installed as in [bench/baselines/INSTALL.md](../baselines/INSTALL.md):

```
export OCTREG_DANDI000026_DIR=/path/to/dandi-000026          # bench/paths.py gives the other roots
bash bench/i46/fetch.sh                                       # needs the DANDI client (pip install dandi), curl and sha256sum
python bench/i46/prepare.py                                   # inputs and crops -> crops.json, context.json
python bench/i46/prepare.py --mask                            # the test's specimen mask octmask_24um.nii.gz, as committed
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

`python bench/i46/run.py collect --runs DIR -o FILE` scores a folder of the 60 runs without running anything. It stops if a
run is missing, incomplete or made by octreg code other than the checked-out one. On Windows the commands run in Git Bash, and
the scripts start the Linux tools in WSL. Elsewhere they run in the same shell. The runs hold image data and go to
`<project root>/bench_runs/I46` ([bench/README.md](../README.md)), which is not part of the repository.

## Stored results

| file in `bench/results/I46` | content |
|---|---|
| `octreg.json` | one entry per octreg run: the octreg version and code id (a hash of its code), the affine, the distances from R and from L, also by thirds of the depth, the split of T R⁻¹ into its rotation, its stretch and the shift of the tissue centroid, the parts of the displacement along the depth and in the plane, the vessel distance, the search pose that won the refinement with its rank, scores F and O and distance from R, the final loss of [§4 of METHOD.md](../../docs/METHOD.md#4-affine-refinement) (key `L`), the rank, scores and final loss of every refined pose (`candidates`), the medium share of each image of [§2 of METHOD.md](../../docs/METHOD.md#2-similarity) (`outside_fraction`) and the time |
| `baselines.json`, `baselines_search.json` | one entry per standard-tool run at the documented setting and with the tool's own search: the affine, the distances and the split as in `octreg.json`, the vessel distance, the convention check and the time, or the tool error |
| `baselines_mask.json`, `baselines_near.json` | the same for the runs with the moving mask, and for the runs from the start near R with that start (`H`) and its distance from R (`start_pose`). `baselines_near.json` also holds octreg's refinement from that start (`octreg_near`) |
| `baselines_near_mask.json`, `baselines_near_zeroed.json`, `baselines_atR.json`, `baselines_atR_mask.json` | the four controls. `baselines_atR.json` also holds octreg's refinement from the start at R (`octreg_atR`) |
| `starts.json`, `ablation.json` | the start test, with the start and the search pose of each run scored against R, and the ablation, each entry with its affine |
| `reference_check.json` | the checks of `reference_check.py`: `lattice` (the steps of the slab lattice), `frame` (the 96 rebuilt OCT headers, 16 orientations at 6 placements, with their scores), `labels` (the label-only fits `S9`, a rotation with a scale per OCT axis and a shift, and `A12`, the 12-parameter affine that is L, each also fitted to random halves of the MRI labels and of the OCT vessels, with the MRI µm per OCT voxel of R and of each fit), `search` (a global search over the rotations for the label-only fit, without R) and `vessels` (the vessel distance of R, of L and of R moved by small shifts, rotations and depth scales) |
| `crops.json` | the box, shift and centre offset of every crop |
| `context.json` | the number of tissue points, the grey/white contrast of each MRI image, the 4×4 of R and of L, the determinant, singular values and vessel distance of R, and the non-zero share of the OCT more than 0.3 mm outside the test's specimen mask |
| `tables.md` | the tables of `summarise.py` |
