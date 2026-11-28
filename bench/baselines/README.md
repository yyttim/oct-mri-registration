# Baselines on the I58 brainstem pair, and the standard tools of the I46 test

The scripts here run standard registration tools on the I58 pair ([README](../../README.md#i58-brainstem-block)), the OCT of a
brainstem block and the MRI cropped around it. Each tool runs from each of its standard starts, from the header alignment of
the two volumes to its own global search where it has one. [BASELINES.md](BASELINES.md) shows the results, and
[INSTALL.md](INSTALL.md) gives the version and installation of each tool. `standard_tools.py` holds the tools and settings of
the I46 test ([bench/i46](../i46/README.md)).

## Inputs

The fixed image is the MRI crop as given (0.08 mm). The moving image is the 20 µm OCT box-averaged to 0.08 mm isotropic, the
voxel size of the MRI (`oct_0.08mm.nii.gz`). Both keep their NIfTI headers. In separate runs the tools that take a moving mask
get a field-of-view (FOV) mask of the OCT (voxels > 0). The antsAI rotation search of one ANTs run works on 0.15 mm copies,
`oct_0.15mm.nii.gz` and the MRI resampled by ANTs' ResampleImageBySpacing in that run. `prepare_inputs.py` writes the OCT at
0.08 and 0.15 mm, the FOV mask and a copy of the MRI crop into its `-o` folder. The runs read them from
`<project root>/baselines/inputs`, with `<project root>` as in [bench/README.md](../README.md#data-layout).

## Tools and settings

Each tool runs at the setting its documentation gives for two volumes of different contrast. FLIRT's main run has both headers
scaled x10, to 0.8 mm voxels, because its schedule resamples the images to fixed voxel sizes in mm. BASELINES.md shows the main
run of each tool, named in the last column. [affine.md](../results/I58/baselines/affine.md) lists every stored run with its
setting and start, and [i58/runs.py](i58/runs.py) holds the commands.

| tool | setting | starts | main run |
|---|---|---|---|
| NiftyReg reg_aladin | defaults: symmetric block matching, rigid then affine | image centres (default), header alignment (`-nac`), image centres + FOV mask (`-fmask`) | `niftyreg_center` |
| greedy | NMI, dof 6 then 12, `-n 100x50x10` | image centres (`-ia-image-centers`), header alignment (`-ia-identity`), image centres + `-search 1000 any 20`, image centres + FOV mask (`-mm`) | `greedy_centers` |
| elastix | model-zoo rigid then affine parameter files, AdvancedMattesMutualInformation | geometric centres (`GeometricalCenter`), centres of gravity (`CenterOfGravity`), centres of gravity + FOV mask (`-mMask`), header alignment | `elastix_center` |
| FreeSurfer mri_robust_register | `--cost NMI`, rigid then `--affine --ixform` | centres of mass (default), header alignment (`--noinit`), centres of mass + FOV mask (`--maskmov`) | `mri_robust_register_default_com` |
| ANTs antsRegistrationSyN.sh | `-t a`: rigid then affine, Mattes MI, the script's large-image schedule | centres of mass (default), header alignment (`Identity`), antsAI rotation search, centres of mass + FOV mask (`-x`) | `ants_com` |
| FreeSurfer mri_coreg | NMI, `--dof 6` then `--dof 12 --init-reg` | volume centres + brute-force search (default), header alignment (`--regheader`), the default start + FOV mask (`--mov-mask`) | `mri_coreg_default` |
| FSL FLIRT | normmi, dof 6 then 12, both headers scaled x10 | default rotation search, search over ±180°, header alignment (`-usesqform -nosearch`), default search + FOV weight (`-inweight`), default search on the unscaled headers | `flirt_search_x10` |
| FreeSurfer mri_synthmorph | `register -m affine`, a model of 1 mm whole-brain images | none, the network predicts the affine | `synthmorph_affine` |

## Scripts

| script | role |
|---|---|
| `prepare_inputs.py` | the inputs, from the two I58 files |
| `i58/runs.py` | the affine runs. `prepare` writes the script `run.sh` of every run into its directory `affine/<tool>/<variant>`, and `queue.sh`, which runs every run that has not yet recorded its wall time in `time.txt`. It also writes the further files the runs need (the elastix parameter files, an all-ones fixed mask for `ants/com_fov`, FLIRT's x10 copies and `elastix/resample_linear.sh`). `convert` converts each tool's transform with `convert_affines.py` and writes `T_oct2mri.txt`, `result.json` and `check.json` with `rundir.py`, skipping a run with a `check.json` unless `--force` is given |
| `convert_affines.py` | each tool's transform file as one 4×4 from the OCT world to the MRI world (NIfTI RAS mm) |
| `rundir.py` | `init` makes a run directory in octreg's layout from a 4×4, so that `octreg apply` works on it. `check` compares the OCT resampled by octreg through the 4×4 with the image the tool warped itself, and passes when their correlation and the Dice of their supports both exceed 0.95 |
| `evaluate_runs.py` | for each run with a passing check, the 20 µm OCT through its transform by octreg's resampler (the overlay of the figures) and a row of the summary JSON, `<project root>/baselines/summary_affine.json`. The row holds the transform with its scale per OCT axis, determinant and rotation from the header orientation, the check's correlation and support Dice, the wall time and the hardware. It also holds the shift of the OCT box centre from the start, the header orientation with the image box centres aligned. With `--octreg-run` it adds the rows of octreg and of the start, whose run directory `affine/reference/centres` it writes |
| `summarise.py` | `affine.md` from the summary JSON and from `notes.json`, which gives the tool, setting and start of each run, and a copy of the summary JSON beside it. From the ablation runs (`--ablation`, default `<project root>/bench_runs/I58/ablation`) it writes `ablation.json` and `ablation/no_outline.json` in `bench/results/I58`, and then `search.md` from `ablation.json` and the stored `result.json` there |
| `standard_tools.py` | the tools and settings of the I46 test: inputs and moving masks, run scripts and queue, the conversion of each transform and its check against the tool's own resampling (used by `bench/i46/baselines.py`) |
| `elastix_defaults/` | the model-zoo rigid and affine parameter files of elastix, used by `i58/runs.py` and `standard_tools.py` |

The summary JSON, `notes.json` and `affine.md` are stored in `bench/results/I58/baselines/`, and the panels of BASELINES.md in
`docs/figures/affine/` (`bench/figures.py`).

## Running

The commands need the tools and the two environment files of [INSTALL.md](INSTALL.md). They run from the repository root, in
Git Bash on Windows, after the octreg run of [bench/README.md](../README.md), with `OCT`, `MRI` and `RUNS` as set there.

```bash
B=${OCTREG_PROJECT_ROOT:-.}/baselines
python bench/baselines/prepare_inputs.py --oct $OCT --mri $MRI -o $B/inputs
python bench/baselines/i58/runs.py prepare
bash $B/affine/queue.sh
python bench/baselines/i58/runs.py convert
python bench/baselines/evaluate_runs.py $B/affine/*/* --octreg-run $RUNS/octreg --oct $OCT --mri $MRI
python bench/baselines/summarise.py
```

`queue.sh` runs one run at a time, the Linux tools in WSL on Windows and greedy with the Python that ran `runs.py prepare`.
`elastix/identity`, elastix from the header alignment, stops with an error and writes no transform. The affine step of
`mri_robust_register/noinit` maps the OCT outside the MRI crop. Neither run has a passing `check.json`, so `evaluate_runs.py`
skips both. The rigid step of `mri_robust_register/noinit` is the run `mri_robust_register/noinit_rigid_only`.
