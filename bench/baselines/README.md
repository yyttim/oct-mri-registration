# Baselines

The scripts here run standard registration tools on the I58 brainstem pair ([README](../../README.md#i58-brainstem-block))
from each of their standard starts. `standard_tools.py` holds the tools and settings of the I46 test
([bench/i46](../i46/README.md)). [BASELINES.md](BASELINES.md) shows the results. [INSTALL.md](INSTALL.md) lists each tool's
version and how it was installed.

## Inputs

The fixed image is the MRI crop as given, at 0.08 mm. The moving image, `oct_0.08mm.nii.gz`, is the 20 µm OCT box-averaged
to 0.08 mm. Both keep their NIfTI headers. In separate runs, tools that take a moving mask get a field-of-view (FOV) mask of
the OCT voxels > 0. `prepare_inputs.py` writes these files and a 0.15 mm OCT for the antsAI rotation search, whose run
resamples the MRI to 0.15 mm. The runs read them from `<project root>/baselines/inputs`
([bench/README.md](../README.md#data-layout)).

## Tools and settings

Each tool runs at a setting its documentation gives for two volumes of different contrast, FLIRT with normmi rather than its
default corratio. FLIRT's main run has both headers scaled x10, to 0.8 mm voxels, because its schedule resamples the images
to fixed voxel sizes in mm. BASELINES.md shows the main run of each tool. [affine.md](../results/I58/baselines/affine.md)
lists every stored run, and [i58/runs.py](i58/runs.py) holds the commands.

| tool | setting | starts | main run |
|---|---|---|---|
| NiftyReg reg_aladin | defaults: symmetric block matching, rigid then affine | image centres (default), header alignment (`-nac`), image centres + FOV mask (`-fmask`) | `niftyreg_center` |
| greedy | NMI, dof 6 then 12, `-n 100x50x10` | image centres (`-ia-image-centers`), header alignment (`-ia-identity`), image centres + `-search 1000 any 20`, image centres + FOV mask (`-mm`) | `greedy_centers` |
| elastix | model-zoo rigid then affine parameter files, AdvancedMattesMutualInformation | image centres (`GeometricalCenter`), centres of mass (`CenterOfGravity`), centres of mass + FOV mask (`-mMask`), header alignment | `elastix_center` |
| FreeSurfer mri_robust_register | `--cost NMI`, rigid then `--affine --ixform` | centres of mass (default), header alignment (`--noinit`), centres of mass + FOV mask (`--maskmov`) | `mri_robust_register_default_com` |
| ANTs antsRegistrationSyN.sh | `-t a`: rigid then affine, Mattes MI, the script's large-image schedule | centres of mass (default), header alignment (`Identity`), antsAI rotation search, centres of mass + FOV mask (`-x`) | `ants_com` |
| FreeSurfer mri_coreg | NMI, `--dof 6` then `--dof 12 --init-reg` | image centres + brute-force search (default), header alignment (`--regheader`), the default start + FOV mask (`--mov-mask`) | `mri_coreg_default` |
| FSL FLIRT | normmi, dof 6 then 12, both headers scaled x10 | default rotation search, search over ±180°, header alignment (`-usesqform -nosearch`), default search + FOV weight (`-inweight`), default search on the unscaled headers | `flirt_search_x10` |
| FreeSurfer mri_synthmorph | `register -m affine`, a model of 1 mm whole-brain images | none, the network predicts the affine | `synthmorph_affine` |

## Scripts

| script | role |
|---|---|
| `prepare_inputs.py` | the inputs, from the two I58 files |
| `i58/runs.py` | `prepare` writes each run's `run.sh`, the other files the runs read and `queue.sh`. `convert` converts and checks each transform |
| `convert_affines.py` | each tool's transform file as one 4×4 from the OCT world to the MRI world (NIfTI RAS mm) |
| `rundir.py` | `init` makes an octreg run directory from a 4×4. `check` compares octreg's resampling through it with the tool's own |
| `evaluate_runs.py` | each run's `oct_in_mri.nii.gz` by octreg's resampler and its row of `summary_affine.json`, for runs with a passing check |
| `summarise.py` | `affine.md` from `summary_affine.json` and `notes.json`, a copy of `summary_affine.json` beside it, and `result.json` and `ablation.json` of `bench/results/I58` |
| `standard_tools.py` | the tools and settings of the I46 test with their scripts, conversion and check, for `bench/i46/baselines.py` |
| `elastix_defaults/` | the model-zoo rigid and affine parameter files of elastix, used by `i58/runs.py` and `standard_tools.py` |

`summary_affine.json`, `notes.json` and `affine.md` are stored in `bench/results/I58/baselines/`, and the panels of
BASELINES.md in `docs/figures/affine/`.

## Running

The commands need the tools and the two environment files of [INSTALL.md](INSTALL.md). They run from the repository
root, after the first command block of [bench/README.md](../README.md#i58) and in the same shell.

```bash
B=${OCTREG_PROJECT_ROOT:-.}/baselines
python bench/baselines/prepare_inputs.py --oct $OCT --mri $MRI -o $B/inputs
python bench/baselines/i58/runs.py prepare
bash $B/affine/queue.sh
python bench/baselines/i58/runs.py convert
python bench/baselines/evaluate_runs.py $B/affine/*/* --octreg-run $RUNS/octreg --oct $OCT --mri $MRI
python bench/baselines/summarise.py
```

Each run has the folder `$B/affine/<tool>/<variant>`, named `<tool>_<variant>` in the tables. `queue.sh` starts the runs one
at a time. It runs greedy with the Python that ran `runs.py prepare`, so that Python needs `picsl_greedy`.
`elastix/identity`, elastix from the header alignment, stops with an error and writes no transform. The affine step of
`mri_robust_register/noinit` maps the OCT outside the MRI crop. Neither run has a passing `check.json`, so `evaluate_runs.py`
skips both. The rigid step of `mri_robust_register/noinit` is the run `mri_robust_register/noinit_rigid_only`.
