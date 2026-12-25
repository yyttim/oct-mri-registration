# bench

`bench/` holds the scripts that run and measure octreg, and their stored results. They are not part of the package. On the
I58 brainstem pair ([README](../README.md#i58-brainstem-block)) they run octreg, its ablation and standard registration
tools. The test on block I46 of Costantini et al. (2023) is in [i46/](i46/README.md).

## Data layout

The runs and data are in `bench_runs/`, `baselines/` and `data/` at the repository root, unless these environment variables
move them.

| variable | meaning | default |
|---|---|---|
| `OCTREG_PROJECT_ROOT` | parent of `bench_runs/` and `baselines/` | `<repository>` |
| `OCTREG_DATA_ROOT` | data root | `<repository>/data` |
| `OCTREG_I58_DIR` | folder of the I58 files | `<data root>/I58` |
| `OCTREG_DANDI000026_DIR` | downloads of `i46/fetch.sh` | `<data root>/dandi-000026` |

The I58 files are the OCT `I58_Brainstem_mus_Slice_full_20um_corr.nii.gz` and the MRI crop
`I58_brainstem_MRI_cropped_to_OCT.nii.gz`.

## I58

The commands run from the repository root. On Windows they run in Git Bash, where the scripts start the Linux tools in WSL.
The baseline steps need the tools and the two environment files of [baselines/INSTALL.md](baselines/INSTALL.md), and
`figures.py` needs FreeSurfer 8.2 and its licence.

```bash
I58=${OCTREG_I58_DIR:-${OCTREG_DATA_ROOT:-data}/I58}
OCT=$I58/I58_Brainstem_mus_Slice_full_20um_corr.nii.gz
MRI=$I58/I58_brainstem_MRI_cropped_to_OCT.nii.gz
RUNS=${OCTREG_PROJECT_ROOT:-.}/bench_runs/I58
B=${OCTREG_PROJECT_ROOT:-.}/baselines
python -m octreg register $OCT $MRI -o $RUNS/octreg
python bench/ablate.py $OCT $MRI -o $RUNS/ablation
python bench/ablate.py $OCT $MRI -o $RUNS/ablation/turned --only base,no_search --turn 0,0,90
python bench/ablate.py $OCT $MRI -o $RUNS/ablation/fine --only base,no_outline --params '{"search_mm": 0.4, "search_sigma_mm": 0.8}'
python bench/repeat.py $OCT $MRI --run $RUNS/octreg -o $RUNS/repeat
python bench/baselines/prepare_inputs.py --oct $OCT --mri $MRI -o $B/inputs
python bench/baselines/i58/runs.py prepare
bash $B/affine/queue.sh
python bench/baselines/i58/runs.py convert
python bench/baselines/evaluate_runs.py $B/affine/*/* --octreg-run $RUNS/octreg --oct $OCT --mri $MRI
python bench/baselines/summarise.py
python bench/figures.py --octreg-run $RUNS/octreg --ablation $RUNS/ablation
```

`ablate.py` runs the method with one change per variant (two for `signed_neg`), listed by `--help`. `--only` picks the
variants to run, and `base` is the method itself. With `--turn 0,0,90` the runs start from the OCT turned by 90° about its
sectioning axis, the z axis of the I58 OCT world. The `fine` runs search on a 0.4 mm grid with gradient scale σ 0.8 mm
(defaults 0.6 and 1.2 mm, [§3](../docs/METHOD.md#3-orientation-search)). `repeat.py` runs octreg again and compares the
affine byte for byte with that of the octreg run above.

The steps from `prepare_inputs.py` to `summarise.py` are the [baseline comparison](baselines/README.md). `summarise.py`
also reads the octreg and ablation runs and writes `result.json` and `ablation.json` in `results/I58`. `figures.py` draws
the I58 panels in `docs/figures`, on Windows with FreeSurfer in WSL. Every OCT panel takes freeview's default grey window
of `oct_0.08mm.nii.gz`, the moving image of the baseline comparison.

## Ablation on I58

| | | | |
|---|---|---|---|
| **no outline term** | **poses proposed by (F + O) / 2 only** | **no orientation search** | **no refinement** |
| <img src="../docs/figures/ablation/no_outline.png" width="175" alt="no outline term"> | <img src="../docs/figures/ablation/outline_decides.png" width="175" alt="poses proposed by (F + O) / 2 only"> | <img src="../docs/figures/ablation/no_search.png" width="175" alt="no orientation search"> | <img src="../docs/figures/ablation/no_refine.png" width="175" alt="no refinement"> |
| **only the first search pose refined** | **no scale and shear prior** | **signed gradients** | **signed gradients, OCT negated** |
| <img src="../docs/figures/ablation/first_choice.png" width="175" alt="only the first search pose refined"> | <img src="../docs/figures/ablation/no_prior.png" width="175" alt="no scale and shear prior"> | <img src="../docs/figures/ablation/signed.png" width="175" alt="signed gradients"> | <img src="../docs/figures/ablation/signed_neg.png" width="175" alt="signed gradients, OCT negated"> |
| **the trace-free tensor** | **search gradients over the whole specimen mask** | **turned 90°, the start** | **turned 90°, no orientation search** |
| <img src="../docs/figures/ablation/tracefree.png" width="175" alt="the trace-free tensor"> | <img src="../docs/figures/ablation/search_whole_mask.png" width="175" alt="search gradients over the whole specimen mask"> | <img src="../docs/figures/ablation/turned_start.png" width="175" alt="turned 90°, the start"> | <img src="../docs/figures/ablation/turned_no_search.png" width="175" alt="turned 90°, no orientation search"> |
| **turned 90°, octreg** | **scale and shear prior, λ = 0.5** | **scale and shear prior, λ = 8** | **rigid refinement** |
| <img src="../docs/figures/ablation/turned_octreg.png" width="175" alt="turned 90°, octreg"> | <img src="../docs/figures/ablation/prior_0.5.png" width="175" alt="scale and shear prior, λ = 0.5"> | <img src="../docs/figures/ablation/prior_8.png" width="175" alt="scale and shear prior, λ = 8"> | <img src="../docs/figures/ablation/rigid.png" width="175" alt="rigid refinement"> |
| **F without mean subtraction** | **MRI divided by its Gaussian blur, σ 5 mm** | **OCT specimen mask from the signal threshold alone** | **OCT voxel size 5 % too large** |
| <img src="../docs/figures/ablation/uncentred.png" width="175" alt="F without mean subtraction"> | <img src="../docs/figures/ablation/flatfield.png" width="175" alt="MRI divided by its Gaussian blur, σ 5 mm"> | <img src="../docs/figures/ablation/signal_only.png" width="175" alt="OCT specimen mask from the signal threshold alone"> | <img src="../docs/figures/ablation/spacing_p5.png" width="175" alt="OCT voxel size 5 % too large"> |
| **OCT voxel size 5 % too small** | **OCT array mirrored** | **search on a 0.4 mm grid with σ 0.8 mm, no outline term** | |
| <img src="../docs/figures/ablation/spacing_m5.png" width="175" alt="OCT voxel size 5 % too small"> | <img src="../docs/figures/ablation/mirrored.png" width="175" alt="OCT array mirrored"> | <img src="../docs/figures/ablation/fine_no_outline.png" width="175" alt="search on a 0.4 mm grid with σ 0.8 mm, no outline term"> | |

Each panel shows the OCT through one variant's affine, or at the turned start, on the sagittal plane of the top figure in the
[README](../README.md). The boundary of octreg's MRI foreground ([§1](../docs/METHOD.md#1-masks)) is in red.
It also encloses MRI tissue beyond the cut ends of the block. `python bench/ablate.py --help` gives each change in the terms
of [docs/METHOD.md](../docs/METHOD.md).

Without the outline term, also with the finer search, the OCT ends at the edge of the crop and leaves most of the area
inside the line empty. The same happens with signed gradients, with or without the negated OCT, with the OCT array
mirrored, and with the specimen mask from the signal threshold alone, with which the outline term is not computed
(`outline_used` in [ablation.json](results/I58/ablation.json)). Without refinement the specimen reaches past the line on
the right and at the bottom. From the turned start the refinement alone stays turned, and octreg's result looks as it
does without the turn. Without the scale and shear prior the specimen is smaller and leaves a gap inside the line on the
left and right. With the rigid refinement it is larger and reaches past the line on both sides. The panels of the other
variants look like octreg's result in the README.

## Files

| file in `bench/` | content |
|---|---|
| `paths.py` | the folders above and the I58 files |
| `code_id.py` | the `code_id` of octreg's code, and the code that made a run |
| `ablate.py` | the ablation on any pair |
| `repeat.py` | octreg again against a stored run, into `results/repeat.json` |
| `figures.py` | the I58 panels in `docs/figures/` |
| `baselines/` | standard registration tools ([README](baselines/README.md), [BASELINES.md](baselines/BASELINES.md)) |
| `i46/` | the I46 test ([README](i46/README.md)) |
| `results/I58/result.json` | the I58 run, input paths cut to file names |
| `results/I58/ablation.json` | pose and search candidates of every ablation run |
| `results/I58/baselines/` | the runs of the baseline comparison and their transforms |
| `results/I46/` | the I46 scores and `tables.md` |

`code` in the stored JSON files is the `code_id` of `code_id.py`, a hash of octreg's code without comments and
docstrings. `ablate.py` and `i46/run.py` write it into each of their runs as `code.txt`. In `repeat.json`, `stored_code` is
the stored run's `code.txt`, or null for a run made by `octreg register` alone, such as the I58 run above. The Python scripts
print their options with `--help`.
