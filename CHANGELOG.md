# Changelog

## Unreleased

- New: `tilestack`, which registers the slabs of a serial-sectioning OCT block to each other and writes one registered volume
  and, per slab, an ITK displacement field ([docs/TILESTACK.md](docs/TILESTACK.md)).
- octreg is unchanged. The package requires Python 3.10 or newer.
- bench: `bench/repeat.py` repeats a run and compares the two affines byte for byte, and `bench/ablate.py` has nine more
  variants and the options `--start` and `--params`. The I46 test adds four controls of the standard tools started near R and
  at R, and octreg's refinement alone from both starts. Its tables give medians over the ten crops of a condition, and
  `bench/i46/fetch.sh` checks the download against SHA-256 sums. The red line of the I58 figures is the boundary of the MRI
  foreground octreg uses.

## 3.2.0

octreg returns the affine of §1 to §4, and the smooth deformation of §5 is gone ([docs/METHOD.md](docs/METHOD.md)).

- Commands and outputs: `--no-deform`, `--affine-only`, `oct2mri_warp.nii.gz`, `oct_in_mri_affine.nii.gz` and
  `qc_deform.png` are gone, and `oct_in_mri.nii.gz` is the OCT through the affine. `oct2mri_itk.txt` refers to the world
  octreg read, as `oct2mri.lta` does.
- Parameters: `df_grid_mm`, `df_max_strain`, `df_sigmas_mm` and `df_evals` are gone, and `outline_min_outside` must be
  positive.
- §2 and §3: in O the variance of M under the block counts as at least 2 % of its variance over the crop. The ε of the search
  gradients is their median magnitude in world coordinates, also on a sheared OCT header.
- bench: the deformable baselines on I58 are gone, and `bench/baselines/i58/runs.py` writes and converts every I58 baseline
  run.

## 3.1.0

The specimen mask of §1 handles OCT in bright, dark or clipped medium, the MRI foreground is simpler, and F uses the full
orientation tensor n nᵀ of the normalised gradient n in place of its trace-free part.

- §2 to §4: the OCT points of F lie farther than 0.8 mm inside the specimen mask, and the search takes their gradients inside
  that erosion. Where both images show medium around the tissue, the best 12 poses by S = (F + O) / 2 and then the best by F,
  24 in all, go to §4. Of the poses whose final loss lies within 10⁻⁵ of the lowest, the one proposed first wins.
- Parameters: `lr_mm`, one Adam step for all pose parameters, replaces `lr_rot`, `lr_t`, `lr_ls` and `lr_sh`.
  `medium_fraction` and `texture_close_mm` are gone, and `Params` refuses a value of the wrong type or out of its range.
- Commands and outputs: `octreg qc` and `T_mri2oct.txt` are gone, and `octreg apply --inverse` inverts `T_oct2mri.txt`.
- Inputs: a mask file in another frame than its image is refused, and `--oct-spacing-um` applies to an `--oct-mask` of the
  OCT's array shape.

## 3.0.0

One similarity F, the correlation of the trace-free orientation tensors of the normalised gradients of the two volumes, serves
the search, the refinement and the deformation. F needs no intensity mapping and no contrast polarity.

- The search ranks poses by S = (F + O) / 2 where both images show medium around the tissue, else by F, and correlates the six
  tensor channels by FFT.
- §4 refines every search pose on F alone. §5 fits the smooth deformation to F, and `--no-deform` skips it.
- The two-class maps, the block matching of the old §6 and the modules `octreg.ngf` and `octreg.blockmatch` are gone.

## 2.1.0

- §1: an MRI histogram valley is the foreground threshold only when its darker peak lies below half the brightest peak.
- §2: the outline term is used only when both images show medium around the tissue.
- §3: search poses within 3 mm and 20° count as one.
- bench: the test on block I46 of Costantini et al. (2023) (`bench/i46/`), the comparison with standard registration tools on
  the I58 pair (`bench/baselines/`) and freeview figures (`bench/figures.py`).

## 2.0.0

- Registration of a serial-sectioning OCT block to an ex-vivo MRI crop without labels, in six steps: §1 specimen mask, §2
  two-class maps and outline term, §3 orientation search, §4 affine refinement, §5 fine-structure refinement and §6 smooth
  deformation.
- The commands `octreg register`, `octreg qc` and `octreg apply`, the same functions in `octreg.register`, and the parameters
  in `octreg.params.Params`, which `--params` overrides.
- The I58 benchmark in `bench/` and tests on synthetic data that run on the CPU.
