# Changelog

## Unreleased

- `tilestack` registers the slabs of a serial-sectioning OCT block to each other ([docs/TILESTACK.md](docs/TILESTACK.md)).
  It writes the registered volume and a warp per slab.
- The package requires Python 3.10 or newer.
- `bench/repeat.py` repeats a run and compares the affines byte for byte. `bench/ablate.py` has nine more variants, and the
  I46 test adds four controls of the standard tools.
- The I46 and I58 tables leave out the vessel distance and the wall times, which stay in the JSON files.

## 3.2.0

- octreg returns the affine of §1 to §4 ([docs/METHOD.md](docs/METHOD.md)). The smooth deformation of §5 is gone, with its
  options, outputs and parameters.
- `oct_in_mri.nii.gz`, the OCT through the affine, replaces `oct_in_mri_affine.nii.gz`. For a TIFF or NPY OCT,
  `oct2mri_itk.txt` is in the world frame octreg used, as `oct2mri.lta` is.

## 3.1.0

- The specimen mask of §1 handles OCT in bright, dark or clipped medium. F uses the full orientation tensor.
- `octreg qc` and `T_mri2oct.txt` are gone, and `octreg apply --inverse` inverts `T_oct2mri.txt`. `lr_mm` replaces
  `lr_rot`, `lr_t`, `lr_ls` and `lr_sh`.

## 3.0.0

- One similarity F serves the search, the refinement and the deformation. It is the correlation of the trace-free
  orientation tensors of the normalised gradients.
- §4 refines every search pose on F, in place of the two refinements of 2.x. The two-class maps and the block matching of
  the old §6 are gone. `--no-deform` skips the smooth deformation.

## 2.1.0

- The outline term needs both images to show medium around the tissue.
- `bench/` adds the test on block I46 of Costantini et al. (2023), the comparison with standard tools on I58 and freeview
  figures.

## 2.0.0

- octreg registers a serial-sectioning OCT block to an ex-vivo MRI crop without labels. Its steps are §1 specimen mask, §2
  two-class maps and outline term, §3 orientation search, §4 affine refinement, §5 fine-structure refinement and §6 smooth
  deformation. The commands are `octreg register`, `octreg qc` and `octreg apply`.
- `bench/` holds the I58 benchmark.
