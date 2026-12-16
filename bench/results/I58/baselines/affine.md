# I58 baselines

The pair has no reference registration, and BASELINES.md shows the overlays of the main runs. summary_affine.json next to
this table holds the row of each run from evaluate_runs.py, with its transform. FLIRT's main run has both headers scaled
x10, because its schedule resamples the images to fixed voxel sizes in mm, and its run on the unscaled headers is
flirt_search_native.

| method | run | setting | start |
|---|---|---|---|
| image box centres aligned (the start) | `start_centres` | not a registration: the OCT translated so that the centres of the two image boxes coincide, header orientation kept | image box centres aligned |
| octreg | `octreg` | default parameters | own orientation search (8,000 rotations) inside the MRI crop |
| ANTs 2.6.5 | `ants_antsai` | antsAI rigid rotation search (Mattes MI, 0.15 mm copies), then the stages of ants_com | antsAI global rotation search |
| ANTs 2.6.5 | `ants_com` | antsRegistrationSyN.sh -t a: rigid then affine, Mattes MI, the script's large-image schedule, no mask | centres of mass (script default) |
| ANTs 2.6.5 | `ants_com_fov` | as ants_com, with the OCT field-of-view (FOV) mask | centres of mass |
| ANTs 2.6.5 | `ants_identity` | as ants_com | header alignment (identity) |
| elastix 5.3.1 | `elastix_center` | model-zoo Parameters_Rigid then Parameters_Affine (AdvancedMattesMutualInformation), no mask | image centres (GeometricalCenter) |
| elastix 5.3.1 | `elastix_cog` | as elastix_center | centres of mass (CenterOfGravity) |
| elastix 5.3.1 | `elastix_cog_fov` | as elastix_center, with the OCT FOV mask | centres of mass |
| FSL FLIRT 6.0.7.23 | `flirt_fullsearch_x10` | as flirt_search_x10 | rotation search over ±180° |
| FSL FLIRT 6.0.7.23 | `flirt_search_native` | normmi, -dof 6 then -dof 12, on the unscaled 0.08 mm headers | FLIRT default rotation search |
| FSL FLIRT 6.0.7.23 | `flirt_search_x10` | normmi, -dof 6 then -dof 12 -nosearch, both headers scaled x10 | FLIRT default rotation search (±90°, coarse 60°, fine 18°) |
| FSL FLIRT 6.0.7.23 | `flirt_search_x10_fov` | as flirt_search_x10, with -inweight (OCT FOV) | FLIRT default rotation search |
| FSL FLIRT 6.0.7.23 | `flirt_sqform_x10` | as flirt_search_x10 with -usesqform -nosearch | header alignment |
| greedy 1.4.0 | `greedy_centers` | NMI, -dof 6 then -dof 12, -n 100x50x10, no mask | image centres (-ia-image-centers) |
| greedy 1.4.0 | `greedy_centers_fov` | as greedy_centers, with the OCT FOV as moving mask | image centres |
| greedy 1.4.0 | `greedy_identity` | as greedy_centers | header alignment (-ia-identity) |
| greedy 1.4.0 | `greedy_search` | as greedy_centers | image centres + -search 1000 random rotations |
| FreeSurfer 8.2.0 mri_coreg | `mri_coreg_default` | NMI, --dof 6 then --dof 12 --init-reg, tool defaults | image centres + the default brute-force search |
| FreeSurfer 8.2.0 mri_coreg | `mri_coreg_default_movmask` | as mri_coreg_default, with --mov-mask (OCT FOV). The output equals mri_coreg_default | image centres + brute-force search |
| FreeSurfer 8.2.0 mri_coreg | `mri_coreg_regheader` | as mri_coreg_default | header alignment (--regheader) |
| FreeSurfer 8.2.0 mri_robust_register | `mri_robust_register_default_com` | --cost NMI, rigid then --affine --ixform, tool defaults | centres of mass (default) |
| FreeSurfer 8.2.0 mri_robust_register | `mri_robust_register_default_com_maskmov` | as mri_robust_register_default_com, with --maskmov (OCT FOV). The output equals mri_robust_register_default_com | centres of mass |
| FreeSurfer 8.2.0 mri_robust_register | `mri_robust_register_noinit_rigid_only` | --cost NMI, the rigid step only: the affine step maps the OCT outside the MRI crop | header alignment (--noinit) |
| NiftyReg 2.1.2 reg_aladin | `niftyreg_center` | defaults: symmetric block matching, rigid then affine | image centres (default) |
| NiftyReg 2.1.2 reg_aladin | `niftyreg_center_fov` | as niftyreg_center with -fmask (OCT FOV). This version ignores the mask, and the output equals niftyreg_center | image centres |
| NiftyReg 2.1.2 reg_aladin | `niftyreg_nac` | defaults | header alignment (-nac) |
| FreeSurfer 8.2.0 mri_synthmorph | `synthmorph_affine` | register -m affine as documented. A model of 1 mm whole-brain images, run on a 0.08 mm block | none (the network predicts the affine) |
