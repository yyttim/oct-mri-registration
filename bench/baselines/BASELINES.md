# Baselines on the I58 brainstem pair

Eight standard registration tools run on the I58 pair ([README](../../README.md#i58-brainstem-block)). Seven run from each of
their standard starts and once more with a field-of-view (FOV) mask of the OCT, and SynthMorph runs once. The fixed image is
the MRI crop. The moving image is the 20 µm OCT box-averaged to 0.08 mm. The table and figures show each tool at its
documented setting, and [affine.md](../results/I58/baselines/affine.md) lists every stored run. The pair has no reference
registration, so the runs are shown and not scored.

| method | run | setting | start |
|---|---|---|---|
| image box centres aligned (the start) | `reference_centres` | not a registration: the OCT translated so that the centres of the two image boxes coincide, header orientation kept | image box centres aligned |
| octreg | `octreg` | default parameters | own orientation search (8,000 rotations) inside the MRI crop |
| NiftyReg 2.1.2 reg_aladin | `niftyreg_center` | defaults: symmetric block matching, rigid then affine | image centres (default) |
| greedy 1.4.0 | `greedy_centers` | NMI, -dof 6 then -dof 12, -n 100x50x10, no mask | image centres (-ia-image-centers) |
| elastix 5.3.1 | `elastix_center` | model-zoo Parameters_Rigid then Parameters_Affine (AdvancedMattesMutualInformation), no mask | image centres (GeometricalCenter) |
| FreeSurfer 8.2.0 mri_robust_register | `mri_robust_register_default_com` | --cost NMI, rigid then --affine --ixform, tool defaults | centres of mass (default) |
| ANTs 2.6.5 | `ants_com` | antsRegistrationSyN.sh -t a: rigid then affine, Mattes MI, the script's large-image schedule, no mask | centres of mass (script default) |
| FreeSurfer 8.2.0 mri_coreg | `mri_coreg_default` | NMI, --dof 6 then --dof 12 --init-reg, tool defaults | image centres + the default brute-force search |
| FSL FLIRT 6.0.7.23 | `flirt_search_x10` | normmi, -dof 6 then -dof 12 -nosearch, both headers scaled x10 | FLIRT default rotation search (±90°, coarse 60°, fine 18°) |
| FreeSurfer 8.2.0 mri_synthmorph | `synthmorph_affine` | register -m affine as documented. A model of 1 mm whole-brain images, run on a 0.08 mm block | none (the network predicts the affine) |

| | sagittal | coronal | axial |
|---|---|---|---|
| **MRI** | <img src="../../docs/figures/affine/mri_sagittal.png" width="240" alt="MRI, sagittal"> | <img src="../../docs/figures/affine/mri_coronal.png" width="166" alt="MRI, coronal"> | <img src="../../docs/figures/affine/mri_axial.png" width="166" alt="MRI, axial"> |
| **image box centres aligned (the start)** | <img src="../../docs/figures/affine/start_sagittal.png" width="240" alt="image box centres aligned (the start), sagittal"> | <img src="../../docs/figures/affine/start_coronal.png" width="166" alt="image box centres aligned (the start), coronal"> | <img src="../../docs/figures/affine/start_axial.png" width="166" alt="image box centres aligned (the start), axial"> |
| **octreg** | <img src="../../docs/figures/affine/octreg_sagittal.png" width="240" alt="octreg, sagittal"> | <img src="../../docs/figures/affine/octreg_coronal.png" width="166" alt="octreg, coronal"> | <img src="../../docs/figures/affine/octreg_axial.png" width="166" alt="octreg, axial"> |
| **NiftyReg reg_aladin** | <img src="../../docs/figures/affine/reg_aladin_sagittal.png" width="240" alt="NiftyReg reg_aladin, sagittal"> | <img src="../../docs/figures/affine/reg_aladin_coronal.png" width="166" alt="NiftyReg reg_aladin, coronal"> | <img src="../../docs/figures/affine/reg_aladin_axial.png" width="166" alt="NiftyReg reg_aladin, axial"> |
| **greedy** | <img src="../../docs/figures/affine/greedy_sagittal.png" width="240" alt="greedy, sagittal"> | <img src="../../docs/figures/affine/greedy_coronal.png" width="166" alt="greedy, coronal"> | <img src="../../docs/figures/affine/greedy_axial.png" width="166" alt="greedy, axial"> |
| **elastix** | <img src="../../docs/figures/affine/elastix_sagittal.png" width="240" alt="elastix, sagittal"> | <img src="../../docs/figures/affine/elastix_coronal.png" width="166" alt="elastix, coronal"> | <img src="../../docs/figures/affine/elastix_axial.png" width="166" alt="elastix, axial"> |
| **mri_robust_register** | <img src="../../docs/figures/affine/mri_robust_register_sagittal.png" width="240" alt="mri_robust_register, sagittal"> | <img src="../../docs/figures/affine/mri_robust_register_coronal.png" width="166" alt="mri_robust_register, coronal"> | <img src="../../docs/figures/affine/mri_robust_register_axial.png" width="166" alt="mri_robust_register, axial"> |
| **ANTs** | <img src="../../docs/figures/affine/ants_sagittal.png" width="240" alt="ANTs, sagittal"> | <img src="../../docs/figures/affine/ants_coronal.png" width="166" alt="ANTs, coronal"> | <img src="../../docs/figures/affine/ants_axial.png" width="166" alt="ANTs, axial"> |
| **mri_coreg** | <img src="../../docs/figures/affine/mri_coreg_sagittal.png" width="240" alt="mri_coreg, sagittal"> | <img src="../../docs/figures/affine/mri_coreg_coronal.png" width="166" alt="mri_coreg, coronal"> | <img src="../../docs/figures/affine/mri_coreg_axial.png" width="166" alt="mri_coreg, axial"> |
| **FLIRT** | <img src="../../docs/figures/affine/flirt_sagittal.png" width="240" alt="FLIRT, sagittal"> | <img src="../../docs/figures/affine/flirt_coronal.png" width="166" alt="FLIRT, coronal"> | <img src="../../docs/figures/affine/flirt_axial.png" width="166" alt="FLIRT, axial"> |
| **SynthMorph** | <img src="../../docs/figures/affine/synthmorph_sagittal.png" width="240" alt="SynthMorph, sagittal"> | <img src="../../docs/figures/affine/synthmorph_coronal.png" width="166" alt="SynthMorph, coronal"> | <img src="../../docs/figures/affine/synthmorph_axial.png" width="166" alt="SynthMorph, axial"> |

The 20 µm OCT resampled by octreg through each affine, with the boundary of octreg's MRI foreground
([§1](../../docs/METHOD.md#1-masks)) as a red line. [bench/figures.py](../figures.py) draws the panels in freeview: the whole
crop at one pixel per 0.08 mm voxel, in the default grey windows of the MRI and of the moving image.

The planes pass through the voxel centre nearest the centroid of the MRI foreground.
[figures.json](../../docs/figures/figures.json) gives its coordinates and the window limits. In the MRI file's world frame,
anterior is on the right of the sagittal plane and right is on the left of the coronal and axial planes. On the sagittal and
coronal planes the line also encloses MRI tissue above and below the block.

| method | what the panels show |
|---|---|
| image box centres aligned (the start) | Axis-parallel edges, part of the specimen outside the line on every plane. |
| octreg | Turned from the start. Where the OCT reaches the line, the specimen edge follows it, with few exceptions. |
| NiftyReg reg_aladin | Like octreg. |
| greedy | Sheared, sections oblique on the coronal plane, nearly vertical on the axial. |
| elastix | Nearly axis-parallel, with gaps inside the line and pieces crossing it. |
| mri_robust_register | Close to the start, part of the specimen outside the line. |
| ANTs | Shrunk, nearly axis-parallel, filling only part of the area inside the line. |
| mri_coreg | Slightly tilted. It misses the line at the upper left of the sagittal plane and the lower end of the axial plane. |
| FLIRT | Shrunk and turned. It stops short of the line below on the sagittal and coronal planes, and on the axial plane it is narrower but reaches past the line. |
| SynthMorph | No OCT on the sagittal and coronal planes, an OCT corner outside the line at the axial image's lower right. |
