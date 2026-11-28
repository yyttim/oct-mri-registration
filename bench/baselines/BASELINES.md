# Baselines on the I58 brainstem pair

Eight standard registration tools run on the I58 brainstem pair ([README](../../README.md#i58-brainstem-block)). Seven of them
run from each of their standard starts and, in separate runs, with a field-of-view (FOV) mask of the OCT. SynthMorph, which
predicts the affine and has no mask option, runs once. The fixed image is the MRI crop as given (0.08 mm), the moving image the
20 µm OCT box-averaged to 0.08 mm. The table and the figures show each tool at the setting its documentation gives, FLIRT with
both headers scaled x10, and [affine.md](../results/I58/baselines/affine.md) lists every stored run. [README.md](README.md)
gives the settings and the commands, [INSTALL.md](INSTALL.md) the versions and installation. The pair has no reference
registration, so the runs are shown and not scored.

The scale per OCT axis is the length of a unit step along each OCT array axis after the transform (1 = voxel size kept). The
axes are the NIfTI axes i, j and k of the OCT, with k along the sectioning axis. The determinant (det) is 1 when the affine
keeps the volume, and the rotation is the angle of its rotation part from the header orientation.

| method | run | setting | start | scale per OCT axis | det | rotation from the header (°) | wall time | hardware |
|---|---|---|---|---|---|---|---|---|
| image box centres aligned (the start) | `reference_centres` | not a registration: the OCT translated so that the centres of the two image boxes coincide, header orientation kept | image box centres aligned | 1.00 / 1.00 / 1.00 | 1.00 | 0.0 |  |  |
| octreg | `octreg` | default parameters | own orientation search (8,000 rotations) inside the MRI crop | 0.96 / 0.95 / 0.97 | 0.88 | 11.1 | 10 min | GPU |
| NiftyReg 2.1.2 reg_aladin | `niftyreg_center` | defaults: symmetric block matching, rigid then affine | image centres (default) | 0.97 / 0.96 / 0.98 | 0.91 | 11.6 | 5 min | CPU, 8 threads |
| greedy 1.4.0 | `greedy_centers` | NMI, -dof 6 then -dof 12, -n 100x50x10, no mask | image centres (-ia-image-centers) | 1.19 / 0.93 / 0.90 | 0.91 | 9.7 | 63 s | CPU, 8 threads |
| elastix 5.3.1 | `elastix_center` | model-zoo Parameters_Rigid then Parameters_Affine (AdvancedMattesMutualInformation), no mask | geometric centres (GeometricalCenter) | 0.92 / 0.84 / 0.97 | 0.74 | 1.7 | 26 s | CPU, 12 threads |
| FreeSurfer 8.2.0 mri_robust_register | `mri_robust_register_default_com` | --cost NMI, rigid then --affine --ixform, tool defaults | centres of mass (default) | 0.99 / 1.00 / 1.07 | 1.06 | 1.2 | 14 min | CPU, 20 threads |
| ANTs 2.6.5 | `ants_com` | antsRegistrationSyN.sh -t a: rigid then affine, Mattes MI, the script's large-image schedule, no mask | centres of mass (script default) | 0.86 / 0.62 / 0.92 | 0.49 | 3.7 | 45 s | CPU, 12 threads |
| FreeSurfer 8.2.0 mri_coreg | `mri_coreg_default` | NMI, --dof 6 then --dof 12 --init-reg, tool defaults | volume centres + the default brute-force search | 0.92 / 0.81 / 1.00 | 0.74 | 9.3 | 22 min | CPU, 20 threads |
| FSL FLIRT 6.0.7.23 | `flirt_search_x10` | normmi, -dof 6 then -dof 12 -nosearch, both headers scaled x10 | FLIRT default rotation search (±90°, coarse 60°, fine 18°) | 0.76 / 0.76 / 0.67 | 0.39 | 163.9 | 53 min | CPU (FLIRT runs single-threaded) |
| FreeSurfer 8.2.0 mri_synthmorph | `synthmorph_affine` | register -m affine as documented. A model of 1 mm whole-brain images, run on a 0.08 mm block | none (the network predicts the affine) | 0.82 / 0.62 / 1.20 | 0.49 | 31.3 | 38 s | CPU, 20 threads |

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

The MRI and the 20 µm OCT resampled through each affine by octreg's resampler, each panel the whole MRI crop in freeview at one
pixel per 0.08 mm voxel. The red line is the boundary of the MRI foreground ([§1](../../docs/METHOD.md#1-masks)), resampled
from octreg's 0.15 mm base grid to the crop. The MRI is shown at freeview's default grey window (0.212 to 1.662) and every OCT
panel at the default of the moving image (0.00122 to 0.00553).

The planes pass through (1.75, 0.38, 22.26) mm RAS, the voxel centre nearest the centroid of the MRI foreground
([figures.json](../../docs/figures/figures.json)). In freeview's default orientation anterior is on the right of the sagittal
plane and the subject's right on the left of the coronal and axial planes. Superior is up on the sagittal and coronal planes,
and anterior is up on the axial plane. Left, right, top and bottom below refer to the image. On the sagittal and coronal planes
the line also encloses MRI tissue above and below the block. The OCT sections show on these planes as fine stripes parallel to
the top and bottom edges of the block, horizontal at the start.

| method | what the panels show |
|---|---|
| image box centres aligned (the start) | The block keeps the header orientation, with its edges parallel to the image axes. Part of the specimen lies outside the line on all three planes. |
| octreg | The block is turned relative to the image axes, and its section stripes stay close to horizontal on the coronal plane. Where the OCT reaches the line, the edge of the specimen follows it except at a few places. The same panels are the middle row of the I58 figure in the [README](../../README.md). |
| NiftyReg reg_aladin | The panels look like those of octreg. |
| greedy | The block is sheared. Its edges are slanted, and its sections run obliquely on the coronal plane and show as nearly vertical stripes on the axial plane. |
| elastix | The block's edges stay nearly parallel to the image axes. The specimen leaves gaps inside the line, and pieces of the specimen cross the line on every plane. |
| mri_robust_register | The block stays close to the start, with part of the specimen outside the line on all three planes. |
| ANTs | The block is shrunk, with its edges nearly parallel to the image axes. On every plane the specimen fills only part of the area inside the line. |
| mri_coreg | The block is slightly tilted on the sagittal and coronal planes. The specimen does not reach the upper left of the area inside the line on the sagittal plane. On the axial plane it ends short of the lower end of the line. |
| FLIRT | The block is shrunk and turned. The specimen does not reach the lower part of the area inside the line on the sagittal and coronal planes. On the axial plane it is narrower than the area inside the line and reaches past its lower end. |
| SynthMorph | No OCT reaches the sagittal and coronal planes. A corner of the OCT image appears at the lower right of the axial plane, outside the line. |
