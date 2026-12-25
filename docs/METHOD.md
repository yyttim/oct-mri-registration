# octreg: method

octreg registers an OCT volume of an embedded tissue block to an ex vivo MRI cropped around it. It finds an affine
transform from any starting orientation. The search (§3) and the refinement (§4) maximise one similarity F of
gradient-orientation tensors (§2) inside the masks of §1. An outline term O (§2) proposes some of the search poses.

## Inputs and frames

The OCT is a scattering or intensity map of a block embedded in agarose, sectioned along one array axis. Missing data are
exact zeros, and only positive voxels count as measured. The medium is what surrounds the tissue, agarose in the OCT. The
MRI crop around the block is the one manual input.

Transforms map the OCT world to the MRI world, in millimetres. The world frame of a NIfTI is its sform, or its qform when
the sform is not set, or else the array frame diag(pixdim). A TIFF or NPY uses the array frame diag(spacing), with x, y
and z along numpy axes 2, 1 and 0. `--oct-spacing-um` sets the OCT spacing and keeps the directions and origin of a NIfTI.

The OCT specimen mask is made on a 0.04 mm fine grid. The MRI foreground and §4 use a 0.15 mm base grid, and §3 uses a
0.6 mm search grid. Each grid keeps its file's axes. Resampling averages blocks of whole voxels and then interpolates
linearly.

## §1 Masks

The OCT specimen mask holds the measured voxels with signal and with texture along every array axis. Signal and texture
are each thresholded at the lower of Otsu's threshold and the low-side triangle threshold of the tallest histogram peak
([Zack et al., 1977](https://doi.org/10.1177/25.7.70454)), the signal on the log intensity. The specimen makes that
peak. Otsu's threshold falls between two modes but cuts into a single one, and the triangle threshold keeps it whole.

Agarose can be as bright as tissue, so the mask also needs texture. Section stripes and tile seams vary along one array axis
each, while tissue varies along every axis. The texture measure is therefore the lowest local coefficient of variation along
any array axis, taken on the OCT smoothed against speckle. Its log is smoothed before the threshold, so in bright agarose the
mask follows the tissue only coarsely. Uniform tissue such as a white-matter bundle leaves holes. Small components are
dropped and holes filled in every plane along each array axis, as a hole reaching a cut face, where the block was cut out of
a larger specimen, is not enclosed in 3-D.

A valley of the MRI histogram is deep when its count is below half the smaller of its two peaks. The darker class of a
valley is the voxels between it and the next valley down, or zero. The MRI foreground is every voxel above the brightest
deep valley whose darker class lies mostly outside the convex hull of the voxels above it, once their small components are
dropped. Medium lies outside the specimen, while a darker tissue class such as white matter under cortex lies inside the
hull. Without such a valley the foreground is every positive voxel. Small components are dropped and holes filled in both
cases.

`--oct-mask` and `--mri-mask` replace these masks with the positive voxels of a file in the world of each image.

## §2 Similarity

Gradients g are those of each image smoothed at scale σ by normalised convolution inside its mask
([Knutsson and Westin, 1993](https://doi.org/10.1109/CVPR.1993.341081)). The normalised gradient is n = g / √(|g|² +
ε²), with ε the median |g| over the mask. Its tensor P(n) = n nᵀ is stored as six channels with ⟨P(n), P(n′)⟩ = (n·n′)²,
the squared product of normalised gradient fields ([Haber and Modersitzki, 2007](https://doi.org/10.1160/ME9046)). Since
n is normalised and P(n) = P(−n), F needs no intensity mapping and ignores contrast polarity.

F runs over the OCT points x_i, every second base voxel along each axis more than 0.8 mm inside the specimen mask. For a pose
T with linear part A, the OCT tensors a_i are those of the gradients A⁻ᵀg. The MRI tensors b_i, sampled at T x_i, are zero
outside the MRI foreground.

$$F(T) = \frac{\sum_i \langle a_i - \bar a, b_i - \bar b\rangle}{\sqrt{\sum_i |a_i - \bar a|^2 \sum_i |b_i - \bar b|^2}} .$$

Subtracting the means ā and b̄ makes F zero for unrelated structure. OCT tissue outside the MRI foreground lowers F,
while MRI tissue outside the block does not enter it. Cross-Sim-NGF
([Öfverstedt et al., 2022](https://doi.org/10.1007/978-3-031-11203-4_17)) sums the same products (n·n′)² and divides by
the size of the mask overlap.

The outline term O places a block with weak internal structure by its shape. It is the correlation of the specimen mask w
with the MRI foreground M over the OCT voxels, weighted by q (1 − (1 − w) E). Here q is the measured fraction of a voxel, and
E is M inside the MRI crop and 1 outside. OCT tissue over MRI medium lowers O. OCT medium over MRI tissue is left out of O,
since beyond a cut face the MRI still shows tissue. A block cut out of a larger specimen therefore scores about the same
anywhere inside the MRI tissue, so O only proposes poses. The variance of M under the weights counts as at least 2 % of its
variance over the crop, so O stays near 0 where M hardly varies under the block. O is computed only when medium makes up at
least 1 % of the measured OCT and of the MRI crop.

## §3 Orientation search

The crop bounds the position of the block. The search tries 8,000 rotations from a Super-Fibonacci spiral, which covers
SO(3) almost evenly ([Alexa, 2022](https://doi.org/10.1109/CVPR52688.2022.00811)). Each rotation turns the OCT about its
grid centre, and the tensors are computed on the search grid at σ 1.2 mm. The OCT points are the search voxels more than
0.8 mm inside the turned specimen mask. Their gradients are also taken only inside that region, as at this scale any
medium inside the mask would add an edge reaching them.

F and O at every translation come from masked FFT correlations
([Padfield, 2012](https://doi.org/10.1109/TIP.2011.2181402)). For F the six tensor channels go into one sum, as in
Cross-Sim-NGF. The MRI is padded so that a block over the edge of the crop is still scored. Each rotation keeps its best
translation by F and, when O is computed, its best by S = (F + O) / 2. Non-maximum suppression drops a pose within 3 mm
and 20° of one already kept. The 12 best poses by S go to §4, then the best by F until there are 24. Without O, F picks
all 24.

## §4 Affine refinement

The pose model is

$$x_\text{MRI} = R(r) \mathrm{Sh}(h) \mathrm{diag}(e^{\ell}) (x_\text{OCT} - c) + t ,$$

with rotation vector r, upper-triangular shears h, log-scales ℓ, translation t and c the centre of the OCT grid. Every pose
from §3 is refined on the base grid by minimising

$$L = 1 - F + \lambda \Big(\sum_i \ell_i^2 + \sum_i h_i^2\Big), \qquad \lambda = 2.$$

The λ term is a prior on scale and shear, since the voxel sizes and axes of both files are assumed correct. Adam runs 150
iterations at each of σ = 0.6, 0.4 and 0.3 mm. Each pass starts at a step that moves the OCT grid corners by 0.06 mm, and a
cosine schedule takes it to zero. Starts that reach the same pose end with L equal up to round-off, so of the poses within
10⁻⁵ of the lowest final L, the one proposed first wins.

## Parameters

The parameters are the fields of `octreg.params.Params`, overridden from a JSON file with `--params`.

| parameter | default | role |
|---|---|---|
| `search_mm`, `base_mm`, `fine_mm` | 0.6, 0.15, 0.04 mm | search grid, base grid, fine grid (OCT specimen mask) |
| `texture_bandpass_mm`, `texture_window_mm` | 0.08, 0.36 mm | §1: OCT smoothing, window of the coefficient of variation |
| `texture_grid_mm`, `texture_smooth_mm` | 0.16, 1.2 mm | §1: cell size of the texture measure, smoothing of its log |
| `valley_ratio`, `min_component` | 0.5, 0.01 | §1: deep-valley ratio, smallest component kept as a share of the mask |
| `erode_mm`, `outline_min_outside` | 0.8 mm, 0.01 | §2: depth of the OCT points, medium share O needs |
| `search_sigma_mm`, `n_rot`, `topk` | 1.2 mm, 8000, 24 | §3: gradient scale, rotations, poses refined |
| `nms_mm`, `nms_deg` | 3 mm, 20° | §3: poses closer in both count as one |
| `sigmas_mm`, `iters`, `lam`, `lr_mm` | (0.6, 0.4, 0.3) mm, 150, 2, 0.06 mm | §4: gradient scales, iterations per pass, prior weight λ, step |

## Scope

The MRI crop must hold the whole block and may hold more tissue. The voxel sizes are assumed correct. A wrong OCT spacing
can be replaced with `--oct-spacing-um`, and a wrong MRI spacing must be corrected in its header.

Every pose octreg tries has a positive determinant, so both files must show the specimen with the same handedness. An array
frame can show the specimen mirrored. One axis then needs flipping, for example in a NIfTI copy whose sform and qform reverse
it.

If the specimen is not most of the measured OCT, give its mask with `--oct-mask`. octreg keeps a mask file only where the
OCT is positive, so an OCT that is exactly zero outside the tissue can be its own `--oct-mask`. If a medium in the MRI is
not darker than the tissue, give the foreground with `--mri-mask`.

`oct2mri.lta` and `oct2mri_itk.txt` are in the world frames octreg used. They apply as they are to NIfTI files whose sform
and qform, where set, both give those frames. A file in an array frame or an OCT given `--oct-spacing-um` needs such a NIfTI
copy. For a TIFF or NPY that is the array transposed to (x, y, z) with the affine diag(vx, vy, vz, 1), where (vx, vy, vz) is
the spacing in mm along numpy axes 2, 1 and 0, the reverse of the order of `--oct-spacing-um`.
