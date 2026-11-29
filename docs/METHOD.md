# octreg: method

octreg registers an OCT volume of an embedded tissue block to an ex-vivo MRI cropped around it. It finds an affine
transform from any starting orientation. The search (§3) and the refinement (§4) maximise one similarity F of
gradient-orientation tensors (§2) inside the masks of §1. An outline term O (§2) proposes further poses in the search.

## Inputs and frames

The OCT is a scattering or intensity map of a block embedded in agarose, sectioned along one array axis. Missing data are
exact zeros, and only positive voxels count as measured. The medium is what surrounds the tissue, agarose in the OCT. The
MRI crop around the block is the one manual input.

Transforms map the OCT world to the MRI world, in millimetres. The world frame of a NIfTI is its sform, else its qform, else
the array frame diag(pixdim). A TIFF or NPY has the array frame diag(spacing) on the axes (x, y, z) = numpy axes (2, 1, 0).
`--oct-spacing-um` sets the OCT spacing, keeping the directions and origin of a NIfTI.

The OCT specimen mask uses a 0.04 mm fine grid, the MRI foreground and §4 a 0.15 mm base grid, and §3 a 0.6 mm search grid.
Each grid keeps its file's axes, averages whole numbers of voxels and interpolates linearly.

## §1 Masks

The OCT specimen mask holds the measured voxels with signal and isotropic texture. Signal and texture are each thresholded at
the lower of Otsu's threshold and the low-side triangle threshold (Zack et al., 1977), the signal on the log intensity.

Texture separates tissue from doped agarose, which can be as bright as tissue. Section stripes and tile seams vary along one
array axis each, while tissue varies along every axis. The texture measure is therefore the lowest local coefficient of
variation along any array axis, smoothed before the threshold. Small components are dropped and holes filled in every plane
along each array axis.

The MRI foreground lies above a deep valley of the MRI histogram, the brightest whose darker class lies mostly outside the
convex hull of the brighter voxels. The darker class reaches down to the next valley, and a valley is deep when its count is
below half that of the smaller of its two peaks. Medium lies outside the specimen, while a darker tissue class such as white
matter under cortex lies inside the hull. Without such a valley the foreground is every positive voxel. Small components are
dropped and holes filled in both cases.

`--oct-mask` and `--mri-mask` replace these masks with the positive voxels of a file in the world of each image.

## §2 Similarity

Gradients g are taken at scale σ by normalised convolution inside each mask (Knutsson and Westin, 1993). The normalised
gradient is n = g / √(|g|² + ε²), with ε the median |g| over the mask. Its tensor P(n) = n nᵀ is stored as six channels with
⟨P(n), P(n′)⟩ = (n·n′)², the squared product of normalised gradient fields (Haber and Modersitzki, 2007). Since n is
normalised and P(n) = P(−n), F needs no intensity mapping and ignores contrast polarity.

F runs over the OCT points, every second base voxel along each axis more than 0.8 mm inside the specimen mask. For a pose T
with linear part A, the OCT tensors a_i are those of the gradients A⁻ᵀg. The MRI tensors b_i, sampled at T x_i, are zero
outside the MRI foreground.

$$F(T) = \frac{\sum_i \langle a_i - \bar a,\; b_i - \bar b\rangle}{\sqrt{\sum_i |a_i - \bar a|^2 \,\sum_i |b_i - \bar b|^2}} .$$

Subtracting the means ā and b̄ makes F zero for unrelated structure. OCT tissue outside the MRI foreground lowers F, while
MRI tissue outside the block does not enter it. Cross-Sim-NGF (Öfverstedt et al., 2022) sums the same products (n·n′)² and
divides by the size of the mask overlap.

The outline term O, the correlation of the specimen mask with the MRI foreground, places a block with weak internal structure
by its shape. O counts OCT tissue off the MRI tissue against a pose, but not OCT medium over MRI tissue, as beyond a cut
face. A block cut out of a larger specimen scores about the same anywhere inside the MRI tissue, so O only proposes poses. O
is computed only when medium makes up at least 1 % of the measured OCT and of the MRI crop.

## §3 Orientation search

The crop bounds the position of the block. The search tries 8,000 rotations, a deterministic near-uniform Super-Fibonacci
spiral on SO(3) (Alexa, 2022). Each rotation turns the OCT about its grid centre, and the tensors are computed on the search
grid at σ 1.2 mm. F and the OCT gradients use only search voxels more than 0.8 mm inside the turned specimen mask.

F and O at every translation are masked FFT correlations (Padfield, 2012), with the six tensor channels in one sum as in
Cross-Sim-NGF. The MRI is padded so that a block over the edge of the crop is still scored. Each rotation keeps its best
translation by F and, when O is computed, its best by S = (F + O) / 2. Non-maximum suppression drops a pose within 3 mm and
20° of one already kept. The best 12 by S, then the best by F up to 24 in all, go to §4. Without O, F picks all 24.

## §4 Affine refinement

The pose model is

$$x_\text{MRI} = R(r)\, \mathrm{Sh}(h)\, \mathrm{diag}(e^{\ell})\, (x_\text{OCT} - c) + t ,$$

with rotation vector r, upper-triangular shears h, log-scales ℓ, translation t and c the centre of the OCT grid. Every pose
from §3 is refined on the base grid by minimising

$$L = 1 - F + \lambda \Big(\sum_i \ell_i^2 + \sum_i h_i^2\Big), \qquad \lambda = 2.$$

The λ term is the scale and shear prior, since the voxel sizes and axes of both files are taken as right. Adam runs 150
iterations at each of σ = 0.6, 0.4 and 0.3 mm. Each pass starts at a step that moves the OCT grid corners by 0.06 mm, which a
cosine schedule takes to zero. Of the poses within 10⁻⁵ of the lowest final L, the one proposed first wins.

## Parameters

The parameters are the fields of `octreg.params.Params`, overridden from a JSON file with `--params`.

| parameter | default | role |
|---|---|---|
| `search_mm`, `base_mm`, `fine_mm` | 0.6, 0.15, 0.04 mm | search grid, base grid, fine grid (OCT specimen mask) |
| `texture_bandpass_mm`, `texture_window_mm` | 0.08, 0.36 mm | §1: OCT smoothing, window of the coefficient of variation |
| `texture_grid_mm`, `texture_smooth_mm` | 0.16, 1.2 mm | §1: texture grid, smoothing of its log |
| `valley_ratio`, `min_component` | 0.5, 0.01 | §1: deep-valley ratio, smallest component kept as a share of the mask |
| `erode_mm`, `outline_min_outside` | 0.8 mm, 0.01 | §2: depth of the OCT points, medium share O needs |
| `search_sigma_mm`, `n_rot`, `topk` | 1.2 mm, 8000, 24 | §3: gradient scale, rotations, poses refined |
| `nms_mm`, `nms_deg` | 3 mm, 20° | §3: poses closer in both count as one |
| `sigmas_mm`, `iters`, `lam`, `lr_mm` | (0.6, 0.4, 0.3) mm, 150, 2, 0.06 mm | §4: gradient scales, iterations per pass, prior weight λ, step |

## Scope

The MRI crop must hold the whole block and may hold more tissue. The voxel sizes are taken as right. A wrong OCT spacing can
be replaced with `--oct-spacing-um`, and a wrong MRI spacing must be corrected in its header.

Every pose octreg tries has a positive determinant, so both files must show the specimen with the same handedness. An array
frame can show the specimen mirrored. One axis then needs flipping, for example in a NIfTI copy whose sform and qform reverse
it.

The specimen should make up most of the measured OCT, or else `--oct-mask` gives the specimen mask. octreg keeps a mask file
only where the OCT is positive, so an OCT that is exactly zero outside the tissue can be its own `--oct-mask`. A medium in
the MRI must be darker than the tissue, or else `--mri-mask` gives the foreground.

`oct2mri.lta` and `oct2mri_itk.txt` refer to the world octreg read. They suit NIfTI files whose sform and qform, where set,
both hold that world. A file in an array frame or an OCT given `--oct-spacing-um` needs a NIfTI copy with that world. For a
TIFF or NPY that is the array transposed to (x, y, z) with the affine diag(spacing, 1) in mm.
