# octreg: method

octreg registers an OCT volume of an embedded tissue block to an ex-vivo MRI cropped around it. It finds an affine transform
from any starting orientation. The search (§3) and the refinement (§4) maximise one similarity F, the correlation of the
gradient-orientation tensors of the two volumes (§2), inside the masks of §1. An outline term O (§2) proposes further poses in
the search. The tensor ignores the sign of an edge, so F needs neither an intensity mapping between OCT and MRI nor their
contrast polarity.

## Inputs and frames

The OCT is a scattering or intensity map of a block embedded in agarose, plain or doped. It has section stripes along one array
axis (the sectioning axis), tile seams in the section plane and exact zeros where data are missing. Its positive voxels are the
measured ones. The MRI is an ex-vivo scan cropped around the block, and the crop is the one manual input. The medium is what
surrounds the tissue in either image, agarose in the OCT.

Transforms map millimetres in the world frame of the OCT file to that of the MRI file. The world frame of a NIfTI is its sform,
else its qform, else its array frame diag(pixdim). That of a TIFF or NPY is its array frame diag(spacing), on the axes
(x, y, z) = numpy axes (2, 1, 0). An OME-TIFF holds its spacing in its OME metadata, and a plain TIFF or an NPY has none.
`--oct-spacing-um` gives the OCT spacing where it is missing and replaces it otherwise, keeping the directions and origin of a
NIfTI.

The OCT is streamed plane by plane into a 0.04 mm fine grid, where the specimen mask of §1 is computed. Both volumes then have a
0.15 mm base grid, the OCT from its fine grid and the MRI from its file, and the MRI foreground is computed on that grid. §3 runs
on a 0.6 mm search grid made from the base grid. Each grid keeps the axes of its file. It averages what it is made from over the
whole number of voxels nearest its spacing along each axis, at least one, and interpolates the averages linearly. Masks are
kept above 0.5 on the base grid and enter the search grid as fractions, the measured voxels as the measured fraction.

## §1 Masks

**OCT specimen mask.** A voxel is specimen when it has signal and isotropic texture. Both are decided by one threshold rule,
each on its own histogram of 256 bins over the range of its values. The threshold is the lower of Otsu's threshold and the foot
of the tallest peak on its low side, the triangle threshold of Zack et al. (J. Histochem. Cytochem. 25:741, 1977) taken on that
side. With two modes Otsu's threshold falls between them. With one mode it would split that mode, and the foot of that mode lies
below Otsu's threshold.

A voxel has signal when its log intensity lies above the threshold of the log intensities of the measured voxels. Texture
separates tissue from doped agarose, which can be as bright as tissue. Section stripes vary only along the sectioning axis and
tile seams only across the seam, while tissue varies along every direction. The OCT is smoothed on the signal voxels (normalised
Gaussian, σ 0.08 mm). Along each array axis a, c_a is the coefficient of variation of the smoothed OCT over the signal voxels in
a running window of 0.36 mm. It is taken where at least half of the window is signal. C = min_a c_a is therefore low where only
stripes and seams vary and high in tissue. C is averaged onto a 0.16 mm texture grid, and a cell is used when at least half of
its voxels have a value of C. Over the used cells, log C is smoothed (normalised Gaussian, σ 1.2 mm).

The cells whose smoothed log C lies above its threshold are marked 1 and the others 0, and this map is interpolated linearly
onto the fine grid. The specimen mask is the signal voxels where the map exceeds 0.5. Its connected components that hold less
than 1 % of its voxels are dropped, and its holes are filled in every plane along each array axis. Uniform tissue such as a
white-matter bundle leaves holes. A hole that reaches a cut face, a face where the block was cut out of a larger specimen, is
not enclosed in 3-D. Voxels at or below zero are never specimen. A mask file in the OCT world, read as its positive voxels and
kept where the OCT is measured, can replace the specimen mask (`--oct-mask`).

**MRI foreground.** The MRI foreground lies above a valley of the MRI histogram. The histogram has 256 bins over the positive
values up to their 99.5th percentile, so that a few hot voxels cannot squeeze the tissue into a few bins. Its counts are
averaged over 5 bins, which removes the comb of empty bins of an integer-valued image. Its peaks are found on the square root of
the counts, so that a narrow background peak cannot hide the tissue peak. An empty bin is added at each end, so that a peak in
an end bin counts. A peak needs a prominence of at least 5 % of the largest square-root count and lies at least 5 bins from the
next peak. A valley is the bin of least count between two neighbouring peaks.

For a valley, the candidate foreground is the voxels above it, with holes filled and components below 1 % of it dropped. The
darker class is the voxels with values between the next lower valley (or zero) and this one. The valley is deep when its count
is less than half that of the smaller of its two peaks. Walking down from the brightest peak, the threshold is the first deep
valley with less than half of its darker class inside the convex hull of its candidate foreground. Medium lies outside the
specimen, while a darker tissue class, such as white matter under cortex, lies inside the hull of the brighter one even where
the valley between them is deep. The foreground is the candidate foreground of the threshold. When no valley qualifies, it is
every positive voxel, with holes filled and small components dropped in the same way. A mask file in the MRI world, read as its
positive voxels, can replace the foreground (`--mri-mask`).

## §2 Similarity

**Orientation tensors.** A volume I with mask m is differentiated by normalised convolution (Knutsson and Westin, CVPR 1993),
g = ∇[G_σ ∗ (I m) / G_σ ∗ m] inside the mask and zero outside it. The division by G_σ ∗ m keeps the mask edge from adding a
gradient. The mask is the specimen mask for the OCT and the foreground for the MRI. The kernels are cut at 4σ, the denominator
is floored at 10⁻³, and g is taken to world coordinates. The normalised gradient is n = g / √(|g|² + ε²), with ε the median |g|
over the mask. Its tensor P(n) = n nᵀ is stored as six channels, (xx, yy, zz) and √2 (xy, xz, yz), whose dot product is
⟨P(n), P(n′)⟩ = (n·n′)², the squared product of normalised gradient fields (Haber and Modersitzki, Methods Inf. Med. 46:292,
2007).

**Structure similarity F.** F runs over OCT points x_i, every second base voxel along each axis that lies farther than 0.8 mm
inside the specimen mask. For a pose T with linear part A, the OCT tensor a_i is P(n) of the OCT gradient carried through the
pose, A⁻ᵀg, normalised with the ε of the OCT. The MRI tensor b_i = P(n_MRI)(T x_i) is sampled trilinearly, zero outside the MRI
foreground and grid:

$$F(T) = \frac{\sum_i \langle a_i - \bar a,\; b_i - \bar b\rangle}{\sqrt{\sum_i |a_i - \bar a|^2 \,\sum_i |b_i - \bar b|^2}} .$$

Here ā and b̄ are the means over the points. Without the subtraction of the means, F would be Σ(n·n′)² over
√(Σ|n|⁴ Σ|n′|⁴). The subtraction removes the term the mean tensors alone would give, so F is zero for unrelated structure and
negative where edges cross. F runs over the points of the block wherever they land, so OCT tissue outside the MRI foreground
lowers F, while MRI tissue outside the block does not enter it. Cross-Sim-NGF (Öfverstedt et al., WBIR 2022) sums the same
products (n·n′)² and divides by the number of points in the overlap of the two masks.

**Outline O.** O places a block by its shape where its internal structure is weak, as for a whole piece of brainstem surrounded
by medium. It is the correlation of the OCT specimen mask w with the MRI foreground M(T x) over the measured OCT voxels,
weighted by q (1 − (1 − w) E). Here q is the measured fraction, and E = M inside the MRI crop and 1 outside. OCT tissue has the
weight q everywhere, so it has to lie on MRI tissue. OCT medium has the weight q (1 − M) inside the crop and 0 outside, so
medium over MRI tissue, as beyond a cut face of the block, is no mismatch. The variance of M under the weight counts as at least
2 % of the variance of M over the crop, so O stays near 0 where M hardly varies under the block. For a block cut out of a larger
specimen, O is about the same wherever the block lies inside the MRI tissue. O therefore only proposes poses, and F decides
between them (§3, §4).

O is computed when both images show medium around the tissue. The measured OCT voxels outside the specimen mask, eroded by one
base voxel, must be at least 1 % of the measured OCT voxels. The MRI voxels outside the foreground, eroded by one base voxel,
must be at least 1 % of the MRI grid.

## §3 Orientation search

The crop bounds the position of the block. The search covers all rotations and, in steps of one search voxel, every translation
that puts the OCT box centre in the crop. The OCT box is the bounding box of the voxel centres of the OCT grid. The rotations
are 8,000 points of the Super-Fibonacci spiral, a deterministic near-uniform set on SO(3) (Alexa, CVPR 2022). For each rotation
R, the OCT on the search grid (intensities, specimen mask, its erosion by 0.8 mm and measured fraction) is turned about its box
centre. It is resampled trilinearly onto a cube of MRI search voxels that holds the bounding sphere of the box, of radius ρ, with
N = ⌈2ρ / 0.6 mm⌉ + 3 voxels on a side.

F takes the form of §2 over the voxels of the turned erosion. The tensors of both volumes are computed on the search grid with
σ 1.2 mm, those of the OCT after the turn, in the MRI axes. The MRI gradients are taken where the MRI foreground fraction
exceeds 0.5. The OCT gradients are taken inside the turned erosion, since at this scale a margin of medium inside the specimen
mask would add an edge that reaches the points. Their ε is the median |g| of the unturned OCT over the erosion, held for every
rotation.

F and O at every translation are masked correlations. Each of their sums is an FFT correlation of a channel of the turned OCT
with a channel of the MRI or with E (Padfield, IEEE Trans. Image Process. 21:2706, 2012). The six tensor channels enter as one
sum, as in Cross-Sim-NGF. The MRI channels are padded with zeros and E with ones by ⌊N/2⌋ + 1 voxels beyond the crop, so that a
block over the edge of the crop is still scored. The translations are those that place the cube inside the padded grid.

Each rotation keeps its best translation by F and, when O is computed, its best translation by S = (F + O) / 2. Greedy
non-maximum suppression drops a pose when a pose already kept places the OCT box centre within 3 mm of where it does and differs
from it by less than 20° in rotation. The best 12 poses by S, then the best by F up to 24 in all, go to §4. Without O they are
the best 24 by F.

## §4 Affine refinement

The pose model is

$$x_\text{MRI} = R(r)\, \mathrm{Sh}(h)\, \mathrm{diag}(e^{\ell})\, (x_\text{OCT} - c) + t ,$$

with rotation vector r, upper-triangular shears h, log-scales ℓ, translation t and c the OCT box centre. Every search pose is
refined on the base grid by Adam on

$$L = 1 - F + \lambda \Big(\sum_i \ell_i^2 + \sum_i h_i^2\Big), \qquad \lambda = 2,$$

in one pass of 150 iterations at each of σ = 0.6, 0.4 and 0.3 mm. The step is 0.06 mm of motion of the OCT box corners, which
is 0.06 mm for t and 0.06 mm / ρ for r, ℓ and h. Each pass starts Adam afresh at that step, lets a cosine schedule take it to
zero and keeps its last iterate. The penalty is the prior that the voxel sizes are right, since F alone can reward distorting
the block. Of the poses whose final L lies within 10⁻⁵ of the lowest, the one proposed first wins.

## Parameters

The parameters are the fields of `octreg.params.Params`, overridden from a JSON file with `--params`.

| parameter | default | role |
|---|---|---|
| `search_mm`, `base_mm`, `fine_mm` | 0.6, 0.15, 0.04 mm | search grid, base grid, fine grid (OCT specimen mask) |
| `texture_bandpass_mm`, `texture_window_mm` | 0.08, 0.36 mm | §1: smoothing, window of the coefficient of variation |
| `texture_grid_mm`, `texture_smooth_mm` | 0.16, 1.2 mm | §1: texture grid, smoothing of log C |
| `valley_ratio`, `min_component` | 0.5, 0.01 | §1: MRI valley depth, smallest mask component kept |
| `erode_mm`, `outline_min_outside` | 0.8 mm, 0.01 | §2: depth inside the specimen mask of the OCT points (and in §3 of the region where their gradients are taken), medium share each image needs for O |
| `search_sigma_mm`, `n_rot`, `topk` | 1.2 mm, 8000, 24 | §3: gradient scale, rotations, poses refined (half of them by S when O is computed) |
| `nms_mm`, `nms_deg` | 3 mm, 20° | §3: poses closer in both count as one |
| `sigmas_mm`, `iters`, `lam`, `lr_mm` | 0.6, 0.4, 0.3 mm, 150, 2, 0.06 mm | §4: gradient scales of the passes, Adam iterations per pass, prior weight λ, step |

## Scope

The MRI crop must hold the whole block, and it may hold tissue beyond the block. The voxel sizes of both files are taken as
right. The right OCT spacing can be given with `--oct-spacing-um`, and a wrong MRI spacing must be corrected in its header.

§3 searches proper rotations only and every affine of §4 has a positive determinant, so the two file frames must show the
specimen with the same handedness. The array frame of a TIFF, an NPY or a NIfTI without sform or qform can be the mirror image
of the specimen. Such a file needs one axis flipped, for example in a NIfTI copy whose sform and qform reverse that axis.

Both thresholds of the OCT specimen mask take the tallest histogram mode to be the specimen's. The specimen should therefore be
the larger part of the measured OCT, as in a block imaged with a margin of medium around it. Otherwise a mask file replaces the
specimen mask (`--oct-mask`), and the OCT file itself can be that mask file when it is exactly zero outside the tissue. The MRI
foreground is the voxels above a threshold, so a medium in the MRI must be darker than the tissue. Otherwise a mask file
replaces the foreground (`--mri-mask`).

`oct2mri.lta` and `oct2mri_itk.txt`, the affine of §4 written for FreeSurfer and ITK, refer to the world octreg read. They apply
to NIfTI files whose sform and qform, where set, hold that world, as octreg's outputs `oct_in_mri.nii.gz` and
`mri_in_oct.nii.gz` do. A TIFF, an NPY, a NIfTI without sform or qform and an OCT given `--oct-spacing-um` need a NIfTI copy
with that world as its sform and qform.
