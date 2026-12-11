"""The registered volume and, for every slab, its placement as an ITK displacement field, both as NIfTI.

Voxel (i, j, k) of a slab file, unplaced, lies at world (i vx, j vy, -k vz) mm. The common-frame point (X, Y, Z), in
working voxels of w mm, lies at (X w + (w - vx) / 2, Y w + (w - vy) / 2, -Z w - (w - vz) / 2).
"""
import os

import nibabel as nib
import numpy as np
from scipy.ndimage import distance_transform_edt

from . import compose


def _nifti(a, aff):
    img = nib.Nifti1Image(a, aff)
    img.header.set_xyzt_units("mm")
    img.set_sform(aff, 1)
    img.set_qform(aff, 1)
    return img


def _affine(block, z0):
    """Affine of a volume at the voxel of the slab files, with plane 0 beginning at common working plane z0."""
    vz, vy, vx = block.res_mm
    aff = np.diag([vx, vy, -vz, 1.0])
    aff[:3, 3] = -block.pad * block.vox, -block.pad * block.vox, -z0 * block.vox
    return aff


def slab_affine(block):
    """Affine from voxel (x, y, depth) of a slab file to the world in which the warps place it."""
    vz, vy, vx = block.res_mm
    return np.diag([vx, vy, -vz, 1.0])


def name(block):
    """registered_<voxel>um, from the voxel of the slab files (x, y, depth)."""
    um = [f"{v * 1000:g}" for v in block.res_mm[::-1]]
    return f"registered_{um[0] if len(set(um)) == 1 else 'x'.join(um)}um"


def save_volume(block, vol, z0, path, src):
    """Write vol (Z, Y, X) at the voxel of the slab files to path as NIfTI (X, Y, Z), and the source map src next to it."""
    aff = _affine(block, z0)
    nib.save(_nifti(np.transpose(np.asarray(vol, np.float32), (2, 1, 0)), aff), path)
    stem, ext = path.rsplit(".nii", 1)
    nib.save(_nifti(np.transpose(np.asarray(src, np.int16), (2, 1, 0)), aff), f"{stem}_source.nii{ext}")


def save_warps(block, sol, lay, out, z0, shape, device):
    """Write the placement of every slab NNN as an ITK displacement field (LPS mm) to out/warps/slab_NNN.nii.gz.

    The field lies on the in-plane grid of the registered volume of shape (Z, Y, X), in two planes at its top and bottom.
    Pixels that no moved tile holds take the displacement of the nearest pixel a tile holds.
    """
    os.makedirs(f"{out}/warps", exist_ok=True)
    f = block.factor[1]
    nz, ny, nx = shape
    aff = _affine(block, z0)
    aff[2, 2] = -max(nz - 1, 1) * block.res_mm[0]
    Y, X = (np.mgrid[0:ny, 0:nx] + 0.5) / f - 0.5 - block.pad                # working pixels, as compose places them
    for s in sol["slabs"]:
        y, x, cell, zo = (v.cpu().numpy() for v in compose.inverse_map(block, sol, lay, s, ny, nx, 1 / f, device))
        d = np.stack([X - x, Y - y, zo]) * block.vox                   # (L, P, S) mm: RAS (x - X, y - Y, zo)
        iy, ix = distance_transform_edt(cell < 0, return_distances=False, return_indices=True)
        d = d[:, iy, ix].transpose(2, 1, 0)[:, :, None, None]
        img = _nifti(np.repeat(d, 2, axis=2).astype(np.float32), aff)
        img.header.set_intent("vector")
        nib.save(img, f"{out}/warps/slab_{s:03d}.nii.gz")
