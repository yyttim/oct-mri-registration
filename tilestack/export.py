"""The registered volume and, for every slab, its placement as an ITK displacement field, both as NIfTI.

Voxel (i, j, k) of a slab file with voxel (vx, vy, vz) mm lies at (i vx, j vy, -k vz) mm in its own world. In the world of
the volume, with its voxel (vx, vy, vz), the common-frame point (X, Y, Z), in working voxels of w mm, lies at
(X w + (w - vx) / 2, Y w + (w - vy) / 2, -Z w - (w - vz) / 2).
"""
import os

import nibabel as nib
import numpy as np

from . import compose


def _nifti(a, aff):
    img = nib.Nifti1Image(a, aff)
    img.header.set_xyzt_units("mm")
    img.set_sform(aff, 1)
    img.set_qform(aff, 1)
    return img


def _affine(block, g):
    """Affine of the registered volume on the grid g."""
    vz, vy, vx = block.res_mm
    aff = np.diag([vx, vy, -vz, 1.0])
    aff[:3, 3] = -g.pad * block.vox, -g.pad * block.vox, -g.z0 * block.vox
    return aff


def name(block):
    """registered_<voxel>um, from the voxel of the volume (x, y, depth)."""
    um = [f"{v * 1000:g}" for v in block.res_mm[::-1]]
    return f"registered_{um[0] if len(set(um)) == 1 else 'x'.join(um)}um"


def save_volume(block, g, vol, src, path):
    """Write vol (Z, Y, X) on the grid g to path as NIfTI (X, Y, Z), and the source map src next to it."""
    aff = _affine(block, g)
    nib.save(_nifti(np.transpose(np.asarray(vol, np.float32), (2, 1, 0)), aff), path)
    stem, ext = path.rsplit(".nii", 1)
    nib.save(_nifti(np.transpose(np.asarray(src, np.int16), (2, 1, 0)), aff), f"{stem}_source.nii{ext}")


def save_warps(block, sol, lay, g, out, device):
    """Write the placement of every slab NNN as an ITK displacement field (LPS mm) to out/warps/slab_NNN.nii.gz.

    The field lies on the in-plane grid of g, in two planes at the top and bottom of the volume.
    """
    os.makedirs(f"{out}/warps", exist_ok=True)
    nz, ny, nx = g.shape
    aff = _affine(block, g)
    aff[2, 2] = -max(nz - 1, 1) * block.res_mm[0]
    Y, X = (np.mgrid[0:ny, 0:nx] + 0.5) / block.factor[1] - 0.5 - g.pad       # working pixels, as compose places them
    for s in sol["slabs"]:
        y, x, _, zo = (v.cpu().numpy() for v in compose.inverse_map(block, sol, lay, s, g, device))
        d = np.stack([X - x, Y - y, zo]) * block.vox                   # (L, P, S) mm: RAS (x - X, y - Y, zo)
        d[2] += (block.windows[s].res_mm - block.res_mm[0]) / 2        # the centres of the first planes, slab and volume
        d = d.transpose(2, 1, 0)[:, :, None, None]
        img = _nifti(np.repeat(d, 2, axis=2).astype(np.float32), aff)
        img.header.set_intent("vector")
        nib.save(img, f"{out}/warps/slab_{s:03d}.nii.gz")
