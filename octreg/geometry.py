"""Grids, rotations, world-space sampling and separable Gaussian filtering."""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage
from scipy.spatial.transform import Rotation

from . import io

CHUNK = 1 << 22                                  # destination voxels per resample_to chunk, memory only


def mm6(x) -> float:
    """A length to 6 significant digits, dropping float32 header noise."""
    return float(f"{x:.6g}")


def rotations(n) -> np.ndarray:
    """n Super-Fibonacci rotation matrices [n, 3, 3], a deterministic near-uniform set on SO(3) (Alexa, CVPR 2022)."""
    s = np.arange(n) + 0.5
    phi, psi = np.sqrt(2.0), 1.533751168755204288118041
    r, R_ = np.sqrt(s / n), np.sqrt(1.0 - s / n)
    a, b = 2 * np.pi * s / phi, 2 * np.pi * s / psi
    q = np.stack([r * np.sin(a), r * np.cos(a), R_ * np.sin(b), R_ * np.cos(b)], 1)        # (x, y, z, w)
    return Rotation.from_quat(q).as_matrix()


def box(affine, shape):
    """World centre and bounding-sphere radius (mm) of the voxel centres of a grid."""
    ijk = np.array([[i, j, k] for i in (0, shape[0] - 1) for j in (0, shape[1] - 1) for k in (0, shape[2] - 1)], float)
    xyz = apply_affine(np.asarray(affine, float), ijk)
    return xyz.mean(0), float(np.linalg.norm(xyz - xyz.mean(0), axis=1).max())


def apply_affine(T, pts):
    """T [4, 4] applied to points [..., 3], numpy or torch as pts."""
    if isinstance(pts, torch.Tensor):
        T = torch.as_tensor(T, dtype=pts.dtype, device=pts.device)
        return pts @ T[:3, :3].T + T[:3, 3]
    T = np.asarray(T, float)
    return np.asarray(pts) @ T[:3, :3].T + T[:3, 3]


def resample_iso(vol: io.Volume, level_mm, binary=False):
    """vol on an isotropic grid of spacing level_mm along its axes, as (float32 [d, h, w], affine).

    The volume is read one plane at a time, averaged over blocks of whole voxels and interpolated linearly. With binary,
    the indicator voxel > 0 is averaged instead of the values.
    """
    planes = ((k, p > 0) for k, p in io.iter_planes(vol)) if binary else io.iter_planes(vol)
    return _iso(planes, vol.shape, vol.affine, level_mm)


def pool_iso(arr, affine, level_mm):
    """As resample_iso, for an in-memory array [D, H, W] on the grid `affine`."""
    arr = np.asarray(arr)
    return _iso(((k, arr[:, :, k]) for k in range(arr.shape[2])), arr.shape, affine, level_mm)


def _iso(planes, shape, affine, level_mm):
    A = np.asarray(affine, float)
    sp = np.linalg.norm(A[:3, :3], axis=0)
    spg = np.array([mm6(s) for s in sp])                                       # grid arithmetic ignores float32 header noise
    k = np.maximum(1, np.rint(np.round(level_mm / spg, 9))).astype(int)       # round half to even
    n = np.array(shape[:3]) // k
    step = level_mm / (spg * k)                                                # output step in pooled voxels
    N = np.floor(np.round(n / step, 9)).astype(int)
    if N.min() < 2:
        raise ValueError(f"volume {tuple(shape)} with spacing {sp} mm has fewer than 2 voxels per axis at {level_mm} mm")
    A_out = A.copy()
    A_out[:3, 3] += A[:3, :3] @ ((k - 1) / 2.0)                                # first sample at the first block centre
    A_out[:3, :3] = A[:3, :3] / sp * level_mm
    taps = []
    for a in range(3):
        u = np.round(np.arange(N[a]) * step[a], 9)                             # exact weights for samples on a centre
        i0 = np.minimum(np.floor(u).astype(int), n[a] - 1)
        taps.append((i0, u - i0))
    out, stream = np.empty(N, np.float32), _pooled(planes, k, n)
    lo = hi = None
    have = -1                                                                  # hi holds pooled plane have, lo have - 1
    for m, (q, f) in enumerate(zip(*taps[2])):
        while have < min(q + 1, n[2] - 1):
            lo, hi, have = hi, next(stream), have + 1
        plane = lo * (1 - f) + hi * f if have > q else hi * (1 - f)            # past the last pooled plane, blend with 0
        out[:, :, m] = _lin(_lin(plane, 0, *taps[0]), 1, *taps[1])
    return out, A_out


def _pooled(planes, k, n):
    """Box means, float64 [n0, n1], of each run of k[2] planes of the (index, plane [D, H]) stream."""
    acc = 0.0
    for q, plane in planes:
        acc = acc + np.asarray(plane[:n[0] * k[0], :n[1] * k[1]], np.float64).reshape(n[0], k[0], n[1], k[1]).sum((1, 3))
        if q % k[2] == k[2] - 1:
            yield acc / k.prod()
            acc = 0.0


def _lin(x, axis, i0, f):
    """Linear interpolation of the 2-D x along axis at i0 + f, zero beyond the last voxel."""
    if len(i0) == x.shape[axis] and not f.any():
        return x
    x = np.concatenate([x, np.zeros_like(x.take([0], axis))], axis)
    f = f.reshape((-1, 1) if axis == 0 else (1, -1))
    return x.take(i0, axis) * (1 - f) + x.take(i0 + 1, axis) * f


def sample_world(field, affine, pts):
    """Trilinear samples [C, ...] of field [C, D, H, W] (voxel -> world affine) at world points [..., 3], 0 outside."""
    C, D, H, W = field.shape
    Ainv = torch.as_tensor(np.linalg.inv(np.asarray(affine, float)), dtype=pts.dtype, device=pts.device)
    ijk = pts @ Ainv[:3, :3].T + Ainv[:3, 3]
    size = torch.tensor([D - 1, H - 1, W - 1], dtype=pts.dtype, device=pts.device)
    # grid_sample takes (x, y, z) = (W, H, D)
    grid = (ijk / size * 2 - 1)[..., [2, 1, 0]].reshape(1, 1, 1, -1, 3).to(field.dtype)
    out = F.grid_sample(field[None], grid, mode="bilinear", padding_mode="zeros", align_corners=True)
    return out.reshape(C, *pts.shape[:-1])


def resample_to(arr, affine_src, shape_dst, affine_dst, T_dst_world_to_src_world):
    """Trilinear resampling of arr (affine_src) onto the grid (shape_dst, affine_dst) through T, float32, 0 outside."""
    src = np.asarray(arr)
    A_d = np.asarray(affine_dst, float)
    B = np.linalg.inv(np.asarray(affine_src, float)) @ np.asarray(T_dst_world_to_src_world, float)   # dst world -> src voxel
    M = B @ A_d                                                                                # dst voxel -> src voxel
    shape = tuple(int(s) for s in shape_dst)
    out = np.zeros(shape, np.float32)
    jk = np.stack(np.meshgrid(np.arange(shape[1]), np.arange(shape[2]), indexing="ij"), 0).reshape(2, -1).astype(float)
    step = max(1, CHUNK // jk.shape[1])
    for i0 in range(0, shape[0], step):
        i = np.repeat(np.arange(i0, min(shape[0], i0 + step), dtype=float), jk.shape[1])
        c = M[:3, :1] * i + np.tile(M[:3, 1:3] @ jk + M[:3, 3:], len(i) // jk.shape[1])
        out[i0:i0 + len(i) // jk.shape[1]] = ndimage.map_coordinates(src, c, output=np.float32, order=1, mode="grid-constant",
                                                                     cval=0).reshape(-1, shape[1], shape[2])
    return out


def gauss_1d(sigma_vox, order, device):
    """1-D Gaussian of sigma_vox voxels, or its first derivative scaled to be exact on a ramp."""
    r = int(math.ceil(4 * sigma_vox))
    x = torch.arange(-r, r + 1, dtype=torch.float32, device=device)
    g = torch.exp(-0.5 * (x / sigma_vox) ** 2)
    g = g / g.sum()
    if order == 0:
        return g
    d = x * g                                          # -G'(x) up to a factor, since conv3d correlates
    return d / (x * d).sum()


def filter_sep(vol, sigma_vox, orders):
    """Separable Gaussian filter of vol [D, H, W] (torch) with derivative order 0 or 1 per axis, zero padded."""
    out = vol[None, None]
    for ax in range(3):
        k = gauss_1d(sigma_vox, orders[ax], vol.device)
        shape = [1, 1, 1, 1, 1]
        shape[2 + ax] = len(k)
        pad = [0, 0, 0, 0, 0, 0]
        pad[2 * (2 - ax)] = pad[2 * (2 - ax) + 1] = len(k) // 2        # F.pad lists the last axis first
        out = F.conv3d(F.pad(out, pad), k.reshape(shape))
    return out[0, 0]


def nc_gradient(xm, m, sigma_vox):
    """Gradient [3, D, H, W] in array axes of the normalised convolution G(x m) / G(m), zero outside the mask m.

    xm is x already multiplied by m, and G is a Gaussian of sigma_vox voxels.
    """
    num, den = filter_sep(xm, sigma_vox, (0, 0, 0)), filter_sep(m, sigma_vox, (0, 0, 0)).clamp(min=1e-3)
    return torch.stack([(filter_sep(xm, sigma_vox, o) * den - num * filter_sep(m, sigma_vox, o)) / (den * den)
                        for o in ((1, 0, 0), (0, 1, 0), (0, 0, 1))]) * m
