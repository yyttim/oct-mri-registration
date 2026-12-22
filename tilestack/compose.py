"""The registered volume and its source map (docs/TILESTACK.md, Volume).

Cut surfaces and depth limits are on the working grid, like the placement, and coverage and values on the slab files.
"""
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as Fnn
from scipy.ndimage import distance_transform_edt

from . import data
from .solve import Spline, b3, displacement

PAD_MM = 0.64                                          # in-plane padding around the slab files, at least
BELOW = 1000                                           # added to the slab number in the source map below deep_mm
CHUNK = 16                                             # output planes resampled at a time, memory only


@dataclass(frozen=True)
class Grid:
    """The grid of the registered volume."""
    pad: int                       # in-plane padding around the slab files, working pixels
    z0: int                        # common working plane at which plane 0 begins
    shape: tuple                   # (z, y, x)


def grid(block, sol, lay):
    """The grid that holds every slab where sol places it."""
    fz, f, _ = block.factor
    yy, xx = (v.ravel().astype(float) for v in np.mgrid[0:block.ny:16, 0:block.nx:16])   # the placement on a 16 px grid
    reach, lo, hi = 0.0, np.inf, -np.inf
    for s in sol["slabs"]:
        surf, valid = data.geometry(block, s)
        u, v, w = displacement(block, sol, lay, s, xx, yy)
        reach = max(reach, float(np.abs(u).max()), float(np.abs(v).max()))
        w = w[valid[::16, ::16].ravel()]
        # depth range, wider than the planes written: from the slab's shallowest surface pixel (1 outside the coverage
        # mask) to the end of its window, with planes to spare for the placement between the 16 px samples
        lo = min(lo, float(w.min()) + float(surf.min()) - 4)
        hi = max(hi, float(w.max()) + block.windows[s].nz + 3)
    pad, z0 = max(int(round(PAD_MM / block.vox)), int(np.ceil(reach)) + 2), int(np.floor(lo))
    return Grid(pad, z0, (int(np.ceil((np.ceil(hi) - z0) * fz)), *(n + 2 * pad * f for n in block.size)))


def _spline(spl, c, y, x):
    """solve.Spline spl in torch: the B-spline with control values c (gy, gx) at unplaced points y, x in working pixels."""
    fy, fx = y.clamp(0, spl.ny - 1e-3) / spl.G, x.clamp(0, spl.nx - 1e-3) / spl.G
    jy, jx = fy.floor().long(), fx.floor().long()
    out = torch.zeros_like(y)
    for a, wy in enumerate(b3(fy - jy)):
        for b, wx in enumerate(b3(fx - jx)):
            out += wy * wx * c[jy + a, jx + b]
    return out


def _sample(a, *at, padding_mode="border"):
    """The tensor a, linearly interpolated at fractional indices: one array per axis of a, broadcast together."""
    g = torch.broadcast_tensors(*(v / (n - 1) * 2 - 1 for v, n in zip(at, a.shape)))
    g = torch.stack(g[::-1], -1)[None]                               # grid_sample takes x first, from -1 to 1
    return Fnn.grid_sample(a[None, None], g, padding_mode=padding_mode, align_corners=True)[0, 0]


def inverse_map(block, sol, lay, s, g, device):
    """The point of slab s placed at each in-plane pixel of the grid g.

    Returns torch (y, x) arrays on device: py, px in working pixels, the moved tile that holds the point farthest from
    its seams and the depth offset zo in working planes. A pixel that no tile holds takes the displacement of the nearest
    pixel that one holds and, within 1.5 working pixels of it, its tile, so that tiles that move apart by a pixel leave
    no slit. Farther away the tile is -1.
    """
    k = sol["slabs"].index(s)
    a = sol["shift"][k]
    Li = torch.tensor(np.linalg.inv(lay.A), dtype=torch.float32, device=device)
    E = torch.tensor(sol["tiles"][k], dtype=torch.float32, device=device)            # (n, 3)
    ok_grid = torch.zeros((lay.rows + 2, lay.cols + 2), dtype=torch.bool, device=device)    # present tiles, padded
    ok_grid[1:-1, 1:-1] = torch.as_tensor(lay.present(s), device=device)
    cmap = torch.as_tensor(lay.cellmap(s), device=device)
    Y, X = ((torch.arange(n, device=device).float() + 0.5) / block.factor[1] - 0.5 - g.pad for n in g.shape[1:])
    Y, X = torch.meshgrid(Y, X, indexing="ij")
    # the in-plane field sampled on a 16 px lattice, bilinear in between
    GY, GX = np.mgrid[0:block.ny + 16:16, 0:block.nx + 16:16]
    spl = Spline(sol["G"], block.ny, block.nx)
    idx, w = spl.weights(GY.ravel(), GX.ravel())
    Fd = torch.tensor(np.stack([(sol["field"][k, i][idx] * w).sum(1).reshape(GY.shape) for i in range(2)]),
                      dtype=torch.float32, device=device)

    def field(p):
        return torch.stack([_sample(c, p[1] / 16, p[0] / 16) for c in Fd])

    def lattice(p):
        c = torch.stack([p[0] - lay.X0 - lay.W / 2, p[1] - lay.Y0 - lay.H / 2])
        ji = torch.einsum("ab,bhw->ahw", Li, c)
        return ji[1], ji[0]

    # Tile n places slab point p at X = p + shift + e[n] + field(p), inverted here by fixed-point iteration: first
    # without e[n] to find the lattice cell, then with the tile of each of the 3 x 3 cells around it. A tile counts
    # where Layout.cell gives it at the point found; the one farthest from its sides shared with a present tile wins.
    q = torch.stack([X - a[0], Y - a[1]])
    p0 = q
    for _ in range(3):
        p0 = q - field(p0)
    i0, j0 = (torch.round(v).long().clamp(0, n - 1) for v, n in zip(lattice(p0), (lay.rows, lay.cols)))
    best, cell = torch.full_like(X, -1e9), torch.full(X.shape, -1, dtype=torch.long, device=device)
    py, px = Y, X
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            ii, jj = (i0 + di).clamp(0, lay.rows - 1), (j0 + dj).clamp(0, lay.cols - 1)
            kc = ii * lay.cols + jj
            e = E[kc, :2].permute(2, 0, 1)
            p = p0
            for _ in range(3):
                p = q - e - field(p)
            fi, fj = lattice(p)
            ci, cj = torch.round(fi).long().clamp(0, lay.rows - 1), torch.round(fj).long().clamp(0, lay.cols - 1)
            # how far the point lies towards each of the four neighbour tiles, 0 where the slab has none
            d = torch.stack([ii - fi, fi - ii, jj - fj, fj - jj])
            d *= torch.stack([ok_grid[ii, jj + 1], ok_grid[ii + 2, jj + 1], ok_grid[ii + 1, jj], ok_grid[ii + 1, jj + 2]])
            margin = 0.5 - d.amax(0)
            take = (cmap[ci, cj] == kc) & (margin > best)
            best, cell = torch.where(take, margin, best), torch.where(take, kc, cell)
            px, py = torch.where(take, p[0], px), torch.where(take, p[1], py)
    zo = a[2] + E[torch.clamp(cell, min=0), 2]
    c = torch.tensor(sol["field"][k, 2].reshape(spl.gy, spl.gx), dtype=torch.float32, device=device)
    zo = zo + _spline(spl, c, py, px)
    far, (iy, ix) = distance_transform_edt((cell < 0).cpu().numpy(), return_indices=True)
    py, px, zo = Y + (py - Y)[iy, ix], X + (px - X)[iy, ix], zo[iy, ix]
    return py, px, torch.where(torch.as_tensor(far < 1.5 * block.factor[1], device=device), cell[iy, ix], -1), zo


def compose(block, sol, lay, g, vol_path, src_path, device):
    """The registered volume on the grid g and its source map, written to the .npy files vol_path and src_path.

    vol is float32 mu_s, 0 at voxels no slab covers, and src int16, -1 there.
    """
    fz, f, _ = block.factor
    vol = np.lib.format.open_memmap(vol_path, "w+", np.float32, g.shape)
    src = np.lib.format.open_memmap(src_path, "w+", np.int16, g.shape)
    src[:] = -1
    for s in sol["slabs"]:                                           # newer slabs overwrite older ones
        win = block.windows[s]
        Mt = torch.from_numpy(data.load(block, s)).to(device)
        surf, valid = data.geometry(block, s)
        iy, ix = distance_transform_edt(~valid, return_distances=False, return_indices=True)
        St = torch.from_numpy(surf[iy, ix]).float().to(device)     # outside the coverage mask, the nearest covered surface
        Vt = (Mt.amax(0) > 0).float()                                  # coverage mask
        y, x, cell, zo = inverse_map(block, sol, lay, s, g, device)    # unplaced points in working pixels
        yf, xf = (y + 0.5) * f - 0.5, (x + 0.5) * f - 0.5              # the same points in pixels of the file
        surf_s = _sample(St, y, x)
        val_s = (_sample(Vt, yf, xf, padding_mode="zeros") > 0.99) & (cell >= 0)
        first = max(int(np.floor(float((zo + surf_s)[val_s].min()))) - g.z0, 0)       # working planes of the grid
        last = int(np.ceil(float(zo[val_s].max()))) + win.deep_a + 2 - g.z0             # + 2: planes to spare
        end = min(int(np.ceil(last * fz)), g.shape[0])
        for i0 in range(int(first * fz), end, CHUNK):
            i = torch.arange(i0, min(i0 + CHUNK, end), device=device).float()
            rz = (g.z0 + (i + 0.5) / fz - 0.5)[:, None, None] - zo[None]   # unplaced working plane of every output plane
            val = _sample(Mt, rz * win.ratio + (win.ratio - 1) / 2, yf, xf)
            ok = (val_s[None] & (rz - surf_s[None] >= block.margin) & (rz <= win.deep_a)).cpu().numpy()
            i1 = i0 + len(i)
            vol[i0:i1][ok] = val.cpu().numpy()[ok]
            src[i0:i1][ok] = (s + BELOW * (rz > win.deep)).to(torch.int16).cpu().numpy()[ok]
        del Mt
        torch.cuda.empty_cache()
    return vol, src
