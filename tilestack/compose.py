"""The registered volume at the voxel of the slab files and its source map (docs/TILESTACK.md, Volume).

Cut surfaces and depth limits are on the working grid, like the placement, and coverage and values on the slab files.
"""
import numpy as np
import torch
import torch.nn.functional as Fnn
from scipy.ndimage import distance_transform_edt

from . import data
from .solve import Spline, displacement

dev = "cuda"
BELOW = 1000                                           # added to the slab number in the source map below deep_mm


def _spline(c, y, x, G):
    """solve.Spline in torch: the B-spline with control values c (gy, gx) at unplaced points y, x in working pixels."""
    fy, fx = y.clamp(0, data.NY - 1e-3) / G, x.clamp(0, data.NX - 1e-3) / G
    jy, jx = fy.floor().long(), fx.floor().long()
    out = torch.zeros_like(y)
    for a, wy in enumerate(_b3(fy - jy)):
        for b, wx in enumerate(_b3(fx - jx)):
            out += wy * wx * c[jy + a, jx + b]
    return out


def _b3(u):
    u2, u3 = u * u, u * u * u
    return ((1 - u) ** 3 / 6, (3 * u3 - 6 * u2 + 4) / 6, (-3 * u3 + 3 * u2 + 3 * u + 1) / 6, u3 / 6)


def inverse_map(sol, lay, s, ny, nx, scale):
    """The point of slab s placed at each output pixel, an output pixel being scale working pixels.

    Returns torch (ny, nx) arrays: py, px in working pixels, the moved tile that holds the point farthest from its seams
    (-1 where none does) and the depth offset zo in working planes.
    """
    k = sol["slabs"].index(s)
    a = sol["shift"][k]
    t0 = torch.tensor([a[0], a[1]], dtype=torch.float32, device=dev)
    Li = torch.tensor(np.linalg.inv(lay._A), dtype=torch.float32, device=dev)
    E = torch.tensor(sol["tiles"][k], dtype=torch.float32, device=dev)            # (n, 3)
    ok_grid = torch.zeros((lay.rows + 2, lay.cols + 2), dtype=torch.bool, device=dev)    # present tiles, padded
    ok_grid[1:-1, 1:-1] = torch.as_tensor(lay.present(s), device=dev)
    cmap = torch.as_tensor(lay.cellmap(s), device=dev)
    Y = (torch.arange(ny, device=dev).float() + 0.5) * scale - 0.5 - data.PAD
    X = (torch.arange(nx, device=dev).float() + 0.5) * scale - 0.5 - data.PAD
    Y, X = torch.meshgrid(Y, X, indexing="ij")
    # the in-plane field sampled on a 16 px lattice, bilinear in between
    gy, gx = np.arange(0, data.NY + 16, 16.0), np.arange(0, data.NX + 16, 16.0)
    GY, GX = np.meshgrid(gy, gx, indexing="ij")
    spl = Spline(sol["G"])
    idx, w = spl.weights(GY.ravel(), GX.ravel())
    Fd = torch.tensor(np.stack([(sol["field"][k, i][idx] * w).sum(1).reshape(GY.shape) for i in range(2)]),
                      dtype=torch.float32, device=dev)

    def field(px, py):
        g = torch.stack([px / (gx[-1]) * 2 - 1, py / (gy[-1]) * 2 - 1], -1)[None]
        return Fnn.grid_sample(Fd[None], g, align_corners=True, padding_mode="border")[0]

    def lattice(p):
        c = torch.stack([p[0] - lay.X0 - lay.W / 2, p[1] - lay.Y0 - lay.H / 2])
        ji = torch.einsum("ab,bhw->ahw", Li, c)
        return ji[1], ji[0]
    # Tile n places slab point p at X = p + shift + e[n] + field(p), inverted here by fixed-point iteration: first
    # without e[n] to find the lattice cell, then with the tile of each of the 3 x 3 cells around it. A tile counts
    # where Layout.cell gives it at the point found; the one farthest from its sides shared with a present tile wins.
    q = torch.stack([X - t0[0], Y - t0[1]])
    p0 = q
    for _ in range(3):
        p0 = q - field(p0[0], p0[1])
    i0, j0 = (torch.round(v) for v in lattice(p0))
    best = torch.full_like(X, -1e9); cell = torch.full(X.shape, -1, dtype=torch.long, device=dev)
    py, px = Y.clone(), X.clone()
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            ii = (i0 + di).long(); jj = (j0 + dj).long()
            inside = (ii >= 0) & (ii < lay.rows) & (jj >= 0) & (jj < lay.cols)
            ic, jc = ii.clamp(0, lay.rows - 1), jj.clamp(0, lay.cols - 1)
            ok = inside & ok_grid[ic + 1, jc + 1]
            kc = torch.where(ok, ic * lay.cols + jc, torch.zeros_like(ii))
            e = E[kc][..., :2].permute(2, 0, 1)
            p = q - e - field(p0[0], p0[1])
            for _ in range(2):
                p = q - e - field(p[0], p[1])
            fi, fj = lattice(p)
            ci = torch.round(fi).long().clamp(0, lay.rows - 1); cj = torch.round(fj).long().clamp(0, lay.cols - 1)
            ok &= cmap[ci, cj] == kc
            dI = fi - ii; dJ = fj - jj                      # sides without a present neighbour tile are open
            dI = torch.where(~ok_grid[ic, jc + 1], torch.clamp(dI, min=0), dI)
            dI = torch.where(~ok_grid[ic + 2, jc + 1], torch.clamp(dI, max=0), dI)
            dJ = torch.where(~ok_grid[ic + 1, jc], torch.clamp(dJ, min=0), dJ)
            dJ = torch.where(~ok_grid[ic + 1, jc + 2], torch.clamp(dJ, max=0), dJ)
            margin = torch.where(ok, 0.5 - torch.maximum(dI.abs(), dJ.abs()), torch.full_like(dI, -1e9))
            take = margin > best
            best = torch.where(take, margin, best); cell = torch.where(take, kc, cell)
            px = torch.where(take, p[0], px); py = torch.where(take, p[1], py)
    zo = a[2] + E[torch.clamp(cell, min=0), 2]
    c = torch.tensor(sol["field"][k, 2].reshape(spl.gy, spl.gx), dtype=torch.float32, device=dev)
    zo = zo + _spline(c, py, px, sol["G"])
    return py, px, cell, zo


def compose(sol, lay, out_path):
    """The registered volume, written to the .npy file out_path, and its int16 source map.

    Returns (vol, z0, src). vol is float32 mu_s (Z, Y, X) at the voxel of the slab files, 0 at voxels no slab covers,
    and z0 the common working plane at which plane 0 begins.
    """
    slabs = sol["slabs"]
    fz, fy, fx = data.FACTOR
    nz_r, ny_r, nx_r = data.SHAPE
    yy, xx = (v.ravel().astype(float) for v in np.mgrid[0:data.NY:16, 0:data.NX:16])   # the placement on a 16 px grid
    reach, lo, hi = 0.0, np.inf, -np.inf
    for s in slabs:
        surf, valid = data.geometry(s)
        u, v, w = displacement(sol, lay, s, xx, yy)
        reach = max(reach, float(np.abs(u).max()), float(np.abs(v).max()))
        w = w[valid[::16, ::16].ravel()]
        lo = min(lo, float(w.min()) + float(surf.min()) - 4)      # planes to spare between the 16 px samples
        hi = max(hi, float(w.max()) + data.NP + 3)
    if reach >= data.PAD:
        raise RuntimeError(f"a slab moves {reach * data.VOX:.2f} mm in x or y, more than the volume's in-plane margin of "
                           f"{data.PAD * data.VOX:g} mm")
    ny, nx = ny_r + 2 * data.PAD * fy, nx_r + 2 * data.PAD * fx
    z0 = int(np.floor(lo)); NZ = int(np.ceil(hi)) - z0                 # working planes
    vol = np.lib.format.open_memmap(out_path, "w+", np.float32, (NZ * fz, ny, nx))
    src = np.full((NZ * fz, ny, nx), -1, np.int16)
    for s in slabs:                                                  # newer slabs overwrite older ones
        Mt = torch.from_numpy(data.load(s)).to(dev)
        surf, valid = data.geometry(s)
        iy, ix = distance_transform_edt(~valid, return_distances=False, return_indices=True)
        St = torch.from_numpy(surf[iy, ix]).float().to(dev)     # outside the coverage mask, the nearest covered surface
        Vt = (Mt[nz_r // 2] > 0).float()                                # coverage mask
        y, x, cell, zo = inverse_map(sol, lay, s, ny, nx, 1 / fy)      # unplaced points in working pixels
        g2 = torch.stack([x / (data.NX - 1) * 2 - 1, y / (data.NY - 1) * 2 - 1], -1)[None]
        gy = ((y + 0.5) * fy - 0.5) / (ny_r - 1) * 2 - 1               # the same points on the file's grid
        gx = ((x + 0.5) * fx - 0.5) / (nx_r - 1) * 2 - 1
        surf_s = Fnn.grid_sample(St[None, None], g2, align_corners=True, padding_mode="border")[0, 0]
        val_s = (Fnn.grid_sample(Vt[None, None], torch.stack([gx, gy], -1)[None], align_corners=True,
                                 padding_mode="zeros")[0, 0] > 0.99) & (cell >= 0)
        Zlo = int(np.floor(float((zo + surf_s)[val_s].min()))) if val_s.any() else z0
        Zhi = int(np.ceil(float(zo[val_s].max()))) + data.DEEP_A + 2 if val_s.any() else z0
        end = (min(Zhi, z0 + NZ) - z0) * fz
        for i0 in range((max(Zlo, z0) - z0) * fz, end, 16):
            i = torch.arange(i0, min(i0 + 16, end), device=dev).float()
            rz = (z0 + (i + 0.5) / fz - 0.5)[:, None, None] - zo[None]   # unplaced working plane of every output plane
            gz = (rz * fz + (fz - 1) / 2) / (nz_r - 1) * 2 - 1
            g3 = torch.stack([gx[None].expand_as(rz), gy[None].expand_as(rz), gz], -1)[None]
            val = Fnn.grid_sample(Mt[None, None], g3, align_corners=True, padding_mode="border")[0, 0]
            ok = (val_s[None] & (rz - surf_s[None] >= data.MARGIN) & (rz <= data.DEEP_A)).cpu().numpy()
            i1 = i0 + len(i)
            vol[i0:i1][ok] = val.cpu().numpy()[ok]
            src[i0:i1][ok] = (s + BELOW * (rz > data.DEEP)).to(torch.int16).cpu().numpy()[ok]
        del Mt
        torch.cuda.empty_cache()
    vol.flush()
    return vol, z0, src
