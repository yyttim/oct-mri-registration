"""Joint placement of all slabs and their mosaic tiles from the matches (docs/TILESTACK.md, Placement).

The placement is fitted once in-plane and once in depth, by iteratively reweighted least squares with a Huber loss and
L1 penalties. The mean translation of the slabs is held at zero, and a ridge on the field's control values settles the
deformation all slabs share.
"""
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu

FIELD_MM = 2.56                 # control spacing of the field
HUBER_MM = 0.005                # threshold of the Huber loss
EPS_MM = 0.001                  # smoothing of the L1 penalties
# L1 weights on the tiles and between neighbouring tiles, which solve divides by the working voxel in mm to keep their
# balance with the squared residuals in pixels at any voxel
LAM_TILE = 0.0006
LAM_FUSE = 0.015
LAM_FIELD = 0.1                 # ridge on the field's control values
ITERS = 60                      # reweighting rounds, at most
TOL = 0.01                      # stop when no unknown moves more than this between rounds, pixels and planes


def _b3(u):
    """The four cubic B-spline weights at u in [0, 1), for numpy arrays and torch tensors."""
    u2, u3 = u * u, u * u * u
    return (1 - u) ** 3 / 6, (3 * u3 - 6 * u2 + 4) / 6, (-3 * u3 + 3 * u2 + 3 * u + 1) / 6, u3 / 6


class Spline:
    """Cubic B-spline over a working grid of ny x nx pixels with control spacing G pixels (Rueckert et al., 1999)."""

    def __init__(self, G, ny, nx):
        self.G, self.ny, self.nx = G, ny, nx
        self.gy, self.gx = int(np.ceil(ny / G)) + 3, int(np.ceil(nx / G)) + 3
        self.n = self.gy * self.gx

    def weights(self, y, x):
        """Indices and weights, both (N, 16), of the control values acting at points y, x in working pixels."""
        fy, fx = np.clip(y, 0, self.ny - 1e-3) / self.G, np.clip(x, 0, self.nx - 1e-3) / self.G
        jy, jx = np.floor(fy).astype(int), np.floor(fx).astype(int)
        by, bx = np.stack(_b3(fy - jy), -1), np.stack(_b3(fx - jx), -1)
        idx = ((jy[:, None] + np.arange(4))[:, :, None] * self.gx + (jx[:, None] + np.arange(4))[:, None, :]).reshape(-1, 16)
        return idx, (by[:, :, None] * bx[:, None, :]).reshape(-1, 16)


def _design(m, lay, slabs, spl):
    """Design matrix shared by the three axes, and the right-hand sides.

    Columns per slab: the translation, the tiles, the field. A row says that slab t's displacement at B minus slab s's
    at A equals A minus B, so that both ends land on the same point.
    """
    kof = {s: i for i, s in enumerate(slabs)}
    K, n = len(slabs), lay.n
    per = 1 + n + spl.n
    R, C, V = [], [], []
    off = 0
    for c in m:
        N = len(c["xB"])
        r = np.arange(off, off + N)
        for k, x, y, sg in ((kof[int(c["t"])], c["xB"], c["yB"], 1.0), (kof[int(c["s"])], c["xA"], c["yA"], -1.0)):
            cell = lay.cell(x, y, slabs[k])
            base = k * per
            R += [r, r]
            C += [np.full(N, base), base + 1 + cell]
            V += [np.full(N, sg), np.full(N, sg)]
            idx, w = spl.weights(y, x)
            R.append(np.repeat(r, 16))
            C.append((base + 1 + n + idx).ravel())
            V.append(sg * w.ravel())
        off += N
    cat = np.concatenate
    A = sp.csr_matrix((cat(V), (cat(R), cat(C))), shape=(off, K * per))
    b = [cat([c[f"{a}A"] - c[f"{a}B"] for c in m]) for a in "xyz"]
    return A, b, per


def _mean_zero(cols, size):
    """Quadratic penalty 1e6 (sum over the columns cols)^2, which holds their mean at zero."""
    r, c = np.repeat(cols, len(cols)), np.tile(cols, len(cols))
    return sp.csr_matrix((np.full(len(r), 1e6), (r, c)), shape=(size, size))


def _huber(r, h):
    return np.where(r <= h, 1.0, h / np.maximum(r, 1e-9))


def solve(block, m, lay, lam_tile=LAM_TILE, lam_fuse=LAM_FUSE, lam_field=LAM_FIELD):
    """Placement of the slabs of block and their tiles that fits the matches m.

    m: correspondence sets, dicts with zA, yA, xA, zB, yB, xB, s, t in pixels and planes. Returns slabs, shift (K, 3),
    tiles (K, n, 3), field (K, 3, control values) and its control spacing G in pixels, along x, y and depth.
    """
    slabs = list(block.slabs)
    K, n = len(slabs), lay.n
    if lam_field <= 0:
        raise ValueError("the field needs its ridge, lam_field > 0")
    huber, eps = round(HUBER_MM / block.vox, 6), round(EPS_MM / block.vox, 6)
    lam_tile, lam_fuse = round(lam_tile / block.vox, 6), round(lam_fuse / block.vox, 6)
    spl = Spline(int(round(FIELD_MM / block.vox)), block.ny, block.nx)
    A, (bx, by, bz), per = _design(m, lay, slabs, spl)
    tcol = np.concatenate([k * per + 1 + np.arange(n) for k in range(K)])
    reg = np.full(K * per, 1e-6)
    for k in range(K):
        reg[k * per + 1 + n: (k + 1) * per] = lam_field
    mean0 = _mean_zero(np.arange(K) * per, K * per)
    fr, fc, fv = [], [], []                             # neighbour differences of tile translations
    for k, s in enumerate(slabs):
        present = set(lay.exists[s])
        for t in sorted(present):
            for d in [lay.cols] + ([1] if (t + 1) % lay.cols else []):
                if t + d in present:
                    r = len(fr) // 2
                    fr += [r, r]
                    fc += [t + k * n, t + d + k * n]
                    fv += [1.0, -1.0]
    nf = len(fr) // 2
    Dt = sp.csr_matrix((fv, (fr, fc)), shape=(nf, K * n))
    D = (Dt @ sp.csr_matrix((np.ones(K * n), (np.arange(K * n), tcol)), shape=(K * n, K * per))).tocsr()

    def step(w, l, f, rhs):
        """Reweighted least squares with Huber weights w and L1 weights l (tiles) and f (neighbours), per right-hand side."""
        diag = reg.copy()
        diag[tcol] += l
        M = A.T @ sp.diags(w) @ A + mean0 + sp.diags(diag) + D.T @ sp.diags(f) @ D
        lu = splu(M.tocsc())
        return [lu.solve(A.T @ (w * b)) for b in rhs]

    w_xy, w_z = np.ones(A.shape[0]), np.ones(A.shape[0])        # _xy: the in-plane problem, x and y together; _z: depth
    l_xy = np.full(K * n, lam_tile / eps)
    l_z = l_xy.copy()
    f_xy = np.full(nf, lam_fuse / eps)
    f_z = f_xy.copy()
    prev = None
    for _ in range(ITERS):
        px, py = step(w_xy, l_xy, f_xy, (bx, by))
        pz, = step(w_z, l_z, f_z, (bz,))
        w_xy = _huber(np.hypot(A @ px - bx, A @ py - by), huber)
        w_z = _huber(np.abs(A @ pz - bz), huber)
        l_xy = lam_tile / (np.hypot(px[tcol], py[tcol]) + eps)
        l_z = lam_tile / (np.abs(pz[tcol]) + eps)
        f_xy = lam_fuse / (np.hypot(D @ px, D @ py) + eps)
        f_z = lam_fuse / (np.abs(D @ pz) + eps)
        cur = np.r_[px, py, pz]
        if prev is not None and np.abs(cur - prev).max() < TOL:
            break
        prev = cur
    P = np.stack([px.reshape(K, per), py.reshape(K, per), pz.reshape(K, per)], 1)  # (K, 3, per)
    return dict(slabs=slabs, shift=P[:, :, 0], field=P[:, :, 1 + n:], G=spl.G, tiles=np.transpose(P[:, :, 1:1 + n], (0, 2, 1)))


def displacement(block, sol, lay, s, x, y):
    """Displacement (u, v, w) of unplaced points (x, y) of slab s: u, v in pixels and the depth offset w in planes."""
    k = sol["slabs"].index(s)
    x, y = np.asarray(x, float), np.asarray(y, float)
    e = sol["tiles"][k][lay.cell(x, y, s)]
    idx, w = Spline(sol["G"], block.ny, block.nx).weights(y.ravel(), x.ravel())
    return [sol["shift"][k, i] + e[..., i] + (sol["field"][k, i][idx] * w).sum(1).reshape(x.shape) for i in range(3)]


def residuals(block, sol, lay, c):
    """Common-frame mismatch (B minus A) of a correspondence set: x, y in pixels, z in planes."""
    uB, vB, wB = displacement(block, sol, lay, int(c["t"]), c["xB"], c["yB"])
    uA, vA, wA = displacement(block, sol, lay, int(c["s"]), c["xA"], c["yA"])
    return c["xB"] + uB - c["xA"] - uA, c["yB"] + vB - c["yA"] - vA, c["zB"] + wB - c["zA"] - wA
