"""Joint placement of all slabs and their mosaic tiles from the matches (docs/TILESTACK.md, Placement).

The placement is fitted once in-plane and once in depth, by iteratively reweighted least squares with a Huber loss, L1
penalties on the tiles and a smoothness penalty on the change of the field from each slab to the next.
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
LAM_FIELD = 0.1                 # smoothness of the field's change from slab to slab
DRIFT = 10                      # slabs over which the weights of the field's running mean fall by a factor of e
ITERS = 60                      # reweighting rounds, at most
TOL = 0.01                      # stop when no unknown moves more than this between rounds, pixels and planes


class Spline:
    """Cubic B-spline with control spacing G pixels over the points (x, y) from lo to hi (Rueckert et al., 1999)."""

    def __init__(self, G, lo, hi):
        self.G, self.lo, self.hi = G, lo, hi
        self.gx, self.gy = (int(np.ceil((b - a) / G)) + 3 for a, b in zip(lo, hi))
        self.n = self.gy * self.gx

    def along(self, i, v):
        """The matrix (N, gx or gy) of the weights of the control values along x (i = 0) or y (1) at N working pixels v."""
        f = (np.clip(v, self.lo[i], self.hi[i] - 1e-3) - self.lo[i]) / self.G
        j = np.floor(f).astype(int)
        u = f - j
        w = [(1 - u) ** 3, 3 * u ** 3 - 6 * u ** 2 + 4, -3 * u ** 3 + 3 * u ** 2 + 3 * u + 1, u ** 3]
        return sp.csr_matrix((np.stack(w, 1).ravel() / 6, (j[:, None] + np.arange(4)).ravel(), np.arange(0, 4 * len(v) + 1, 4)),
                             shape=(len(v), (self.gx, self.gy)[i]))

    def matrix(self, x, y):
        """The matrix (N, n) that takes the control values to the values of the spline at N points x, y in working pixels."""
        X, Y = self.along(0, x), self.along(1, y)
        idx = Y.indices.reshape(-1, 4, 1) * self.gx + X.indices.reshape(-1, 1, 4)
        w = Y.data.reshape(-1, 4, 1) * X.data.reshape(-1, 1, 4)
        return sp.csr_matrix((w.ravel(), idx.ravel(), np.arange(0, w.size + 1, 16)), shape=(len(w), self.n))


def _positions(m, slabs):
    """In-plane positions (x, y) of the slabs, with mean zero, from the median offset of each set of matches in m."""
    D, d = np.zeros((len(m), len(slabs))), np.zeros((len(m), 2))
    for i, c in enumerate(m):
        D[i, slabs.index(int(c["t"]))], D[i, slabs.index(int(c["s"]))] = 1, -1
        d[i] = [np.median(c[f"{a}A"] - c[f"{a}B"]) for a in "xy"]
    return np.linalg.lstsq(D, d, rcond=None)[0]


def solve(block, m, lay, lam_tile=LAM_TILE, lam_fuse=LAM_FUSE, lam_field=LAM_FIELD):
    """Placement of the slabs of block and their tiles that fits the matches m.

    m: correspondence sets, dicts with zA, yA, xA, zB, yB, xB, s, t in pixels and planes. Returns a dict with slabs, the
    shift (K, 3), tiles (K, n, 3) and field (K, 3, control values) along x, y and depth, and the field's Spline.
    """
    slabs = list(block.slabs)
    K, n = len(slabs), lay.n
    huber, eps = HUBER_MM / block.vox, EPS_MM / block.vox
    at = _positions(m, slabs)
    spl = Spline(int(round(FIELD_MM / block.vox)), at.min(0), at.max(0) + (block.nx, block.ny))
    col = np.arange(K * (n + spl.n)).reshape(K, -1)     # the unknowns of each slab: its tiles, its field
    tile, field = col[:, :n], col[:, n:].reshape(K, spl.gy, spl.gx)
    one = sp.identity(col.size, format="csr")

    def diff(i, j):
        """The matrix that takes the differences of the unknowns i and j."""
        return one[np.ravel(i)] - one[np.ravel(j)]

    # One row per match: slab t's displacement at B minus slab s's at A, which should equal A minus B, so that both ends land
    # on the same point. Both fields are taken at one point, midway between the ends with every slab at its position in at.
    A, rhs = [], []
    for c in m:
        t, s = (slabs.index(int(c[k])) for k in "ts")
        W = spl.matrix(*((c[f"{a}B"] + at[t, i] + c[f"{a}A"] + at[s, i]) / 2 for i, a in enumerate("xy")))
        A.append(diff(tile[t, lay.cell(c["xB"], c["yB"], slabs[t])], tile[s, lay.cell(c["xA"], c["yA"], slabs[s])])
                 + W @ diff(field[t], field[s]))
        rhs.append(np.stack([c[f"{a}A"] - c[f"{a}B"] for a in "xyz"], 1))
    A, rhs = sp.vstack(A, format="csr"), np.concatenate(rhs)

    pairs = []                                          # the columns of every two neighbouring tiles
    for k, s in enumerate(slabs):
        for t in lay.exists[s]:
            for d in [lay.cols] + ([1] if (t + 1) % lay.cols else []):
                if t + d in lay.exists[s]:
                    pairs.append((tile[k, t], tile[k, t + d]))
    i, j = np.array(pairs, int).reshape(-1, 2).T
    L = sp.vstack([one[tile.ravel()], diff(i, j)])      # what the L1 penalties act on: every tile, every such pair
    lam = np.repeat([lam_tile, lam_fuse], [tile.size, len(i)]) / block.vox
    # the field's change from each slab to the next, compared between neighbouring control values
    old, new = field[:-1], field[1:]
    F = sp.vstack([diff(new[:, 1:], old[:, 1:]) - diff(new[:, :-1], old[:, :-1]),
                   diff(new[:, :, 1:], old[:, :, 1:]) - diff(new[:, :, :-1], old[:, :, :-1])])
    first = one[field[0].ravel()]                       # held at zero: nothing else depends on a field that all slabs share
    Q = lam_field * F.T @ F + first.T @ first

    def fit(b):
        """Iteratively reweighted least squares for the columns of b together: x and y, or depth."""
        w, l, p = np.ones(len(b)), lam / eps, np.inf
        for _ in range(ITERS):
            last = p
            M = A.T @ sp.diags(w) @ A + L.T @ sp.diags(l) @ L + Q
            # slab by slab is an order in which the factors stay sparse
            lu = splu(M.tocsc(), permc_spec="NATURAL", diag_pivot_thresh=0, options=dict(SymmetricMode=True))
            p = lu.solve(A.T @ (w[:, None] * b))
            if np.abs(p - last).max() < TOL:
                break
            w = huber / np.maximum(np.linalg.norm(A @ p - b, axis=1), huber)
            l = lam / (np.linalg.norm(L @ p, axis=1) + eps)
        return p

    p = np.hstack([fit(rhs[:, :2]), fit(rhs[:, 2:])]).reshape(K, -1, 3)
    shift, f = p[:, n:].mean(1), p[:, n:]               # the translation is the constant part of the field
    f = (f - shift[:, None]).reshape(K, -1)
    # Small errors of the matches add up along the stack, so the field is taken relative to its running mean over the slabs,
    # with weights that fall by a factor of e every DRIFT slabs
    D = np.diff(np.eye(K), axis=0)
    f -= np.linalg.solve(np.eye(K) + DRIFT ** 2 * D.T @ D, f)
    return dict(slabs=slabs, shift=shift - shift.mean(0), tiles=p[:, :n], field=f.reshape(K, -1, 3).transpose(0, 2, 1),
                spline=spl)


def displacement(sol, lay, s, x, y):
    """Displacement (u, v, w) of the points (x, y) of slab s: u, v in pixels and the depth offset w in planes."""
    k = sol["slabs"].index(s)
    x, y = np.asarray(x, float), np.asarray(y, float)
    e = sol["shift"][k] + sol["tiles"][k][lay.cell(x, y, s)]
    d = e
    for _ in range(5):                                  # fixed-point iteration, as the field depends on the placed point
        W = sol["spline"].matrix((x + d[..., 0]).ravel(), (y + d[..., 1]).ravel())
        d = e + (W @ sol["field"][k].T).reshape(e.shape)
    return [d[..., i] for i in range(3)]


def residuals(sol, lay, c):
    """Common-frame mismatch (B minus A) of a correspondence set: x, y in pixels, z in planes."""
    uB, vB, wB = displacement(sol, lay, int(c["t"]), c["xB"], c["yB"])
    uA, vA, wA = displacement(sol, lay, int(c["s"]), c["xA"], c["yA"])
    return c["xB"] + uB - c["xA"] - uA, c["yB"] + vB - c["yA"] - vA, c["zB"] + wB - c["zA"] - wA
