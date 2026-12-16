"""Matches between neighbouring slabs in their depth overlap, by phase correlation (docs/TILESTACK.md, Matches).

A match says that the centre (zB, yB, xB) of a patch of slab t (B, newer) and the point (zA, yA, xA) of slab s
(A, older) show the same tissue. The matcher runs on the device of the slabs it is given.
"""
import numpy as np
import torch

from . import data

PATCH_MM = 1.28                              # dense pass: patch side, on a lattice of half the patch
COARSE_MM = 2.56                             # coarse pass: patch side, on a lattice of three quarters of it
DEPTHS_MM = (0.08, 0.16, 0.24, 0.32, 0.40)   # B's depths under its cut surface
SEARCH_MM = 0.10                             # either side of the predicted plane
PEAK = 0.12                                  # smallest correlation peak kept
MIN_MATCHES = 8                              # kept coarse matches that must agree on the pair's plane offset
AGREE_MM = 0.04                              # within which they agree
TRIPLES = 500                                # samples of three coarse matches tried for the pair's plane
TILT = 0.005                                 # tilt of that plane, mm per mm, that weighs as much as one match at AGREE_MM
FIELDS = ("zB", "yB", "xB", "zA", "yA", "xA", "peak", "interior")    # the per-match arrays of a correspondence set


class NoOverlap(Exception):
    """The two slabs share no tissue the matcher can use."""


def _parabola(a, b, c):
    """Vertex offset of the parabola through (-1, a), (0, b), (1, c), 0 where it has no maximum."""
    den = a - 2.0 * b + c
    safe = torch.where(den < 0, den, torch.full_like(den, -1.0))
    return torch.where(den < 0, 0.5 * (a - c) / safe, torch.zeros_like(den))


def _gauss(a, c0, c):
    """Sub-sample peak offset of three positive samples: a parabola through their logarithms."""
    return _parabola(*(torch.log(torch.clamp(v, min=1e-6)) for v in (a, c0, c)))


def _stacks(L, z0, y0, x0, b):
    """L[z0:z0+3, y0:y0+b, x0:x0+b] for every item: (N, 3, b, b), or (N, P, 3, b, b) when z0 is (N, P)."""
    k3, kb = torch.arange(3, device=L.device), torch.arange(b, device=L.device)
    zi = z0[..., None] + k3                                   # (..., 3)
    yi, xi = y0[:, None] + kb, x0[:, None] + kb               # (N, b)
    extra = zi.dim() - 2
    yi = yi.view(yi.shape[0], *([1] * extra), 1, b, 1)
    xi = xi.view(xi.shape[0], *([1] * extra), 1, 1, b)
    return L[zi[..., None, None], yi, xi]


def _upsampled(Rs, iy, ix, b, up, half):
    """Correlation (n, m, m) and offsets t around the integer peaks (iy, ix), in steps of 1/up within +-half pixels.

    Computed from the half spectra Rs (n, b, b // 2 + 1) by a matrix-multiply DFT (Guizar-Sicairos et al., 2008).
    """
    dev = Rs.device
    t = torch.arange(-half, half + 1e-6, 1.0 / up, device=dev)
    ky = torch.fft.fftfreq(b, device=dev) * b
    kx = torch.arange(b // 2 + 1, device=dev).float()
    wx = torch.where((kx == 0) | (kx == b / 2), 1.0, 2.0)          # columns without a conjugate: 0, and b / 2 for an even b
    Ey = torch.exp(2j * np.pi * (iy[:, None, None] + t[None, :, None]) * ky[None, None, :] / b)
    Ex = wx[None, :, None] * torch.exp(2j * np.pi * kx[None, :, None] * (ix[:, None, None] + t[None, None, :]) / b)
    return (Ey @ Rs @ Ex).real / (b * b * 3), t


def correlate(LA, LB, zB, yB, xB, cand, yA, xA, b, chunk=512):
    """Phase correlation of B stacks with first planes zB and corners yB, xB against A stacks with corners yA, xA.

    cand (N, P) holds consecutive first planes of the candidate A stacks, -1 where invalid. Returns (N, 5): the
    fractional index of the best candidate, (dy, dx) such that the tissue at B's patch centre lies at A's patch centre
    plus (dy, dx), the peak height and whether the best candidate is interior.
    """
    dev = LA.device
    win = torch.hann_window(b, device=dev)
    win = win[:, None] * win[None, :]
    out = []
    for i0 in range(0, len(zB), chunk):
        sl = slice(i0, i0 + chunk)
        c = cand[sl]
        ok = c >= 0
        B = _stacks(LB, zB[sl], yB[sl], xB[sl], b)                          # (n, 3, b, b)
        A = _stacks(LA, torch.where(ok, c, torch.zeros_like(c)), yA[sl], xA[sl], b)   # (n, P, 3, b, b)
        B = (B - B.mean((1, 2, 3), keepdim=True)) / (B.std((1, 2, 3), keepdim=True) + 1e-6)
        A = (A - A.mean((2, 3, 4), keepdim=True)) / (A.std((2, 3, 4), keepdim=True) + 1e-6)
        FB = torch.fft.rfft2(B * win).conj()
        R = torch.fft.rfft2(A * win) * FB[:, None]
        Rs = (R / (R.abs() + 1e-6)).sum(2)                                   # (n, P, b, b // 2 + 1)
        del A, B, R
        cc = torch.fft.irfft2(Rs, s=(b, b)) / 3                              # (n, P, b, b)
        n, P = c.shape
        pk, idx = cc.flatten(2).max(2)
        pk = torch.where(ok, pk, torch.full_like(pk, -1.0))
        best = pk.argmax(1)
        ar = torch.arange(n, device=dev)
        iyl, ixl = idx[ar, best] // b, idx[ar, best] % b
        iy, ix = iyl.float(), ixl.float()
        up = 20                                                      # in-plane peak refined on a grid of 1/up pixel
        C, t = _upsampled(Rs[ar, best], iy, ix, b, up, half=1.2)
        m = len(t)
        k = C.flatten(1).argmax(1)
        ky, kx = k // m, k % m
        kyc, kxc = ky.clamp(1, m - 2), kx.clamp(1, m - 2)
        fy = iy + t[ky] + torch.where(ky == kyc, _parabola(C[ar, kyc - 1, kx], C[ar, kyc, kx], C[ar, kyc + 1, kx]),
                                      torch.zeros_like(iy)) / up
        fx = ix + t[kx] + torch.where(kx == kxc, _parabola(C[ar, ky, kxc - 1], C[ar, ky, kxc], C[ar, ky, kxc + 1]),
                                      torch.zeros_like(ix)) / up
        fy, fx = torch.where(fy > b / 2, fy - b, fy), torch.where(fx > b / 2, fx - b, fx)
        lo, hi = torch.clamp(best - 1, min=0), torch.clamp(best + 1, max=P - 1)
        inner = (best > 0) & (best < P - 1) & ok[ar, lo] & ok[ar, hi]
        # sub-plane depth: adjacent planes are nearly uncorrelated, so over whole planes the correlation is a narrow
        # triangle no three-point fit follows. Over linearly interpolated A stacks it peaks at the true fraction
        dz = 0.25                                                    # sub-plane grid of the interpolated A stacks
        offs = dz * torch.arange(-3, 4, device=dev).float()
        z0f = c[ar, best].float()[:, None] + offs[None]
        zf = torch.clamp(z0f.floor().long(), 0, LA.shape[0] - 4)
        a = (z0f - zf.float()).clamp(0, 1)[..., None, None, None]
        Af = (1 - a) * _stacks(LA, zf, yA[sl], xA[sl], b) + a * _stacks(LA, zf + 1, yA[sl], xA[sl], b)
        Af = (Af - Af.mean((2, 3, 4), keepdim=True)) / (Af.std((2, 3, 4), keepdim=True) + 1e-6)
        Rf = torch.fft.rfft2(Af * win) * FB[:, None]
        Rsf = (Rf / (Rf.abs() + 1e-6)).sum(2)
        del Af, Rf
        # the peak height at each sub-plane depth, near the in-plane peak
        h = torch.stack([_upsampled(Rsf[:, j], iy, ix, b, up=10, half=0.6)[0].flatten(1).max(1).values
                         for j in range(len(offs))], 1)
        jb = h.argmax(1)
        jc = jb.clamp(1, len(offs) - 2)
        dq = offs[jb] + torch.where(jb == jc, _gauss(h[ar, jc - 1], h[ar, jc], h[ar, jc + 1]), torch.zeros_like(fy)) * dz
        fp = best + torch.where(inner, dq, torch.zeros_like(fy))
        del Rsf
        out.append(torch.stack([fp, fy, fx, pk[ar, best], inner.float()], 1).cpu())
        del Rs, cc, C
    return torch.cat(out).numpy() if out else np.zeros((0, 5))


def _patch_grid(vA, vB, b, step, pre=(0, 0)):
    """Corners (y, x) of the b x b patches of B on a lattice of step pixels.

    The patches lie over 98 % in B's coverage and, shifted by pre, in A's.
    """
    ny, nx = vB.shape
    py, px = pre
    ys, xs = [], []
    for y0 in range(0, ny - b + 1, step):
        for x0 in range(0, nx - b + 1, step):
            ya, xa = y0 + py, x0 + px
            if ya < 0 or xa < 0 or ya + b > ny or xa + b > nx:
                continue
            if vB[y0:y0 + b, x0:x0 + b].mean() > 0.98 and vA[ya:ya + b, xa:xa + b].mean() > 0.98:
                ys.append(y0)
                xs.append(x0)
    return np.array(ys, int), np.array(xs, int)


def _plane(x, y, v, agree):
    """Plane v = c0 + c1 x / 1000 + c2 y / 1000 of coarse matches, and how many lie within agree planes of it.

    x, y in working pixels from the plane's origin. RANSAC with a capped cost (Torr and Zisserman, 2000) and a ridge on
    the tilt. For each of TRIPLES samples of three matches, the matches within agree of the least tilted plane through
    them are fitted by least squares with the ridge. The fit with the smallest sum of squared distances capped at agree,
    ridge included, is the plane.
    """
    A = np.c_[np.ones_like(x), x / 1000, y / 1000]
    R = agree / (1000 * TILT) * np.eye(3)[1:]
    rng, best = np.random.default_rng(0), np.inf
    for _ in range(TRIPLES):
        i = rng.choice(len(v), 3, replace=False)
        k = np.abs(v - A @ np.linalg.lstsq(np.r_[A[i], 1e-6 * R], np.r_[v[i], 0, 0], rcond=None)[0]) < agree
        p = np.linalg.lstsq(np.r_[A[k], R], np.r_[v[k], 0, 0], rcond=None)[0]
        cost = (np.minimum(np.abs(v - A @ p), agree) ** 2).sum() + ((R @ p) ** 2).sum()
        if cost < best:
            best, c = cost, p
    return c, int((np.abs(v - A @ c) < agree).sum())


def good(m):
    """Matches to keep: a clear correlation peak, not at the edge of the plane search."""
    return (m["peak"] > PEAK) & (m["interior"] > 0)


def keep(c, g):
    """The pair (s, t) of the correspondence set c and its matches g."""
    return dict(s=c["s"], t=c["t"], **{q: c[q][g] for q in FIELDS})


def match_pair(block, s, t, LA, LB):
    """Dense matches between slab s (A) and a newer slab t (B), as a correspondence set.

    LA, LB: log10 mu_s of the two slabs on the working grid (data.load_log), torch tensors on one device. Raises NoOverlap
    when the two slabs share no tissue.
    """
    T = lambda a: torch.from_numpy(np.ascontiguousarray(a)).to(LA.device)  # noqa: E731
    depths = tuple(int(round(d / block.vox)) for d in DEPTHS_MM)
    x_mid, y_mid = block.nx / 2.0, block.ny / 2.0              # the slab centre, origin of the pair's depth offset plane
    nz = LA.shape[0]
    sA, vA = data.geometry(block, s)
    sB, vB = data.geometry(block, t)
    # coarse pass: B's two shallowest depths, still in the overlap after an over-cut, against A's planes under its cut
    # surface, from 2 depths[0] above B's patch down to deep_a
    bc = int(round(COARSE_MM / block.vox))
    y1, x1 = _patch_grid(vA, vB, bc, bc * 3 // 4)
    ys, xs = np.r_[y1, y1], np.r_[x1, x1]
    q = np.array([int(round(np.median(sB[y:y + bc, x:x + bc]))) for y, x in zip(ys, xs)]) + np.repeat(depths[:2], len(y1))
    use = q + 2 <= block.deep
    ys, xs, q = ys[use], xs[use], q[use]
    P = nz - 2                                                    # first planes of A's three-plane stacks
    cand = np.tile(np.arange(P), (len(q), 1))
    lowA = np.array([np.median(sA[y:y + bc, x:x + bc]) for y, x in zip(ys, xs)]) + block.margin   # A's cut surface + margin
    cand = np.where((cand >= q[:, None] - 2 * depths[0]) & (cand >= lowA[:, None]) & (cand + 2 <= block.deep_a), cand, -1)
    plane, dy, dx, peak, inner = correlate(LA, LB, T(q), T(ys), T(xs), T(cand), T(ys), T(xs), bc, chunk=32).T
    g = good(dict(peak=peak, interior=inner))
    if g.sum() < MIN_MATCHES:
        raise NoOverlap(f"pair {s}-{t}: {g.sum()} kept coarse matches, fewer than {MIN_MATCHES}")
    xc, yc = xs + bc / 2, ys + bc / 2
    zr = plane - q                                                           # raw plane offset zA - zB
    rplane, agreeing = _plane(xc[g] - x_mid, yc[g] - y_mid, zr[g], AGREE_MM / block.vox)
    if agreeing < MIN_MATCHES:
        raise NoOverlap(f"pair {s}-{t}: {agreeing} kept coarse matches lie within {AGREE_MM:g} mm of the plane, fewer "
                        f"than {MIN_MATCHES}")
    if not 0 < rplane[0] < block.deep_a:
        raise NoOverlap(f"pair {s}-{t}: the plane's depth offset at the slab centre is {rplane[0] * block.vox:.3f} mm, "
                        f"not between 0 and deep_a_mm ({block.deep_a * block.vox:g} mm)")
    pre = (int(round(np.median(dy[g]))), int(round(np.median(dx[g]))))
    # dense pass
    b = int(round(PATCH_MM / block.vox))
    search = int(round(SEARCH_MM / block.vox))
    ys, xs = _patch_grid(vA, vB, b, b // 2, pre)
    ya, xa = ys + pre[0], xs + pre[1]                             # A's patch corners
    xc, yc = xs + b / 2, ys + b / 2
    r0 = rplane[0] + rplane[1] * (xc - x_mid) / 1000 + rplane[2] * (yc - y_mid) / 1000
    surfB = np.array([int(round(np.median(sB[y:y + b, x:x + b]))) for y, x in zip(ys, xs)])
    lowA = np.array([np.median(sA[y:y + b, x:x + b]) for y, x in zip(ya, xa)]) + block.margin     # A's cut surface + margin
    rows = []                                                     # the FIELDS of each match, in that order
    for d in depths:
        q = surfB + d
        base = np.rint(q + r0).astype(int) - search
        cand = base[:, None] + np.arange(2 * search + 1)[None]
        ok = (cand >= lowA[:, None]) & (cand + 2 <= block.deep_a)
        cand = np.where(ok, cand, -1)
        use = (q + 2 <= block.deep) & (ok.sum(1) >= 3)
        if not use.any():
            continue
        u = np.nonzero(use)[0]
        plane, dy, dx, peak, inner = correlate(LA, LB, T(q[u]), T(ys[u]), T(xs[u]), T(cand[u]), T(ya[u]), T(xa[u]), b).T
        zA = base[u] + plane + 1                                     # + 1: the middle of the three planes, as zB = q + 1
        rows.append(np.c_[q[u] + 1, yc[u], xc[u], zA, yc[u] + pre[0] + dy, xc[u] + pre[1] + dx, peak, inner])
    a = np.concatenate(rows) if rows else np.zeros((0, len(FIELDS)))
    return dict(zip(FIELDS, a.T), s=np.array(s), t=np.array(t))
