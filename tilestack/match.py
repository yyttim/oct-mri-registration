"""Matches between neighbouring slabs in their depth overlap, by phase correlation (docs/TILESTACK.md, Matches).

A match says that the centre (zB, yB, xB) of a patch of slab t (B, newer) and the point (zA, yA, xA) of slab s
(A, older) show the same tissue. The matcher runs on the device of the slabs it is given.
"""
import numpy as np
import torch

from . import data

PATCH_MM = 1.28                              # patch side of the dense and the second coarse pass. Patches overlap by half
COARSE_MM = 2.56                             # patch side of the first coarse pass
DEPTHS_MM = (0.08, 0.16, 0.24, 0.32, 0.40)   # B's depths under its cut surface
SEARCH_MM = 0.10                             # either side of the fitted depth
PEAK = 0.12                                  # smallest correlation peak kept
FILLED = 0.5                                 # smallest share of a patch above the floor of the matcher
MIN_MATCHES = 8                              # kept coarse matches that must agree on the pair's offset
SHARE = 0.5                                  # and their smallest share of all kept coarse matches
AGREE_MM = 0.04                              # within which they agree
SCALE_TOL = 0.15                             # three quarters of the depth ratios above 1 + this or below 1 - this stop the run
TRIPLES = 500                                # samples of three coarse matches tried for the pair's planes
TILT = 0.005                                 # tilt of a plane, mm per mm, that weighs as much as one match at AGREE_MM
FIELDS = ("zB", "yB", "xB", "zA", "yA", "xA", "peak", "interior")    # the per-match arrays of a correspondence set


class NoOverlap(Exception):
    """The two slabs share no tissue the matcher can use."""


def _offset(h, j):
    """Offset from sample j of every row of h (n, m) to the vertex of the parabola through it and its two neighbours.

    0 where j is an end of the row or the parabola has no maximum.
    """
    i, k = torch.arange(len(h), device=h.device), j.clamp(1, h.shape[1] - 2)
    a, b, c = h[i, k - 1], h[i, k], h[i, k + 1]
    den = a - 2.0 * b + c
    return torch.where((j == k) & (den < 0), 0.5 * (a - c) / den, torch.zeros_like(den))


def _stacks(L, z0, y0, x0, b):
    """L[z0:z0+3, y0:y0+b, x0:x0+b] for first planes z0 (n, P) and corners y0, x0 (n): (n, P, 3, b, b)."""
    k3, kb = torch.arange(3, device=L.device), torch.arange(b, device=L.device)
    y0, x0 = y0[:, None, None, None, None], x0[:, None, None, None, None]
    return L[z0[:, :, None, None, None] + k3[:, None, None], y0 + kb[:, None], x0 + kb]


def _spectra(S, win):
    """Half spectra of the stacks S (n, P, 3, b, b), each normalised to mean 0 and variance 1, under the window win.

    0 for a stack mostly at the floor, as in a hole of the tissue, where a few specks would match each other.
    """
    filled = (S > np.log10(1.01 * data.MATCH_FLOOR)).float().mean((2, 3, 4), keepdim=True) > FILLED     # 1.01: rounding
    S = (S - S.mean((2, 3, 4), keepdim=True)) / (S.std((2, 3, 4), keepdim=True) + 1e-6)
    return torch.fft.rfft2(S * win * filled)


def _cross_power(FA, FB):
    """Cross-power spectra (n, P, b, b // 2 + 1) of stacks with half spectra FA and FB, phase only, summed over the planes."""
    R = FA * FB.conj()
    return (R / (R.abs() + 1e-6)).sum(2)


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
    plus (dy, dx), the peak height and whether the best candidate is interior. chunk: patches correlated at a time, for
    memory only.
    """
    dev = LA.device
    zB, yB, xB, cand, yA, xA = (torch.from_numpy(np.ascontiguousarray(v)).to(dev) for v in (zB, yB, xB, cand, yA, xA))
    win = torch.hann_window(b, device=dev)
    win = win[:, None] * win[None, :]
    up = 20                                                          # in-plane peak refined on a grid of 1/up pixel
    dz = 0.25                                                        # sub-plane grid of the interpolated A stacks
    offs = dz * torch.arange(-3, 4, device=dev).float()
    out = []
    for i0 in range(0, len(zB), chunk):
        sl = slice(i0, i0 + chunk)
        c, ya, xa = cand[sl], yA[sl], xA[sl]
        ok = c >= 0
        ar = torch.arange(len(c), device=dev)
        FB = _spectra(_stacks(LB, zB[sl, None], yB[sl], xB[sl], b), win)
        Rs = _cross_power(_spectra(_stacks(LA, c.clamp(min=0), ya, xa, b), win), FB)
        pk, idx = (torch.fft.irfft2(Rs, s=(b, b)) / 3).flatten(2).max(2)
        pk = pk.masked_fill(~ok, -1.0)
        best = pk.argmax(1)
        ends = torch.nn.functional.pad(ok, (1, 1))                   # no candidate beyond either end
        inner = ends[ar, best] & ends[ar, best + 2]
        iy, ix = idx[ar, best] // b, idx[ar, best] % b
        C, t = _upsampled(Rs[ar, best], iy, ix, b, up, half=1.2)
        k = C.flatten(1).argmax(1)
        ky, kx = k // len(t), k % len(t)
        fy = iy + t[ky] + _offset(C[ar, :, kx], ky) / up
        fx = ix + t[kx] + _offset(C[ar, ky], kx) / up
        fy, fx = torch.where(fy > b / 2, fy - b, fy), torch.where(fx > b / 2, fx - b, fx)
        # sub-plane depth: adjacent planes are nearly uncorrelated, so over whole planes the correlation is a narrow
        # triangle no three-point fit follows. Over linearly interpolated A stacks it peaks at the true fraction
        z = c[ar, best][:, None] + offs
        z0 = z.floor().long().clamp(0, LA.shape[0] - 4)
        a = (z - z0).clamp(0, 1)[..., None, None, None]
        A = (1 - a) * _stacks(LA, z0, ya, xa, b) + a * _stacks(LA, z0 + 1, ya, xa, b)
        Rs = _cross_power(_spectra(A, win), FB)
        # the peak height at each sub-plane depth, near the in-plane peak
        h = torch.stack([_upsampled(R, iy, ix, b, up=10, half=0.6)[0].flatten(1).max(1).values for R in Rs.unbind(1)], 1)
        j = h.argmax(1)
        dq = offs[j] + _offset(torch.log(h.clamp(min=1e-6)), j) * dz
        out.append(torch.stack([best + inner * dq, fy, fx, pk[ar, best], inner.float()], 1).cpu())
    return torch.cat(out).numpy()


def _patch_grid(vA, vB, b, pre=(0, 0)):
    """Corners (y, x) of the b x b patches of B, half a patch apart.

    The patches lie over 98 % in B's coverage and, shifted by pre, in A's.
    """
    ny, nx = vB.shape
    py, px = pre
    ys, xs = [], []
    for y0 in range(0, ny - b + 1, b // 2):
        for x0 in range(0, nx - b + 1, b // 2):
            ya, xa = y0 + py, x0 + px
            if ya < 0 or xa < 0 or ya + b > ny or xa + b > nx:
                continue
            if vB[y0:y0 + b, x0:x0 + b].mean() > 0.98 and vA[ya:ya + b, xa:xa + b].mean() > 0.98:
                ys.append(y0)
                xs.append(x0)
    return np.array(ys, int), np.array(xs, int)


def _medians(S, ys, xs, b):
    """Median of S over every b x b patch with corner (y, x)."""
    return np.array([np.median(S[y:y + b, x:x + b]) for y, x in zip(ys, xs)])


def _planes(x, y, v, agree):
    """Planes v = c0 + c1 x + c2 y of coarse matches, one per axis, and the matches within agree of them.

    x, y in working pixels from the planes' origin, v (N, 3) the offsets in depth, y and x. RANSAC with a capped cost
    (Torr and Zisserman, 2000) and a ridge on the tilts. For each of TRIPLES samples of three matches, the matches within
    agree of the least tilted planes through them are fitted by least squares with the ridge. The fit with the smallest
    sum of squared distances capped at agree, ridge included, gives the planes.
    """
    A = np.c_[np.ones_like(x), x, y]
    R = agree / TILT * np.eye(3)[1:]
    level = np.zeros((2, 3))
    rng, best = np.random.default_rng(0), np.inf
    for _ in range(TRIPLES):
        i = rng.choice(len(v), 3, replace=False)
        p = np.linalg.lstsq(np.r_[A[i], 1e-6 * R], np.r_[v[i], level], rcond=None)[0]
        k = np.linalg.norm(v - A @ p, axis=1) < agree
        p = np.linalg.lstsq(np.r_[A[k], R], np.r_[v[k], level], rcond=None)[0]
        cost = (np.minimum(np.linalg.norm(v - A @ p, axis=1), agree) ** 2).sum() + ((R @ p) ** 2).sum()
        if cost < best:
            best, c = cost, p
    return c, np.linalg.norm(v - A @ c, axis=1) < agree


def good(m):
    """Matches to keep: a clear correlation peak, not at the edge of the plane search."""
    return (m["peak"] > PEAK) & (m["interior"] > 0)


def keep(c):
    """The matches of the correspondence set c that the placement uses. Raises NoOverlap when there are none."""
    g = good(c)
    if not g.any():
        raise NoOverlap("no dense match kept")
    return dict(s=c["s"], t=c["t"], **{q: c[q][g] for q in FIELDS})


def _depth_ratios(c, g):
    """Depth in slab s per depth in slab t, at every place where two or more patches of c have a match in g."""
    zA, zB, y, x = (c[q][g] for q in ("zA", "zB", "yB", "xB"))
    o = np.lexsort((zB, x, y))
    zA, zB, y, x = zA[o], zB[o], y[o], x[o]
    end = np.nonzero((np.diff(y) != 0) | (np.diff(x) != 0))[0]
    first, last = np.r_[0, end + 1], np.r_[end, len(y) - 1]          # the shallowest and the deepest match at each place
    first, last = first[last > first], last[last > first]
    return (zA[last] - zA[first]) / (zB[last] - zB[first])


def _coarse(block, s, t, LA, LB, b):
    """Depth offset zA - zB of the two slabs of match_pair, as a plane's coefficients (_planes), and their shift (y, x).

    b x b patches at B's two shallowest depths, which are still in the overlap after a thick cut, are searched in all of
    A's planes from the margin under its cut surface down to deep_a. Raises NoOverlap when too few of them agree.
    """
    sA, vA = data.geometry(block, s)
    sB, vB = data.geometry(block, t)
    y1, x1 = _patch_grid(vA, vB, b)
    ys, xs = np.r_[y1, y1], np.r_[x1, x1]
    lowA = _medians(sA, ys, xs, b) + block.margin
    depths = [int(round(d / block.vox)) for d in DEPTHS_MM[:2]]
    q = np.rint(_medians(sB, ys, xs, b)).astype(int) + np.repeat(depths, len(y1))
    use = q + 2 <= block.windows[t].deep
    if not use.any():
        raise NoOverlap(f"no coarse patch lies in tiles of both slabs and above deep_mm in slab {t}")
    ys, xs, q, lowA = ys[use], xs[use], q[use], lowA[use]
    cand = np.tile(np.arange(LA.shape[0] - 2), (len(q), 1))       # first planes of A's three-plane stacks
    cand = np.where((cand >= lowA[:, None]) & (cand + 2 <= block.windows[s].deep_a), cand, -1)
    plane, dy, dx, peak, inner = correlate(LA, LB, q, ys, xs, cand, ys, xs, b, chunk=2 ** 19 // b ** 2).T
    g = good(dict(peak=peak, interior=inner))
    if g.sum() < MIN_MATCHES:
        raise NoOverlap(f"{g.sum()} of {len(g)} coarse matches kept, fewer than {MIN_MATCHES}")
    x, y = xs[g] + b / 2 - block.nx / 2, ys[g] + b / 2 - block.ny / 2        # patch centres from the slab centre
    v = np.c_[plane - q, dy, dx][g]
    c, k = _planes(x, y, v, AGREE_MM / block.vox)
    if k.sum() < max(MIN_MATCHES, SHARE * len(v)):
        raise NoOverlap(f"only {k.sum()} of {len(v)} kept coarse matches agree within {AGREE_MM:g} mm")
    return c[:, 0], np.rint(np.median(v[k, 1:], axis=0)).astype(int)


def match_pair(block, s, t, LA, LB):
    """Dense matches between slab s (A) and a newer slab t (B), as a correspondence set.

    LA, LB: log10 mu_s of the two slabs on the working grid (data.load_log), torch tensors on one device. Raises NoOverlap
    when the two slabs share no tissue, and ValueError when the matches show that the depth voxels of the two disagree.
    """
    bc, b = (int(round(v / block.vox)) for v in (COARSE_MM, PATCH_MM))
    try:
        offset, pre = _coarse(block, s, t, LA, LB, bc)
    except NoOverlap:                            # smaller patches need less common tissue but reach smaller shifts only
        offset, pre = _coarse(block, s, t, LA, LB, b)
    # dense pass
    deep, deep_a = block.windows[t].deep, block.windows[s].deep_a
    sA, vA = data.geometry(block, s)
    sB, vB = data.geometry(block, t)
    search = int(round(SEARCH_MM / block.vox))
    ys, xs = _patch_grid(vA, vB, b, pre)
    ya, xa = ys + pre[0], xs + pre[1]                             # A's patch corners
    xc, yc = xs + b / 2, ys + b / 2
    r0 = offset[0] + offset[1] * (xc - block.nx / 2) + offset[2] * (yc - block.ny / 2)
    surfB = np.rint(_medians(sB, ys, xs, b)).astype(int)
    lowA = _medians(sA, ya, xa, b) + block.margin
    rows = []                                    # the FIELDS of each match, and whether it counts in the depth check
    for d in DEPTHS_MM:
        q = surfB + int(round(d / block.vox))
        base = np.rint(q + r0).astype(int) - search
        cand = base[:, None] + np.arange(2 * search + 1)[None]
        ok = (cand >= lowA[:, None]) & (cand + 2 <= deep_a)
        cand = np.where(ok, cand, -1)
        u = (q + 2 <= deep) & ok[:, search - 1] & ok[:, search + 1]      # the fitted depth is not at an end of the search
        if not u.any():
            continue
        plane, dy, dx, peak, inner = correlate(LA, LB, q[u], ys[u], xs[u], cand[u], ya[u], xa[u], b).T
        zA = base[u] + plane + 1                                     # + 1: the middle of the three planes, as zB = q + 1
        rows.append(np.c_[q[u] + 1, yc[u], xc[u], zA, yc[u] + pre[0] + dy, xc[u] + pre[1] + dx, peak, inner, ok[u, -1]])
    a = np.concatenate(rows) if rows else np.zeros((0, len(FIELDS) + 1))
    c = dict(zip(FIELDS, a.T), s=np.array(s), t=np.array(t))
    r = _depth_ratios(c, good(c) & (a[:, -1] > 0))               # a search that deep_a cuts short finds deeper tissue too high
    if len(r) >= MIN_MATCHES:
        low, mid, high = np.percentile(r, (25, 50, 75))
        if low > 1 + SCALE_TOL or high < 1 - SCALE_TOL:
            raise ValueError(f"1 mm of depth in slab {t} is {mid:.2f} mm in slab {s}: res_um is wrong in one of them")
    return c
