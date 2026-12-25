"""Matches between neighbouring slabs in their depth overlap, by phase correlation (docs/TILESTACK.md, Matches).

A match says that the centre (zB, yB, xB) of a patch of slab t (B, newer) and the point (zA, yA, xA) of slab s
(A, older) show the same tissue. The matcher runs on the device of the slabs it is given.
"""
import numpy as np
import torch

from . import data

SHIFT_MM = 0.08                              # pixel of the whole slabs in _shift
PATCH_MM = 1.28                              # patch side. Patches overlap by half
DEPTHS_MM = (0.08, 0.16, 0.24, 0.32, 0.40)   # B's depths under its cut surface
SEARCH_MM = 0.10                             # either side of the fitted depth
LOWPASS = 0.25                               # standard deviation of the Gaussian weight of the spectrum, cycles per pixel
PEAK = 10.0                                  # smallest correlation peak kept, in standard deviations of the correlation
FILLED = 0.5                                 # smallest share of a patch above the floor of the matcher
SHARE = 0.5                                  # smallest share of the kept coarse matches that must agree on the pair's offset
MIN_PLACES = 12                              # and the fewest places they lie at. Also the fewest matches either pass keeps
AGREE_MM = (0.04, 0.12, 0.12)                # within which they agree in depth, y and x. Tiles can be shifted in-plane
SCALE_TOL = 0.15                             # three quarters of the depth ratios above 1 + this or below 1 - this stop the run
TRIPLES = 500                                # samples of three coarse matches tried for the pair's planes
TILT = 0.005                                 # tilt in depth, mm per mm, that weighs as much as one match at AGREE_MM
FIELDS = ("zB", "yB", "xB", "zA", "yA", "xA", "peak")    # the per-match arrays of a correspondence set


class NoOverlap(Exception):
    """The two slabs share no tissue the matcher can use."""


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
    """Cross-power spectra (..., b, b // 2 + 1) of stacks with half spectra FA and FB, phase only, summed over the planes."""
    R = FA * FB.conj()
    return (R / (R.abs() + 1e-6)).sum(-3)


def _upsampled(Rs, y, x, b):
    """Correlation (..., my, mx), up to a constant factor, at the positions y (..., my) and x (..., mx) in pixels.

    Computed from the half spectra Rs (..., b, b // 2 + 1) by a matrix-multiply DFT (Guizar-Sicairos et al., 2008).
    """
    ky, kx = torch.fft.fftfreq(b, 1 / b, device=Rs.device), torch.arange(b // 2 + 1, device=Rs.device)
    wx = torch.where((kx == 0) | (kx == b / 2), 1.0, 2.0)          # columns without a conjugate: 0, and b / 2 for an even b
    Ey = torch.exp(2j * np.pi / b * y[..., None] * ky)
    Ex = torch.exp(2j * np.pi / b * kx[:, None] * x[..., None, :])
    return (Ey @ (wx * Rs) @ Ex).real


def correlate(LA, LB, q, ys, xs, cand, pre, b):
    """Phase correlation of B stacks with first planes q and corners ys, xs against the A stacks shifted by pre (y, x).

    cand (N, P) holds consecutive first planes of the candidate A stacks, -1 where invalid. Returns (N, 4): the
    fractional index of the best candidate, (dy, dx) such that the tissue at (y, x) in B lies at (y + dy, x + dx) in A, and
    the peak height in standard deviations of the correlation, 0 where the best candidate is the first or last valid one.
    """
    dev = LA.device
    q, ys, xs, cand = (torch.as_tensor(v, device=dev) for v in (q, ys, xs, cand))
    win = torch.hann_window(b, device=dev)
    win = win[:, None] * win[None, :]
    f2 = torch.fft.fftfreq(b, device=dev)[:, None] ** 2 + torch.fft.rfftfreq(b, device=dev) ** 2     # squared frequency
    low = torch.exp(-f2 / (2 * LOWPASS ** 2))
    t = torch.arange(-24, 25, device=dev) / 20                       # in-plane peak refined on a grid of 1/20 pixel
    chunk = 2 ** 25 // (cand.shape[1] * b ** 2)                      # patches correlated at a time, for memory only
    out = [torch.zeros(0, 4)]                                        # for a call without patches
    for i0 in range(0, len(q), chunk):
        sl = slice(i0, i0 + chunk)
        c, y, x = cand[sl], ys[sl], xs[sl]
        ok = c >= 0
        ar = torch.arange(len(c), device=dev)
        FA = _spectra(_stacks(LA, c.clamp(min=0), y + pre[0], x + pre[1], b), win)
        FB = _spectra(_stacks(LB, q[sl, None], y, x, b), win)
        Rs = low * _cross_power(FA, FB)
        C = torch.fft.irfft2(Rs, s=(b, b)).flatten(2)
        pk, idx = C.max(2)
        pk = (pk / (C.std(2) + 1e-6)).masked_fill(~ok, -1.0)
        best = pk.argmax(1)
        ends = torch.nn.functional.pad(ok, (1, 1))                   # no candidate beyond either end
        inner = ends[ar, best] & ends[ar, best + 2]
        iy, ix = idx[ar, best] // b, idx[ar, best] % b
        k = _upsampled(Rs[ar, best], iy[:, None] + t, ix[:, None] + t, b).flatten(1).argmax(1)
        fy, fx = iy + t[k // len(t)], ix + t[k % len(t)]
        # sub-plane depth: the correlation at the peak falls off about linearly on both sides of the true depth
        near = (best[:, None] + torch.arange(-1, 2, device=dev)).clamp(0, c.shape[1] - 1)
        h = _upsampled(Rs[ar[:, None], near], fy[:, None, None], fx[:, None, None], b).flatten(1)
        dz = 0.5 * (h[:, 2] - h[:, 0]) / (h.amax(1) - h.amin(1) + 1e-6)
        fy, fx = torch.where(fy > b / 2, fy - b, fy), torch.where(fx > b / 2, fx - b, fx)
        out.append(torch.stack([best + dz, fy + pre[0], fx + pre[1], pk[ar, best] * inner], 1).cpu())
    return torch.cat(out).numpy()


def _patch_grid(vA, vB, b, pre):
    """Corners (y, x) of the b x b patches of B, half a patch apart.

    Over 98 % of each patch lies in B's coverage and, shifted by pre, in A's.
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


def _patches(block, s, t, b, pre, depths_mm):
    """Corners y, x and first planes q of the b x b patches of B, and topA, the first plane of A where each may be found.

    The patches lie on _patch_grid, at depths_mm under B's cut surface, and end no deeper than its deep.
    """
    sA, vA = data.geometry(block, s)
    sB, vB = data.geometry(block, t)
    ys, xs = _patch_grid(vA, vB, b, pre)
    topA = _medians(sA, ys + pre[0], xs + pre[1], b) + block.margin
    depths = np.array([[int(round(d / block.vox))] for d in depths_mm])
    q = np.rint(_medians(sB, ys, xs, b)).astype(int) + depths                                     # (depths, patches)
    use = q + 2 <= block.windows[t].deep
    return [np.broadcast_to(v, q.shape)[use] for v in (ys, xs, q, topA)]


def _planes(x, y, v, agree):
    """Planes v = c0 + c1 x + c2 y of coarse matches, one per axis, and the matches less than agree off them.

    x, y in working pixels, v (N, 3) the offsets in depth, y and x, and agree (3) for each of these. RANSAC with a capped
    cost (Torr and Zisserman, 2000) and a ridge on the tilts. For each of TRIPLES samples of three matches, the matches less
    than agree off the least tilted planes through them are fitted by least squares with the ridge. The fit with the
    smallest sum of squared distances capped at agree, ridge included, gives the planes.
    """
    A, v = np.c_[np.ones_like(x), x, y], v / agree                   # distances in units of agree
    R = agree[0] / TILT * np.eye(3)[1:]
    level = np.zeros((2, 3))
    rng, best = np.random.default_rng(0), np.inf
    for _ in range(TRIPLES):
        i = rng.choice(len(v), 3, replace=False)
        p = np.linalg.lstsq(np.r_[A[i], 1e-6 * R], np.r_[v[i], level], rcond=None)[0]
        k = np.linalg.norm(v - A @ p, axis=1) < 1
        p = np.linalg.lstsq(np.r_[A[k], R], np.r_[v[k], level], rcond=None)[0]
        cost = (np.minimum(np.linalg.norm(v - A @ p, axis=1), 1) ** 2).sum() + ((R @ p) ** 2).sum()
        if cost < best:
            best, c = cost, p
    return c * agree, np.linalg.norm(v - A @ c, axis=1) < 1


def keep(c):
    """The matches of the correspondence set c that the placement uses. Raises NoOverlap when they are too few."""
    g = c["peak"] > PEAK
    if g.sum() < MIN_PLACES:
        raise NoOverlap(f"{g.sum()} of {len(g)} dense matches kept, fewer than {MIN_PLACES}")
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


def _shift(block, s, t, LA, LB):
    """Shift (y, x), in working pixels, between the two slabs of match_pair as a whole.

    From the phase correlation of all their planes together, at every depth offset, on pixels of SHIFT_MM. Only the tiles
    of both count, fading out towards their outline, which would show a shift of its own.
    """
    f, pool = max(1, int(round(SHIFT_MM / block.vox))), torch.nn.functional.avg_pool2d
    both = torch.as_tensor(data.geometry(block, s)[1] & data.geometry(block, t)[1], device=LA.device)
    both = pool(both[None].float(), f) == 1                          # pixels covered whole
    win = (2 * pool(both.float(), 25, 1, 12) - 1).clamp(min=0) * both         # fades out over 1 mm
    size = [2 * n for n in win.shape[1:]]                            # room for every shift

    def spectra(L):
        m = pool(L, f)
        F = torch.fft.rfft2((m - (m * win).sum((1, 2), keepdim=True) / win.sum()) * win, s=size)
        F = F / (F.abs() + 0.01 * F.abs().mean())                    # a plane of one value adds nothing
        return torch.fft.fft(F, n=len(LA) + len(LB), dim=0)

    C = torch.fft.irfft2(torch.fft.ifft(spectra(LA) * spectra(LB).conj(), dim=0), s=size).flatten(1)
    C = C / C.std(1, keepdim=True)                                   # one row per depth offset
    y, x = divmod(int(C.argmax()) % C.shape[1], size[1])
    return [f * (k - n if k >= n // 2 else k) for k, n in zip((y, x), size)]


def _coarse(block, s, t, LA, LB, b, pre):
    """Depth offset zA - zB of the two slabs of match_pair, as a plane's coefficients (_planes), and their shift (y, x).

    b x b patches at B's two shallowest depths, which are still in the overlap after a thick cut, are searched around the
    shift pre in all of A's planes from the margin under its cut surface down to deep_a. Raises NoOverlap when too few of
    them agree.
    """
    ys, xs, q, topA = _patches(block, s, t, b, pre, DEPTHS_MM[:2])
    if not len(q):
        raise NoOverlap(f"with slab {t} moved by {np.hypot(*pre) * block.vox:.1f} mm, no coarse patch lies in tiles of both "
                        "slabs and above deep_mm")
    cand = np.arange(block.windows[s].deep_a - 1)                    # first planes of A's three-plane stacks down to deep_a
    cand = np.where(cand >= topA[:, None], cand, -1)
    plane, dy, dx, peak = correlate(LA, LB, q, ys, xs, cand, pre, b).T
    g = peak > PEAK
    if g.sum() < MIN_PLACES:
        raise NoOverlap(f"{g.sum()} of {len(g)} coarse matches kept, fewer than {MIN_PLACES}")
    v = np.c_[plane - q, dy, dx][g]
    c, k = _planes(xs[g] + b / 2, ys[g] + b / 2, v, np.array(AGREE_MM) / block.vox)
    places = len({*zip(ys[g][k], xs[g][k])})
    if places < MIN_PLACES or k.sum() < SHARE * len(v):
        raise NoOverlap(f"{k.sum()} of {len(v)} kept coarse matches agree, at {places} places: too few")
    return c[:, 0], np.rint(np.median(v[k, 1:], axis=0)).astype(int)


def match_pair(block, s, t, LA, LB):
    """Dense matches between slab s (A) and a newer slab t (B), as a correspondence set.

    LA, LB: log10 mu_s of the two slabs on the working grid (data.load_log), torch tensors on one device. Raises NoOverlap
    when the two slabs share no tissue, and ValueError when the matches show that the depth voxels of the two disagree.
    """
    b = int(round(PATCH_MM / block.vox))
    offset, pre = _coarse(block, s, t, LA, LB, b, _shift(block, s, t, LA, LB))
    # dense pass
    deep_a, search = block.windows[s].deep_a, int(round(SEARCH_MM / block.vox))
    ys, xs, q, topA = _patches(block, s, t, b, pre, DEPTHS_MM)
    fit = np.rint(q + offset[0] + offset[1] * (xs + b / 2) + offset[2] * (ys + b / 2)).astype(int)
    cand = fit[:, None] + np.arange(-search, search + 1)
    ok = (cand >= topA[:, None]) & (cand + 2 <= deep_a)
    u = ok[:, search - 1] & ok[:, search + 1]                        # the fitted depth is not at an end of the search
    ys, xs, q, fit, cand, ok = (v[u] for v in (ys, xs, q, fit, cand, ok))
    plane, dy, dx, peak = correlate(LA, LB, q, ys, xs, np.where(ok, cand, -1), pre, b).T
    yB, xB = ys + b / 2, xs + b / 2
    zA = fit - search + plane + 1                                    # + 1: the middle of the three planes, as zB = q + 1
    c = dict(zB=q + 1.0, yB=yB, xB=xB, zA=zA, yA=yB + dy, xA=xB + dx, peak=peak, s=s, t=t)
    r = _depth_ratios(c, (peak > PEAK) & ok[:, -1])              # a search that deep_a cuts short finds deeper tissue too high
    if len(r) >= MIN_PLACES:
        low, mid, high = np.percentile(r, (25, 50, 75))
        if low > 1 + SCALE_TOL or high < 1 - SCALE_TOL:
            raise ValueError(f"1 mm of depth in slab {t} is {mid:.2f} mm in slab {s}: res_um is wrong in one of them")
    return c
