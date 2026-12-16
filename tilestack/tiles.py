"""Mosaic tile layout of the slabs (docs/TILESTACK.md, Tile lattice).

All slabs share rows x cols tiles of W x H working pixels with top-left corners x = X0 + j PX + i SX,
y = Y0 + i PY + j SY, row i along y and column j along x. A pixel belongs to the tile whose centre is nearest in lattice
coordinates.
"""
import json
import os

import numpy as np

from . import data

LATTICE = ("X0", "Y0", "PX", "PY", "SX", "SY", "W", "H", "rows", "cols")      # the keys of a tile lattice


def _runs(v):
    """Values, lengths and starts of the runs in the 1-D integer array v that are longer than a tenth of the longest.

    The short runs at the ends of an edge come from the neighbouring tile column or row of a rotated lattice.
    """
    cut = np.r_[0, np.nonzero(np.diff(v))[0] + 1, len(v)]
    val, n, start = v[cut[:-1]], np.diff(cut), cut[:-1]
    keep = n > 0.1 * n.max()
    return val[keep], n[keep], start[keep]


class Layout:
    """Tile lattice and the tiles present in each slab, tile (i, j) having id i * cols + j."""

    def __init__(self, X0, Y0, PX, PY, SX, SY, W, H, rows, cols, exists=None):
        self.X0, self.Y0, self.PX, self.PY, self.SX, self.SY = X0, Y0, PX, PY, SX, SY
        self.W, self.H, self.rows, self.cols = W, H, rows, cols
        self.n = rows * cols
        self.exists = exists or {}            # slab -> ids of the tiles present in its mosaic
        # (j, i) -> (x, y) offset of tile (i, j)'s centre from tile (0, 0)'s; compose inverts it
        self._A = np.array([[PX, SX], [SY, PY]])
        self._cellmap = {}

    def corner(self, i, j):
        return self.X0 + j * self.PX + i * self.SX, self.Y0 + i * self.PY + j * self.SY

    def lattice(self, x, y):
        """Continuous lattice coordinates (i, j) of points (x, y), tile centres at integers."""
        cx = np.asarray(x, float) - self.X0 - self.W / 2
        cy = np.asarray(y, float) - self.Y0 - self.H / 2
        ji = np.linalg.solve(self._A, np.vstack([np.ravel(cx), np.ravel(cy)]))
        return ji[1].reshape(np.shape(x)), ji[0].reshape(np.shape(x))

    def present(self, s):
        """Boolean (rows, cols) grid of the tiles present in slab s."""
        g = np.zeros((self.rows, self.cols), bool)
        g.flat[np.asarray(self.exists[s])] = True
        return g

    def cellmap(self, s):
        """For every lattice cell, the id of the nearest tile present in slab s."""
        if s not in self._cellmap:
            g = self.present(s)
            ii, jj = np.nonzero(g)
            I, J = np.mgrid[0:self.rows, 0:self.cols]
            d = (I[..., None] - ii) ** 2 + (J[..., None] - jj) ** 2
            k = d.argmin(-1)
            self._cellmap[s] = ii[k] * self.cols + jj[k]
        return self._cellmap[s]

    def cell(self, x, y, s):
        """Tile id of points (x, y) of slab s: the tile present in s nearest to their lattice cell."""
        i, j = self.lattice(x, y)
        i = np.clip(np.rint(i), 0, self.rows - 1).astype(int)
        j = np.clip(np.rint(j), 0, self.cols - 1).astype(int)
        return self.cellmap(s)[i, j]

    def to_dict(self):
        return dict(X0=self.X0, Y0=self.Y0, PX=self.PX, PY=self.PY, SX=self.SX, SY=self.SY, W=self.W, H=self.H,
                    rows=self.rows, cols=self.cols, exists={str(k): v for k, v in self.exists.items()})


def present_tiles(lay, masks):
    """Set lay.exists[s] to the tiles with over 90 % of their central PX x PY box in the coverage mask of slab s."""
    for s, m in masks.items():
        ok = []
        for i in range(lay.rows):
            for j in range(lay.cols):
                x0, y0 = lay.corner(i, j)
                xa, xb = int(round(x0 + lay.W / 2 - lay.PX / 2)), int(round(x0 + lay.W / 2 + lay.PX / 2))
                ya, yb = int(round(y0 + lay.H / 2 - lay.PY / 2)), int(round(y0 + lay.H / 2 + lay.PY / 2))
                sub = m[max(ya, 0):max(yb, 0), max(xa, 0):max(xb, 0)]      # clipped at 0: a negative end would wrap
                if sub.size and sub.mean() > 0.9:
                    ok.append(i * lay.cols + j)
        if not ok:
            raise ValueError(f"slab {s}: no tile has over 90 % of its central box in the slab's coverage; check the lattice")
        lay.exists[s] = ok
    return lay


def _staircase(v, n, step, v0, pitch, size):
    """Whether the runs of one edge form a staircase, one run per tile row or column.

    The runs lie within a working pixel of the fitted line and step by more than a working pixel on average. Every run
    but the outermost is one pitch long within two working pixels, and the outermost, which spans the whole tile, is
    shorter than two pitches.
    """
    other = n[1:] if step > 0 else n[:-1]
    return (np.abs(v - v0 - step * np.arange(len(v))).max() <= 1 and abs(int(v[-1]) - int(v[0])) > len(v) - 1
            and np.abs(other - pitch).max() <= 2 and size < 2 * pitch)


def fit_layout(masks):
    """Tile lattice from the outline of the union of the coverage masks {slab: bool (y, x)}.

    Each tile row is one run of the left edge and each tile column one run of the top edge. Raises ValueError unless
    both edges form a staircase of at least three runs.
    """
    U = np.zeros_like(next(iter(masks.values())), bool)
    for m in masks.values():
        U |= m
    ys, xs = np.nonzero(U.any(1))[0], np.nonzero(U.any(0))[0]
    left_x, left_len, left_start = _runs(U[ys].argmax(1))
    top_y, top_len, top_start = _runs(U[:, xs].argmax(0))
    if len(left_x) >= 3 and len(top_y) >= 3:
        SX, X0 = np.polyfit(np.arange(len(left_x)), left_x.astype(float), 1)
        SY, Y0 = np.polyfit(np.arange(len(top_y)), top_y.astype(float), 1)
        PY = np.polyfit(np.arange(1, len(left_x)), ys[left_start[1:]].astype(float), 1)[0]   # run starts advance by a pitch
        PX = np.polyfit(np.arange(1, len(top_y)), xs[top_start[1:]].astype(float), 1)[0]
        H = float(left_len[0] if SX > 0 else left_len[-1])            # the outermost run spans the whole tile
        W = float(top_len[0] if SY > 0 else top_len[-1])
        if _staircase(left_x, left_len, SX, X0, PY, H) and _staircase(top_y, top_len, SY, Y0, PX, W):
            return present_tiles(Layout(float(X0), float(Y0), float(PX), float(PY), float(SX), float(SY), W, H,
                                        len(left_x), len(top_y)), masks)
    raise ValueError("the coverage outline is not the staircase of a full tile lattice that steps by more than a working "
                     "pixel per tile row and column: give the lattice from the acquisition metadata with --layout")


def layout(block, spec=None):
    """Tile layout of the slabs of block on the working grid, cached.

    spec: the lattice from the acquisition metadata, with rows, cols and X0, Y0, PX, PY, SX, SY, W, H in pixels of the
    slab files, or None to fit it to the coverage masks.
    """
    if spec is not None and sorted(spec) != sorted(LATTICE):
        raise ValueError(f"the tile lattice must give {', '.join(LATTICE)} and nothing else: {sorted(spec)}")
    path = f"{block.work}/layout.json"
    if spec or not os.path.exists(path):
        if spec:
            f = block.factor[2]                    # in-plane factor of the working grid, the same on x and y
            # working pixel j averages file pixels f j to f j + f - 1: a position v maps to (v - (f - 1) / 2) / f,
            # a length to v / f
            spec = {k: (v - (f - 1) / 2) / f if k in ("X0", "Y0") else v / f if k in ("PX", "PY", "SX", "SY", "W", "H") else v
                    for k, v in spec.items()}
        masks = {s: data.geometry(block, s)[1] for s in block.slabs}
        lay = present_tiles(Layout(**spec), masks) if spec else fit_layout(masks)
        json.dump(lay.to_dict(), open(path, "w"), indent=1)
    d = json.load(open(path))
    ex = {int(k): v for k, v in d.pop("exists").items()}
    return Layout(**d, exists=ex)
