"""Mosaic tile layout of the slabs: rows x cols tiles of W x H working pixels with top-left corners x = X0 + j PX + i SX,
y = Y0 + i PY + j SY (row i along y, column j along x), the same in every slab. A pixel belongs to the tile whose centre
is nearest in lattice coordinates.
"""
import json
import os

import numpy as np

from . import data


def _runs(v):
    """Values, lengths and starts of the runs of constant value in a 1-D integer array, those longer than a tenth of the
    longest. The short runs at the ends of an edge come from the neighbouring tile column or row of a rotated lattice."""
    cut = np.r_[0, np.nonzero(np.diff(v))[0] + 1, len(v)]
    val, n, start = v[cut[:-1]], np.diff(cut), cut[:-1]
    keep = n > 0.1 * n.max()
    return val[keep], n[keep], start[keep]


class Layout:
    def __init__(self, X0, Y0, PX, PY, SX, SY, W, H, rows, cols, exists=None):
        self.X0, self.Y0, self.PX, self.PY, self.SX, self.SY = X0, Y0, PX, PY, SX, SY
        self.W, self.H, self.rows, self.cols = W, H, rows, cols
        self.n = rows * cols
        self.exists = exists or {}            # slab -> list of tile ids present in that slab's mosaic
        self._A = np.array([[PX, SX], [SY, PY]])
        self._cellmap = {}

    def corner(self, i, j):
        return self.X0 + j * self.PX + i * self.SX, self.Y0 + i * self.PY + j * self.SY

    def lattice(self, x, y):
        """Continuous lattice coordinates (i, j) of points, tile centres at integers."""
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
        """For every lattice cell, the id of the nearest tile present in slab s (itself if present)."""
        if s not in self._cellmap:
            g = self.present(s)
            ii, jj = np.nonzero(g)
            I, J = np.mgrid[0:self.rows, 0:self.cols]
            d = (I[..., None] - ii) ** 2 + (J[..., None] - jj) ** 2
            k = d.argmin(-1)
            self._cellmap[s] = ii[k] * self.cols + jj[k]
        return self._cellmap[s]

    def cell(self, x, y, s):
        """Tile id of points of slab s: the tile of their lattice cell or, where slab s lacks that tile, the nearest tile
        it has."""
        i, j = self.lattice(x, y)
        i = np.clip(np.rint(i), 0, self.rows - 1).astype(int)
        j = np.clip(np.rint(j), 0, self.cols - 1).astype(int)
        return self.cellmap(s)[i, j]

    def to_dict(self):
        return dict(X0=self.X0, Y0=self.Y0, PX=self.PX, PY=self.PY, SX=self.SX, SY=self.SY, W=self.W, H=self.H,
                    rows=self.rows, cols=self.cols, exists={str(k): v for k, v in self.exists.items()})


def present_tiles(lay, masks):
    """The tiles present in each slab: those whose PX x PY box around the tile centre is more than 90 % covered by the
    slab's coverage mask."""
    for s, m in masks.items():
        ok = []
        for i in range(lay.rows):
            for j in range(lay.cols):
                x0, y0 = lay.corner(i, j)
                xa, xb = int(round(x0 + lay.W / 2 - lay.PX / 2)), int(round(x0 + lay.W / 2 + lay.PX / 2))
                ya, yb = int(round(y0 + lay.H / 2 - lay.PY / 2)), int(round(y0 + lay.H / 2 + lay.PY / 2))
                xa, ya = max(xa, 0), max(ya, 0)
                sub = m[ya:yb, xa:xb]
                if sub.size and sub.mean() > 0.9:
                    ok.append(i * lay.cols + j)
        lay.exists[s] = ok
    return lay


def _staircase(v, n, step, v0, pitch, size):
    """Whether the runs of one edge form a staircase, one run per tile row (or column). The runs lie within a working
    pixel of the fitted line and step by more than a working pixel on average. Every run but the outermost is one pitch
    long within two working pixels, and the outermost, which spans the whole tile, is shorter than two pitches."""
    other = n[1:] if step > 0 else n[:-1]
    return (np.abs(v - v0 - step * np.arange(len(v))).max() <= 1 and abs(int(v[-1]) - int(v[0])) > len(v) - 1
            and np.abs(other - pitch).max() <= 2 and size < 2 * pitch)


def fit_layout(masks):
    """Tile lattice from the outline of the union of the coverage masks {slab: bool (y, x)}. Each tile row is one run of
    the left edge and each tile column one run of the top edge. Raises ValueError unless both edges form a staircase of
    at least three runs."""
    U = np.zeros_like(next(iter(masks.values())), bool)
    for m in masks.values():
        U |= m
    ys = np.nonzero(U.any(1))[0]; xs = np.nonzero(U.any(0))[0]
    lv, ln, ls = _runs(U[ys].argmax(1))
    tv, tn, ts = _runs(U[:, xs].argmax(0))
    if len(lv) >= 3 and len(tv) >= 3:
        SX, X0 = np.polyfit(np.arange(len(lv)), lv.astype(float), 1)
        SY, Y0 = np.polyfit(np.arange(len(tv)), tv.astype(float), 1)
        PY = np.polyfit(np.arange(1, len(lv)), ys[ls[1:]].astype(float), 1)[0]     # run starts advance by one pitch
        PX = np.polyfit(np.arange(1, len(tv)), xs[ts[1:]].astype(float), 1)[0]
        H = float(ln[0] if SX > 0 else ln[-1])            # the outermost run spans the whole tile
        W = float(tn[0] if SY > 0 else tn[-1])
        if _staircase(lv, ln, SX, X0, PY, H) and _staircase(tv, tn, SY, Y0, PX, W):
            return present_tiles(Layout(float(X0), float(Y0), float(PX), float(PY), float(SX), float(SY), W, H, len(lv),
                                        len(tv)), masks)
    raise ValueError("the coverage outline is not the staircase of a full tile lattice that steps by more than a working "
                     "pixel per tile row and column: give the lattice from the acquisition metadata with --layout")


def layout(spec=None):
    """Cached tile layout of the slabs on the working grid. spec: the lattice from the acquisition metadata (X0, Y0, PX, PY,
    SX, SY, W, H in pixels of the slab files, rows, cols), else fit_layout reads it from the coverage masks. The tiles
    present in each slab come from the coverage masks."""
    path = f"{data.WORK}/layout.json"
    if spec or not os.path.exists(path):
        if spec:
            f = data.FACTOR[2]                     # the working grid's factor in-plane (the same on x and y)
            spec = {k: (v - (f - 1) / 2) / f if k in ("X0", "Y0") else v / f if k in ("PX", "PY", "SX", "SY", "W", "H") else v
                    for k, v in spec.items()}
        masks = {s: data.geometry(s)[1] for s in data.SLABS}
        lay = present_tiles(Layout(**spec), masks) if spec else fit_layout(masks)
        json.dump(lay.to_dict(), open(path, "w"), indent=1)
    d = json.load(open(path))
    ex = {int(k): v for k, v in d.pop("exists").items()}
    return Layout(**d, exists=ex)
