"""The block, its slabs and their cut surfaces (docs/TILESTACK.md, Block JSON, Grid and Cut surface)."""
import json
import os
from dataclasses import dataclass

import h5py
import numpy as np
from scipy.ndimage import uniform_filter

# the keys of the block JSON and the types of their values
KEYS = {"slab_file": str, "work": str, "slabs": list, "neighbours": int, "margin_mm": (int, float),
        "deep_mm": (int, float), "deep_a_mm": (int, float)}
GRID_MM = 0.02                     # working voxel: the whole number of in-plane slab voxels nearest 0.02 mm
SURFACE_MM = 0.1                   # in-plane mean of mu_s for the cut surface, against speckle
SURFACE_STEP = 0.2                 # least rise of log10 mu_s at a cut surface
# mu_s floors before log10, um^-1: low for the cut surface, so that faint water over the cut keeps its step to the
# tissue; higher for the matcher, so that the voxels without data a patch may hold (up to 2 %) lie nearer the tissue
SURFACE_FLOOR = 1e-6
MATCH_FLOOR = 1e-5


@dataclass(frozen=True)
class Window:
    """The imaging window of one slab: the planes of its file and its working planes."""
    planes: int
    res_mm: float                  # spacing of the file planes
    ratio: float                   # file planes per working plane
    nz: int                        # working planes
    deep: int                      # deep_mm and deep_a_mm in working planes, at most the last plane but two
    deep_a: int


@dataclass(frozen=True)
class Block:
    """A block JSON and the working grid of its slab files (docs/TILESTACK.md, Block JSON and Grid)."""
    json: dict                     # the block JSON as read
    slab_file: str
    work: str
    slabs: tuple
    neighbours: int
    windows: dict                  # slab -> Window
    size: tuple                    # in-plane size of the slab files (y, x)
    res_mm: tuple                  # voxel of the registered volume, mm (z, y, x): the finest depth voxel of the slabs
    vox: float                     # working voxel, mm
    # voxels of the volume per working voxel (z, y, x). In-plane, working index p averages file indices p f to p f + f - 1,
    # so it lies at file index (p + 0.5) f - 0.5
    factor: tuple
    ny: int                        # in-plane size of the working grid
    nx: int
    margin: int                    # margin_mm in working planes


def read_json(path):
    """The JSON object in the file at path, UTF-8 with or without a byte order mark."""
    if not os.path.isfile(path):
        raise ValueError(f"{path}: no such file")
    try:
        with open(path, encoding="utf-8-sig") as f:
            value = json.load(f)
    except ValueError as e:
        raise ValueError(f"{path}: {e}") from None
    if not isinstance(value, dict):
        raise ValueError(f"{path}: not a JSON object")
    return value


def write_json(value, path):
    """Write value to the file at path as JSON."""
    with open(path, "w") as f:
        json.dump(value, f, indent=1)


def _slabs(slab_file, slabs):
    """Shape and voxel in mm of every slab file {slab: (shape, voxel)}, both (z, y, x)."""
    found = {}
    for s in slabs:
        path = slab_file.format(s)
        if not os.path.isfile(path):
            raise ValueError(f"slab {s}: {path}: no such file")
        try:
            f = h5py.File(path, "r")
        except OSError as e:
            raise ValueError(f"slab {s}: {path} cannot be read as HDF5 (in MATLAB, save with -v7.3): {e}") from None
        with f:
            if "M" not in f or f["M"].ndim != 3:
                raise ValueError(f"slab {s}: {path} holds no 3-D volume M")
            um = np.ravel(f["res_um"]).astype(float) if "res_um" in f else np.zeros(0)
            if um.size != 3 or not (um > 0).all():
                raise ValueError(f"slab {s}: {path}: res_um must hold the voxel (x, y, depth) in um, three positive values")
            found[s] = (f["M"].shape, tuple(float(v) / 1000 for v in um[::-1]))
        a, b = found[slabs[0]], found[s]
        if a[0][1:] != b[0][1:] or not np.allclose(a[1][1:], b[1][1:], rtol=1e-6, atol=0):
            raise ValueError(f"slabs {slabs[0]} and {s} differ in size or voxel in x or y: {a} and {b}, shape and voxel in mm "
                             "(z, y, x)")
    return found


def load_block(path):
    """The block that the block JSON at path describes, with its slab files checked. Makes the work folder.

    Raises ValueError for a block tilestack cannot use.
    """
    raw = read_json(path)
    missing = [k for k in KEYS if k not in raw]
    if missing:
        raise ValueError(f"{path}: the block JSON lacks {', '.join(missing)}")
    wrong = [k for k, kind in KEYS.items() if isinstance(raw[k], bool) or not isinstance(raw[k], kind)]
    if wrong or not all(type(s) is int for s in raw["slabs"]):
        raise ValueError(f"{path}: {', '.join(wrong) or 'slabs'} of the wrong type: slab_file and work are paths, slabs a "
                         "list of slab numbers, neighbours a whole number and the _mm keys numbers")
    slab_file, slabs, neighbours = raw["slab_file"], raw["slabs"], raw["neighbours"]
    if len(slabs) < 2 or len(set(slabs)) < len(slabs) or min(slabs) < 0 or max(slabs) > 999:
        raise ValueError(f"slabs must list two or more slab numbers from 0 to 999, each once: {slabs}")
    try:
        files = {slab_file.format(s) for s in slabs}
    except (AttributeError, IndexError, KeyError, TypeError, ValueError):
        raise ValueError(f"slab_file must be a Python format string of the slab number, as in slab_{{:03d}}.mat: "
                         f"{slab_file}") from None
    if len(files) < len(slabs):
        raise ValueError(f"slab_file must give each slab its own file, as in slab_{{:03d}}.mat: {slab_file}")
    if neighbours < 1:
        raise ValueError(f"neighbours must be 1 or more: {neighbours}")
    found = _slabs(slab_file, slabs)
    (_, *size), (_, vy, vx) = found[slabs[0]]
    if not np.isclose(vy, vx, rtol=1e-6):
        raise ValueError(f"the x and y voxels must be equal: {vx * 1000:g} and {vy * 1000:g} um")
    f = max(1, int(round(GRID_MM / vx)))
    vox = vx * f
    margin, deep, deep_a = (int(round(raw[k] / vox)) for k in ("margin_mm", "deep_mm", "deep_a_mm"))
    windows = {}
    for s, ((planes, *_), (vz, *_)) in found.items():
        ratio = round(vox / vz, 6)
        nz = int(planes * vz / vox + 1e-3)                    # 1e-3: res_um may be in single precision
        if nz < 9:
            raise ValueError(f"slab {s}: a window of {planes} planes of {vz * 1000:g} um is too shallow, it must hold at least "
                             f"{9 * vox:g} mm")
        windows[s] = Window(planes=planes, res_mm=vz, ratio=ratio, nz=nz, deep=min(deep, nz - 3), deep_a=min(deep_a, nz - 3))
    last = max(w.nz for w in windows.values()) - 3
    if not 6 <= deep <= deep_a <= last:                       # 6: the end of the shallowest patch under a cut in plane 0
        raise ValueError(f"deep_mm ({raw['deep_mm']}) must be at least {6 * vox:g} mm, and deep_a_mm ({raw['deep_a_mm']}) at "
                         f"least deep_mm and at most {last * vox:g} mm, the last plane but two of the deepest window")
    if not 0 <= margin < deep:
        raise ValueError(f"margin_mm ({raw['margin_mm']}) must be at least 0 and less than deep_mm")
    res_mm = (min(w.res_mm for w in windows.values()), vx, vx)
    os.makedirs(raw["work"], exist_ok=True)
    return Block(json=raw, slab_file=slab_file, work=raw["work"], slabs=tuple(slabs), neighbours=neighbours, windows=windows,
                 size=tuple(size), res_mm=res_mm, vox=vox, factor=(round(vox / res_mm[0], 6), f, f), ny=size[0] // f,
                 nx=size[1] // f, margin=margin)


def check_work(block, settings):
    """Record the settings of the caches in block.work, or stop if they differ from those recorded."""
    path = f"{block.work}/settings.json"
    settings = json.loads(json.dumps(settings))
    if not os.path.exists(path):
        write_json(settings, path)
        return
    old = read_json(path)
    diff = sorted(k for k in set(old) | set(settings) if old.get(k) != settings.get(k))
    if diff:
        raise ValueError(f"the caches in {block.work} were made with other settings ({', '.join(diff)}): use an empty "
                         "work folder")


def write_cache(path, write, *args, **kwargs):
    """Write a cache through path.part, so that a stopped run leaves no partial cache."""
    with open(path + ".part", "wb") as f:
        write(f, *args, **kwargs)
    os.replace(path + ".part", path)


def _finite(a):
    a[~np.isfinite(a)] = 0
    return a


def load(block, s):
    """mu_s of slab s at the voxel of its file, float32 (z, y, x), 0 where it is not finite."""
    with h5py.File(block.slab_file.format(s), "r") as f:
        return _finite(f["M"].astype(np.float32)[()])


def _depth_weights(w):
    """Weights (nz, planes) of the file planes of window w in its working planes.

    A working plane is the mean of the file planes it spans. File planes thicker than it are interpolated linearly.
    """
    p, k = np.arange(w.nz)[:, None], np.arange(w.planes)
    if w.ratio >= 1:
        W = np.minimum((p + 1) * w.ratio, k + 1) - np.maximum(p * w.ratio, k)
    else:
        W = 1 - np.abs(np.clip((p + 0.5) * w.ratio - 0.5, 0, w.planes - 1) - k)
    W = np.clip(W, 0, None)
    return (W / W.sum(1, keepdims=True)).astype(np.float32)


def load_grid(block, s):
    """mu_s of slab s on the working grid, cached unless its file is on it."""
    w, f = block.windows[s], block.factor[1]
    if f == 1 and w.ratio == 1:
        return load(block, s)
    path = f"{block.work}/grid_{s:03d}.npy"
    if not os.path.exists(path):
        W, out = _depth_weights(w), np.empty((w.nz, block.ny, block.nx), np.float32)
        with h5py.File(block.slab_file.format(s), "r") as h:
            for j in range(0, block.ny, 64):                  # 64 working rows at a time
                b = _finite(h["M"].astype(np.float32)[:, j * f:min(j + 64, block.ny) * f, :block.nx * f])
                b = b.reshape(w.planes, -1, f, block.nx, f).mean((2, 4))
                out[:, j:j + 64] = np.tensordot(W, b, 1)
        write_cache(path, np.save, out)
    return np.load(path)


def load_log(block, s):
    """log10 mu_s of slab s on the working grid, as the matcher reads it."""
    M = load_grid(block, s)
    np.clip(M, MATCH_FLOOR, None, out=M)
    np.log10(M, out=M)
    return M


def surface(M, vox, deep):
    """Cut surface and coverage mask of M (z, y, x) on a working grid of vox mm (docs/TILESTACK.md, Cut surface).

    The surface is a float32 plane index per pixel, at most deep, and 1 outside the coverage mask. It is where log10
    mu_s rises most, not a level, since the water above the cut reads brighter the less signal lies under it. Without a
    clear rise, as when the tissue reaches above the window or the window holds none, the surface is plane 0.
    """
    valid = M.max(0) > 0
    n = 2 * int(SURFACE_MM / 2 / vox) + 1                               # the odd number of pixels nearest SURFACE_MM
    L = np.log10(np.clip(uniform_filter(M[:deep + 3], (1, n, n)), SURFACE_FLOOR, None))
    J = np.minimum(np.minimum(L[:-2], L[1:-1]), L[2:])                  # the three planes from z down
    J[0] = SURFACE_STEP                                                # plane 0 wins where no rise is larger
    J[1] -= L[0]
    J[2] -= np.maximum(L[0], L[1])
    J[3:] -= np.maximum(np.maximum(L[:-5], L[1:-4]), L[2:-3])          # the three planes over z
    return np.where(valid, J.argmax(0), 1).astype(np.float32), valid


def geometry(block, s):
    """Cut surface and coverage mask of slab s on the working grid, cached."""
    path = f"{block.work}/geom_{s:03d}.npz"
    if not os.path.exists(path):
        surf, valid = surface(load_grid(block, s), block.vox, block.windows[s].deep)
        if not valid.any():
            raise ValueError(f"slab {s}: M holds no positive value")
        write_cache(path, np.savez_compressed, surf=surf, valid=valid)
    z = np.load(path)
    return z["surf"], z["valid"]
