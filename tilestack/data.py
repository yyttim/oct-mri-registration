"""The block, its slabs and their cut surfaces (docs/TILESTACK.md, Block JSON, Grid and Cut surface)."""
import json
import os
from dataclasses import dataclass

import h5py
import numpy as np
from scipy.ndimage import distance_transform_edt, median_filter

# the keys of the block JSON and the types of their values
KEYS = {"slab_file": str, "work": str, "slabs": list, "neighbours": int, "margin_mm": (int, float),
        "deep_mm": (int, float), "deep_a_mm": (int, float)}
GRID_MM = 0.02                     # working voxel: the whole number of in-plane slab voxels nearest 0.02 mm
PAD_MM = 0.64                      # in-plane padding of the output grid around the slab files
SURFACE_TOL_MM = 0.06              # how far a surface pixel may lie off the median of its 3 x 3 neighbourhood
# mu_s floors before log10, um^-1: low for the cut surface, so that faint water over the cut keeps its step to the
# tissue; higher for the matcher, so that the voxels without data a patch may hold (up to 2 %) lie nearer the tissue
SURFACE_FLOOR = 1e-6
MATCH_FLOOR = 1e-5


@dataclass(frozen=True)
class Block:
    """A block JSON and the working grid of its slab files (docs/TILESTACK.md, Block JSON and Grid)."""
    json: dict                     # the block JSON as read
    slab_file: str
    work: str
    slabs: tuple
    neighbours: int
    shape: tuple                   # of the slab files (z, y, x)
    res_mm: tuple                  # voxel of the slab files, mm (z, y, x)
    vox: float                     # working voxel, mm
    # file voxels per working voxel (z, y, x): working index p averages file indices p f to p f + f - 1, so it lies at
    # file index (p + 0.5) f - 0.5
    factor: tuple
    nz: int                        # the working grid: planes of the window and in-plane size
    ny: int
    nx: int
    margin: int                    # margin_mm, deep_mm and deep_a_mm in working planes
    deep: int
    deep_a: int
    pad: int                       # PAD_MM in working pixels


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


def _slabs(slab_file, slabs):
    """Shape and voxel in mm of the slab files, both (z, y, x)."""
    found = {}
    for s in slabs:
        path = slab_file.format(s)
        if not os.path.isfile(path):
            raise ValueError(f"slab {s}: {path}: no such file")
        try:
            f = h5py.File(path, "r")
        except OSError as e:
            raise ValueError(f"slab {s}: {path}: {e}") from None
        with f:
            if "M" not in f or f["M"].ndim != 3:
                raise ValueError(f"slab {s}: {path} holds no 3-D volume M")
            um = np.ravel(f["res_um"]).astype(float) if "res_um" in f else np.zeros(0)
            if um.size != 3 or not (um > 0).all():
                raise ValueError(f"slab {s}: {path}: res_um must hold the voxel (x, y, depth) in um, three positive values")
            found[s] = (f["M"].shape, tuple(float(v) / 1000 for v in um[::-1]))
    if len(set(found.values())) > 1:
        raise ValueError(f"the slabs differ in shape or voxel: {found}")
    return found[slabs[0]]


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
    if len(slabs) < 2 or len(set(slabs)) < len(slabs):
        raise ValueError(f"slabs must list two or more slab numbers, each once: {slabs}")
    try:
        files = {slab_file.format(s) for s in slabs}
    except (AttributeError, IndexError, KeyError, TypeError, ValueError):
        raise ValueError(f"slab_file must be a Python format string of the slab number, as in slab_{{:03d}}.mat: "
                         f"{slab_file}") from None
    if len(files) < len(slabs):
        raise ValueError(f"slab_file must give each slab its own file, as in slab_{{:03d}}.mat: {slab_file}")
    if neighbours < 1:
        raise ValueError(f"neighbours must be 1 or more: {neighbours}")
    shape, res_mm = _slabs(slab_file, slabs)
    fxy = max(1, int(round(GRID_MM / res_mm[2])))
    vox = res_mm[2] * fxy
    factor = (int(round(vox / res_mm[0])), fxy, fxy)
    if not np.isclose(res_mm[1], res_mm[2], rtol=1e-6) or not np.isclose(factor[0] * res_mm[0], vox, rtol=1e-6):
        raise ValueError(f"the voxel {[v * 1000 for v in res_mm[::-1]]} um (x, y, depth) has no working grid: x and y must be "
                         f"equal and the depth voxel must divide {vox * 1000:g} um")
    nz, ny, nx = (n // f for n, f in zip(shape, factor))
    margin, deep, deep_a = (int(round(raw[k] / vox)) for k in ("margin_mm", "deep_mm", "deep_a_mm"))
    if deep_a + 2 >= nz:
        raise ValueError(f"deep_a_mm ({raw['deep_a_mm']}) must lie above the last two planes of the window, at most "
                         f"{(nz - 3) * vox:g} mm")
    if deep >= nz:
        raise ValueError(f"deep_mm ({raw['deep_mm']}) must lie inside the window, at most {(nz - 1) * vox:g} mm")
    os.makedirs(raw["work"], exist_ok=True)
    return Block(json=raw, slab_file=slab_file, work=raw["work"], slabs=tuple(slabs), neighbours=neighbours, shape=shape,
                 res_mm=res_mm, vox=vox, factor=factor, nz=nz, ny=ny, nx=nx, margin=margin, deep=deep, deep_a=deep_a,
                 pad=int(round(PAD_MM / vox)))


def check_work(block, settings):
    """Record the settings of the caches in block.work, or stop if they differ from those recorded."""
    path = f"{block.work}/settings.json"
    settings = json.loads(json.dumps(settings))
    if not os.path.exists(path):
        json.dump(settings, open(path, "w"), indent=1)
        return
    old = json.load(open(path))
    diff = sorted(k for k in set(old) | set(settings) if old.get(k) != settings.get(k))
    if diff:
        raise ValueError(f"the caches in {block.work} were made with other settings ({', '.join(diff)}): use an empty "
                         "work folder")


def write_cache(path, write, *args, **kwargs):
    """Write a cache through path.part, so that a stopped run leaves no partial cache."""
    with open(path + ".part", "wb") as f:
        write(f, *args, **kwargs)
    os.replace(path + ".part", path)


def load(block, s):
    """mu_s of slab s at the voxel of its file, float32 (z, y, x)."""
    with h5py.File(block.slab_file.format(s), "r") as f:
        return f["M"][()].astype(np.float32)


def load_grid(block, s):
    """mu_s of slab s on the working grid, averaged over block.factor voxels along (z, y, x), cached unless they are 1."""
    if block.factor == (1, 1, 1):
        return load(block, s)
    path = f"{block.work}/grid_{s:03d}.npy"
    if not os.path.exists(path):
        fz, fy, fx = block.factor
        out = np.empty((block.nz, block.ny, block.nx), np.float32)
        with h5py.File(block.slab_file.format(s), "r") as f:
            for j in range(block.ny):
                b = f["M"][:block.nz * fz, j * fy:(j + 1) * fy, :block.nx * fx].astype(np.float32)
                out[:, j] = b.reshape(block.nz, fz, fy, block.nx, fx).mean((1, 2, 4))
        write_cache(path, np.save, out)
    return np.load(path)


def load_log(block, s):
    """log10 mu_s of slab s on the working grid, as the matcher reads it."""
    M = load_grid(block, s)
    np.clip(M, MATCH_FLOOR, None, out=M)
    np.log10(M, out=M)
    return M


def surface(M, vox):
    """Cut surface and coverage mask of M (z, y, x) on a working grid of vox mm (docs/TILESTACK.md, Cut surface).

    The surface is a float32 plane index per pixel, 1 outside the coverage mask. It is where log10 mu_s rises most,
    not a level, since the water above the cut reads brighter the less signal lies under it.
    """
    valid = M[M.shape[0] // 2] > 0
    L = np.log10(np.clip(M, SURFACE_FLOOR, None))
    J = np.minimum(np.minimum(L[:-2], L[1:-1]), L[2:])                  # the three planes from z down
    J[0] = -np.inf
    J[1] -= L[0]
    J[2] -= np.maximum(L[0], L[1])
    J[3:] -= np.maximum(np.maximum(L[:-5], L[1:-4]), L[2:-3])          # the three planes over z
    del L
    S = J.argmax(0).astype(np.float32)
    del J
    iy, ix = distance_transform_edt(~valid, return_distances=False, return_indices=True)
    med = median_filter(S[iy, ix], size=3, mode="nearest")
    tol = round(SURFACE_TOL_MM / vox, 6)                                # planes
    return np.where(valid & (np.abs(S - med) > tol), med, S).astype(np.float32), valid


def geometry(block, s):
    """Cut surface and coverage mask of slab s on the working grid, cached."""
    path = f"{block.work}/geom_{s:03d}.npz"
    if not os.path.exists(path):
        surf, valid = surface(load_grid(block, s), block.vox)
        write_cache(path, np.savez_compressed, surf=surf, valid=valid)
    z = np.load(path)
    return z["surf"], z["valid"]
