"""Registration of the slabs of a block: run(), which python -m tilestack calls."""
import glob
import hashlib
import json
import os

import numpy as np
import torch

from . import compose, data, export, match, solve, tiles


def settings(block, device):
    """The settings the caches in block.work were made with, which data.check_work compares.

    The block JSON, the grid, the slab files (size, modification time), the tolerance of the cut surface, the constants
    of the matcher and the device.
    """
    files = {s: os.stat(block.slab_file.format(s)) for s in block.slabs}
    return dict(block={k: v for k, v in block.json.items() if k != "work"}, res_mm_zyx=block.res_mm, factor_zyx=block.factor,
                slab_files={s: [f.st_size, f.st_mtime] for s, f in files.items()}, surface_tol_mm=data.SURFACE_TOL_MM,
                match=dict(patch_mm=match.PATCH_MM, coarse_mm=match.COARSE_MM, depths_mm=match.DEPTHS_MM,
                           search_mm=match.SEARCH_MM, peak=match.PEAK, min_matches=match.MIN_MATCHES,
                           agree_mm=match.AGREE_MM, triples=match.TRIPLES, tilt=match.TILT),
                device=str(device))


def _code_hash():
    """sha256 of the tilestack sources, comments included, with Unix line ends: 12 hex digits."""
    h = hashlib.sha256()
    for p in sorted(glob.glob(os.path.join(os.path.dirname(__file__), "*.py"))):
        h.update(open(p, "rb").read().replace(b"\r\n", b"\n"))
    return h.hexdigest()[:12]


def correspondences(block, device):
    """The kept matches of every pair of slabs up to block.neighbours apart (cached), and the pairs skipped."""
    os.makedirs(f"{block.work}/corr", exist_ok=True)
    m, L, skipped = [], {}, []
    for k in range(1, block.neighbours + 1):
        for s, t in zip(block.slabs, block.slabs[k:]):
            path = f"{block.work}/corr/pair_{s:03d}_{t:03d}.npz"
            if os.path.exists(path):
                c = dict(np.load(path))
            else:
                for q in [q for q in L if q not in (s, t)]:       # keep only the pair's two slabs on the device
                    del L[q]
                for q in (s, t):
                    if q not in L:
                        L[q] = torch.from_numpy(data.load_log(block, q)).to(device)
                try:
                    c = match.match_pair(block, s, t, L[s], L[t])
                except match.NoOverlap as e:
                    skipped.append(str(e))
                    continue
                data.write_cache(path, np.savez_compressed, **c)
            c = match.keep(c, match.good(c))
            if len(c["zB"]):
                m.append(c)
            else:
                skipped.append(f"pair {s}-{t}: no dense match kept")
    del L
    torch.cuda.empty_cache()
    joined = {block.slabs[0]}                                  # the slabs the kept pairs join to the first
    while True:
        new = {int(c[q]) for c in m for q in ("s", "t") if {int(c["s"]), int(c["t"])} & joined} - joined
        if not new:
            break
        joined |= new
    if joined != set(block.slabs):
        raise ValueError(f"the overlaps do not join slabs {sorted(set(block.slabs) - joined)} to the rest: {skipped}")
    return m, skipped


def run(block_json, out, layout=None, device="cuda"):
    """Register the slabs of the block that the file block_json describes, and write the outputs to the folder out.

    layout: JSON file with the tile lattice from the acquisition metadata, or None (docs/TILESTACK.md, Tile lattice).
    Returns the record written to out/run.json. Raises ValueError for an input tilestack cannot use.
    """
    if str(device).startswith("cuda") and not torch.cuda.is_available():
        raise ValueError("CUDA is not available: use --device cpu (device='cpu' in Python)")
    block = data.load_block(block_json)
    spec = data.read_json(layout) if layout else None
    written = (f"{out}/run.json", f"{block.work}/settings.json", f"{block.work}/layout.json")
    taken = [w for w in written for p in (block_json, layout) if p and os.path.isfile(w) and os.path.samefile(w, p)]
    if taken:
        raise ValueError(f"{taken[0]} is an input of this run: use another output or work folder")
    os.makedirs(out, exist_ok=True)
    data.check_work(block, settings(block, device))
    lay = tiles.layout(block, spec)
    m, skipped = correspondences(block, device)
    sol = solve.solve(block, m, lay)
    stem = f"{out}/{export.name(block)}"
    vol, vz0, src = compose.compose(block, sol, lay, f"{stem}_tmp.npy", device)
    export.save_volume(block, vol, vz0, f"{stem}.nii.gz", src)
    export.save_warps(block, sol, lay, out, vz0, vol.shape, device)
    del vol, src
    os.remove(f"{stem}_tmp.npy")
    res = {}
    for k in range(1, block.neighbours + 1):
        sets = [c for c in m if block.slabs.index(int(c["t"])) - block.slabs.index(int(c["s"])) == k]
        if sets:
            um = np.abs(np.concatenate([np.stack(solve.residuals(block, sol, lay, c)) for c in sets], 1)) * block.vox * 1000
            xy = np.hypot(um[0], um[1])
            res[f"neighbours_{k}"] = dict(matches=int(um.shape[1]),
                                          inplane_um_median=float(np.median(xy)), inplane_um_p95=float(np.percentile(xy, 95)),
                                          depth_um_median=float(np.median(um[2])), depth_um_p95=float(np.percentile(um[2], 95)))
    record = dict(code=_code_hash(), device=str(device), block={k: v for k, v in block.json.items() if k != "work"},
                  pairs=len(m), skipped=skipped, residuals=res)
    json.dump(record, open(f"{out}/run.json", "w"), indent=1)
    return record
