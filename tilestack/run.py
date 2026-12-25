"""Registration of the slabs of a block: run(), which python -m tilestack calls."""
import glob
import hashlib
import os
import sys

import numpy as np
import torch

from . import compose, data, export, match, solve, tiles


def settings(block, device):
    """The settings the caches in block.work were made with, which data.check_work compares.

    The block JSON, the working voxel, the slab files (size, modification time), the constants of the cut surface and of
    the matcher, and the device.
    """
    files = {s: os.stat(block.slab_file.format(s)) for s in block.slabs}
    return dict(block={k: v for k, v in block.json.items() if k != "work"}, working_mm=block.vox,
                slab_files={s: [f.st_size, f.st_mtime] for s, f in files.items()},
                surface=[data.SURFACE_MM, data.SURFACE_STEP, data.SURFACE_FLOOR],
                match=dict(floor=data.MATCH_FLOOR, patch_mm=match.PATCH_MM, coarse_mm=match.COARSE_MM,
                           depths_mm=match.DEPTHS_MM, search_mm=match.SEARCH_MM, peak=match.PEAK, filled=match.FILLED,
                           min_matches=match.MIN_MATCHES, share=match.SHARE, agree_mm=match.AGREE_MM,
                           scale_tol=match.SCALE_TOL, triples=match.TRIPLES, tilt=match.TILT),
                device=str(device))


def _code_hash():
    """sha256 of the tilestack sources, comments included, with Unix line ends: 12 hex digits."""
    h = hashlib.sha256()
    for p in sorted(glob.glob(os.path.join(os.path.dirname(__file__), "*.py"))):
        h.update(open(p, "rb").read().replace(b"\r\n", b"\n"))
    return h.hexdigest()[:12]


def _depths(block, c):
    """Depth in mm between the windows of the two slabs of c (step) and between their cut surfaces (cut), over its matches."""
    def surf(s, y, x):
        y, x = (np.rint(v).astype(int).clip(0, n - 1) for v, n in ((y, block.ny), (x, block.nx)))
        return data.geometry(block, int(s))[0][y, x]
    step = c["zA"] - c["zB"]
    cut = step + surf(c["t"], c["yB"], c["xB"]) - surf(c["s"], c["yA"], c["xA"])
    return dict(step_mm=round(float(np.median(step)) * block.vox, 4), cut_mm=round(float(np.median(cut)) * block.vox, 4))


def correspondences(block, device):
    """The kept matches of every pair of slabs up to block.neighbours apart (cached), and why the other pairs have none."""
    os.makedirs(f"{block.work}/corr", exist_ok=True)
    m, L, skipped = [], {}, []
    for k in range(1, block.neighbours + 1):
        for s, t in zip(block.slabs, block.slabs[k:]):
            path = f"{block.work}/corr/pair_{s:03d}_{t:03d}.npz"
            try:
                if os.path.exists(path):
                    c = dict(np.load(path))
                else:
                    for q in [q for q in L if q not in (s, t)]:       # keep only the pair's two slabs on the device
                        del L[q]
                    for q in (s, t):
                        if q not in L:
                            L[q] = torch.from_numpy(data.load_log(block, q)).to(device)
                    c = match.match_pair(block, s, t, L[s], L[t])
                    data.write_cache(path, np.savez_compressed, **c)
                c = match.keep(c)
                c.update(_depths(block, c))
                if c["cut_mm"] < -match.AGREE_MM:                 # a cut surface is known to a plane or two
                    raise match.NoOverlap(f"the matches put the cut of slab {t} {-c['cut_mm']:.3f} mm above that of slab {s}")
            except match.NoOverlap as e:
                skipped.append(dict(slabs=[s, t], reason=str(e)))
                print(f"tilestack: slabs {s} and {t}: skipped, {e}", flush=True)
                continue
            m.append(c)
            print(f"tilestack: slabs {s} and {t}: {len(c['zB'])} matches, cut {c['cut_mm']:.3f} mm apart", flush=True)
    del L
    torch.cuda.empty_cache()
    if not m:
        (s, t), reason = skipped[0].values()
        raise ValueError(f"no two slabs match (slabs {s} and {t}: {reason}): "
                         "check the order of slabs, the axes of M, res_um, deep_mm and deep_a_mm")
    return m, skipped


def bridges(block, m):
    """Stand-in matches for every two consecutive slabs that the matches m do not join, directly or through other slabs.

    They put the window of the newer slab under that of the older one by the median step per slab number in m. There are
    5 x 5 of them over the slab, so that a moved tile of one slab does not shift the other.
    """
    group = {s: {s} for s in block.slabs}
    for c in m:
        both = group[int(c["s"])] | group[int(c["t"])]
        group.update(dict.fromkeys(both, both))
    step = float(np.median([c["step_mm"] / abs(int(c["t"]) - int(c["s"])) for c in m])) / block.vox
    i, j = np.mgrid[0:5, 0:5].reshape(2, -1)
    y, x = (i + 0.5) * block.ny / 5, (j + 0.5) * block.nx / 5
    zB = np.zeros(len(x))
    return [dict(s=np.array(s), t=np.array(t), xA=x, yA=y, zA=zB + step * abs(t - s), xB=x, yB=y, zB=zB)
            for s, t in zip(block.slabs, block.slabs[1:]) if t not in group[s]]


def _placed_step(block, sol, lay, c):
    """Depth in mm between the windows of the two slabs of the stand-in matches c where sol places them."""
    return round(float(np.median(c["zA"] + solve.residuals(block, sol, lay, c)[2])) * block.vox, 4)


def _row(block, sol, lay, c):
    """The entry of the matched pair c in run.json."""
    um = np.abs(np.stack(solve.residuals(block, sol, lay, c))) * block.vox * 1000
    xy = np.hypot(um[0], um[1])
    return dict(slabs=[int(c["s"]), int(c["t"])], matches=len(xy), step_mm=c["step_mm"], cut_mm=c["cut_mm"],
                inplane_um_median=float(np.median(xy)), inplane_um_p95=float(np.percentile(xy, 95)),
                depth_um_median=float(np.median(um[2])), depth_um_p95=float(np.percentile(um[2], 95)))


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
    print(f"tilestack: finding the cut surfaces of {len(block.slabs)} slabs of {block.size[1]} x {block.size[0]} pixels (x, y)",
          flush=True)
    lay = tiles.layout(block, spec)
    print(f"tilestack: {lay.rows} x {lay.cols} tiles, at least {min(map(len, lay.exists.values()))} in each slab", flush=True)
    m, skipped = correspondences(block, device)
    gaps = bridges(block, m)
    print(f"tilestack: placing {len(block.slabs)} slabs by {sum(len(c['zB']) for c in m)} matches", flush=True)
    sol = solve.solve(block, m + gaps, lay)
    grid = compose.grid(block, sol, lay)
    stem = f"{out}/{export.name(block)}"
    print(f"tilestack: writing {stem}.nii.gz", flush=True)
    tmp = f"{stem}_tmp.npy", f"{stem}_source_tmp.npy"
    vol, src = compose.compose(block, sol, lay, grid, *tmp, device)
    export.save_volume(block, grid, vol, src, f"{stem}.nii.gz")
    for w in glob.glob("slab_???.nii.gz", root_dir=f"{out}/warps"):     # left by an earlier run in this folder
        os.remove(f"{out}/warps/{w}")
    export.save_warps(block, sol, lay, grid, out, device)
    del vol, src
    for t in tmp:
        os.remove(t)
    record = dict(code=_code_hash(), device=str(device), block={k: v for k, v in block.json.items() if k != "work"},
                  pairs=[_row(block, sol, lay, c) for c in m], skipped=skipped,
                  unmatched=[dict(slabs=[int(c["s"]), int(c["t"])], step_mm=_placed_step(block, sol, lay, c)) for c in gaps])
    data.write_json(record, f"{out}/run.json")
    for u in record["unmatched"]:
        print("tilestack: warning: no match joins slabs {} and {}. Their placement, {:g} mm apart in depth, is an estimate."
              .format(*u["slabs"], u["step_mm"]), file=sys.stderr, flush=True)
    return record
