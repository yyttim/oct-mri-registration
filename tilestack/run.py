"""Registration of the slabs of a block, run by python -m tilestack."""
import glob
import hashlib
import json
import os

import numpy as np
import torch

from . import compose, data, export, match, solve, tiles


def settings():
    """What the caches in data.WORK depend on."""
    return dict(block={k: v for k, v in data.BLOCK.items() if k != "work"}, res_mm_zyx=data.RES_MM, factor_zyx=data.FACTOR,
                surface_tol=data.SURFACE_TOL,
                match=dict(block=match.BLOCK, coarse=match.COARSE, depths=match.DEPTHS, search=match.SEARCH, peak=match.PEAK,
                           min_blocks=match.MIN_BLOCKS, agree=match.AGREE, triples=match.TRIPLES, tilt=match.TILT))


def _code_hash():
    """sha256 of the tilestack sources, comments included, with Unix line ends: 12 hex digits."""
    h = hashlib.sha256()
    for p in sorted(glob.glob(os.path.join(os.path.dirname(__file__), "*.py"))):
        h.update(open(p, "rb").read().replace(b"\r\n", b"\n"))
    return h.hexdigest()[:12]


def correspondences():
    """The kept matches of every pair of slabs up to data.NEIGHBOURS apart (cached), and the pairs skipped."""
    os.makedirs(f"{data.WORK}/corr", exist_ok=True)
    m, L, skipped = [], {}, []
    for k in range(1, data.NEIGHBOURS + 1):
        for s, t in zip(data.SLABS, data.SLABS[k:]):
            path = f"{data.WORK}/corr/m64_{s:03d}_{t:03d}.npz"
            if not os.path.exists(path):                       # to match: keep only the pair's two slabs on the GPU
                for q in [q for q in L if q not in (s, t)]:
                    del L[q]
                for q in (s, t):
                    if q not in L:
                        L[q] = torch.from_numpy(data.load_log(q)).to(match.dev)
            try:
                c = match.match_pair(s, t, L.get(s), L.get(t), out=path)
            except match.NoOverlap as e:
                skipped.append(str(e))
                continue
            c = match.keep(c, match.good(c))
            if len(c["zB"]):
                m.append(c)
            else:
                skipped.append(f"pair {s}-{t}: no dense match kept")
    del L
    torch.cuda.empty_cache()
    joined = {data.SLABS[0]}                                   # the slabs the kept pairs join to the first
    while True:
        new = {int(c[q]) for c in m for q in ("s", "t") if {int(c["s"]), int(c["t"])} & joined} - joined
        if not new:
            break
        joined |= new
    if joined != set(data.SLABS):
        raise RuntimeError(f"the overlaps do not join slabs {sorted(set(data.SLABS) - joined)} to the rest: {skipped}")
    return m, skipped


def run(out, layout=None):
    os.makedirs(out, exist_ok=True)
    data.check_work(settings())
    lay = tiles.layout(json.load(open(layout)) if layout else None)
    m, skipped = correspondences()
    sol = solve.solve(m, lay, data.SLABS)
    tmp = f"{out}/{export.name()}_tmp.npy"
    vol, vz0, src = compose.compose(sol, lay, tmp)
    export.save_volume(vol, vz0, f"{out}/{export.name()}.nii.gz", src)
    export.save_warps(sol, lay, out, vz0, vol.shape)
    del vol, src
    os.remove(tmp)
    res = {}
    for k in range(1, data.NEIGHBOURS + 1):
        sets = [c for c in m if data.SLABS.index(int(c["t"])) - data.SLABS.index(int(c["s"])) == k]
        if sets:
            um = np.abs(np.concatenate([np.stack(solve.residuals(sol, lay, c)) for c in sets], 1)) * data.VOX * 1000
            xy = np.hypot(um[0], um[1])
            res[f"neighbours_{k}"] = dict(matches=int(um.shape[1]),
                                          inplane_um_median=float(np.median(xy)), inplane_um_p95=float(np.percentile(xy, 95)),
                                          depth_um_median=float(np.median(um[2])), depth_um_p95=float(np.percentile(um[2], 95)))
    json.dump(dict(code=_code_hash(), block={k: v for k, v in data.BLOCK.items() if k != "work"}, pairs=len(m),
                   skipped=skipped, residuals=res), open(f"{out}/run.json", "w"), indent=1)
    print("done", out)
