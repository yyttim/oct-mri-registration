"""`octreg register` and `octreg apply`. T is the 4x4 affine (mm) from the OCT world to the MRI world."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage

from . import __version__, geometry as G, io, preprocess as pp
from .params import Params
from .refine import refine
from .search import search

OUTPUTS = ("T_oct2mri.txt", "oct2mri.lta", "oct2mri_itk.txt", "oct_in_mri.nii.gz", "mri_in_oct.nii.gz", "qc.png",
           "qc_montage.png", "result.json")


def register(oct_path, mri_path, out_dir, oct_spacing_um=None, oct_mask=None, mri_mask=None, params: Params = Params(),
             device="cuda") -> dict:
    """Register an OCT block to an MRI cropped around it and write OUTPUTS into out_dir.

    oct_spacing_um is the OCT spacing (z, y, x) in um. oct_mask and mri_mask are mask files (voxels > 0) in the world
    of their image. Returns the result.json dict. Raises ValueError for a refused input.
    """
    P, out, t0, sec = params, Path(out_dir), time.time(), {}
    cuda = str(device).startswith("cuda")
    if cuda and not torch.cuda.is_available():
        raise ValueError("CUDA is not available: use --device cpu (device='cpu' in Python)")
    vo, vm = io.load_volume(oct_path, oct_spacing_um), io.load_volume(mri_path)
    oct_mask_vol = None if oct_mask is None else io.load_volume(oct_mask, oct_spacing_um)
    mri_mask_vol = None if mri_mask is None else io.load_volume(mri_mask)
    for mask, image in ((oct_mask_vol, vo), (mri_mask_vol, vm)):
        if mask is not None and mask.frame != image.frame:
            raise ValueError(f"{mask.path} is in the {mask.frame} frame and {image.path} in the {image.frame} frame: a mask "
                             "must be in the world of its image, with an sform or qform exactly when the image has one (a "
                             "TIFF or NPY has neither)")
    if oct_mask_vol is not None and oct_spacing_um is not None and oct_mask_vol.shape != vo.shape:
        try:
            oct_mask_vol = io.load_volume(oct_mask)             # a mask on its own grid keeps the spacing of its file
        except ValueError:
            raise ValueError(f"{oct_mask}: an OCT mask of another array shape than the OCT needs a spacing of its own (an "
                             "OME-TIFF with PhysicalSize X / Y / Z, or a NIfTI without sform or qform), since --oct-spacing-um "
                             "applies only to a mask of the OCT's shape") from None
    taken = [f for f in OUTPUTS for path in (oct_path, mri_path, oct_mask, mri_mask)
             if path is not None and (out / f).is_file() and (out / f).samefile(path)]
    if taken:
        raise ValueError(f"{out / taken[0]} is an input of this run: use another output directory")
    out.mkdir(parents=True, exist_ok=True)
    for f in OUTPUTS:
        (out / f).unlink(missing_ok=True)                       # left by an earlier run in this directory

    def lap(name):
        sec[name] = time.time() - t0 - sum(sec.values())
        print(f"octreg [{time.time() - t0:6.0f} s] {name} done in {sec[name]:.0f} s", flush=True)

    (mri_h, mask_m, A_m), info_m = prepare_mri(vm, P, mri_mask_vol)
    lap("mri")
    fine, A_f = G.resample_iso(vo, P.fine_mm)
    overlay = _pool_input(fine, A_f, max(G.mm6(vm.spacing_mm.min()), P.fine_mm), vo.path, "the MRI spacing")   # for oct_in_mri
    lap("oct_fine_grid")
    (oct_h, mask_o, A_o), measured_o, info_o = prepare_oct(fine, A_f, P, oct_mask_vol)
    del fine
    lap("oct_mask")
    mri_b, oct_b = (mri_h, mask_m, A_m), (oct_h, mask_o, A_o)
    outline, outside = outline_used(mask_o, measured_o, mask_m, P)
    mri_s, A_mri_s = _pool_input(mri_h, A_m, P.search_mm, vm.path, "the search grid (search_mm)")
    oct_s, A_oct_s = _pool_input(oct_h, A_o, P.search_mm, vo.path, "the search grid (search_mm)")
    pool = lambda x, A: G.pool_iso(np.asarray(x, np.float32), A, P.search_mm)
    candidates = search(mri_s, mri_mask=pool(mask_m, A_m)[0], mri_affine=A_mri_s, oct_=oct_s, oct_w=pool(mask_o, A_o)[0],
                        oct_measured=pool(measured_o, A_o)[0], oct_affine=A_oct_s, params=P, device=device, outline=outline)
    lap("search")
    poses = refine([c["T"] for c in candidates], mri_b, oct_b, P, device)
    best = poses[0]
    T = best["T"]
    lap("refine")
    io.write_transform_txt(T, out / "T_oct2mri.txt")
    io.write_lta(T, vo, vm, out / "oct2mri.lta")
    io.write_itk(T, out / "oct2mri_itk.txt")

    found = candidates[best["search_rank"]]
    pose = {"search_rank": best["search_rank"], "search_F": found["F"], "search_O": found["O"], "L": best["L"],
            "outline_used": outline, "T_search": found["T"], "F": best["F"],
            "scale_per_oct_axis": np.linalg.norm(T[:3, :3] @ (vo.affine[:3, :3] / vo.spacing_mm), axis=0).tolist()}
    inputs = {"oct": {**vars(vo), "path": _abs(vo.path)}, "mri": {**vars(vm), "path": _abs(vm.path)},
              "oct_spacing_um": oct_spacing_um, "oct_mask": oct_mask and _abs(oct_mask),
              "mri_mask": mri_mask and _abs(mri_mask), "device": str(device)}
    result = {"octreg_version": __version__, "inputs": inputs, "params": P.to_dict(), "T_oct2mri": T, "pose": pose,
              "candidates": [{"search_rank": p["search_rank"], "search_F": candidates[p["search_rank"]]["F"],
                              "search_O": candidates[p["search_rank"]]["O"], "L": p["L"]} for p in poses],
              "foreground": {"oct": {**info_o, "outside_fraction": outside["oct"]},
                             "mri": {**info_m, "outside_fraction": outside["mri"]}}}
    io.write_json(result, out / "result.json")                  # before the overlays, so a failing overlay loses no result
    io.save_nifti(G.resample_to(*overlay, vm.shape, vm.affine, np.linalg.inv(T)), vm.affine, out / "oct_in_mri.nii.gz")
    io.save_nifti(G.resample_to(mri_h, A_m, oct_h.shape, A_o, T), A_o, out / "mri_in_oct.nii.gz")
    qc_figures(out / "qc", oct_b, mri_b, T, vo.affine,
               f"{pose_label(pose)}   scale per OCT axis {np.round(pose['scale_per_oct_axis'], 3).tolist()}")
    lap("outputs")
    result["seconds"] = {**sec, "total": time.time() - t0}
    io.write_json(result, out / "result.json")
    return result


def prepare_mri(vol, params: Params = Params(), mask=None):
    """Resample the MRI to the base grid and find its foreground (§1), or take it from the mask file.

    Returns ((mri_h float32 [D, H, W], foreground bool, affine), info).
    """
    h = params.base_mm
    arr, A = G.resample_iso(vol, h)
    fg, info = pp.foreground(arr, h, params) if mask is None else (_mask_on(mask, arr.shape, A, h), {})
    return (arr, fg, A), info


def prepare_oct(fine, affine, params: Params = Params(), mask=None):
    """Make the OCT specimen mask on the fine grid (§1) and pool OCT, mask and measured voxels to base_mm.

    Returns ((oct_h float32, mask bool, base affine), measured bool, info).
    """
    P = params
    mask_f, info = fine_mask(fine, affine, P, mask)
    arr, A = G.pool_iso(fine, affine, P.base_mm)
    m, measured = (G.pool_iso(x, affine, P.base_mm)[0] > 0.5 for x in (mask_f, fine > 0))
    return (arr, m, A), measured, info


def fine_mask(fine, affine, params: Params = Params(), mask=None):
    """Return the OCT specimen mask on the fine grid, bool [D, H, W], and its info.

    A mask file is kept only where fine > 0, since voxels <= 0 are missing data.
    """
    if mask is not None:
        m, info = _mask_on(mask, fine.shape, affine, params.fine_mm) & (fine > 0), {}
    else:
        m, info = pp.specimen_mask(fine, params.fine_mm, params)
    if not m.any():
        raise ValueError("OCT specimen mask: no voxel of the mask has a positive OCT intensity, octreg needs positive OCT "
                         "intensities on a linear scale (voxels <= 0 are missing data)")
    return m, info


def outline_used(mask_o, measured_o, mask_m, params: Params = Params()):
    """Decide whether to use the outline (§2), which needs outline_min_outside of each image outside the tissue.

    The fractions are of the measured OCT and of the MRI crop. Returns (bool, {'oct': fraction, 'mri': fraction}).
    """
    # the erosion removes the resampling shell of a mask, and the layer on the array border
    out_o = float(ndimage.binary_erosion(np.asarray(measured_o, bool) & ~np.asarray(mask_o, bool)).sum()
                  / max(np.sum(measured_o), 1))
    out_m = float(ndimage.binary_erosion(~np.asarray(mask_m, bool)).sum() / np.asarray(mask_m).size)
    return min(out_o, out_m) >= params.outline_min_outside, {"oct": round(out_o, 5), "mri": round(out_m, 5)}


def apply(run_dir, moving, reference, out, inverse=False, oct_spacing_um=None) -> Path:
    """Resample `moving` onto the grid of `reference` through the run's T, or T^-1 with inverse, and write it to out.

    moving is averaged over blocks of the whole number of voxels nearest the smallest spacing of reference and then
    interpolated linearly. The output is float32 and 0 outside moving. oct_spacing_um is the spacing (z, y, x) in um of
    the file in the OCT frame. Without it, a file with the array shape and frame type (header or array) of the run's OCT
    gets the run's oct_spacing_um, if the run had one. Raises ValueError for a refused input.
    """
    if not str(out).lower().endswith((".nii", ".nii.gz", ".mgz", ".mgh")):
        raise ValueError(f"{out}: the output must be .nii, .nii.gz, .mgz or .mgh")
    run = Path(run_dir)
    for f in (run / "T_oct2mri.txt", run / "result.json"):
        if not f.is_file():
            raise ValueError(f"{f}: no such file")
    T = np.loadtxt(run / "T_oct2mri.txt")
    inp = json.loads((run / "result.json").read_text())["inputs"]

    def load(f, oct_frame):
        if not oct_frame:
            return io.load_volume(f)
        if oct_spacing_um is not None:
            return io.load_volume(f, oct_spacing_um)
        v = io.load_volume(f, inp["oct_spacing_um"])
        same = list(v.shape) == inp["oct"]["shape"] and v.frame == inp["oct"]["frame"]
        return v if same else io.load_volume(f)

    mv, rf = load(moving, not inverse), load(reference, inverse)
    arr, A = G.resample_iso(mv, max(G.mm6(rf.spacing_mm.min()), G.mm6(mv.spacing_mm.min())))
    io.save_nifti(G.resample_to(arr, A, rf.shape, rf.affine, T if inverse else np.linalg.inv(T)), rf.affine, out)
    return Path(out)


def pose_label(pose):
    """Format the §3 and §4 read-outs of a result.json pose as one line."""
    F = ", ".join(f"{p['start']:.4f} -> {p['end']:.4f} at {p['sigma_mm']:g} mm" for p in pose["F"])
    O = "" if pose["search_O"] is None else f", O {pose['search_O']:.4f}"
    return f"§3: rank {pose['search_rank']} (F {pose['search_F']:.4f}{O}). §4: F {F}"


def _abs(path):
    return str(Path(path).resolve())


def _mask_on(vol, shape, affine, voxel_mm):
    """Box-average and resample a mask file (voxels > 0) onto a grid of spacing voxel_mm in the same world, as bool."""
    frac, A = G.resample_iso(vol, max(voxel_mm, G.mm6(vol.spacing_mm.min())), binary=True)
    return G.resample_to(frac, A, shape, affine, np.eye(4)) > 0.5


def _pool_input(x, affine, level_mm, path, grid):
    """G.pool_iso of an image of the input file `path` as float32, or ValueError naming the file and the grid."""
    try:
        return G.pool_iso(np.asarray(x, np.float32), affine, level_mm)
    except ValueError:
        raise ValueError(f"{path}: fewer than 2 voxels along an axis at {level_mm:g} mm, {grid}") from None


QC_COLOURS = ("#ff3030", "#30d0ff")
QC_CELL_IN = 2.8
QC_HEAD_IN = 0.4
QC_DPI = 100
QC_TILE_MM = 2.0                # side of a checkerboard square


def _grey(x, where):
    """x scaled from its 1st to its 99th percentile over the voxels `where` to [0, 1], for display."""
    lo, hi = np.percentile(x[where], [1, 99])
    return np.clip((x - lo) / max(hi - lo, 1e-12), 0, 1)


def _match(x, y, where, n=256):
    """Map x by rank onto the grey scale of y over the voxels `where`, for display."""
    if where.sum() < 100:
        return x
    q = np.linspace(0, 1, n)
    return np.interp(x, np.quantile(x[where], q), np.quantile(y[where], q))


def qc_figures(prefix, oct_grid, mri_grid, T, oct_file_affine, label):
    """Write prefix.png, one plane per OCT axis through the mask centroid, and prefix_montage.png, 4 per axis.

    oct_grid and mri_grid are (array, mask, affine) on the base grids, and label is the title.
    """
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from mpl_toolkits.axes_grid1.anchored_artists import AnchoredSizeBar
    from PIL import Image
    arr, mask, A_o = oct_grid
    h, sp = G.mm6(np.linalg.norm(A_o[:3, 0])), np.linalg.norm(oct_file_affine[:3, :3], axis=0)
    mri, fg = (G.resample_to(np.asarray(x, np.float32), mri_grid[2], arr.shape, A_o, T) for x in mri_grid[:2])
    tissue = fg > 0.5
    inside = mask & tissue
    polarity = -1 if inside.sum() >= 10 and np.corrcoef(arr[inside], mri[inside])[0, 1] < 0 else 1
    both = inside if inside.any() else mask
    o, m = _grey(arr, mask), _grey(mri, both)                  # the OCT in its mask, the MRI where both masks meet
    m = np.where(tissue, 1 - m, m) if polarity < 0 else m
    m = np.where(tissue, _match(m, o, inside), m)
    origin = (np.linalg.inv(oct_file_affine) @ A_o)[:3, 3] * sp       # mm from the first OCT file voxel along each axis
    centre = np.rint(ndimage.center_of_mass(mask)).astype(int)
    span = [np.flatnonzero(mask.any(axis=tuple({0, 1, 2} - {a})))[[0, -1]] for a in range(3)]
    views = {"": [(a, centre[a]) for a in range(3)],
             "_montage": [(a, int(round(lo + (hi - lo) * t / 5))) for a, (lo, hi) in enumerate(span) for t in range(1, 5)]}
    heads = ("OCT", "MRI through T, inverted" if polarity < 0 else "MRI through T", "checkerboard",
             "MRI foreground (red), OCT mask (cyan)")
    tile = max(2, round(QC_TILE_MM / h))                       # in base voxels
    palette = Image.new("P", (1, 1))                           # PNG: 254 greys and the outline colours
    palette.putpalette(np.repeat(np.linspace(0, 255, 254).round().astype(np.uint8), 3).tobytes()
                       + bytes.fromhex("".join(c[1:] for c in QC_COLOURS)))
    Path(prefix).parent.mkdir(parents=True, exist_ok=True)
    for suffix, planes in views.items():
        W, H = 0.3 + 4 * QC_CELL_IN, QC_HEAD_IN + len(planes) * QC_CELL_IN
        fig = Figure(figsize=(W, H), dpi=QC_DPI)
        fig.suptitle(label, y=1 - 0.06 / H, va="top", fontsize=9)
        for r, (a, c) in enumerate(planes):
            # the lower remaining axis runs right, the higher one up
            po, pm, pf, pw = (np.take(x, c, a).T.astype(np.float32) for x in (o, m, fg, mask))
            board = (np.arange(po.shape[0])[:, None] // tile + np.arange(po.shape[1]) // tile) % 2 == 0
            checker = np.where(board, po, pm) * ((pw > 0.5) | (pf > 0.5))        # black outside both masks
            y = H - QC_HEAD_IN - (r + 1) * QC_CELL_IN
            fig.text(0.2 / W, (y + QC_CELL_IN / 2) / H, f"axis {a} at {origin[a] + c * h:.2f} mm", rotation=90, ha="center",
                     va="center", fontsize=8)
            for j, img in enumerate((po, pm, checker, po)):
                ax = fig.add_axes(((0.34 + j * QC_CELL_IN) / W, (y + 0.04) / H,
                                   (QC_CELL_IN - 0.08) / W, (QC_CELL_IN - 0.08) / H))
                ax.imshow(img, cmap="gray", vmin=0, vmax=1, origin="lower")
                ax.set_axis_off()
                if r == 0:
                    ax.set_title(heads[j], fontsize=8)
                if j == 0:
                    bar = max([b for b in (0.5, 1, 2, 5, 10, 20) if b <= po.shape[1] * h / 4], default=0.5)
                    ax.add_artist(AnchoredSizeBar(ax.transData, bar / h, f"{bar:g} mm", "lower left", color="w", frameon=False,
                                                  size_vertical=max(1, po.shape[0] / 100), fontproperties={"size": 7}))
                if j == 3:                                              # the outline panel
                    for x, colour in zip((pf, pw), QC_COLOURS):
                        if x.min() < 0.5 < x.max():
                            ax.contour(x, [0.5], colors=colour, linewidths=1.2)
        canvas = FigureCanvasAgg(fig)
        canvas.draw()
        Image.fromarray(np.asarray(canvas.buffer_rgba())[..., :3]).quantize(palette=palette, dither=0).save(
            f"{prefix}{suffix}.png", optimize=True)
