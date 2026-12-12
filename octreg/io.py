"""Volumes in their file frames, read plane by plane, and the output writers."""
from __future__ import annotations

import dataclasses
import gzip
import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

UNIT_MM = {"nm": 1e-6, "um": 1e-3, "µm": 1e-3, "μm": 1e-3, "micron": 1e-3, "mm": 1.0, "cm": 10.0, "m": 1e3, "meter": 1e3}


@dataclasses.dataclass(eq=False)
class Volume:
    """A 3-D image on disk, header only, its voxels read with iter_planes.

    shape and spacing_mm follow the storage axes (i, j, k) with the plane axis last, (x, y, z) for TIFF and NPY, their
    numpy axes reversed. affine is the 4x4 voxel -> world mm, and frame is 'header' (NIfTI sform or qform) or 'array'.
    """
    path: str
    shape: tuple
    affine: np.ndarray
    spacing_mm: np.ndarray
    frame: str


def _kind(path) -> str:
    name = str(path).lower()
    for kind, ends in (("nii", (".nii", ".nii.gz")), ("tif", (".tif", ".tiff")), ("npy", (".npy",))):
        if name.endswith(ends):
            return kind
    raise ValueError(f"{path}: unsupported format (use .nii, .nii.gz, .tif, .tiff, .ome.tif or .npy)")


def _shape3(path, shape, trailing_ok) -> tuple:
    """Return the 3-D shape, accepting trailing singleton dimensions only when trailing_ok (NIfTI)."""
    shape = tuple(int(s) for s in shape)
    one_volume = len(shape) == 3 or (trailing_ok and len(shape) > 3 and all(s == 1 for s in shape[3:]))
    if not (one_volume and min(shape[:3]) >= 2):
        raise ValueError(f"{path}: image of shape {shape}, but octreg needs one 3-D volume with >= 2 voxels per axis")
    return shape[:3]


def load_volume(path, spacing_um=None) -> Volume:
    """Open a 3-D image without reading its voxels, or raise ValueError for a file octreg cannot use.

    The world is the NIfTI sform, else the qform, else diag(pixdim), and diag(spacing) for TIFF and NPY. spacing_um,
    (z, y, x) in um along (k, j, i), replaces the file's spacing and keeps the directions and origin of a NIfTI. An NPY,
    or a TIFF without OME spacing, needs it.
    """
    p = Path(path)
    if not p.is_file():
        raise ValueError(f"{p}: no such file")
    kind = _kind(p)
    given_mm = None if spacing_um is None else np.asarray(spacing_um, float).ravel()[::-1] / 1000.0      # along (i, j, k)
    if given_mm is not None and (given_mm.shape != (3,) or not np.all(given_mm > 0)):
        raise ValueError(f"{p}: the spacing (--oct-spacing-um) must be three positive numbers in um, Z,Y,X, got {spacing_um}")
    if kind == "nii":
        import nibabel as nib
        try:
            hdr = nib.load(str(p)).header
        except (nib.filebasedimages.ImageFileError, nib.spatialimages.HeaderDataError) as e:
            raise ValueError(f"{p}: {e}") from None
        shape = _shape3(p, hdr.get_data_shape(), True)
        unit = UNIT_MM.get(hdr.get_xyzt_units()[0], 1.0)
        (S, scode), (Q, qcode) = hdr.get_sform(coded=True), hdr.get_qform(coded=True)
        if scode or qcode:
            A, frame = np.array(S if scode else Q, float), "header"
            A[:3] *= unit
        else:
            A, frame = np.diag([*(np.asarray(hdr.get_zooms()[:3], float) * unit), 1.0]), "array"
        if given_mm is not None:
            A[:3, :3] *= given_mm / np.linalg.norm(A[:3, :3], axis=0)
    else:
        letters, ome = "zyx", None
        if kind == "npy":
            try:
                stored = np.load(p, mmap_mode="r").shape
            except (ValueError, EOFError, OSError) as e:
                raise ValueError(f"{p}: {e}") from None
            shape = _shape3(p, stored, False)[::-1]
        else:
            import tifffile
            try:
                tif = tifffile.TiffFile(str(p))
            except (ValueError, tifffile.TiffFileError) as e:
                raise ValueError(f"{p}: {e}") from None
            with tif:
                s = tif.series[0]
                shape, axes = _shape3(p, s.shape, False)[::-1], s.axes.lower()
                if set(axes) & set("cs"):
                    raise ValueError(f"{p}: TIFF axes {s.axes} have channels or samples, but octreg needs one 3-D volume")
                letters = axes if sorted(axes) == ["x", "y", "z"] else letters
                ome = _ome_spacing(tif.ome_metadata) if tif.is_ome and given_mm is None else None
        if given_mm is None and ome is None:
            raise ValueError(f"{p}: no voxel spacing (no usable OME PhysicalSize X / Y / Z): give the OCT spacing with "
                             "--oct-spacing-um Z,Y,X, and the MRI as NIfTI")
        # the storage axes are the numpy axes reversed, so the OME sizes go in reversed letter order
        spacing = given_mm if given_mm is not None else [ome[a] for a in letters[::-1]]
        A, frame = np.diag([*spacing, 1.0]), "array"
    A[3] = (0.0, 0.0, 0.0, 1.0)
    sp = np.linalg.norm(A[:3, :3], axis=0)
    if not (np.all(np.isfinite(A)) and np.all(sp > 0) and abs(np.linalg.det(A[:3, :3])) > 1e-9 * np.prod(sp)):
        raise ValueError(f"{p}: singular or missing voxel spacing in affine\n{A}\nfix the header")
    return Volume(str(p), tuple(shape), A, sp, frame)


def _ome_spacing(xml):
    """Return the spacing {'x', 'y', 'z': mm} of the first OME Pixels element, or None unless all three are valid."""
    px = next((e for e in ET.fromstring(xml).iter() if e.tag.split("}")[-1] == "Pixels"), None)
    if px is None:
        return None
    out = {}
    for a in "xyz":
        v = px.get(f"PhysicalSize{a.upper()}")
        u = px.get(f"PhysicalSize{a.upper()}Unit", "µm")
        try:
            mm = float(v) * UNIT_MM[u]
        except (TypeError, ValueError, KeyError):
            return None
        if not mm > 0:
            return None
        out[a] = mm
    return out


def iter_planes(vol: Volume):
    """Yield (k, float32 plane [shape_i, shape_j]) along the last axis, one plane in memory at a time.

    NIfTI scl_slope and scl_inter are applied, and non-finite voxels become 0.
    """
    kind, (ni, nj, nk) = _kind(vol.path), vol.shape
    if kind == "nii":
        import nibabel as nib
        img = nib.load(vol.path)
        dt, off = img.header.get_data_dtype(), int(img.dataobj.offset)
        slope, inter = float(img.dataobj.slope), float(img.dataobj.inter)
        nbytes = ni * nj * dt.itemsize
        with (gzip.open if vol.path.lower().endswith(".gz") else open)(vol.path, "rb") as f:
            f.read(off)  # a loaded nibabel header has vox_offset 0, dataobj.offset is the file's
            for k in range(nk):
                buf = f.read(nbytes)
                if len(buf) != nbytes:
                    raise ValueError(f"{vol.path}: data truncated at plane {k}")
                yield k, _finish(np.frombuffer(buf, dt).reshape((ni, nj), order="F"), slope, inter)
        return
    if kind == "npy":
        arr = np.load(vol.path, mmap_mode="r")
    else:
        import tifffile
        try:
            arr = tifffile.memmap(vol.path, series=0, mode="r").reshape(nk, nj, ni)
        except ValueError:                                     # compressed or non-contiguous, read one page per plane
            with tifffile.TiffFile(vol.path) as tif:
                pages = tif.series[0].pages
                if len(pages) != nk:
                    raise ValueError(f"{vol.path}: TIFF is neither memory-mappable nor one page per plane")
                for k, page in enumerate(pages):
                    yield k, _finish(page.asarray().reshape(nj, ni).T, 1.0, 0.0)
            return
    for k in range(nk):
        yield k, _finish(arr[k].T, 1.0, 0.0)


def _finish(plane, slope, inter):
    x = np.asarray(plane, np.float64) * slope + inter if (slope, inter) != (1.0, 0.0) else np.asarray(plane)
    return np.nan_to_num(x.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)


def save_nifti(arr, affine, path) -> None:
    """Write arr, in (i, j, k) order, as NIfTI-1 with sform = qform = affine (code 1, unit mm), or MGH for .mgz / .mgh."""
    import nibabel as nib
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    A = np.asarray(affine, float)
    img = nib.Nifti1Image(np.asarray(arr), A)
    img.header.set_xyzt_units("mm")
    img.header.set_qform(A, code=1)
    img.header.set_sform(A, code=1)
    nib.save(img, str(path))


def _write_text(text, path) -> None:
    """Write UTF-8 text with LF line ends on every OS."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)


def write_transform_txt(T, path) -> None:
    """Write T as plain text, one row per line, with 17 significant digits for an exact float64 round trip."""
    _write_text("".join(" ".join(f"{v:.17g}" for v in r) + "\n" for r in np.asarray(T, float)), path)


def _vol_info(vol: Volume) -> str:
    """Return the FreeSurfer volume geometry of vol, with c_ras = affine (shape / 2)."""
    A = np.asarray(vol.affine, float)
    vs = np.linalg.norm(A[:3, :3], axis=0)
    D, c = A[:3, :3] / vs, A[:3, :3] @ (np.array(vol.shape, float) / 2.0) + A[:3, 3]
    f = lambda v: " ".join(f"{x:.15e}" for x in v)
    return (f"valid = 1  # volume info valid\nfilename = {Path(vol.path).resolve()}\nvolume = {vol.shape[0]} {vol.shape[1]} "
            f"{vol.shape[2]}\nvoxelsize = {f(vs)}\nxras   = {f(D[:, 0])}\nyras   = {f(D[:, 1])}\n"
            f"zras   = {f(D[:, 2])}\ncras   = {f(c)}\n")


def write_lta(T, src: Volume, dst: Volume, path) -> None:
    """Write T, x_dst = T x_src in world mm, as a FreeSurfer LINEAR_RAS_TO_RAS LTA with the src and dst geometry."""
    rows = "\n".join(" ".join(f"{v:.15e}" for v in r) for r in np.asarray(T, float))
    _write_text(f"# transform file {path}\n# created by octreg\ntype      = 1 # LINEAR_RAS_TO_RAS\nnxforms   = 1\n"
                f"mean      = 0.0000 0.0000 0.0000\nsigma     = 1.0000\n1 4 4\n{rows}\nsrc volume info\n{_vol_info(src)}"
                f"dst volume info\n{_vol_info(dst)}subject unknown\nfscale 0.100000\n", path)


def write_itk(T, path) -> None:
    """Write the ITK AffineTransform_double_3_3 for antsApplyTransforms -i OCT -r MRI -t path.

    It maps MRI points to OCT points in LPS, since ITK reads the RAS world of a NIfTI header as LPS.
    """
    F = np.diag([-1.0, -1.0, 1.0, 1.0])
    L = F @ np.linalg.inv(np.asarray(T, float)) @ F
    q = " ".join(f"{v:.17g}" for v in [*L[:3, :3].ravel(), *L[:3, 3]])
    _write_text(f"#Insight Transform File V1.0\n#Transform 0\nTransform: AffineTransform_double_3_3\nParameters: {q}\n"
                "FixedParameters: 0 0 0\n", path)


def write_json(obj, path) -> None:
    """Write dicts, lists, numpy arrays and scalars as JSON with indent 1, NaN and inf as null."""
    _write_text(json.dumps(_plain(obj), indent=1, allow_nan=False), path)


def _plain(o):
    if isinstance(o, dict):
        return {str(k): _plain(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_plain(v) for v in o]
    if isinstance(o, (np.ndarray, np.generic)):
        return _plain(o.tolist())
    if isinstance(o, float) and not math.isfinite(o):
        return None
    if o is None or isinstance(o, (str, int, float)):
        return o
    raise TypeError(f"write_json: cannot serialise {type(o).__name__}")
