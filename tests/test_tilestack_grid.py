"""tilestack: the working grid, the tile lattice, the pairs, the placement, the volume, its world and the warps."""
import json
import os
import subprocess
import sys

import numpy as np
import pytest

h5py = pytest.importorskip("h5py")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _block(tmp_path, um, shape=(64, 48, 40), empty_cols=0):
    for s in (1, 2):
        M = np.random.default_rng(s).random(shape).astype(np.float32)
        M[:shape[0] // 8] *= 0.01                        # water above the cut surface
        if s == 2 and empty_cols:
            M[:, :, -empty_cols:] = 0                     # no data at the edge of slab 2
        with h5py.File(tmp_path / f"s{s:03d}.mat", "w") as f:
            f["M"] = M
            f["res_um"] = np.asarray(um, float).reshape(3, 1)
    window = shape[0] * um[2] / 1000
    block = dict(slab_file=str(tmp_path / "s{:03d}.mat"), work=str(tmp_path / "work"), slabs=[1, 2], neighbours=1,
                 margin_mm=0.04, deep_mm=0.5 * window, deep_a_mm=0.6 * window)
    (tmp_path / "block.json").write_text(json.dumps(block))
    return tmp_path / "block.json"


def _python(block, code, check=True):
    r = subprocess.run([sys.executable, "-c", code], env=dict(os.environ, TILESTACK_BLOCK=str(block)), cwd=ROOT,
                       capture_output=True, text=True)
    if not check:
        return r
    assert r.returncode == 0, r.stderr[-3000:]
    return json.loads(r.stdout)


COMPOSE = """
import json, numpy as np
from tilestack import compose, data, export, solve, tiles
compose.dev = "cpu"
W = data.WORK
tiles2, field = {tiles2}, {field}
if tiles2:                                               # 2 x 2 tiles in working pixels, moving apart at the seams
    lay = tiles.Layout(X0=0.0, Y0=0.0, PX=data.NX / 2, PY=data.NY / 2, SX=0.0, SY=0.0, W=data.NX / 2, H=data.NY / 2,
                       rows=2, cols=2, exists={{1: [0, 1, 2, 3], 2: [0, 1, 2, 3]}})
    e = np.array([[-0.7, -0.6, 0.0], [0.8, -0.5, 0.1], [-0.6, 0.7, -0.1], [0.7, 0.9, 0.0]])
else:
    lay = tiles.Layout(X0=0.0, Y0=0.0, PX=float(data.NX), PY=float(data.NY), SX=0.0, SY=0.0, W=float(data.NX),
                       H=float(data.NY), rows=1, cols=1, exists={{1: [0], 2: [0]}})
    e = np.zeros((1, 3))
shift = np.array([[0.3, -0.6, 0.25], [-0.3, 0.6, -0.25]])                              # working pixels and planes
sol = dict(slabs=[1, 2], shift=shift, tiles=np.stack([e, e]), G=4, field=np.zeros((2, 3, solve.Spline(4).n)))
if field:                                                # a smooth field of up to 1 working pixel or plane, 4 px spacing
    sol.update(field=np.random.default_rng(0).uniform(-1, 1, (2, 3, solve.Spline(4).n)))
vol, z0, src = compose.compose(sol, lay, W + "/v.npy")
vol = np.asarray(vol)
"""


def test_working_grid_from_res_um(tmp_path):
    out = _python(_block(tmp_path, [10, 10, 5]), """
import json
from tilestack import data
M, G = data.load(1), data.load_grid(1)
ref = M.reshape(16, 4, 24, 2, 20, 2).mean((1, 3, 5))
print(json.dumps(dict(vox=data.VOX, factor=data.FACTOR, grid=[data.NP, data.NY, data.NX], err=float(abs(G - ref).max()))))
""")
    assert out["vox"] == pytest.approx(0.02) and out["factor"] == [4, 2, 2] and out["grid"] == [16, 24, 20]
    assert out["err"] < 1e-6


@pytest.mark.parametrize("um", [[5, 5, 3], [10, 20, 10]])
def test_voxel_without_working_grid_is_refused(tmp_path, um):
    r = _python(_block(tmp_path, um), "from tilestack import data", check=False)
    assert r.returncode != 0 and "has no working grid" in r.stderr


def test_block_and_placement_refusals(tmp_path):
    """deep_a_mm in the last two planes of the window, and a slab moved past the volume's margin, stop with their limits."""
    block = _block(tmp_path, [20, 20, 20])
    b = json.loads(block.read_text())
    block.write_text(json.dumps(dict(b, deep_a_mm=1.24)))
    r = _python(block, "from tilestack import data", check=False)
    assert r.returncode != 0 and "at most 1.22 mm" in r.stderr
    block.write_text(json.dumps(b))
    r = _python(block, """
import numpy as np
from tilestack import compose, data, solve, tiles
compose.dev = "cpu"
lay = tiles.Layout(X0=0.0, Y0=0.0, PX=float(data.NX), PY=float(data.NY), SX=0.0, SY=0.0, W=float(data.NX), H=float(data.NY),
                   rows=1, cols=1, exists={1: [0]})
sol = dict(slabs=[1], shift=np.array([[data.PAD + 1.0, 0.0, 0.0]]), tiles=np.zeros((1, 1, 3)), G=4,
           field=np.zeros((1, 3, solve.Spline(4).n)))
compose.compose(sol, lay, data.WORK + "/v.npy")
""", check=False)
    assert r.returncode != 0 and "more than the volume's in-plane margin of 0.64 mm" in r.stderr


@pytest.mark.parametrize("um,name", [([20, 20, 20], "registered_20um"), ([10, 10, 10], "registered_10um"),
                                     ([5, 5, 5], "registered_5um"), ([10, 10, 5], "registered_10x10x5um")])
def test_volume_voxel_and_slab_voxel_share_the_world(tmp_path, um, name):
    """With no placement, output voxel (j, l, i) and slab voxel (j - PAD fx, l - PAD fy, i + z0 fz) share a world point.

    The volume is named by the voxel of the slab files.
    """
    out = _python(_block(tmp_path, um), """
import json
from tilestack import data, export
print(json.dumps(dict(aff=export._affine(-7).tolist(), slab=export.slab_affine().tolist(), f=data.FACTOR, pad=data.PAD,
                      name=export.name())))
""")
    aff, slab, (fz, fy, fx), pad = np.array(out["aff"]), np.array(out["slab"]), out["f"], out["pad"]
    assert out["name"] == name and np.linalg.det(aff[:3, :3]) < 0 and aff[2, 2] < 0
    for j, l, i in ((0, 0, 0), (70, 33, 9), (5, 140, 31)):
        assert np.allclose(aff @ [j, l, i, 1], slab @ [j - pad * fx, l - pad * fy, i - 7 * fz, 1])


def test_layout_in_file_pixels(tmp_path):
    """--layout in pixels of 10 um files gives the lattice of the same tiles on the 20 um working grid."""
    out = _python(_block(tmp_path, [10, 10, 10]), """
import json, numpy as np
from tilestack import tiles
spec = dict(X0=3.0, Y0=-2.0, PX=21.0, PY=25.0, SX=1.5, SY=-2.0, W=22.0, H=26.0, rows=2, cols=2)
lay = tiles.layout(spec)
xn, yn = np.random.default_rng(0).uniform(0, 47, (2, 500))
a = np.array(tiles.Layout(**spec).lattice(xn, yn))
b = np.array(lay.lattice((xn - 0.5) / 2, (yn - 0.5) / 2))     # file pixel x is working pixel (x - (f - 1) / 2) / f, f = 2
print(json.dumps(dict(err=float(np.abs(a - b).max()))))
""")
    assert out["err"] < 1e-9


@pytest.mark.parametrize("step,drop,read", [(1.7, (), True), (-2.1, (), True), (0.75, (), False), (0.9, (), False),
                                            (1.7, ((2, 0),), False)])
def test_lattice_from_the_outline(tmp_path, step, drop, read):
    """The outline gives the lattice of a full mosaic that steps by more than a working pixel per tile row and column.

    With smaller steps, rows at one position merge into one run. A tile missing at the edge breaks the staircase.
    Neither gives a lattice.
    """
    out = _python(_block(tmp_path, [20, 20, 20]), f"""
import json, numpy as np
from tilestack import tiles
U, corner = np.zeros((440, 480), bool), {{}}
for i in range(4):                                       # 4 x 5 tiles of 90 px at a 75 px pitch, corners floored
    for j in range(5):
        corner[i, j] = int(np.floor(30 + 75 * j + {step} * i)), int(np.floor(40 + 75 * i - 1.2 * {step} * j))
        if (i, j) not in {drop}:
            x, y = corner[i, j]
            U[y:y + 90, x:x + 90] = True
try:
    lay = tiles.fit_layout({{1: U, 2: U}})
except ValueError as e:
    print(json.dumps(str(e)))
else:
    err = max(np.hypot(*np.subtract(lay.corner(i, j), c)) for (i, j), c in corner.items())
    print(json.dumps(dict(rows=lay.rows, cols=lay.cols, err=float(err))))
""")
    if read:
        assert out["rows"] == 4 and out["cols"] == 5 and out["err"] < 1.5
    else:
        assert "--layout" in out                         # the refusal that asks for the lattice


PLANES = """
import json, numpy as np
from tilestack import data, match
at = lambda c, x, y: c[0] + c[1] * (x - data.XC) / 1000 + c[2] * (y - data.YC) / 1000
out = {}
x = np.array([160, 256, 352, 160, 256, 352, 160, 256, 640.0])                  # a false match beside eight others
y = np.array([256, 256, 256, 352, 352, 352, 448, 448, 448.0])
v = np.array([20, 20.1, 19.9, 20.05, 20, 19.95, 20.1, 20, 45.0])
c, n = match._plane(x, y, v)
out["beside"] = [n, float(np.abs(at(c, x[:8], y[:8]) - v[:8]).max())]
x = np.array([256, 352, 256, 352, 256, 352, 256, 352, 304.0])                  # a false match far from a small group
y = np.array([352, 352, 448, 448, 352, 352, 448, 448, 1408.0])
v = np.r_[np.full(8, 14.0), 4]
c, n = match._plane(x, y, v)
out["far"] = [n, float(np.abs(at(c, x[:8], y[:8]) - 14).max()), float(np.abs(v - (14 - 10 * (y - 400) / 1000)).max())]
rng = np.random.default_rng(1)                                                 # two ends of a tilted plane
x = np.r_[rng.uniform(64, 256, 8), rng.uniform(1024, 1216, 8)]
y = np.r_[rng.uniform(160, 256, 8), rng.uniform(1792, 1888, 8)]
true = (12.0, -2.0, -2.0)
v = at(true, x, y) + rng.normal(0, 0.1, 16)
c, n = match._plane(x, y, v)
out["ends"] = [n, float(np.abs(at(c, x, y) - at(true, x, y)).max()), float(np.abs(v[:8, None] - v[None, 8:]).min())]
x, y, v = 200 + 96.0 * np.arange(8), np.full(8, 160.0), np.full(8, 33.0)       # matches on one line
out["line"] = []
for xf, yf, vf in ((x, y, v), (np.r_[x, 584], np.r_[y, 1408], np.r_[v, 12.6])):
    c, n = match._plane(xf, yf, vf)
    out["line"].append([n, float(abs(at(c, 600, 660) - 33))])
print(json.dumps(dict(out, agree=match.AGREE)))
"""


@pytest.fixture(scope="module")
def planes(tmp_path_factory):
    return _python(_block(tmp_path_factory.mktemp("planes"), [20, 20, 20]), PLANES)


def test_plane_ignores_a_false_match_beside_the_others(planes):
    n, err = planes["beside"]
    assert n == 8 and err < 0.5


def test_plane_of_a_small_group_ignores_a_false_match_far_away(planes):
    n, err, tilted = planes["far"]
    assert tilted < planes["agree"] / 2                  # a tilted plane lies within the tolerance of all nine
    assert n == 8 and err < 0.5


def test_plane_keeps_matches_at_the_two_ends_of_a_tilted_plane(planes):
    n, err, gap = planes["ends"]
    assert gap > 2 * planes["agree"]                     # no untilted plane lies within the tolerance of both ends
    assert n == 16 and err < 0.5


def test_plane_has_no_tilt_across_matches_on_one_line(planes):
    assert all(n == 8 and err < 1e-4 for n, err in planes["line"])


def test_pair_without_a_kept_dense_match_joins_no_slabs(tmp_path):
    block = _block(tmp_path, [20, 20, 20])
    os.makedirs(tmp_path / "work" / "corr")
    z = np.zeros(4)                                      # cached dense matches of pair 1-2, none with a clear peak
    np.savez(tmp_path / "work" / "corr" / "m64_001_002.npz", zB=z, yB=z, xB=z, zA=z, yA=z, xA=z, peak=z, interior=z + 1,
             s=1, t=2)
    r = _python(block, "from tilestack import run; run.correspondences()", check=False)
    assert r.returncode != 0 and "pair 1-2: no dense match kept" in r.stderr


def test_placement_from_matches_of_a_known_placement(tmp_path):
    """Matches made by slab translations alone give those translations, up to their mean, which solve holds at zero.

    With its penalties near zero, solve also fits exactly the matches made by a moved tile and a field.
    """
    out = _python(_block(tmp_path, [20, 20, 20]), """
import json, numpy as np
from tilestack import data, solve, tiles
lay = tiles.Layout(X0=0.0, Y0=0.0, PX=data.NX / 2, PY=data.NY / 2, SX=0.0, SY=0.0, W=data.NX / 2, H=data.NY / 2,
                   rows=2, cols=2, exists={1: [0, 1, 2, 3], 2: [0, 1, 3]})
rng = np.random.default_rng(0)
xB, yB, zB = rng.uniform(0, data.NX, 300), rng.uniform(0, data.NY, 300), rng.uniform(4, 20, 300)
a = np.array([[0.4, -0.3, 0.2], [-0.6, 0.5, 1.1]])                              # working pixels and planes
e, f, out = np.zeros((2, 4, 3)), np.zeros((2, 3, solve.Spline(solve.FIELD).n)), []
for penalties in ({}, dict(lam_tile=0, lam_fuse=0, lam_field=1e-6)):
    if penalties:                                        # tile 1 of slab 2 moved, and a field in slab 2
        e[1, 1], f[1] = [0.8, -0.5, 0.3], rng.uniform(-0.5, 0.5, f[1].shape)
    u, v, w = solve.displacement(dict(slabs=[1, 2], shift=a, tiles=e, G=solve.FIELD, field=f), lay, 2, xB, yB)
    c = dict(xB=xB, yB=yB, zB=zB, xA=xB + u - a[0, 0], yA=yB + v - a[0, 1], zA=zB + w - a[0, 2], s=1, t=2)
    sol = solve.solve([c], lay, [1, 2], **penalties)
    out.append([float(np.abs(sol["shift"] - (a - a.mean(0))).max()),
                float(np.abs(np.stack(solve.residuals(sol, lay, c))).max())])
print(json.dumps(out))
""")
    (shift, res), (_, exact) = out
    assert shift < 0.01 and res < 0.01 and exact < 0.01


def test_volume_takes_the_slab_point_the_placement_puts_there(tmp_path):
    """compose takes for every output pixel the slab point and tile that the solve's forward map puts there.

    This holds exactly in depth, and in-plane within the sampling of the field on a 16 px lattice.
    """
    out = _python(_block(tmp_path, [20, 20, 20], shape=(64, 70, 40)), """
import json, numpy as np
from tilestack import compose, data, solve, tiles
compose.dev = "cpu"
lay = tiles.Layout(X0=0.0, Y0=0.0, PX=data.NX / 2, PY=data.NY / 2, SX=0.0, SY=0.0, W=data.NX / 2, H=data.NY / 2,
                   rows=2, cols=2, exists={1: [0, 1, 2, 3]})
e = np.array([[-0.7, -0.6, 0.0], [0.8, -0.5, 0.1], [-0.6, 0.7, -0.1], [0.7, 0.9, 0.0]])
sol = dict(slabs=[1], shift=np.array([[0.3, -0.6, 0.25]]), tiles=e[None], G=64,
           field=np.random.default_rng(0).uniform(-1, 1, (1, 3, solve.Spline(64).n)))
ny, nx = data.NY + 2 * data.PAD, data.NX + 2 * data.PAD
y, x, cell, zo = (v.numpy() for v in compose.inverse_map(sol, lay, 1, ny, nx, 1.0))
Y, X = np.mgrid[0:ny, 0:nx] - data.PAD
k = cell >= 0
u, v, w = solve.displacement(sol, lay, 1, x[k], y[k])
print(json.dumps(dict(n=int(k.sum()), tile=bool((lay.cell(x[k], y[k], 1) == cell[k]).all()),
                      inplane=float(np.hypot(x[k] + u - X[k], y[k] + v - Y[k]).max()), depth=float(np.abs(w - zo[k]).max()))))
""")
    assert out["n"] > 1000 and out["tile"] and out["inplane"] < 0.1 and out["depth"] < 1e-5


# at 5 um, 13 empty columns end slab 2's data on a working-pixel edge, past which compose fills in the cut surface
@pytest.mark.parametrize("um,factor,empty", [([5, 5, 5], [4, 4, 4], 13), ([10, 10, 5], [4, 2, 2], 12)])
def test_volume_samples_the_files_at_the_placed_points(tmp_path, um, factor, empty):
    """compose writes the trilinear samples of the slabs, from files whose sizes are not multiples of the factors.

    Nothing is written within the margin under a cut surface, nor from slab 2 where its file holds no data.
    """
    out = _python(_block(tmp_path, um, shape=(90, 59, 49), empty_cols=empty), COMPOSE.format(tiles2=False, field=False) + """
from scipy.ndimage import distance_transform_edt, map_coordinates
err, n, under, outside = 0.0, 0, 1e9, 0
for k, s in enumerate((1, 2)):
    iz, iy, ix = np.nonzero(np.isin(src, (s, s + compose.BELOW)))            # every voxel slab s wrote
    # output voxel i on a grid f times finer than the working grid is centred at working (i + 0.5) / f - 0.5
    z, y, x = ((i + 0.5) / f - 0.5 for i, f in zip((iz, iy, ix), data.FACTOR))
    w = [z0 + z - shift[k, 2], y - data.PAD - shift[k, 1], x - data.PAD - shift[k, 0]]       # unplaced, working voxels
    S, V = data.geometry(s)
    iy0, ix0 = distance_transform_edt(~V, return_distances=False, return_indices=True)
    cut = map_coordinates(S[iy0, ix0].astype(float), w[1:], order=1, mode="nearest")
    under = min(under, float((w[0] - cut).min()))
    c = np.array([(v + 0.5) * f - 0.5 for v, f in zip(w, data.FACTOR)])        # the points in the file's voxels
    inside = np.all((c >= 0) & (c <= np.array(data.SHAPE)[:, None] - 1), 0)
    outside += int((~inside).sum())
    err = max(err, float(np.abs(vol[iz, iy, ix][inside] - map_coordinates(data.load(s), c[:, inside], order=1)).max()))
    n += int(inside.sum())
    if s == 2:
        last = float(c[2].max())
print(json.dumps(dict(err=err, n=n, outside=outside, factor=data.FACTOR, last=last, nx=data.SHAPE[2], under=under,
                      margin=data.MARGIN, plane=vol.shape[1:], pad=data.PAD)))
""")
    assert out["factor"] == factor and out["outside"] == 0 and out["n"] > 500 and out["err"] < 1e-5
    assert out["plane"] == [59 + 2 * out["pad"] * factor[1], 49 + 2 * out["pad"] * factor[2]]
    assert out["last"] <= out["nx"] - empty - 1 + 0.01  # slab 2's last column with data, and compose's 1 % coverage tolerance
    assert out["under"] >= out["margin"] - 1e-4


@pytest.mark.parametrize("um,tiles2,field", [([20, 20, 20], False, False), ([5, 5, 5], False, False),
                                             ([20, 20, 20], True, False), ([5, 5, 5], True, False),
                                             ([20, 20, 20], True, True), ([10, 10, 5], True, True)])
def test_warps_resample_the_slabs_as_composed(tmp_path, um, tiles2, field):
    """SimpleITK resamples a slab in the world of export.slab_affine through its warp as compose placed it.

    Between moved tiles the warp holds the placement of the nearest tile, never a zero displacement.
    """
    pytest.importorskip("SimpleITK")
    out = _python(_block(tmp_path, um, shape=(90, 59, 49)), COMPOSE.format(tiles2=tiles2, field=field) + """
import nibabel as nib, SimpleITK as sitk
export.save_volume(vol, z0, W + "/reg.nii", src)
export.save_warps(sol, lay, W, z0, vol.shape)
ref, err, n, low = sitk.ReadImage(W + "/reg.nii"), 0.0, 0, 1e9
for s in (1, 2):
    nib.save(nib.Nifti1Image(np.transpose(data.load(s), (2, 1, 0)), export.slab_affine()), W + f"/slab{s}.nii")
    warp = nib.load(W + f"/warps/slab_{s:03d}.nii.gz").get_fdata()
    low = min(low, float(np.hypot(warp[..., 0], warp[..., 1]).min()))
    t = sitk.DisplacementFieldTransform(sitk.ReadImage(W + f"/warps/slab_{s:03d}.nii.gz", sitk.sitkVectorFloat64))
    res = sitk.GetArrayFromImage(sitk.Resample(sitk.ReadImage(W + f"/slab{s}.nii"), ref, t, sitk.sitkLinear, 0.0))
    m = np.isin(src, (s, s + compose.BELOW))
    err, n = max(err, float(np.abs(res[m] - vol[m]).max(initial=0.0))), n + int(m.sum())
print(json.dumps(dict(err=err, n=n, low=low, vox=data.VOX)))
""")
    assert out["n"] > 500 and out["err"] < 1e-5
    if tiles2 and not field:
        assert out["low"] > 0.2 * out["vox"]                 # every in-plane displacement at least 0.2 working voxels
