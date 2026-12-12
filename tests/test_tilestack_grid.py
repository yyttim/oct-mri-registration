"""tilestack on synthetic slabs, from the block JSON to the warps and the command line."""
import json
import os

import nibabel as nib
import numpy as np
import pytest
import torch
from scipy.ndimage import distance_transform_edt, gaussian_filter, map_coordinates

h5py = pytest.importorskip("h5py")
from tilestack import compose, data, export, match, solve, tiles  # noqa: E402
from tilestack.cli import main  # noqa: E402
from tilestack.run import correspondences, settings  # noqa: E402

MOVE = (10.3, -1.7, 2.45)       # slab 2 of the pair shows at (z, y, x) the tissue of slab 1 at (z, y, x) + MOVE
AGREE = match.AGREE_MM / 0.02   # in planes of a 20 um working grid


def _write(folder, M, um, **values):
    """Slab files s001.mat, ... of the volumes M {slab: (z, y, x)} at the voxel um (x, y, depth), and their block JSON."""
    for s, v in M.items():
        with h5py.File(folder / f"s{s:03d}.mat", "w") as f:
            f["M"] = v
            f["res_um"] = np.asarray(um, float).reshape(3, 1)
    block = dict(slab_file=str(folder / "s{:03d}.mat"), work=str(folder / "work"), slabs=sorted(M), neighbours=1, **values)
    (folder / "block.json").write_text(json.dumps(block))
    return folder / "block.json"


def _block(tmp_path, um, shape=(64, 48, 40), empty_cols=0):
    """Block JSON of two slabs of random mu_s under water."""
    M = {s: np.random.default_rng(s).random(shape).astype(np.float32) for s in (1, 2)}
    for v in M.values():
        v[:shape[0] // 8] *= 0.01                        # water above the cut surface
    if empty_cols:
        M[2][:, :, -empty_cols:] = 0                     # no data at the edge of slab 2
    window = shape[0] * um[2] / 1000
    return _write(tmp_path, M, um, margin_mm=0.04, deep_mm=0.5 * window, deep_a_mm=0.6 * window)


@pytest.fixture(scope="module")
def pair(tmp_path_factory):
    """Block JSON of two 20 um slabs of 48 x 320 x 320 voxels with water above plane 6, slab 2 moved by MOVE."""
    T = gaussian_filter(np.random.default_rng(3).standard_normal((72, 336, 336)), 1.2)
    T = (T / T.std()).astype(np.float32)
    z, y, x = np.mgrid[0:48, 0:320, 0:320].astype(np.float32)
    M = {}
    for s, (dz, dy, dx) in ((1, (0, 0, 0)), (2, MOVE)):
        M[s] = (10 ** (0.3 * map_coordinates(T, [z + dz, y + dy + 8, x + dx + 8], order=3, mode="nearest"))).astype(np.float32)
        M[s][:6] = 0.01                                  # water above the cut
    return _write(tmp_path_factory.mktemp("pair"), M, [20, 20, 20], margin_mm=0.04, deep_mm=0.6, deep_a_mm=0.9)


def test_working_grid_from_res_um(tmp_path):
    block = data.load_block(_block(tmp_path, [10, 10, 5]))
    M, G = data.load(block, 1), data.load_grid(block, 1)
    ref = M.reshape(16, 4, 24, 2, 20, 2).mean((1, 3, 5))
    assert block.vox == pytest.approx(0.02) and block.factor == (4, 2, 2) and (block.nz, block.ny, block.nx) == (16, 24, 20)
    assert np.abs(G - ref).max() < 1e-6


@pytest.mark.parametrize("um", [[5, 5, 3], [10, 20, 10]])
def test_voxel_without_working_grid_is_refused(tmp_path, um):
    with pytest.raises(ValueError, match="has no working grid"):
        data.load_block(_block(tmp_path, um))


@pytest.mark.parametrize("um", [[20, 20, 0], [10, 10, -5]])
def test_voxel_not_positive_is_refused(tmp_path, um):
    with pytest.raises(ValueError, match="three positive values"):
        data.load_block(_block(tmp_path, um))


@pytest.mark.parametrize("change,message", [(dict(deep_a_mm=1.24), r"at most 1\.22 mm"),
                                            (dict(neighbours=0), "neighbours must be 1 or more"),
                                            (dict(slab_file="slab.mat"), "each slab its own file"),
                                            (dict(slab_file="s{n:03d}.mat"), "format string of the slab number"),
                                            (dict(slabs=[1, 3]), r"slab 3: .*s003\.mat: no such file"),
                                            (dict(margin_mm=None), "the block JSON lacks margin_mm"),
                                            (dict(slabs=40), "slabs of the wrong type"),
                                            (dict(neighbours=2.5), "neighbours of the wrong type")])
def test_block_json_refusals(tmp_path, change, message):
    """A block JSON tilestack cannot use stops with a message that names the problem (None: the key left out)."""
    path = _block(tmp_path, [20, 20, 20])
    b = dict(json.loads(path.read_text()), **change)
    path.write_text(json.dumps({k: v for k, v in b.items() if v is not None}))
    with pytest.raises(ValueError, match=message):
        data.load_block(path)


def test_slab_moved_past_the_padding_is_refused(tmp_path):
    block = data.load_block(_block(tmp_path, [20, 20, 20]))
    lay = tiles.Layout(X0=0.0, Y0=0.0, PX=float(block.nx), PY=float(block.ny), SX=0.0, SY=0.0, W=float(block.nx),
                       H=float(block.ny), rows=1, cols=1, exists={1: [0]})
    sol = dict(slabs=[1], shift=np.array([[block.pad + 1.0, 0.0, 0.0]]), tiles=np.zeros((1, 1, 3)), G=4,
               field=np.zeros((1, 3, solve.Spline(4, block.ny, block.nx).n)))
    with pytest.raises(ValueError, match="more than the volume's in-plane padding of 0.64 mm"):
        compose.compose(block, sol, lay, str(tmp_path / "v.npy"), "cpu")


def test_caches_of_other_settings_or_slab_files_are_refused(tmp_path):
    """The same settings pass; another device, a rewritten slab file or another block JSON stops the run."""
    path = _block(tmp_path, [20, 20, 20])
    block = data.load_block(path)
    data.check_work(block, settings(block, "cpu"))
    data.check_work(block, settings(block, "cpu"))
    with pytest.raises(ValueError, match=r"other settings \(device\)"):
        data.check_work(block, settings(block, "cuda"))
    st = os.stat(tmp_path / "s002.mat")
    os.utime(tmp_path / "s002.mat", ns=(st.st_atime_ns, st.st_mtime_ns + 10 ** 9))       # slab 2 written again
    with pytest.raises(ValueError, match=r"other settings \(slab_files\)"):
        data.check_work(block, settings(block, "cpu"))
    os.utime(tmp_path / "s002.mat", ns=(st.st_atime_ns, st.st_mtime_ns))
    path.write_text(json.dumps(dict(json.loads(path.read_text()), margin_mm=0.08)))
    block = data.load_block(path)
    with pytest.raises(ValueError, match=r"other settings \(block\)"):
        data.check_work(block, settings(block, "cpu"))


@pytest.mark.parametrize("um,name", [([20, 20, 20], "registered_20um"), ([10, 10, 10], "registered_10um"),
                                     ([5, 5, 5], "registered_5um"), ([10, 10, 5], "registered_10x10x5um")])
def test_volume_voxel_and_slab_voxel_share_the_world(tmp_path, um, name):
    """With no placement, output voxel (j, l, i) and slab voxel (j - pad fx, l - pad fy, i + z0 fz) share a world point.

    The volume is named by the voxel of the slab files.
    """
    block = data.load_block(_block(tmp_path, um))
    aff, slab, (fz, fy, fx), pad = export._affine(block, -7), export.slab_affine(block), block.factor, block.pad
    assert export.name(block) == name and np.linalg.det(aff[:3, :3]) < 0 and aff[2, 2] < 0
    for j, l, i in ((0, 0, 0), (70, 33, 9), (5, 140, 31)):
        assert np.allclose(aff @ [j, l, i, 1], slab @ [j - pad * fx, l - pad * fy, i - 7 * fz, 1])


def test_cut_surface_at_the_water_step(tmp_path):
    """The cut surface is the first plane under the water. A pixel more than 0.06 mm off its 3 x 3 median takes it."""
    block = data.load_block(_block(tmp_path, [10, 10, 5]))      # water in file planes 0-7: working planes 0-1
    assert [np.unique(data.geometry(block, s)[0]).tolist() for s in (1, 2)] == [[2.0], [2.0]]
    G, moved = data.load_grid(block, 1), []
    for k in (3, 4):                                     # the cut of one pixel 0.06 and 0.08 mm deeper
        H = G.copy()
        H[2:2 + k, 12, 10] *= 0.01
        moved.append(float(data.surface(H, block.vox)[0][12, 10]))
    assert moved == [5.0, 2.0]


def test_layout_in_file_pixels(tmp_path):
    """--layout in pixels of 10 um files gives the lattice of the same tiles on the 20 um working grid."""
    block = data.load_block(_block(tmp_path, [10, 10, 10]))
    spec = dict(X0=3.0, Y0=-2.0, PX=21.0, PY=25.0, SX=1.5, SY=-2.0, W=22.0, H=26.0, rows=2, cols=2)
    lay = tiles.layout(block, spec)
    xn, yn = np.random.default_rng(0).uniform(0, 47, (2, 500))
    a = np.array(tiles.Layout(**spec).lattice(xn, yn))
    b = np.array(lay.lattice((xn - 0.5) / 2, (yn - 0.5) / 2))     # file pixel x is working pixel (x - (f - 1) / 2) / f, f = 2
    assert np.abs(a - b).max() < 1e-9
    with pytest.raises(ValueError, match="nothing else"):
        tiles.layout(block, dict(spec, Z0=0.0))


@pytest.mark.parametrize("step,drop,read", [(1.7, (), True), (-2.1, (), True), (0.75, (), False), (0.9, (), False),
                                            (1.7, ((2, 0),), False)])
def test_lattice_from_the_outline(step, drop, read):
    """The outline gives the lattice of a full mosaic that steps by more than a working pixel per tile row and column.

    With smaller steps, rows at one position merge into one run. A tile missing at the edge breaks the staircase.
    Neither gives a lattice.
    """
    U, corner = np.zeros((440, 480), bool), {}
    for i in range(4):                                   # 4 x 5 tiles of 90 px at a 75 px pitch, corners floored
        for j in range(5):
            corner[i, j] = int(np.floor(30 + 75 * j + step * i)), int(np.floor(40 + 75 * i - 1.2 * step * j))
            if (i, j) not in drop:
                x, y = corner[i, j]
                U[y:y + 90, x:x + 90] = True
    if read:
        lay = tiles.fit_layout({1: U, 2: U})
        err = max(np.hypot(*np.subtract(lay.corner(i, j), c)) for (i, j), c in corner.items())
        assert lay.rows == 4 and lay.cols == 5 and err < 1.5
    else:
        with pytest.raises(ValueError, match="--layout"):         # the refusal that asks for the lattice
            tiles.fit_layout({1: U, 2: U})


def _at(c, x, y):
    """The plane c of match._plane at (x, y)."""
    return c[0] + c[1] * x / 1000 + c[2] * y / 1000


def test_plane_ignores_a_false_match_beside_the_others():
    x = np.array([160, 256, 352, 160, 256, 352, 160, 256, 640.0])
    y = np.array([256, 256, 256, 352, 352, 352, 448, 448, 448.0])
    v = np.array([20, 20.1, 19.9, 20.05, 20, 19.95, 20.1, 20, 45.0])
    c, n = match._plane(x, y, v, AGREE)
    assert n == 8 and np.abs(_at(c, x[:8], y[:8]) - v[:8]).max() < 0.5


def test_plane_of_a_small_group_ignores_a_false_match_far_away():
    x = np.array([256, 352, 256, 352, 256, 352, 256, 352, 304.0])
    y = np.array([352, 352, 448, 448, 352, 352, 448, 448, 1408.0])
    v = np.r_[np.full(8, 14.0), 4]
    assert np.abs(v - (14 - 10 * (y - 400) / 1000)).max() < AGREE / 2     # a tilted plane lies within the tolerance of all nine
    c, n = match._plane(x, y, v, AGREE)
    assert n == 8 and np.abs(_at(c, x[:8], y[:8]) - 14).max() < 0.5


def test_plane_keeps_matches_at_the_two_ends_of_a_tilted_plane():
    rng = np.random.default_rng(1)
    x = np.r_[rng.uniform(64, 256, 8), rng.uniform(1024, 1216, 8)]
    y = np.r_[rng.uniform(160, 256, 8), rng.uniform(1792, 1888, 8)]
    true = (12.0, -2.0, -2.0)
    v = _at(true, x, y) + rng.normal(0, 0.1, 16)
    assert np.abs(v[:8, None] - v[None, 8:]).min() > 2 * AGREE    # no untilted plane lies within the tolerance of both ends
    c, n = match._plane(x, y, v, AGREE)
    assert n == 16 and np.abs(_at(c, x, y) - _at(true, x, y)).max() < 0.5


def test_plane_has_no_tilt_across_matches_on_one_line():
    x, y, v = 200 + 96.0 * np.arange(8), np.full(8, 160.0), np.full(8, 33.0)
    for xf, yf, vf in ((x, y, v), (np.r_[x, 584], np.r_[y, 1408], np.r_[v, 12.6])):
        c, n = match._plane(xf, yf, vf, AGREE)
        assert n == 8 and abs(_at(c, 600, 660) - 33) < 1e-4


def test_matches_of_a_known_move(pair):
    """The cut surfaces lie at the water step, and the kept matches recover the move between the slabs."""
    block = data.load_block(pair)
    assert all((data.geometry(block, s)[0] == 6).all() for s in (1, 2))
    LA, LB = (torch.from_numpy(data.load_log(block, s)) for s in (1, 2))
    c = match.match_pair(block, 1, 2, LA, LB)
    c = match.keep(c, match.good(c))
    moved = [np.median(c[f"{a}A"] - c[f"{a}B"]) for a in "zyx"]
    assert len(c["zB"]) > 100 and np.allclose(moved, MOVE, atol=0.2)


def test_pair_without_a_kept_dense_match_joins_no_slabs(tmp_path):
    block = data.load_block(_block(tmp_path, [20, 20, 20]))
    os.makedirs(tmp_path / "work" / "corr")
    z = np.zeros(4)                                      # cached dense matches of pair 1-2, none with a clear peak
    np.savez(tmp_path / "work" / "corr" / "pair_001_002.npz", zB=z, yB=z, xB=z, zA=z, yA=z, xA=z, peak=z, interior=z + 1,
             s=1, t=2)
    with pytest.raises(ValueError, match="pair 1-2: no dense match kept"):
        correspondences(block, "cpu")


def test_placement_from_matches_of_a_known_placement(tmp_path):
    """Matches made by slab translations alone give those translations, up to their mean, which solve holds at zero.

    Matches moved 10 px and 10 planes off, one in 20, pull neither the shifts nor the fit of the others. With its
    penalties near zero, solve also fits exactly the matches made by a moved tile and a field.
    """
    block = data.load_block(_block(tmp_path, [20, 20, 20]))
    lay = tiles.Layout(X0=0.0, Y0=0.0, PX=block.nx / 2, PY=block.ny / 2, SX=0.0, SY=0.0, W=block.nx / 2, H=block.ny / 2,
                       rows=2, cols=2, exists={1: [0, 1, 2, 3], 2: [0, 1, 3]})
    rng = np.random.default_rng(0)
    xB, yB, zB = rng.uniform(0, block.nx, 300), rng.uniform(0, block.ny, 300), rng.uniform(4, 20, 300)
    a = np.array([[0.4, -0.3, 0.2], [-0.6, 0.5, 1.1]])                              # working pixels and planes
    G = int(round(solve.FIELD_MM / block.vox))                                     # the field's control spacing in solve
    e, f = np.zeros((2, 4, 3)), np.zeros((2, 3, solve.Spline(G, block.ny, block.nx).n))

    def matches():
        u, v, w = solve.displacement(block, dict(slabs=[1, 2], shift=a, tiles=e, G=G, field=f), lay, 2, xB, yB)
        return dict(xB=xB, yB=yB, zB=zB, xA=xB + u - a[0, 0], yA=yB + v - a[0, 1], zA=zB + w - a[0, 2], s=1, t=2)

    def fit(c, **penalties):
        """Error of the solved shifts, and the residuals of the matches c."""
        sol = solve.solve(block, [c], lay, **penalties)
        return np.abs(sol["shift"] - (a - a.mean(0))).max(), np.abs(np.stack(solve.residuals(block, sol, lay, c)))

    c = matches()
    shift, res = fit(c)
    assert shift < 0.01 and res.max() < 0.01
    off, ok = 10.0 * (np.arange(300) % 20 == 0), np.arange(300) % 20 > 0
    shift, res = fit(dict(c, xA=c["xA"] + off, yA=c["yA"] + off, zA=c["zA"] + off))
    assert shift < 0.05 and res[:, ok].max() < 0.1
    e[1, 1], f[1] = [0.8, -0.5, 0.3], rng.uniform(-0.5, 0.5, f[1].shape)            # tile 1 of slab 2 moved, a field in slab 2
    _, res = fit(matches(), lam_tile=0, lam_fuse=0, lam_field=1e-6)
    assert res.max() < 0.01


def test_volume_takes_the_slab_point_the_placement_puts_there(tmp_path):
    """compose takes for every output pixel the slab point and tile that the solve's forward map puts there.

    This holds exactly in depth, and in-plane within the sampling of the field on a 16 px lattice.
    """
    block = data.load_block(_block(tmp_path, [20, 20, 20], shape=(64, 70, 40)))
    lay = tiles.Layout(X0=0.0, Y0=0.0, PX=block.nx / 2, PY=block.ny / 2, SX=0.0, SY=0.0, W=block.nx / 2, H=block.ny / 2,
                       rows=2, cols=2, exists={1: [0, 1, 2, 3]})
    e = np.array([[-0.7, -0.6, 0.0], [0.8, -0.5, 0.1], [-0.6, 0.7, -0.1], [0.7, 0.9, 0.0]])
    sol = dict(slabs=[1], shift=np.array([[0.3, -0.6, 0.25]]), tiles=e[None], G=64,
               field=np.random.default_rng(0).uniform(-1, 1, (1, 3, solve.Spline(64, block.ny, block.nx).n)))
    ny, nx = block.ny + 2 * block.pad, block.nx + 2 * block.pad
    y, x, cell, zo = (v.numpy() for v in compose.inverse_map(block, sol, lay, 1, ny, nx, 1.0, "cpu"))
    Y, X = np.mgrid[0:ny, 0:nx] - block.pad
    k = cell >= 0
    u, v, w = solve.displacement(block, sol, lay, 1, x[k], y[k])
    assert k.sum() > 1000 and (lay.cell(x[k], y[k], 1) == cell[k]).all()
    assert np.hypot(x[k] + u - X[k], y[k] + v - Y[k]).max() < 0.1 and np.abs(w - zo[k]).max() < 1e-5


def _compose(block, path, tiles2, field):
    """compose on the CPU of two slabs moved apart, over 1 tile or 2 x 2 tiles that move apart at the seams."""
    if tiles2:
        lay = tiles.Layout(X0=0.0, Y0=0.0, PX=block.nx / 2, PY=block.ny / 2, SX=0.0, SY=0.0, W=block.nx / 2,
                           H=block.ny / 2, rows=2, cols=2, exists={1: [0, 1, 2, 3], 2: [0, 1, 2, 3]})
        e = np.array([[-0.7, -0.6, 0.0], [0.8, -0.5, 0.1], [-0.6, 0.7, -0.1], [0.7, 0.9, 0.0]])
    else:
        lay = tiles.Layout(X0=0.0, Y0=0.0, PX=float(block.nx), PY=float(block.ny), SX=0.0, SY=0.0, W=float(block.nx),
                           H=float(block.ny), rows=1, cols=1, exists={1: [0], 2: [0]})
        e = np.zeros((1, 3))
    n = solve.Spline(4, block.ny, block.nx).n
    shift = np.array([[0.3, -0.6, 0.25], [-0.3, 0.6, -0.25]])                    # working pixels and planes
    sol = dict(slabs=[1, 2], shift=shift, tiles=np.stack([e, e]), G=4, field=np.zeros((2, 3, n)))
    if field:                                            # a smooth field of up to 1 working pixel or plane, 4 px spacing
        sol.update(field=np.random.default_rng(0).uniform(-1, 1, (2, 3, n)))
    vol, z0, src = compose.compose(block, sol, lay, path, "cpu")
    return lay, sol, np.asarray(vol), z0, src


# at 5 um, 13 empty columns end slab 2's data on a working-pixel edge, past which compose fills in the cut surface
@pytest.mark.parametrize("um,factor,empty", [([5, 5, 5], (4, 4, 4), 13), ([10, 10, 5], (4, 2, 2), 12)])
def test_volume_samples_the_files_at_the_placed_points(tmp_path, um, factor, empty):
    """compose writes the trilinear samples of the slabs, from files whose sizes are not multiples of the factors.

    Nothing is written within the margin under a cut surface, nor from slab 2 where its file holds no data.
    """
    block = data.load_block(_block(tmp_path, um, shape=(90, 59, 49), empty_cols=empty))
    lay, sol, vol, z0, src = _compose(block, str(tmp_path / "v.npy"), False, False)
    err, n, under, outside = 0.0, 0, 1e9, 0
    for k, s in enumerate((1, 2)):
        iz, iy, ix = np.nonzero(np.isin(src, (s, s + compose.BELOW)))            # every voxel slab s wrote
        # output voxel i on a grid f times finer than the working grid is centred at working (i + 0.5) / f - 0.5
        z, y, x = ((i + 0.5) / f - 0.5 for i, f in zip((iz, iy, ix), block.factor))
        shift = sol["shift"][k]
        w = [z0 + z - shift[2], y - block.pad - shift[1], x - block.pad - shift[0]]       # unplaced, working voxels
        S, V = data.geometry(block, s)
        iy0, ix0 = distance_transform_edt(~V, return_distances=False, return_indices=True)
        cut = map_coordinates(S[iy0, ix0].astype(float), w[1:], order=1, mode="nearest")
        under = min(under, float((w[0] - cut).min()))
        c = np.array([(v + 0.5) * f - 0.5 for v, f in zip(w, block.factor)])        # the points in the file's voxels
        inside = np.all((c >= 0) & (c <= np.array(block.shape)[:, None] - 1), 0)
        outside += int((~inside).sum())
        sampled = map_coordinates(data.load(block, s), c[:, inside], order=1)
        err = max(err, float(np.abs(vol[iz, iy, ix][inside] - sampled).max()))
        n += int(inside.sum())
        if s == 2:
            last = float(c[2].max())
    assert block.factor == factor and outside == 0 and n > 500 and err < 1e-5
    assert vol.shape[1:] == (59 + 2 * block.pad * factor[1], 49 + 2 * block.pad * factor[2])
    assert last <= block.shape[2] - empty - 1 + 0.01  # slab 2's last column with data, and compose's 1 % coverage tolerance
    assert under >= block.margin - 1e-4


@pytest.mark.parametrize("um,tiles2,field", [([20, 20, 20], False, False), ([5, 5, 5], False, False),
                                             ([20, 20, 20], True, False), ([5, 5, 5], True, False),
                                             ([20, 20, 20], True, True), ([10, 10, 5], True, True)])
def test_warps_resample_the_slabs_as_composed(tmp_path, um, tiles2, field):
    """SimpleITK resamples a slab in the world of export.slab_affine through its warp as compose placed it.

    Between moved tiles the warp holds the placement of the nearest tile, never a zero displacement.
    """
    sitk = pytest.importorskip("SimpleITK")
    block = data.load_block(_block(tmp_path, um, shape=(90, 59, 49)))
    lay, sol, vol, z0, src = _compose(block, str(tmp_path / "v.npy"), tiles2, field)
    export.save_volume(block, vol, z0, str(tmp_path / "reg.nii"), src)
    export.save_warps(block, sol, lay, str(tmp_path), z0, vol.shape, "cpu")
    ref, err, n, low = sitk.ReadImage(str(tmp_path / "reg.nii")), 0.0, 0, 1e9
    for s in (1, 2):
        nib.save(nib.Nifti1Image(np.transpose(data.load(block, s), (2, 1, 0)), export.slab_affine(block)),
                 tmp_path / f"slab{s}.nii")
        warp = str(tmp_path / "warps" / f"slab_{s:03d}.nii.gz")
        d = nib.load(warp).get_fdata()
        low = min(low, float(np.hypot(d[..., 0], d[..., 1]).min()))
        t = sitk.DisplacementFieldTransform(sitk.ReadImage(warp, sitk.sitkVectorFloat64))
        moved = sitk.Resample(sitk.ReadImage(str(tmp_path / f"slab{s}.nii")), ref, t, sitk.sitkLinear, 0.0)
        res = sitk.GetArrayFromImage(moved)
        m = np.isin(src, (s, s + compose.BELOW))
        err, n = max(err, float(np.abs(res[m] - vol[m]).max(initial=0.0))), n + int(m.sum())
    assert n > 500 and err < 1e-5
    if tiles2 and not field:
        assert low > 0.2 * block.vox                     # every in-plane displacement at least 0.2 working voxels


def test_run_on_the_cpu(pair, tmp_path):
    """python -m tilestack registers the pair on the CPU and writes the volume, the source map, the warps and run.json."""
    path = tmp_path / "block.json"
    path.write_text(json.dumps(dict(json.loads(pair.read_text()), work=str(tmp_path / "work"))))
    lattice = tmp_path / "lattice.json"                  # one tile over the whole slab, in pixels of the slab files
    lattice.write_text(json.dumps(dict(X0=0.0, Y0=0.0, PX=320.0, PY=320.0, SX=0.0, SY=0.0, W=320.0, H=320.0, rows=1, cols=1)))
    out = tmp_path / "out"
    assert main([str(path), str(out), "--layout", str(lattice), "--device", "cpu"]) == 0
    rec = json.loads((out / "run.json").read_text())
    r = rec["residuals"]["neighbours_1"]
    assert rec["pairs"] == 1 and not rec["skipped"] and r["inplane_um_median"] < 2 and r["depth_um_median"] < 2
    assert sorted(p.name for p in out.iterdir()) == ["registered_20um.nii.gz", "registered_20um_source.nii.gz", "run.json",
                                                     "warps"]


def test_command_line_refusals(tmp_path, capsys, monkeypatch):
    """Input tilestack cannot use ends in one line on stderr and exit code 2, a missing GPU before anything is read."""
    missing = tmp_path / "missing.json"
    assert main([str(missing), str(tmp_path / "out"), "--device", "cpu"]) == 2
    assert capsys.readouterr().err == f"tilestack: error: {missing}: no such file\n"
    block, lattice = _block(tmp_path, [20, 20, 20]), tmp_path / "lattice.json"
    lattice.write_text("null")                           # a --layout file without a lattice
    assert main([str(block), str(tmp_path / "out"), "--layout", str(lattice), "--device", "cpu"]) == 2
    assert capsys.readouterr().err == f"tilestack: error: {lattice}: not a JSON object\n"
    (tmp_path / "work").mkdir(exist_ok=True)
    cached = tmp_path / "work" / "layout.json"               # the lattice saved where the run caches its own
    cached.write_text(json.dumps(dict(X0=0.0, Y0=0.0, PX=40.0, PY=48.0, SX=0.0, SY=0.0, W=40.0, H=48.0, rows=1, cols=1)))
    text = cached.read_text()
    assert main([str(block), str(tmp_path / "out"), "--layout", str(cached), "--device", "cpu"]) == 2
    assert "is an input of this run" in capsys.readouterr().err and cached.read_text() == text
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert main([str(missing), str(tmp_path / "out")]) == 2
    assert capsys.readouterr().err.startswith("tilestack: error: CUDA is not available")
    assert not (tmp_path / "out").exists()
