"""tilestack on synthetic slabs, from the block JSON to the warps and the command line."""
import json
import os
from contextlib import nullcontext
from dataclasses import replace

import nibabel as nib
import numpy as np
import pytest
import torch
from scipy.ndimage import distance_transform_edt, gaussian_filter, map_coordinates
from scipy.sparse.linalg import splu

h5py = pytest.importorskip("h5py")
from tilestack import compose, data, export, match, solve, tiles  # noqa: E402
from tilestack.cli import main  # noqa: E402
from tilestack.run import _placed_step, bridges, correspondences, settings  # noqa: E402

MOVE = (10.3, -1.7, 2.45)       # slab 2 of the pair shows at (z, y, x) the tissue of slab 1 at (z, y, x) + MOVE
AGREE = np.array(match.AGREE_MM) / 0.02   # in voxels of a 20 um working grid
# translations (x, y, z) of 2 x 2 tiles that open the seams between them, in working pixels and planes
APART = np.array([[-0.7, -0.6, 0.0], [0.8, -0.5, 0.1], [-0.6, 0.7, -0.1], [0.7, 0.9, 0.0]])


def _write(folder, M, um, **values):
    """Slab files s001.mat, ... of the volumes M {slab: (z, y, x)} and their block JSON.

    um is the voxel (x, y, depth), or {slab: voxel}.
    """
    for s, v in M.items():
        with h5py.File(folder / f"s{s:03d}.mat", "w") as f:
            f["M"] = v
            f["res_um"] = np.asarray(um[s] if isinstance(um, dict) else um, float).reshape(3, 1)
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
    return _write(tmp_path_factory.mktemp("pair"), M, [20, 20, 20], margin_mm=0.04, deep_mm=0.6, deep_a_mm=0.7)


def test_working_grid_from_res_um(tmp_path):
    block = data.load_block(_block(tmp_path, [12, 12, 6]))
    M, G = data.load(block, 1), data.load_grid(block, 1)
    ref = M.reshape(16, 4, 24, 2, 20, 2).mean((1, 3, 5))
    assert block.vox == pytest.approx(0.024) and block.factor == (4, 2, 2)          # the multiple of 12 um nearest 20 um
    assert G.shape == (block.windows[1].nz, block.ny, block.nx) == (16, 24, 20)
    assert np.abs(G - ref).max() < 1e-6


@pytest.mark.parametrize("vz,planes", [(3, 80), (np.float32(10 / 3), 300), (7, 40), (12, 100), (15, 20), (20, 14), (40, 7),
                                       (50, 6)])
def test_working_planes_keep_the_depth(tmp_path, vz, planes):
    """mu_s equal to the depth in um stays so on the working planes, to a fraction of a plane, at any depth voxel."""
    depth = (np.arange(planes) + 0.5) * vz                                          # um from the top of the window
    M = np.broadcast_to(depth[:, None, None], (planes, 40, 40)).astype(np.float32)
    block = data.load_block(_write(tmp_path, {1: M, 2: M}, [20, 20, vz], margin_mm=0.04, deep_mm=0.12, deep_a_mm=0.12))
    G = data.load_grid(block, 1)
    centre = (np.arange(len(G)) + 0.5) * 20
    inside = (centre >= depth[0]) & (centre <= depth[-1])
    assert len(G) == round(planes * vz / 20) and inside.sum() > 6
    assert np.abs(G[inside] - centre[inside, None, None]).max() < 1.3


@pytest.mark.parametrize("um,message", [([20, 20, 0], "three positive values"), ([10, 10, -5], "three positive values"),
                                        ([10, 20, 10], "x and y voxels must be equal: 10 and 20 um"),
                                        ([20, 20, 2.5], r"slab 1: a window of 64 planes of 2\.5 um is too shallow")])
def test_voxel_refusals(tmp_path, um, message):
    with pytest.raises(ValueError, match=message):
        data.load_block(_block(tmp_path, um))


@pytest.mark.parametrize("nx,um", [(41, 20), (40, 10)])
def test_slabs_of_other_size_or_voxel_in_x_or_y_are_refused(tmp_path, nx, um):
    M = {1: np.ones((40, 48, 40), np.float32), 2: np.ones((40, 48, nx), np.float32)}
    path = _write(tmp_path, M, {1: [20, 20, 20], 2: [um, um, 20]}, margin_mm=0.04, deep_mm=0.4, deep_a_mm=0.5)
    with pytest.raises(ValueError, match="slabs 1 and 2 differ in size or voxel in x or y"):
        data.load_block(path)


def test_depth_limits_stay_inside_every_window(tmp_path):
    """deep_mm and deep_a_mm end at the last plane but two of a slab whose window is shallower."""
    M = {1: np.ones((60, 48, 40), np.float32), 2: np.ones((16, 48, 40), np.float32)}
    path = _write(tmp_path, M, {1: [20, 20, 20], 2: [20, 20, 40]}, margin_mm=0.04, deep_mm=0.8, deep_a_mm=1.0)
    w = data.load_block(path).windows
    assert [(w[s].planes, w[s].nz, w[s].deep, w[s].deep_a) for s in (1, 2)] == [(60, 60, 40, 50), (16, 32, 29, 29)]


@pytest.mark.parametrize("change,message", [(dict(deep_a_mm=1.24), r"at most 1\.22 mm"),
                                            (dict(deep_mm=0.9), "deep_a_mm .* at least deep_mm"),
                                            (dict(deep_mm=0.08), r"at least 0\.12 mm"),
                                            (dict(neighbours=0), "neighbours must be 1 or more"),
                                            (dict(slabs=[2, 1002]), "from 0 to 999"),
                                            (dict(slab_file="slab.mat"), "each slab its own file"),
                                            (dict(slab_file="s{n:03d}.mat"), "format string of the slab number"),
                                            (dict(slabs=[1, 3]), r"slab 3: .*s003\.mat: no such file"),
                                            (dict(slabs=[1, 4]), r"slab 4: .*s004\.mat cannot be read as HDF5"),
                                            (dict(margin_mm=-0.04), "margin_mm .* must be at least 0"),
                                            (dict(margin_mm=0.7), "margin_mm .* less than deep_mm"),
                                            (dict(margin_mm=None), "the block JSON lacks margin_mm"),
                                            (dict(slabs=40), "slabs of the wrong type"),
                                            (dict(neighbours=2.5), "neighbours of the wrong type")])
def test_block_json_refusals(tmp_path, change, message):
    """A block JSON tilestack cannot use stops with a message that names the problem (None: the key left out)."""
    path = _block(tmp_path, [20, 20, 20])
    (tmp_path / "s004.mat").write_bytes(b"MATLAB 5.0 MAT-file")          # saved without -v7.3
    b = dict(json.loads(path.read_text()), **change)
    path.write_text(json.dumps({k: v for k, v in b.items() if v is not None}))
    with pytest.raises(ValueError, match=message):
        data.load_block(path)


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


def test_cut_surface_at_the_water_step(tmp_path):
    """The cut surface is the first plane under the water, in speckle too, and never the rise at the end of the window.

    Where the tissue reaches above the window, it is the window's first plane.
    """
    block = data.load_block(_block(tmp_path, [10, 10, 5]))      # water in file planes 0-7: working planes 0-1
    assert [np.unique(data.geometry(block, s)[0]).tolist() for s in (1, 2)] == [[2.0], [2.0]]
    M = 10 ** np.random.default_rng(0).normal(0, 0.15, (60, 80, 80))
    M[:12, 20:] *= 0.2
    M[50:] *= 20
    surf, valid = data.surface(M, 0.02, 43)
    assert valid.all() and (np.abs(surf[23:] - 12) <= 1).mean() > 0.99 and (surf[:17] == 0).mean() > 0.99


def test_missing_values_count_as_0(tmp_path):
    """NaN outside the imaged tiles gives the slab and the cut surface that 0 gives, and a slab without tissue is refused."""
    M = np.random.default_rng(0).random((40, 48, 40)).astype(np.float32) + 1
    M[:6] = 0.01
    M[:, :, 30:] = 0
    M[18:22, 10:12, 10:12] = 0                           # also in the middle of the tissue, which stays covered
    N = np.where(M == 0, np.nan, M)
    block = data.load_block(_write(tmp_path, {1: M, 2: N, 3: 0 * M}, [10, 10, 10], margin_mm=0.02, deep_mm=0.2, deep_a_mm=0.3))
    assert np.array_equal(data.load(block, 1), data.load(block, 2))
    assert np.array_equal(data.load_grid(block, 1), data.load_grid(block, 2))
    assert all(np.array_equal(a, b) for a, b in zip(data.geometry(block, 1), data.geometry(block, 2)))
    assert data.geometry(block, 1)[1].sum() == 24 * 15
    with pytest.raises(ValueError, match="slab 3: M holds no positive value"):
        data.geometry(block, 3)


def test_layout_in_file_pixels(tmp_path):
    """--layout in pixels of 10 um files gives the lattice of the same tiles on the 20 um working grid."""
    block = data.load_block(_block(tmp_path, [10, 10, 10]))
    spec = dict(X0=3.0, Y0=-2.0, PX=21.0, PY=25.0, SX=1.5, SY=-2.0, W=22.0, H=26.0, rows=2, cols=2)
    lay = tiles.layout(block, spec)
    xn, yn = np.random.default_rng(0).uniform(0, 47, (2, 500))
    a = np.array(tiles.Layout(**spec).lattice(xn, yn))
    b = np.array(lay.lattice((xn - 0.5) / 2, (yn - 0.5) / 2))     # file pixel x is working pixel (x - (f - 1) / 2) / f, f = 2
    assert np.abs(a - b).max() < 1e-9
    assert tiles.layout(block, dict(spec, rows=2.0, cols=2.0)).exists == lay.exists
    assert tiles.layout(block).to_dict() == lay.to_dict()         # without --layout, the lattice cached in work
    for wrong, message in ((dict(Z0=0.0), "and nothing else"), (dict(PX="21"), "must be numbers"),
                           (dict(X0=float("nan")), "must be numbers")):
        with pytest.raises(ValueError, match=message):
            tiles.layout(block, {**spec, **wrong})


def _mosaic(step, ij):
    """Coverage mask of the tiles ij [(i, j)], of 90 px at a 75 px pitch on a turned lattice, and their corners (x, y)."""
    U, corner = np.zeros((440, 700), bool), {}
    for i, j in ij:
        x, y = corner[i, j] = int(np.floor(30 + 75 * j + step * i)), int(np.floor(40 + 75 * i - 1.2 * step * j))
        U[y:y + 90, x:x + 90] = True
    return U, corner


@pytest.mark.parametrize("step,drop,read", [(1.7, (), True), (-2.1, (), True), (0.75, (), False), (0.9, (), False),
                                            (1.7, ((2, 0),), False)])
def test_lattice_from_the_outline(step, drop, read):
    """The outline gives the lattice of a full mosaic that steps by more than a working pixel per tile row and column.

    Here two slabs hold two tile rows each, so only their union shows it. With smaller steps, rows at one position merge into
    one run. A tile missing at the edge breaks the staircase. Neither gives a lattice.
    """
    ij = [t for t in np.ndindex(4, 5) if t not in drop]
    masks = {1: _mosaic(step, ij[:10])[0], 2: _mosaic(step, ij[10:])[0]}
    if read:
        lay, corner = tiles.fit_layout(masks), _mosaic(step, ij)[1]
        err = max(np.hypot(*np.subtract(lay.corner(i, j), c)) for (i, j), c in corner.items())
        assert lay.rows == 4 and lay.cols == 5 and err < 1.5
    else:
        with pytest.raises(ValueError, match="--layout"):         # the refusal that asks for the lattice
            tiles.fit_layout(masks)


@pytest.mark.parametrize("ij", [((0, 2), (1, 1), (2, 0)), ((0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2))])
def test_edges_that_step_by_whole_tiles_give_no_lattice(ij):
    """Tiles on a diagonal, and rows that each start one tile further in."""
    with pytest.raises(ValueError, match="--layout"):
        tiles.fit_layout({1: _mosaic(1.7, ij)[0]})


@pytest.mark.parametrize("step", [1.7, -2.1])
def test_lattice_of_mosaics_that_differ_between_slabs(tmp_path, step):
    """Without --layout, the lattice comes from the largest mosaic and holds the tiles of all slabs.

    Here they reach beyond its first and its last column.
    """
    ij = {1: [(i, j) for i in (1, 2, 3) for j in range(4)], 2: [(i, j) for i in (1, 2) for j in range(3, 8)],
          3: [(i, j) for i in range(4) for j in range(1, 6)]}
    masks, corners = zip(*(_mosaic(step, v) for v in ij.values()))
    M = {s: np.tile(m, (12, 1, 1)).astype(np.float32) for s, m in zip(ij, masks)}
    lay = tiles.layout(data.load_block(_write(tmp_path, M, [20, 20, 20], margin_mm=0.04, deep_mm=0.12, deep_a_mm=0.12)))
    assert (lay.rows, lay.cols) == (4, 8) and lay.exists == {s: [i * 8 + j for i, j in v] for s, v in ij.items()}
    assert lay.SX == tiles._outline(masks[2]).SX != tiles._outline(masks[0]).SX      # slab 1's smaller mosaic shows one too
    assert max(np.hypot(*np.subtract(lay.corner(*k), c)) for corner in corners for k, c in corner.items()) < 1.5


def _tiles(block, n=1):
    """The layout of slabs of n x n tiles."""
    w, h = block.nx / n, block.ny / n
    return tiles.Layout(X0=0.0, Y0=0.0, PX=w, PY=h, SX=0.0, SY=0.0, W=w, H=h, rows=n, cols=n,
                        exists={s: list(range(n * n)) for s in block.slabs})


def _shifted(block, *shift):
    """The placement that moves every slab by its shift (x, y, z), in working pixels and planes."""
    K, spl = len(block.slabs), solve.Spline(4, (0, 0), (block.nx, block.ny))
    return dict(slabs=list(block.slabs), shift=np.array(shift, float), tiles=np.zeros((K, 1, 3)), field=np.zeros((K, 3, spl.n)),
                spline=spl)


def _match(block):
    """The dense matches of slabs 1 and 2 of block, on the CPU."""
    return match.match_pair(block, 1, 2, *(torch.from_numpy(data.load_log(block, s)) for s in (1, 2)))


def _fit(x, y, v):
    """The plane of match._planes through the depth offsets v of matches without a shift, and how many of them it holds."""
    c, k = match._planes(x, y, np.c_[v, np.zeros((len(v), 2))], AGREE)
    return c[:, 0], k.sum()


def _at(c, x, y):
    """The plane c at (x, y)."""
    return c[0] + c[1] * x + c[2] * y


def test_plane_ignores_a_false_match_beside_the_others():
    x = np.array([160, 256, 352, 160, 256, 352, 160, 256, 640.0])
    y = np.array([256, 256, 256, 352, 352, 352, 448, 448, 448.0])
    v = np.array([20, 20.1, 19.9, 20.05, 20, 19.95, 20.1, 20, 45.0])
    c, n = _fit(x, y, v)
    assert n == 8 and np.abs(_at(c, x[:8], y[:8]) - v[:8]).max() < 0.5


def test_plane_of_a_small_group_ignores_a_false_match_far_away():
    x = np.array([256, 352, 256, 352, 256, 352, 256, 352, 304.0])
    y = np.array([352, 352, 448, 448, 352, 352, 448, 448, 1408.0])
    v = np.r_[np.full(8, 14.0), 4]
    assert np.abs(v - (14 - 0.01 * (y - 400))).max() < AGREE[0] / 2       # a tilted plane lies within the tolerance of all nine
    c, n = _fit(x, y, v)
    assert n == 8 and np.abs(_at(c, x[:8], y[:8]) - 14).max() < 0.5


def test_plane_keeps_matches_at_the_two_ends_of_a_tilted_plane():
    rng = np.random.default_rng(1)
    x = np.r_[rng.uniform(64, 256, 8), rng.uniform(1024, 1216, 8)]
    y = np.r_[rng.uniform(160, 256, 8), rng.uniform(1792, 1888, 8)]
    true = (12.0, -0.002, -0.002)
    v = _at(true, x, y) + rng.normal(0, 0.1, 16)
    assert np.abs(v[:8, None] - v[None, 8:]).min() > 2 * AGREE[0]    # no untilted plane lies within the tolerance of both ends
    c, n = _fit(x, y, v)
    assert n == 16 and np.abs(_at(c, x, y) - _at(true, x, y)).max() < 0.5


def test_plane_has_no_tilt_across_matches_on_one_line():
    x, y, v = 200 + 96.0 * np.arange(8), np.full(8, 160.0), np.full(8, 33.0)
    for xf, yf, vf in ((x, y, v), (np.r_[x, 584], np.r_[y, 1408], np.r_[v, 12.6])):
        c, n = _fit(xf, yf, vf)
        assert n == 8 and abs(_at(c, 600, 660) - 33) < 1e-4


def test_planes_hold_the_matches_of_a_turned_slab():
    """The shifts of a slab turned by a degree grow with the distance from its centre."""
    y, x = 100.0 * np.mgrid[-4:5, -4:5].reshape(2, -1)
    turn = np.radians(1)
    _, k = match._planes(x, y, np.c_[np.full(81, 20.0), turn * x, -turn * y], AGREE)
    assert k.all()


def test_planes_leave_out_matches_that_agree_in_depth_only():
    rng = np.random.default_rng(0)
    x, y = rng.uniform(0, 1000, (2, 100))
    _, k = match._planes(x, y, np.c_[np.full(100, 20.0), rng.uniform(-20, 20, (100, 2))], AGREE)
    assert k.sum() < 30


def test_matches_of_a_known_move(pair):
    """The cut surfaces lie at the water step, and the kept matches recover the move between the slabs, down to deep_a_mm."""
    block = data.load_block(pair)
    assert all((data.geometry(block, s)[0] == 6).all() for s in (1, 2))
    c = match.keep(_match(block))
    moved = [np.median(c[f"{a}A"] - c[f"{a}B"]) for a in "zyx"]
    assert len(c["zB"]) > 100 and np.allclose(moved, MOVE, atol=0.1) and c["zA"].max() < 0.7 / 0.02


def test_matches_of_a_slab_moved_far_and_tilted(pair, tmp_path):
    """The dense pass follows the in-plane shift and the plane of the coarse pass, so that every patch finds its match.

    Slab 2 lies 0.48 mm off along y, and its depth offset grows from 2 planes to 18 along x.
    """
    M = data.load(data.load_block(pair), 1)
    z, y, x = np.mgrid[0:48, 0:320, 0:320].astype(np.float32)
    M = {1: M, 2: map_coordinates(M, [z + 10 + 0.05 * (x - 160), y + 24, x], order=1, mode="nearest")}
    M[2][:6] = 0.01                                      # water above the cut
    block = data.load_block(_write(tmp_path, M, [20, 20, 20], margin_mm=0.04, deep_mm=0.6, deep_a_mm=0.9))
    c = match.keep(_match(block))
    assert len(c["zB"]) == 8 * 9 * 5                     # rows and columns of patches, and their depths
    assert max(np.abs(c["yA"] - c["yB"] - 24).max(), np.abs(c["xA"] - c["xB"]).max()) < 0.1
    assert np.abs(c["zA"] - c["zB"] - 10 - 0.05 * (c["xB"] - 160)).max() < 0.5


def test_slab_moved_farther_than_its_patches_reach_is_matched(pair, tmp_path):
    """Slab 2 lies 2.24 mm off along x, more than half its width. The cut of slab 1 is deeper where slab 2 has no tissue."""
    M = data.load(data.load_block(pair), 1)
    M[:30, :, :96] = 0.01
    M = {1: M[:, :, :208], 2: M[:, :, 112:]}
    block = data.load_block(_write(tmp_path, M, [20, 20, 20], margin_mm=0.04, deep_mm=0.6, deep_a_mm=0.9))
    c = match.keep(_match(block))
    assert len(c["zB"]) > 50 and np.abs(c["xA"] - c["xB"] - 112).max() < 0.1


def test_shift_of_slabs_is_that_of_the_tissue_they_share(tmp_path):
    """Noisy slabs moved by (30, -44) px that have 10 planes of tissue in common.

    Their tiles have not moved. The outline of the tiles, with a corner missing in both slabs and another in slab 2, cuts
    through contrasts of the tissue that are the same at all depths, and the water above the cuts has one value.
    """
    rng = np.random.default_rng(0)
    fine, wide = (gaussian_filter(rng.standard_normal(n, np.float32), sd)
                  for n, sd in (((80, 440, 440), 1.2), ((440, 440), 80)))
    T = 10 ** (0.1 * fine / fine.std() + wide / wide.std())
    M = {1: T[:60, 60:380, 60:380], 2: T[20:, 90:410, 16:336]}
    for s in M:
        M[s] = M[s] * 10 ** (0.7 * rng.standard_normal(M[s].shape, np.float32))
        M[s][:30] = 0.001
        M[s][:, 217:, 233:] = 0
    M[2][:, :80, :80] = 0
    block = data.load_block(_write(tmp_path, M, [20, 20, 20], margin_mm=0.04, deep_mm=0.8, deep_a_mm=1.1))
    y, x = match._shift(block, 1, 2, *(torch.from_numpy(data.load_log(block, s)) for s in (1, 2)))
    assert max(abs(y - 30), abs(x + 44)) <= 2            # half a pixel of SHIFT_MM


def test_small_common_area_is_matched(pair, tmp_path):
    """Slab 2 holds tissue over 3.2 x 3.2 mm."""
    block = data.load_block(pair)
    M = {s: data.load(block, s) for s in (1, 2)}
    M[2][:, 160:], M[2][:, :, 160:] = 0, 0
    block = data.load_block(_write(tmp_path, M, [20, 20, 20], margin_mm=0.04, deep_mm=0.6, deep_a_mm=0.9))
    c = match.keep(_match(block))
    assert len(c["zB"]) > 30 and np.allclose([np.median(c[f"{a}A"] - c[f"{a}B"]) for a in "zyx"], MOVE, atol=0.2)


def test_hole_of_the_tissue_has_no_matches(pair, tmp_path):
    """Specks in a hole of 3.2 x 3.2 mm, at other places in the two slabs, match nothing."""
    M = {s: data.load(data.load_block(pair), s) for s in (1, 2)}
    for s, (y, x) in {1: (-2, 2), 2: (0, 0)}.items():                               # MOVE, in whole pixels
        specks = np.random.default_rng(s).random((42, 160, 160)) < 1e-4
        M[s][6:, y + 100:y + 260, x + 100:x + 260] = np.where(specks, 1.0, 1e-7)
    block = data.load_block(_write(tmp_path, M, [20, 20, 20], margin_mm=0.04, deep_mm=0.6, deep_a_mm=0.7))
    c = match.keep(_match(block))
    assert len(c["zB"]) > 100 and max(np.abs(c[f"{a}A"] - c[f"{a}B"] - v).max() for a, v in zip("yx", MOVE[1:])) < 1


def _squares(tmp_path, moves):
    """A block of two slabs of the same tissue, moved by its own row (z, x) of moves in each of 4 x 4 squares of slab 2."""
    T = gaussian_filter(np.random.default_rng(4).standard_normal((90, 512, 542), np.float32), 1.2)
    T = 10 ** (0.3 * T / T.std())
    M = {1: T[:60, :, :512].copy(), 2: np.empty((60, 512, 512), np.float32)}
    for (i, j), (dz, dx) in zip(128 * np.array(list(np.ndindex(4, 4))), moves):
        M[2][:, i:i + 128, j:j + 128] = T[dz:dz + 60, i:i + 128, j + dx:j + dx + 128]
    for v in M.values():
        v[:6] = 0.01                                     # water above the cut
    return data.load_block(_write(tmp_path, M, [20, 20, 20], margin_mm=0.04, deep_mm=0.6, deep_a_mm=1.1))


def test_pair_whose_matches_disagree_joins_no_slabs(tmp_path):
    """The 16 squares have 16 different offsets in depth, so that no fit holds half."""
    moves = np.c_[2 * np.random.default_rng(4).permutation(16), np.zeros(16, int)]
    with pytest.raises(match.NoOverlap, match=r"\d+ of \d+ kept coarse matches agree, at \d+ places: too few"):
        _match(_squares(tmp_path, moves))


def test_slab_stitched_from_shifted_tiles_is_matched(tmp_path):
    """The squares are tiles that lie up to 0.1 mm off along x. Their matches show it."""
    moves = np.c_[np.full(16, 12), np.random.default_rng(0).integers(5, 16, 16)]
    c = match.keep(_match(_squares(tmp_path, moves)))
    tile = 4 * (c["yB"] // 128) + c["xB"] // 128
    dz, dx = moves[tile.astype(int)].T
    assert len(c["zB"]) > 500 and np.median(np.abs(np.c_[c["zA"] - c["zB"] - dz, c["xA"] - c["xB"] - dx])) < 0.1


def test_slabs_with_only_an_edge_in_common_are_not_joined(tmp_path):
    """Unrelated slabs but for a strip of 6.4 x 1 mm, like an edge of the tissue that goes on from one to the next."""
    T = {s: gaussian_filter(np.random.default_rng(s).standard_normal((60, 320, 320), np.float32), 1.2) for s in (1, 2)}
    T = {s: 10 ** (0.3 * v / v.std()) for s, v in T.items()}
    M = {s: T[s][:48].copy() for s in T}
    M[2][:, :, :48] = T[1][12:, :, :48]
    for v in M.values():
        v[:6] = 0.01                                     # water above the cut
    block = data.load_block(_write(tmp_path, M, [20, 20, 20], margin_mm=0.04, deep_mm=0.6, deep_a_mm=0.9))
    with pytest.raises(match.NoOverlap, match="18 of 18 kept coarse matches agree, at 9 places: too few"):
        _match(block)


def test_slabs_up_to_neighbours_apart_are_matched(tmp_path):
    """With neighbours 2, slabs 1 and 3 are matched too. A pair with too few dense matches is skipped."""
    M = {s: np.ones((40, 48, 40), np.float32) for s in (1, 2, 3)}
    block = data.load_block(_write(tmp_path, M, [20, 20, 20], margin_mm=0.04, deep_mm=0.4, deep_a_mm=0.5))
    os.makedirs(tmp_path / "work" / "corr")
    o = np.zeros(match.MIN_PLACES)
    for s, t, last in ((1, 2, 1), (1, 3, 1), (2, 3, -1)):                    # cached dense matches, with or without the last
        np.savez(tmp_path / "work" / "corr" / f"pair_{s:03d}_{t:03d}.npz", zB=o, yB=o, xB=o, zA=o + 10, yA=o, xA=o,
                 peak=match.PEAK + np.r_[o[1:] + 1, last], s=s, t=t)
    m, skipped = correspondences(replace(block, neighbours=2), "cpu")
    assert [(int(c["s"]), int(c["t"])) for c in m] == [(1, 2), (1, 3)]
    assert skipped == [dict(slabs=[2, 3], reason="11 of 12 dense matches kept, fewer than 12")]
    assert not bridges(block, m)                         # slabs 2 and 3 are joined through slab 1


@pytest.mark.parametrize("above", [2, 3])
def test_newer_cut_above_the_older_one_joins_no_slabs(pair, tmp_path, above):
    """Matches that put the newer cut surface more than two planes above the older one are not used, as with slabs numbered
    from the bottom up."""
    M = data.load(data.load_block(pair), 1)
    M = {1: M[above:].copy(), 2: M[:-above]}             # slab 2 starts this many planes above slab 1
    M[1][6 - above:6] = 0.01                             # and its cut surface lies in the same plane of its window
    block = data.load_block(_write(tmp_path, M, [20, 20, 20], margin_mm=0.04, deep_mm=0.6, deep_a_mm=0.84))
    with pytest.raises(ValueError, match="cut of slab 2 0.060 mm above that of slab 1") if above > 2 else nullcontext():
        correspondences(block, "cpu")


def test_thin_cut_of_a_slab_with_thick_planes_is_matched(pair, tmp_path):
    """Planes of 40 um show the cut surface about 0.02 mm too shallow, here above the cut of a slab of 20 um planes."""
    M = data.load(data.load_block(pair), 1)
    path = _write(tmp_path, {1: M, 2: (M[::2] + M[1::2]) / 2}, {1: [20, 20, 20], 2: [20, 20, 40]}, margin_mm=0.04, deep_mm=0.6,
                  deep_a_mm=0.9)
    (c,), skipped = correspondences(data.load_block(path), "cpu")
    assert not skipped and abs(c["cut_mm"] + 0.02) < 0.004 and abs(c["step_mm"]) < 0.004


def test_pair_without_room_for_a_patch_joins_no_slabs(pair, tmp_path):
    """deep_mm lies less than 0.12 mm under the cut of slab 2."""
    path = tmp_path / "block.json"
    path.write_text(json.dumps(dict(json.loads(pair.read_text()), work=str(tmp_path / "work"), deep_mm=0.22)))
    with pytest.raises(ValueError, match=r"no two slabs match \(slabs 1 and 2: with slab 2 moved by 0.1 mm, no coarse patch"):
        correspondences(data.load_block(path), "cpu")


def test_slabs_without_matches_lie_at_the_median_step(tmp_path):
    """Consecutive slabs that no match joins, even through others, lie by the median step, whichever tiles have moved."""
    M = {s: np.ones((64, 48, 45), np.float32) for s in (1, 2, 3, 5, 6, 7)}
    block = data.load_block(_write(tmp_path, M, [20, 20, 20], margin_mm=0.04, deep_mm=0.6, deep_a_mm=0.8))
    lay = _tiles(block, 3)

    def matches(s, t, step, tile=0):
        """Matches of slab t with slab s, which lies step planes over it, the centre tile of t stitched tile pixels off."""
        rng, n = np.random.default_rng(s), 2000
        x, y, z = rng.uniform(0, 45, n), rng.uniform(0, 48, n), rng.uniform(4, 20, n)
        return dict(s=s, t=t, step_mm=0.02 * step, xA=x + 0.5 + tile * (lay.cell(x, y, t) == 4), yA=y, zA=z + step, xB=x, yB=y,
                    zB=z)

    m = [matches(1, 2, 12.0), matches(2, 3, 16.0, tile=8), matches(5, 7, 20.0)]      # 12, 16 and 10 planes per slab
    extra = bridges(block, m)
    assert [(int(c["s"]), int(c["t"]), round(c["zA"][0])) for c in extra] == [(3, 5, 24), (5, 6, 12), (6, 7, 12)]
    sol = solve.solve(block, m + extra, lay)
    assert np.allclose(sol["tiles"][2, 4], [8, 0, 0], atol=0.1)
    # slab 6 lies midway between slabs 5 and 7, which match each other
    assert np.allclose(np.diff(sol["shift"], axis=0),
                       [[0.5, 0, 12], [0.5, 0, 16], [0, 0, 24], [0.25, 0, 10], [0.25, 0, 10]], atol=0.05)
    assert np.allclose([_placed_step(block, sol, lay, c) for c in extra], [0.48, 0.20, 0.20], atol=0.002)


@pytest.mark.parametrize("wrong,scale", [(1, r"0\.(49|50|51)"), (2, r"(1\.99|2\.00|2\.01)")])
def test_wrong_depth_voxel_is_refused(pair, tmp_path, wrong, scale):
    """Planes of one slab that lie twice as far apart as its res_um says show in the depth of the matches."""
    block = data.load_block(pair)
    M = {s: data.load(block, s) for s in (1, 2)}
    M[wrong] = M[wrong][::2]
    block = data.load_block(_write(tmp_path, M, [20, 20, 20], margin_mm=0.04, deep_mm=0.4, deep_a_mm=0.9))
    with pytest.raises(ValueError, match=f"1 mm of depth in slab 2 is {scale} mm in slab 1: res_um is wrong in one of them"):
        correspondences(block, "cpu")


def _noisy_pair(tmp_path, cut, smooth, seed, margin_mm, deep_mm, noise=0.1):
    """Two noisy slabs under water, of tissue smooth in depth. cut: the planes between their cut surfaces.

    noise: standard deviation of the noise in log10 mu_s, against 0.3 of the tissue.
    """
    T = gaussian_filter(np.random.default_rng(seed).standard_normal((48 + cut, 320, 320), np.float32), (smooth, 1.2, 1.2))
    T = 10 ** (0.3 * T / T.std())
    M = {1: T[:48].copy(), 2: T[cut:].copy()}
    for s, v in M.items():
        v *= 10 ** (noise * np.random.default_rng(s).standard_normal(v.shape, np.float32))
        v[:6] = 0.01                                     # water above the cut
    return data.load_block(_write(tmp_path, M, [20, 20, 20], margin_mm=margin_mm, deep_mm=deep_mm, deep_a_mm=0.9))


def test_noise_twice_as_strong_as_the_tissue_hides_no_match(tmp_path):
    c = match.keep(_match(_noisy_pair(tmp_path, 12, 1.2, 0, 0.04, 0.6, noise=0.6)))
    assert len(c["zB"]) == 9 * 9 * 5                     # rows and columns of patches, and their depths
    assert np.allclose([np.median(c[f"{a}A"] - c[f"{a}B"]) for a in "zyx"], [12, 0, 0], atol=0.05)


@pytest.mark.parametrize("cut,margin,deep,plane", [(29, 0.04, 0.7, 11), (0, 0.08, 0.32, 15)])
def test_patches_with_a_place_at_an_end_of_the_search_are_not_matched(tmp_path, cut, margin, deep, plane):
    """They could only find a plane beside their place, and would shift the slab.

    A cut of 0.58 mm puts the place of the second-shallowest patches on the last plane searched. Without a cut, that of the
    shallowest lies on the first.
    """
    c = match.keep(_match(_noisy_pair(tmp_path, cut, 6, 4, margin, deep)))
    assert set(c["zB"]) == {plane} and len(c["zB"]) > 70 and abs(np.median(c["zA"] - c["zB"]) - cut) < 0.5


@pytest.mark.parametrize("cut,smooth,seed", [(23, 18, 12), (29, 15, 5)])
def test_right_depth_voxels_are_not_refused(tmp_path, cut, smooth, seed):
    """Noisy slabs of tissue smooth in depth are matched, although the depths of their matches scatter.

    After a cut of 0.46 mm the median depth ratio is off by more than the tolerance, but fewer than three quarters of the
    ratios lie beyond it on one side. After a cut of 0.58 mm more of them do, as deep_a_mm cuts the search short.
    """
    c = _match(_noisy_pair(tmp_path, cut, smooth, seed, 0.04, 0.7))
    assert abs(np.median(match._depth_ratios(c, c["peak"] > match.PEAK)) - 1) > match.SCALE_TOL
    c = match.keep(c)
    assert len(c["zB"]) > 80 and abs(np.median(c["zA"] - c["zB"]) - cut) < 1


def test_placement_from_matches_of_a_known_placement(tmp_path):
    """Matches made by slab translations alone give those translations, up to their mean, which solve sets to zero.

    Matches moved 10 px and 10 planes off, one in 20, pull neither the shifts nor the fit of the others. With its
    penalties near zero, solve also fits exactly the matches made by a moved tile and a field.
    """
    block = data.load_block(_block(tmp_path, [20, 20, 20]))
    lay = _tiles(block, 2)
    lay.exists[2] = [0, 1, 3]                            # slab 2 lacks a tile
    rng = np.random.default_rng(0)
    xB, yB, zB = rng.uniform(0, block.nx, 300), rng.uniform(0, block.ny, 300), rng.uniform(4, 20, 300)
    a = np.array([[0.4, -0.3, 0.2], [-0.6, 0.5, 1.1]])                              # working pixels and planes
    spl = solve.Spline(int(round(solve.FIELD_MM / block.vox)), (0, 0), (block.nx, block.ny))   # as fine as in solve
    e, f = np.zeros((2, 4, 3)), np.zeros((2, 3, spl.n))

    def matches():
        u, v, w = solve.displacement(dict(slabs=[1, 2], shift=a, tiles=e, field=f, spline=spl), lay, 2, xB, yB)
        return dict(xB=xB, yB=yB, zB=zB, xA=xB + u - a[0, 0], yA=yB + v - a[0, 1], zA=zB + w - a[0, 2], s=1, t=2)

    def fit(c, **penalties):
        """Error of the solved shifts, and the residuals of the matches c."""
        sol = solve.solve(block, [c], lay, **penalties)
        return np.abs(sol["shift"] - (a - a.mean(0))).max(), np.abs(np.stack(solve.residuals(sol, lay, c)))

    c = matches()
    shift, res = fit(c)
    assert shift < 0.01 and res.max() < 0.01
    off, ok = 10.0 * (np.arange(300) % 20 == 0), np.arange(300) % 20 > 0
    shift, res = fit(dict(c, xA=c["xA"] + off, yA=c["yA"] + off, zA=c["zA"] + off))
    assert shift < 0.05 and res[:, ok].max() < 0.1
    e[1, 1], f[1] = [0.8, -0.5, 0.3], rng.uniform(-0.5, 0.5, f[1].shape)            # tile 1 of slab 2 moved, a field in slab 2
    _, res = fit(matches(), lam_tile=1e-8, lam_fuse=1e-8, lam_field=1e-6)
    assert res.max() < 0.01


def test_placement_of_many_slabs_converges(tmp_path, monkeypatch):
    """The solve of 400 slabs meets its stopping rule in a few rounds."""
    block = data.load_block(_block(tmp_path, [20, 20, 20]))
    block = replace(block, slabs=tuple(range(400)), ny=256, nx=256)
    rng, n, m = np.random.default_rng(0), 60, []
    for s, step in enumerate(rng.uniform(5, 25, 399)):
        x, y, z = rng.uniform(0, 256, n), rng.uniform(0, 256, n), rng.uniform(4, 20, n)
        dx, dy, dz = rng.normal(0, 0.1, (3, n))
        m.append(dict(s=s, t=s + 1, xA=x + dx, yA=y + dy, zA=z + step + dz, xB=x, yB=y, zB=z))
    solves = []
    monkeypatch.setattr(solve, "splu", lambda *a, **k: solves.append(1) or splu(*a, **k))
    sol = solve.solve(block, m, _tiles(block))
    assert len(solves) <= 2 * 10                          # one in-plane and one in depth per round
    assert np.allclose(sol["shift"].mean(0), 0, atol=1e-6) and np.allclose(sol["field"].mean(0), 0, atol=1e-6)


def test_area_without_matches_goes_on_from_the_area_around_it(tmp_path):
    """Two slabs that match on one side only also fit on the other, in a stack whose bend grows from slab to slab."""
    block = data.load_block(_block(tmp_path, [20, 20, 20]))
    block = replace(block, slabs=tuple(range(20)), ny=640, nx=640)
    rng, m = np.random.default_rng(0), []
    for s in range(19):
        x, y, z = rng.uniform(0, 640, 600), rng.uniform(0, 640, 600), rng.uniform(4, 20, 600)
        bend = 0.2 * np.sin(np.pi * x / 640) + 0.2 * np.sin(np.pi * y / 640)
        m.append(dict(s=s, t=s + 1, xA=x + bend, yA=y, zA=z + 16 + bend, xB=x, yB=y, zB=z))
    free = m[9]["xB"] > 320
    fit = m[:9] + [{k: v if k in "st" else v[~free] for k, v in m[9].items()}] + m[10:]
    lay = _tiles(block)
    res = np.abs(np.stack(solve.residuals(solve.solve(block, fit, lay), lay, m[9])))
    assert res[:, ~free].max() < 0.1 and res[:, free].max() < 0.3


def test_errors_of_the_matches_do_not_add_up_over_the_slabs(tmp_path):
    """A false bend of 0.1 px or planes in the matches of each of 99 cuts bends no slab by more than 1."""
    block = data.load_block(_block(tmp_path, [20, 20, 20]))
    block = replace(block, slabs=tuple(range(100)), ny=640, nx=640)
    rng, m = np.random.default_rng(0), []
    for s in range(99):
        x, y, z = rng.uniform(0, 640, 200), rng.uniform(0, 640, 200), rng.uniform(4, 20, 200)
        off = 0.1 * np.sin(np.pi * x / 640)
        m.append(dict(s=s, t=s + 1, xA=x + off, yA=y + off, zA=z + 16 + off, xB=x, yB=y, zB=z))
    lay = _tiles(block)
    sol = solve.solve(block, m, lay)
    y, x = np.mgrid[0:640:40, 0:640:40]
    d = np.array([solve.displacement(sol, lay, s, x, y) for s in block.slabs])
    assert np.ptp(d, (2, 3)).max() < 1 and max(np.abs(solve.residuals(sol, lay, c)).max() for c in m) < 0.11


def test_slabs_of_another_mosaic_leave_the_others_in_shape(tmp_path):
    """Bent slabs moved in-plane by up to 100 px keep their shape although the later ones are half as wide."""
    block = data.load_block(_block(tmp_path, [20, 20, 20]))
    block = replace(block, slabs=tuple(range(40)), ny=1280, nx=1280)
    rng, m = np.random.default_rng(0), []
    a, size = rng.uniform(-100, 100, (40, 2)), rng.normal(0, 2, (40, 2))            # pixels, planes

    def bend(s, x, y):
        return size[s] @ [np.cos(np.pi * x / 640), np.cos(np.pi * y / 640)]

    for s in range(39):
        x, y, z = rng.uniform(100, 1180 if s < 19 else 640, 300), rng.uniform(100, 1180, 300), rng.uniform(4, 20, 300)
        n = rng.normal(0, 0.1, (3, 300))
        m.append(dict(s=s, t=s + 1, xA=x - a[s, 0] + n[0], yA=y - a[s, 1] + n[1], zA=z + 16 - bend(s, x, y) + n[2],
                      xB=x - a[s + 1, 0], yB=y - a[s + 1, 1], zB=z - bend(s + 1, x, y)))
    lay = _tiles(block)
    sol = solve.solve(block, m, lay)
    res = np.abs(np.concatenate([solve.residuals(sol, lay, c) for c in m], 1))
    assert np.percentile(res, 95, axis=1).max() < 0.3
    for s in range(40):
        y, x = (v.ravel() for v in np.mgrid[100:1180:32, 100:1180 if s < 20 else 640:32])
        u, v, w = solve.displacement(sol, lay, s, x - a[s, 0], y - a[s, 1])
        w -= bend(s, x, y)
        assert max(np.ptp(u), np.ptp(v)) < 1 and np.abs(w - np.median(w)).max() < 5


def test_moved_tiles_meet_in_their_overlap_and_leave_a_gap(tmp_path):
    """Two tiles that overlap by 6 working pixels meet in the middle, and two that lie 8 apart are continued by one each.

    This holds along the slab's outer edge too, which is no seam. The slab files have two pixels per working pixel.
    """
    block = data.load_block(_block(tmp_path, [10, 10, 10], shape=(64, 120, 120)))
    lay, e = _tiles(block, 3), np.zeros((2, 9, 3))
    lay.X0 = -0.5                                        # tile columns of working pixels 0 to 19, 20 to 39 and 40 to 59
    e[:, 0::3, 0], e[:, 2::3, 0] = 6, 8                  # the first and the last column moved in x
    sol = dict(_shifted(block, (0, 0, 0), (0, 0, 0)), tiles=e)
    g = compose.grid(block, sol, lay)
    cell = compose.inverse_map(block, sol, lay, 1, g, "cpu")[2][2 * (g.pad + 1), 2 * (g.pad + 6):2 * (g.pad + 68)]
    assert cell.tolist() == 34 * [0] + 36 * [1] + 12 * [-1] + 42 * [2]


def test_volume_holds_a_slab_moved_past_the_padding(tmp_path):
    """The volume has 0.64 mm of padding in-plane, or as much as the slab that moves furthest needs."""
    block = data.load_block(_block(tmp_path, [20, 20, 20]))
    lay = _tiles(block)
    still = compose.grid(block, _shifted(block, (0, 0, 0), (3, -2, 5)), lay)
    sol = _shifted(block, (0, 0, 0), (75.0, -2.0, 5.0))
    g = compose.grid(block, sol, lay)
    assert still.pad == 32 and 75 < g.pad < 80 and g.shape[1:] == (block.ny + 2 * g.pad, block.nx + 2 * g.pad)
    _, src = compose.compose(block, sol, lay, g, tmp_path / "v.npy", tmp_path / "s.npy", "cpu")
    ix = np.nonzero(np.isin(src, (2, 2 + compose.BELOW)))[2]
    assert (ix.min(), ix.max()) == (g.pad + 75, g.pad + 75 + block.nx - 1)


def test_volume_takes_the_slab_point_the_placement_puts_there(tmp_path):
    """compose takes for every output pixel the slab point and tile that the solve's forward map puts there."""
    block = data.load_block(_block(tmp_path, [20, 20, 20], shape=(64, 70, 40)))
    lay = _tiles(block, 2)
    lay.exists[1] = [0, 1, 3]                            # slab 1 lacks a tile, and the nearest one takes its place
    spl = solve.Spline(64, (-5, -5), (block.nx + 5, block.ny + 5))
    sol = dict(slabs=[1], shift=np.array([[0.3, -0.6, 0.25]]), tiles=APART[None], spline=spl,
               field=np.random.default_rng(0).uniform(-1, 1, (1, 3, spl.n)))
    g = compose.grid(block, sol, lay)
    y, x, cell, zo = (v.numpy() for v in compose.inverse_map(block, sol, lay, 1, g, "cpu"))
    Y, X = np.mgrid[0:g.shape[1], 0:g.shape[2]] - g.pad
    k = lay.cell(x, y, 1) == cell                        # not the slits at the seams, where a tile is continued
    u, v, w = solve.displacement(sol, lay, 1, x[k], y[k])
    inside = np.s_[g.pad + 3:-g.pad - 3, g.pad + 3:-g.pad - 3]
    assert np.isin(cell[inside], lay.exists[1]).all() and 0 < (~k[inside]).sum() < 0.05 * k[inside].size
    assert max(np.abs(d).max() for d in (x[k] + u - X[k], y[k] + v - Y[k], w - zo[k])) < 1e-5


def test_volume_takes_the_newest_slab_within_its_depth_limits(tmp_path):
    """A slab fills the volume from margin_mm under its cut to deep_a_mm or its last plane but two, over any older slab.

    The source map gives its number, plus 1000 below deep_mm, and -1 where no slab lies.
    """
    M = {1: np.ones((40, 48, 40), np.float32), 2: np.ones((20, 48, 40), np.float32)}
    for v in M.values():
        v[:4] = 0.01                                     # water above the cut
    block = data.load_block(_write(tmp_path, M, [20, 20, 20], margin_mm=0.04, deep_mm=0.3, deep_a_mm=0.5))
    sol, lay = _shifted(block, (0, 0, 0), (0, 0, 5)), _tiles(block)                   # slab 2 is cut 5 planes deeper
    g = compose.grid(block, sol, lay)
    _, src = compose.compose(block, sol, lay, g, tmp_path / "v.npy", tmp_path / "s.npy", "cpu")
    line = src[5 - g.z0:27 - g.z0, g.pad + 24, g.pad + 20]                            # working planes 5 to 26
    assert line.tolist() == [-1] + 5 * [1] + 10 * [2] + 2 * [1002] + 3 * [1001] + [-1]


def _compose(block, folder, tiles2, field):
    """compose on the CPU of two slabs moved apart, over 1 tile or 2 x 2 tiles that move apart at the seams."""
    lay, e = (_tiles(block, 2), APART) if tiles2 else (_tiles(block), np.zeros((1, 3)))
    sol = dict(_shifted(block, (0.3, -0.6, 0.25), (-0.3, 0.6, -0.25)), tiles=np.stack([e, e]))
    if field:                                            # a smooth field of up to 1 working pixel or plane, 4 px spacing
        sol.update(field=np.random.default_rng(0).uniform(-1, 1, sol["field"].shape))
    g = compose.grid(block, sol, lay)
    vol, src = compose.compose(block, sol, lay, g, folder / "v.npy", folder / "s.npy", "cpu")
    return lay, sol, g, np.asarray(vol), np.asarray(src)


# at 5 um, 13 empty columns end slab 2's data on a working-pixel edge, past which compose fills in the cut surface
@pytest.mark.parametrize("um,factor,empty", [([5, 5, 5], (4, 4, 4), 13), ([10, 10, 5], (4, 2, 2), 12)])
def test_volume_samples_the_files_at_the_placed_points(tmp_path, um, factor, empty):
    """compose writes the trilinear samples of the slabs, from files whose sizes are not multiples of the factors.

    Nothing is written within the margin under a cut surface, nor from slab 2 where its file holds no data. Voxels that no
    slab covers are 0.
    """
    block = data.load_block(_block(tmp_path, um, shape=(90, 59, 49), empty_cols=empty))
    _, sol, g, vol, src = _compose(block, tmp_path, False, False)
    assert block.factor == factor and vol.shape[1:] == (59 + 2 * g.pad * factor[1], 49 + 2 * g.pad * factor[2])
    assert not vol[src < 0].any()
    for s, shift in zip((1, 2), sol["shift"]):
        i = np.nonzero(np.isin(src, (s, s + compose.BELOW)))                              # every voxel slab s wrote
        # output voxel i on a grid f times finer than the working grid is centred at working (i + 0.5) / f - 0.5
        z, y, x = ((v + 0.5) / f - 0.5 for v, f in zip(i, factor))
        w = [g.z0 + z - shift[2], y - g.pad - shift[1], x - g.pad - shift[0]]             # unplaced, working voxels
        c = [(v + 0.5) * f - 0.5 for v, f in zip(w, factor)]                              # the points in the file's voxels
        assert len(z) > 5000 and np.abs(vol[i] - map_coordinates(data.load(block, s), c, order=1)).max() < 1e-5
        surf, valid = data.geometry(block, s)
        iy, ix = distance_transform_edt(~valid, return_distances=False, return_indices=True)
        cut = map_coordinates(surf[iy, ix].astype(float), w[1:], order=1, mode="nearest")
        assert (w[0] - cut).min() >= block.margin - 1e-4
    assert c[2].max() <= 49 - empty - 1 + 0.01  # slab 2's last column with data, and compose's 1 % coverage tolerance


def _slab_affine(um):
    """The affine docs/TILESTACK.md gives a slab file of voxel um (x, y, depth) written as a NIfTI."""
    vx, vy, vz = np.array(um) / 1000
    return np.diag([vx, vy, -vz, 1.0])


@pytest.mark.parametrize("um,name", [([20, 20, 20], "registered_20um"), ([10, 10, 10], "registered_10um"),
                                     ([5, 5, 5], "registered_5um"), ([10, 10, 5], "registered_10x10x5um")])
def test_volume_voxel_and_slab_voxel_share_the_world(tmp_path, um, name):
    """With no placement, output voxel (j, l, i) and slab voxel (j - pad fx, l - pad fy, i + z0 fz) share a world point.

    The volume is named by its voxel.
    """
    block = data.load_block(_block(tmp_path, um))
    aff, slab, (fz, fy, fx) = export._affine(block, compose.Grid(32, -7, ())), _slab_affine(um), block.factor
    assert export.name(block) == name and np.linalg.det(aff[:3, :3]) < 0 and aff[2, 2] < 0
    for j, l, i in ((0, 0, 0), (70, 33, 9), (5, 140, 31)):
        assert np.allclose(aff @ [j, l, i, 1], slab @ [j - 32 * fx, l - 32 * fy, i - 7 * fz, 1])


@pytest.mark.parametrize("um,tiles2,field", [([20, 20, 20], False, False), ([5, 5, 5], False, False),
                                             ([20, 20, 20], True, False), ([5, 5, 5], True, False),
                                             ([20, 20, 20], True, True), ([10, 10, 5], True, True),
                                             ({1: [20, 20, 40], 2: [20, 20, 15]}, True, True)])
def test_warps_resample_the_slabs_as_composed(tmp_path, um, tiles2, field):
    """SimpleITK resamples a slab in the world of _slab_affine through its warp as compose placed it.

    Between moved tiles the warp holds the placement of the nearest tile, never a zero displacement.
    """
    sitk = pytest.importorskip("SimpleITK")
    if isinstance(um, dict):                             # two windows
        M = {s: np.random.default_rng(s).random((40 * s, 59, 49)).astype(np.float32) for s in um}
        block = data.load_block(_write(tmp_path, M, um, margin_mm=0.04, deep_mm=0.6, deep_a_mm=0.8))
    else:
        block = data.load_block(_block(tmp_path, um, shape=(90, 59, 49)))
    lay, sol, g, vol, src = _compose(block, tmp_path, tiles2, field)
    export.save_volume(block, g, vol, src, str(tmp_path / "reg.nii"))
    export.save_warps(block, sol, lay, g, str(tmp_path), "cpu")
    ref = sitk.ReadImage(str(tmp_path / "reg.nii"))
    for s in (1, 2):
        aff = _slab_affine(um[s] if isinstance(um, dict) else um)
        nib.save(nib.Nifti1Image(np.transpose(data.load(block, s), (2, 1, 0)), aff), tmp_path / f"slab{s}.nii")
        warp = str(tmp_path / "warps" / f"slab_{s:03d}.nii.gz")
        t = sitk.DisplacementFieldTransform(sitk.ReadImage(warp, sitk.sitkVectorFloat64))
        moved = sitk.Resample(sitk.ReadImage(str(tmp_path / f"slab{s}.nii")), ref, t, sitk.sitkLinear, 0.0)
        m = np.isin(src, (s, s + compose.BELOW))
        assert m.sum() > 5000 and np.abs(sitk.GetArrayFromImage(moved)[m] - vol[m]).max() < 1e-5
        if tiles2 and not field:                         # every in-plane displacement is at least 0.2 working voxels
            d = nib.load(warp).get_fdata()
            assert np.hypot(d[..., 0], d[..., 1]).min() > 0.2 * block.vox


def test_run_on_the_cpu(pair, tmp_path):
    """python -m tilestack registers the pair on the CPU and writes the volume, the source map, the warps and run.json."""
    path = tmp_path / "block.json"
    path.write_text(json.dumps(dict(json.loads(pair.read_text()), work=str(tmp_path / "work"))))
    out = tmp_path / "out"
    (out / "warps").mkdir(parents=True)
    (out / "warps" / "slab_009.nii.gz").touch()          # of an earlier run with other slabs
    lattice = tmp_path / "lattice.json"                  # one tile over the whole slab, in pixels of the slab files
    lattice.write_text(json.dumps(dict(X0=0.0, Y0=0.0, PX=320.0, PY=320.0, SX=0.0, SY=0.0, W=320.0, H=320.0, rows=1, cols=1)))
    assert main([str(path), str(out), "--layout", str(lattice), "--device", "cpu"]) == 0
    rec = json.loads((out / "run.json").read_text())
    r, = rec["pairs"]
    assert r["slabs"] == [1, 2] and r["inplane_um_median"] < 2 and r["depth_um_median"] < 2 and abs(r["cut_mm"] - 0.206) < 0.01
    assert not rec["skipped"] and not rec["unmatched"]
    assert sorted(p.name for p in out.iterdir()) == ["registered_20um.nii.gz", "registered_20um_source.nii.gz", "run.json",
                                                     "warps"]
    assert sorted(p.name for p in (out / "warps").iterdir()) == ["slab_001.nii.gz", "slab_002.nii.gz"]


# slab: depth of its cut in the tissue and first plane under the cut in its window, in 20 um planes; its depth voxel in um
# and its number of planes
UNEVEN = {1: (0, 6, 20, 48), 2: (6, 22, 40, 32), 3: (30, 7, 10, 90), 5: (78, 9, 20, 46), 6: (88, 6, 20, 40), 7: (96, 8, 40, 20)}


def test_slabs_of_uneven_thickness_and_windows(tmp_path, capsys):
    """Slabs cut 0.12, 0.48, 0.96, 0.20 and 0.16 mm apart, in windows that differ in depth voxel, planes and start.

    The window of slab 2 starts so high above its cut that the tissue it shares with slab 1 lies deeper in it. Slab 5 shares
    no tissue with slab 3 and lies by the median step.
    """
    T = gaussian_filter(np.random.default_rng(5).standard_normal((148, 334, 334), np.float32), 1.2)
    T = 10 ** (0.3 * T / T.std())
    M, um, top = {}, {s: [20, 20, v[2]] for s, v in UNEVEN.items()}, {}
    for s, (cut, first, vz, planes) in UNEVEN.items():
        top[s] = cut - first + 16                        # plane of T at plane 0 of the window
        depth = (np.arange(planes) + 0.5) * vz / 20
        z = top[s] + depth - 0.5
        i, f = np.floor(z).astype(int), (z % 1)[:, None, None].astype(np.float32)
        P = T[:, 2 * s:2 * s + 320, 14 - 2 * s:334 - 2 * s]     # moved by 2 px per slab number in x and y
        M[s] = (1 - f) * P[i] + f * P[i + 1]
        M[s][depth < first] = 0.01                       # water above the cut
    path = _write(tmp_path, M, um, margin_mm=0.04, deep_mm=0.7, deep_a_mm=1.2)
    lattice = tmp_path / "lattice.json"
    lattice.write_text(json.dumps(dict(X0=0.0, Y0=0.0, PX=320.0, PY=320.0, SX=0.0, SY=0.0, W=320.0, H=320.0, rows=1, cols=1)))
    out = tmp_path / "out"
    assert main([str(path), str(out), "--layout", str(lattice), "--device", "cpu"]) == 0
    err = capsys.readouterr().err
    rec = json.loads((out / "run.json").read_text())
    step, cut = ({tuple(r["slabs"]): r[k] for r in rec["pairs"]} for k in ("step_mm", "cut_mm"))
    assert set(cut) == {(1, 2), (2, 3), (5, 6), (6, 7)}
    assert [r["slabs"] for r in rec["skipped"]] == [r["slabs"] for r in rec["unmatched"]] == [[3, 5]]
    assert "coarse" in rec["skipped"][0]["reason"]
    assert err.startswith("tilestack: warning: no match joins slabs 3 and 5.") and err.count("\n") == 1
    assert all(abs(cut[s, t] - 0.02 * (UNEVEN[t][0] - UNEVEN[s][0])) < 0.03 for s, t in cut)     # surfaces to a working plane
    assert all(abs(step[s, t] - 0.02 * (top[t] - top[s])) < 0.004 for s, t in step)
    assert abs(rec["unmatched"][0]["step_mm"] - 2 * np.median(list(step.values()))) < 1e-3
    at, lies = {}, {}        # where the warps put the corner of T, and the depth of the window's top, in the volume's world, mm
    for s in UNEVEN:
        w = nib.load(out / "warps" / f"slab_{s:03d}.nii.gz")
        i, j = w.shape[0] // 2, w.shape[1] // 2
        dx, dy, dz = w.dataobj[i, j, 0, 0]               # LPS: a slab point lies in the volume at +dx, +dy, -dz in RAS
        at[s] = np.array([dx + 0.04 * s, dy - 0.04 * s, -dz + 0.02 * top[s] + um[s][2] / 2000])
        lies[s] = dz - um[s][2] / 2000
    line = np.asarray(nib.load(out / "registered_20x20x10um_source.nii.gz").dataobj)[192, 192]
    assert list(dict.fromkeys(line.tolist())) == [-1, 1, 2, 1002, 3, 5, 6, 7, 1007]              # down the centre column
    assert max(np.abs(at[s] - at[t]).max() for s, t in cut) < 0.004, at
    assert all(abs(lies[t] - lies[s] - r["step_mm"]) < 0.004 for r in rec["pairs"] + rec["unmatched"] for s, t in [r["slabs"]])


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
