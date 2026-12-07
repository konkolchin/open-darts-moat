"""
Test the cell frames and the well indices of wells along arbitrary trajectories.

The tests check the frames, sizes and moments of ``WellCellSource.frames`` and the connection factors (CF) and thermal
well indices (WID) against numpy formulas, closed forms, legacy well indices and TPFA transmissibilities.
"""

import warnings

import numpy as np
import pytest

from darts.discretizer import WellCellSource as W
from darts.wells import (
    Completion,
    SegmentRules,
    Trajectory,
    WIOptions,
    add_trajectory_well,
    mesh_view,
    radial_resistance,
)
from darts.wells.mesh_view import _moment_frames
from darts.wells.segments import FLOW, FRACTURE, SHUT
from darts.wells.well_index import (
    DARCY,
    projection_cf,
    projection_lengths,
    radial_cf,
    radial_wid,
    thermal_wid,
)

from .conftest import *

CORNERS = ((0, 0), (0, 30), (20, 30), (20, 0))  # (y, x) of the 30 x 20 x 10 box
BOX = np.array([(x, y, z) for z in (0.0, 10.0) for y, x in CORNERS])
Q = np.array([[2.0, 2.0, -1.0], [-1.0, 2.0, 2.0], [2.0, -1.0, 2.0]]) / 3  # a rotation


def cell_dims(c):
    """
    Return the sizes of OPM's ``getCellDims``, the symmetric frame of ResInsight and OPM, and the TPFA weights of a cell
    from its 8 corners c in corner-point order. Weight row d is the face-centre difference along d times the summed
    vector areas of the two d faces, elementwise.
    """
    c = c - c[0]
    mean = lambda idx: c[list(idx)].mean(axis=0)
    di = mean([1, 3, 5, 7]) - mean([0, 2, 4, 6])  # +I minus -I face centre
    dj = mean([2, 3, 6, 7]) - mean([0, 1, 4, 5])
    dz = c[4:, 2].mean() - c[:4, 2].mean()
    D = np.array([np.hypot(*di[:2]), np.hypot(*dj[:2]), dz])
    e3 = np.cross(di, dj) / np.linalg.norm(np.cross(di, dj))
    e1, e2 = di + np.cross(dj, e3), dj - np.cross(di, e3)
    R = np.array([e1 / np.linalg.norm(e1), e2 / np.linalg.norm(e2), e3])
    area = lambda p: 0.5 * np.cross(c[p], c[np.roll(p, -1)]).sum(axis=0)
    # corner cycles of the - and + faces of I, J and K, oriented so that their areas point along +I, +J, +K
    faces = [([0, 2, 6, 4], [1, 3, 7, 5]), ([0, 4, 5, 1], [2, 6, 7, 3])]
    faces += [([0, 1, 3, 2], [4, 5, 7, 6])]
    return D, R, np.array([(mean(p) - mean(m)) * (area(m) + area(p)) for m, p in faces])


def test_hex_ecl_sheared_rotated_cpg():
    """
    Check that the ``'hex_ecl'`` sizes, frames and TPFA weights of a corner-point grid with inclined, perturbed pillars,
    a 30 degree map rotation and uneven, dipping layers match ``cell_dims``, with orthonormal frames.
    """
    nx, ny, nz = 4, 3, 3
    rng = np.random.default_rng(1)
    c, s = np.cos(np.pi / 6), np.sin(np.pi / 6)
    x, y = np.meshgrid(np.arange(nx + 1) * 50.0, np.arange(ny + 1) * 40.0)
    x, y = x + rng.uniform(-5, 5, x.shape), y + rng.uniform(-5, 5, x.shape)
    top = np.stack([c * x - s * y, s * x + c * y, np.full_like(x, 1000.0)], axis=-1)
    coord = np.concatenate([top, top + [30.0, -10.0, 200.0]], axis=-1).ravel()
    xc = np.repeat(np.arange(nx) * 50.0, 2) + np.tile([0, 50.0], nx)
    steps = rng.uniform(5, 20, (nz + 1, 2 * ny, 2 * nx))
    depth = 1000 + np.cumsum(steps, axis=0) + 0.2 * xc
    zcorn = np.stack([depth[:-1], depth[1:]], axis=1).ravel()
    src = W.corner_point(nx, ny, nz, coord, zcorn)
    f = src.frames(np.arange(nx * ny * nz), 'hex_ecl')
    for cell in range(nx * ny * nz):
        ijk = cell % nx, cell // nx % ny, cell // (nx * ny)
        D, R, w = cell_dims(cpg_corners(coord, zcorn, nx, ny, *ijk))
        np.testing.assert_allclose(f['D'][cell], D, rtol=1e-14)
        np.testing.assert_allclose(f['R'][cell], R, rtol=0, atol=1e-14)
        np.testing.assert_allclose(f['W'][cell], w, rtol=0, atol=1e-13 * abs(w).max())
    eye = np.broadcast_to(np.eye(3), f['R'].shape)
    np.testing.assert_allclose(f['R'] @ f['R'].transpose(0, 2, 1), eye, atol=1e-14)
    assert f['n_collapsed'] == 0


def test_hex_ecl_box_frame_and_sizes():
    """
    Check that the ``'hex_ecl'`` frames of the box grid XE, YE, ZE are the identity, with exact sizes and diagonal TPFA
    weights 2·dx·dy·dz, that a cell of zero width counts in ``n_collapsed``, and that a tetrahedron raises
    ``ValueError``.
    """
    f = make_source('box', XE, YE, ZE)[0].frames(np.arange(18), 'hex_ecl')
    d = np.stack(np.meshgrid(*map(np.diff, (XE, YE, ZE)), indexing='ij'), axis=-1)
    d = d.transpose(2, 1, 0, 3).reshape(-1, 3)
    np.testing.assert_array_equal(f['D'], d)
    np.testing.assert_array_equal(f['R'], np.broadcast_to(np.eye(3), (18, 3, 3)))
    np.testing.assert_allclose(f['V'], d.prod(axis=1), rtol=1e-14)
    w = 2 * f['V'][:, None, None] * np.eye(3)
    np.testing.assert_allclose(f['W'], w, rtol=1e-14, atol=0)
    collapsed, _ = make_source('box', [0.0, 0.0], [0.0, 1.0], [0.0, 1.0])
    assert collapsed.frames(np.array([0]), 'hex_ecl')['n_collapsed'] == 1
    tet = cells_source(np.eye(4, 3), [[0, 1, 2, 3]])
    with pytest.raises(ValueError, match='hexahedra'):
        tet.frames(np.array([0]), 'hex_ecl')


def moments(src):
    """Return the volume and the 3 x 3 central second moments per unit volume of cell 0 of the source src."""
    f = src.frames(np.array([0]), 'moments')
    return f['V'][0], f['M'][0][[[0, 1, 2], [1, 3, 4], [2, 4, 5]]]


# fmt: off
@pytest.mark.parametrize('nodes, volume, expected', [
    # unit right tetrahedron, with centroid 1/4, mean x² 1/10 and mean xy 1/20
    (np.eye(4, 3, k=-1), 1 / 6, np.full((3, 3), -1 / 80) + np.eye(3) * 4 / 80),
    # pyramid on the unit square with apex (1/2, 1/2, 1), with xx = yy = 1/20 and zz = 3/80
    ([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0.5, 0.5, 1)], 1 / 3, np.diag([1 / 20, 1 / 20, 3 / 80])),
    # right triangular prism of height 1, with xx = yy = 1/18, xy = -1/36 and zz = 1/12
    ([(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1), (0, 1, 1)], 1 / 2,
     np.array([[1 / 18, -1 / 36, 0], [-1 / 36, 1 / 18, 0], [0, 0, 1 / 12]])),
])
# fmt: on
def test_moments_closed_forms(nodes, volume, expected):
    """Check the volumes and central second moments of a tetrahedron, a pyramid and a prism against closed forms."""
    v, m = moments(cells_source(nodes, [range(len(nodes))]))
    assert v == pytest.approx(volume, rel=1e-14)
    np.testing.assert_allclose(m, expected, rtol=0, atol=1e-15)


def test_moments_box_rotation_invariance():
    """
    Check that a 30 x 20 x 10 m box has the moments M0 = diag(a², b², c²)/12 of its edges a, b, c, and that after a
    rotation by Q its moments are Q M0 Qᵀ, whose eigenvalues λ give back the edges as sqrt(12 λ).
    """
    edges = np.array([30.0, 20.0, 10.0])
    v, m = moments(make_source('hex', [0.0, 30.0], [0.0, 20.0], [0.0, 10.0])[0])
    assert v == pytest.approx(6000.0, rel=1e-15)
    np.testing.assert_allclose(m, np.diag(edges**2 / 12), rtol=1e-14, atol=1e-12)
    v, m = moments(cells_source(BOX @ Q.T + 1000.0, [range(8)]))
    assert v == pytest.approx(6000.0, rel=1e-13)
    np.testing.assert_allclose(m, Q @ np.diag(edges**2 / 12) @ Q.T, rtol=0, atol=1e-11)
    sizes = np.sqrt(12 * np.linalg.eigvalsh(m))[::-1]
    np.testing.assert_allclose(sizes, edges, rtol=1e-12)


# fmt: off
@pytest.mark.parametrize('nodes', [
    [(0, 0, 1), (1, 0, 1), (1, 1, 0), (0, 1, 0), (0, 0, 0), (1, 0, 0), (1, 1, 1), (0, 1, 1)],
    [(0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)] * 2,
], ids=['top and bottom faces crossing at y = 1/2', 'flat'])
# fmt: on
def test_moments_of_zero_volume(nodes):
    """
    Check that a cell of zero signed volume, a self-intersecting hexahedron whose halves cancel or a flat one, gets zero
    moments instead of a division by zero and is counted in ``n_collapsed``.
    """
    src = cells_source(np.array(nodes, float), [range(8)])
    f = src.frames(np.array([0]), 'moments')
    assert f['V'][0] == pytest.approx(0, abs=1e-14) and f['n_collapsed'] == 1
    np.testing.assert_array_equal(f['M'], np.zeros((1, 6)))


# --- connection factors ---------------------------------------------------------------------------------------

CENTRE = np.array([45.0, 30.0, 1015.0])  # centre of cell (1, 1, 1), id 13, of the 3 x 3 x 3 test grids


@pytest.mark.parametrize("axis", [0, 1, 2], ids=["x_axis", "y_axis", "z_axis"])
def test_aligned_limit_equals_struct_discretizer(axis):
    """
    Check that a well along x, y or z through the centre cell of an anisotropic S grid gets the legacy CF of
    ``StructDiscretizer`` with skin 0 and 2.5, and the legacy WID with skin 0, as only the legacy WID includes the skin.
    """
    res = struct(3, 3, 3, DX, DY, DZ, start_z=1000.0)
    half = np.eye(3)[axis] * [DX, DY, DZ][axis] / 2
    traj = Trajectory.from_xyz([CENTRE - half, CENTRE + half])
    for skin in (0.0, 2.5):
        _, con, _ = build(res, traj, [Completion(0.0, 99.0, skin=skin)], thermal=True)
        direction = ["x_axis", "y_axis", "z_axis"][axis]
        local, wi, wid = res.discretizer.calc_well_index(2, 2, 2, 0.2159, direction, skin)
        assert con["local"].tolist() == [local]
        assert con["cf"][0] == pytest.approx(wi, rel=1e-13)
        if skin == 0:
            assert con["wid"][0] == pytest.approx(wid, rel=1e-13)


@pytest.mark.parametrize("axis", [0, 1, 2], ids=["x_axis", "y_axis", "z_axis"])
def test_cpg_well_index_equals_cpg_reservoir(axis):
    """
    Check that ``CPG_Reservoir.calc_well_index`` along x, y or z uses the cell length along the well, as the S grid's
    well index and the trajectory CF do. The tolerance is 1e-6, as the legacy CPG code adds 1e-6 mD to every
    permeability.
    """
    res, direction = cpg(size=(DX, DY, DZ)), ["x_axis", "y_axis", "z_axis"][axis]
    local, wi, _ = res.calc_well_index(2, 2, 2, 0.2159, direction)
    box = struct(3, 3, 3, DX, DY, DZ, start_z=1000.0).discretizer
    s_wi = box.calc_well_index(2, 2, 2, 0.2159, direction)[1]
    assert s_wi == pytest.approx(wi, rel=1e-6)
    half = np.eye(3)[axis] * [DX, DY, DZ][axis] / 2
    _, con, _ = build(res, Trajectory.from_xyz([CENTRE - half, CENTRE + half]))
    assert con["local"].tolist() == [local]
    assert con["cf"][0] == pytest.approx(wi, rel=1e-6)


def test_kh_identity():
    """Check that ``projection_cf`` gives Kh = L·sqrt(det K · tᵀK⁻¹t) for a piece of length L along a unit vector t."""
    rng = np.random.default_rng(3)
    for _ in range(20):
        k, t = rng.uniform(1, 500, 3), rng.normal(size=3)
        t /= np.linalg.norm(t)
        kh = projection_cf(7.3 * np.abs(t), np.diag(k), [10.0] * 3, 0.1)[1][0]
        expected = 7.3 * np.sqrt(np.prod(k) * np.sum(t**2 / k))
        assert kh == pytest.approx(expected, rel=1e-13)
        a = rng.normal(size=(3, 3))
        full = a @ a.T + np.eye(3)
        for d in range(3):
            kh = projection_cf(7.3 * np.eye(3)[d], full, [10.0] * 3, 0.1)[1][0]
            expected = 7.3 * np.sqrt(np.linalg.det(full) * np.linalg.inv(full)[d, d])
            assert kh == pytest.approx(expected, rel=1e-13)


def moments_cf(nodes, K, dP, rw=0.1):
    """Return ``projection_cf`` of the piece or pieces dP in a hexahedron with tensor K, in its moments frame."""
    f = cells_source(nodes, [range(8)]).frames(np.array([0]), "moments")
    R, D = _moment_frames(f["M"], K[None])
    k = R @ K @ R.transpose(0, 2, 1)
    return projection_cf(group_lengths(np.atleast_2d(dP) @ R[0].T, k[0]), k, D, rw)


def group_lengths(pieces, k):
    """Return the axis lengths of a completion group, summed over the ``projection_lengths`` of its pieces."""
    return projection_lengths(pieces, np.broadcast_to(k, (len(pieces), 3, 3))).sum(0)


def test_rotated_box_cf_equals_axis_aligned():
    """
    Check that the moments-frame CF of a piece in a 30 x 20 x 10 m box with K = diag(100, 50, 10) mD equals
    ``projection_cf`` in the box axes, also after box, K and piece rotate together by Q (relative 1e-12).
    """
    dP = np.array([12.0, -5.0, 6.0])
    cf = projection_cf(np.abs(dP), np.diag(K), [30.0, 20.0, 10.0], 0.1)[0]
    assert moments_cf(BOX, np.diag(K), dP)[0] == pytest.approx(cf[0], rel=1e-12)
    rotated = moments_cf(BOX @ Q.T + 1000.0, Q @ np.diag(K) @ Q.T, Q @ dP)[0]
    assert rotated == pytest.approx(cf[0], rel=1e-12)


def tilt(deg):
    """Return the matrix that rotates row vectors by deg degrees about the x axis, as ``points @ tilt(deg)``."""
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    return np.array([[1, 0, 0], [0, c, s], [0, -s, c]])


def test_kh_is_frame_invariant(tmp_path):
    """
    Check that the cell frame changes the CF of a straight piece only through r0, not through Kh/L. On U meshes tilted
    by 0, 20 and 45 degrees, Kh/L must be sqrt(det K · tᵀK⁻¹t), and ``perm_axes='cell'`` must warn only at 45 degrees. A
    tilted cube, whose degenerate frame diagonalizes k, and the same box 1e-5 m longer must give CFs within 0.5 %.
    """
    nodes, hexes = hex_rows([0.0, 40.0, 80.0], [-15.0, 15.0], [-5.0, 5.0])
    for deg in (0.0, 20.0, 45.0):
        mesh = [("hexahedron", hexes, [1, 1])]
        write_msh(tmp_path / "tilt.msh", nodes @ tilt(deg) + [0, 0, 1000], mesh)
        res = unstruct(tmp_path / "tilt.msh", {"matrix": [1]})
        traj = Trajectory.from_xyz([[20, 0, 998.0], [20, 0, 1002.0]])
        _, con, _ = build(res, traj)
        kh = con["kh"] / np.linalg.norm(con["L"], axis=1)
        np.testing.assert_allclose(kh, [5000**0.5], rtol=1e-12)
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            build(res, traj, wi=WIOptions(perm_axes="cell"))
        assert sum("arbitrary choice" in str(x.message) for x in w) == (deg == 45.0)
    cf = []
    for e in (10.0, 10.0 + 1e-5):
        n, h = hex_rows([0.0, 10.0], [0.0, 10.0], [0.0, e])
        k, z = np.diag([100.0, 100.0, 10.0]), np.array([0.0, 0.0, 2.0])
        cf.append(moments_cf(n[h[0]] @ tilt(45.0), k, z)[0][0])
    assert cf[1] == pytest.approx(cf[0], rel=5e-3)


def test_bent_groups_depend_on_the_frame_within_bounds():
    """
    Check that the Kh of a completion group, whose axis lengths sum over its pieces p, is Σ Kh_p for collinear pieces
    and between sqrt(Σ Kh_p²) and Σ Kh_p for bent ones. Two bent pieces with Kh_p = 1 mD·m must give sqrt(2) mD·m in a
    cube whose degenerate frame takes the axes of K, and 2 mD·m in a slightly longer box whose frame follows its edges.
    """

    def kh(pieces, k):  # Kh of a group of pieces in a cell with the frame tensor k
        return projection_cf(group_lengths(pieces, k), k, [10.0] * 3, 0.1)[1][0]

    rng = np.random.default_rng(5)
    for _ in range(20):
        a, p = rng.normal(size=(3, 3)), rng.normal(size=(2, 3))
        k = a @ a.T  # a full tensor in the cell frame
        each = [kh(q[None], k) for q in p]
        assert np.hypot(*each) * (1 - 1e-12) <= kh(p, k) <= sum(each) * (1 + 1e-12)
        collinear = np.outer([1.0, -2.5], p[0])  # Σ Kh_p = 3.5 Kh_0
        assert kh(collinear, k) == pytest.approx(3.5 * each[0], rel=1e-12)
    c, K, group = 0.5**0.5, np.diag([100.0, 1.0, 1.0]), [[1.0, 0, 0], [0, 0.1, 0]]
    rz, cube = np.array([[c, c, 0], [-c, c, 0], [0, 0, 1]]), []  # rz turns points 45°
    for e in (0.0, 1e-5):
        n, h = hex_rows([0.0, 10.0 + 2 * e], [0.0, 10.0 + e], [0.0, 10.0])
        cube.append(moments_cf(n[h[0]] @ rz, K, group)[1][0])
    np.testing.assert_allclose(cube, [2**0.5, 2.0], rtol=1e-12)


def tpfa_perm(res, cell, step, h=10.0):
    """
    Return the permeability [mD] that the CPG TPFA simulates on the link between ``cell`` and ``cell + step`` of a grid
    of cubes of edge h [m], as tran·h/(A·c_D) with A = h², which assumes that the cell centres are h apart.
    """
    d = res.discretizer
    ids = np.array(d.get_one_way_tpfa_transmissibilities())
    m, p = np.array(d.cell_m)[ids], np.array(d.cell_p)[ids]
    pair = (m == cell) & (p == cell + step) | (m == cell + step) & (p == cell)
    return abs(np.array(d.flux_vals)[::2][ids][pair][0]) / (h * DARCY)


def tpfa_factors(perm, **kw):
    """
    Build ``cpg(perm, **kw)`` and return it with the factors by which ``perm`` scales the TPFA transmissibilities of its
    cell 13 along I, J and K, relative to K = 1, and with the diagonal of the ``'model'`` tensor k of that cell.
    """
    res, iso = cpg(perm, **kw), cpg((1.0, 1.0, 1.0), **kw)
    seen = [tpfa_perm(res, 13, s) / tpfa_perm(iso, 13, s) for s in (1, 3, 9)]
    return res, seen, np.diag(mesh_view(res).cells([13])["k"][0])


def test_perm_axes_follow_the_discretizer():
    """
    Check that the ``'model'`` permeabilities follow what the TPFA of the discretizers simulates (relative 1e-12):

    - On a C grid rotated 45 degrees, K = (100, 1, 1) mD acts as (50.5, 50.5, 1) mD, also in a well's CF.
    - On layers dipping along J, the ``'model'`` and ``'cell'`` CFs of a well along the strike agree.
    - The moments-frame CF of a box does not change when box, K and piece rotate together.
    - On sheared, rotated, dipping and leaning grids, the ``'model'`` k equals the TPFA factors, also where
      leaning pillars give the K links no transmissibility.
    """
    rotated, box = cpg((100.0, 1.0, 1.0), angle=45.0), cpg((50.5, 50.5, 1.0))
    for step, k in ((1, 50.5), (3, 50.5), (9, 1.0)):
        assert tpfa_perm(rotated, 13, step) == pytest.approx(k, rel=1e-12)
    z = np.array([[0.0, 0.0, 1010.0], [0.0, 0.0, 1020.0]])
    centre = np.array([15.0, 15.0, 0.0])  # map-view centre of cell (1, 1, 1)
    on_rotated = np.array([0.0, 30.0 / 2**0.5, 0.0])
    cf_rot = build(rotated, Trajectory.from_xyz(on_rotated + z))[1]["cf"]
    cf_box = build(box, Trajectory.from_xyz(centre + z))[1]["cf"]
    assert cf_rot.size == 1 and cf_rot[0] == pytest.approx(cf_box[0], rel=1e-12)
    dip, cos = cpg((100.0, 100.0, 1.0), dip=10.0), np.cos(np.radians(10.0))
    for step, k in ((1, 100.0), (3, 100 * cos**2), (9, 1.0)):
        assert tpfa_perm(dip, 13, step) == pytest.approx(k, rel=1e-12)
    zc = 1015.0 + 15.0 * np.tan(np.radians(10.0))
    strike = Trajectory.from_xyz([[10.0, 15.0, zc], [20.0, 15.0, zc]])
    model = build(dip, strike)[1]
    cell = build(dip, strike, wi=WIOptions(perm_axes="cell"))[1]
    assert model["cf"][0] == pytest.approx(cell["cf"][0], rel=1e-12)
    assert model["kh"][0] / model["L"][0, 0] == pytest.approx(10.0, rel=1e-12)
    c, s = np.cos(np.pi / 4), np.sin(np.pi / 4)
    Rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    K45 = Rz @ np.diag([100.0, 1.0, 1.0]) @ Rz.T  # det K = 100, (K⁻¹)_zz = 1
    cf, kh, _, _ = moments_cf(BOX, K45, [0.0, 0.0, 10.0])
    assert kh[0] / 10 == pytest.approx(10.0, rel=1e-13)
    rotated = moments_cf(BOX @ Q.T, Q @ K45 @ Q.T, Q @ [0.0, 0.0, 10.0])[0]
    assert rotated[0] == pytest.approx(cf[0], rel=1e-12)
    sheared, seen, k = tpfa_factors((100.0, 1.0, 1.0), shear=1.0)
    np.testing.assert_allclose([seen, k], [[100.0, 1.0, 1.0]] * 2, rtol=1e-12)
    well = Trajectory.from_xyz([[30.0, 15.0, 1010.0], [30.0, 15.0, 1020.0]])
    model = build(sheared, well)[1]
    cell = build(sheared, well, wi=WIOptions(perm_axes="cell"))[1]
    assert model["cf"][0] == pytest.approx(cell["cf"][0], rel=1e-12)
    assert model["kh"][0] / 10 == pytest.approx(10.0, rel=1e-12)
    for dy in (10.0, -10.0):
        kw = dict(size=(10.0, dy, 10.0), angle=30.0, dip=10.0, shear=0.4, lean=-0.2)
        _, seen, k = tpfa_factors((100.0, 10.0, 1.0), **kw)
        np.testing.assert_allclose(k, seen, rtol=1e-12)
    _, seen, k = tpfa_factors((1.0, 100.0, 1.0), dip=10.0, lean=0.2)
    assert seen[2] == 0 == k[2] and k[:2] == pytest.approx(seen[:2], rel=1e-12)


def peaceman(ka, kb, da, db):
    """Return Peaceman's r0 [m] for transverse permeabilities ka, kb and sizes da, db, as in ``StructDiscretizer``."""
    root = np.sqrt(np.sqrt(kb / ka) * da**2 + np.sqrt(ka / kb) * db**2)
    return 0.28 * root / ((kb / ka) ** 0.25 + (ka / kb) ** 0.25)


def test_guards():
    """
    Check the guards of the connection factors. An r0 below 1.1 rw is raised to 1.1 rw and counted, and a non-positive
    ln(r0/rw) + skin raises only on an axis with length. Invalid completions, ``WIOptions`` and tensors raise
    ``ValueError``, naming the well and cell in a built well. A cell without permeability gets WI 0 and a warning, a
    multiplier 0 gets WI 0 without one, and NTG is indexed by source cell and enters r0 (OPM) or only Kh_3 (ResInsight).
    """
    cf, _, r0, n = projection_cf([0, 0, 10.0], np.diag([10.0] * 3), [0.1, 0.1, 10.0], 0.1)
    assert n.tolist() == [1] and r0[0, 2] == 1.1 * 0.1
    assert cf[0] == pytest.approx(DARCY * 2 * np.pi * 10 * 10 / np.log(1.1), rel=1e-14)
    k, D = np.diag([100.0, 100.0, 10.0]), [2.0, 50.0, 1.0]
    cf, _, _, n = projection_cf([2.0, 0, 0], k, D, 0.108, skin=-1.0)  # y has no length and ln(r0/rw) + skin < 0
    assert n.tolist() == [0] and cf[0] > 0
    for bad in ({"diameter": 0.0}, {"multiplier": -1.0}, {"thermal_resistance": -1e-3}):
        with pytest.raises(ValueError, match="needs md_top < md_bottom, diameter > 0"):
            Completion(0.0, 1.0, **bad)
    with pytest.raises(ValueError, match="'numerical' is not 'projection'"):
        WIOptions(method="numerical")
    perm = np.where(np.arange(27) == 13, 0.0, 100.0)
    res = struct(3, 3, 3, DX, DY, DZ, perm=(perm, perm, perm), start_z=1000.0)
    traj = Trajectory.from_xyz([CENTRE - [0, 0, 15], CENTRE + [0, 0, 5]])
    with pytest.warns(UserWarning, match="1 perforated cell"):
        _, con, stats = build(res, traj)
    assert con["kind"].tolist() == [FLOW, FLOW] and con["cf"][1] == 0 < con["cf"][0]
    assert stats["n_zero_cf"] == 1
    eye = np.eye(3)  # 1.9 * eye - 0.9 has the eigenvalues -0.8, 1.9 and 1.9
    bad = [-eye, 1.9 * eye - 0.9, eye + 0.5 * np.eye(3, k=1), np.diag([np.nan, 1, 1])]
    for k in bad + [np.diag([np.inf, 1, 1])]:
        with pytest.raises(ValueError, match="row 0: k is not finite, symmetric"):
            projection_cf([1.0, 0, 0], k, [10.0] * 3, 0.1)
    singular = Q @ np.diag([100.0, 50.0, 0.0]) @ Q.T  # eigenvalue 0 rounds below zero
    assert projection_cf([1.0, 2, 3], singular, [10.0] * 3, 0.1)[0] > 0
    neg = np.where(np.arange(27) == 13, -100.0, 100.0)
    res = struct(3, 3, 3, DX, DY, DZ, perm=(neg, neg, neg), start_z=1000.0)
    with pytest.raises(ValueError, match="well 'P', cell 13: k is not finite"):
        build(res, traj, name="P")
    actnum = np.where(np.arange(27) == 0, 0, 1)  # grid cell ids differ from engine ids
    res = struct(3, 3, 3, DX, DY, DZ, start_z=1000.0, actnum=actnum)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _, con, stats = build(res, traj, [Completion(0.0, 99.0, multiplier=0.0)])
    assert np.all(con["cf"] == 0) and stats["n_zero_cf"] == 0
    message = r"well 'P', cell 4: ln\(r0/rw\) \+ skin <= 0.*skin -9"
    with pytest.raises(ValueError, match=message):
        build(res, traj, [Completion(0.0, 99.0, skin=-9.0)], name="P")
    ntg = np.linspace(0.5, 1.0, 27)
    deviated = Trajectory.from_xyz([[5.0, 5.0, 1001.0], [85.0, 55.0, 1029.0]])
    _, con, _ = build(res, deviated, wi=WIOptions(ntg=ntg))
    cf = projection_cf(con["L"], con["k"], con["D"], 0.2159 / 2, ntg=ntg[con["cell"]])
    assert con["cell"].size > 5 and np.all(con["cell"] != con["local"])
    np.testing.assert_allclose(con["cf"], cf[0], rtol=1e-13)
    k, D, L = np.diag([100.0, 50.0, 10.0]), np.array([30.0, 20.0, 10.0]), [3, 4, 5.0]
    kh = np.array([np.sqrt(500) * 3, np.sqrt(1000) * 4, np.sqrt(5000) * 5 * 0.5])
    for in_r0 in (True, False):
        cf = projection_cf(L, k, D, 0.1, ntg=0.5, ntg_in_r0=in_r0)[0][0]
        d3 = D[2] * (0.5 if in_r0 else 1.0)
        r0 = [peaceman(50, 10, 20, d3), peaceman(10, 100, d3, 30)]
        r0 += [peaceman(100, 50, 30, 20)]
        expected = np.linalg.norm(DARCY * 2 * np.pi * kh / np.log(np.array(r0) / 0.1))
        assert cf == pytest.approx(expected, rel=1e-14)


def test_thermal_wid_radial_and_resistance():
    """
    Check the thermal well index (WID) and the radial well indices. ``thermal_wid`` must follow its per-axis formula,
    and the WIDs of two orthogonal branches in one cell must add. ``radial_cf`` and ``radial_wid`` must equal the legacy
    DFM well index for r_c = rw + DX/2 and sum over the completion groups of an SR grid. ``radial_resistance`` must
    equal its closed form, and a well radius not inside r_c or a negative or NaN k_r must raise ``ValueError``.
    """
    D, L, lam, res = np.array([30.0, 20.0, 10.0]), np.array([3.0, 4.0, 5.0]), 2.5, 0.01
    r0 = np.maximum(0.14 * np.hypot(D[[1, 2, 0]], D[[2, 0, 1]]), 0.11)
    expected = np.linalg.norm(2 * np.pi * L / (np.log(r0 / 0.1) + 2 * np.pi * lam * res))
    assert thermal_wid(L, D, 0.1, lam, res)[0] == pytest.approx(expected, rel=1e-14)
    cube = struct(3, 3, 3, 100.0, 100.0, 100.0, start_z=1000.0)
    traj = Trajectory.from_xyz([[125.0, 150, 1150], [175.0, 150, 1150]])
    traj.add_branch([[150.0, 150, 1150], [150.0, 200, 1150]])
    _, con, _ = build(cube, traj, [], thermal=True, segmentation="single")
    one = thermal_wid([50.0, 0, 0], [100.0] * 3, 0.2159 / 2)[0]
    assert con["cell"].tolist() == [13]
    assert con["wid"][0] == pytest.approx(2 * one, rel=1e-14)
    legacy = struct(3, 3, 3, DX, DY, DZ, start_z=1000.0).discretizer
    _, wi, wid = legacy.calc_well_index_for_dfm_well(2, 2, 2, 0.2, "z_axis", skin=0)
    assert radial_cf(DZ, K[0], 0.1 + DX / 2, 0.1)[()] == pytest.approx(wi, rel=1e-13)
    assert radial_wid(DZ, 0.1 + DX / 2, 0.1)[()] == pytest.approx(wid, rel=1e-13)
    traj, res = Trajectory.from_xyz([[0, 0, 990.0], [0, 0, 1030.0]]), radial_reservoir()
    a = Completion(10.0, 15.0, skin=1.0, multiplier=2.0, thermal_resistance=0.01)
    comps = [a, Completion(15.0, 40.0, skin=0.5)]
    _, con, _ = build(res, traj, comps, diameter=0.2, thermal=True)
    L = np.array([5.0, 10, 10])
    cf, wid = radial_cf(L, [10.0, 20, 30], 0.6, 0.1, 0.5), radial_wid(L, 0.6, 0.1)
    cf[0] += 2 * radial_cf(5.0, 10.0, 0.6, 0.1, 1.0)  # a covers half of layer 0
    lam = (1 - 0.2) * 181.44  # the radial reservoir's porosity and rock conductivity
    wid[0] += 2 * np.pi * 5.0 / (np.log(0.6 / 0.1) + 2 * np.pi * lam * 0.01)
    np.testing.assert_allclose(con["cf"], cf, rtol=1e-13)
    np.testing.assert_allclose(con["wid"], wid, rtol=1e-13)
    expected = np.log(1.1) / (2 * np.pi * 50) + np.log(0.15 / 0.11) / (2 * np.pi)
    assert radial_resistance([0.1, 0.11, 0.15], [50.0, 1.0]) == pytest.approx(expected)
    with pytest.raises(ValueError, match="ring-0 centre"):
        radial_wid(10.0, 0.09, 0.108)
    for skin in (0.0, 1.0):  # ln(r_c/r_wb) + 1 > 0, so only r_wb >= r_c fails
        with pytest.raises(ValueError, match="ring-0 centre"):
            radial_cf(10.0, 10.0, 0.09, 0.108, skin)
    for k_r in (-1.0, np.nan):
        with pytest.raises(ValueError, match="row 0: k_r must be >= 0"):
            radial_cf(10.0, k_r, 0.6, 0.1)
    assert radial_cf(10.0, 0.0, 0.6, 0.1)[()] == 0.0
    res.discretizer.perm_x_cell[0, 0, 1] = -20.0  # ring 0 of layer 1
    with pytest.raises(ValueError, match=r"cell 5: k_r must be >= 0 \(k_r -20"):
        build(res, traj, comps)


def test_multipliers_once_and_shut_completions():
    """
    Check that each completion's multiplier applies once, to its own part of a cell. Completions A and B (multiplier 2)
    in one cell must give CF_A + 2·CF_B, also in the engine well. A shut completion must give a SHUT record with WI 0
    and ``cf_open`` = 2·CF, and the QA ``skin`` of a partly completed record must be its completion's.
    """
    res = struct(2, 1, 1, 100.0, 100.0, 10.0, perm=(100.0,) * 3, start_z=1000.0)
    traj = Trajectory.from_xyz([[50, 50, 995.0], [50, 50, 1010.0]])  # MD 5-15 in cell 0
    k, D, rw = np.diag([100.0] * 3), [100.0, 100.0, 10.0], 0.2159 / 2
    cf = lambda dz, skin: projection_cf([0, 0, dz], k, D, rw, skin)[0][0]
    b = Completion(10.0, 20.0, skin=5.0, multiplier=2.0)
    con = add_trajectory_well(res, "P", traj, [Completion(0.0, 10.0), b]).connections
    assert con["cf"][0] == pytest.approx(cf(5.0, 0) + 2 * cf(5.0, 5.0), rel=1e-14)
    assert res.wells[0].perforations[0][2] == con["cf"][0]
    _, con, _ = build(res, traj, [Completion(0.0, 20.0, open=False, multiplier=2.0)])
    assert con["kind"].tolist() == [SHUT] and con["cf"].tolist() == [0.0]
    assert con["cf_open"][0] == pytest.approx(2 * cf(10.0, 0), rel=1e-14)
    _, con, _ = build(res, traj, [Completion(13.0, 15.0, skin=5.0)])
    assert con["skin"].tolist() == [5.0]  # the completion's skin, not a diluted mean


def test_fracture_cf(tmp_path):
    """
    Check the CFs of fracture records on two cells whose shared face is a fracture of aperture a = 1 mm. A normal
    crossing, also of a DFM well, must have the closed-form CF c_D 2π k_f a/ln(r0/rw) with k_f = a²/12, and a crossing
    at 60 degrees must add the CF of its in-plane component in quadrature. ``WIOptions(fracture_cf=...)`` must set the
    FRACTURE CF, and a DFM well in the fracture plane must split the CF of its 1 m in-plane piece over 4 CVs.
    """
    res = fractured_pair(tmp_path)
    a, rw, kf = 1e-3, 0.2159 / 2, 1e-6 / 12 * 1e15
    ln_n, ln_p = np.log(0.14 * 2**0.5 / rw), np.log(0.14 * (1 + a**2) ** 0.5 / rw)
    # along x, crossing the fracture x = 1 at MD 1.5
    normal = Trajectory.from_xyz([[-0.5, 0.5, 10.5], [2.5, 0.5, 10.5]])
    u = np.array([0.5, 0.0, 0.75**0.5])  # 60 degrees to the normal x
    oblique = Trajectory.from_xyz([[1, 0.5, 10.5] - 0.4 * u, [1, 0.5, 10.5] + 0.4 * u])
    for traj, ln in ((normal, 1 / ln_n), (oblique, np.hypot(1 / ln_n, 3**0.5 / ln_p))):
        con = build(res, traj)[1]
        cf = con["cf"][con["kind"] == FRACTURE]
        np.testing.assert_allclose(cf, [DARCY * 2 * np.pi * kf * a * ln], rtol=1e-9)
    con = build(res, normal, model="dfm")[1]
    cf = con["cf"][con["kind"] == FRACTURE]
    np.testing.assert_allclose(cf, [DARCY * 2 * np.pi * kf * a / ln_n], rtol=1e-9)
    for comps in ([Completion(0.0, 9.0)], [Completion(0.0, 1.5), Completion(1.5, 9.0)]):
        _, con, _ = build(res, normal, comps, wi=WIOptions(fracture_cf=1e5))
        assert con["cf"][con["kind"] == FRACTURE].tolist() == [1e5]
    inplane = Trajectory.from_xyz([[1.0, -0.5, 10.5], [1.0, 1.5, 10.5]])  # MD 0.5-1.5
    rules = SegmentRules(max_length=0.25, min_length=0.1)
    whole = DARCY * 2 * np.pi * kf * 1.0 / ln_p  # the CF of the 1 m piece
    for wi, cf in ((None, whole), (WIOptions(fracture_cf=1e5), 1e5)):
        con = build(res, inplane, model="dfm", rules=rules, wi=wi)[1]
        fracture = con["kind"] == FRACTURE
        assert con["segment"][fracture].tolist() == [2, 3, 4, 5]
        np.testing.assert_allclose(con["cf"][fracture], cf / 4, rtol=1e-9)
