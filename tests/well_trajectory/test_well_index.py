"""
Unit tests of well indices: cell frames and sizes of the tracer sources (WellCellSource.frames, 'hex_ecl' and
'moments'), checked against independent numpy formulas and closed-form moments; connection factors and thermal
well indices (darts.wells.well_index) against the legacy well indices, the discretizers' own transmissibilities
and closed forms.
"""

import warnings

import numpy as np
import pytest

from darts.wells import (
    Completion,
    SegmentRules,
    Trajectory,
    WIOptions,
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

from .conftest import cells_source, cpg_corners, hex_rows, make_source
from .test_mesh_view import unstruct, write_msh
from .test_segments import build, struct

W = pytest.importorskip("darts.discretizer").WellCellSource


def cell_dims(c):
    """OPM getCellDims (DX, DY, DZ), the ResInsight/OPM symmetric frame and the TPFA weights (per direction the
    face-centre difference times the summed vector areas Σ v_i × v_i+1 / 2 of its two faces, per axis) from the 8
    corners of a cell in CPG order (relative to its first corner, to keep rounding small)."""
    c = c - c[0]
    mean = lambda idx: c[list(idx)].mean(axis=0)
    di = mean([1, 3, 5, 7]) - mean([0, 2, 4, 6])  # +I minus -I face centre
    dj = mean([2, 3, 6, 7]) - mean([0, 1, 4, 5])
    D = np.array(
        [np.hypot(*di[:2]), np.hypot(*dj[:2]), c[4:, 2].mean() - c[:4, 2].mean()]
    )
    e3 = np.cross(di, dj) / np.linalg.norm(np.cross(di, dj))
    e1, e2 = di + np.cross(dj, e3), dj - np.cross(di, e3)
    R = np.array([e1 / np.linalg.norm(e1), e2 / np.linalg.norm(e2), e3])
    area = lambda p: 0.5 * np.cross(c[p], c[np.roll(p, -1)]).sum(axis=0)
    faces = [  # the -, + faces of I, J, K as cycles along +I, +J, +K
        ([0, 2, 6, 4], [1, 3, 7, 5]),
        ([0, 4, 5, 1], [2, 6, 7, 3]),
        ([0, 1, 3, 2], [4, 5, 7, 6]),
    ]
    return D, R, np.array([(mean(p) - mean(m)) * (area(m) + area(p)) for m, p in faces])


def test_hex_ecl_sheared_rotated_cpg():
    """Inclined pillars, a 30 degree map rotation and dipping, uneven layers: sizes, frames and TPFA weights equal the
    getCellDims formula, the symmetric frame and the weights from the corners; frames are orthonormal."""
    nx, ny, nz = 4, 3, 3
    rng = np.random.default_rng(1)
    c, s = np.cos(np.pi / 6), np.sin(np.pi / 6)
    x, y = np.meshgrid(np.arange(nx + 1) * 50.0, np.arange(ny + 1) * 40.0)
    x, y = x + rng.uniform(-5, 5, x.shape), y + rng.uniform(-5, 5, x.shape)
    top = np.stack([c * x - s * y, s * x + c * y, np.full_like(x, 1000.0)], axis=-1)
    coord = np.concatenate([top, top + [30.0, -10.0, 200.0]], axis=-1).ravel()
    xc = np.repeat(np.arange(nx) * 50.0, 2) + np.tile([0, 50.0], nx)
    depth = (
        1000
        + np.cumsum(rng.uniform(5, 20, (nz + 1, 2 * ny, 2 * nx)), axis=0)
        + 0.2 * xc
    )
    zcorn = np.stack([depth[:-1], depth[1:]], axis=1).ravel()
    src = W.corner_point(nx, ny, nz, coord, zcorn)
    f = src.frames(np.arange(nx * ny * nz), 'hex_ecl')
    for cell in range(nx * ny * nz):
        D, R, w = cell_dims(
            cpg_corners(
                coord, zcorn, nx, ny, cell % nx, cell // nx % ny, cell // (nx * ny)
            )
        )
        np.testing.assert_allclose(f['D'][cell], D, rtol=1e-14)
        np.testing.assert_allclose(f['R'][cell], R, rtol=0, atol=1e-14)
        np.testing.assert_allclose(f['W'][cell], w, rtol=0, atol=1e-13 * abs(w).max())
    np.testing.assert_allclose(
        f['R'] @ f['R'].transpose(0, 2, 1),
        np.broadcast_to(np.eye(3), f['R'].shape),
        atol=1e-14,
    )
    assert f['n_collapsed'] == 0


def test_hex_ecl_box_frame_and_sizes():
    """S boxes: the identity frame and exactly dx, dy, dz; the volume dx dy dz and the TPFA weights 2 dx dy dz on
    the diagonal, exactly 0 off it; a cell collapsed in I gets the identity frame and is counted; hex_ecl needs
    hexahedra."""
    xe, ye, ze = (
        [0.0, 100.0, 101.0, 150.0],
        [0.0, 1.0, 50.0],
        [2000.0, 2010.0, 2010.5, 2030.0],
    )
    src, _ = make_source('box', xe, ye, ze)
    f = src.frames(np.arange(18), 'hex_ecl')
    d = np.stack(
        np.meshgrid(np.diff(xe), np.diff(ye), np.diff(ze), indexing='ij'), axis=-1
    ).transpose(2, 1, 0, 3)
    np.testing.assert_array_equal(f['D'], d.reshape(-1, 3))
    np.testing.assert_array_equal(f['R'], np.broadcast_to(np.eye(3), (18, 3, 3)))
    np.testing.assert_allclose(f['V'], d.prod(axis=-1).ravel(), rtol=1e-14)
    w = 2 * f['V'][:, None, None] * np.eye(3)
    np.testing.assert_allclose(f['W'], w, rtol=1e-14, atol=0)
    collapsed, _ = make_source('box', [0.0, 0.0], [0.0, 1.0], [0.0, 1.0])
    assert collapsed.frames(np.array([0]), 'hex_ecl')['n_collapsed'] == 1
    tet = cells_source(np.eye(4, 3), [[0, 1, 2, 3]])
    with pytest.raises(ValueError, match='hexahedra'):
        tet.frames(np.array([0]), 'hex_ecl')


def moments(src):
    """Volume and central second moments (3 x 3) of cell 0."""
    f = src.frames(np.array([0]), 'moments')
    m = f['M'][0]
    return f['V'][0], np.array(
        [[m[0], m[1], m[2]], [m[1], m[3], m[4]], [m[2], m[4], m[5]]]
    )


@pytest.mark.parametrize(
    'nodes, volume, expected',
    [
        # right tetrahedron: centroid 1/4, int x^2 / V = 1/10, int x y / V = 1/20
        (np.eye(4, 3, k=-1), 1 / 6, (np.full((3, 3), -1 / 80) + np.eye(3) * 4 / 80)),
        # pyramid on [0, 1]^2 with apex (1/2, 1/2, 1): xx = yy = 1/20, zz = 3/80
        (
            [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0.5, 0.5, 1)],
            1 / 3,
            np.diag([1 / 20, 1 / 20, 3 / 80]),
        ),
        # prism of the right triangle, height 1: xx = yy = 1/18, xy = -1/36, zz = 1/12
        (
            [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1), (0, 1, 1)],
            1 / 2,
            np.array([[1 / 18, -1 / 36, 0], [-1 / 36, 1 / 18, 0], [0, 0, 1 / 12]]),
        ),
    ],
)
def test_moments_closed_forms(nodes, volume, expected):
    """Volumes and central second moments of a tetrahedron, a pyramid and a prism."""
    v, m = moments(cells_source(nodes, [range(len(nodes))]))
    assert v == pytest.approx(volume, rel=1e-14)
    np.testing.assert_allclose(m, expected, rtol=0, atol=1e-15)


def test_moments_box_rotation_invariance():
    """A 30 x 20 x 10 box: M = diag(a^2, b^2, c^2) / 12; rotated by a rational rotation: M = Q M0 Q^T, and the sizes
    sqrt(12 lambda) are the box edges."""
    edges = np.array([30.0, 20.0, 10.0])
    v, m = moments(make_source('hex', [0.0, 30.0], [0.0, 20.0], [0.0, 10.0])[0])
    assert v == pytest.approx(6000.0, rel=1e-15)
    np.testing.assert_allclose(m, np.diag(edges**2 / 12), rtol=1e-14, atol=1e-12)
    q = np.array([[2.0, 2.0, -1.0], [-1.0, 2.0, 2.0], [2.0, -1.0, 2.0]]) / 3.0
    nodes = (
        np.array(
            [
                (x, y, z)
                for z in (0.0, 10.0)
                for y, x in ((0, 0), (0, 30), (20, 30), (20, 0))
            ]
        )
        @ q.T
        + 1000.0
    )
    v, m = moments(cells_source(nodes, [range(8)]))
    assert v == pytest.approx(6000.0, rel=1e-13)
    np.testing.assert_allclose(m, q @ np.diag(edges**2 / 12) @ q.T, rtol=0, atol=1e-11)
    np.testing.assert_allclose(
        np.sqrt(12 * np.linalg.eigvalsh(m))[::-1], edges, rtol=1e-12
    )


@pytest.mark.parametrize(
    'nodes',
    [
        [
            (0, 0, 1),
            (1, 0, 1),
            (1, 1, 0),
            (0, 1, 0),
            (0, 0, 0),
            (1, 0, 0),
            (1, 1, 1),
            (0, 1, 1),
        ],
        [(0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)] * 2,
    ],
    ids=['top and bottom faces crossing at y = 1/2', 'flat'],
)
def test_moments_of_zero_volume(nodes):
    """A cell of zero signed volume, a self-intersecting hexahedron whose halves cancel or a flat
    one, has no moments: V = 0, M = 0, counted in n_collapsed (no division by zero)."""
    f = cells_source(np.array(nodes, float), [range(8)]).frames(
        np.array([0]), 'moments'
    )
    assert f['V'][0] == pytest.approx(0, abs=1e-14) and f['n_collapsed'] == 1
    np.testing.assert_array_equal(f['M'], np.zeros((1, 6)))


# --- connection factors -------------------------------------------------------------------------------------------

DX, DY, DZ = 30.0, 20.0, 10.0  # cell sizes of the anisotropic S and CPG boxes
K = np.array([100.0, 50.0, 10.0])
CENTRE = np.array([45.0, 30.0, 1015.0])  # of cell (1, 1, 1), global id 13


@pytest.mark.parametrize("axis", [0, 1, 2], ids=["x_axis", "y_axis", "z_axis"])
def test_aligned_limit_equals_struct_discretizer(axis):
    """A straight well through the centre of an anisotropic S cell along x, y or z: the CF equals
    StructDiscretizer.calc_well_index with skin, the WID its WID without skin (1e-13)."""
    res = struct(3, 3, 3, DX, DY, DZ, perm=K, start_z=1000.0)
    half = np.eye(3)[axis] * [DX, DY, DZ][axis] / 2
    traj = Trajectory.from_xyz([CENTRE - half, CENTRE + half])
    direction = ["x_axis", "y_axis", "z_axis"][axis]
    for skin in (0.0, 2.5):
        _, con, _ = build(res, traj, [Completion(0.0, 99.0, skin=skin)], thermal=True)
        legacy = res.discretizer.calc_well_index
        local, wi, wid = legacy(2, 2, 2, 0.2159, direction, skin)
        assert con["local"].tolist() == [local]
        assert con["cf"][0] == pytest.approx(wi, rel=1e-13)
        if skin == 0:
            assert con["wid"][0] == pytest.approx(wid, rel=1e-13)


def test_cpg_vertical_well_equals_cpg_reservoir():
    """A vertical well through a cell of an unrotated gen_cpg_grid: the CF equals CPG_Reservoir.calc_well_index
    (1e-6: the legacy code adds 1e-6 mD to every permeability)."""
    res = cpg(K, n=3, size=(DX, DY, DZ))
    traj = Trajectory.from_xyz([CENTRE - [0, 0, 5], CENTRE + [0, 0, 5]])
    _, con, _ = build(res, traj)
    local, wi, _ = res.calc_well_index(2, 2, 2, 0.2159, "z_axis")
    assert con["local"].tolist() == [local]
    assert con["cf"][0] == pytest.approx(wi, rel=1e-6)


def test_kh_identity():
    """|Kh|/L = sqrt(det K tᵀK⁻¹t) for a diagonal K and any direction t, and for a full k along a frame axis."""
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
    """CF of a piece dP, or of a group of pieces dP (m, 3), in a hexahedron (VTK nodes) with tensor K, in the moments
    frame of the U and M views."""
    f = cells_source(nodes, [range(8)]).frames(np.array([0]), "moments")
    R, D = _moment_frames(f["M"], K[None])
    k = R @ K @ R.transpose(0, 2, 1)
    return projection_cf(group_lengths(np.atleast_2d(dP) @ R[0].T, k[0]), k, D, rw)


def group_lengths(pieces, k):
    """Axis lengths of a group of pieces (m, 3) in the cell frame tensor k: the sum over its pieces."""
    return projection_lengths(pieces, np.broadcast_to(k, (len(pieces), 3, 3))).sum(0)


CORNERS = ((0, 0), (0, 30), (20, 30), (20, 0))  # (y, x) of the 30 x 20 x 10 box
BOX = np.array([(x, y, z) for z in (0.0, 10.0) for y, x in CORNERS])
Q = np.array([[2.0, 2.0, -1.0], [-1.0, 2.0, 2.0], [2.0, -1.0, 2.0]]) / 3  # a rotation


def test_rotated_box_cf_equals_axis_aligned():
    """A 30 x 20 x 10 box and K = diag(100, 50, 10) rotated together with the piece: the moments-frame CF equals the
    CF of the axis-aligned box (1e-12)."""
    dP = np.array([12.0, -5.0, 6.0])
    cf = projection_cf(np.abs(dP), np.diag(K), [30.0, 20.0, 10.0], 0.1)[0]
    assert moments_cf(BOX, np.diag(K), dP)[0] == pytest.approx(cf[0], rel=1e-12)
    rotated = moments_cf(BOX @ Q.T + 1000.0, Q @ np.diag(K) @ Q.T, Q @ dP)[0]
    assert rotated == pytest.approx(cf[0], rel=1e-12)


def tilt(deg):
    """Rotation by deg about x, applied to row vectors (points @ tilt(deg))."""
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    return np.array([[1, 0, 0], [0, c, s], [0, -s, c]])


def test_kh_is_frame_invariant(tmp_path):
    """A vertical well through U boxes (40 x 30 x 10 m) tilted about x by 0, 20 and 45 degrees in K = diag(100, 50,
    10): with the full frame tensor Kh/L = sqrt(det K tᵀK⁻¹t) = sqrt(100·50) in every frame (1e-12), and
    perm_axes='cell' warns at 45 degrees, where its choice of cell axes for PERMX, PERMY, PERMZ is arbitrary; a
    cube tilted by 45 degrees, whose degenerate frame diagonalizes k, and a box 1e-5 m longer, whose frame does
    not, give CFs within 0.5 % (r0 only)."""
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
    """A completion group sums the axis lengths of its pieces p (the sum rule): Kh = Σ Kh_p for collinear pieces with
    any tensor (1e-12), and sqrt(Σ Kh_p²) <= Kh <= Σ Kh_p for bent ones, which depend on the cell frame: the pieces
    (1, 0, 0) and (0, 0.1, 0) m in K = diag(100, 1, 1) (Kh_p = 1) have Kh = sqrt(2) in a 10 m cube rotated 45 degrees
    about z, whose degenerate moments frame takes K's axes, and 2 where its edges are 20 and 10 µm longer, so that
    the frame follows them."""

    def kh(pieces, k):  # of a group of pieces in the cell frame tensor k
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
    rz, cube = np.array([[c, c, 0], [-c, c, 0], [0, 0, 1]]), []  # points @ rz: 45°
    for e in (0.0, 1e-5):
        n, h = hex_rows([0.0, 10.0 + 2 * e], [0.0, 10.0 + e], [0.0, 10.0])
        cube.append(moments_cf(n[h[0]] @ rz, K, group)[1][0])
    np.testing.assert_allclose(cube, [2**0.5, 2.0], rtol=1e-12)


def cpg(perm, n=3, size=(10.0, 10.0, 10.0), angle=0.0, dip=0.0, shear=0.0, lean=0.0):
    """An initialized CPG_Reservoir of gen_cpg_grid from TVD 1000, its COORD sheared by x += shear·y and rotated by
    angle about the origin in map view, its pillars leaning by dy/dz = lean, its layers dipping by dip along y."""
    from darts.engines import timer_node
    from darts.reservoirs.cpg_reservoir import CPG_Reservoir
    from darts.tools.gen_cpg_grid import gen_cpg_grid

    g = gen_cpg_grid(n, n, n, *size, *perm, 0.2, start_z=1000.0)
    a, c = np.radians(angle), g["COORD"].reshape(-1, 2, 3)
    c[..., 0] += shear * c[..., 1]
    c[..., :2] = c[..., :2] @ np.array(
        [[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]]
    )
    c[:, 1, 1] += lean * (c[:, 1, 2] - c[:, 0, 2])
    y = np.repeat(np.arange(n + 1) * size[1], 2)[1:-1]  # y of the ZCORN rows
    z = g["ZCORN"].reshape(n, 2, 2 * n, 2 * n) + np.tan(np.radians(dip)) * y[:, None]
    g["ZCORN"] = z.ravel()
    timer = timer_node()
    timer.node["initialization"] = timer_node()
    res = CPG_Reservoir(timer, g)
    res.init_reservoir()
    return res


def tpfa_perm(res, cell, step, h=10.0):
    """tran·h/(A·c_D) with A = h² of the CPG TPFA link between a cell and its neighbour cell + step on a grid of
    h-cubes, mapped or sheared: the permeability it simulates along the link where the cell centres are h apart."""
    d = res.discretizer
    ids = np.array(d.get_one_way_tpfa_transmissibilities())
    m, p = np.array(d.cell_m)[ids], np.array(d.cell_p)[ids]
    pair = (m == cell) & (p == cell + step) | (m == cell + step) & (p == cell)
    return abs(np.array(d.flux_vals)[::2][ids][pair][0]) / (h * DARCY)


def tpfa_factors(perm, **kw):
    """cpg(perm, **kw), the factors by which perm scales the TPFA links of its cell 13 along I, J, K over K = 1, and
    the view's 'model' k of the cell."""
    res, iso = cpg(perm, **kw), cpg((1.0, 1.0, 1.0), **kw)
    seen = [tpfa_perm(res, 13, s) / tpfa_perm(iso, 13, s) for s in (1, 3, 9)]
    return res, seen, np.diag(mesh_view(res).cells([13])["k"][0])


def test_perm_axes_follow_the_discretizer():
    """(a) K = (100, 1, 1) on a grid rotated 45 degrees in map view: the CPG TPFA simulates 50.5 along I and J and 1
    along K, so the 'model' CF of a vertical well equals that of the unrotated grid with isotropic 50.5 (1e-12);
    (b) layers dipping θ = 10 degrees along J with vertical pillars and K = (100, 100, 1): tran·h/(A·c_D) = 100,
    100 cos²θ and 1 (the J centres are h/cos θ apart, so the TPFA is exact for flow along the dip), the 'model' CF
    of a well along strike equals the 'cell' CF and Kh/L = sqrt(100·1) (1e-12); (c) the moments frame of an
    axis-aligned 30 x 20 x 10 box with K = Rz45 diag(100, 1, 1) Rz45ᵀ and a vertical well: Kh_3/L = 10 = sqrt(det K
    tᵀK⁻¹t) (1e-13), unchanged by rotating box and K together (1e-12); (d) the shear x ← x + y with K = (100, 1, 1):
    the TPFA's I, J, K transmissibilities are 100, 1 and 1 times those with K = 1, as is the 'model' k, so a vertical
    well through a cell centre has the 'cell' CF and Kh/L = 10 (1e-12); (e) the 'model' k equals these factors
    (1e-12) on parallelepipeds sheared, rotated 30 degrees and dipping 10 degrees along J with leaning pillars,
    right- and left-handed; (f) pillars leaning down a 10 degree dip by dy/dz = 0.2 with K = (1, 100, 1) make the K
    factor negative: the TPFA zeroes those links, and the 'model' k_K is 0."""
    rotated, box = cpg((100.0, 1.0, 1.0), angle=45.0), cpg((50.5, 50.5, 1.0))
    for step, k in ((1, 50.5), (3, 50.5), (9, 1.0)):
        assert tpfa_perm(rotated, 13, step) == pytest.approx(k, rel=1e-12)
    z = np.array([[0.0, 0.0, 1010.0], [0.0, 0.0, 1020.0]])
    centre = np.array([15.0, 15.0, 0.0])  # of cell (1, 1, 1), and on the rotated grid:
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
    K45, t = Rz @ np.diag([100.0, 1.0, 1.0]) @ Rz.T, np.array([0.0, 0.0, 1.0])
    cf, kh, _, _ = moments_cf(BOX, K45, 10 * t)
    expected = np.sqrt(np.linalg.det(K45) * t @ np.linalg.inv(K45) @ t)
    assert kh[0] / 10 == pytest.approx(expected, rel=1e-13)
    assert kh[0] / 10 == pytest.approx(10.0, rel=1e-13)
    rotated = moments_cf(BOX @ Q.T, Q @ K45 @ Q.T, 10 * Q @ t)[0]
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


def test_guards():
    """r0 below 1.1 rw is raised to it and counted on the axes with length; a perforated cell without permeability
    keeps a record with WI 0 and warns once, a multiplier 0 does not warn; a tensor that is not finite, symmetric and
    positive semidefinite raises (also through the pipeline, naming the well and cell), a rotated singular one does
    not; ln(r0/rw) + skin <= 0 raises naming the well, cell and skin, only on axes with length; invalid completions
    and WIOptions raise; NTG in r0 (OPM) or only on Kh_3 (ResInsight), indexed by source cell through the
    pipeline."""
    cf, _, r0, n = projection_cf(
        [0, 0, 10.0], np.diag([10.0] * 3), [0.1, 0.1, 10.0], 0.1
    )
    assert n.tolist() == [1] and r0[0, 2] == 1.1 * 0.1
    assert cf[0] == pytest.approx(DARCY * 2 * np.pi * 10 * 10 / np.log(1.1), rel=1e-14)
    k, D = np.diag([100.0, 100.0, 10.0]), [2.0, 50.0, 1.0]
    cf, _, _, n = projection_cf([2.0, 0, 0], k, D, 0.108, skin=-1.0)  # ln(r0_2/rw) < 1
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
    eye = np.eye(3)  # 1.9 I - 0.9 has the eigenvalues -0.8, 1.9, 1.9
    bad = [-eye, 1.9 * eye - 0.9, eye + 0.5 * np.eye(3, k=1), np.diag([np.nan, 1, 1])]
    for k in bad + [np.diag([np.inf, 1, 1])]:
        with pytest.raises(ValueError, match="row 0: k is not finite, symmetric"):
            projection_cf([1.0, 0, 0], k, [10.0] * 3, 0.1)
    singular = Q @ np.diag([100.0, 50.0, 0.0]) @ Q.T  # 0 rounds to a tiny negative
    assert projection_cf([1.0, 2, 3], singular, [10.0] * 3, 0.1)[0] > 0
    neg = np.where(np.arange(27) == 13, -100.0, 100.0)
    res = struct(3, 3, 3, DX, DY, DZ, perm=(neg, neg, neg), start_z=1000.0)
    with pytest.raises(ValueError, match="well 'P', cell 13: k is not finite"):
        build(res, traj, name="P")
    actnum = np.where(np.arange(27) == 0, 0, 1)  # source ids differ from engine ids
    res = struct(3, 3, 3, DX, DY, DZ, perm=K, start_z=1000.0, actnum=actnum)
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
    k, D, L = (
        np.diag([100.0, 50.0, 10.0]),
        np.array([30.0, 20.0, 10.0]),
        [3.0, 4.0, 5.0],
    )
    kh = np.array([np.sqrt(500) * 3, np.sqrt(1000) * 4, np.sqrt(5000) * 5 * 0.5])
    for in_r0 in (True, False):
        cf = projection_cf(L, k, D, 0.1, ntg=0.5, ntg_in_r0=in_r0)[0][0]
        d3 = D[2] * (0.5 if in_r0 else 1.0)
        r0 = [
            peaceman(50, 10, 20, d3),
            peaceman(10, 100, d3, 30),
            peaceman(100, 50, 30, 20),
        ]
        expected = np.linalg.norm(DARCY * 2 * np.pi * kh / np.log(np.array(r0) / 0.1))
        assert cf == pytest.approx(expected, rel=1e-14)


def peaceman(ka, kb, da, db):
    """Peaceman's radius as StructDiscretizer.calc_well_index writes it."""
    root = np.sqrt(np.sqrt(kb / ka) * da**2 + np.sqrt(ka / kb) * db**2)
    return 0.28 * root / ((kb / ka) ** 0.25 + (ka / kb) ** 0.25)


def test_thermal_wid_radial_and_resistance():
    """The thermal WID per axis with R' and the 1.1 r_wb clamp; two orthogonal equal needles in one cell sum their
    WIDs (2 WID_0, not sqrt(2) WID_0); the radial CF and WID equal the legacy DFM default
    (calc_well_index_for_dfm_well) for R0 = rw; through an SR view they sum over completion groups with their own
    skin, multiplier and R'; radial_resistance of a layer stack; r_wb >= r_c raises."""
    D, L, lam, res = np.array([30.0, 20.0, 10.0]), np.array([3.0, 4.0, 5.0]), 2.5, 0.01
    r0 = np.maximum(0.14 * np.hypot(D[[1, 2, 0]], D[[2, 0, 1]]), 0.11)
    expected = np.linalg.norm(
        2 * np.pi * L / (np.log(r0 / 0.1) + 2 * np.pi * lam * res)
    )
    assert thermal_wid(L, D, 0.1, lam, res)[0] == pytest.approx(expected, rel=1e-14)
    cube = struct(3, 3, 3, 100.0, 100.0, 100.0, start_z=1000.0)
    traj = Trajectory.from_xyz([[125.0, 150, 1150], [175.0, 150, 1150]])
    traj.add_branch([[150.0, 150, 1150], [150.0, 200, 1150]])
    _, con, _ = build(cube, traj, [], thermal=True, segmentation="single")
    one = thermal_wid([50.0, 0, 0], [100.0] * 3, 0.2159 / 2)[0]
    assert con["cell"].tolist() == [13]
    assert con["wid"][0] == pytest.approx(2 * one, rel=1e-14)
    legacy = struct(3, 3, 3, DX, DY, DZ, perm=K, start_z=1000.0).discretizer
    _, wi, wid = legacy.calc_well_index_for_dfm_well(2, 2, 2, 0.2, "z_axis", skin=0)
    assert radial_cf(DZ, K[0], 0.1 + DX / 2, 0.1)[()] == pytest.approx(wi, rel=1e-13)
    assert radial_wid(DZ, 0.1 + DX / 2, 0.1)[()] == pytest.approx(wid, rel=1e-13)
    traj, res = Trajectory.from_xyz([[0, 0, 990.0], [0, 0, 1030.0]]), radial_reservoir()
    a = Completion(10.0, 15.0, skin=1.0, multiplier=2.0, thermal_resistance=0.01)
    comps = [a, Completion(15.0, 40.0, skin=0.5)]
    _, con, _ = build(res, traj, comps, diameter=0.2, thermal=True)
    lam, L = mesh_view(res).cells(con["cell"][:1])["lam"][0], np.array([5.0, 10, 10])
    cf, wid = radial_cf(L, [10.0, 20, 30], 0.6, 0.1, 0.5), radial_wid(L, 0.6, 0.1)
    cf[0] += 2 * radial_cf(5.0, 10.0, 0.6, 0.1, 1.0)  # layer 0 is half under a
    wid[0] += radial_wid(5.0, 0.6, 0.1, lam, 0.01)
    np.testing.assert_allclose(con["cf"], cf, rtol=1e-13)
    np.testing.assert_allclose(con["wid"], wid, rtol=1e-13)
    expected = np.log(1.1) / (2 * np.pi * 50) + np.log(0.15 / 0.11) / (2 * np.pi)
    assert radial_resistance([0.1, 0.11, 0.15], [50.0, 1.0]) == pytest.approx(expected)
    with pytest.raises(ValueError, match="ring-0 centre"):
        radial_wid(10.0, 0.09, 0.108)
    with pytest.raises(ValueError, match="ring-0 centre"):
        radial_cf(10.0, 10.0, 0.09, 0.108)


def radial_reservoir():
    """A StructRadialReservoir of three 10 m layers (centres 1005, 1015, 1025 m) with five 1 m rings from R0 = 0.1 m
    and radial permeabilities 10, 20, 30 mD."""
    import warnings

    from darts.engines import timer_node
    from darts.reservoirs.struct_radial_reservoir import StructRadialReservoir

    timer = timer_node()
    timer.node["initialization"] = timer_node()
    perm = np.array([10.0, 20, 30]), np.array([1.0, 2, 3])
    res = StructRadialReservoir(
        timer, 3, 1.0, 10.0, 0.2, *perm, nr=5, R0=0.1, R1=5.1, depth=1005.0
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res.init_reservoir()
    return res


def test_multipliers_once_and_shut_completions():
    """A 10 m cell split between completions (skin 0, multiplier 1) and (skin 5, multiplier 2): WI = CF_A + 2 CF_B
    (each multiplier once, on its own group); a shut completion with multiplier 2 keeps a SHUT record with WI 0 and
    cf_open = 2 CF; the QA skin of a partly completed record is that of its completion."""
    res = struct(2, 1, 1, 100.0, 100.0, 10.0, perm=(100.0,) * 3, start_z=1000.0)
    traj = Trajectory.from_xyz([[50, 50, 995.0], [50, 50, 1010.0]])  # MD 5-15 in it
    k, D, rw = np.diag([100.0] * 3), [100.0, 100.0, 10.0], 0.2159 / 2
    cf = lambda dz, skin: projection_cf([0, 0, dz], k, D, rw, skin)[0][0]
    b = Completion(10.0, 20.0, skin=5.0, multiplier=2.0)
    _, con, _ = build(res, traj, [Completion(0.0, 10.0), b])
    assert con["cf"][0] == pytest.approx(cf(5.0, 0) + 2 * cf(5.0, 5.0), rel=1e-14)
    _, con, _ = build(res, traj, [Completion(0.0, 20.0, open=False, multiplier=2.0)])
    assert con["kind"].tolist() == [SHUT] and con["cf"].tolist() == [0.0]
    assert con["cf_open"][0] == pytest.approx(2 * cf(10.0, 0), rel=1e-14)
    _, con, _ = build(res, traj, [Completion(13.0, 15.0, skin=5.0)])
    assert con["skin"].tolist() == [5.0]  # QA: the completion's, not diluted


def test_fracture_cf(tmp_path):
    """Two unit hexahedra with their shared face as a 1 mm fracture (k_f = a²/12): a normal crossing has the closed
    form c_D 2π k_f a/ln(0.14 sqrt(D_1² + D_2²)/rw), also as one record of a DFM well, whose CV face at x = 1 cuts
    its piece; a crossing at 60 degrees to the normal is a piece of length 2a, whose in-plane component a tan 60°
    adds the in-plane axis (1e-9); fracture_cf is the WI of the record, also where a completion end splits its
    piece. A DFM well along y in the fracture plane through 0.25 m CVs has a FRACTURE record on each of the 4 CVs of
    its 1 m in-plane piece, with a quarter of the piece's CF, or of fracture_cf."""
    nodes, hexes = hex_rows([0.0, 1.0, 2.0], [0.0, 1.0], [10.0, 11.0])
    blocks = [("hexahedron", hexes, [1, 1]), ("quad", [[4, 6, 7, 5]], [2])]
    write_msh(tmp_path / "frac.msh", nodes, blocks)
    tags = {"matrix": [1], "fracture": [2]}
    res = unstruct(tmp_path / "frac.msh", tags, frac_aper=1e-3)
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


@pytest.mark.parametrize("axis", [0, 1], ids=["x_axis", "y_axis"])
def test_cpg_horizontal_well_index(axis):
    """CPG_Reservoir.calc_well_index along x and y of an unrotated gen_cpg_grid box with anisotropic K takes the
    perforation length along the well, dx or dy: it equals StructDiscretizer.calc_well_index of the same box as S and
    the projection CF of a piece across the cell (1e-6: the legacy CPG code adds 1e-6 mD)."""
    res, direction = cpg(K, n=3, size=(DX, DY, DZ)), ["x_axis", "y_axis"][axis]
    local, wi, _ = res.calc_well_index(2, 2, 2, 0.2159, direction)
    box = struct(3, 3, 3, DX, DY, DZ, perm=K, start_z=1000.0).discretizer
    s_wi = box.calc_well_index(2, 2, 2, 0.2159, direction)[1]
    assert s_wi == pytest.approx(wi, rel=1e-6)
    half = np.eye(3)[axis] * [DX, DY, DZ][axis] / 2
    _, con, _ = build(res, Trajectory.from_xyz([CENTRE - half, CENTRE + half]))
    assert con["local"].tolist() == [local]
    assert con["cf"][0] == pytest.approx(wi, rel=1e-6)
