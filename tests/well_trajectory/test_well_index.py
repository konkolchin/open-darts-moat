"""
Unit tests of well indices: cell frames and sizes of the tracer sources (WellCellSource.frames, 'hex_ecl' and
'moments'), checked against independent numpy formulas and closed-form moments.
"""

import numpy as np
import pytest

from .conftest import cells_source, cpg_corners, make_source

W = pytest.importorskip("darts.discretizer").WellCellSource


def cell_dims(c):
    """OPM getCellDims (DX, DY, DZ), the ResInsight/OPM symmetric frame and the unit horizontal I/J directions
    from the 8 corners of a cell in CPG order (relative to its first corner, to keep rounding small)."""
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
    H = np.array([[*di[:2] / D[0], 0.0], [*dj[:2] / D[1], 0.0]])
    return D, R, H


def test_hex_ecl_sheared_rotated_cpg():
    """Inclined pillars, a 30 degree map rotation and dipping, uneven layers: sizes and frames equal the getCellDims
    formula and the symmetric frame from the corners; frames are orthonormal."""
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
        D, R, H = cell_dims(
            cpg_corners(
                coord, zcorn, nx, ny, cell % nx, cell // nx % ny, cell // (nx * ny)
            )
        )
        np.testing.assert_allclose(f['D'][cell], D, rtol=1e-14)
        np.testing.assert_allclose(f['R'][cell], R, rtol=0, atol=1e-14)
        np.testing.assert_allclose(f['H'][cell], H, rtol=0, atol=1e-14)
    np.testing.assert_allclose(
        f['R'] @ f['R'].transpose(0, 2, 1),
        np.broadcast_to(np.eye(3), f['R'].shape),
        atol=1e-14,
    )
    assert f['n_collapsed'] == 0


def test_hex_ecl_box_frame_and_sizes():
    """S boxes: the identity frame and exactly dx, dy, dz; the volume dx dy dz; a cell collapsed in I gets the
    identity frame and is counted; hex_ecl needs hexahedra."""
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
    np.testing.assert_array_equal(
        f['H'], np.broadcast_to([[1.0, 0, 0], [0, 1.0, 0]], (18, 2, 3))
    )
    np.testing.assert_allclose(f['V'], d.prod(axis=-1).ravel(), rtol=1e-14)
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
