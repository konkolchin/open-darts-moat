"""
Unit tests of the exact well tracer (darts.discretizer.WellCellSource, discretizer/src/mesh/well_trace.cpp).

Expected owners come from the half-open rule [lo, hi) per axis on tensor grids, from analytic geometry, or from
properties every owner must have (its closure contains the point), never from the tracer itself. The cell geometry
is the fan surface: every quadrilateral face is the 4 triangles around its corner mean.
"""

import itertools
import random
from fractions import Fraction as F

import numpy as np
import pytest

from darts.discretizer import WellCellSource as W

from .conftest import *

OUT, GAP, OVL, BND, DEG = W.OUTSIDE, W.GAP, W.OVERLAP, W.BOUNDARY, W.DEGENERATE


def half_open_owner(edges, p):
    """Tensor-grid cell holding p under the half-open rule [lo, hi) per axis; -1 outside."""
    pairs = zip(edges, p, strict=True)
    idx = [np.searchsorted(e, x, side='right') - 1 for e, x in pairs]
    if any(i < 0 or i >= len(e) - 1 for i, e in zip(idx, edges, strict=True)):
        return -1
    return idx[0] + (len(edges[0]) - 1) * (idx[1] + (len(edges[1]) - 1) * idx[2])


def merged(cells, t0, t1):
    """(cells, breakpoints) of rows with adjacent rows of one cell merged."""
    c, ts = [], [float(t0[0])]
    for cell, b in zip(cells, t1, strict=True):
        if c and c[-1] == cell:
            ts[-1] = float(b)
        else:
            c.append(int(cell))
            ts.append(float(b))
    return c, ts


def oracle(edges, p, q):
    """(cells, breakpoints) of the chord p -> q in a tensor grid: crossings of the grid planes, then the half-open
    owner of every midpoint."""
    p, q = np.asarray(p, float), np.asarray(q, float)
    ts = {0.0, 1.0}
    for a, e in enumerate(edges):
        if q[a] != p[a]:
            ts |= {t for t in (np.asarray(e) - p[a]) / (q[a] - p[a]) if 0 < t < 1}
    ts = sorted(ts)
    mid = [0.5 * (a + b) for a, b in itertools.pairwise(ts)]
    cells = [half_open_owner(edges, p + t * (q - p)) for t in mid]
    return merged(cells, ts[:-1], ts[1:])


def assert_pieces(r, cells, ts, tol=1e-12):
    """The traced rows of one chord, merged by cell, have these cells and breakpoints t."""
    got_cells, got_ts = merged(r['cell'], r['t0'], r['t1'])
    assert got_cells == list(cells)
    np.testing.assert_allclose(got_ts, ts, rtol=0, atol=tol)


def table(r):
    """Cells and flags of a trace as lists."""
    return list(r['cell']), list(r['flag'])


# --- box grids: analytic pieces ---------------------------------------------------------------------------------


@pytest.mark.parametrize('kind', ['box', 'cpg', 'hex'])
def test_box_grid_analytic(kind):
    """Vertical, diagonal across i/j/k, start and end inside cells, random chords; wholly outside; leaving and
    re-entering through a zero-length chord."""
    src, _ = make_source(kind, XE, YE, ZE)
    rng = np.random.default_rng(1)
    chords = [((50, 25, 1990), (50, 25, 2040)), (LO, HI)]
    chords += [((20, 0.5, 2005), (120, 30, 2020))]
    chords += [rng.uniform(LO, HI, (2, 3)) for _ in range(50)]
    for p, q in chords:
        assert_pieces(trace(src, [p, q]), *oracle((XE, YE, ZE), p, q))
    assert table(trace(src, [(-50, 25, 1990), (-10, 25, 2040)])) == ([-1], [OUT])
    # out through the side, a zero-length chord, back in: OUTSIDE, GAP between, OUTSIDE
    line = [(50, 25, 1990), (50, 25, 2015), (200, 25, 2015), (200, 25, 2015)]
    line += [(120, 25, 2025), (120, 25, 2040)]
    r = trace(src, line)
    assert 2 not in r['chord'], 'no row for the zero-length chord'
    length = np.linalg.norm(np.diff(line, axis=0), axis=1).sum()
    assert r['length'].sum() == pytest.approx(length, rel=1e-12)
    assert np.all(r['md1'][:-1] == r['md0'][1:]), 'MD is continuous'
    off = r['cell'] < 0
    assert list(r['flag'][off]) == [OUT] + [GAP] * (off.sum() - 2) + [OUT]


@pytest.mark.parametrize('kind', ['box', 'cpg', 'hex'])
def test_paths_on_faces_edges_and_pillars(kind):
    """Paths on an interior face, along a grid line and plane, along a pillar, through a vertex and through fan
    centres go to the +x/+y/+z side; along the outer bottom face to the cell above it."""
    src, _ = make_source(kind, XE, YE, ZE)
    chords = {
        'in the face x = 100': ((100, 0.2, 1995), (100, 0.7, 2035)),
        'along the line y = 1, z = 2010': ((-10, 1, 2010), (160, 1, 2010)),
        'in the plane z = 2010': ((-10, 0.5, 2010), (160, 30, 2010)),
        'along the pillar x = 100, y = 1': ((100, 1, 1990), (100, 1, 2040)),
        'through the vertex (100, 1, 2010)': ((90, 0.5, 2005), (110, 1.5, 2015)),
        'through I-face centres': ((-10, 0.5, 2005), (160, 0.5, 2005)),
        'through K-face centres': ((50, 0.5, 1990), (50, 0.5, 2040)),
    }
    for p, q in chords.values():
        r = trace(src, [p, q])
        assert_pieces(r, *oracle((XE, YE, ZE), p, q))
        assert r['stats']['n_degenerate'] == 0
    p, q, up = (-10, 25, 2030), (160, 30, 2030), (0, 0, -1e-9)
    r = trace(src, [p, q])
    assert_pieces(r, *oracle((XE, YE, ZE), np.add(p, up), np.add(q, up)), tol=1e-9)
    assert np.all(r['flag'][r['cell'] >= 0] == BND)


def test_cpg_beyond_pillar_ends_and_degenerate_pillar():
    """Inclined pillars x = (z - 10) / 2 with COORD ends at z = 5 and 15, ZCORN from 0 to 20 (corners extrapolated),
    and vertical right pillars given with zt == zb: a vertical chord at x = 3 leaves through the inclined face at z =
    16."""
    coord = [[-2.5, y, 5, 2.5, y, 15, 10, y, 0, 10, y, 0] for y in (0.0, 10.0)]
    zcorn = np.repeat([[0.0, 10.0], [10.0, 20.0]], 4, axis=1).ravel()
    src = W.corner_point(1, 1, 2, np.ravel(coord).astype(float), zcorn)
    r = trace(src, [(3, 5, -5), (3, 5, 25)])
    assert_pieces(r, [-1, 0, 1, -1], np.array([0, 5, 15, 21, 30]) / 30)


# --- boundary semantics: Simulation of Simplicity ---------------------------------------------------------------


def lattice(xs, ys, zs):
    """Every vertex, edge midpoint and face centre of a tensor grid."""
    mids = [{0.5 * (a + b) for a, b in itertools.pairwise(v)} for v in (xs, ys, zs)]
    axes = [sorted(set(v) | m) for v, m in zip((xs, ys, zs), mids, strict=True)]
    return np.array(list(itertools.product(*axes)))


def assert_owned(res, pts):
    """Every point has an owner, and the owner's closure contains the point."""
    assert np.all(res['cell'] >= 0), pts[res['cell'] < 0]
    ptr, closure = res['closure_ptr'], res['closure']
    for n, c in enumerate(res['cell']):
        assert c in closure[ptr[n] : ptr[n + 1]]


@pytest.mark.parametrize('grid', ['one cell', 'unequal'])
def test_lattice_points_box_and_fan_sources(grid):
    """Face centres, edge midpoints and vertices: owned everywhere, identically by the S box and the fan sources
    (CPG, hexahedra), with the half-open owner inside the grid."""
    edges = ([0.0, 1.0],) * 3 if grid == 'one cell' else (XE, YE, ZE)
    pts = lattice(*edges)
    owners = {k: make_source(k, *edges)[0].locate(pts) for k in ('box', 'cpg', 'hex')}
    for res in owners.values():
        assert_owned(res, pts)
        np.testing.assert_array_equal(res['cell'], owners['box']['cell'])
        np.testing.assert_array_equal(res['flag'], owners['box']['flag'])
    inside = [(p > e[0]) & (p < e[-1]) for p, e in zip(pts.T, edges, strict=True)]
    inner = np.all(inside, 0)
    expected = [half_open_owner(edges, p) for p in pts[inner]]
    np.testing.assert_array_equal(owners['box']['cell'][inner], expected)


def rotated_hexes(xs, ys, zs, rot):
    """Hexahedra of a tensor grid with the rotation rot applied to their nodes."""
    nodes, rows = hex_rows(xs, ys, zs)
    return cells_source(np.array([rot(p) for p in nodes]), rows)


def exact(m):
    """Rotation by the rational matrix m (Fractions), asserting that the results are exact."""

    def rot(p):
        out = [sum(m[r][k] * F(float(p[k])) for k in range(3)) for r in range(3)]
        assert all(F(float(v)) == v for v in out), 'rotated point not exact'
        return tuple(float(v) for v in out)

    return rot


def quaternion_rotation(w, x, y, z):
    """The rational rotation of the integer quaternion (w, x, y, z), and its |q|^2."""
    s = w * w + x * x + y * y + z * z
    m = [
        [w * w + x * x - y * y - z * z, 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), w * w - x * x + y * y - z * z, 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), w * w - x * x - y * y + z * z],
    ]
    return exact([[F(v, s) for v in row] for row in m]), s


def test_lattice_points_rotated_grids():
    """A 2x2x2 part of the unequal grid rotated about z by atan(3/4), and 40 random rational 3-D rotations (integer
    quaternions) of an integer grid: every vertex, edge and face point is owned, except outer corners of the 3-D
    rotations (never midpoints of a chord)."""
    xs, ys, zs = [0.0, 100.0, 110.0], [0.0, 10.0, 50.0], [2000.0, 2010.0, 2012.0]
    rot = exact([[F(4, 5), F(-3, 5), 0], [F(3, 5), F(4, 5), 0], [0, 0, 1]])
    pts = np.array([rot(p) for p in lattice(xs, ys, zs)])
    assert_owned(rotated_hexes(xs, ys, zs, rot).locate(pts), pts)
    rng, n = random.Random(3), 0
    while n < 40:
        q = [rng.randint(-4, 4) for _ in range(4)]
        if sum(v != 0 for v in q) < 3:
            continue
        n += 1
        rot, s = quaternion_rotation(*q)
        e3 = ([0, 2, 3], [0, 1, 5], [0, 4, 6])
        xs, ys, zs = ([2.0 * s * v for v in e] for e in e3)
        local = lattice(xs, ys, zs)
        ends = [np.isin(local[:, a], (e[0], e[-1])) for a, e in enumerate((xs, ys, zs))]
        pts = np.array([rot(p) for p in local[~np.all(ends, axis=0)]])
        assert_owned(rotated_hexes(xs, ys, zs, rot).locate(pts), pts)


def test_chords_in_tilted_outer_face_and_edge():
    """Chords exactly in a tilted outer face, and along a tilted outer edge, of a rationally rotated cube, past its
    boundary (breakpoints at non-dyadic t): the part on the cube closure is owned with BOUNDARY and has its exact
    length."""
    m = [[2, 2, -1], [-1, 2, 2], [2, -1, 2]]
    rot = exact([[F(v, 3) for v in row] for row in m])
    src = rotated_hexes([0.0, 6.0], [0.0, 6.0], [0.0, 6.0], rot)
    rng = random.Random(11)
    for trial in range(200):
        r3 = lambda lo, hi: 3 * rng.randint(lo, hi)
        if trial % 2:  # in the local face x = 0, from inside to beyond its far edges
            a, b = (0, r3(1, 5), r3(1, 5)), (0, r3(7, 40), r3(-20, 26))
        else:  # along the local edge x = y = 0, beyond its end
            a, b = (0, 0, r3(1, 5)), (0, 0, r3(3, 40))
        t0, t1 = F(0), F(1)  # the local segment clipped to the face square [0, 6]^2
        for k, (lim, sg) in itertools.product((1, 2), ((0, 1), (6, -1))):
            num, den = sg * (a[k] - lim), sg * (b[k] - a[k])
            if den > 0:
                t0 = max(t0, F(-num, den))
            elif den < 0:
                t1 = min(t1, F(-num, den))
        length = max(float(t1 - t0), 0.0) * float(np.linalg.norm(np.subtract(b, a)))
        r = trace(src, [rot(a), rot(b)])
        own = r['cell'] == 0
        assert r['length'][own].sum() == pytest.approx(length, rel=1e-12, abs=1e-12)
        assert np.all(r['flag'][own] == BND) and r['stats']['n_degenerate'] == 0


def test_chords_in_faces_containing_the_first_ray():
    """Chords lying exactly in a layer boundary that dips along J (z = 10 + y / 2, vertical pillars) contain e_x, the
    first ray's direction, so the eps^2 (+y) term decides: the perturbed point lies above the boundary, in layer 0,
    whatever the survey stations (rounded midpoints lie off the plane). Likewise chords along a pillar inclined in y
    only (y = y_j + z / 2) belong to column (1, 1)."""
    ye = np.arange(5) * 10.0
    top = np.array([[[ye[j] / 2] * 2 + [ye[j + 1] / 2] * 2] for j in range(4)])
    src = cpg_source([0.0, 10.0], ye, [top, top + 10], [top + 10, top + 20])
    rng = np.random.default_rng(1)
    dyadic = lambda lo, hi: np.round(rng.uniform(lo, hi, 2) * 2**20) / 2**20
    for _ in range(100):  # owners: the half-open rule on the (x, y) footprint, layer 0
        (x0, x1), (y0, y1) = dyadic(-5, 15), dyadic(-5, 45)
        r = trace(src, [(x0, y0, 10 + y0 / 2), (x1, y1, 10 + y1 / 2)])
        assert_pieces(r, *oracle(([0, 10], ye, [-1, 1]), (x0, y0, 0), (x1, y1, 0)))
        assert np.all(r['flag'][r['cell'] >= 0] == BND)
    x, ys = 6.706063270568848, [-3.0, 22.72574806213379, 36.52204132080078, 39.0]
    for stations in (ys[::3], ys):
        r = trace(src, [(x, y, 10 + y / 2) for y in stations])
        own = r['cell'][r['cell'] >= 0]
        assert list(dict.fromkeys(own)) == [0, 1, 2, 3]
    coord = [[x, y, 0, x, y + 32, 64] for y in (0, 10, 20) for x in (0, 10, 20)]
    layers = lambda z: np.reshape(z, (3, 1, 1, 1)) * np.ones((1, 2, 2, 4))
    src = cpg_source(None, None, layers((0, 7, 13)), layers((7, 13, 30)), coord=coord)
    for _ in range(50):
        z0, z1 = np.sort(dyadic(-5, 35))
        r = trace(src, [(10, 10 + z0 / 2, z0), (10, 10 + z1 / 2, z1)])
        own = r['cell'] >= 0
        assert np.all(r['cell'][own] % 4 == 3) and np.all(r['flag'][own] == BND)
        in_grid = max(min(z1, 30) - max(z0, 0), 0) * 1.25**0.5
        assert r['length'][own].sum() == pytest.approx(in_grid, rel=1e-12, abs=1e-12)


@pytest.mark.parametrize('kind', ['box', 'hex'])
def test_zero_thickness_box(kind):
    """A zero-thickness cell contains no perturbed point in either source: in a column, its depth goes to the cell
    below; alone, a point on it is DEGENERATE."""
    src, _ = make_source(kind, [0.0, 1.0], [0.0, 1.0], [0.0, 1.0, 1.0, 2.0])
    assert 1 not in trace(src, [(0.5, 0.5, -1), (0.5, 0.5, 3)])['cell']
    point = np.array([[0.5, 0.5, 1.0]])
    assert list(src.locate(point)['cell']) == [2]
    alone, _ = make_source(kind, [0.0, 1.0], [0.0, 1.0], [1.0, 1.0])
    assert table(alone.locate(point)) == ([-1], [DEG])


@pytest.mark.parametrize('kind', ['box', 'cpg'])
def test_spe1_corner_wells(kind):
    """Vertical wells through the 4 outer corner pillars of the SPE1 grid (10 x 10 x 3 cells of 1000 ft): columns
    (0, 0), (9, 9), (0, 9), (9, 0) in every layer."""
    edges = np.arange(11) * 1000.0
    src, _ = make_source(kind, edges, edges, [8325.0, 8345.0, 8375.0, 8425.0])
    for i, j in [(0, 0), (9, 9), (0, 9), (9, 0)]:
        x, y = 1e4 * (i > 0), 1e4 * (j > 0)
        r = trace(src, [(x, y, 8300), (x, y, 8450)])
        assert list(r['cell'][1:-1]) == [i + 10 * j + 100 * k for k in range(3)]
        assert np.all(r['flag'][1:-1] == BND) and r['stats']['n_degenerate'] == 0


@pytest.mark.parametrize('kind', ['box', 'hex'])
@pytest.mark.parametrize('k', [1, 2])
def test_thin_layers(kind, k):
    """A path between a 1 m and a 2^-30 m layer (k = 1), and between two 2^-30 m layers (k = 2): the +z cell k."""
    layers = [0.0, 1.0, 1 + 2**-30] + ([1 + 2**-29] if k == 2 else []) + [2.0]
    src, _ = make_source(kind, [0.0, 1.0], [0.0, 1.0], layers)
    r = trace(src, [(-1, 0.5, layers[k]), (2, 0.5, layers[k])])
    assert table(r) == ([-1, k, -1], [OUT, BND, OUT])


def test_cube_on_thin_slab():
    """A 1 m cube resting on a 1 km x 10 um cell: a path on the shared face belongs to the slab, the +z cell."""
    cube = hex_rows([0.0, 1.0], [0.0, 1.0], [0.0, 1.0])
    slab = hex_rows([-500.0, 500.0], [-500.0, 500.0], [1.0, 1.0 + 1e-5])
    src = cells_source(np.concatenate([cube[0], slab[0]]), [cube[1][0], slab[1][0] + 8])
    assert table(trace(src, [(0.2, 0.3, 1.0), (0.7, 0.6, 1.0)])) == ([1], [BND])


def test_acute_outer_edge_is_degenerate():
    """An outer edge with an interior angle of atan(1/2), from a cube sheared by x += 2 z and rotated and scaled by
    the integer quaternion (-3, -3, -3, -2), hit exactly: no perturbation resolves it, so the interval is DEGENERATE,
    and the trace names the cell whose closure holds it (the rounded midpoint of the interval lies off the edge)."""
    corners = [(0, 0, 0), (10, 60, -12), (22, 70, 48), (12, 10, 60)]
    corners += [(80, 108, -34), (90, 168, -46), (102, 178, 14), (92, 118, 26)]
    src = cells_source(np.array(corners, float), [range(8)])
    edge = np.array([12.0, 10.0, 60.0])  # edge (0, 3) from the origin
    r = trace(src, [-edge, 4 * edge])
    assert table(r) == ([-1, -1, -1], [OUT, DEG, OUT])
    assert r['stats']['n_degenerate'] == 1
    assert list(r['deg_row']) == [1] and list(r['deg_cell']) == [0]
    res = src.locate(np.array([[6.0, 5.0, 30.0]]))
    assert list(res['flag']) == [DEG] and list(res['closure']) == [0]


# --- corner-point geometry --------------------------------------------------------------------------------------


def cpg_source(xe, ye, tops, bottoms, coord=None, active=None):
    """Corner-point source from per-cell corner depths tops[k][j][i], bottoms[k][j][i] (4 values in CPG corner order
    (i, j), (i + 1, j), (i, j + 1), (i + 1, j + 1)); vertical pillars unless coord is given."""
    tops, bottoms = np.asarray(tops, float), np.asarray(bottoms, float)
    nz, ny, nx = tops.shape[:3]
    if coord is None:
        x, y = np.meshgrid(xe, ye)
        lo, hi = min(tops.min(), bottoms.min()), max(tops.max(), bottoms.max())
        coord = np.stack([x, y, 0 * x + lo, x, y, 0 * x + hi], axis=-1)
    z = np.stack([tops, bottoms], axis=1).reshape(nz, 2, ny, nx, 2, 2)
    zcorn = z.transpose(0, 1, 2, 4, 3, 5).ravel()
    src = W.corner_point(nx, ny, nz, np.ravel(coord).astype(float), zcorn)
    if active is not None:
        src.set_active(np.array(active, np.uint8))
    return src


def flat(*depths):
    """One 1 x 1 layer per depth, its 4 corners at that depth."""
    return [[[[d] * 4]] for d in depths]


def column_source(tops, bottoms, active=None):
    """A 1 x 1 column of flat layers."""
    return cpg_source(
        [0.0, 1.0], [0.0, 1.0], flat(*tops), flat(*bottoms), active=active
    )


def test_cpg_inclined_pillars():
    """Uniformly inclined pillars x = x_i + z / 2 (planar faces): a vertical chord at x = 12 crosses the I-face x = 10
    + z / 2 at z = 4."""
    coord = [[x, y, 0, x + 10, y, 20] for y in (0, 10) for x in (0, 10, 20)]
    tops = [[[[0.0] * 4, [0.0] * 4]], [[[10.0] * 4, [10.0] * 4]]]
    src = cpg_source(None, None, tops, np.add(tops, 10.0), coord=coord)
    r = trace(src, [(12, 5, -5), (12, 5, 25)])
    assert_pieces(r, [-1, 1, 0, 2, -1], np.array([0, 5, 9, 15, 25, 30]) / 30)


def test_cpg_faulted_column_pair():
    """Two columns, the right one thrown down by 3: a horizontal chord at z = 11.5 is in layer 1 left of the fault and
    in layer 0 right of it."""
    tops = [[[[0.0] * 4, [3.0] * 4]], [[[10.0] * 4, [13.0] * 4]]]
    src = cpg_source([0.0, 10.0, 20.0], [0.0, 10.0], tops, np.add(tops, 10.0))
    r = trace(src, [(-5, 5, 11.5), (25, 5, 11.5)])
    assert_pieces(r, [-1, 2, 1, -1], np.array([0, 5, 15, 25, 30]) / 30)


# fmt: off
LAYER_CASES = {  # tops, bottoms, active; then the pieces of a vertical chord: cells, flags, depths
    'pinched layer: no piece': ((0, 10, 10), (10, 10, 20), None,
                                [-1, 0, 2, -1], [OUT, 0, 0, OUT], [-5, 0, 10, 20, 35]),
    'layer gap': ((0, 12), (10, 20), None,
                  [-1, 0, -1, 1, -1], [OUT, 0, GAP, 0, OUT], [-5, 0, 10, 12, 20, 35]),
    'inactive ride-through': ((0, 10, 20), (10, 20, 30), (1, 0, 1),
                              [-1, 0, 1, 2, -1], [OUT, 0, 0, 0, OUT], [-5, 0, 10, 20, 30, 35]),
    'inverted layer: lowest id': ((0, 15, 10), (10, 5, 20), None,
                                  [-1, 0, 0, 1, 2, -1], [OUT, 0, OVL, OVL, 0, OUT],
                                  [-5, 0, 5, 10, 15, 20, 35]),
    'inverted layer: active first': ((0, 15, 10), (10, 5, 20), (0, 1, 1),
                                     [-1, 0, 1, 2, -1], [OUT, 0, OVL, 0, OUT], [-5, 0, 5, 15, 20, 35]),
    'reversed layer (top 20, bottom 10)': ((0, 20, 20), (10, 10, 30), None,
                                           [-1, 0, 1, 2, -1], [OUT, 0, 0, 0, OUT],
                                           [-5, 0, 10, 20, 30, 35]),
    'non-monotone envelopes (scan)': ((0, 3, 20), (20, 5, 30), None,
                                      [-1, 0, 0, 0, 2, -1], [OUT, 0, OVL, 0, 0, OUT],
                                      [-5, 0, 3, 5, 20, 30, 35]),
}
# fmt: on


@pytest.mark.parametrize('case', LAYER_CASES)
def test_cpg_layer_cases(case):
    """A vertical chord through a 1 x 1 column: pieces, flags (OVERLAP: the first active cell, then the lowest id)
    and depths; MD continuous through inactive cells."""
    tops, bottoms, active, cells, flags, z = LAYER_CASES[case]
    r = trace(column_source(tops, bottoms, active), [(0.5, 0.5, -5), (0.5, 0.5, 35)])
    assert table(r) == (cells, flags)
    np.testing.assert_allclose(np.r_[r['md0'], r['md1'][-1]] - 5, z, rtol=0, atol=1e-12)


@pytest.mark.parametrize(
    'tops, bottoms, z, cell',
    [((0, 20, 20), (10, 10, 30), 15, 1), ((0, 3, 20), (20, 5, 30), 10, 0)],
    ids=['reversed layer', 'non-monotone hi_k (a bisection finds no layer)'],
)
def test_cpg_horizontal_chord_owner(tops, bottoms, z, cell):
    """Horizontal chords: at z = 15 in the reversed layer (top 20, bottom 10); at z = 10 in layer 0 of a column with
    hi_k = 20, 5, 30 (the linear scan)."""
    r = trace(column_source(tops, bottoms), [(-0.5, 0.5, z), (1.5, 0.5, z)])
    assert table(r) == ([-1, cell, -1], [OUT, 0, OUT])


def test_cpg_inverted_pillar():
    """One inverted pillar in a monotone column (L0 top (0, 0, 0, 12), bottom (10, 10, 10, 8); L1 below): on the
    chord y = 0.9, z = 10.25 the fan triangle z = 6 (x - 1) + 12 y of L0's top puts L0 over L1 from x = 109/120 on:
    OVERLAP, L0 kept."""
    tops = [[[[0, 0, 0, 12]]], [[[10, 10, 10, 8]]]]
    src = cpg_source([0.0, 1.0], [0.0, 1.0], tops, [[[[10, 10, 10, 8]]], [[[20] * 4]]])
    r = trace(src, [(-0.5, 0.9, 10.25), (1.5, 0.9, 10.25)])
    assert table(r) == ([-1, 1, 0, -1], [OUT, 0, OVL, OUT])
    np.testing.assert_allclose(r['p0'][2, 0], 109 / 120, rtol=0, atol=1e-12)
    np.testing.assert_allclose(r['p1'][2, 0], 1.0, rtol=0, atol=1e-12)


def test_cpg_bow_tie_face():
    """One cell with an inverted corner at pillar (22, 0) (top 16 below bottom 12): its +I face x = 22 is a bow-tie
    quad. A chord in that plane is on the face over [0.6, 0.8], crosses its bottom edge into a part of the plane on
    the cell's closure that no perturbation resolves (DEGENERATE), and leaves the closure at t = 93/115 across a fan
    spoke, which only chord-coplanar triangles share."""
    src = cpg_source(
        [6.0, 22.0], [0.0, 12.0], [[[[12, 16, 12, 13]]]], [[[[16, 12, 16, 16]]]]
    )
    r = trace(src, [(22, 21, 7), (22, 6, 17)])
    assert table(r) == ([-1, 0, -1, -1], [OUT, BND, DEG, OUT])
    np.testing.assert_allclose(r['t1'], [0.6, 0.8, 93 / 115, 1], rtol=0, atol=1e-14)
    assert list(r['deg_row']) == [2] and list(r['deg_cell']) == [0]


def test_cpg_left_handed_grid():
    """J running towards -y: row j = 0 at y in [10, 20], j = 1 at y in [0, 10]."""
    one = [[[0.0] * 4], [[0.0] * 4]]
    src = cpg_source([0.0, 10.0], [20.0, 10.0, 0.0], [one], np.add([one], 10.0))
    r = trace(src, [(5, -5, 5), (5, 25, 5)])
    assert_pieces(r, [-1, 1, 0, -1], np.array([0, 5, 15, 25, 30]) / 30)


def test_cpg_wedge_and_pinched_cell():
    """A wedge pinched along y = 0: exactly INSIDE and OUTSIDE off its surface, its pinched edge on its closure; a
    fully pinched cell owns nothing off its face (its depth goes to the cell below)."""
    wedge = cpg_source([0.0, 1.0], [0.0, 1.0], flat(0), [[[[0, 0, 10, 10]]]])
    res = wedge.locate(np.array([[0.5, 0.5, 2.5], [0.5, 0.5, 6.0], [0.5, 0.0, 0.0]]))
    assert table(res) == ([0, -1, 0], [0, OUT, BND])
    pinched = column_source((0, 10, 10), (10, 10, 20))
    assert list(pinched.locate(np.array([[0.3, 0.6, 10.0]]))['cell']) == [2]


def test_fan_contract():
    """Top corners on z = x y: a vertical chord at (1/4, 1/4) enters at z = 1/8 on the fan, not at z = 1/16 on the
    bilinear face."""
    src = cpg_source([0.0, 1.0], [0.0, 1.0], [[[[0, 0, 0, 1]]]], flat(2))
    r = trace(src, [(0.25, 0.25, -1), (0.25, 0.25, 3)])
    assert list(r['cell']) == [-1, 0, -1]
    np.testing.assert_allclose(r['p0'][1, 2], 0.125, rtol=0, atol=1e-12)


# --- one box three ways, invariances, conservation --------------------------------------------------------------


def test_one_box_three_ways(tmp_path):
    """The unequal grid as S box, as CPG (gen_cpg_grid) and as hexahedra, 6 tetrahedra and prisms per box, written
    and read back with meshio: identical interval tables (split cells mapped to their hexahedra) to 1e-9 m."""
    from darts.tools.gen_cpg_grid import gen_cpg_grid

    g = gen_cpg_grid(3, 2, 3, *map(np.diff, (XE, YE, ZE)), 1, 1, 1, 0.2, start_z=ZE[0])
    sources = [make_source('box', XE, YE, ZE)]
    sources += [(W.corner_point(3, 2, 3, g['COORD'], g['ZCORN']), np.arange(18))]
    sources += [make_source(k, XE, YE, ZE, tmp_path) for k in ('hex', 'tet', 'prism')]
    rng = np.random.default_rng(7)
    for _ in range(100):
        p, q = rng.uniform(LO, HI, (2, 3))
        tables = []
        for src, parent in sources:
            r = trace(src, [p, q])
            cells = np.where(r['cell'] >= 0, parent[r['cell']], -1)
            tables.append(merged(cells, r['t0'], r['t1']))
        ref = np.multiply(tables[0][1], np.linalg.norm(q - p))
        for cells, ts in tables[1:]:
            assert cells == tables[0][0]
            got = np.multiply(ts, np.linalg.norm(q - p))
            np.testing.assert_allclose(got, ref, atol=1e-9)


def random_wells(rng, lo, hi, n, n_pts=6):
    """n random polylines of n_pts points starting in (and slightly around) the box [lo, hi]."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    start = rng.uniform(lo - 0.1 * (hi - lo), hi, (n, 1, 3))
    steps = rng.normal(0, 0.15, (n, n_pts - 1, 3)) * (hi - lo)
    return list(np.cumsum(np.concatenate([start, steps], axis=1), axis=1))


def test_invariance_shift_permutation_threads():
    """UTM shift (6.7e6, 4.5e5, 0): identical cells and flags, piece ends to 1e-9 of the chord; a row permutation of
    a polyhedral source: identical tables; 1 vs 8 threads: bitwise."""
    nodes, rows = hex_rows(XE, YE, ZE)
    tets = np.concatenate([rows[:, t] for t in TETS])
    rng = np.random.default_rng(5)
    wells = random_wells(rng, [0, 0, 2000], [150, 50, 2030], 30)
    base = trace(cells_source(nodes, tets), *wells)
    shift = np.array([6.7e6, 4.5e5, 0.0])
    moved = trace(cells_source(nodes + shift, tets), *[w + shift for w in wells])
    assert table(moved) == table(base)
    for key in ('t0', 't1'):  # chord fractions: errors relative to the chord length
        np.testing.assert_allclose(moved[key], base[key], rtol=0, atol=1e-9)
    perm = rng.permutation(len(tets))
    permuted = trace(cells_source(nodes, tets[perm]), *wells)
    cells = np.where(permuted['cell'] >= 0, perm[permuted['cell']], -1)
    np.testing.assert_array_equal(cells, base['cell'])
    np.testing.assert_array_equal(permuted['t0'], base['t0'])
    src, _ = make_source('cpg', XE, YE, ZE)
    one, eight = trace(src, *wells, n_threads=1), trace(src, *wells, n_threads=8)
    for key in ('branch', 'chord', 'cell', 't0', 't1', 'flag'):
        assert one[key].tobytes() == eight[key].tobytes(), key


def test_conservation():
    """On a faulted corner-point grid with inclined, perturbed pillars: piece lengths sum to the polyline length, and
    in the hex_ecl frame of each cell the components of a piece keep its length (L1^2 + L2^2 + L3^2 = |dP|^2)."""
    nx, ny, nz = 6, 5, 4
    rng = np.random.default_rng(2)
    x, y = np.meshgrid(np.arange(nx + 1) * 10.0, np.arange(ny + 1) * 8.0)
    jitter = rng.uniform(-2, 2, x.shape), rng.uniform(-2, 2, x.shape)
    top = np.stack([x + jitter[0], y + jitter[1], 0 * x], -1)
    coord = np.concatenate([top, top + [6.0, -3.0, 40.0]], axis=-1)
    depth = np.sort(rng.uniform(0, 40, (nz + 1, 2 * ny, 2 * nx)), axis=0)
    zcorn = np.stack([depth[:-1], depth[1:]], axis=1)
    src = W.corner_point(nx, ny, nz, coord.ravel(), zcorn.ravel())
    wells = random_wells(np.random.default_rng(4), [0, 0, 0], [60, 40, 40], 20)
    r = trace(src, *wells)
    for b, w in enumerate(wells):
        length = np.linalg.norm(np.diff(w, axis=0), axis=1).sum()
        assert r['length'][r['branch'] == b].sum() == pytest.approx(length, rel=1e-12)
    own = r['cell'] >= 0
    R = src.frames(r['cell'][own], 'hex_ecl')['R']
    L = np.einsum('nij,nj->ni', R, r['p1'][own] - r['p0'][own])
    np.testing.assert_allclose((L**2).sum(axis=1), r['length'][own] ** 2, rtol=1e-12)


# --- exact predicates -------------------------------------------------------------------------------------------


def exact_sign(v):
    return (v > 0) - (v < 0)


def test_predicates_one_ulp_perturbations():
    """Kettner et al. (2008): points one ulp apart near the line through (12, 12) and (24, 24), where the plain double
    determinant gets signs wrong, and points 2^-49 off the plane z = 12: the predicates match exact rationals."""
    u, wrong = 2.0**-53, 0
    q, r = (12.0, 12.0), (24.0, 24.0)
    for i, j in itertools.product(range(64), repeat=2):
        p = (0.5 + i * u, 0.5 + j * u)
        dq = [F(v) - F(w) for v, w in zip(q, p, strict=True)]
        dr = [F(v) - F(w) for v, w in zip(r, p, strict=True)]
        sign = exact_sign(dq[0] * dr[1] - dq[1] * dr[0])
        naive = (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])
        assert W.orient2d(p, q, r) == sign
        wrong += np.sign(naive) != sign
    assert wrong > 0, 'the set must defeat the plain determinant'
    a, b, c = (12.0, 12.0, 12.0), (24.0, 0.0, 12.0), (0.0, 24.0, 12.0)
    for i, j in itertools.product(range(-8, 9), repeat=2):
        d = (12.0 + i * 2.0**-49, 12.0 + j * 2.0**-49, 12.0 + (i - j) * 2.0**-49)
        # rows a - d, b - d, c - d
        m = [[F(v[k]) - F(d[k]) for k in range(3)] for v in (a, b, c)]
        det = m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        det -= m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        det += m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
        assert W.orient3d(a, b, c, d) == exact_sign(det)


# --- complexity counters ----------------------------------------------------------------------------------------


def test_complexity_counters():
    """A 1e5-cell dipping corner-point grid with 50 wells, a 1e5-cell tetrahedral mesh with 20 wells, and a mesh
    refined 30-fold in its core (10 m cells in an 8 km domain) with 1000 short chords in the core: few index items
    met and candidates per piece, no fallback or unresolved interval, an index of at most 24 B per tetrahedron."""
    nx, ny, nz = 50, 50, 40
    x, y = np.meshgrid(np.arange(nx + 1) * 20.0, np.arange(ny + 1) * 20.0)
    coord = np.stack([x, y, 0 * x, x, y, 0 * x + 400], axis=-1)
    xc = np.repeat(np.arange(nx) * 20.0, 2) + np.tile([0, 20.0], nx)  # ZCORN columns' x
    depth = 1000 + 2.0 * np.arange(nz + 1)[:, None, None] + 0.1 * xc
    depth = depth + np.zeros((1, 2 * ny, 1))
    zcorn = np.stack([depth[:-1], depth[1:]], axis=1)
    src = W.corner_point(nx, ny, nz, coord.ravel(), zcorn.ravel())
    rng = np.random.default_rng(9)
    stations = [(100, 900, 900), (100, 900, 1150), (0, 1000, 1100)]  # x, y range and z
    wells = [[(*rng.uniform(a, b, 2), z) for a, b, z in stations] for _ in range(50)]
    r = trace(src, *wells)
    st = r['stats']
    assert st['n_items'] == nx * ny
    assert max(st['n_gathered'], st['n_candidates']) <= 30 * len(r['cell'])
    assert st['n_fallback'] == st['n_degenerate'] == 0
    nodes, rows = hex_rows(*(np.linspace(0, 1000, n + 1) for n in (26, 26, 25)))
    tets = np.concatenate([rows[:, t] for t in TETS])
    r = trace(cells_source(nodes, tets), *random_wells(rng, [0] * 3, [1000] * 3, 20))
    st = r['stats']
    assert len(tets) > 1e5
    assert max(st['n_gathered'], st['n_candidates']) <= 20 * len(r['cell'])
    assert st['n_fallback'] == st['n_degenerate'] == 0
    assert st['index_bytes'] <= 24 * st['n_items']
    d = 10.0 * 1.5 ** np.arange(1, 13)
    e = np.r_[-np.cumsum(d)[::-1], np.arange(31) * 10.0, 300 + np.cumsum(d)]
    nodes, rows = hex_rows(e, e, np.linspace(0, 50, 6))
    p = np.column_stack([rng.uniform(20, 280, (1000, 2)), rng.uniform(5, 45, 1000)])
    a = rng.uniform(0, 2 * np.pi, 1000)
    q = p + 10 * np.column_stack([np.cos(a), np.sin(a), 0.1 + 0 * a])
    r = trace(cells_source(nodes, rows), *zip(p, q, strict=True))
    assert r['stats']['n_gathered'] <= 20 * len(r['cell'])


# --- fracture prisms --------------------------------------------------------------------------------------------

A = 1e-3  # aperture [m]


def tiles(n):
    """n unit squares in the plane x = 0.5, side by side along y, ids 10, 11, ..."""
    nodes = np.array([(0.5, y, z) for y in range(n + 1) for z in (0.0, 1.0)])
    quads = [(2 * k, 2 * k + 2, 2 * k + 3, 2 * k + 1) for k in range(n)]
    offsets, ids = np.arange(0, 4 * n + 1, 4), 10 + np.arange(n)
    return nodes, offsets, np.ravel(quads), ids, np.full(n, A)


def fracture_trace(n_tiles, p, q):
    """Fracture pieces of the chord p -> q through n_tiles tiles, with their lengths."""
    src, _ = make_source('box', [-1.0, 30.0], [-1.0, 30.0], [-1.0, 2.0])
    src.set_surfaces(*tiles(n_tiles))
    r = trace(src, [p, q])
    r['s_length'] = (r['s_t1'] - r['s_t0']) * np.linalg.norm(np.subtract(q, p))
    return r


@pytest.mark.parametrize('cos', [1.0, 1e-3, 1e-6, 1e-9, 0.0])
def test_fracture_crossing_angles(cos):
    """Through the centre of a 1 m tile at |cos| to its normal: one piece centred at the crossing, of min(a / |cos|,
    1 / sin) (the path in the prism); in the plane, the tile's 1 m."""
    sin = np.sqrt(1 - cos * cos)
    d = np.array([cos, sin, 0.0])
    r = fracture_trace(1, 0.5 - 2 * d, 0.5 + 2 * d)
    assert list(r['s_id']) == [10]
    expected = A if sin == 0 else min(A / cos, 1 / sin) if cos > 0 else 1.0
    assert r['s_length'][0] == pytest.approx(expected, rel=1e-12)
    assert 0.5 * (r['s_t0'][0] + r['s_t1'][0]) == pytest.approx(0.5, abs=1e-12)


def test_fracture_parallel_tiles_and_edges():
    """Parallel at 0.4 a (inside the prism: the tile's length) and 0.6 a (outside: nothing); 20 coplanar tiles at
    1e-6 rad: 20 m in total; an oblique crossing on a shared edge: split without double counting; a normal chord in
    the shared edge plane: one piece, lowest id."""
    for off, n in ((0.4, 1), (0.6, 0)):
        r = fracture_trace(1, (0.5 + off * A, -1, 0.5), (0.5 + off * A, 2, 0.5))
        assert len(r['s_id']) == n and np.allclose(r['s_length'], 1.0, rtol=1e-12)
    phi = 1e-6
    r = fracture_trace(20, (0.5 - 11 * phi, -1, 0.5), (0.5 + 11 * phi, 21, 0.5))
    assert list(r['s_id']) == list(range(10, 30))
    assert r['s_length'].sum() == pytest.approx(20 * np.sqrt(1 + phi**2), rel=1e-12)
    d = np.array([0.6, 0.8, 0.0])
    r = fracture_trace(2, np.array([0.5, 1.0, 0.5]) - d, np.array([0.5, 1.0, 0.5]) + d)
    assert list(r['s_id']) == [10, 11]
    assert r['s_length'].sum() == pytest.approx(A / 0.6, rel=1e-9)
    r = fracture_trace(2, (0, 1.0, 0.5), (1, 1.0, 0.5))
    assert list(r['s_id']) == [10] and r['s_length'][0] == pytest.approx(A, rel=1e-12)


def test_fracture_parallel_planes():
    """Unit squares in the parallel planes x = 0.5 (10) and x = 0.5 + a / 2 (11), whose prisms overlap: a chord along
    y inside both prisms is a piece of each; only coplanar elements share a span."""
    nodes = np.array([(0.5 + x, y, z) for x in (0.0, A / 2) for y, z in SQUARE], float)
    src, _ = make_source('box', [-1.0, 2.0], [-1.0, 2.0], [-1.0, 2.0])
    surfaces = nodes, np.array([0, 4, 8]), np.arange(8), np.array([10, 11])
    src.set_surfaces(*surfaces, np.full(2, A))
    r = trace(src, [(0.5 + A / 4, -1.0, 0.5), (0.5 + A / 4, 2.0, 0.5)])
    assert list(r['s_id']) == [10, 11]
    assert_close(3 * (r['s_t1'] - r['s_t0']), [1.0, 1.0], 1e-12)


def test_fracture_near_duplicate_first_vertices():
    """Coplanar tiles in z = 0 sharing the edge x = 1 from their first vertices, which are near-duplicates: the
    second is 1e-13 m off the plane, within the rounding margin (64 ulp of the 10 m extent of the shifted
    coordinates, 1.1e-13 m). A chord normal to the tiles in their shared edge plane is one piece, of the lower id."""
    a = [(1, 0, 0), (0, 0, 0), (0, 1, 0), (1, 1, 0)]
    b = [(1, 0, 1e-13), (2, 0, 0), (2, 1, 0), (1, 1, 0)]
    src, _ = make_source('box', [-5.0, 5.0], [-5.0, 5.0], [-5.0, 5.0])
    surfaces = np.array(a + b, float), np.array([0, 4, 8]), np.arange(8), [10, 11]
    src.set_surfaces(*surfaces, np.full(2, A))
    r = trace(src, [(1, 0.5, -0.01), (1, 0.5, 0.01)])
    assert list(r['s_id']) == [10]
    assert 0.02 * (r['s_t1'][0] - r['s_t0'][0]) == pytest.approx(A, rel=1e-9)


def test_fracture_pieces_do_not_depend_on_stations():
    """A vertical path along the shared edge of the coplanar quads x = 0.5, y 0..1 (10) and y -4..0 (11) and along
    an edge of the quad y = 0, x 0.5..0.5 + w (12), all over TVD 0-10: with no station, with stations at the edge's
    ends and with dense ones, the coplanar pair counts once (lowest id), although the push-out of prism edges moves
    the ends of unequal quads apart, and the perpendicular quad counts too, narrow or as wide as the first."""
    for w in (0.1, 1.0):
        yz = [(0, 0), (1, 0), (1, 10), (0, 10), (-4, 0), (0, 0), (0, 10), (-4, 10)]
        xz = [(0, 0), (w, 0), (w, 10), (0, 10)]
        nodes = [(0.5, y, z) for y, z in yz] + [(0.5 + x, 0, z) for x, z in xz]
        src, _ = make_source('box', [-1.0, 2.0], [-5.0, 2.0], [-1.0, 11.0])
        surfaces = np.array(nodes, float), np.arange(0, 13, 4), np.arange(12)
        src.set_surfaces(*surfaces, np.array([10, 11, 12]), np.full(3, A))
        for z in ([-0.5, 10.5], [-0.5, 0.0, 10.0, 10.5], np.linspace(-0.5, 10.5, 12)):
            r = trace(src, [(0.5, 0.0, h) for h in z])
            length = (r['s_t1'] - r['s_t0']) * np.diff(z)[r['s_chord']]
            assert_close(np.bincount(r['s_id'] - 10, length, 3), [10, 0, 10], 1e-10)


# --- gmsh meshes, inputs ----------------------------------------------------------------------------------------


def test_gmsh_mesh_equals_meshio_cells():
    """A repository gmsh mesh as the C++ Mesh (no copy) and read with meshio as polyhedral rows: identical pieces."""
    meshio = pytest.importorskip('meshio')
    from darts.discretizer import Mesh, elem_loc

    path = MODELS / '2ph_do_thermal_mpfa' / 'meshes' / 'wedge.msh'
    mesh = Mesh()
    tags = {elem_loc.MATRIX: {99991}, elem_loc.FRACTURE: set()}
    tags[elem_loc.FRACTURE_BOUNDARY] = set()
    tags[elem_loc.BOUNDARY] = {991, 992, 993, 994, 995, 996}
    mesh.gmsh_mesh_processing(str(path), tags)
    m = meshio.read(path)
    rows = []
    for block, tag in zip(m.cells, m.cell_data['gmsh:physical'], strict=True):
        if block.dim == 3:
            rows += [c for c, t in zip(block.data, tag, strict=True) if t == 99991]
    g, c = W.gmsh_mesh(mesh), cells_source(m.points, rows)
    assert g.n_cells == c.n_cells == len(rows)
    wells = random_wells(np.random.default_rng(3), m.points.min(0), m.points.max(0), 20)
    a, b = trace(g, *wells), trace(c, *wells)
    assert table(a) == table(b) and (a['cell'] >= 0).sum() > 20
    np.testing.assert_allclose(a['length'], b['length'], rtol=0, atol=1e-9)


def test_gmsh_fracture_region(tmp_path):
    """A unit cube of 6 Kuhn tetrahedra with their inner triangle (0, 0, 0), (1, 1, 0), (1, 1, 1) as a FRACTURE
    element (id 6): a chord along x crosses its prism at 45 degrees, one piece of length a sqrt(2), with the Mesh's
    aperture or a given one; a quadrilateral in the MATRIX region is not a 3-D cell."""
    nodes = HEX_IJK.astype(float)
    elements = [(4, 99991, t) for t in TETS] + [(2, 9991, (0, 2, 6))]
    mesh = load_msh(tmp_path / 'cube.msh', nodes, elements, [A])
    for src, a in ((W.gmsh_mesh(mesh), A), (W.gmsh_mesh(mesh, aperture=2 * A), 2 * A)):
        r = trace(src, [(-0.5, 0.6, 0.3), (1.5, 0.6, 0.3)])
        assert list(r['s_id']) == [6] and np.all(r['cell'][1:-1] >= 0)
        assert 2 * (r['s_t1'] - r['s_t0'])[0] == pytest.approx(a * 2**0.5, rel=1e-12)
    with pytest.raises(ValueError, match='aperture'):
        W.gmsh_mesh(mesh, aperture=[A, A])
    quad = load_msh(tmp_path / 'quad.msh', nodes[:4], [(3, 99991, (0, 1, 2, 3))])
    with pytest.raises(ValueError, match='not a 3-D cell'):
        W.gmsh_mesh(quad)


def test_input_errors():
    """Malformed sources and trajectories raise naming the argument; so do corners that a degenerate pillar (zt - zb
    = 1e-300) throws to infinity, and coordinates whose products would overflow the exact predicates."""
    with pytest.raises(ValueError, match='z_faces'):
        W.box([0.0, 1.0], [0.0, 1.0], np.zeros((2, 1, 2)))
    with pytest.raises(ValueError, match='4, 5, 6 or 8'):
        W.cells(np.zeros((3, 3)), np.array([0, 3]), np.array([0, 1, 2]))
    src, _ = make_source('box', [0.0, 1.0], [0.0, 1.0], [0.0, 1.0])
    with pytest.raises(ValueError, match='branch_ptr'):
        src.trace(np.array([0, 3]), np.zeros((2, 3)))
    with pytest.raises(ValueError, match='non-finite'):
        src.trace(np.array([0, 2]), np.array([[0.0, 0, 0], [np.nan, 0, 0]]))
    trace(src, [(0, 0, 0), (1, 1, 1)])
    with pytest.raises(RuntimeError, match='before the first trace'):
        src.set_surfaces(*tiles(1))
    pillars = [(0, 0, 0, 1e10, 0, 1e-300)]
    pillars += [(x, y, 0, x, y, 1) for x, y in ((1, 0), (0, 1), (1, 1))]
    zcorn = np.repeat([0.0, 1.0], 4)
    bad = W.corner_point(1, 1, 1, np.ravel(pillars).astype(float), zcorn)
    with pytest.raises(ValueError, match='column'):
        trace(bad, [(0.5, 0.5, -1), (0.5, 0.5, 2)])
    with pytest.raises(ValueError, match='cell 0'):
        bad.frames(np.array([0]), 'hex_ecl')
    huge = W.box([0.0, 1e150], [0.0, 1e150], np.array([[[0.0, 1e150]]]))
    with pytest.raises(ValueError, match='beyond 1e15'):
        trace(huge, [(5e149, 5e149, -1), (5e149, 5e149, 2e150)])
