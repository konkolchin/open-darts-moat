"""
Gravity of the well connections on MPFA meshes (conn_mesh::add_wells_mpfa): every
connection of a well, along its segment chain and to its perforated cells, carries in
the free term of its flux (mesh.rhs, which the MPFA engines multiply by the phase
density) the hydrostatic term that TPFA takes from the depths (init_grav_coef).
"""

import numpy as np
import pytest

pytest.importorskip("darts.engines")

from darts.engines import (  # noqa: E402
    conn_mesh,
    index_vector,
    ms_well,
    ms_well_vector,
    value_vector,
)

G = 9.80665e-5  # add_wells_mpfa and init_grav_coef default [bar / (kg/m3 m)]
DEPTH = [1000.0, 1010.0, 1025.0]  # a column of three cells [m]


def column():
    """Three cells in a column with two-point stencils in both directions, T = 2 and
    the free term T g (depth_p - depth_m) of the MPFA discretizer."""
    links = [(0, 1), (1, 0), (1, 2), (2, 1)]
    st = [c for a, b in links for c in (b, a)]
    tran = [-2.0, 2.0] * len(links)
    rhs = [2.0 * G * (DEPTH[b] - DEPTH[a]) for a, b in links]
    m, p = ([link[k] for link in links] for k in (0, 1))
    ints = [index_vector(list(v)) for v in (m, p, st, range(0, len(st) + 1, 2))]
    mesh, zero = conn_mesh(), value_vector(np.zeros(len(tran)))
    mesh.init_mpfa(*ints, value_vector(tran), value_vector(rhs), zero, zero, 3, 0, 0, 1)
    np.asarray(mesh.depth)[:] = DEPTH
    return mesh


def well(name, n_segments):
    """A well perforating the three cells, on one segment or on a segment per cell,
    with its head 5 m above the top cell."""
    w = ms_well()
    w.name, w.segment_volume, w.well_transmissibility = name, 0.1, 1e5
    w.well_head_depth = w.well_body_depth = DEPTH[0] - 5.0
    w.perforations = [(min(k, n_segments - 1), k, 10.0 + k, 0.0) for k in range(3)]
    return w


def test_add_wells_mpfa_gives_the_well_connections_their_gravity():
    """Every connection, both directions: rhs = -T grav_coef, T the coefficient of its
    own block (block_m); the perforations below the single segment of A and the chain
    of B (head and three segments) get non-zero terms."""
    wells = [well("A", 1), well("B", 3)]  # ms_well_vector keeps pointers to them
    mesh = column()
    mesh.add_wells_mpfa(ms_well_vector(wells), 0)
    mesh.reverse_and_sort_mpfa()
    mesh.init_grav_coef()
    names = ("block_m", "block_p", "offset", "stencil", "tran", "rhs", "grav_coef")
    bm, bp, off, st, tran, rhs, gc = (np.asarray(getattr(mesh, a)) for a in names)
    rows = np.c_[off[:-1], off[1:], bm]  # stencil range and own block of a connection
    own = np.array([tran[i:j][st[i:j] == b].item() for i, j, b in rows])
    np.testing.assert_allclose(rhs, -own * gc, rtol=1e-14, atol=0.0)

    def term(m, p):  # the free term of the connection m -> p
        return rhs[(bm == m) & (bp == p)].item()

    # A: head 3, segment 4 at the top cell's depth; B: head 5, segments 6-8
    assert term(4, 1) == pytest.approx(11 * G * 10)  # perforations below the segment
    assert term(4, 2) == pytest.approx(12 * G * 25)
    assert term(3, 4) == term(5, 6) == pytest.approx(1e5 * G * 5)  # heads 5 m above
    assert term(7, 8) == pytest.approx(1e5 * G * 15)  # chain
    assert term(4, 0) == term(6, 0) == term(7, 1) == term(8, 2) == 0.0  # same depth
