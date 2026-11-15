"""
conn_mesh.add_wells for legacy and trajectory wells, checked right after the call: the
legacy rules of EPM wells (add_perforation with ms_epm True and False) and DFM wells,
the explicit block geometry of EPM trajectory wells (chains, and trees by
segment_outlets), its validation before the mesh changes, the DFM depth check, and the
connect_segments and add_wells_mpfa guards. Expected values follow from the rules. The
one-way connection list is not exposed, so links are compared as the engines read them:
two-way and sorted by (block_m, block_p) after reverse_and_sort.
"""

import functools
from types import SimpleNamespace

import numpy as np
import pytest

from darts.engines import conn_mesh, index_vector, ms_well, ms_well_vector, value_vector

from .test_segments import struct

EPM, DFM = ms_well.MS_Type.EPM, ms_well.MS_Type.DFM
BLOCKS = ("depth", "volume", "poro", "op_num", "heat_capacity", "rock_cond")
LINKS = ("block_m", "block_p", "tran", "tranD")
D, V = [1000.0, 1001.0, 1002.0], [0.1, 0.2, 0.3]  # wellhead and two body blocks
G = dict(segment_depths=D, segment_volumes=V)
# fmt: off
INVALID = [  # perforated body blocks, well fields, violated rule
    ([0, 1], dict(G, model=DFM, num_segments=3, segment_outlets=[0, 1]), "for EPM wells only"),
    ([], dict(segment_depths=D[:1], segment_volumes=V[:1]), "needs perforations"),
    ([0, 2], dict(segment_depths=[*D, 1003.0], segment_volumes=[*V, 0.4]), "cover each"),
    ([-1, 1], G, "cover each"),
    ([0, 1], dict(G, segment_depths=[*D, 1003.0]), r"n_segments \+ 1 = 3"),
    ([0, 1], dict(G, segment_volumes=V[:2]), r"n_segments \+ 1 = 3"),
    ([0, 1], dict(G, segment_volumes=[*V, 0.4]), r"n_segments \+ 1 = 3"),
    ([0, 1], dict(segment_volumes=V), r"n_segments \+ 1 = 3"),  # depths are required
    ([0, 1], dict(segment_outlets=[0, 1]), r"n_segments \+ 1 = 3"),
    ([0, 1], dict(G, segment_outlets=[0]), "need n_segments = 2"),
    ([0, 1], dict(G, segment_outlets=[0, 1, 1]), "need n_segments = 2"),
    ([0, 1], dict(G, segment_outlets=[1, 1]), r"outlets\[0\] = 1"),
    ([0, 1], dict(G, segment_outlets=[0, 0]), r"outlets\[1\] = 0"),
    ([0, 1], dict(G, segment_outlets=[0, 2]), r"outlets\[1\] = 2"),
]
# fmt: on


def grid():
    """A 2 x 1 x 3 box (dz 1, 2, 3 m from TVD 1000) whose cells have distinct depths,
    rock conductivities and heat capacities, so that every copy rule shows."""
    res = struct(2, 1, 3, 10.0, 10.0, np.array([1.0, 2.0, 3.0]), start_z=1000.0)
    n = res.mesh.n_res_blocks
    for name, step in (("depth", 0.01), ("rock_cond", 1.0), ("heat_capacity", 2.0)):
        np.array(getattr(res.mesh, name), copy=False)[:n] += step * np.arange(1, n + 1)
    return res


def well(name, perforations, model=EPM, **fields):
    """An ms_well with records (i_w, i_r, WI, WID) and the given fields."""
    w = ms_well()
    w.name, w.ms_type, w.perforations = name, model, perforations
    w.well_transmissibility, w.segment_volume, w.well_head_depth = 1e5, 0.25, 999.0
    for key, value in fields.items():
        vector = index_vector if key == "segment_outlets" else value_vector
        setattr(w, key, vector(value) if isinstance(value, list) else value)
    return w


def blocks(mesh):
    return {k: np.array(getattr(mesh, k)) for k in (*BLOCKS, "mob_multiplier")}


def links(mesh):
    mesh.reverse_and_sort()
    return {k: np.array(getattr(mesh, k)) for k in LINKS}


@functools.cache
def reservoir_links():
    return links(grid().mesh)


def expected(before, wells, extra=()):
    """Arrays and links of the rules. Well blocks follow the reservoir, each well's head
    first. EPM blocks take the depth and rock_cond of the cell of perforation p - 1 (the
    head: well_head_depth, 0) and segment_volume, or their explicit depth and volume
    (rock_cond 0); DFM blocks the segment depths and volumes. A well's links are its
    perforations (head + i_w + 1, i_r, WI, WID), then each body block s to its outlet
    (head + s in a chain) with the well transmissibility, then DFM lateral heat
    links."""
    arr = {k: [v] for k, v in before.items()}
    one_way, head = list(extra), before["poro"].size
    for w in wells:
        perf = list(w.perforations)
        n = n_links = max(p[0] for p in perf) + 1
        if w.ms_type == DFM:
            n, n_links = max(n, w.num_segments - 1), w.num_segments - 1
        zeros, ones = [0] * (n + 1), [1] * (n + 1)
        if len(w.segment_depths):
            depth, vol, rc = [*w.segment_depths], [*w.segment_volumes], zeros
        else:
            cells = [p[1] for p in perf[:n]]
            depth = [w.well_head_depth, *before["depth"][cells]]
            vol, rc = [w.segment_volume] * (n + 1), [0, *before["rock_cond"][cells]]
        for k, v in zip(BLOCKS, (depth, vol, ones, zeros, zeros, rc), strict=True):
            arr[k].append(v)
        arr["mob_multiplier"].append(ones * 2)
        out, tw = list(w.segment_outlets) or range(n_links), w.well_transmissibility
        one_way += [(head + i_w + 1, i_r, wi, wid) for i_w, i_r, wi, wid in perf]
        one_way += [(head + out[s], head + s + 1, tw, 0) for s in range(n_links)]
        if w.ms_type == DFM and w.with_lateral_heat_transfer:
            heat = w.connections_for_lateral_heat_transfer
            one_way += [(head + i, c, 0, wid) for i, c, wid in heat]
        head += n + 1
    m, p, t, d = np.array(one_way, dtype=float).T
    r = reservoir_links()
    fwd, rev = (m, p, t, d), (p, m, t, d)
    two = {k: np.r_[r[k], a, b] for k, a, b in zip(LINKS, fwd, rev, strict=True)}
    order = np.lexsort((two["block_p"], two["block_m"]))
    arrays = {k: np.concatenate(v) for k, v in arr.items()}
    return arrays, {k: v[order] for k, v in two.items()}


def assert_equal(got, want):
    for k in want:
        np.testing.assert_array_equal(got[k], want[k], err_msg=k)


def add_and_check(res, wells):
    """add_wells writes exactly the arrays and links of the rules."""
    before = blocks(res.mesh)
    res.mesh.add_wells(ms_well_vector(wells))
    want_blocks, want_links = expected(before, wells)
    assert_equal(blocks(res.mesh), want_blocks)
    got = links(res.mesh)
    assert_equal(got, want_links)
    return got


def test_legacy_rules():
    """add_perforation wells: ms_epm=True gives a block per perforation; ms_epm=False
    one block, which takes the depth of its first perforation's cell, the deepest, while
    the head takes the shallowest; a DFM well with lateral heat links."""
    res = grid()
    res.add_well("A")
    for k in (1, 2, 3):
        res.add_perforation("A", (1, 1, k), well_indexD=None, ms_epm=True)
    res.add_well("B")
    for k in (3, 1):
        res.add_perforation("B", (2, 1, k), ms_epm=False)
    depth = np.array(res.mesh.depth)
    tvd = [990.0, 995.0, depth[3], depth[4]]
    pipe = SimpleNamespace(segment_volumes=[*V, 0.4], TVD_segments=tvd, num_segments=4)
    pipe.pipe_internal_A = 0.02  # the transmissibility of the DFM links
    res.add_well("D", DFM, well_geometry=pipe)
    res.add_perforation("D", (2, 1, 2), well_seg_idx=3)
    res.add_perforation("D", (1, 1, 3), well_seg_idx=4)
    res.wells[2].with_lateral_heat_transfer = True
    res.wells[2].connections_for_lateral_heat_transfer = [(1, 0, 0.5), (3, 5, 0.25)]
    assert res.wells[1].well_head_depth == depth[1] < depth[5]
    add_and_check(res, res.wells)


def test_explicit_geometry_tree_and_chain():
    """Trajectory wells after a legacy well: every block takes its explicit depth and
    volume; body blocks 1 and 2 of the tree link to block 0 and block 3 to block 2, so
    the head keeps one link; without outlets the blocks form a chain."""
    perf = [(0, 2, 10.0, 1.0), (1, 0, 20.0, 0.0), (2, 4, 30.0, 2.0), (3, 5, 4.0, 0.5)]
    perf += [(3, 3, 5.0, 0.0)]  # a second record on body block 3
    geometry = dict(segment_depths=[*D, 1003.3, 1004.4], segment_volumes=[*V, 0.4, 0.5])
    tree = well("T", perf, segment_outlets=[0, 1, 1, 3], **geometry)
    chain = well("C", [(0, 1, 5.0, 0.0), (1, 3, 6.0, 0.0)], **G)
    legacy = well("L", [(0, 0, 1.0, 0.0), (1, 2, 2.0, 0.1)])
    got = add_and_check(grid(), [legacy, tree, chain])
    assert np.count_nonzero(got["block_m"] == tree.well_head_idx) == 1
    assert tree.well_bottom_idx == tree.well_head_idx + 4 == chain.well_head_idx - 1


@pytest.mark.parametrize("on, fields, rule", INVALID)
def test_invalid_geometry_leaves_mesh_untouched(on, fields, rule):
    """Each rule raises naming the well; the failing second well leaves the block count,
    every per-block array and the connections as before the call."""
    res, legacy = grid(), well("L", [(0, 0, 1.0, 0.0)])  # vectors hold raw pointers
    before, n_blocks = blocks(res.mesh), res.mesh.n_blocks
    bad = well("T", [(b, 1, 1.0, 0.0) for b in on], **fields)
    with pytest.raises(RuntimeError, match=f"add_wells: well 'T': .*{rule}"):
        res.mesh.add_wells(ms_well_vector([legacy, bad]))
    assert res.mesh.n_blocks == n_blocks
    assert_equal(blocks(res.mesh), before)
    assert_equal(links(res.mesh), reservoir_links())


def test_dfm_depth_check():
    """A DFM perforation 2 mm off its cell's depth raises by default; with
    check_perforation_depth off the segment keeps its depth."""
    tvd = [990.0, grid().mesh.depth[3] + 2e-3]
    w = well("D", [(0, 3, 1.0, 0.0)], DFM, segment_depths=tvd, segment_volumes=V[:2])
    w.num_segments = 2
    with pytest.raises(RuntimeError, match="DFM well 'D' perforation 0 is not"):
        grid().mesh.add_wells(ms_well_vector([w]))
    w.check_perforation_depth = False
    add_and_check(grid(), [w])


def test_connect_segments_guard():
    """connect_segments raises for a trajectory well's head or a segment beyond its
    bottom block and adds no link then; a legacy well's head still connects."""
    res = grid()
    before = blocks(res.mesh)
    legacy = well("L", [(0, 0, 1.0, 0.0), (1, 2, 1.0, 0.0)])
    traj = well("T", [(0, 1, 1.0, 0.0), (1, 3, 1.0, 0.0)], **G)
    res.mesh.add_wells(ms_well_vector([legacy, traj]))
    for args in ((traj, legacy, 0, 1), (legacy, traj, 1, 3), (legacy, traj, 2, -1)):
        with pytest.raises(RuntimeError, match="connect_segments: well 'T': segment"):
            res.mesh.connect_segments(*args, 0)
    res.mesh.connect_segments(legacy, traj, 0, 2, 0)
    extra = [(legacy.well_head_idx, traj.well_head_idx + 2, 1e5, 0)]
    assert_equal(links(res.mesh), expected(before, [legacy, traj], extra)[1])


@pytest.mark.parametrize(
    "fields",
    [dict(segment_depths=D), dict(segment_outlets=[0, 1]), dict(segment_volumes=V)],
)
def test_add_wells_mpfa_guard(fields):
    """add_wells_mpfa (M engines) raises for EPM wells with explicit geometry or outlets
    before it changes a two-cell MPFA mesh (a TPFA mesh lacks the stencils it reads)."""
    mesh, iv, vv = conn_mesh(), index_vector, value_vector  # two cells, no links
    mesh.init_mpfa(iv(), iv(), iv(), iv([0]), vv(), vv(), vv(), vv(), 2, 0, 0, 1)
    w = well("T", [(0, 0, 1.0, 0.0), (1, 1, 1.0, 0.0)], **fields)
    rule = "add_wells_mpfa: well 'T': trajectory wells .* need the TPFA engines"
    with pytest.raises(RuntimeError, match=rule):
        mesh.add_wells_mpfa(ms_well_vector([w]), 0)
    assert mesh.n_blocks == mesh.n_res_blocks
