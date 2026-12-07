"""
Test the segments and connections that ``darts.wells.segments`` builds for wells along trajectories.

The tests cover equivalent-porous-medium (EPM) nodes per cell visit (a run of consecutive pieces of a branch in one
cell), roots, datums and trees; drift-flux-model (DFM) control volumes (CVs): grading, splitting, merging, required
faces, segment 0 (the wellhead CV) and lumped needles; the connection records, the free path of thermal DFM wells and
the U-shaped model's well. Expected values come from the path geometry, computed in the tests, not by the code.
"""

import warnings

import numpy as np
import pytest

from darts.wells import (
    Completion,
    EarthProfile,
    SegmentRules,
    Trajectory,
    WIOptions,
    build_well_geometry,
    earth_thermal_props,
)
from darts.wells.segments import FLOW, FRACTURE, HEAT, SHUT, well_segments
from darts.wells.well_index import projection_cf

from .conftest import *


def along(xyz, s):
    """Return the points of the polyline xyz at the arc lengths s from its start."""
    xyz = np.asarray(xyz, float)
    md = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xyz, axis=0), axis=1))]
    return np.column_stack([np.interp(s, md, xyz[:, d]) for d in range(3)])


def assert_tree(seg):
    """Assert that the segments form a tree rooted at row 0 in which the outlet of every other row is an earlier row."""
    out = seg["outlet"]
    assert out[0] == -1 and np.all((out[1:] >= 0) & (out[1:] < np.arange(1, out.size)))


# --- EPM ------------------------------------------------------------------------------


def test_epm_visit_nodes_and_one_per_cell():
    """
    Check the EPM nodes and records of a path through the 10 m cells A, B, A again and C, open over its length.

    With 'cells', each visit gets a node and a record, in a chain rooted on A's first visit (MD and TVD to 1e-12 m).
    With 'one_per_cell', A gets one record with the lengths and connection factor of both visits, the root stays on A's
    first visit, and merged_dz is the 5.776 m TVD offset between A's visits, or 0 if A's second visit is not perforated.
    """
    res = struct(2, 1, 2, 10.0, 10.0, 10.0, start_z=1000.0)
    traj = Trajectory.from_xyz(ABAC)
    s = np.cumsum([0, 2.5, 5**0.5, 36.25**0.5, 10])  # station MDs
    faces = np.r_[0, s[1] * 2 / 3, (s[1] + s[2]) / 2, s[3], s[4]]  # x = 10, z = 1010
    mid = 0.5 * (faces[:-1] + faces[1:])
    tvd = along(ABAC, mid)[:, 2]
    np.testing.assert_allclose(tvd[:3], [1000.667, 1002.127, 1006.443], atol=1e-3)
    seg, con, stats = build(res, traj)
    order = np.argsort(seg["md_node"])
    np.testing.assert_allclose(seg["md0"][order], faces[:-1], rtol=0, atol=1e-12)
    np.testing.assert_allclose(seg["md1"][order], faces[1:], rtol=0, atol=1e-12)
    np.testing.assert_allclose(seg["tvd_node"][order], tvd, rtol=0, atol=1e-12)
    assert seg["tvd_node"][0] == pytest.approx(1000 + 2 / 3, abs=1e-12)
    np.testing.assert_array_equal(con["cell"][order], [0, 1, 0, 2])
    np.testing.assert_array_equal(seg["outlet"], [-1, 0, 1, 2])  # a chain
    np.testing.assert_array_equal(con["segment"], np.arange(4))  # a record per node
    a = con["cell"] == 0
    seg1, con1, stats1 = build(res, traj, rules=SegmentRules(link_rule="one_per_cell"))
    np.testing.assert_array_equal(np.sort(con1["cell"]), [0, 1, 2])
    assert seg1["tvd_node"][0] == pytest.approx(1000 + 2 / 3, abs=1e-12)
    L = con["L"][a].sum(axis=0)
    expected = projection_cf(L, np.diag(K), [10.0] * 3, 0.2159 / 2)[0]
    np.testing.assert_allclose(con1["L"][con1["cell"] == 0], [L], rtol=1e-14)
    assert con1["cf"][con1["cell"] == 0] == pytest.approx(expected, rel=1e-13)
    assert stats["merged_dz"] == 0
    assert stats1["merged_dz"] == pytest.approx(tvd[2] - tvd[0], rel=1e-12)
    rules = SegmentRules(link_rule="one_per_cell")
    _, _, stats2 = build(res, traj, [Completion(0.0, faces[2])], rules=rules)
    assert stats2["merged_dz"] == 0


def test_epm_root_datum_heat_records_and_single():
    """
    Check the root, datums, heat records and the 'single' segmentation of a vertical EPM well.

    The well runs from TVD 990 m through four 10 m layers, completed from TVD 1015 to 1035 m, and its root is the node
    of layer 1. HEAT records (thermal=True) move neither the root nor its depth. A datum moves the node of its visit, or
    adds a HEAT record with zero factors in layer 0; a datum above the grid, or a well without completions, raises.
    """
    res = column([10.0] * 4)
    traj, comp = vertical(990.0, 1040.0), [Completion(25.0, 45.0)]  # MD = TVD - 990
    seg, con, _ = build(res, traj, comp)
    np.testing.assert_array_equal(con["cell"], [1, 2, 3])
    np.testing.assert_allclose(seg["tvd_node"], [1015.0, 1025.0, 1035.0], atol=1e-12)
    noisy = build(res, traj, [Completion(20.0 - 1e-10, 45.0)])  # layer 1 top at MD 20
    np.testing.assert_array_equal(noisy[1]["cell"], [1, 2, 3])
    assert noisy[0]["tvd_node"][0] == 1015.0
    np.testing.assert_array_equal(seg["outlet"], [-1, 0, 1])
    vol = np.pi / 4 * 0.1524**2 * 10.0
    np.testing.assert_allclose(seg["volume"], vol, rtol=1e-14)
    np.testing.assert_allclose(con["L"][:, 2], [5.0, 10.0, 5.0], atol=1e-12)
    np.testing.assert_allclose(con["L_th"][:, 2], 10.0, atol=1e-12)
    heat, hcon, _ = build(res, traj, comp, thermal=True)
    assert heat["tvd_node"][0] == seg["tvd_node"][0] and hcon["kind"][0] == FLOW
    np.testing.assert_allclose(heat["tvd_node"], [1015.0, 1005.0, 1025.0, 1035.0])
    np.testing.assert_array_equal(heat["outlet"], [-1, 0, 0, 2])
    np.testing.assert_array_equal(hcon["kind"][hcon["cell"] == 0], [HEAT])
    assert hcon["cf"][hcon["cell"] == 0] == 0 and hcon["wid"][hcon["cell"] == 0] > 0
    d, dcon, _ = build(res, traj, comp, datum_md=22.0)
    assert (d["md_node"][0], d["tvd_node"][0], d["branch"][0]) == (22.0, 1012.0, 0)
    np.testing.assert_allclose(dcon["cf"], con["cf"], rtol=1e-15)
    z, zcon, _ = build(res, traj, comp, datum_md=13.0)  # layer 0, no completion
    assert z["tvd_node"][0] == 1003.0 and zcon["cell"][0] == 0
    assert zcon["kind"][0] == HEAT and zcon["cf"][0] == 0 and zcon["wid"][0] == 0
    np.testing.assert_array_equal(z["outlet"], [-1, 0, 1, 2])
    for segmentation in ("cells", "single"):
        with pytest.raises(ValueError, match="active cell"):
            build(res, traj, comp, datum_md=5.0, segmentation=segmentation)
    one, ocon, _ = build(res, traj, comp, segmentation="single", thermal=True)
    assert one["tvd_node"].tolist() == [1015.0] and ocon["segment"].tolist() == [0] * 4
    np.testing.assert_array_equal(ocon["cell"], [0, 1, 2, 3])
    assert one["volume"][0] == pytest.approx(np.pi / 4 * 0.1524**2 * 40.0, rel=1e-14)
    for datum in ({}, {"datum_md": 22.0}):
        with pytest.raises(ValueError, match="no connection"):
            build(res, traj, [], **datum)
    above = [Completion(0.0, 5.0)]  # TVD 990-995, above the grid
    with pytest.warns(UserWarning, match="no connection .*: a pipe without cell links"):
        assert build(res, traj, above, model="dfm")[1]["kind"].size == 0
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert build(res, traj, [], model="dfm")[1]["kind"].size == 0
    gap = column([10.0] * 4, actnum=[1, 1, 0, 1])  # MD 30 is the inactive cell's top
    assert build(gap, traj, comp, datum_md=30.0)[0]["md_node"][0] == 30.0


def test_completion_partitions_and_face_rounding():
    """
    Check how completions near layer faces perforate a vertical well through four 10 m layers.

    Adjacent completions of one kind act as one, also when cut 0.4 or 0.6 mm off a face (relative 1e-12). A completion
    end less than 1 mm past a face perforates nothing beyond it, so next to a shut completion that cell is SHUT.
    """
    res = column([10.0] * 4, rcond=180.0)
    traj, low = vertical(990.0, 1040.0), Completion(35.0, 45.0)  # MD = TVD - 990
    halves = [Completion(25.0, 25.0006), Completion(25.0006, 25.0012)]
    for comps in ([Completion(25.0, 25.0012)], halves):
        seg, con, _ = build(res, traj, comps + [low])
        assert con["cell"].tolist() == [1, 2, 3] and seg["tvd_node"][0] == 1015.0
        dfm = build(res, traj, comps + [low], model="dfm")[1]
        assert dfm["cell"].tolist() == [1, 2, 3]
    one = build(res, traj, [Completion(10.0, 40.0)])[1]["cf"]
    cuts = [10.0, 20.0004, 29.9996, 40.0]
    tiles = [Completion(a, b) for a, b in zip(cuts[:-1], cuts[1:], strict=True)]
    np.testing.assert_allclose(build(res, traj, tiles)[1]["cf"], one, rtol=1e-12)
    ins = {"thermal_resistance": 1e3}
    split = [Completion(20.0, 29.9994, **ins), Completion(29.9994, 30.0, **ins)]
    whole = build(res, traj, [Completion(20.0, 30.0, **ins)], thermal=True)[1]["wid"]
    wid = build(res, traj, split, thermal=True)[1]["wid"]
    np.testing.assert_allclose(wid, whole, rtol=1e-12)
    shut = [Completion(15.0, 30.0004), Completion(30.0004, 45.0, open=False)]
    assert build(res, traj, shut)[1]["kind"].tolist() == [FLOW, FLOW, SHUT, SHUT]
    ends = [Completion(0.0, 20.0006), Completion(29.9994, 45.0)]
    assert build(res, traj, ends)[1]["cell"].tolist() == [0, 2, 3]


def test_epm_laterals_trees_and_datum_on_lateral_home():
    """
    Check EPM trees with laterals, and a datum in a cell whose home visit lies on a lateral.

    Two laterals into the second of two 50 m wide columns get a node each there, hanging from the main-bore node above
    their kick-off; with 'one_per_cell', a datum puts the first cell's node on the main bore. A cased lateral with a
    perforated sub-lateral gives a chain rooted on the sub-lateral.
    """
    res = struct(2, 1, 2, 50.0, 10.0, 10.0, start_z=1000.0)
    traj = Trajectory.from_xyz([[5, 5, 1000], [5, 5, 1020]])
    for z in (1005.0, 1006.0):
        traj.add_branch([[5, 5, z], [70, 5, z]])
    seg, con, _ = build(res, traj)
    assert_tree(seg)
    np.testing.assert_array_equal(np.sort(con["cell"]), [0, 0, 0, 1, 1, 2])
    for b in (1, 2):  # with breadth-first rows, a lateral's first row is its first node
        up = seg["outlet"][np.flatnonzero(seg["branch"] == b)[0]]
        assert (seg["branch"][up], seg["md_node"][up]) == (0, 5.0)
    rules = SegmentRules(link_rule="one_per_cell")
    one, ocon, _ = build(res, traj, rules=rules, datum_md=2.0)
    assert_tree(one)
    assert (one["branch"][0], one["md_node"][0], one["tvd_node"][0]) == (0, 2.0, 1002.0)
    np.testing.assert_array_equal(ocon["cell"][ocon["segment"] == 0], [0])
    np.testing.assert_array_equal(np.sort(ocon["cell"]), [0, 1, 2])
    traj = Trajectory.from_xyz([[5, 5, 900], [5, 5, 990]])
    l1 = traj.add_branch([[5, 5, 950], [5, 5, 1005], [95, 5, 1005]])
    l2 = traj.add_branch([[55, 5, 1005], [55, 5, 1018]], parent=l1)  # in cells 1 and 3
    comp = [Completion(traj.branches[l2].md[0] + 6.0, 1e3, branch=l2)]
    seg, con, _ = build(res, traj, comp, thermal=True)
    np.testing.assert_array_equal(seg["outlet"], [-1, 0, 1, 2])
    np.testing.assert_array_equal(seg["branch"], [l2, l2, l1, l1])
    np.testing.assert_array_equal(con["cell"][np.argsort(con["segment"])], [3, 1, 0, 1])


def test_epm_fishbone_tree():
    """Check that each needle of an EPM fishbone well hangs from the bore node with the largest MD up to its sub."""
    res = struct(3, 1, 3, 20.0, 40.0, 20.0, start_z=1000.0)
    traj = Trajectory.from_xyz([[0, 20, 1030], [60, 20, 1030]])
    subs = [25.0, 35.0]
    ids = traj.add_fishbones(subs, 4, length=12.0, exit_angle=90.0, build_angle=0.0)
    seg, con, _ = build(res, traj)
    assert_tree(seg)
    assert seg["branch"].size == 3 + 8 + 4  # the up and down needles cross two cells
    bore = np.sort(seg["md_node"][seg["branch"] == 0])  # 10, 30, 50
    for b, sub in zip(ids, np.repeat(subs, 4), strict=True):
        up = seg["outlet"][np.flatnonzero(seg["branch"] == b)[0]]
        assert seg["branch"][up] == 0 and seg["md_node"][up] == bore[bore <= sub][-1]


class ColumnView:
    """
    Minimal MeshView of a vertical column of 10 m cells with 1 mm fractures, for synthetic interval tables.

    Cell k spans TVD 10 k to 10 k + 10 m, and fracture f lies at TVD 12 m with the engine id 100 + f.
    """

    def __init__(self, family):
        self.family = family
        self.node_depth = "cell" if family == "M" else "path"

    def cells(self, ids, perm_axes="model", frame=None):
        n, eye = len(ids), np.broadcast_to(np.eye(3), (len(ids), 3, 3))
        out = {"local": ids, "depth": 10.0 * ids + 5, "residual": np.zeros(n)}
        out |= {"lam": np.full(n, 2.0), "hcap": np.full(n, 2e3), "R": eye}
        return out | {"D": np.full((n, 3), 10.0), "k": 100 * eye, "n_collapsed": 0}

    def fractures(self, ids):
        n, eye = len(ids), np.broadcast_to(np.eye(3), (len(ids), 3, 3))
        out = {"local": np.asarray(ids) + 100, "depth": np.full(n, 12.0), "R": eye}
        return out | {"aperture": np.full(n, 1e-3), "D": [[10, 10, 1e-3]] * n, "k": eye}

    def node_tvd(self, cells, tvd, node_depth=None):
        cell = (node_depth or self.node_depth) == "cell"
        return 10.0 * np.asarray(cells) + 5 if cell else np.asarray(tvd, float)


def column_table(md0=(11.9995,), md1=(12.0005,), frac=0):
    """
    Return a synthetic intervals table and the trajectory of a vertical path from TVD 0 to 30 m through ColumnView.

    The path crosses cells 0, 1 and 2 with MD = TVD; its fracture pieces span md0[i] to md1[i] in the fractures frac.
    """
    z, m0, m1 = np.array([0.0, 10.0, 20.0, 30.0]), np.array(md0), np.array(md1)
    n, p, f = m0.size, np.c_[np.zeros((4, 2)), z], np.broadcast_to(frac, m0.size)
    t = {"branch": np.zeros(3, np.int32), "chord": np.zeros(3, np.int32)}
    t |= {"cell": np.arange(3), "local": np.arange(3), "md0": z[:-1], "md1": z[1:]}
    t |= {"p0": p[:-1], "p1": p[1:], "flag": np.zeros(3, np.uint8)}
    t |= {"visit": np.arange(3), "f_branch": np.zeros(n, np.int32)}
    t |= {"f_chord": np.zeros(n, np.int32), "f_cell": f, "f_local": f + 100}
    t |= {"f_md0": m0, "f_md1": m1, "f_p0": np.c_[np.zeros((n, 2)), m0]}
    return t | {"f_p1": np.c_[np.zeros((n, 2)), m1]}, Trajectory.from_xyz(p[[0, -1]])


def test_one_per_cell_home_visit():
    """Check that a cell's home visit with 'one_per_cell' is its longest perforated visit, in EPM and DFM wells."""
    res = struct(2, 1, 2, 100.0, 100.0, 50.0, start_z=1000.0)
    x, z = (90, 90, 110, 110, 95), (980, 1020, 1020, 1030, 1030)
    traj = Trajectory.from_xyz([[a, 50.0, b] for a, b in zip(x, z, strict=True)])
    comps = [Completion(39.0, 40.0), Completion(70.0, 85.0)]
    rules = SegmentRules(link_rule="one_per_cell")
    for model in ("epm", "dfm"):
        seg, con, _ = build(res, traj, comps, model=model, rules=rules)
        assert seg["md_node"][con["segment"][con["cell"] == 0]].tolist() == [35.0]


def test_m_root_is_the_first_main_bore_node():
    """
    Check the root when a FRACTURE node lies above the node of the first perforated visit.

    On family 'M' the root is the first main-bore node, the fracture's, and the nodes form a chain. On 'U' the root is
    the perforated visit's node, and the other two nodes hang from it. 'M' rejects datum_md and laterals.
    """
    t, traj = column_table()
    comp = [Completion(10.0, 30.0)]
    m, mcon, _ = well_segments(t, ColumnView("M"), traj, comp)
    np.testing.assert_array_equal(mcon["kind"], [FRACTURE, FLOW, FLOW])
    np.testing.assert_allclose(m["md_node"], [12.0, 15.0, 25.0])
    np.testing.assert_array_equal(m["outlet"], [-1, 0, 1])
    np.testing.assert_allclose(m["tvd_node"], [12.0, 15.0, 25.0])  # 'cell' depths
    u, ucon, _ = well_segments(t, ColumnView("U"), traj, comp)
    np.testing.assert_allclose(u["md_node"], [15.0, 12.0, 25.0])
    np.testing.assert_array_equal(u["outlet"], [-1, 0, 0])
    with pytest.raises(ValueError, match="datum_md"):
        well_segments(t, ColumnView("M"), traj, comp, datum_md=15.0)
    traj.add_branch([[0, 0, 15.0], [5, 0, 15.0]])
    t["branch"] = np.array([0, 0, 1], np.int32)  # a node on a lateral
    with pytest.raises(NotImplementedError, match="laterals"):
        well_segments(t, ColumnView("M"), traj)


def test_fracture_crossed_twice():
    """
    Check the fracture visits of a path that crosses one fracture twice, and of two overlapping fractures.

    Two crossings give two FRACTURE nodes (EPM), records on two CVs (DFM), or one record with 'one_per_cell'.
    Overlapping fractures are one visit each, also when a station splits them, and fracture_cf counts once per fracture.
    """
    view = ColumnView("U")
    t, traj = column_table((11.9995, 24.9995), (12.0005, 25.0005))
    seg, con, _ = well_segments(t, view, traj)
    nodes = seg["md_node"][con["segment"][con["kind"] == FRACTURE]]
    np.testing.assert_allclose(nodes, [12.0, 25.0])
    rules = SegmentRules(top_length=1.0)
    _, con, _ = well_segments(t, view, traj, model="dfm", rules=rules)
    np.testing.assert_array_equal(con["segment"][con["kind"] == FRACTURE], [2, 3])
    rules = SegmentRules(link_rule="one_per_cell")
    assert np.sum(well_segments(t, view, traj, rules=rules)[1]["kind"] == FRACTURE) == 1
    one = ((11.9, 11.95), (12.1, 12.1), (0, 1))
    for pieces in (one, ((11.9, 11.95, 12, 12), (12, 12, 12.1, 12.1), (0, 1, 0, 1))):
        t, traj = column_table(*pieces)
        con = well_segments(t, view, traj, wi=WIOptions(fracture_cf=1e5))[1]
        f = con["kind"] == FRACTURE
        assert con["cell"][f].tolist() == [0, 1]
        assert con["cf"][f].sum() == pytest.approx(2e5, rel=1e-12)


def test_completion_ends_on_fracture_edges(tmp_path):
    """
    Check completions that end on the edge of a fracture or inside its prism.

    Two 1 mm fractures in one plane share an edge, where their prisms overlap by about 1e-12 m; a completion ending
    there links only the fracture it covers. Across a fracture, a completion ending 1 nm inside the prism links nothing.
    """
    nodes, hexes = hex_rows([0.0, 1.0, 2.0], [0.0, 1.0], [10.0, 11.0, 12.0])
    quads = [[6 + k, 9 + k, 10 + k, 7 + k] for k in (0, 1)]  # x = 1 in layers 0 and 1
    path = tmp_path / "plane.msh"
    write_msh(path, nodes, [("hexahedron", hexes, [1] * 4), ("quad", quads, [2, 2])])
    res = unstruct(path, {"matrix": [1], "fracture": [2]}, frac_aper=1e-3)
    well = Trajectory.from_xyz([[1.0, 0.5, 9.5], [1.0, 0.5, 12.5]])  # MD = TVD - 9.5
    for model in ("epm", "dfm"):
        for comp, ids in ((Completion(0.0, 1.5), [0]), (Completion(1.5, 3.0), [1])):
            con = build(res, well, [comp], model=model)[1]
            assert con["cell"][con["kind"] == FRACTURE].tolist() == ids
    res = fractured_pair(tmp_path)
    normal = Trajectory.from_xyz([[-0.5, 0.5, 10.5], [2.5, 0.5, 10.5]])

    def fracture_cf(md_bottom):
        con = build(res, normal, [Completion(0.0, md_bottom)])[1]
        return con["cf"][con["kind"] == FRACTURE]

    full = fracture_cf(9.0)  # the prism of the crossing starts at MD 1.4995
    assert full.size == 1 and fracture_cf(1.4995 + 1e-9).size == 0
    np.testing.assert_allclose(fracture_cf(1.5), full / 2, rtol=1e-9)


def test_epm_node_depths_on_a_3ph_bo_like_deck():
    """Check that EPM nodes take the cell depths of a deck like models/3ph_bo, while DFM nodes stay on the path."""
    depth = np.array([2540.0, 2548.0, 2560.0])
    res = struct(1, 1, 3, 100.0, 100.0, np.array([6.0, 9.0, 15.0]), depth=depth)
    traj = vertical(2530.0, 2570.0)
    seg, con, _ = build(res, traj)
    np.testing.assert_allclose(seg["tvd_node"], [2540.0, 2548.0, 2560.0], atol=1e-12)
    np.testing.assert_allclose(con["depth_cell"] - con["depth_node"], 0, atol=1e-12)
    dfm, _, _ = build(res, traj, model="dfm")
    np.testing.assert_allclose(dfm["tvd_node"], dfm["xyz_node"][:, 2], rtol=0)
    in_cell = (dfm["md0"] >= 7.5) & (dfm["md1"] <= 37.5)
    np.testing.assert_allclose(dfm["tvd_node"][in_cell], [2540.5, 2548.0, 2560.0])
    with pytest.raises(ValueError, match="EPM options"):
        build(res, traj, model="dfm", node_depth="cell")


# --- DFM ------------------------------------------------------------------------------


def lengths(seg):
    """Return the MD lengths of the rows (CVs or nodes) of a segments table."""
    return seg["md1"] - seg["md0"]


def test_dfm_grading_split_and_md_conservation():
    """
    Check the grading, splitting and MD coverage of the DFM CVs of a vertical well.

    The well runs from TVD 0 m through a 10 m and a 120 m layer, from TVD 1000 m, into a 75 m rathole. The tubing CVs
    grow as 20, 40, 50, ... m away from the grid, the last taking the remainder, the 120 m layer splits into 3 CVs of
    40 m, and the CVs cover the MD exactly. The default min_length is at most max_length / 2.
    """
    res = column([10.0, 120.0])
    comp, rules = [Completion(990.0, 1100.0)], SegmentRules(min_length=1.0)
    seg, con, _ = build(res, vertical(0.0, 1205.0), comp, model="dfm", rules=rules)
    expected = [40.0] + [50.0] * 18 + [40.0, 20.0, 10.0, 40.0, 40.0, 40.0, 50.0, 25.0]
    np.testing.assert_allclose(lengths(seg), expected, rtol=0, atol=1e-9)
    assert seg["md0"][0] == 0 and seg["md1"][-1] == 1205.0
    np.testing.assert_array_equal(seg["outlet"], np.arange(len(expected)) - 1)
    np.testing.assert_array_equal(seg["region"], [1] * 21 + [0] * 4 + [1] * 2)
    np.testing.assert_array_equal(con["segment"], [21, 22, 23, 24])
    assert con["L"][:, 2].sum() == pytest.approx(100.0, rel=1e-14)  # TVD 1000 to 1100
    np.testing.assert_allclose(seg["volume"], np.pi / 4 * 0.1524**2 * lengths(seg))
    np.testing.assert_allclose(seg["tvd_face"], seg["md_face"], rtol=0, atol=1e-9)
    seg, _, _ = build(res, vertical(0.0, 1205.0), comp, model="dfm")
    assert lengths(seg)[21] == pytest.approx(50.0)  # 10 m < 0.25 x median(10, 120)
    seg, _, _ = build(column([1010.0] * 2), vertical(950.0, 3020.0), model="dfm")
    np.testing.assert_allclose(lengths(seg), [50.0] + [1010 / 21] * 42, rtol=1e-12)
    rules = SegmentRules(min_length=0.25, max_length=0.5)
    seg, _, _ = build(res, vertical(0.0, 1012.0), model="dfm", rules=rules)
    faces = np.arange(0, 1012.5, 0.5)
    np.testing.assert_allclose(seg["md_face"], faces, rtol=0, atol=1e-9)
    with pytest.raises(ValueError, match="max_length > 0"):
        SegmentRules(max_length=0.0)


def test_dfm_greedy_merge_and_required_faces():
    """
    Check the greedy merging of short DFM CVs and the faces at required MDs.

    Ten 0.1 m layers merge in MD order into CVs of 0.3, 0.3 and 0.4 m, and no merge crosses a required MD.
    """
    res = column([10.0] + [0.1] * 10 + [10.0])
    traj = vertical(990.0, 1021.0)
    rules = SegmentRules(min_length=0.25, required_md=(15.0,))
    seg, con, _ = build(res, traj, model="dfm", rules=rules)
    np.testing.assert_allclose(lengths(seg), [10, 5, 5, 0.3, 0.3, 0.4, 10], atol=1e-9)
    np.testing.assert_array_equal(np.bincount(con["segment"]), [0, 1, 1, 3, 3, 4, 1])
    np.testing.assert_array_equal(np.sort(con["cell"]), np.r_[0, np.arange(12)])
    rules = SegmentRules(min_length=0.25, required_md=(20.12,))  # inside layer 2
    seg, con, _ = build(res, traj, model="dfm", rules=rules)
    np.testing.assert_allclose(lengths(seg), [10, 10.12, 0.28, 0.3, 0.3, 10], atol=1e-9)
    assert np.sum(con["cell"] == 2) == 2  # one record on each side of the face


def test_dfm_lone_cv_is_halved():
    """Check that a main bore without a CV face inside it is one CV, halved because a Pipe needs two segments."""
    for dz, z0, z1 in (([10.0] * 2, 900.0, 910.0), ([0.1] * 10, 1000.05, 1000.45)):
        g = build_well_geometry(column(dz), "S", vertical(z0, z1), [], model="dfm")
        faces = np.linspace(0, z1 - z0, 3)
        np.testing.assert_allclose(g.segments["md_face"], faces, rtol=0, atol=1e-12)
        assert g.pipe_geometry.num_segments == 2 and g.connections["cell"].size == 0


def test_dfm_layer_tops_split_undulating_tubing():
    """
    Check that every crossing of an earth layer top by the path outside the grid's cells is a DFM CV face.

    The path leaves the grid for a loop up to TVD 440 m; crossings at a station on a top and in the gap are faces too.
    """
    z = (100.0, 300.0, 500.0, 350.0, 1005.0, 440.0, 1015.0)
    traj = Trajectory.from_xyz([[50.0, 50.0, h] for h in z])
    T = lambda h: 280 + 0.03 * h
    earth = EarthProfile([0.0, 300.0, 450.0], [2.0] * 3, [2500.0] * 3, [900.0] * 3, T)
    seg, _, _ = build(column([10.0, 10.0]), traj, model="dfm", earth=earth)
    faces = seg["md_face"]
    for md in (200.0, 350.0, 450.0, 650.0, 1760.0, 1780.0):  # TVD 300, 5 times TVD 450
        assert np.min(np.abs(faces - md)) < 1e-9
    assert np.any(seg["region"] == 2)  # the loop above the grid is a gap
    for a, b in zip(faces[:-1], faces[1:], strict=True):
        h = traj.position(np.linspace(a, b, 11)[1:-1])[:, 2]
        assert np.unique(np.searchsorted(earth.tvd_top, h, "right")).size == 1


def test_dfm_layer_tops_split_free_in_grid_path():
    """
    Check where earth layer tops inside the grid become DFM CV faces.

    A top inside an active cell is a face only with thermal=False, as the in-grid path then has no heat links.
    """
    T = lambda h: 280 + 0.03 * h
    earth = EarthProfile([900.0, 1005.0], [1.0, 10.0], [2500.0] * 2, [900.0] * 2, T)
    res, traj = column([10.0, 10.0]), vertical(990.0, 1020.0)  # MD = TVD - 990
    seg, _, _ = build(res, traj, model="dfm", earth=earth)
    np.testing.assert_allclose(seg["md_face"], [0, 10, 15, 20, 30], rtol=0, atol=1e-9)
    assert earth_thermal_props(seg, earth)[0]["K"].tolist() == [1, 1, 10, 10]
    seg, _, _ = build(res, traj, model="dfm", earth=earth, thermal=True)
    np.testing.assert_allclose(seg["md_face"], [0, 10, 20, 30], rtol=0, atol=1e-9)
    earth = EarthProfile([900.0, 1002.5], [1.0, 10.0], [2500.0] * 2, [900.0] * 2, T)
    traj, rules = vertical(1002.0, 1020.0), SegmentRules(top_length=1.0)  # top: MD 0.5
    seg, con, _ = build(res, traj, model="dfm", earth=earth, rules=rules)
    np.testing.assert_allclose(seg["md_face"], [0, 1, 8, 18], rtol=0, atol=1e-9)
    assert 0 not in con["segment"]


def test_dfm_segment_0_and_top_length():
    """
    Check segment 0, the wellhead CV, of a DFM well whose path starts inside a cell.

    A perforation on segment 0 raises, and a heat link there is dropped with a warning. top_length carves an unconnected
    segment 0, which must be shorter than the first piece and at most max_length. With 'one_per_cell', a cell visited in
    segment 0 and again later keeps its record on the later CV.
    """
    res = column([10.0, 10.0])
    traj = vertical(1002.0, 1020.0)
    with pytest.raises(ValueError, match="segment 0"):
        build(res, traj, model="dfm")
    with pytest.warns(UserWarning, match="segment 0"):
        seg, con, _ = build(res, traj, [], model="dfm", thermal=True)
    assert 0 not in con["segment"]
    with pytest.warns(UserWarning, match="segment 0"):  # MD 8 is the top of layer 1
        build(res, traj, [Completion(8.0 - 1e-10, 18.0)], model="dfm", thermal=True)
    rules = SegmentRules(top_length=1.0)
    seg, con, _ = build(res, traj, [], model="dfm", thermal=True, rules=rules)
    np.testing.assert_allclose(seg["md_face"][:3], [0.0, 1.0, 8.0], atol=1e-12)
    assert seg["L_free"][0] == 1.0 and np.all(seg["L_free"][1:] == 0)
    np.testing.assert_array_equal(con["segment"], [1, 2])
    for bad in (SegmentRules(top_length=8.0), SegmentRules(top_length=6, max_length=5)):
        with pytest.raises(ValueError, match="top_length"):
            build(res, traj, model="dfm", rules=bad)
    needle = vertical(1002.0, 1020.0)
    needle.add_branch([[50.0, 50.0, 1002.5], [60.0, 50.0, 1002.5]])
    with pytest.raises(ValueError, match="segment 0"):
        build(res, needle, model="dfm", rules=rules)
    path = [[1, 5, 1005.0], [15, 5, 1005.0], [7, 5, 1006.0], [7, 5, 1012.0]]  # A, B, A
    traj = Trajectory.from_xyz(path)
    rules = SegmentRules(min_length=0.5, link_rule="one_per_cell")
    res = struct(2, 1, 1, 10.0, 10.0, 10.0, start_z=1000.0)
    seg, con, _ = build(res, traj, [], model="dfm", thermal=True, rules=rules)
    np.testing.assert_array_equal(con["cell"][np.argsort(con["segment"])], [1, 0])
    assert 0 not in con["segment"] and np.all(seg["L_free"][:-1] == 0)  # no warning


def test_dfm_top_length_carve_in_fractures():
    """Check that the top_length carve, MD 0 to 0.5 m, links no fracture; a crossing keeps only its part below it."""
    view = ColumnView("U")
    for rule in ("per_segment", "one_per_cell"):
        rules = SegmentRules(top_length=0.5, link_rule=rule)
        t, traj = column_table((0.2495, 11.9995), (0.2505, 12.0005))
        con = well_segments(t, view, traj, model="dfm", rules=rules)[1]
        assert con["segment"][con["kind"] == FRACTURE].tolist() == [2]
        t, traj = column_table((0.45,), (0.55,))
        for comps in (None, [Completion(0.5, 30.0)]):
            con = well_segments(t, view, traj, comps, model="dfm", rules=rules)[1]
            f = con["kind"] == FRACTURE
            np.testing.assert_allclose(con["L"][f], [[0, 0, 0.05]], atol=1e-15)


def test_dfm_lumped_needles():
    """Check that the needles of a DFM fishbone well are lumped onto the CV of their sub, and a 20 m lateral raises."""
    res = struct(3, 1, 3, 20.0, 40.0, 20.0, start_z=1000.0)
    traj = Trajectory.from_xyz([[0, 20, 1030], [60, 20, 1030]])
    traj.add_fishbones([30.0], 4, length=12.0, exit_angle=90.0, build_angle=0.0)
    seg, con, _ = build(res, traj, model="dfm", rules=SegmentRules(top_length=1.0))
    at = con["segment"] == np.searchsorted(seg["md_face"], 30.0, "right") - 1
    np.testing.assert_array_equal(np.sort(con["cell"][at]), [1, 4, 7])
    assert np.unique(con["cell"]).size == 5
    L = con["L"][at].sum(axis=0)
    np.testing.assert_allclose(L, [20.0, 24.0, 24.0], atol=1e-12)  # bore and needles
    traj.add_branch([[45, 20, 1030], [45, 20, 1050]])
    with pytest.raises(NotImplementedError, match="branch 5"):
        build(res, traj, model="dfm")


def test_dfm_md_shorter_than_chord_raises():
    """Check that a chord longer than its MD increment warns and cannot be a DFM pipe."""
    with pytest.warns(UserWarning, match="longer than their MD"):
        traj = Trajectory.from_xyz([[5, 5, 1000], [5, 5, 1010]], md=[0.0, 9.0])
    with pytest.raises(ValueError, match="DFM pipe"):
        build(column([10.0, 10.0]), traj, model="dfm")


def test_closed_loop_heat_only():
    """Check that a closed U-shaped loop through a box, with completions=[] and thermal=True, has HEAT records only."""
    res = struct(3, 1, 2, 20.0, 20.0, 10.0, start_z=1000.0)
    loop = [[5, 10, 990], [5, 10, 1015], [55, 10, 1015], [55, 10, 990]]
    seg, con, _ = build(res, Trajectory.from_xyz(loop), [], model="dfm", thermal=True)
    assert np.all(con["kind"] == HEAT) and np.all(con["cf"] == 0)
    assert 0 not in con["segment"]
    assert con["L_th"].sum() == pytest.approx(15.0 + 50.0 + 15.0, rel=1e-14)
    assert np.all(con["wid"] > 0)
    np.testing.assert_allclose(seg["tvd_face"][[0, -1]], 990.0)


def test_thermal_bookkeeping_of_free_path():
    """
    Check the bookkeeping of the free path, the path without heat links, of a thermal DFM well.

    The well crosses inactive layers, a 0.2 m active layer and a layer that it leaves and re-enters, with a 12 m needle
    in an inactive layer. The free plus the linked lengths make up the CV lengths and the needle, the re-entry CV is
    left out of the earth model, and the model's total over a linear profile is that of the free pieces.
    """
    dz = np.repeat([10.0, 1.0, 10.0, 30.0, 0.2, 30.0, 10.0], 2)  # two columns, so that
    actnum = np.repeat([1, 0, 1, 0, 1, 0, 1], 2)  # active cells have grid connections
    res = struct(2, 1, 7, 100.0, 100.0, dz, start_z=1000.0, actnum=actnum)
    path = [[50, 50, 990.0], [50, 50, 1087.2], [50, 50, 1078.0], [50, 50, 1094.2]]
    traj = Trajectory.from_xyz(path)
    traj.add_branch([[50, 50, 1030.0], [62, 50, 1030.0]])
    T = lambda z: 300.0 + 0.03 * z
    earth = EarthProfile([900.0], [2.0], [2500.0], [900.0], T)
    free = [(990.0, 1000.0), (1010.0, 1011.0), (1021.0, 1051.0), (1051.2, 1081.2)]
    free += [(1078.0, 1081.2)] * 2 + [(1091.2, 1094.2)]  # and the needle at TVD 1030
    expected = sum((b - a) * T(0.5 * (a + b)) for a, b in free) + 12.0 * T(1030.0)
    for rule in ("per_segment", "one_per_cell"):
        rules = SegmentRules(link_rule=rule)
        seg, con, _ = build(res, traj, [], model="dfm", thermal=True, rules=rules)
        length, n = lengths(seg), seg["md0"].size
        clip = np.flatnonzero(np.isclose(length, 30.2))
        assert clip.size == 1
        assert seg["L_free"][clip[0]] == pytest.approx(42.0, rel=1e-12)
        linked = np.bincount(con["segment"], con["L_th"].sum(axis=1), n)
        needle = np.where(np.arange(n) == clip[0], 12.0, 0.0)
        assert np.sum(con["cell"] == 12) == (2 if rule == "per_segment" else 1)
        if rule == "per_segment":  # one_per_cell puts all of a record's L_th on one CV
            assert np.allclose(seg["L_free"] + linked, length + needle, rtol=1e-12)
        total = np.sum(seg["L_free"] + linked)
        assert total == pytest.approx(np.sum(length) + 12.0, rel=1e-12)
        props, excluded = earth_thermal_props(seg, earth)
        assert np.all(props["L"] > 0) and np.all(seg["L_free"][excluded] == 0)
        reentry = np.flatnonzero(np.isclose(seg["md0"], 1081.2 - 990.0 + 2 * 9.2))
        assert reentry.size == 1 and reentry[0] in excluded and clip[0] not in excluded
        keep = np.setdiff1d(np.arange(n), excluded)
        total = np.sum(props["L"][keep] * props["T"][keep])
        assert total == pytest.approx(expected, rel=1e-12)


def test_u_shaped_tie_heat_records():
    """
    Check the heat records of the U-shaped model's well in a trajectory-radial (TR) reservoir.

    Traced as a heat-only DFM well along the face MDs of PETREL's 60 segments, segments 1 to 59 each get one HEAT record
    on their ring-0 cell, with the 'radial' WID 2π L / ln(r_c / R0), and the node TVDs of PETREL (to 1e-12 m).
    """
    from darts.pipes.define_pipe_geometry import PETREL_PipeGeometry
    from darts.reservoirs.trajectory_radial_reservoir import TrajectoryRadialReservoir

    grid = load(U_SHAPED / "completion.py", "grid")
    path = str(U_SHAPED / "u_shaped_trajectory.txt")
    geom = PETREL_PipeGeometry("U1", path, 60, 0.177413)
    c = grid.build_completion_grid(60, geom.pipe_IR, 50.0, 80)
    tr = TrajectoryRadialReservoir(
        timer(), xyz_nodes=geom.xyz_nodes, dr=c.radial_cell_sizes, poro=c.porosity,
        permr=c.radial_permeability, permz=c.axial_permeability, R0=geom.pipe_IR,
        rcond=c.thermal_conductivity, hcap=c.heat_capacity,
    )  # fmt: skip
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        tr.init_reservoir()
    faces = np.r_[0, np.cumsum(geom.segment_lengths)]
    traj = Trajectory.from_xyz(np.asarray(geom.xyz_nodes), md=faces)
    kw = dict(model="dfm", thermal=True, diameter=2 * geom.pipe_IR)
    with pytest.warns(UserWarning, match="segment 0"):
        seg, con, _ = build(tr, traj, [], **kw)
    assert np.all(con["kind"] == HEAT)
    np.testing.assert_array_equal(con["segment"], np.arange(1, 60))
    np.testing.assert_array_equal(con["local"], np.arange(tr.nx, tr.n, tr.nx))
    r_c = geom.pipe_IR + c.radial_cell_sizes[0] / 2
    wid = 2 * np.pi * np.diff(faces) / np.log(r_c / geom.pipe_IR)
    np.testing.assert_allclose(con["wid"], wid[1:], rtol=1e-14)
    np.testing.assert_allclose(seg["tvd_node"], geom.TVD_segments, rtol=0, atol=1e-12)


def test_u_shaped_model_build(monkeypatch):
    """
    Check the U-shaped model's TR reservoir and the well that its set_wells() builds.

    The CV faces are the TR face points and survey stations on the arcs of the path (to 1e-12 m), and the CV lengths and
    node TVDs are the TR axial lengths and depths. The pipe has the casing's 177.413 mm inner diameter, and segments 1
    to 59 a HEAT record on ring 0. Trajectories whose depths or MDs disagree with the TR raise, as does a missing one.
    """
    from darts.reservoirs.trajectory_radial_reservoir import TrajectoryRadialReservoir

    model = u_shaped_module(monkeypatch).Model()
    tr, eq = model.reservoir, np.testing.assert_array_equal
    tr.init_reservoir()
    model.set_wells()
    g = tr.trajectory_wells[model.well_name]
    seg, con, ring0 = g.segments, g.connections, np.arange(tr.nz) * tr.nx
    eq(seg["xyz_face"], tr.xyz_nodes)
    for key in ("face", "node"):
        assert np.isin(seg["md_" + key], model.trajectory.branches[0].md).all()
        assert_close(seg["xyz_" + key], u_shaped_exact(seg["md_" + key]), 1e-12)
    eq(np.diff(seg["md_face"]), tr.axial_lengths)
    np.testing.assert_allclose(tr.axial_lengths, U_MD[-1] / 60, rtol=1e-12)
    eq(seg["tvd_node"], np.asarray(tr.mesh.depth)[ring0])
    pipe = g.pipe_geometry
    assert (pipe.pipe_ID, pipe.wall_roughness) == (0.177413, 2.5e-5)
    assert np.all(con["kind"] == HEAT)
    eq(con["segment"], np.arange(1, tr.nz))
    eq(con["local"], ring0[1:])
    r0 = model.well_ID / 2
    r_c = r0 + model.completion.radial_cell_sizes[0] / 2
    wid = 2 * np.pi * tr.axial_lengths / np.log(r_c / r0)
    np.testing.assert_allclose(con["wid"], wid[1:], rtol=1e-14)
    assert tr.wells[0].segment_volumes[-1] == model.producer_boundary_volume == 1e20
    chords = TrajectoryRadialReservoir(model.timer, tr.xyz_nodes, [1.0], 0.2, 1, 1, r0)
    chords.init_reservoir()
    with pytest.raises(ValueError, match="mid-MD of segment"):
        build(chords, model.trajectory, [], model="dfm")
    with pytest.raises(ValueError, match="axial length"):
        build(tr, Trajectory.from_xyz(tr.xyz_nodes), [], model="dfm")
    with pytest.raises(ValueError, match="explicit depths"):
        build_well_geometry(tr, "W", None, [], model="dfm")


def test_u_shaped_initial_profiles(monkeypatch):
    """
    The well and radial grid anchor their profiles at the first segment centroid.
    """
    model = u_shaped_module(monkeypatch).Model()
    model.reservoir.init_reservoir()
    model.set_wells()
    tvd = model.well_geometry.TVD_segments
    well = model.wells[model.well_name].initial_conditions
    for initial_conditions, head_pressure in zip(
        (well, model.completion_initial_conditions), (10.0, 200.0), strict=True
    ):
        assert initial_conditions.reference_depth == tvd[0]
        assert_close(
            initial_conditions.temp_init_segments,
            298.15 + 0.025 * (tvd - tvd[0]),
            1e-12,
        )
        assert initial_conditions.p_init_segments[0] == head_pressure
