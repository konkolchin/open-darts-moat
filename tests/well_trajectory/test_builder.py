"""
Tests of darts.wells.builder: the engine records and fields that write_well writes per mesh family and the engine
arrays add_wells makes of them, the options reaching well_segments, set_connection_factors, the guards of the
adjoint, the linear IPR and the lateral heat exchange, the atomicity of add_trajectory_wells, the DEGENERATE
diagnostic, the report and VTP output, the equivalence of a trajectory EPM well with a legacy add_perforation well,
and short runs of EPM producers. Expected values follow from the rules of write_well and well_segments, applied here
to the geometry tables and the mesh.
"""

import re
from types import SimpleNamespace

import numpy as np
import pytest

from darts.engines import ms_well, value_vector
from darts.tools.vtk_io import write_lines_vtp
from darts.wells import (
    Completion,
    EarthProfile,
    Trajectory,
    add_trajectory_well,
    add_trajectory_wells,
    build_well_geometry,
    earth_thermal_props,
    mesh_view,
    set_connection_factors,
    write_well,
)
from darts.wells.mesh_view import DEGENERATE
from darts.wells.segments import FLOW, FRACTURE, HEAT, SHUT

from .conftest import *

EPM, DFM = ms_well.MS_Type.EPM, ms_well.MS_Type.DFM


def records(g):
    """The records of write_well: (i_w, i_r, WI = cf, WID = 2 wid) sorted, i_w the node row of an EPM well or the CV
    row - 1 of a DFM well (segment 0 is the wellhead)."""
    c = g.connections
    i_w = c["segment"] - (g.model == "dfm")
    rows = [i_w, c["local"], c["cf"], 2 * c["wid"]]
    return sorted(zip(*(a.tolist() for a in rows), strict=True))


def check_fields(w, g):
    """The fields that write_well writes, and the pipe of a DFM well (default tubing)."""
    s = g.segments
    assert w.name == g.name and list(w.perforations) == records(g)
    if g.model == "dfm":  # nodes on the path, one block per CV
        p = g.pipe_geometry
        assert (w.ms_type, w.num_segments) == (DFM, s["md0"].size)
        assert not w.check_perforation_depth
        eq(w.segment_depths, s["tvd_node"])
        eq(w.segment_volumes, p.segment_volumes)
        eq(p.segment_lengths, np.diff(s["md_face"]))
        eq(p.TVD_interfaces, s["tvd_face"][1:-1])
        area = np.pi * 0.1524**2 / 4
        assert w.well_transmissibility == pytest.approx(area, rel=1e-15)
        return
    tvd, vol, out = s["tvd_node"], s["volume"], s["outlet"]
    assert (w.ms_type, w.well_transmissibility, w.well_head_depth) == (EPM, 1e5, tvd[0])
    if g.family == "M":  # the legacy layout of add_wells_mpfa
        assert len(w.segment_depths) == 0
        assert w.segment_volume == pytest.approx(vol.mean(), rel=1e-15)
        assert [p[0] for p in w.perforations] == list(range(vol.size))
        return
    eq(w.segment_depths, np.r_[tvd[0], tvd])
    eq(w.segment_volumes, np.r_[vol[0], vol])
    assert w.segment_volume == vol[0]  # informational
    chain = np.array_equal(out, np.arange(out.size) - 1)
    eq(w.segment_outlets, [] if chain else out + 1)


def check_engine(res):
    """After init_wells: every block takes its depth and volume, each record's link both ways carries its WI and
    WID, body blocks link to their outlets (head + s - 1 in a chain) and the wellhead has one link."""
    mesh = res.mesh
    m, p = np.asarray(mesh.block_m), np.asarray(mesh.block_p)
    tran, tranD = np.asarray(mesh.tran), np.asarray(mesh.tranD)
    for w in res.wells:
        h, n = w.well_head_idx, w.well_bottom_idx - w.well_head_idx
        eq(np.asarray(mesh.depth)[h : h + n + 1], w.segment_depths)
        eq(np.asarray(mesh.volume)[h : h + n + 1], w.segment_volumes)
        for i_w, i_r, wi, wid in w.perforations:
            for a, b in ((h + 1 + i_w, i_r), (i_r, h + 1 + i_w)):
                k = np.flatnonzero((m == a) & (p == b))
                assert k.size == 1 and (tran[k[0]], tranD[k[0]]) == (wi, wid)
        for s, o in enumerate(list(w.segment_outlets) or range(n)):
            assert np.any((m == h + o) & (p == h + s + 1))
        assert np.count_nonzero(m == h) == 1


def s_wells():
    """S: a fishbone tree with a heated stretch above a shut one (the root) and open bore beyond, its needles heated
    only; a 'single' well; a thermal DFM well whose last segment volume is enlarged between building and writing."""
    res = struct(3, 1, 3, 20.0, 100.0, 20.0, start_z=1000.0)
    comps = [Completion(30.0, 60.0, open=False), Completion(60.0, 99.0)]
    tree = add_trajectory_well(res, "T", fishbone_trajectory(), comps, thermal=True)
    single = vertical(990, 1060, x=30)
    single = add_trajectory_well(res, "S", single, segmentation="single")
    dfm = build_well_geometry(res, "D", vertical(900, 1050), model="dfm", thermal=True)
    dfm.pipe_geometry.segment_volumes[-1] = 1e20
    write_well(res, dfm)
    return res, [tree, single, dfm]


def c_wells():
    """C: a deviated EPM chain and a DFM well."""
    res = cpg(size=(DX, DY, DZ))
    chain = Trajectory.from_xyz([[5, 5, 995.0], [85, 55, 1028.0]])
    dfm = Trajectory.from_xyz([[45, 30, 950.0], [45, 30, 1025.0]])
    chain = add_trajectory_well(res, "E", chain)
    return res, [chain, add_trajectory_well(res, "D", dfm, model="dfm")]


def sr_wells():
    res = radial_reservoir()
    return res, [add_trajectory_well(res, "R", vertical(990, 1040), thermal=True)]


def tr_wells():
    """TR: a 6-segment arc, traced along its axis by default (no trajectory), by add_trajectory_well and by
    add_trajectory_wells."""
    from darts.reservoirs.trajectory_radial_reservoir import TrajectoryRadialReservoir

    s = np.linspace(0, 50 * np.pi, 7)
    arc = np.c_[100 - 100 * np.cos(s / 100), 0 * s, 1000 + 100 * np.sin(s / 100)]
    kw = dict(dr=np.full(3, 1.0), poro=0.2, permr=100.0, permz=10.0, R0=0.1)
    res = TrajectoryRadialReservoir(timer(), arc, **kw)
    res.init_reservoir()
    a = add_trajectory_well(res, "A", None, diameter=0.1)
    return res, [a, *add_trajectory_wells(res, {"B": dict(diameter=0.1)}).values()]


@pytest.mark.parametrize("family", ["S", "C", "U", "SR", "TR"])
def test_records_per_family(family, tmp_path):
    """The fields of write_well per well model and family, accepted by add_wells: an EPM tree with outlets and HEAT,
    SHUT and FLOW records, 'single', DFM wells on S (with the volume given at writing) and C, a FRACTURE record on
    U, radial records on SR and TR."""
    cases = dict(S=s_wells, C=c_wells, SR=sr_wells, TR=tr_wells)
    cases["U"] = lambda: fractured_pair_well(tmp_path)
    res, geometries = cases[family]()
    for w, g in zip(res.wells, geometries, strict=True):
        check_fields(w, g)
        assert res.trajectory_wells[g.name] is g and g.family == family
    kinds = set(np.concatenate([g.connections["kind"] for g in geometries]))
    if family == "S":
        assert kinds == {FLOW, SHUT, HEAT} and len(res.wells[0].segment_outlets)
        assert res.wells[2].segment_volumes[-1] == 1e20
    assert (FRACTURE in kinds) == (family == "U")
    res.init_wells()
    check_engine(res)


def test_m_legacy_layout(mpfa_reservoir_module):
    """M (the model-local reservoir of models/2ph_do_thermal_mpfa): a deviated chain keeps the legacy layout;
    set_connection_factors refuses M wells."""
    mesh = str(MPFA / "meshes/wedge.msh")
    res = mpfa_reservoir_module.UnstructReservoir("mpfa", mesh, n_vars=3)
    mesh_view(res, z_down=True)  # gravity is off
    xyz = [[100.0, 200.0, -2.0], [500.0, 650.0, 4.0], [900.0, 700.0, 12.0]]
    g = add_trajectory_well(res, "M", Trajectory.from_xyz(xyz))
    check_fields(res.wells[0], g)
    with pytest.raises(NotImplementedError, match="TPFA"):
        set_connection_factors(SimpleNamespace(reservoir=res), "M", scale=0)


def test_set_connection_factors(monkeypatch):
    """A path A -> B -> A -> C gives cell A two records (one per visit), here written from a table of other code in
    reverse order: set_connection_factors writes both directions of every record's link, and nothing else, the WIs
    of well.perforations and connections['cf'], then pushes mesh.tran to a GPU engine; cf_open restores them; a well
    without records takes nothing; a legacy well (add_well, add_perforation) is shut and reopened the same way. A
    record without a link, which changes nothing, a well not in the mesh (before init_wells, while its block indices
    are -1, or written after it) and an unknown name raise, as does a second 'T'."""
    res = struct(2, 1, 2, 10.0, 10.0, 10.0, start_z=1000.0)
    res.add_well("L")
    res.add_perforation("L", (2, 1, 2))
    g = build_well_geometry(res, "T", Trajectory.from_xyz(ABAC))
    g.connections = {k: v[::-1] for k, v in g.connections.items()}
    w = write_well(res, g)
    assert list(w.perforations) == records(g) and sum(g.connections["cell"] == 0) == 2
    assert (w.well_head_idx, w.well_body_idx, w.well_bottom_idx) == (-1, -1, -1)
    pipe = Trajectory.from_xyz([[15, 5, 990.0], [15, 5, 1015.0]])
    add_trajectory_well(res, "E", pipe, [], model="dfm")  # no records
    gpu, pushed = SimpleNamespace(get_mesh_tran_d=lambda: "tran_d"), []
    push = lambda host, device: pushed.append((device, np.array(host)))
    monkeypatch.setattr("darts.engines.copy_data_to_device", push, raising=False)
    model = SimpleNamespace(reservoir=res, physics=SimpleNamespace(engine=gpu))
    with pytest.raises(RuntimeError, match="after init"):
        set_connection_factors(model, "T", scale=0)
    res.init_wells()
    tran, cf = np.asarray(res.mesh.tran), g.connections["cf"].copy()
    before, scale = tran.copy(), np.arange(1.0, cf.size + 1)

    def written(well):
        """mesh.tran before, but with both directions of each record's link at its WI."""
        new = {(well.well_body_idx + p[0], p[1]): p[2] for p in well.perforations}
        new |= {(i_r, b): wi for (b, i_r), wi in new.items()}
        links = zip(res.mesh.block_m, res.mesh.block_p, strict=True)
        return [new.get(ab, t) for ab, t in zip(links, before, strict=True)]

    set_connection_factors(model, "T", scale=scale)
    eq([p[2] for p in w.perforations], cf * scale)
    eq(g.connections["cf"], cf * scale)
    eq(tran, written(w))
    set_connection_factors(model, "E")
    set_connection_factors(model, "T", cf=g.connections["cf_open"])
    eq(tran, before)
    assert [d for d, _ in pushed] == ["tran_d"] * 3
    eq(pushed[-1][1], before)  # mesh.tran after the write
    legacy = res.wells[0]
    wi = [p[2] for p in legacy.perforations]
    set_connection_factors(model, "L", scale=0)
    assert [p[2] for p in legacy.perforations] == [0.0] and wi[0] > 0
    eq(tran, written(legacy))
    set_connection_factors(model, "L", cf=wi)
    eq(tran, before)
    legacy.perforations = [*legacy.perforations, (0, 0, 1.0, 0.0)]  # cell 0: no link
    with pytest.raises(ValueError, match="no single link"):
        set_connection_factors(model, "L", scale=0)
    eq(tran, before)
    with pytest.raises(ValueError, match="well of that name"):
        write_well(res, g)
    add_trajectory_well(res, "Q", Trajectory.from_xyz(ABAC))
    with pytest.raises(RuntimeError, match="after init"):
        set_connection_factors(model, "Q", scale=0)
    with pytest.raises(ValueError, match="no well"):
        set_connection_factors(model, "X", scale=0)


def test_trajectory_pipe_geometry():
    """The interface inclinations of a DFM well's TrajectoryPipeGeometry make cos(θ) times the centroid distance the
    node TVD difference (1e-12), also on the rising leg of a closed loop (θ > 90 degrees) and along vertical paths
    (XYZ stations down and up, a survey of inclination 0) cut into uneven CVs, whose inclinations are exactly 0 (180
    upward); a cos(θ) of 1 - 2e-12 keeps a nonzero inclination, and a node TVD change beyond the MD between the nodes
    (8 m over 7.5 m) raises, naming them."""
    from darts.pipes.define_pipe_geometry import TrajectoryPipeGeometry

    def gravity(pipe):
        dz = np.cos(pipe.inclination_angle_radian) * pipe.D[1:-1]
        np.testing.assert_allclose(dz, np.diff(pipe.TVD_segments), rtol=0, atol=1e-12)
        return pipe

    res = struct(3, 1, 2, 20.0, 20.0, 10.0, start_z=1000.0)
    loop = [[5, 10, 990], [5, 10, 1015], [55, 10, 1015], [55, 10, 990]]
    options = dict(model="dfm", thermal=True, roughness=1e-4)
    g = build_well_geometry(res, "U", Trajectory.from_xyz(loop), [], **options)
    pipe = gravity(g.pipe_geometry)
    assert pipe.inclination_angle_degree.max() > 90 and pipe.conducts_to_cells
    assert pipe.wall_roughness == 1e-4
    eq(pipe.xyz_nodes, g.segments["xyz_face"])
    top, bottom = [100.25, 200.75, 1234.5], [100.25, 200.75, 3456.7]
    down, up = Trajectory.from_xyz([top, bottom]), Trajectory.from_xyz([bottom, top])
    zero = [0.0, 0.0]  # inclination and azimuth
    survey = Trajectory.from_survey([0.0, 1500.0], zero, zero, (5.0, 7.0, 2011.3))
    for traj, angle in ((down, 0), (survey, 0), (up, 180)):
        md = traj.branches[0].md[[0, -1]]
        faces = np.r_[md[0], np.sort(np.random.default_rng(1).uniform(*md, 40)), md[1]]
        xf, xn = traj.position(faces), traj.position(0.5 * (faces[:-1] + faces[1:]))
        pipe = gravity(TrajectoryPipeGeometry("V", faces, xf[:, 2], xn[:, 2], xf, 0.15))
        assert np.all(pipe.inclination_angle_degree == angle)
    near = ("N", [0, 1, 2], [0, 1, 2], [0.5, 1.5 - 2e-12], np.zeros((3, 3)), 0.1)
    assert TrajectoryPipeGeometry(*near).inclination_angle_degree[0] > 0
    jump = ("P", [0, 7.5, 15], [0, 7.5, 15], [0, 8], np.zeros((3, 3)), 0.1)
    with pytest.raises(ValueError, match="nodes 0 and 1 differ by 8 m"):
        TrajectoryPipeGeometry(*jump)


def row(wells, segmentation="single", **options):
    """A row of four 10 m cells with trajectory wells along x over given x ranges."""
    res = struct(4, 1, 1, 10.0, 10.0, 10.0, start_z=1000.0)
    for name, (x0, x1) in wells.items():
        traj = Trajectory.from_xyz([[x0, 5, 1005.0], [x1, 5, 1005.0]])
        add_trajectory_well(res, name, traj, segmentation=segmentation, **options)
    return res


def adjoint(res):
    """The opt-module settings of an adjoint model of the reservoir."""
    from darts.models.opt.opt_module_settings import OptModuleSettings

    opt = OptModuleSettings()
    opt.reservoir = res
    return opt


def test_adjoint_guard():
    """With trajectory wells, adjoint WI controls raise, from both entry points, for a cell perforated twice over
    all wells (trajectory wells sharing cells [1, 2, 2, 3], a trajectory and a legacy well), a multi-block well, a
    zero-WI record and a DFM well. Legacy wells sharing a cell without trajectory wells, a legacy multi-block well
    beside a trajectory well, and single-block trajectory wells with unique cells pass; the ranking is then a
    permutation in the get_wells_tran order."""
    legacy = row({"A": (12, 28)})
    legacy.add_well("L")
    legacy.add_perforation("L", (2, 1, 1))
    shut = [Completion(0, 8), Completion(8, 16, open=False)]
    for res, msg in (
        (row({"A": (12, 28), "B": (22, 38)}), "more than once"),
        (legacy, "more than once"),
        (row({"A": (12, 28)}, "cells"), "'single'"),
        (row({"A": (12, 28)}, completions=shut), "WI > 0"),
        (row({"D": (-5, 8)}, model="dfm"), "model='epm'"),  # one record, on block 0
    ):
        with pytest.raises(ValueError, match=msg):
            adjoint(res).activate_opt_options()
        with pytest.raises(ValueError, match=msg):
            adjoint(res).set_modifier_and_du_dT_and_x_idx(None, [0, 0, 4])
    plain = struct(4, 1, 1, 10.0, 10.0, 10.0, start_z=1000.0)
    for name in ("L1", "L2"):
        plain.add_well(name)
        plain.add_perforation(name, (2, 1, 1))
    adjoint(plain).set_modifier_and_du_dT_and_x_idx(None, [0, 0, 2])
    mixed = row({"A": (12, 18)})  # cell 1, beside a legacy two-block well
    mixed.add_well("L")
    for i in (3, 4):
        mixed.add_perforation("L", (i, 1, 1), ms_epm=True)
    adjoint(mixed).set_modifier_and_du_dT_and_x_idx(None, [0, 0, 3])
    res = row({"A": (38, 22), "B": (2, 8)})  # cells 3, 2 and 0
    res.init_wells()
    opt, wells_tran = adjoint(res), value_vector()
    opt.set_modifier_and_du_dT_and_x_idx(None, [0, 0, 3])
    rank = opt.sort_perforation_idx.astype(int)
    res.mesh.get_wells_tran(wells_tran)
    eq(np.sort(rank), np.arange(3))
    wi = [p[2] for w in res.wells for p in w.perforations]
    eq(np.asarray(wells_tran)[rank], wi)


def test_ipr_and_lateral_heat_guards():
    """A linear IPR raises for a DFM record whose node is 2 mm off its cell's depth (TD 4 mm above the cell bottom),
    whose well (thermal=False) does not conduct heat; numerical lateral heat links raise for a well whose records do
    (thermal=True); the semi-analytical earth model takes the per-segment lengths L of earth_thermal_props, one per
    segment, and the segment lengths without them."""
    from darts.pipes import add_lateral_heat_exchange as lateral
    from darts.pipes import linear_dfm_well_ipr as ipr

    res = column([20.0, 20.0])
    shut = [Completion(0.0, 99.0, open=False)]  # WI 0, as the IPR needs
    add_trajectory_well(res, "D", vertical(950.0, 1039.996), shut, model="dfm")
    assert not res.trajectory_wells["D"].pipe_geometry.conducts_to_cells
    res.init_wells()
    engine = SimpleNamespace(jac_diags=np.zeros(res.mesh.n_blocks, int))
    model = SimpleNamespace(reservoir=res, physics=SimpleNamespace(engine=engine))
    perforation = ipr.LinearDFMWellIPRConnection("D", 1, 1.0, ipr.PI_Type.MOLAR)
    with pytest.raises(ValueError, match="within 1 mm"):
        ipr.LinearDFMWellIPR(model, [perforation])._get_resolved_connections()
    heat = dict(model="dfm", thermal=True)
    g = build_well_geometry(res, "H", vertical(950.0, 1035.0), [], **heat)
    pipe, cells = g.pipe_geometry, np.zeros(g.pipe_geometry.num_segments, int)
    with pytest.raises(ValueError, match="twice"):
        lateral.add_numerical_well_lateral_heat_transfer("H", pipe, res, cells, 0.1)
    earth = EarthProfile([0.0], [2.0], [2500.0], [900.0], lambda z: 280 + 0.03 * z)
    props, linked = earth_thermal_props(g, earth)
    semi = lateral.SemiAnalyticalWellLateralHeatTransfer
    earth = lambda p, **kw: semi("H", pipe, p, 0.3, Ui=1.0, **kw)
    half = props | {"L": props["L"] / 2}  # not the segment lengths
    eq(earth(half, perforated_segments=linked).segment_lengths, half["L"])
    with pytest.raises(AssertionError, match="one length per"):
        earth(props | {"L": props["L"][1:]})
    props.pop("L")
    eq(earth(props).segment_lengths, pipe.segment_lengths)


def test_add_trajectory_wells_is_atomic(monkeypatch):
    """A failing well (no connection, or a name in use) leaves reservoir.wells as it was; otherwise the wells are
    written in dict order from one trace with their node_depth, per-well options taking precedence over common ones;
    the tracer index is released at the end, also after a failure."""
    res = column([10.0] * 4)
    res.add_well("L")
    res.add_perforation("L", (1, 1, 1))
    good = {"trajectory": vertical(990.0, 1040.0)}
    for wells in ({"A": good, "B": dict(good, completions=[])}, {"A": good, "L": good}):
        with pytest.raises(ValueError, match="no connection|well of that name"):
            add_trajectory_wells(res, wells)
        assert [w.name for w in res.wells] == ["L"]
        assert not getattr(res, "trajectory_wells", {})
        assert getattr(res, "_darts_wells_mesh_view", None) is None
    view, calls = mesh_view(res), []
    trace = view.trace
    monkeypatch.setattr(view, "trace", lambda *a: calls.append(a) or trace(*a))
    wells = {"B": dict(good, segmentation="cells"), "A": good}
    common = dict(thermal=True, segmentation="single", node_depth="path")
    assert list(add_trajectory_wells(res, wells, **common)) == ["B", "A"]
    assert [w.name for w in res.wells] == ["L", "B", "A"]
    assert [c[1] for c in calls] == ["path"]
    assert getattr(res, "_darts_wells_mesh_view", None) is None
    assert len(res.wells[1].segment_depths) == 5  # 'cells': head and four nodes
    eq(res.wells[2].segment_depths, [1005.0, 1005.0])  # the 'single' block at the root


def test_degenerate_raise():
    """A DEGENERATE piece (on a cell closure that no perturbation resolves) raises, naming branch, MD range and the
    cells whose closure holds it."""
    res = column([10.0] * 3)
    traj = vertical(990.0, 1030.0)
    t = mesh_view(res).trace(traj)
    t["flag"][2] |= DEGENERATE
    t["cell"][2] = t["local"][2] = -1
    t["deg_row"], t["deg_cell"] = np.array([2, 2]), np.array([1, 2])
    msg = r"branch 0 at MD 20 to 30 m .* cells \[1, 2\]"
    with pytest.raises(ValueError, match=msg):
        build_well_geometry(res, "P", traj, intervals=t)


def test_options_reach_well_segments(monkeypatch):
    """build_well_geometry traces with the given view and node_depth and hands the view and every option but the
    pipe's roughness to well_segments."""
    res, traj, seen = column([10.0] * 3), vertical(990.0, 1030.0), {}
    t = mesh_view(res).trace(traj)
    view = SimpleNamespace(family="X", trace=lambda *a: seen.update(trace=a) or t)
    spy = lambda _, view, *args, **kw: (seen.update(kw, view=view), {}, {})
    monkeypatch.setattr("darts.wells.builder.well_segments", spy)
    keys = set(build_well_geometry.__kwdefaults__) - {"roughness", "view", "intervals"}
    opts = {k: object() for k in keys}  # a sentinel per option
    build_well_geometry(res, "P", traj, view=view, **opts)
    assert seen == dict(opts, view=view, name="P", trace=(traj, opts["node_depth"]))


def read_vtp(path):
    """Points, polyline cells (point indices) and named arrays of a VTP file of write_lines_vtp."""
    text = path.read_text()
    xyz, conn, ends = (
        np.array(re.search(key + '.*?">(.*?)<', text, re.S)[1].split(), float)
        for key in ('Components="3"', "connectivity", "offsets")
    )
    data = re.findall(r'Float64" Name="([^"]+)" format="ascii">(.*?)<', text, re.S)
    data = {name: np.array(v.split(), float) for name, v in data}
    return xyz.reshape(-1, 3), np.split(conn.astype(int), ends[:-1].astype(int)), data


# write_lines_vtp of two points, one line cell and a cell array
GOLDEN_VTP = """<?xml version="1.0"?>
<VTKFile type="PolyData" version="0.1" byte_order="LittleEndian">
  <PolyData>
    <Piece NumberOfPoints="2" NumberOfVerts="0" NumberOfLines="1" NumberOfStrips="0" NumberOfPolys="0">
      <Points>
        <DataArray type="Float64" NumberOfComponents="3" format="ascii">
          0 0 -1000
          0.5 0 -1005.25
        </DataArray>
      </Points>
      <Lines>
        <DataArray type="Int32" Name="connectivity" format="ascii">
          0 1
        </DataArray>
        <DataArray type="Int32" Name="offsets" format="ascii">
          2
        </DataArray>
      </Lines>
      <CellData>
        <DataArray type="Float64" Name="p" format="ascii">
          100.125
        </DataArray>
      </CellData>
    </Piece>
  </PolyData>
</VTKFile>"""


def test_write_lines_vtp(tmp_path):
    """write_lines_vtp without point_data writes the golden file byte for byte; a cell or point array whose length is
    not the number of cells or points raises."""
    path = tmp_path / "w.vtp"
    write_lines_vtp(str(path), [[0, 0, -1000.0], [0.5, 0, -1005.25]], {"p": [100.125]})
    assert path.read_text() == GOLDEN_VTP
    with pytest.raises(ValueError, match=r"point_data\['a'\] length 1 != n_points 2"):
        write_lines_vtp(str(path), [[0, 0, 0], [1, 0, 0]], point_data={"a": [1.0]})
    with pytest.raises(ValueError, match=r"\['p'\] length 2 != n_cells 1"):
        write_lines_vtp(str(path), [[0, 0, 0], [1, 0, 0]], {"p": [1.0, 2.0]})


def test_summary_and_vtp(tmp_path):
    """summary() reports path lengths per region and records per kind, and warns about gaps from 1 mm on; write_vtp
    writes a well to one file, a polyline cell per branch through its piece ends and nodes, in the host's VTK frame:
    z = -TVD on S, where the grid's VTK layer faces are points of the well, and on C; z = TVD on an S grid given
    COORD and ZCORN, whose VTK keeps z = ZCORN. Its point data: the MD, the node whose visit holds the point (the
    deeper one at a shared end, -1 outside the grid) and the given values per node, NaN outside; values of another
    length raise."""
    res, comp = column([10.0] * 3), [Completion(20.0, 99.0)]
    g = add_trajectory_well(res, "P", vertical(990.0, 1050.0), comp, thermal=True)
    text = g.summary()
    assert "active 30, inactive 0, gap 0, outside 30" in text
    assert "FLOW 2, SHUT 0, HEAT 1, FRACTURE 0" in text
    g.stats["gap_length"] = 1e-3
    with pytest.warns(UserWarning, match="0.001 m of path in gaps"):
        g.summary()
    v = np.array([7.0, 8.0, 9.0])  # per node
    g.write_vtp(str(tmp_path / "p.vtp"), {"p": v})
    xyz, lines, d = read_vtp(tmp_path / "p.vtp")
    z = [990, 1000, 1005, 1010, 1015, 1020, 1025, 1030, 1050]  # piece ends and nodes
    eq(xyz[:, 2], np.negative(z))
    assert len(lines) == 1 and np.array_equal(lines[0], np.arange(len(z)))
    n1, n3 = (np.flatnonzero(g.segments["md0"] == m)[0] for m in (10.0, 30.0))
    eq(d["md"], np.subtract(z, 990))
    eq(d["segment"], [-1, n1, n1, 0, 0, n3, n3, n3, -1])  # layers 1, 2 (the root), 3
    eq(d["p"], [np.nan, v[n1], v[n1], v[0], v[0], v[n3], v[n3], v[n3], np.nan])
    with pytest.raises(ValueError, match=r"'P': values\['p'\] needs one value per row"):
        g.write_vtp(str(tmp_path / "p.vtp"), {"p": v[1:]})
    res.init_vtk(str(tmp_path), export_grid_data=False)  # the grid's VTK frame
    assert set(np.unique(res.vtk_z).tolist()) == {-1000.0, -1010.0, -1020.0, -1030.0}
    dz = np.repeat([10.0, 20.0, 5.0], 4)  # a 3-D grid: its VTK top is start_z
    res = struct(2, 2, 3, 50.0, 50.0, dz, start_z=1000.0)
    res.init_vtk(str(tmp_path), export_grid_data=False)
    assert set(np.unique(res.vtk_z).tolist()) == {-1000.0, -1010.0, -1030.0, -1035.0}
    ze = [1000.0, 1010.0, 1020.0, 1030.0]
    coord, zcorn = cpg_arrays([0.0, 100.0], [0.0, 100.0], ze)
    res = column([10.0] * 3, coord=coord, zcorn=zcorn)  # written by GRDECL2VTK
    assert build_well_geometry(res, "P", vertical(990.0, 1050.0)).vtk_z == 1.0
    res.init_vtk(str(tmp_path), export_grid_data=False)
    assert set(np.unique(res.vtkobj.meshio_points[:, 2]).tolist()) == set(ze)
    traj = Trajectory.from_xyz([[5, 5, 995.0], [85, 5, 1025.0]])
    traj.add_branch([[45, 5, 1010.0], [45, 25, 1010.0]])
    g = add_trajectory_well(cpg(size=(DX, DY, DZ)), "C", traj)
    g.write_vtp(str(tmp_path / "c.vtp"))
    xyz, lines, _ = read_vtp(tmp_path / "c.vtp")
    assert len(lines) == 2  # the main bore and the lateral
    eq(np.concatenate(lines), np.arange(len(xyz)))
    eq(xyz[lines[0][[0, -1]], 2], [-995.0, -1025.0])
    eq(xyz[lines[1][[0, -1]], 1], [5.0, 25.0])
    assert sorted(p.name for p in tmp_path.glob("*.vtp")) == ["c.vtp", "p.vtp"]


def test_vtp_point_data(tmp_path):
    """write_vtp of the S wells: md increases along every polyline and segment is the row whose node visit (EPM) or
    CV (DFM) holds the point, on its branch, with the row's value: in the tree T everywhere but at the wellhead above
    the grid, the needles included; in the 'single' S everywhere 0; in a DFM well with two needles, lumped on their
    kick-off CV, the CV at the bore's piece ends, nodes and CV faces (the deeper CV at a face), and -1 with NaN on
    the needles. On U, a path in the fracture plane of the fractured pair takes the matrix node, also where the
    FRACTURE node's MD range lies inside its visit, and as a DFM well its CVs, the one with the FRACTURE record too."""
    res, (tree, single, _) = s_wells()
    bore = Trajectory.from_xyz([[45, 20, 900.0], [45, 20, 1030.0], [55, 20, 1030.0]])
    bore.add_fishbones([135.0], 2, length=8.0, exit_angle=90.0, build_angle=0.0)
    seg = {}
    for g in (tree, single, build_well_geometry(res, "N", bore, model="dfm")):
        s, path = g.segments, tmp_path / f"{g.name}.vtp"
        g.write_vtp(str(path), {"p": np.arange(s["md0"].size) + 0.5})
        _, lines, d = read_vtp(path)
        k = seg[g.name] = d["segment"].astype(int)
        assert all(np.all(np.diff(d["md"][line]) > 0) for line in lines)
        eq(d["p"], np.where(k >= 0, k + 0.5, np.nan))
        md, br, k = d["md"][k >= 0], d["branch"][k >= 0], k[k >= 0]
        holds = (s["md0"][k] <= md) & (md <= s["md1"][k]) & (s["branch"][k] == br)
        assert holds.all() or g is single  # one block, whose visit is the root's
    assert np.flatnonzero(seg["T"] < 0).tolist() == [0] and set(seg["S"]) == {0}
    assert len(lines) == 3  # N: the bore and two needles
    eq(d["md"][:11], [0, 15, 30, 45, 60, 80, 100, 110, 120, 130, 140])
    eq(seg["N"], [0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 4] + [-1] * 18)
    # in the fracture plane x = 1 of the pair; the FRACTURE node is on the middle chord
    zigzag = [[1, 0.3, 9.5], [1, 0.3, 10.2], [1, 0.7, 10.8], [1, 0.7, 11.5]]
    g = build_well_geometry(fractured_pair(tmp_path), "Z", Trajectory.from_xyz(zigzag))
    g.write_vtp(str(tmp_path / "z.vtp"))
    assert g.connections["kind"].tolist() == [FLOW, FRACTURE]
    eq(read_vtp(tmp_path / "z.vtp")[2]["segment"], [-1, 0, 0, 0, 0, 0, -1])
    traj = Trajectory.from_xyz(zigzag)
    g = build_well_geometry(fractured_pair(tmp_path), "D", traj, model="dfm")
    g.write_vtp(str(tmp_path / "d.vtp"))
    assert g.connections["kind"].tolist() == [FRACTURE, FLOW]  # both of CV 1
    eq(read_vtp(tmp_path / "d.vtp")[2]["segment"], [0, 0, 1, 1, 1, 1, 1, 1])


def test_well_output_to_vtp(tmp_path):
    """Output.well_output_to_vtp with stand-ins (no simulation) after 10 cells, each well block's value its index: a
    lone DFM well of 3 CVs writes the file of write_lines_vtp with all well blocks at z = -TVD; after an EPM well of
    2 blocks, two DFM wells write the values of their own blocks, at z = vtk_z·TVD for a well of
    reservoir.trajectory_wells."""
    from darts.models.output import Output

    ns = SimpleNamespace
    clock = ns(start=lambda: None, stop=lambda: None)
    xyz = np.c_[np.zeros((4, 2)), 1000 + np.arange(4.0)]  # 3 CVs

    def write(heads, pipes, **reg):
        out = Output.__new__(Output)
        out.has_dfm_well, out.output_folder = True, str(tmp_path)
        out.timer = ns(node={"vtp_output": clock}, **vars(clock))
        wells = [ns(name=n, well_head_idx=h, num_segments=3) for n, h in heads.items()]
        out.reservoir = ns(wells=wells, mesh=ns(n_res_blocks=10), trajectory_wells=reg)
        out.wells = {n: ns(geometry=ns(xyz_nodes=xyz)) for n in pipes}
        p = np.arange(10.0, max(heads.values()) + 3)[None]  # each block's index
        out.variable_units = {"pressure": "[bar]", "temperature": "[K]"}
        out.well_output_properties = lambda **_: (
            0.0,
            {"pressure": p, "temperature": p + 300, "custom": p + 1},
        )
        out.well_output_to_vtp(ith_step=0)

    write({"D": 10}, ["D"])
    write_lines_vtp(
        str(tmp_path / "ref.vtp"),
        xyz * [1, 1, -1],
        {
            "pressure[bar]": [10.0, 11, 12],
            "temperature[K]": [310.0, 311, 312],
            "custom": [11.0, 12, 13],
        },
    )
    text = (tmp_path / "vtp_files/solution_well_D_ts0.vtp").read_text()
    assert text == (tmp_path / "ref.vtp").read_text()
    write({"E": 10, "D": 12, "F": 15}, ["D", "F"], F=ns(vtk_z=1.0))
    for name, z, p in (("D", -1, [12, 13, 14]), ("F", 1, [15, 16, 17])):
        points, _, d = read_vtp(tmp_path / f"vtp_files/solution_well_{name}_ts0.vtp")
        eq(points[:, 2], z * xyz[:, 2])
        eq(d["pressure[bar]"], p)
        eq(d["temperature[K]"], np.asarray(p) + 300)
        eq(d["custom"], np.asarray(p) + 1)


def test_epm_legacy_equivalence(tmp_path):
    """A vertical S column with a legacy ms_epm=True well and with a trajectory 'cells' well through the cell
    centres (the legacy diameters, WID 0): the mesh arrays are equal, except WI rounding and the well blocks'
    rock_cond (the legacy body blocks copy their cell's, explicit blocks have none; both inert at porosity 1), and
    so are the solutions after 10 steps."""

    def legacy(res):
        res.add_well("P")
        for k in range(1, 6):
            res.add_perforation("P", (2, 2, k), ms_epm=True)

    def trajectory(res):
        traj = Trajectory.from_xyz([[150, 150, 1990.0], [150, 150, 2060.0]])
        add_trajectory_well(res, "P", traj, diameter=0.1524, tubing_id=0.15)

    models = []
    for add in (legacy, trajectory):
        res = struct(3, 3, 5, 100.0, 100.0, 10.0, start_z=2000.0, rcond=150.0)
        models.append(RunModel(res, add, tmp_path / add.__name__))
    a, b = (m.reservoir.mesh for m in models)
    for key in ("depth", "volume", "poro", "op_num", "heat_capacity", "mob_multiplier",
                "block_m", "block_p", "tranD"):  # fmt: skip
        eq(getattr(a, key), getattr(b, key), err_msg=key)
    np.testing.assert_allclose(b.tran, a.tran, rtol=1e-14, atol=0)
    wells = np.arange(a.n_blocks) >= a.n_res_blocks
    rock = [np.asarray(m.rock_cond)[: a.n_blocks] for m in (a, b)]
    eq(rock[0][~wells], rock[1][~wells])
    assert np.all(rock[1][wells] == 0) and np.all(rock[0][wells][1:] == 150.0)
    x = [m.steps(10) for m in models]
    np.testing.assert_allclose(x[1], x[0], rtol=1e-10, atol=0)
    assert x[0][2 * 4] < 249.0  # the well's top cell drains


@pytest.mark.parametrize("family", ["S", "C"])
def test_epm_fishbone_producer_runs_and_shuts(family, tmp_path):
    """Fishbone producers on S and C meet their BHP over 3 steps while producing; shut by
    set_connection_factors(scale=0), the S producer's records carry no rate and its wellhead almost none."""
    if family == "S":
        res = struct(3, 3, 3, 20.0, 40.0, 20.0, start_z=1000.0)
    else:
        res = cpg(size=(DX, DY, DZ))
    add = lambda r: add_trajectory_well(r, "P", fishbone_trajectory(1025.0, 30.0))
    model = RunModel(res, add, tmp_path)
    model.steps(3)
    data = model.physics.engine.time_data
    q = data["P : c 0 rate (Kmol/day)"][-1]  # < 0: producing
    assert wellhead_pressure(model, "P") == pytest.approx(200.0, rel=1e-8) and q < 0
    if family == "S":
        set_connection_factors(model, "P", scale=0)
        model.steps(1)
        rates = [v[-1] for k, v in data.items() if re.match(r"P : p \d+ c", k)]
        assert len(rates) == 2 * len(model.reservoir.wells[0].perforations)  # 2 comps
        assert not any(rates) and abs(data["P : c 0 rate (Kmol/day)"][-1]) < 1e-3 * -q
