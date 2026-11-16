"""
Tests of darts.wells.builder: the engine records and fields that write_well writes per
mesh family and the engine arrays add_wells makes of them, the options reaching
well_segments, set_connection_factors, multipliers, the guards of the adjoint, the
linear IPR and the lateral heat exchange, the atomicity of add_trajectory_wells, the
DEGENERATE diagnostic, the report and VTP output, the equivalence of a trajectory EPM
well with a legacy add_perforation well, and short runs of EPM and DFM producers.
Expected values follow from the rules of write_well and well_segments, applied here to
the geometry tables and the mesh.
"""

import re
from types import SimpleNamespace

import numpy as np
import pytest

from darts.engines import ms_well, ms_well_vector, value_vector, well_control_iface
from darts.models.darts_model import DartsModel
from darts.models.dfm_pipe_model import DFMPipeModel
from darts.physics.base.physics import PhysicsBase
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
from darts.wells.well_index import projection_cf

from .conftest import hex_rows
from .test_mesh_view import (
    MPFA,
    mpfa_reservoir_module,  # noqa: F401 (a fixture)
    timer,
    unstruct,
    write_msh,
)
from .test_segments import ABAC, column, struct, vertical
from .test_well_index import DX, DY, DZ, K, cpg, radial_reservoir

EPM, DFM = ms_well.MS_Type.EPM, ms_well.MS_Type.DFM
QUIET = dict(save_well_data=False, save_well_data_after_run=False)
QUIET |= dict(save_reservoir_data=False, verbose=0)
eq = np.testing.assert_array_equal


def records(g):
    """The records of write_well: (i_w, i_r, WI = cf, WID = 2 wid) sorted, i_w the node
    row of an EPM well or the CV row - 1 of a DFM well (segment 0 is the wellhead)."""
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
    """After init_wells: every block takes its depth and volume, each record's link both
    ways carries its WI and WID, body blocks link to their outlets (head + s - 1 in a
    chain) and the wellhead has one link."""
    m, p = np.asarray(res.mesh.block_m), np.asarray(res.mesh.block_p)
    mesh = res.mesh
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


def fishbone(z=1030.0, y=20.0):
    """A vertical entry from TVD z - 40 to z at x = 5, a horizontal bore along x to
    x = 60 and four Klovning needles at each of MD 52 and 72 (x = 17 and 37)."""
    bore = Trajectory.from_xyz([[5, y, z - 40], [5, y, z], [60, y, z]])
    bore.add_fishbones([52.0, 72.0], 4, length=12.0, exit_angle=90.0, build_angle=0.0)
    return bore


def s_wells():
    """S: a fishbone tree with a heated stretch above a shut one (the root) and open
    bore beyond, its needles heated only; a 'single' well; a thermal DFM well whose last
    segment volume is enlarged between building and writing."""
    res = struct(3, 1, 3, 20.0, 100.0, 20.0, start_z=1000.0)
    comps = [Completion(30.0, 60.0, open=False), Completion(60.0, 99.0)]
    tree = add_trajectory_well(res, "T", fishbone(), comps, thermal=True)
    single = vertical(990, 1060, x=30)
    single = add_trajectory_well(res, "S", single, segmentation="single")
    dfm = build_well_geometry(res, "D", vertical(900, 1050), model="dfm", thermal=True)
    dfm.pipe_geometry.segment_volumes[-1] = 1e20
    write_well(res, dfm)
    return res, [tree, single, dfm]


def c_wells():
    """C: a deviated EPM chain and a DFM well."""
    res = cpg(K, n=3, size=(DX, DY, DZ))
    chain = Trajectory.from_xyz([[5, 5, 995.0], [85, 55, 1028.0]])
    dfm = Trajectory.from_xyz([[45, 30, 950.0], [45, 30, 1025.0]])
    chain = add_trajectory_well(res, "E", chain)
    return res, [chain, add_trajectory_well(res, "D", dfm, model="dfm")]


def u_wells(tmp_path):
    """U: two unit hexahedra whose shared face is a 1 mm fracture, crossed by a well."""
    nodes, hexes = hex_rows([0.0, 1.0, 2.0], [0.0, 1.0], [10.0, 11.0])
    blocks = [("hexahedron", hexes, [1, 1]), ("quad", [[4, 6, 7, 5]], [2])]
    write_msh(tmp_path / "frac.msh", nodes, blocks)
    tags = {"matrix": [1], "fracture": [2]}
    res = unstruct(tmp_path / "frac.msh", tags, frac_aper=1e-3)
    traj = Trajectory.from_xyz([[-0.5, 0.5, 10.5], [2.5, 0.5, 10.5]])
    return res, [add_trajectory_well(res, "F", traj)]


def sr_wells():
    res = radial_reservoir()
    return res, [add_trajectory_well(res, "R", vertical(990, 1040), thermal=True)]


def tr_wells():
    """TR: a 6-segment arc, traced along its axis by default (no trajectory), by
    add_trajectory_well and by add_trajectory_wells."""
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
    """The fields of write_well per well model and family, accepted by add_wells: an
    EPM tree with outlets and HEAT, SHUT and FLOW records, 'single', DFM wells on S
    (with the volume given at writing) and C, a FRACTURE record on U, radial records
    on SR and TR."""
    cases = dict(S=s_wells, C=c_wells, SR=sr_wells, TR=tr_wells)
    res, geometries = u_wells(tmp_path) if family == "U" else cases[family]()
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


def test_m_legacy_layout(mpfa_reservoir_module):  # noqa: F811
    """M (the model-local reservoir of models/2ph_do_thermal_mpfa): a deviated chain
    keeps the legacy layout, which add_wells_mpfa accepts; set_connection_factors
    refuses M wells."""
    mesh = str(MPFA / "meshes/wedge.msh")
    res = mpfa_reservoir_module.UnstructReservoir("mpfa", mesh, n_vars=3)
    mesh_view(res, z_down=True)  # gravity is off
    xyz = [[100.0, 200.0, -2.0], [500.0, 650.0, 4.0], [900.0, 700.0, 12.0]]
    g = add_trajectory_well(res, "M", Trajectory.from_xyz(xyz))
    check_fields(res.wells[0], g)
    res.mesh.add_wells_mpfa(ms_well_vector(res.wells), 0)
    with pytest.raises(NotImplementedError, match="TPFA"):
        set_connection_factors(SimpleNamespace(reservoir=res), "M", scale=0)


def test_set_connection_factors(monkeypatch):
    """A path A -> B -> A -> C gives cell A two records (one per visit), here written
    from a table of other code in reverse order: set_connection_factors writes both
    directions of every record's link, and nothing else, the WIs of well.perforations
    and connections['cf'], then pushes mesh.tran to a GPU engine; cf_open restores them;
    a well without records takes nothing. A well not in the mesh (before init_wells, or
    written after it), a legacy well and an unknown name raise, as does a second 'T'."""
    res = struct(2, 1, 2, 10.0, 10.0, 10.0, start_z=1000.0)
    res.add_well("L")
    res.add_perforation("L", (2, 1, 2))
    g = build_well_geometry(res, "T", Trajectory.from_xyz(ABAC))
    g.connections = {k: v[::-1] for k, v in g.connections.items()}
    w = write_well(res, g)
    assert list(w.perforations) == records(g) and sum(g.connections["cell"] == 0) == 2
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
    set_connection_factors(model, "T", scale=scale)
    eq([p[2] for p in w.perforations], cf * scale)
    eq(g.connections["cf"], cf * scale)
    new = {(w.well_body_idx + i_w, i_r): wi for i_w, i_r, wi, _ in w.perforations}
    new |= {(i_r, b): wi for (b, i_r), wi in new.items()}  # both directions
    links = zip(res.mesh.block_m, res.mesh.block_p, strict=True)
    eq(tran, [new.get(ab, t) for ab, t in zip(links, before, strict=True)])
    set_connection_factors(model, "E")
    set_connection_factors(model, "T", cf=g.connections["cf_open"])
    eq(tran, before)
    assert [d for d, _ in pushed] == ["tran_d"] * 3
    eq(pushed[-1][1], before)  # mesh.tran after the write
    with pytest.raises(ValueError, match="well of that name"):
        write_well(res, g)
    add_trajectory_well(res, "Q", Trajectory.from_xyz(ABAC))
    with pytest.raises(RuntimeError, match="after init"):
        set_connection_factors(model, "Q", scale=0)
    for name in ("L", "X"):
        with pytest.raises(ValueError, match="not written"):
            set_connection_factors(model, name, scale=0)


def test_multipliers_apply_once():
    """A cell split between completions (skin 0, multiplier 1) and (skin 5, multiplier
    2), 5 m each: the written WI is CF_A + 2 CF_B."""
    res = struct(2, 1, 1, 100.0, 100.0, 10.0, perm=(100.0,) * 3, start_z=1000.0)
    traj = Trajectory.from_xyz([[50, 50, 995.0], [50, 50, 1010.0]])  # MD 5-15 in it
    comps = [Completion(0.0, 10.0), Completion(10.0, 20.0, skin=5.0, multiplier=2.0)]
    add_trajectory_well(res, "P", traj, comps)
    k, D, rw = np.diag([100.0] * 3), [100.0, 100.0, 10.0], 0.2159 / 2
    cf = lambda skin: projection_cf([0, 0, 5.0], k, D, rw, skin)[0][0]
    wi = res.wells[0].perforations[0][2]
    assert wi == pytest.approx(cf(0) + 2 * cf(5), rel=1e-13)


def test_trajectory_pipe_geometry():
    """The interface inclinations of a DFM well's TrajectoryPipeGeometry make cos(θ)
    times the centroid distance the node TVD difference (1e-12), also on the rising leg
    of a closed loop (θ > 90 degrees); a node TVD change beyond the MD between the
    nodes (8 m over 7.5 m) raises, naming them."""
    from darts.pipes.define_pipe_geometry import TrajectoryPipeGeometry

    res = struct(3, 1, 2, 20.0, 20.0, 10.0, start_z=1000.0)
    loop = [[5, 10, 990], [5, 10, 1015], [55, 10, 1015], [55, 10, 990]]
    options = dict(model="dfm", thermal=True, roughness=1e-4)
    g = build_well_geometry(res, "U", Trajectory.from_xyz(loop), [], **options)
    pipe = g.pipe_geometry
    dz = np.cos(pipe.inclination_angle_radian) * pipe.D[1:-1]
    np.testing.assert_allclose(dz, np.diff(pipe.TVD_segments), rtol=0, atol=1e-12)
    assert pipe.inclination_angle_degree.max() > 90 and pipe.conducts_to_cells
    assert pipe.wall_roughness == 1e-4
    eq(pipe.xyz_nodes, g.segments["xyz_face"])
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
    """With trajectory wells, adjoint WI controls raise, from both entry points, for a
    cell perforated twice over all wells (trajectory wells sharing cells [1, 2, 2, 3],
    a trajectory and a legacy well), a multi-block well, a zero-WI record and a DFM
    well. Legacy wells sharing a cell without trajectory wells, a legacy multi-block
    well beside a trajectory well, and single-block trajectory wells with unique cells
    pass; the ranking is then a permutation in the get_wells_tran order."""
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
    """A linear IPR raises for a DFM record whose node is 2 mm off its cell's depth
    (TD 4 mm above the cell bottom), whose well (thermal=False) does not conduct heat;
    numerical lateral heat links raise for a well whose records do (thermal=True); the
    semi-analytical earth model takes the per-segment lengths L of earth_thermal_props,
    one per segment, and the segment lengths without them."""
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
    earth = lambda p, **kw: lateral.SemiAnalyticalWellLateralHeatTransfer(
        "H", pipe, p, 0.3, Ui=1.0, **kw
    )
    half = props | {"L": props["L"] / 2}  # not the segment lengths
    eq(earth(half, perforated_segments=linked).segment_lengths, half["L"])
    with pytest.raises(AssertionError, match="one length per"):
        earth(props | {"L": props["L"][1:]})
    props.pop("L")
    eq(earth(props).segment_lengths, pipe.segment_lengths)


def test_add_trajectory_wells_is_atomic(monkeypatch):
    """A failing well (no connection, or a name in use) leaves reservoir.wells as it
    was; otherwise the wells are written in dict order from one trace with their
    node_depth, per-well options taking precedence over common ones; the tracer index
    is released at the end, also after a failure."""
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
    """A DEGENERATE piece (on a cell closure that no perturbation resolves) raises,
    naming branch, MD range and the cells whose closure holds it."""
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
    """build_well_geometry traces with the given view and node_depth and hands the view
    and every option but the pipe's roughness to well_segments."""
    res, traj, seen = column([10.0] * 3), vertical(990.0, 1030.0), {}
    t = mesh_view(res).trace(traj)
    view = SimpleNamespace(family="X", trace=lambda *a: seen.update(trace=a) or t)
    spy = lambda _, view, *args, **kw: (seen.update(kw, view=view), {}, {})
    monkeypatch.setattr("darts.wells.builder.well_segments", spy)
    keys = set(build_well_geometry.__kwdefaults__) - {"roughness", "view", "intervals"}
    opts = {k: object() for k in keys}  # a sentinel per option
    build_well_geometry(res, "P", traj, view=view, **opts)
    assert seen == dict(opts, view=view, name="P", trace=(traj, opts["node_depth"]))


def vtp_points(path):
    """Points of a VTP file of write_lines_vtp."""
    pattern = r'NumberOfComponents="3" format="ascii">(.*?)</DataArray>'
    return np.loadtxt(re.search(pattern, path.read_text(), re.S).group(1).split("\n"))


def test_summary_and_vtp(tmp_path):
    """summary() reports path lengths per region and records per kind, and warns about
    gaps from 1 mm on; write_vtp writes each branch through its piece ends and nodes in
    the host's VTK frame: z = TVD on S, z = -TVD on C, laterals to files of their
    own."""
    res, comp = column([10.0] * 3), [Completion(20.0, 99.0)]
    g = add_trajectory_well(res, "P", vertical(990.0, 1050.0), comp, thermal=True)
    text = g.summary()
    assert "active 30, inactive 0, gap 0, outside 30" in text
    assert "FLOW 2, SHUT 0, HEAT 1, FRACTURE 0" in text
    g.stats["gap_length"] = 1e-3
    with pytest.warns(UserWarning, match="0.001 m of path in gaps"):
        g.summary()
    g.write_vtp(str(tmp_path / "p.vtp"))
    z = [990, 1000, 1005, 1010, 1015, 1020, 1025, 1030, 1050]  # piece ends and nodes
    eq(vtp_points(tmp_path / "p.vtp")[:, 2], z)
    traj = Trajectory.from_xyz([[5, 5, 995.0], [85, 5, 1025.0]])
    traj.add_branch([[45, 5, 1010.0], [45, 25, 1010.0]])
    g = add_trajectory_well(cpg(K, n=3, size=(DX, DY, DZ)), "C", traj)
    g.write_vtp(str(tmp_path / "c.vtp"))
    eq(vtp_points(tmp_path / "c.vtp")[[0, -1], 2], [-995.0, -1025.0])
    eq(vtp_points(tmp_path / "c_b1.vtp")[[0, -1], 1], [5.0, 25.0])


class Water(DartsModel):
    """Single-phase water (the dead-oil physics of models/2ph_do without oil) in a
    given reservoir with wells written by add(reservoir), producers under BHP control,
    fixed time steps dt [day]; initialized, with output to folder."""

    def __init__(self, reservoir, add, folder, bhp=200.0, dt=1e-3):
        from darts.physics.dead_oil import DeadOilProperties
        from darts.physics.properties.basic import ConstFunc, PhaseRelPerm
        from darts.physics.properties.density import DensityBasic

        super().__init__()
        self.reservoir, self.add, self.bhp, self.dt = reservoir, add, bhp, dt
        names, phases = ["w", "o"], ["wat", "oil"]
        pc = DeadOilProperties(phases, names, np.ones(2), eps_z=1e-14, temperature=1.0)
        pc.density_ev = dict(wat=DensityBasic(1014, 1e-5), oil=DensityBasic(500, 5e-3))
        pc.viscosity_ev = dict(wat=ConstFunc(0.3), oil=ConstFunc(0.03))
        pc.rel_perm_ev = {p: PhaseRelPerm(p, 0.1, 0.1) for p in phases}
        axes = dict(axes_step=[2.5, 2.5e-3], axes_origin=[0.0, 1e-14], epsilon_z=1e-14)
        spec = PhysicsBase.StateSpecification.P
        self.physics = PhysicsBase(names, phases, self.timer, state_spec=spec, **axes)
        self.physics.add_property_region(pc)
        self.init()
        self.set_output(output_folder=str(folder), save_initial=False)

    def set_solver(self):
        self.ts_control.dt_first = self.ts_control.dt_max = self.dt
        super().set_solver()

    def set_wells(self):
        self.add(self.reservoir)

    def set_initial_conditions(self):
        values = {"pressure": 250.0, "w": 1 - 1e-13}
        self.physics.set_initial_conditions_from_array(self.reservoir.mesh, values)

    def set_well_controls(self):
        bhp = dict(control_type=well_control_iface.BHP, is_inj=False, target=self.bhp)
        for w in self.reservoir.wells:
            self.physics.set_well_controls(wctrl=w.control, **bhp)

    def steps(self, n):
        self.run(n * self.dt, **QUIET)
        return np.asarray(self.physics.engine.X)


def wellhead_pressure(model, name):
    w = model.reservoir.get_well(name)
    return np.asarray(model.physics.engine.X)[w.well_head_idx * model.physics.n_vars]


def test_epm_legacy_equivalence(tmp_path):
    """A vertical S column with a legacy ms_epm=True well and with a trajectory 'cells'
    well through the cell centres (the legacy diameters, WID 0): the mesh arrays are
    equal, except WI rounding and the well blocks' rock_cond (the legacy body blocks
    copy their cell's, explicit blocks have none; both inert at porosity 1), and so
    are the solutions after 10 steps."""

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
        models.append(Water(res, add, tmp_path / add.__name__))
    a, b = (m.reservoir.mesh for m in models)
    for key in ("depth", "volume", "poro", "op_num", "heat_capacity", "mob_multiplier"):
        eq(getattr(a, key), getattr(b, key), err_msg=key)
    for key in ("block_m", "block_p", "tranD"):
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
    """Fishbone producers on S and C meet their BHP over 3 steps while producing; shut
    by set_connection_factors(scale=0), the S producer's records carry no rate and its
    wellhead almost none."""
    if family == "S":
        res = struct(3, 3, 3, 20.0, 40.0, 20.0, start_z=1000.0)
    else:
        res = cpg(K, n=3, size=(DX, DY, DZ))
    add = lambda r: add_trajectory_well(r, "P", fishbone(1025.0, 30.0))
    model = Water(res, add, tmp_path)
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


class PipeWater(DFMPipeModel):
    """A DFM producer on S under wellhead-pressure control, with the water physics of
    models/dfm_well/1ph_1comp_u_shaped_well (IAPWS, PT)."""

    def __init__(self):
        from dartsflash.components import CompData
        from dartsflash.libflash import EoS
        from dartsflash.mixtures import IAPWS, DARTSFlash

        from darts.physics.base.property_container import PropertyContainer
        from darts.physics.iapws_physics import IAPWSPhysics
        from darts.physics.properties.basic import ConstFunc, PhaseRelPerm
        from darts.physics.properties.eos_properties import EoSDensity, EoSEnthalpy
        from darts.physics.properties.viscosity import MaoDuan2009
        from darts.pipes.interfacial_tension import IFT_multicomponent_MCM

        super().__init__()
        rock = dict(perm=(100.0,) * 3, start_z=1000.0, hcap=2200.0, rcond=181.44)
        self.reservoir = struct(3, 3, 3, 20.0, 20.0, 20.0, **rock)
        self.reservoir.grav_acceleration_for_spe = 9.80665
        phases, spec = ["G", "L"], PhysicsBase.StateSpecification.PT
        axes = dict(axes_step=[0.1, 2.0], axes_origin=[1.0, 273.15])
        self.physics = IAPWSPhysics(phases, self.timer, state_spec=spec, **axes)
        mw = CompData(["H2O"], setprops=True).Mw
        pc = PropertyContainer(phases, ["H2O"], mw, eps_z=1e-11, rock_comp=0)
        mixture = IAPWS(iapws_ideal=True, ice_phase=False)
        mixture.init_flash(flash_type=DARTSFlash.FlashType.PTFlash)
        self.physics.set_mixture(mixture)
        pc.flash_ev, iapws = self.physics.get_flash_ev(), mixture.eos["IAPWS"]
        roots = dict(G=EoS.RootFlag.MAX, L=EoS.RootFlag.MIN)
        eos = {p: dict(eos=iapws, root_flag=r) for p, r in roots.items()}
        pc.density_ev = {p: EoSDensity(**kw) for p, kw in eos.items()}
        pc.enthalpy_ev = {p: EoSEnthalpy(**kw) for p, kw in eos.items()}
        pc.viscosity_ev = dict(G=ConstFunc(0.01), L=MaoDuan2009(["H2O"]))
        pc.conductivity_ev = dict(G=ConstFunc(0.0), L=ConstFunc(0.56 * 86.4))
        kinds = dict(G="gas", L="oil")
        pc.rel_perm_ev = {p: PhaseRelPerm(k, 0, 0, 1.0) for p, k in kinds.items()}
        pc.IFT_ev = IFT_multicomponent_MCM(["H2O"])
        self.physics.add_property_region(pc)
        self.ts_control.dt_first, self.ts_control.dt_max = 1 / 86400, 10 / 86400

    def set_solver(self):
        from darts.linear_solvers import SuperLUSolverSpec
        from darts.nonlinear_solvers import ChopSpec, NewtonSolver

        super().set_solver()
        newton = dict(tolerance=1e-3, max_iterations=20, chop=ChopSpec(mode="local"))
        self.nonlinear_solver = NewtonSolver(coupled_well_res_norm_method=2, **newton)
        self.linear_solver.spec = SuperLUSolverSpec(tolerance=1e-4, max_iterations=20)

    def set_wells(self):
        from darts.pipes.pipe import Pipe
        from darts.pipes.set_initial_conditions import LinearAmbientTemperature

        traj = Trajectory.from_xyz([[30, 30, 960.0], [30, 30, 1050.0]])
        comp = [Completion(40.0, 90.0)]
        pipe = add_trajectory_well(self.reservoir, "P", traj, comp, model="dfm")
        pipe = pipe.pipe_geometry
        fluid = {"phases_names": ["L"], "phases_compositions": [[1.0]]}
        fluid["pipe_intervals"] = [[960.0, 1050.0]]  # TVDs are absolute
        head = (96.0, 330.0, 0.0, 0)  # pressure, temperature, gradient, segment
        ic = LinearAmbientTemperature("P", pipe, self.physics, *head, fluid)
        dfm = dict(drift_flux_model="tang_2019")
        self.wells = {"P": Pipe("P", pipe, self.physics, self.reservoir, ic, **dfm)}

    def set_initial_conditions(self):
        mesh = self.reservoir.mesh
        depth = np.asarray(mesh.depth)[: mesh.n_res_blocks]
        values = {"pressure": 1.0 + 0.0961 * depth, "temperature": 330.0 + 0 * depth}
        self.physics.set_initial_conditions_from_array(mesh, values)
        for w in self.reservoir.wells:
            ic = self.wells[w.name].initial_conditions.initial_conditions_vector
            w.init_state = value_vector(ic)

    def set_well_controls(self):
        whp = dict(control_type=well_control_iface.BHP, is_inj=False, target=90.0)
        self.physics.set_well_controls(wctrl=self.reservoir.wells[0].control, **whp)


def test_dfm_producer_runs(tmp_path):
    """A DFM producer on S (DFMPipeModel, Pipe with drift_flux_model='tang_2019') meets
    its wellhead pressure over 3 steps and draws down its perforated cells."""
    model = PipeWater()
    model.init()
    model.set_output(output_folder=str(tmp_path), save_initial=False)
    p0 = np.asarray(model.physics.engine.X)[::2].copy()
    for _ in range(3):
        model.run(1 / 86400, **QUIET)  # one step of dt_first
    assert wellhead_pressure(model, "P") == pytest.approx(90.0, rel=1e-8)
    cells = [p[1] for p in model.reservoir.wells[0].perforations]
    p = np.asarray(model.physics.engine.X)[::2]
    assert len(cells) and np.all(p[cells] < p0[cells])
