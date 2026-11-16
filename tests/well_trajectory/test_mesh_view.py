"""
Unit tests of darts.wells.mesh_view: dispatch per mesh family, trace frames, engine ids
and depths, the S depth policy, the radial axis rules (SR, TR), fractures and per-cell
frames and tensors. Expected values come from the reservoir classes and loaders, from
analytic geometry or from another family traced on the same geometry, never from the
view itself.
"""

import importlib
import sys
import types
import warnings
from pathlib import Path

import numpy as np
import pytest

from darts.wells import Trajectory, mesh_view, release

from .conftest import HEX_IJK, TETS, hex_rows

discretizer = pytest.importorskip("darts.discretizer")
W = discretizer.WellCellSource
# the module, which the package attribute darts.wells.mesh_view (the function) shadows
mv = importlib.import_module("darts.wells.mesh_view")
MODELS = Path(__file__).resolve().parents[2] / "models"
MPFA = MODELS / "2ph_do_thermal_mpfa"
XE = [0.0, 100.0, 101.0, 150.0]
YE = [0.0, 1.0, 50.0]
ZE = [2000.0, 2010.0, 2010.5, 2030.0]
LO, HI = [-10, -5, 1995], [160, 55, 2035]
KEYS = ("branch", "chord", "cell", "local", "flag", "visit")
BOUNDARY = [991, 992, 993, 994, 995, 996]
MATRIX = {"matrix": [99991]}
GRAVITY = 9.80665e-5


def eq(actual, desired):
    np.testing.assert_array_equal(actual, desired)


def timer():
    from darts.engines import timer_node

    t = timer_node()
    t.node["initialization"] = timer_node()
    return t


def struct(nx, ny, nz, dx, dy, dz, **kw):
    """An initialized StructReservoir; dx, dy, dz per cell (KJI) or scalars."""
    from darts.reservoirs.struct_reservoir import StructReservoir

    res = StructReservoir(timer(), nx, ny, nz, dx, dy, dz, 100.0, 50.0, 10.0, 0.2, **kw)
    with warnings.catch_warnings():  # "identical depth values" of constant depths
        warnings.simplefilter("ignore")
        res.init_reservoir()
    return res


def tensor_box(actnum=1):
    """The unequal 3 x 2 x 3 grid as S: dx(i), dy(j), dz(k), start_z 2000 m."""
    d = [np.diff(e) for e in (XE, YE, ZE)]
    dx, dy, dz = (np.broadcast_to(a, (3, 2, 3)).copy() for a in np.ix_(*d))
    return struct(3, 2, 3, dx, dy, dz, start_z=ZE[0], actnum=actnum)


def axes(mapaxes):
    """Origin and unit grid axes, in map coordinates, of a MAPAXES record."""
    y1, o, x1 = np.reshape(mapaxes, (3, 2))
    return o, (x1 - o) / np.linalg.norm(x1 - o), (y1 - o) / np.linalg.norm(y1 - o)


def cpg(mapaxes=None, perm=(100.0, 50.0, 10.0), actnum=None):
    """The same grid as CPG (gen_cpg_grid), COORD mapped to the map frame of mapaxes."""
    from darts.reservoirs.cpg_reservoir import CPG_Reservoir
    from darts.tools.gen_cpg_grid import gen_cpg_grid

    d = [np.diff(e) for e in (XE, YE, ZE)]
    g = gen_cpg_grid(3, 2, 3, *d, *perm, 0.2, start_z=ZE[0])
    if mapaxes is not None:
        o, ex, ey = axes(mapaxes)
        c = g["COORD"].reshape(-1, 2, 3)
        c[:, :, :2] = o + c[:, :, :1] * ex + c[:, :, 1:2] * ey
    if actnum is not None:
        g["ACTNUM"] = np.asarray(actnum, dtype=g["ACTNUM"].dtype)
    res = CPG_Reservoir(timer(), g)
    res.init_reservoir()
    return res


def write_msh(path, points, blocks):
    """A gmsh 2.2 file of blocks (meshio cell type, rows, physical tags)."""
    import meshio

    cells = [(kind, np.asarray(rows)) for kind, rows, _ in blocks]
    tags = [np.asarray(t) for _, _, t in blocks]
    data = {"gmsh:physical": tags, "gmsh:geometrical": tags}
    mesh = meshio.Mesh(points, cells, cell_data=data)
    meshio.write(path, mesh, file_format="gmsh22", binary=False)


def unstruct(path, tags, load_only=False, **kw):
    """An UnstructReservoir, initialized or with its loader run only (no conn_mesh)."""
    from darts.reservoirs.mesh.unstruct_discretizer import UnstructDiscretizer
    from darts.reservoirs.unstruct_reservoir import UnstructReservoir

    res = UnstructReservoir(timer(), str(path), 100.0, 50.0, 10.0, 0.2, **kw)
    res.physical_tags.update(tags)
    if load_only:
        res.discretizer = UnstructDiscretizer(str(path), res.physical_tags)
        res.discretizer.load_mesh(100.0, 50.0, 10.0, kw.get("frac_aper", 0))
    else:
        res.init_reservoir()
    return res


def assert_same_tables(a, b, atol=1e-9):
    for key in KEYS:
        np.testing.assert_array_equal(a[key], b[key], err_msg=key)
    for key in ("md0", "md1", "p0", "p1"):
        np.testing.assert_allclose(a[key], b[key], rtol=0, atol=atol, err_msg=key)


@pytest.fixture(scope="module")
def mpfa_reservoir_module():
    """The model-local reservoir module of models/2ph_do_thermal_mpfa (which edits
    sys.path on import)."""
    path = list(sys.path)
    spec = importlib.util.spec_from_file_location("local_res", MPFA / "reservoir.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    sys.path[:] = path
    return module


# --- dispatch -------------------------------------------------------------------------


def test_flags_and_dispatch():
    """Flags equal the tracer's; library classes get their family; a user view is cached
    and returned and release() drops the cache; unsupported reservoirs raise with the
    view= advice."""
    from darts.reservoirs.unstruct_radial_reservoir import UnstructRadialReservoir
    from darts.reservoirs.unstruct_reservoir_mech import UnstructReservoirMech

    flags = ("GAP", "OUTSIDE", "OVERLAP", "BOUNDARY", "DEGENERATE")
    assert [getattr(mv, f) for f in flags] == [getattr(W, f) for f in flags]
    assert mv.INACTIVE not in [getattr(W, f) for f in flags]
    s = tensor_box()
    v = mesh_view(s)
    assert (v.family, v.node_depth) == ("S", "path") and mesh_view(s) is v
    assert isinstance(v, mv.MeshView) and mesh_view(cpg()).family == "C"
    release(s)
    assert mesh_view(s) is not v

    class UserView:
        family, node_depth = "X", "path"

        def trace(self, trajectories, node_depth=None): ...

        def cells(self, ids, perm_axes="model", frame=None): ...

        def node_tvd(self, cells, tvd, node_depth=None): ...

    user = UserView()
    assert mesh_view(s, view=user) is user and mesh_view(s) is user
    with pytest.raises(TypeError, match="MeshView"):
        mesh_view(s, view=object())
    release(s)
    with pytest.raises(ValueError, match="z_down"):
        mesh_view(s, z_down=True)
    radial = object.__new__(UnstructRadialReservoir)
    radial.cache = False  # read by ReservoirBase.__del__
    with pytest.raises(ValueError, match="UnstructRadialReservoir.*view="):
        mesh_view(radial)
    pm = object.__new__(UnstructReservoirMech)
    pm.discretizer_name = "pm_discretizer"
    with pytest.raises(NotImplementedError, match="mech_discretizer"):
        mesh_view(pm)
    with pytest.raises(TypeError, match="no mesh view.*view="):
        mesh_view(types.SimpleNamespace(discr_type="mpfa"))
    s.is_cpg = True
    with pytest.raises(ValueError, match="is_cpg"):
        mesh_view(s)


# --- S depth policy -------------------------------------------------------------------


def bo3(**kw):
    """The 10 x 10 x 3 grid of models/3ph_bo: dz 6/9/15 m, dx = dy = 300 m."""
    return struct(10, 10, 3, 300.0, 300.0, np.repeat([6.0, 9.0, 15.0], 100), **kw)


VERTICAL = Trajectory.from_xyz([[150.0, 150.0, 2530.0], [150.0, 150.0, 2575.0]])


def test_s_depth_policy_3ph_bo():
    """The shipped depth 2540/2548/2560 is accepted: c = 2537.5, residual -0.5 m in
    layer 0 (0 below), EPM node TVD = path TVD + r (NaN without a cell). Depth = centre
    + 2537.5 and start_z = 2537 without depth give r = 0."""
    v = mesh_view(bo3(depth=np.repeat([2540.0, 2548.0, 2560.0], 100)))
    t = v.trace(VERTICAL)
    assert v.c == 2537.5
    eq(t["cell"], [-1, 0, 100, 200, -1])
    eq(t["md0"], [0.0, 7.5, 13.5, 22.5, 37.5])
    eq(t["p1"][:, 2], [2537.5, 2543.5, 2552.5, 2567.5, 2575.0])
    eq(t["flag"], [mv.OUTSIDE, 0, 0, 0, mv.OUTSIDE])
    eq(t["visit"], [0, 1, 2, 3, 4])
    assert t["stats"]["depth_residual"] == 0.5 and t["stats"]["depth_shift"] == 2537.5
    c = v.cells([0, 100, 200])
    eq(c["residual"], [-0.5, 0.0, 0.0])
    eq(c["depth"], [2540.0, 2548.0, 2560.0])
    tvd = np.array([2540.5, 2548.0, 2560.0, 2570.0])  # path TVD at the layer centres
    eq(v.node_tvd([0, 100, 200, -1], tvd), tvd + [-0.5, 0, 0, np.nan])
    eq(v.node_tvd([0, 100, 200, -1], tvd, "cell"), [*c["depth"], np.nan])
    centres = np.repeat([3.0, 10.5, 22.5], 100)
    for kw in ({"depth": centres + 2537.5}, {"start_z": 2537.0}):
        v = mesh_view(bo3(**kw))
        t = v.trace(VERTICAL)
        assert np.all(v.cells(np.arange(300))["residual"] == 0)
        assert t["stats"]["depth_residual"] == 0
        eq(t["cell"], [-1, 0, 100, 200, -1])


def test_s_one_inconsistent_cell():
    """A depth typo in one cell of 3ph_bo, (9, 9, 1) at 2539 m (1 m above (9, 9, 0), r =
    -9 m), changes neither the deck's frame nor its orientation: a well in column (0, 0)
    is traced at c in both modes; a well through the cell raises for 'path' and warns
    for 'cell'."""
    depth = np.repeat([2540.0, 2548.0, 2560.0], 100)
    depth[199] = 2539.0
    v = mesh_view(bo3(depth=depth))
    for node_depth in ("path", "cell"):
        t = v.trace(VERTICAL, node_depth)
        eq(t["cell"], [-1, 0, 100, 200, -1])
        assert t["stats"]["depth_shift"] == 2537.5
    typo = Trajectory.from_xyz([[2850.0, 2850.0, 2530.0], [2850.0, 2850.0, 2575.0]])
    with pytest.raises(ValueError, match=r"\(9, 9, 1\).*r = -9 m"):
        v.trace(typo)
    with pytest.warns(UserWarning, match=r"\(9, 9, 1\).*nodes take the cell depths"):
        eq(v.trace(typo, "cell")["cell"], [-1, 99, 199, 299, -1])


def test_s_constant_depth_raises_and_cell_mode():
    """One depth over 5 layers (CoaxWell-like): c = 1990, r = 8/4/0/-4/-8 m. A well
    crossing layer 0 raises naming c, r and the layer; with node_depth='cell' it warns,
    traces in the start_z frame (c = 0) and its nodes take the model's 2000 m, also
    with 2 layers (r = ±dz/2). A well in the consistent middle layer only is accepted."""
    v = mesh_view(struct(2, 2, 5, 10.0, 10.0, 4.0, depth=2000.0))
    eq(v.cells(np.arange(0, 20, 4))["residual"], [8, 4, 0, -4, -8])
    with pytest.raises(ValueError, match=r"layer k = 0.*r = \+8 m.*c = 1990 m"):
        v.trace(Trajectory.from_xyz([[5.0, 5.0, 1985.0], [5.0, 5.0, 2015.0]]))
    t = v.trace(Trajectory.from_xyz([[1.0, 5.0, 2000.0], [19.0, 5.0, 2000.0]]))
    eq(t["cell"], [8, 9])
    assert t["stats"]["depth_residual"] == 0
    start_z_frame = Trajectory.from_xyz([[5.0, 5.0, -5.0], [5.0, 5.0, 25.0]])
    for nz in (5, 2):
        v = mesh_view(struct(2, 2, nz, 10.0, 10.0, 20.0 / nz, depth=2000.0))
        with pytest.warns(UserWarning, match="start_z frame"):
            t = v.trace(start_z_frame, "cell")
        eq(t["cell"], [-1, *(4 * np.arange(nz)), -1])
        assert t["stats"]["depth_shift"] == 0
        eq(v.node_tvd(t["cell"][1:-1], t["p0"][1:-1, 2], "cell"), 2000)


def test_s_k_upward_raises():
    """A depth decreasing with k (SPE11b-like) raises, also with node_depth='cell'."""
    depth = np.repeat(1200.0 - 10 * np.arange(4), 2)
    v = mesh_view(struct(2, 1, 4, 10.0, 1.0, 10.0, depth=depth))
    well = Trajectory.from_xyz([[5.0, 0.5, 1150.0], [5.0, 0.5, 1250.0]])
    for node_depth in ("path", "cell"):
        with pytest.raises(ValueError, match="decreases with k"):
            v.trace(well, node_depth)


def test_s_rejects_non_tensor_grids():
    """Pseudo-radial S (dy varying with i), dx varying with j and engine cell counts
    other than the active cell count (LGR variants) are rejected."""
    with pytest.raises(ValueError, match="dy must depend on j only.*view="):
        mesh_view(struct(3, 1, 1, 1.0, np.array([1.0, 2.0, 4.0]), 1.0))
    with pytest.raises(ValueError, match="dx must depend on i only"):
        mesh_view(struct(1, 2, 1, np.array([1.0, 2.0]), 1.0, 1.0))
    lgr = struct(2, 1, 1, 1.0, 1.0, 1.0)  # an engine cell beyond the active grid cells
    lgr.discretizer.local_to_global = lgr.discretizer.local_to_global[:1]
    with pytest.raises(ValueError, match="2 engine cells, 1 active"):
        mesh_view(lgr)


# --- one box three ways, CPG frames ---------------------------------------------------


def test_one_box_as_s_c_u(tmp_path):
    """The unequal grid as S, as CPG (gen_cpg_grid) and as hexahedra (gmsh file, U):
    identical interval tables (cells, engine ids, flags, visits; MD and points 1e-9 m)
    for 30 wells and a fishbone well traced in one call, and identical per-cell depths,
    frames, sizes and model tensors (U with moments and hex_ecl frames)."""
    nodes, hexes = hex_rows(XE, YE, ZE)
    write_msh(tmp_path / "box.msh", nodes, [("hexahedron", hexes, np.full(18, 7))])
    views = [mesh_view(tensor_box()), mesh_view(cpg())]
    views.append(mesh_view(unstruct(tmp_path / "box.msh", {"matrix": [7]})))
    assert [v.family for v in views] == ["S", "C", "U"]
    rng = np.random.default_rng(3)
    wells = [Trajectory.from_xyz(rng.uniform(LO, HI, (4, 3))) for _ in range(30)]
    fish = Trajectory.from_xyz([[5.0, 25.0, 1998.0], [140.0, 25.0, 2020.0]])
    fish.add_fishbones([40.0, 90.0], n_laterals=3, length=12.0, build_angle=2.0)
    tables = [v.trace(wells + [fish]) for v in views]
    for well in range(31):
        for other in tables[1:]:
            assert_same_tables(tables[0][well], other[well])
    t = tables[0][30]
    assert set(t["branch"]) == set(range(7)) and t["visit"][0] == 0
    assert np.all(np.diff(t["visit"]) >= 0)
    props = [v.cells(np.arange(18)) for v in views]
    props.append(views[2].cells(np.arange(18), frame="hex_ecl"))  # U hexahedra
    for p in props[1:]:
        for key in ("local", "depth", "R", "D", "k"):
            np.testing.assert_allclose(p[key], props[0][key], rtol=1e-12, atol=1e-12)
    eq(props[0]["D"][:3], [[100, 1, 10], [1, 1, 10], [49, 1, 10]])
    eq(props[0]["k"][0], np.diag([100.0, 50.0, 10.0]))


def test_unstruct_z_axis_from_coordinates(tmp_path):
    """A U mesh with z pointing up (all z <= 0) is traced at z = -TVD: the box mirrored
    in z gives the tables, depths and sizes (moments and hex_ecl frames) of the S box; z
    of both signs raises."""
    nodes, hexes = hex_rows(XE, YE, ZE)
    box = [("hexahedron", hexes, [7] * 18)]
    write_msh(tmp_path / "up.msh", nodes * [1, 1, -1], box)
    up = mesh_view(unstruct(tmp_path / "up.msh", {"matrix": [7]}))
    s = mesh_view(tensor_box())
    rng = np.random.default_rng(11)
    wells = [Trajectory.from_xyz(rng.uniform(LO, HI, (4, 3))) for _ in range(10)]
    for a, b in zip(up.trace(wells), s.trace(wells), strict=True):
        assert_same_tables(a, b)
    a, b = up.cells(np.arange(18)), s.cells(np.arange(18))
    for key in ("depth", "D", "k"):
        np.testing.assert_allclose(a[key], b[key], rtol=1e-12, err_msg=key)
    hex_ecl = up.cells(np.arange(18), frame="hex_ecl")
    np.testing.assert_allclose(hex_ecl["D"], b["D"], rtol=1e-12)
    write_msh(tmp_path / "both.msh", nodes - [0, 0, 2015], box)
    with pytest.raises(ValueError, match="both signs"):
        mesh_view(unstruct(tmp_path / "both.msh", {"matrix": [7]}, load_only=True))


def test_inactive_cells_s_and_c():
    """An inactive cell (ACTNUM 0) is traced with flag INACTIVE and engine id -1, MD
    continuous through it; S and C give identical tables and engine ids."""
    actnum = np.ones(18, dtype=int)
    actnum[7] = 0
    s, c = mesh_view(tensor_box(actnum)), mesh_view(cpg(actnum=actnum))
    xyz = [[100.5, 0.5, 1990.0], [100.5, 0.5, 2010.25], [100.5, 0.5, 2040.0]]
    a, b = s.trace(Trajectory.from_xyz(xyz)), c.trace(Trajectory.from_xyz(xyz))
    assert_same_tables(a, b)
    eq(a["cell"], [-1, 1, 7, 7, 13, -1])
    eq(a["local"], [-1, 1, -1, -1, 12, -1])
    eq(a["visit"], [0, 1, 2, 2, 3, 4])
    eq(a["flag"], [mv.OUTSIDE, 0, mv.INACTIVE, mv.INACTIVE, 0, mv.OUTSIDE])
    assert np.isnan(s.cells([7])["depth"][0])


def test_flag_counts_per_well():
    """Wells traced in one call count their own BOUNDARY, OVERLAP and DEGENERATE rows:
    a well on a pillar has BOUNDARY rows, a well inside a column none."""
    inside = Trajectory.from_xyz([[50.0, 0.5, 1990.0], [50.0, 0.5, 2040.0]])
    pillar = Trajectory.from_xyz([[100.0, 1.0, 1990.0], [100.0, 1.0, 2040.0]])
    a, b = mesh_view(tensor_box()).trace([inside, pillar])
    eq([a["stats"][k] for k in ("n_boundary", "n_overlap", "n_degenerate")], 0)
    assert b["stats"]["n_boundary"] == np.count_nonzero(b["flag"] & mv.BOUNDARY) > 0


SHEARED = (2060.0, 3080.0, 2000.0, 3000.0, 2100.0, 3000.0)  # e_y = (0.6, 0.8)
ROTATED = (1950.0, 3000 + 50 * 3**0.5, 2000.0, 3000.0, 2000 + 50 * 3**0.5, 3050.0)


@pytest.mark.parametrize("mapaxes", [SHEARED, ROTATED], ids=["sheared", "rotated_30"])
def test_cpg_in_map_frame(mapaxes):
    """A CPG grid whose COORD is the box mapped by MAPAXES: map-frame wells traced
    through it equal the same wells mapped back by Trajectory.transformed(mapaxes=...)
    and traced through the unmapped grid (cells and flags exact, MD 1e-9 m), as affine
    maps keep chord fractions."""
    mapped, grid = mesh_view(cpg(mapaxes)), mesh_view(cpg())
    o, ex, ey = axes(mapaxes)
    rng = np.random.default_rng(5)
    for _ in range(20):
        g = rng.uniform(LO, HI, (4, 3))
        m = np.column_stack([o + g[:, :1] * ex + g[:, 1:2] * ey, g[:, 2]])
        chords = np.linalg.norm(np.diff(m, axis=0), axis=1)
        well = Trajectory.from_xyz(m, 2 * np.r_[0, np.cumsum(chords)])  # MD > chords
        a, b = mapped.trace(well), grid.trace(well.transformed(mapaxes=mapaxes))
        for key in ("cell", "local", "flag", "visit"):
            np.testing.assert_array_equal(a[key], b[key], err_msg=key)
        np.testing.assert_allclose(a["md0"], b["md0"], rtol=0, atol=1e-9)
        np.testing.assert_allclose(a["md1"], b["md1"], rtol=0, atol=1e-9)


def test_cpg_model_tensor_45_degrees():
    """K = (100, 1, 1) on a grid rotated 45 degrees in map view: the 'model' tensor is
    the CPG TPFA's diag(50.5, 50.5, 1) in the rotated frame, 'cell' diag(100, 1, 1)."""
    h = 100 / 2**0.5
    rotated = (2000 - h, 3000 + h, 2000.0, 3000.0, 2000 + h, 3000 + h)
    v = mesh_view(cpg(rotated, (100.0, 1.0, 1.0)))
    model, cell = v.cells(np.arange(18)), v.cells(np.arange(18), "cell")
    expected = np.broadcast_to(np.diag([50.5, 50.5, 1.0]), (18, 3, 3))
    np.testing.assert_allclose(model["k"], expected, rtol=1e-12, atol=1e-12)
    eq(cell["k"], np.broadcast_to(np.diag([100.0, 1.0, 1.0]), (18, 3, 3)))
    np.testing.assert_allclose(model["R"][0, 0], [h / 100, h / 100, 0], atol=1e-14)
    expected = [[100, 1, 10], [1, 1, 10], [49, 1, 10]]
    np.testing.assert_allclose(model["D"][:3], expected, rtol=1e-12)


# --- U order, fractures ---------------------------------------------------------------


def mixed_mesh(path):
    """Matrix cells of 4 geometries (two matrix tags) after a triangle block that mixes
    fracture and boundary elements, and a quad block of fractures: geom_order differs
    from the file order."""
    cube = HEX_IJK.astype(float)
    pts, blocks = [], []

    def add(kind, cells, tags):
        rows = []
        for c in cells:
            rows.append(np.arange(len(c)) + sum(map(len, pts)))
            pts.append(np.asarray(c, float))
        blocks.append((kind, np.array(rows), tags))

    triangles = [cube[[0, 1, 2]] + [0, 0, 5], cube[[0, 1, 4]] + [9, 0, 0]] * 2
    add("triangle", triangles, [20, 30, 30, 20])
    add("tetra", [cube[list(t)] for t in TETS], [10, 11] * 3)
    quads = [cube[[0, 1, 5, 4]] + [0, 3, 0], cube[[0, 2, 6, 4]] + [0, 6, 0]]
    add("quad", quads, [30, 30])
    add("hexahedron", [cube + [2, 0, 0], cube + [3, 0, 0]], [11, 10])
    prisms = ((0, 1, 2, 4, 5, 6), (0, 2, 3, 4, 6, 7))
    add("wedge", [cube[list(p)] + [5, 0, 0] for p in prisms], [10, 10])
    add("pyramid", [np.vstack([cube[:4], [0.5, 0.5, 1.0]]) + [7, 0, 0]], [11])
    write_msh(path, np.vstack(pts), blocks)
    return {"matrix": [10, 11], "fracture": [30], "boundary": [20]}


@pytest.mark.parametrize(
    "mesh, tags",
    [
        ("2ph_do_thermal_mpfa/meshes/wedge.msh", {"matrix": {99991}}),
        ("1ph_1comp_poroelastic_convergence/meshes/unit_tetra_0.msh", MATRIX),
        (
            "fracture_network/meshes_3D/dip45.msh",
            {"matrix": [0], "fracture": [7], "boundary": [1, 2, 3, 4, 5, 6]},
        ),
        ("mixed", None),
    ],
    ids=["wedge", "tetra", "hex+fractures", "mixed"],
)
def test_unstruct_order_equals_loader(tmp_path, mesh, tags):
    """The U view's matrix rows are the loader's matrix cells in mat_count order and its
    fracture polygons the loader's fractures in order (three repository meshes, the
    first with its matrix tag as a set, and a mesh of four matrix geometries with
    fracture and boundary elements interleaved); engine ids put the fractures first."""
    path = tmp_path / "mixed.msh" if mesh == "mixed" else MODELS / mesh
    tags = mixed_mesh(path) if tags is None else {"boundary": BOUNDARY} | tags
    res = unstruct(path, tags, load_only=True, frac_aper=1e-3)
    d, v = res.discretizer, mesh_view(res)
    rows = np.split(v.cell_nodes, v.offsets[1:-1])
    assert v.family == "U" and len(rows) == d.mat_cells_tot > 0
    for i, row in enumerate(rows):
        np.testing.assert_array_equal(row, d.mat_cell_info_dict[i].nodes_to_cell)
    fracs = list(d.frac_cell_info_dict.values())
    assert v.n_frac == len(fracs) == d.frac_cells_tot
    for j, frac in enumerate(fracs):
        row = v.f_nodes[v.f_offsets[j] : v.f_offsets[j + 1]]
        np.testing.assert_array_equal(row, frac.nodes_to_cell)
    eq(v._local([0, len(rows) - 1, -1]), [v.n_frac, v.n_frac + len(rows) - 1, -1])
    if mesh == "mixed":
        assert d.geom_order[:4] == ["tetra", "hexahedron", "wedge", "pyramid"]
        assert v.n_frac == 4


def test_unstruct_fracture(tmp_path):
    """Two unit hexahedra with their shared face as a fracture (1 mm): a normal crossing
    is one piece of length a at MD 1.5 on fracture 0 (engine id 0; matrix cells are
    1, 2); its frame has the normal x, sizes (1, 1, a) and the parallel-plate
    permeability a²/12."""
    nodes, hexes = hex_rows([0.0, 1.0, 2.0], [0.0, 1.0], [10.0, 11.0])
    blocks = [("hexahedron", hexes, [1, 1]), ("quad", [[4, 6, 7, 5]], [2])]
    write_msh(tmp_path / "frac.msh", nodes, blocks)
    tags = {"matrix": [1], "fracture": [2]}
    v = mesh_view(unstruct(tmp_path / "frac.msh", tags, frac_aper=1e-3))
    t = v.trace(Trajectory.from_xyz([[-0.5, 0.5, 10.5], [2.5, 0.5, 10.5]]))
    eq(t["cell"], [-1, 0, 1, -1])
    eq(t["local"], [-1, 1, 2, -1])
    eq([t["f_branch"], t["f_cell"], t["f_local"]], [[0], [0], [0]])
    np.testing.assert_allclose(t["f_md0"], [1.4995], rtol=0, atol=1e-12)
    np.testing.assert_allclose(t["f_md1"], [1.5005], rtol=0, atol=1e-12)
    f = v.fractures(t["f_cell"])
    np.testing.assert_allclose(np.abs(f["R"][0, 2]), [1, 0, 0], atol=1e-14)
    np.testing.assert_allclose(f["D"][0], [1, 1, 1e-3], rtol=1e-12)
    np.testing.assert_allclose(f["k"][0], np.eye(3) * 1e-6 / 12 * 1e15, rtol=1e-12)
    assert f["depth"][0] == 10.5


def test_gmsh_fracture(tmp_path):
    """The cube of 6 tetrahedra with the inner triangle (0,0,0), (1,1,0), (1,1,1) as the
    FRACTURE element 6 of the gmsh Mesh of an UnstructReservoirMech (mech_discretizer,
    gravity down): the chord along x crosses it at 45 degrees, a piece of length
    a sqrt(2) with engine id 6; the frame normal is (1, -1, 0)/sqrt(2), and D3 = a."""
    from darts.reservoirs.unstruct_reservoir_mech import UnstructReservoirMech

    d = discretizer

    lines = ["$MeshFormat", "2.2 0 8", "$EndMeshFormat", "$Nodes", "8"]
    lines += [f"{i + 1} {x} {y} {z}" for i, (x, y, z) in enumerate(HEX_IJK)]
    elements = [(4, 99991, t) for t in TETS] + [(2, 9991, (0, 2, 6))]
    lines += ["$EndNodes", "$Elements", str(len(elements))]
    for i, (kind, tag, ids) in enumerate(elements):
        nodes = " ".join(str(n + 1) for n in ids)
        lines.append(f"{i + 1} {kind} 2 {tag} {tag} {nodes}")
    (tmp_path / "cube.msh").write_text("\n".join(lines + ["$EndElements", ""]))
    mesh = d.Mesh()
    mesh.init_apertures = d.value_vector([1e-3])
    tags = {d.elem_loc.MATRIX: {99991}, d.elem_loc.FRACTURE: {9991}}
    tags |= {d.elem_loc.BOUNDARY: set(), d.elem_loc.FRACTURE_BOUNDARY: set()}
    mesh.gmsh_mesh_processing(str(tmp_path / "cube.msh"), tags)
    res = object.__new__(UnstructReservoirMech)  # with the attributes the view reads
    res.discretizer_name, res.discr_mesh = "mech_discretizer", mesh
    res.discr = d.poro_mech_discretizer()
    res.discr.grav_vec = d.matrix([0.0, 0.0, GRAVITY], 1, 3)
    v = mesh_view(res)
    t = v.trace(Trajectory.from_xyz([[-0.5, 0.6, 0.3], [1.5, 0.6, 0.3]]))
    assert v.family == "M"
    eq([t["f_cell"], t["f_local"]], [[6], [6]])
    assert np.all(t["cell"][1:-1] >= 0) and np.array_equal(t["local"], t["cell"])
    assert t["f_md1"][0] - t["f_md0"][0] == pytest.approx(1e-3 * 2**0.5, rel=1e-12)
    f = v.fractures([6])
    np.testing.assert_allclose(np.abs(f["R"][0, 2]), [2**-0.5, 2**-0.5, 0], atol=1e-14)
    assert f["D"][0, 2] == 1e-3 and f["depth"][0] == pytest.approx(1 / 3, rel=1e-14)


# --- M and model-local reservoirs -----------------------------------------------------


def test_model_local_reservoirs_and_m_z_axis(mpfa_reservoir_module):
    """The model-local reservoir of models/2ph_do_thermal_mpfa on its wedge mesh,
    dispatched by duck typing: 'mpfa' gives an M view (gravity off: z_down needed; node
    depth 'cell'), 'tpfa' a U view, and both trace a deviated well identically (element
    id = matrix ordinal). The z axis follows the sign of discr.grav_vec[2]: pointing up,
    the mirrored well gives the same cells and the node depths -TVD for 'path'; a z_down
    that contradicts gravity raises."""
    mesh = str(MPFA / "meshes" / "wedge.msh")
    m = mpfa_reservoir_module.UnstructReservoir("mpfa", mesh, n_vars=3)
    u = mpfa_reservoir_module.UnstructReservoir("tpfa", mesh, n_vars=3)
    with pytest.raises(ValueError, match="z_down"):
        mesh_view(m)
    vm, vu = mesh_view(m, z_down=True), mesh_view(u)
    assert (vm.family, vm.node_depth, vu.family) == ("M", "cell", "U")
    xyz = np.array([[100.0, 200.0, -2.0], [500.0, 650.0, 4.0], [900.0, 700.0, 12.0]])
    a, b = vm.trace(Trajectory.from_xyz(xyz)), vu.trace(Trajectory.from_xyz(xyz))
    assert_same_tables(a, b)
    assert (a["cell"] >= 0).sum() > 20
    eq(a["flag"][[0, -1]], [mv.OUTSIDE, mv.OUTSIDE])
    ids = a["cell"][a["cell"] >= 0]
    cm, cu = vm.cells(ids), vu.cells(ids)
    np.testing.assert_allclose(cm["depth"], cu["depth"], rtol=1e-14)  # z >= 0: |z| = z
    np.testing.assert_allclose(cm["D"], cu["D"], rtol=1e-12)
    K = np.array([m.discr.perms[int(i)].values for i in ids]).reshape(-1, 3, 3)
    eigenvalues = np.linalg.eigvalsh(K)  # rotation invariant
    np.testing.assert_allclose(np.linalg.eigvalsh(cm["k"]), eigenvalues, rtol=1e-12)
    eq(vm.node_tvd(ids, np.zeros(ids.size)), cm["depth"])
    for g, z_down, sign in ((1, None, 1), (-1, None, -1), (-1, False, -1)):
        m.discr.grav_vec = discretizer.matrix([0.0, 0.0, g * GRAVITY], 1, 3)
        release(m)
        assert mesh_view(m, z_down=z_down).z_sign == sign
    c = mesh_view(m).trace(Trajectory.from_xyz(xyz * [1, 1, -1]))
    for key in KEYS:
        np.testing.assert_array_equal(c[key], a[key], err_msg=key)
    eq(c["p0"], a["p0"] * [1, 1, -1])
    eq(mesh_view(m).node_tvd(ids[:2], [1.0, 2.0], "path"), [-1.0, -2.0])
    with pytest.raises(ValueError, match="contradicts"):
        mesh_view(m, z_down=True)


# --- radial grids ---------------------------------------------------------------------


def test_struct_radial_axis():
    """SR layers [1000, 1005), [1005, 1015), [1015, 1020] from the ring-0 depths: a
    vertical well is cut at the layer faces (one visit across a station inside a layer,
    OUTSIDE above and below); per-cell data are k_r and the ring-0 centre radius R0 +
    dr0/2; a deviated well and a lateral raise. 30 layers of 0.1 m, whose faces are not
    exact in binary, give one piece per layer."""
    from darts.reservoirs.struct_radial_reservoir import StructRadialReservoir

    kw = dict(dr=np.full(4, 1.0), poro=0.2, permr=100.0, permz=10.0, R0=0.1)
    dz = np.array([5.0, 10.0, 5.0])
    res = StructRadialReservoir(timer(), 3, dz=dz, depth=1002.5, **kw)
    res.init_reservoir()
    v = mesh_view(res)
    well = Trajectory.from_xyz([[0, 0, 990.0], [0, 0, 1010.0], [0, 0, 1030.0]])
    t = v.trace(well)
    assert v.family == "SR"
    eq(t["cell"], [-1, 0, 4, 4, 8, -1])
    eq(t["visit"], [0, 1, 2, 2, 3, 4])
    eq(t["chord"], [0, 0, 0, 1, 1, 1])
    eq(t["md0"], [0, 10, 15, 20, 25, 30])
    eq(t["flag"], [mv.OUTSIDE, 0, 0, 0, 0, mv.OUTSIDE])
    c = v.cells([0, 4, 8])
    eq(c["depth"], [1002.5, 1010.0, 1017.5])
    eq(c["k_r"], 100.0)
    np.testing.assert_allclose(c["r_c"], 0.6, rtol=1e-15)
    with pytest.raises(ValueError, match="vertical"):
        v.trace(Trajectory.from_xyz([[0, 0, 990.0], [1, 0, 1030.0]]))
    well.add_branch([[0, 0, 1000.0], [5, 0, 1001.0]])
    with pytest.raises(ValueError, match="laterals"):
        v.trace(well)
    res = StructRadialReservoir(timer(), 30, dz=np.full(30, 0.1), depth=2000.05, **kw)
    res.init_reservoir()
    t = mesh_view(res).trace(Trajectory.from_xyz([[0, 0, 1999.0], [0, 0, 2004.0]]))
    eq(t["cell"], [-1, *(4 * np.arange(30)), -1])


def test_trajectory_radial_rule():
    """A chord-depth TR on 6 faces of a 100 m arc: the default trajectory along the
    faces (MD = chords) and one with other face MDs are accepted, one piece per segment
    with the trajectory's MD, OUTSIDE pieces beyond the faces; the survey along the arc
    (stations at the faces and mid-MDs) fails the TVD rule, a path 1 mm off a face the
    face rule, paths against the face order (the arc reversed; a straight TR whose faces
    one chord runs through upward) the order rule. With axial lengths = the arc lengths,
    the default trajectory takes them as its MDs between the faces; with ring-0 depths
    on the arc as well, the survey is accepted, the chord path fails the axial-length
    rule and there is no default trajectory; laterals raise."""
    from darts.reservoirs.trajectory_radial_reservoir import TrajectoryRadialReservoir

    R, n = 100.0, 6
    s_face = np.linspace(0, R * np.pi / 2, n + 1)
    s_mid = 0.5 * (s_face[:-1] + s_face[1:])
    arc = lambda s: np.c_[R - R * np.cos(s / R), 0 * s, 1000 + R * np.sin(s / R)]
    stations = ([0, R * np.pi / 2], [0, 90], [90, 90], (0, 0, 1000.0))  # MD, inc, azi
    survey = Trajectory.from_survey(*stations, extra_md=np.r_[s_face, s_mid])
    np.testing.assert_allclose(survey.position(s_face), arc(s_face), rtol=0, atol=1e-9)
    kw = dict(dr=np.full(3, 1.0), poro=0.2, permr=100.0, permz=10.0, R0=0.1)
    res = TrajectoryRadialReservoir(timer(), arc(s_face), **kw)
    res.init_reservoir()
    v = mesh_view(res)
    chords = np.linalg.norm(np.diff(arc(s_face), axis=0), axis=1)
    md = np.r_[0, np.cumsum(1.5 * chords)]
    for well, lengths in (
        (v.default_trajectory(), chords),
        (Trajectory.from_xyz(arc(s_face), md), 1.5 * chords),
    ):
        t = v.trace(well)
        assert v.family == "TR"
        eq(t["cell"], 3 * np.arange(n))
        np.testing.assert_allclose(t["md1"] - t["md0"], lengths, rtol=1e-14)
    extended = np.vstack([[0, 0, 990.0], arc(s_face), [110, 0, 1100]])
    t = v.trace(Trajectory.from_xyz(extended))
    eq(t["cell"], [-1, *(3 * np.arange(n)), -1])
    eq(t["flag"][[0, -1]], [mv.OUTSIDE, mv.OUTSIDE])
    with pytest.raises(ValueError, match="mid-MD of segment 0.*extra_md"):
        v.trace(survey)
    off = arc(s_face) + [0, 1e-3, 0] * (np.arange(n + 1) == 3)[:, None]
    with pytest.raises(ValueError, match="face 3"):
        v.trace(Trajectory.from_xyz(off))
    with pytest.raises(ValueError, match="passes face 1 before face 0"):
        v.trace(Trajectory.from_xyz(arc(s_face)[::-1]))
    line = np.c_[np.zeros((n + 1, 2)), np.linspace(1100.0, 1000.0, n + 1)]
    up = TrajectoryRadialReservoir(timer(), line, **kw)  # faces from the bottom up
    up.init_reservoir()
    with pytest.raises(ValueError, match="passes face 1 before face 0"):
        mesh_view(up).trace(Trajectory.from_xyz([[0, 0, 990.0], [0, 0, 1110.0]]))
    given = dict(axial_lengths=np.diff(s_face))
    res = TrajectoryRadialReservoir(timer(), arc(s_face), **kw, **given)
    res.init_reservoir()
    t = mesh_view(res).trace(mesh_view(res).default_trajectory())
    np.testing.assert_allclose(t["md1"] - t["md0"], np.diff(s_face), rtol=1e-14)
    given["depths"] = arc(s_mid)[:, 2]
    res = TrajectoryRadialReservoir(timer(), arc(s_face), **kw, **given)
    res.init_reservoir()
    v = mesh_view(res)
    t = v.trace(survey)
    eq(t["cell"], np.repeat(3 * np.arange(n), np.bincount(t["visit"])))
    lengths = np.bincount(t["visit"], t["md1"] - t["md0"])
    np.testing.assert_allclose(lengths, np.diff(s_face), rtol=1e-12)
    with pytest.raises(ValueError, match="axial length"):
        v.trace(Trajectory.from_xyz(arc(s_face)))
    with pytest.raises(ValueError, match="explicit depths"):
        v.default_trajectory()
    survey.add_branch([survey.position(50.0), [50.0, 10.0, 1080.0]])
    with pytest.raises(ValueError, match="laterals"):
        v.trace(survey)


# ReservoirBase.__del__ reads an attribute that a failed __init__ has not set
@pytest.mark.filterwarnings("ignore::pytest.PytestUnraisableExceptionWarning")
def test_trajectory_radial_lengths_and_depths():
    """TrajectoryRadialReservoir on the faces of a 100 m arc (azimuth 53°) has the
    connections, transmissibilities and volumes of a StructRadialReservoir with the
    chord lengths as dz, and the depths of the chord midpoints, bitwise; with
    axial_lengths and depths, those of one with these lengths as dz, and the given
    depths. Lengths shorter than the chords and arrays of another size raise."""
    from darts.reservoirs.struct_radial_reservoir import StructRadialReservoir
    from darts.reservoirs.trajectory_radial_reservoir import TrajectoryRadialReservoir

    R, n, nr = 100.0, 6, 3
    s = np.linspace(0, R * np.pi / 2, 2 * n + 1)  # faces and mid-MDs
    xyz = np.c_[np.outer(R - R * np.cos(s / R), [0.8, 0.6]), 1000 + R * np.sin(s / R)]
    faces, chords = xyz[::2], np.linalg.norm(np.diff(xyz[::2], axis=0), axis=1)
    kw = dict(dr=np.full(nr, 1.0), poro=0.2, permr=100.0, permz=10.0, R0=0.1)
    centres = 0.5 * (faces[:-1, 2] + faces[1:, 2])
    for given in ({}, dict(axial_lengths=np.diff(s[::2]), depths=xyz[1::2, 2])):
        tr = TrajectoryRadialReservoir(timer(), faces, **kw, **given)
        dz, z = given.get("axial_lengths", chords), given.get("depths", centres)
        sr = StructRadialReservoir(timer(), n, dz=dz, depth=centres[0], **kw)
        for res in (tr, sr):
            res.init_reservoir()
            res.init_wells()
        for key in ("block_m", "block_p", "tran", "tranD", "volume"):
            eq(getattr(tr.mesh, key), getattr(sr.mesh, key))
        eq(np.asarray(tr.mesh.depth)[: tr.n], np.repeat(z, nr))
    with pytest.raises(ValueError, match="at least the chords"):
        TrajectoryRadialReservoir(timer(), faces, **kw, axial_lengths=0.999 * chords)
    with pytest.raises(ValueError, match="one value per segment"):
        TrajectoryRadialReservoir(timer(), faces, **kw, depths=centres[1:])


# --- frames ---------------------------------------------------------------------------


def test_moment_frames_align_degenerate_eigenspaces_with_k():
    """A cube (equal moments) takes the eigenvectors of K and a square prism turns only
    its degenerate pair; isotropic K and K = 0 leave the axes, and a non-degenerate box
    is not moved by K. Sizes are the edges; axes are ordered closest to x, y, z."""
    c, s = np.cos(0.3), np.sin(0.3)
    Q = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    K = Q @ np.diag([100.0, 1.0, 10.0]) @ Q.T
    m = [np.r_[a, 0, 0, b, 0, d] / 12 for a, b, d in ((4, 4, 4), (4, 4, 9), (1, 4, 9))]
    m = np.array([m[0], m[1], m[2], m[0], m[0]])
    R, D = mv._moment_frames(m, np.array([K, K, K, np.eye(3), 0 * K]))
    k0 = R[0] @ K @ R[0].T
    np.testing.assert_allclose(k0, np.diag(np.diag(k0)), atol=1e-12)
    np.testing.assert_allclose(np.abs(R[1]), np.abs(Q.T), atol=1e-12)  # turned by 0.3
    eq(R[2:], np.broadcast_to(np.eye(3), (3, 3, 3)))
    expected = [[2, 2, 2], [2, 2, 3], [1, 2, 3], [2, 2, 2], [2, 2, 2]]
    np.testing.assert_allclose(D, expected, rtol=1e-14)
