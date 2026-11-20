"""Shared helpers of the well-trajectory tests, which import them with `from .conftest import *`: tensor grids as
tracer cell sources (box, corner point, and hexahedra, tetrahedra or prisms as polyhedral rows), corner-point
corners in numpy, a trace wrapper, reservoirs of the mesh families and wells in them, the model of the run tests,
the slow lane and a loader of model files."""

import importlib.util
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

from darts.engines import ms_well
from darts.models.darts_model import DartsModel
from darts.wells import Trajectory, add_trajectory_well, mesh_view
from darts.wells.segments import well_segments

MODELS = Path(__file__).resolve().parents[2] / "models"
MPFA = MODELS / "2ph_do_thermal_mpfa"
U_SHAPED = MODELS / "dfm_well/1ph_1comp_u_shaped_well"
GRAVITY = 9.80665e-5  # g in bar/m per kg/m³: ρ·g·Δz in bar
# the unequal 3 x 2 x 3 grid and a box around it
XE, YE = [0.0, 100.0, 101.0, 150.0], [0.0, 1.0, 50.0]
ZE = [2000.0, 2010.0, 2010.5, 2030.0]
LO, HI = [-10, -5, 1995], [160, 55, 2035]
K = (100.0, 50.0, 10.0)  # permeabilities of the anisotropic reservoirs [mD]
DX, DY, DZ = 30.0, 20.0, 10.0  # cell sizes of the anisotropic S and CPG boxes
ABAC = [[9, 5, 1000], [10.5, 5, 1002], [9.5, 5, 1004], [9, 5, 1010], [9, 5, 1020]]
# The closed loop of the U-shaped DFM model: vertical to 850 m, R = 150 m build to horizontal heading +x, 200 m
# hold at 1000 m TVD, R = 150 m turn to upward, vertical up to the surface 500 m from the start.
U_MD = np.cumsum([0, 850, 75 * np.pi, 200, 75 * np.pi, 850])
QUIET = dict(save_well_data=False, save_well_data_after_run=False)
QUIET |= dict(save_reservoir_data=False, verbose=0)
eq = np.testing.assert_array_equal
SLOW_LANE = os.environ.get("DARTS_SLOW_TESTS") == "1"
slow = pytest.mark.skipif(not SLOW_LANE, reason="slow lane: DARTS_SLOW_TESTS=1")
# VTK corner (i, j, k) offsets of a hexahedron, and its 6-tet (Kuhn, conforming) and 2-prism splits
SQUARE = ((0, 0), (1, 0), (1, 1), (0, 1))  # counterclockwise
HEX_IJK = np.array([(i, j, k) for k in (0, 1) for i, j in SQUARE])
TETS = [(0, 1, 2, 6), (0, 2, 3, 6), (0, 3, 7, 6)]
TETS += [(0, 7, 4, 6), (0, 4, 5, 6), (0, 5, 1, 6)]
PRISMS = [(0, 1, 2, 4, 5, 6), (0, 2, 3, 4, 6, 7)]


def load(path, name):
    """The module of a Python file (a model's model.py), imported under name."""
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def mpfa_reservoir_module():
    """The model-local reservoir module of models/2ph_do_thermal_mpfa (which edits sys.path on import)."""
    path = list(sys.path)
    module = load(MPFA / "reservoir.py", "local_res")
    sys.path[:] = path
    return module


def u_shaped_module(monkeypatch):
    """The U-shaped model's model.py, with its completion.py importable as completion."""
    grid = load(U_SHAPED / "completion.py", "completion")
    monkeypatch.setitem(sys.modules, "completion", grid)
    return load(U_SHAPED / "model.py", "u_shaped_model")


def assert_close(actual, desired, atol):
    np.testing.assert_allclose(actual, desired, rtol=0, atol=atol)


def u_shaped_exact(md):
    """Points of the U-shaped loop at MD md."""
    phi1 = np.clip((md - U_MD[1]) / 150, 0, np.pi / 2)
    phi2 = np.clip((md - U_MD[3]) / 150, 0, np.pi / 2)
    x = 150 * (1 - np.cos(phi1)) + np.clip(md - U_MD[2], 0, 200) + 150 * np.sin(phi2)
    z = np.minimum(md, 850) + 150 * (np.sin(phi1) + np.cos(phi2) - 1)
    return np.column_stack((x, np.zeros_like(md), z - np.maximum(md - U_MD[4], 0)))


# --- tracer sources -------------------------------------------------------------------------------------------


def hex_rows(xe, ye, ze):
    """Nodes and VTK-ordered hexahedra of the tensor grid xe x ye x ze, cell i + nx (j + ny k)."""
    nx, ny, nz = len(xe) - 1, len(ye) - 1, len(ze) - 1
    nodes = np.stack(np.meshgrid(xe, ye, ze, indexing='ij'), axis=-1).reshape(-1, 3)
    kji = np.meshgrid(range(nz), range(ny), range(nx), indexing='ij')
    ijk = np.stack(kji[::-1], axis=-1).reshape(-1, 1, 3) + HEX_IJK
    return nodes, (ijk[..., 0] * (ny + 1) + ijk[..., 1]) * (nz + 1) + ijk[..., 2]


def cpg_arrays(xe, ye, ze):
    """COORD and ZCORN of the tensor grid with vertical pillars (layer depths ze shared by all columns)."""
    nx, ny, nz = len(xe) - 1, len(ye) - 1, len(ze) - 1
    X, Y = np.meshgrid(xe, ye, indexing='xy')  # pillar (i, j) at row j, column i
    top, bottom = np.full_like(X, ze[0]), np.full_like(X, ze[-1])
    coord = np.stack([X, Y, top, X, Y, bottom], axis=-1)
    zcorn = np.repeat(np.stack([ze[:-1], ze[1:]], axis=1), 4 * nx * ny, axis=1)
    return coord.ravel(), zcorn.reshape(nz, 2, 2 * ny, 2 * nx).ravel()


def cpg_corners(coord, zcorn, nx, ny, i, j, k):
    """CPG corners (8, 3) of cell (i, j, k) in CPG order (as Mesh::calc_cell_nodes), for oracles."""
    c = coord.reshape(ny + 1, nx + 1, 6)
    z = zcorn.reshape(-1, 2, 2 * ny, 2 * nx)[k][:, 2 * j : 2 * j + 2, 2 * i : 2 * i + 2]
    out = np.empty((8, 3))
    for n in range(8):
        xt, yt, zt, xb, yb, zb = c[j + n // 2 % 2, i + n % 2]
        zz = z.reshape(2, 4)[n // 4, n % 4]
        f = 0.0 if zt == zb else (zt - zz) / (zt - zb)
        out[n] = (xt + f * (xb - xt), yt + f * (yb - yt), zz)
    return out


def make_source(kind, xe, ye, ze, meshio_dir=None):
    """Tracer source of the tensor grid: 'box', 'cpg', or 'hex', 'tet', 'prism' rows (written and read back with
    meshio if meshio_dir is given). Returns (source, parent): parent maps source cell -> tensor-grid cell."""
    from darts.discretizer import WellCellSource as W

    xe, ye, ze = (np.asarray(v, dtype=float) for v in (xe, ye, ze))
    nx, ny, nz = len(xe) - 1, len(ye) - 1, len(ze) - 1
    ids = np.arange(nx * ny * nz)
    if kind == 'box':
        return W.box(xe, ye, np.broadcast_to(ze, (nx, ny, nz + 1))), ids
    if kind == 'cpg':
        return W.corner_point(nx, ny, nz, *cpg_arrays(xe, ye, ze)), ids
    nodes, hexes = hex_rows(xe, ye, ze)
    split = {'hex': [tuple(range(8))], 'tet': TETS, 'prism': PRISMS}[kind]
    rows = np.concatenate([hexes[:, s] for s in split])
    parent = np.tile(np.arange(len(hexes)), len(split))
    if meshio_dir is not None:
        import meshio

        name = {'hex': 'hexahedron', 'tet': 'tetra', 'prism': 'wedge'}[kind]
        path = str(meshio_dir / f'{kind}.vtu')
        meshio.write(path, meshio.Mesh(nodes, [(name, rows)]))
        m = meshio.read(path)
        nodes, rows = m.points, m.cells_dict[name]
    return cells_source(nodes, rows), parent


def cells_source(nodes, rows):
    """Polyhedral source from a list or array of node-id rows."""
    from darts.discretizer import WellCellSource as W

    rows = [np.asarray(r, dtype=np.int64) for r in rows]
    offsets = np.cumsum([0] + [len(r) for r in rows])
    return W.cells(np.asarray(nodes, dtype=float), offsets, np.concatenate(rows))


def load_msh(path, nodes, elements, apertures=()):
    """A gmsh Mesh from an ASCII MSH 2.2 file of nodes and elements (gmsh type, physical tag, node ids): MATRIX tag
    99991, FRACTURE tag 9991 with init_apertures (the Mesh needs them)."""
    from darts.discretizer import Mesh, elem_loc, value_vector

    lines = ['$MeshFormat', '2.2 0 8', '$EndMeshFormat', '$Nodes', str(len(nodes))]
    lines += [f'{i + 1} {x} {y} {z}' for i, (x, y, z) in enumerate(nodes)]
    lines += ['$EndNodes', '$Elements', str(len(elements))]
    for i, (kind, tag, ids) in enumerate(elements):
        row = ' '.join(str(n + 1) for n in ids)
        lines.append(f'{i + 1} {kind} 2 {tag} {tag} {row}')
    path.write_text('\n'.join(lines + ['$EndElements', '']))
    mesh = Mesh()
    mesh.init_apertures = value_vector(apertures)
    tags = {elem_loc.MATRIX: {99991}, elem_loc.FRACTURE: {9991}}
    tags |= {elem_loc.BOUNDARY: set(), elem_loc.FRACTURE_BOUNDARY: set()}
    mesh.gmsh_mesh_processing(str(path), tags)
    return mesh


def trace(src, *lines, n_threads=0):
    """Trace polylines (each (n, 3)) as branches 0, 1, ...; adds per piece its length, end points and start/end
    MD (cumulative chord length)."""
    lines = [np.asarray(v, dtype=float) for v in lines]
    xyz = np.concatenate(lines)
    ptr = np.cumsum([0] + [len(v) for v in lines])
    r = src.trace(ptr, xyz, n_threads=n_threads)
    i0 = ptr[r['branch']] + r['chord']
    d = xyz[i0 + 1] - xyz[i0]
    r['length'] = (r['t1'] - r['t0']) * np.linalg.norm(d, axis=1)
    r['p0'] = xyz[i0] + r['t0'][:, None] * d
    r['p1'] = xyz[i0] + r['t1'][:, None] * d
    chords = [np.linalg.norm(np.diff(v, axis=0), axis=1) for v in lines]
    md = np.concatenate([np.r_[0, np.cumsum(c)] for c in chords])
    r['md0'] = md[i0] + r['t0'] * (md[i0 + 1] - md[i0])
    r['md1'] = md[i0] + r['t1'] * (md[i0 + 1] - md[i0])
    return r


# --- reservoirs and wells -------------------------------------------------------------------------------------


def timer():
    from darts.engines import timer_node

    t = timer_node()
    t.node["initialization"] = timer_node()
    return t


def struct(nx, ny, nz, dx, dy, dz, perm=K, **kw):
    """An initialized StructReservoir; dx, dy, dz and perm per cell (KJI) or scalars."""
    from darts.reservoirs.struct_reservoir import StructReservoir

    res = StructReservoir(timer(), nx, ny, nz, dx, dy, dz, *perm, 0.2, **kw)
    with warnings.catch_warnings():  # e.g. "identical depth values"
        warnings.simplefilter("ignore")
        res.init_reservoir()
    return res


def column(dz, actnum=1, **kw):
    """A 1 x 1 x n column of 100 m wide layers from TVD 1000."""
    dz = np.asarray(dz, float)
    actnum = np.broadcast_to(actnum, dz.shape).astype(int)
    return struct(1, 1, dz.size, 100.0, 100.0, dz, start_z=1000.0, actnum=actnum, **kw)


def vertical(z0, z1, x=50.0):
    """A vertical main bore at (x, 50) from TVD z0 to z1 (MD from 0)."""
    return Trajectory.from_xyz([[x, 50.0, z0], [x, 50.0, z1]])


def cpg(perm=K, n=3, size=(10.0, 10.0, 10.0), angle=0.0, dip=0.0, shear=0.0, lean=0.0):
    """An initialized CPG_Reservoir of gen_cpg_grid from TVD 1000, its COORD sheared by x += shear·y and rotated by
    angle about the origin in map view, its pillars leaning by dy/dz = lean, its layers dipping by dip along y."""
    from darts.reservoirs.cpg_reservoir import CPG_Reservoir
    from darts.tools.gen_cpg_grid import gen_cpg_grid

    g = gen_cpg_grid(n, n, n, *size, *perm, 0.2, start_z=1000.0)
    c, s = np.cos(np.radians(angle)), np.sin(np.radians(angle))
    xyz = g["COORD"].reshape(-1, 2, 3)
    xyz[..., 0] += shear * xyz[..., 1]
    xyz[..., :2] = xyz[..., :2] @ np.array([[c, s], [-s, c]])
    xyz[:, 1, 1] += lean * (xyz[:, 1, 2] - xyz[:, 0, 2])
    y = np.repeat(np.arange(n + 1) * size[1], 2)[1:-1]  # y of the ZCORN rows
    z = g["ZCORN"].reshape(n, 2, 2 * n, 2 * n) + np.tan(np.radians(dip)) * y[:, None]
    g["ZCORN"] = z.ravel()
    res = CPG_Reservoir(timer(), g)
    res.init_reservoir()
    return res


def radial_reservoir():
    """A StructRadialReservoir of three 10 m layers (centres 1005, 1015, 1025 m) with five 1 m rings from R0 = 0.1 m
    and radial permeabilities 10, 20, 30 mD."""
    from darts.reservoirs.struct_radial_reservoir import StructRadialReservoir

    perm = np.array([10.0, 20, 30]), np.array([1.0, 2, 3])
    kw = dict(nr=5, R0=0.1, R1=5.1, depth=1005.0)
    res = StructRadialReservoir(timer(), 3, 1.0, 10.0, 0.2, *perm, **kw)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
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


def fractured_pair(tmp_path):
    """Two unit hexahedra (x 0 to 2, TVD 10 to 11) whose shared face x = 1 is a 1 mm fracture, as U."""
    nodes, hexes = hex_rows([0.0, 1.0, 2.0], [0.0, 1.0], [10.0, 11.0])
    blocks = [("hexahedron", hexes, [1, 1]), ("quad", [[4, 6, 7, 5]], [2])]
    write_msh(tmp_path / "frac.msh", nodes, blocks)
    tags = {"matrix": [1], "fracture": [2]}
    return unstruct(tmp_path / "frac.msh", tags, frac_aper=1e-3)


def fractured_pair_well(tmp_path):
    """U: the fractured pair, crossed normally by a well along x (the fracture at MD 1.5)."""
    res = fractured_pair(tmp_path)
    traj = Trajectory.from_xyz([[-0.5, 0.5, 10.5], [2.5, 0.5, 10.5]])
    return res, [add_trajectory_well(res, "F", traj)]


def build(res, traj, completions=None, **kw):
    """Segments, connections and stats of a well in a reservoir."""
    view = mesh_view(res)
    return well_segments(view.trace(traj), view, traj, completions, **kw)


def fishbone_trajectory(z=1030.0, y=20.0):
    """A vertical entry from TVD z - 40 to z at x = 5, a horizontal bore along x to x = 60 and four Klovning
    needles at each of MD 52 and 72 (x = 17 and 37)."""
    bore = Trajectory.from_xyz([[5, y, z - 40], [5, y, z], [60, y, z]])
    bore.add_fishbones([52.0, 72.0], 4, length=12.0, exit_angle=90.0, build_angle=0.0)
    return bore


# --- the model of the run tests -------------------------------------------------------------------------------


def dead_oil_water(timer):
    """Single-phase water: the dead-oil physics of models/2ph_do without oil."""
    from darts.physics.base.physics import PhysicsBase
    from darts.physics.dead_oil import DeadOilProperties
    from darts.physics.properties.basic import ConstFunc, PhaseRelPerm
    from darts.physics.properties.density import DensityBasic

    names, phases = ["w", "o"], ["wat", "oil"]
    pc = DeadOilProperties(phases, names, np.ones(2), eps_z=1e-14, temperature=1.0)
    pc.density_ev = dict(wat=DensityBasic(1014, 1e-5), oil=DensityBasic(500, 5e-3))
    pc.viscosity_ev = dict(wat=ConstFunc(0.3), oil=ConstFunc(0.03))
    pc.rel_perm_ev = {p: PhaseRelPerm(p, 0.1, 0.1) for p in phases}
    axes = dict(axes_step=[2.5, 2.5e-3], axes_origin=[0.0, 1e-14], epsilon_z=1e-14)
    spec = PhysicsBase.StateSpecification.P
    physics = PhysicsBase(names, phases, timer, state_spec=spec, **axes)
    physics.add_property_region(pc)
    return physics


class RunModel(DartsModel):
    """physics(timer) (default: dead_oil_water) in a given reservoir with wells written by add(reservoir),
    initialized from state(depth), producers under BHP control, fixed time steps dt [day]; initialized, with output
    to folder."""

    def __init__(self, reservoir, add, folder, bhp=200.0, dt=1e-3, physics=None,
                 state=None):  # fmt: skip
        super().__init__()
        self.reservoir, self.add, self.bhp, self.dt = reservoir, add, bhp, dt
        self.physics = (physics or dead_oil_water)(self.timer)
        self.state = state or (lambda depth: {"pressure": 250.0, "w": 1 - 1e-13})
        self.init()
        self.set_output(output_folder=str(folder), save_initial=False)

    def set_solver(self):
        self.ts_control.dt_first = self.ts_control.dt_max = self.dt
        super().set_solver()

    def set_wells(self):
        self.add(self.reservoir)

    def set_initial_conditions(self):
        mesh = self.reservoir.mesh
        depth = np.asarray(mesh.depth)[: mesh.n_res_blocks]
        self.physics.set_initial_conditions_from_array(mesh, self.state(depth))

    def set_well_controls(
        self,
    ):  # the pressure of segment 0: an EPM well's BHP, a DFM wellhead's THP
        for w in self.reservoir.wells:
            self.set_well_control(
                w.name,
                **{"thp" if w.ms_type == ms_well.MS_Type.DFM else "bhp": self.bhp},
            )

    def steps(self, n):
        self.run(n * self.dt, **QUIET)
        return np.asarray(self.physics.engine.X)


def wellhead_pressure(model, name):
    w = model.reservoir.get_well(name)
    return np.asarray(model.physics.engine.X)[w.well_head_idx * model.physics.n_vars]
