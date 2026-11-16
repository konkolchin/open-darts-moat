"""
Simulation tests of wells along arbitrary trajectories: the DFM CI model
models/dfm_well/2ph_1comp_coupled_dfm_well_reservoir rebuilt from a vertical
trajectory, the projected thermal WID of a fixed-temperature well against a fine radial
grid and the earth temperature at the grid entry, the U-shaped CI model
models/dfm_well/1ph_1comp_u_shaped_well in the engine and its closed loop as a
heat-only DFM well in a box (S and CPG), and an EPM tree on the GPU engine against the
CPU engine. The closed loop runs with DARTS_SLOW_TESTS=1, the GPU test with a GPU build
and a GPU.
"""

import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

import darts.engines
from darts.engines import well_control_iface
from darts.models.darts_model import DartsModel
from darts.physics.base.physics import PhysicsBase
from darts.wells import (
    Completion,
    EarthProfile,
    Trajectory,
    add_trajectory_well,
    build_well_geometry,
    earth_thermal_props,
    set_connection_factors,
    write_well,
)
from darts.wells.segments import HEAT

from .conftest import load, slow
from .test_builder import QUIET, Water, fishbone
from .test_mesh_view import timer
from .test_segments import struct, u_shaped_module, vertical

DFM_MODELS = Path(__file__).resolve().parents[2] / "models/dfm_well"
COUPLED = DFM_MODELS / "2ph_1comp_coupled_dfm_well_reservoir"
U_SHAPED = DFM_MODELS / "1ph_1comp_u_shaped_well"
# the arrays that add_wells writes (tran apart: WIs agree to rounding)
ARRAYS = ("depth", "volume", "poro", "op_num", "heat_capacity", "rock_cond")
ARRAYS += ("mob_multiplier", "block_m", "block_p", "tranD")
eq = np.testing.assert_array_equal


def _gpu():
    """A GPU build (darts.engines copies to devices) and a GPU that nvidia-smi lists."""
    smi = hasattr(darts.engines, "copy_data_to_device") and shutil.which("nvidia-smi")
    return bool(smi) and not subprocess.run([smi, "-L"], capture_output=True).returncode


gpu = pytest.mark.skipif(not _gpu(), reason="needs a GPU build and a GPU")


def test_dfm_legacy_equivalence(tmp_path, monkeypatch):
    """The coupled CI model (a DFM CO2 injector of 41 segments of 50 m, perforated in
    the 50 m layer of a radial grid with R0 = ID/2) rebuilt from a vertical trajectory:
    its own set_wells runs with the TrajectoryPipeGeometry and write_well of 41 CVs of
    50 m and a completion over the layer in place of PipeGeometry, add_well and
    add_perforation. The engine arrays are the legacy build's (the WIs to rounding),
    and over the model's CI horizon so are the time steps and, to 1e-10, the
    solution."""
    monkeypatch.chdir(tmp_path)
    module = load(COUPLED / "model.py", "coupled_dfm_model")

    class Rebuilt(module.Model):
        def set_wells(self):
            res, d, layer = self.reservoir, self.well_1_ID, [Completion(2000.0, 2050.0)]
            traj = Trajectory.from_xyz([[0.0, 0.0, 0.0], [0.0, 0.0, 2050.0]])
            keys = dict(model="dfm", diameter=d, tubing_id=d, roughness=2.032e-5)
            g = build_well_geometry(res, "I1", traj, layer, **keys)
            with pytest.MonkeyPatch.context() as m:
                m.setattr(module, "PipeGeometry", lambda *args: g.pipe_geometry)
                m.setattr(res, "add_well", lambda *args, **kw: write_well(res, g))
                m.setattr(res, "add_perforation", lambda *args, **kw: None)
                super().set_wells()

    models = [module.Model(), Rebuilt()]
    for m in models:
        m.init()
        m.set_output(output_folder=type(m).__name__, save_initial=False)
    pipes = [type(m.wells["I1"].geometry).__name__ for m in models]
    assert pipes == ["PipeGeometry", "TrajectoryPipeGeometry"]
    a, b = (m.reservoir.mesh for m in models)
    for key in ARRAYS:
        eq(getattr(a, key), getattr(b, key), err_msg=key)
    np.testing.assert_allclose(b.tran, a.tran, rtol=1e-14, atol=0)
    for m in models:
        m.run(m.ts_control.runtime, **QUIET)
    a, b = (m.nonlinear_solver.stats for m in models)
    assert b.n_timesteps_total == a.n_timesteps_total
    assert b.n_newton_total == a.n_newton_total
    x = [np.asarray(m.physics.engine.X) for m in models]
    np.testing.assert_allclose(x[1], x[0], rtol=1e-10, atol=0)


def temperatures(model):
    """Temperature of every block [K], the last variable of a PT state."""
    nv = model.physics.n_vars
    return np.asarray(model.physics.engine.X)[nv - 1 :: nv]


def heat_rate(model):
    """Heat flow from the first well into its cells [kJ/day], WID·(1 - φ)λ·ΔT per
    record: the engine's rock conduction on a link to a block without rock."""
    mesh, w, T = model.reservoir.mesh, model.reservoir.wells[0], temperatures(model)
    poro, lam = np.asarray(mesh.poro), np.asarray(mesh.rock_cond)
    i_w, c, _, tran_d = np.array(w.perforations).T  # tranD = 2·WID
    b, c = w.well_body_idx + i_w.astype(int), c.astype(int)
    return np.sum(tran_d / 2 * (1 - poro[c]) * lam[c] * (T[b] - T[c]))


RW, T_W = 0.1, 350.0  # [m], [K] the radius and temperature of the heated well
LAM, HCAP = 3.0 * 86.4, 2200.0  # rock λ [kJ/(m·day·K)] and heat capacity [kJ/(m³·K)]
EARTH_T = lambda z: 288.15 + 0.03 * z  # [K] initializes the formation
EARTH = EarthProfile([0.0], [3.0], [2650.0], [900.0], EARTH_T)


class Conduction(DartsModel):
    """
    Heat flow from a heat-only EPM well (completions=[], thermal=True) at (x, y) into
    the 10 m layer of a reservoir at TVD 1000 to 1010: an injector under BHP control at
    the initial pressure whose blocks, made huge, keep the injection temperature T_W,
    in single-phase water of constant properties without fluid conduction, so that heat
    moves by rock conduction alone; initialized, with output to folder.
    """

    def __init__(self, reservoir, xy, folder):
        from darts.physics.base.property_container import PropertyContainer
        from darts.physics.properties.basic import ConstFunc
        from darts.physics.properties.density import DensityBasic
        from darts.physics.properties.enthalpy import EnthalpyBasic
        from darts.physics.properties.flash import SinglePhase

        super().__init__()
        self.reservoir, self.xy = reservoir, xy
        pc = PropertyContainer(["wat"], ["w"], np.ones(1), temperature=None)
        pc.flash_ev, pc.rock_energy_ev = SinglePhase(nc=1), EnthalpyBasic(hcap=1.0)
        pc.density_ev = {"wat": DensityBasic(1000.0, 1e-5)}
        pc.enthalpy_ev = {"wat": EnthalpyBasic(hcap=4.18)}
        pc.viscosity_ev, pc.rel_perm_ev = {"wat": ConstFunc(0.5)}, {"wat": ConstFunc(1)}
        pc.conductivity_ev = {"wat": ConstFunc(0.0)}
        spec = PhysicsBase.StateSpecification.PT
        axes = dict(axes_step=[1.0, 1.0], axes_origin=[0.0, 273.15])
        self.physics = PhysicsBase(["w"], ["wat"], self.timer, state_spec=spec, **axes)
        self.physics.add_property_region(pc)
        self.init()
        self.set_output(output_folder=str(folder), save_initial=False)

    def set_solver(self):
        self.ts_control.dt_first, self.ts_control.dt_max = 1e-2, 100.0
        super().set_solver()

    def set_wells(self):
        traj = Trajectory.from_xyz([[*self.xy, 995.0], [*self.xy, 1015.0]])
        keys = dict(diameter=2 * RW, thermal=True)
        g = build_well_geometry(self.reservoir, "W", traj, [], **keys)
        g.segments["volume"][:] = 1e20  # blocks of a fixed temperature
        write_well(self.reservoir, g)

    def set_initial_conditions(self):
        mesh = self.reservoir.mesh
        depth = np.asarray(mesh.depth)[: mesh.n_res_blocks]
        values = {"pressure": 200.0, "temperature": EARTH_T(depth)}
        self.physics.set_initial_conditions_from_array(mesh, values)

    def set_well_controls(self):
        bhp = dict(control_type=well_control_iface.BHP, is_inj=True, target=200.0)
        bhp |= dict(inj_composition=[], inj_temp=T_W)
        self.physics.set_well_controls(self.reservoir.wells[0].control, **bhp)


def test_thermal_geometry(tmp_path):
    """A well of radius 0.1 m kept at 350 K heats a 10 m layer initially at 318 K: in
    the 10 m cells of a Cartesian box its projected WID gives, after 3000 days, the heat
    rate of a fine radial grid around it (1000 rings from 5 mm, the radial WID to the
    ring-0 centre) within 10 %. A thermal DFM well from the surface into the box takes,
    at its first in-grid node, the earth temperature of the function that initialized
    the reservoir, within 0.1 K of the initial temperature of that node's cell."""
    from darts.reservoirs.struct_radial_reservoir import StructRadialReservoir

    rock = dict(rcond=LAM, hcap=HCAP)
    box = struct(21, 21, 1, 10.0, 10.0, 10.0, (1e-6,) * 3, start_z=1000.0, **rock)
    rings = dict(logspace=True, nr=1000, R0=RW, R1=200.0, depth=1005.0, **rock)
    radial = StructRadialReservoir(timer(), 1, 5e-3, 10.0, 0.2, 1e-6, 1e-6, **rings)
    radial.init_reservoir()
    cartesian = Conduction(box, (105.0, 105.0), tmp_path / "S")
    initial = temperatures(cartesian).copy()
    rates = []
    for m in (cartesian, Conduction(radial, (0.0, 0.0), tmp_path / "SR")):
        m.run(3000.0, **QUIET)
        w = m.reservoir.wells[0]
        well = temperatures(m)[w.well_head_idx : w.well_bottom_idx + 1]
        np.testing.assert_allclose(well, T_W, rtol=0, atol=1e-9)
        rates.append(heat_rate(m))
    assert rates[0] == pytest.approx(rates[1], rel=0.1) and rates[1] > 0
    keys = dict(model="dfm", thermal=True, earth=EARTH)
    g = build_well_geometry(box, "D", vertical(0.0, 1015.0), [], **keys)
    T, c = earth_thermal_props(g, EARTH)[0]["T"], g.connections
    first = np.argmin(c["segment"])  # a record of the first in-grid CV
    assert abs(T[c["segment"][first]] - initial[c["local"][first]]) < 0.1


LOOP_T = lambda z: 298.15 + 0.025 * z  # [K] initializes the box and the U-shaped well


def closed_loop(module, host):
    """
    The U-shaped CI model (module): its physics, injection control and horizon, with
    its trajectory (TVD from 0) as a heat-only DFM well (completions=[], thermal=True,
    drift_flux_model='tang_2019', the CI model's diameter, roughness and receiving
    outlet) in a 600 x 300 x 1050 m box of its formation rock (100 x 100 x 105 m cells,
    negligible permeability), as S or as CPG (host 'C'), whose initial temperature
    LOOP_T the well's fluid starts from too.
    """
    from darts.pipes.pipe import Pipe
    from darts.pipes.set_initial_conditions import LinearAmbientTemperature
    from darts.reservoirs.cpg_reservoir import CPG_Reservoir
    from darts.tools.gen_cpg_grid import gen_cpg_grid

    size, perm = (6, 3, 10, 100.0, 100.0, 105.0), (1e-10,) * 3
    rock = dict(rcond=3.0 * 86.4, hcap=5250.0)

    class Loop(module.Model):
        def set_reservoir(self):
            if host == "S":
                self.reservoir = struct(*size, perm, start_z=0.0, **rock)
                return
            arrays = gen_cpg_grid(*size, *perm, 0.2, start_z=0.0)
            self.reservoir = res = CPG_Reservoir(self.timer, arrays)
            res.init_reservoir()  # makes its rock arrays
            res.conduction[:], res.hcap[:] = rock["rcond"], rock["hcap"]

        def set_wells(self):
            shift = (-50.0, -150.0, 0.0)  # into the box
            traj = self.trajectory.transformed(offset=shift)
            d, name = self.well_ID, self.well_name
            keys = dict(model="dfm", thermal=True, diameter=d, tubing_id=d)
            keys["roughness"] = self.wall_roughness
            g = build_well_geometry(self.reservoir, name, traj, [], **keys)
            pipe, self.geometry = g.pipe_geometry, g
            pipe.segment_volumes[-1] = self.producer_boundary_volume
            write_well(self.reservoir, g)
            fluid = {"phases_names": ["L"], "phases_compositions": [[1.0]]}
            fluid["pipe_intervals"] = [[pipe.TVD_faces.min(), pipe.TVD_faces.max()]]
            head = (10.0, LOOP_T(pipe.TVD_segments[0]), 0.025, 0)
            ic = LinearAmbientTemperature(name, pipe, self.physics, *head, fluid)
            args = (name, pipe, self.physics, self.reservoir, ic)
            self.wells = {name: Pipe(*args, drift_flux_model="tang_2019")}

        def set_initial_conditions(self):
            mesh = self.reservoir.mesh
            z = np.asarray(mesh.depth)[: mesh.n_res_blocks]
            values = {"pressure": 200.0 + 0.0980665 * z, "temperature": LOOP_T(z)}
            self.physics.set_initial_conditions_from_array(mesh, values)
            for w in self.reservoir.wells:
                ic = self.wells[w.name].initial_conditions.initial_conditions_vector
                w.init_state = darts.engines.value_vector(ic)

    return Loop()


@slow
def test_closed_loop_in_a_box(tmp_path, monkeypatch):
    """The U-shaped loop as a heat-only DFM well in a box, as S and as CPG: no record
    on segment 0 (whose heat link is dropped with a warning), HEAT records elsewhere; it
    runs the CI horizon of 600 s, after which the outlet temperature, read in the last
    regular segment (upstream of the receiving one), lies between the injection
    temperature and the hottest initial formation temperature along the loop. The two
    hosts give the outlet temperature and the heat flow through the records (from the
    formation into the well) within 1 %."""
    monkeypatch.chdir(tmp_path)
    module = u_shaped_module(monkeypatch)
    outlet, heat = [], []
    for host in ("S", "C"):
        model = closed_loop(module, host)
        with pytest.warns(UserWarning, match="segment 0"):
            model.init()
        model.set_output(output_folder=host, save_initial=False)
        con = model.geometry.connections
        assert 0 not in con["segment"] and np.all(con["kind"] == HEAT)
        model.run(model.ts_control.runtime, **QUIET)
        w = model.reservoir.wells[0]
        outlet.append(temperatures(model)[w.well_head_idx + w.num_segments - 2])
        heat.append(heat_rate(model))
        hottest = LOOP_T(model.geometry.segments["tvd_face"].max())
        assert model.injection_temperature < outlet[-1] < hottest
    assert outlet[1] == pytest.approx(outlet[0], rel=1e-2)
    assert heat[1] == pytest.approx(heat[0], rel=1e-2) and heat[0] < 0


def test_u_shaped_model_runs(tmp_path, monkeypatch):
    """The U-shaped CI model in the engine: the heat records of segments 1 to 59 link
    their blocks to the innermost rings with WI 0 and tranD = 2·WID, segment 0 has none,
    the blocks lie at the ring depths and the receiving block holds 1e20 m³; three
    steps of the injection ramp converge without a cut, cool segment 1 (segment 0 holds
    the injection temperature) and drive the water through the well (inlet pressure
    above the receiving block's)."""
    monkeypatch.chdir(tmp_path)
    model = u_shaped_module(monkeypatch).Model()
    model.init()
    model.set_output(output_folder="out", save_initial=False)
    res, w, nv = model.reservoir, model.reservoir.wells[0], model.physics.n_vars
    mesh, head, ring0 = res.mesh, w.well_head_idx, np.arange(res.nz) * res.nx
    m, p = np.asarray(mesh.block_m), np.asarray(mesh.block_p)
    link = (m >= head) & (p < mesh.n_res_blocks)
    eq(m[link] - head, np.arange(1, res.nz))
    eq(p[link], ring0[1:])
    eq(np.asarray(mesh.tran)[link], 0.0)
    eq(np.asarray(mesh.tranD)[link], 2 * res.trajectory_wells["U1"].connections["wid"])
    depth, blocks = np.asarray(mesh.depth), slice(head, head + w.num_segments)
    eq(depth[blocks], depth[ring0])
    assert np.asarray(mesh.volume)[blocks][-1] == 1e20
    first = temperatures(model)[head + 1]
    model.run(7 / 86400, **QUIET)  # steps of 1, 2 and 4 s
    stats = model.nonlinear_solver.stats
    assert (stats.n_timesteps_total, stats.n_timesteps_wasted) == (3, 0)
    x = np.asarray(model.physics.engine.X)[head * nv : (head + w.num_segments) * nv]
    assert x[2 * nv - 1] < first and x[0] > x[-nv]  # T of segment 1, p of both ends


def assert_within_gpu_tolerances(x, ref, n_res, nv):
    """The CI's check of GPU solutions (darts.tools.cicd_tools.check_performance), per
    variable over the reservoir and over the well blocks: max|x - ref| <= 0.1 range and
    |x - ref|₂ <= 0.01 n·range, with the range of ref, or max(|ref|, 1) and the first
    check alone where ref is constant."""
    cut = n_res * nv
    for name, part in (("reservoir", slice(cut)), ("well", slice(cut, None))):
        for v in range(nv):
            a, b = x[part][v::nv], ref[part][v::nv]
            scale, span = max(np.abs(b).max(), 1.0), np.ptp(b)
            ranged = span > np.finfo(float).eps * scale
            d = np.abs(a - b) / (span if ranged else scale)
            norm = np.linalg.norm(d) / d.size if ranged else 0.0
            assert d.max() <= 0.1 and norm <= 0.01, (name, v, d.max(), norm)


class GpuWater(Water):
    """Water of test_builder on the GPU engine."""

    def init(self, *args, **kwargs):
        super().init(*args, platform="gpu", **kwargs)


@gpu
def test_gpu_equals_cpu(tmp_path, monkeypatch):
    """The S fishbone producer of test_builder.test_epm_fishbone_producer_runs_and_shuts
    (an EPM 'cells' tree) on the GPU engine: the engine arrays are those of the CPU
    engine's model, after 10 steps its solution is within the CI's GPU tolerances of the
    CPU solution, and shut by set_connection_factors(scale=0), which writes the WIs to
    the device too, its wellhead rate falls to almost nothing in one step."""
    monkeypatch.chdir(tmp_path)
    add = lambda r: add_trajectory_well(r, "P", fishbone(1025.0, 30.0))
    models = []
    for cls in (Water, GpuWater):
        res = struct(3, 3, 3, 20.0, 40.0, 20.0, start_z=1000.0)
        models.append(cls(res, add, tmp_path / cls.__name__))
    assert len(models[0].reservoir.wells[0].segment_outlets)  # a tree
    a, b = (m.reservoir.mesh for m in models)
    for key in (*ARRAYS, "tran"):
        eq(getattr(a, key), getattr(b, key), err_msg=key)
    cpu, on_gpu = (m.steps(10) for m in models)
    assert_within_gpu_tolerances(on_gpu, cpu, a.n_res_blocks, models[0].physics.n_vars)
    rate = lambda: models[1].physics.engine.time_data["P : c 0 rate (Kmol/day)"][-1]
    q = rate()  # < 0: producing
    set_connection_factors(models[1], "P", scale=0)
    models[1].steps(1)
    assert abs(rate()) < 1e-3 * -q
