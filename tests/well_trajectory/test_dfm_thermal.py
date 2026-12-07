"""
Test simulations of DFM and thermal wells along arbitrary trajectories.

The closed-loop test runs only with DARTS_SLOW_TESTS=1, and the GPU test needs a GPU build and a GPU.
"""

import shutil
import subprocess

import numpy as np
import pytest

import darts.engines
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

from .conftest import *

# the arrays that add_wells writes, except tran, whose WIs agree only to rounding
ARRAYS = ("depth", "volume", "poro", "op_num", "heat_capacity", "rock_cond")
ARRAYS += ("mob_multiplier", "block_m", "block_p", "tranD")


def _gpu():
    """Return whether darts is a GPU build (darts.engines copies to devices) and nvidia-smi lists a GPU."""
    smi = hasattr(darts.engines, "copy_data_to_device") and shutil.which("nvidia-smi")
    return bool(smi) and not subprocess.run([smi, "-L"], capture_output=True).returncode


gpu = pytest.mark.skipif(not _gpu(), reason="needs a GPU build and a GPU")


def test_dfm_legacy_equivalence(tmp_path, monkeypatch):
    """
    Check that the coupled DFM CI model gives the same run when its well is built from a vertical trajectory.

    build_well_geometry and write_well replace PipeGeometry, add_well and add_perforation in the model's set_wells. The
    engine arrays, timesteps and Newton iterations stay the same, and the solution agrees within a relative 1e-10.
    """
    monkeypatch.chdir(tmp_path)
    path = MODELS / "dfm_well/2ph_1comp_coupled_dfm_well_reservoir/model.py"
    module = load(path, "coupled_dfm_model")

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
    """Return the temperature [K] of every block, the last variable of a pressure-temperature state."""
    nv = model.physics.n_vars
    return np.asarray(model.physics.engine.X)[nv - 1 :: nv]


def heat_rate(model):
    """Return the heat flow [kJ/day] from the first well into the cells, Σ WID·(1 - φ)·λ·(T_well - T_cell)."""
    mesh, w, T = model.reservoir.mesh, model.reservoir.wells[0], temperatures(model)
    poro, lam = np.asarray(mesh.poro), np.asarray(mesh.rock_cond)
    i_w, c, _, tran_d = np.array(w.perforations).T  # tranD = 2·WID
    b, c = w.well_body_idx + i_w.astype(int), c.astype(int)
    return np.sum(tran_d / 2 * (1 - poro[c]) * lam[c] * (T[b] - T[c]))


RW, T_W = 0.1, 350.0  # radius [m] and temperature [K] of the heated well
LAM, HCAP = 3.0 * 86.4, 2200.0  # rock λ [kJ/(m·day·K)] and heat capacity [kJ/(m³·K)]
EARTH_T = lambda z: 288.15 + 0.03 * z  # initial temperature [K] of the formation
EARTH = EarthProfile([0.0], [3.0], [2650.0], [900.0], EARTH_T)


def plain_water(timer):
    """Build the physics of single-phase water with constant properties and without fluid heat conduction."""
    from darts.physics.base.property_container import PropertyContainer
    from darts.physics.properties.basic import ConstFunc
    from darts.physics.properties.density import DensityBasic
    from darts.physics.properties.enthalpy import EnthalpyBasic
    from darts.physics.properties.flash import SinglePhase

    pc = PropertyContainer(["wat"], ["w"], np.ones(1), temperature=None)
    pc.flash_ev, pc.rock_energy_ev = SinglePhase(nc=1), EnthalpyBasic(hcap=1.0)
    pc.density_ev = {"wat": DensityBasic(1000.0, 1e-5)}
    pc.enthalpy_ev = {"wat": EnthalpyBasic(hcap=4.18)}
    pc.viscosity_ev, pc.rel_perm_ev = {"wat": ConstFunc(0.5)}, {"wat": ConstFunc(1)}
    pc.conductivity_ev = {"wat": ConstFunc(0.0)}
    spec = PhysicsBase.StateSpecification.PT
    axes = dict(axes_step=[1.0, 1.0], axes_origin=[0.0, 273.15])
    physics = PhysicsBase(["w"], ["wat"], timer, state_spec=spec, **axes)
    physics.add_property_region(pc)
    return physics


class Conduction(RunModel):
    """
    RunModel of the heat flow from a heat-only EPM well 'W' at ``xy`` into a 10 m layer at TVD 1000 to 1010 m.

    The well blocks, of 1e20 m³, stay at T_W, and with plain_water heat moves by rock conduction alone.
    """

    def __init__(self, reservoir, xy, folder):
        def add(res):
            traj = Trajectory.from_xyz([[*xy, 995.0], [*xy, 1015.0]])
            g = build_well_geometry(res, "W", traj, [], diameter=2 * RW, thermal=True)
            g.segments["volume"][:] = 1e20  # blocks of a fixed temperature
            write_well(res, g)

        state = lambda depth: {"pressure": 200.0, "temperature": EARTH_T(depth)}
        super().__init__(
            reservoir, add, folder, dt=1e-2, physics=plain_water, state=state
        )

    def set_solver(self):
        super().set_solver()
        self.ts_control.dt_max = 100.0

    def set_well_controls(self):
        w = self.reservoir.wells[0].name
        self.set_well_control(
            w, bhp=200.0, is_inj=True, inj_composition=[], inj_temp=T_W
        )


def test_thermal_geometry(tmp_path):
    """
    Check the projected thermal WID against a fine radial grid, and the earth temperature of a DFM well.

    After 3000 days the heat rate from a well at 350 K into 10 m cells is within 10 % of that into 1000 radial rings. A
    thermal DFM well's earth temperature at its first in-grid control volume matches the cell within 0.1 K.
    """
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
    first = np.argmin(c["segment"])  # a connection of the first in-grid control volume
    assert abs(T[c["segment"][first]] - initial[c["local"][first]]) < 0.1


LOOP_T = lambda z: 298.15 + 0.025 * z  # initial temperature [K] of the box and the well


def closed_loop(module, host):
    """
    Return the U-shaped CI model of ``module`` with its closed loop as a heat-only DFM well in a box, before init().

    ``host`` is 'S' for a structured or 'C' for a corner-point box, whose cells start at LOOP_T, as the well does.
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
            ic = LinearAmbientTemperature(
                name, pipe, self.physics, *head, "segment_idx", fluid
            )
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
    """
    Check the closed loop of the U-shaped model as a heat-only DFM well in a structured and a corner-point box.

    init drops the heat link of segment 0 with a warning. After 600 s the outlet temperature lies between the injection
    temperature and the hottest formation temperature, and the two boxes agree on it and on the heat flow within 1 %.
    """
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
    """
    Check the setup of the U-shaped CI model and its first timesteps in the engine.

    Each segment except 0 has a heat connection with WI 0 to the innermost ring of its layer. Three timesteps of the
    injection ramp converge without a cut, cool segment 1 and push the water through the well.
    """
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
    model.run(7 / 86400, **QUIET)  # timesteps of 1, 2 and 4 s
    stats = model.nonlinear_solver.stats
    assert (stats.n_timesteps_total, stats.n_timesteps_wasted) == (3, 0)
    x = np.asarray(model.physics.engine.X)[head * nv : (head + w.num_segments) * nv]
    assert x[2 * nv - 1] < first and x[0] > x[-nv]  # T of segment 1, p of both ends


def assert_within_gpu_tolerances(x, ref, n_res, nv):
    """
    Assert that the GPU solution ``x`` is within the CI's GPU tolerances of the CPU solution ``ref``.

    As in darts.tools.cicd_tools.check_performance, each variable needs max|x - ref| <= 0.1·R and |x - ref|₂ <= 0.01·n·R
    over the ``n_res`` reservoir blocks and over the well blocks, where R is the range of ref, or max(max|ref|, 1) with
    the first condition only if ref is constant.
    """
    cut = n_res * nv
    for name, part in (("reservoir", slice(cut)), ("well", slice(cut, None))):
        for v in range(nv):
            a, b = x[part][v::nv], ref[part][v::nv]
            scale, span = max(np.abs(b).max(), 1.0), np.ptp(b)
            ranged = span > np.finfo(float).eps * scale
            d = np.abs(a - b) / (span if ranged else scale)
            norm = np.linalg.norm(d) / d.size if ranged else 0.0
            assert d.max() <= 0.1 and norm <= 0.01, (name, v, d.max(), norm)


class GpuRunModel(RunModel):
    """RunModel on the GPU engine."""

    def init(self, *args, **kwargs):
        super().init(*args, platform="gpu", **kwargs)


@gpu
def test_gpu_equals_cpu(tmp_path, monkeypatch):
    """
    Check that an EPM fishbone producer on the GPU engine matches the CPU engine.

    The producer of test_builder.test_epm_fishbone_producer_runs_and_shuts gets the same engine arrays and a solution
    within the CI's GPU tolerances, and set_connection_factors shuts it on the device too.
    """
    monkeypatch.chdir(tmp_path)
    add = lambda r: add_trajectory_well(r, "P", fishbone_trajectory(1025.0, 30.0))
    models = []
    for cls in (RunModel, GpuRunModel):
        res = struct(3, 3, 3, 20.0, 40.0, 20.0, start_z=1000.0)
        models.append(cls(res, add, tmp_path / cls.__name__))
    assert len(models[0].reservoir.wells[0].segment_outlets)  # a tree
    a, b = (m.reservoir.mesh for m in models)
    for key in (*ARRAYS, "tran"):
        eq(getattr(a, key), getattr(b, key), err_msg=key)
    cpu, on_gpu = (m.steps(10) for m in models)
    assert_within_gpu_tolerances(on_gpu, cpu, a.n_res_blocks, models[0].physics.n_vars)
    rate = lambda: models[1].physics.engine.time_data["P : c 0 rate (Kmol/day)"][-1]
    q = rate()  # negative for a producer
    set_connection_factors(models[1], "P", scale=0)
    models[1].steps(1)
    assert abs(rate()) < 1e-3 * -q
