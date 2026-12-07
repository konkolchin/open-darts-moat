"""
Test the physics of trajectory wells in the simulation engines.

The fluxes are those that the engine assembles (enable_flux_output), and the expected values come from the engine's
operator values and from closed-form well indices.
"""

import sys

import numpy as np
import pytest

import darts.engines
from darts.engines import value_vector, well_control_iface
from darts.linear_solvers import SuperLUSolverSpec
from darts.models.dfm_pipe_model import DFMPipeModel
from darts.nonlinear_solvers import ChopSpec, NewtonSolver, Norm
from darts.physics.base.physics import PhysicsBase
from darts.physics.base.property_container import PropertyContainer
from darts.physics.properties.basic import ConstFunc, PhaseRelPerm
from darts.physics.properties.density import DensityBasic
from darts.physics.properties.flash import ConstantK, SinglePhase
from darts.wells import (
    Completion,
    SegmentRules,
    Trajectory,
    add_trajectory_well,
    build_well_geometry,
    mesh_view,
    set_connection_factors,
    write_well,
)
from darts.wells.segments import FRACTURE, HEAT
from darts.wells.well_index import DARCY

from .conftest import *

BHP = well_control_iface.BHP
EPS = 1e-12
SAVE = QUIET | dict(save_well_data=True)  # Output reads every timestep's well states
# crosses 8 cells of 20 x 20 x 10 m below TVD 1000 m, with nodes up to almost dz/2 off the cell centres
OBLIQUE = Trajectory.from_xyz([[5, 5, 990.0], [75, 75, 1048.0]])


def water(timer):
    """Build single-phase water physics, as the trace oil of dead_oil_water stops Newton above round-off."""
    pc = PropertyContainer(["wat"], ["w"], [18.015], eps_z=EPS, temperature=1.0)
    pc.flash_ev, pc.density_ev = SinglePhase(1), dict(wat=DensityBasic(1014.0, 1e-5))
    pc.viscosity_ev, pc.rel_perm_ev = dict(wat=ConstFunc(0.3)), dict(wat=ConstFunc(1.0))
    axes = dict(axes_step=[2.5], axes_origin=[0.0])
    spec = PhysicsBase.StateSpecification.P
    physics = PhysicsBase(["w"], ["wat"], timer, state_spec=spec, **axes)
    physics.add_property_region(pc)
    return physics


def gas_water(timer):
    """Build the physics of gas and water with constant K-values, in which an absent phase has zero density."""
    phases, comps = ["gas", "wat"], ["g", "w"]
    pc = PropertyContainer(phases, comps, [44.0, 18.0], eps_z=EPS, temperature=1.0)
    pc.flash_ev = ConstantK(2, [10.0, 0.1], EPS)
    pc.density_ev = dict(gas=DensityBasic(200.0, 1e-3), wat=DensityBasic(1000.0, 1e-5))
    pc.viscosity_ev = dict(gas=ConstFunc(0.05), wat=ConstFunc(0.5))
    pc.rel_perm_ev = dict(gas=PhaseRelPerm("gas"), wat=PhaseRelPerm("oil"))
    axes = dict(axes_step=[1.0, 0.01], axes_origin=[0.0, EPS], epsilon_z=EPS)
    spec = PhysicsBase.StateSpecification.P
    physics = PhysicsBase(comps, phases, timer, state_spec=spec, **axes)
    physics.add_property_region(pc)
    return physics


def hydrostatic(depth):
    """Return an initial state of water close to hydrostatic equilibrium at the TVDs ``depth`` [m]."""
    return {"pressure": 250.0 + 0.0997 * (np.asarray(depth) - 1000.0)}


def well(model, name):
    """Return the engine well ``name`` of the model; model-local reservoirs have no get_well()."""
    return next(w for w in model.reservoir.wells if w.name == name)


def control(model, name, kind, target, **kw):
    """Set a pressure target at segment 0 (``kind`` BHP) or a rate target of type ``kind`` for producer ``name``."""
    if kind == BHP:
        dfm = well(model, name).ms_type == darts.engines.ms_well.MS_Type.DFM
        return model.set_well_control(name, **{"thp" if dfm else "bhp": target}, **kw)
    model.set_well_control(name, rate=abs(target), rate_type=kind, **kw)


class Model(RunModel):
    """
    RunModel with the physics ``water`` by default, solved to round-off with SuperLU and a Newton tolerance of 1e-9.

    The well residual has a tolerance of 1e-4, because the EPM links of transmissibility 1e5 carry matching round-off.
    """

    def __init__(self, reservoir, add, folder, physics=water, state=None, bhp=200.0,
                 dt=1.0, **newton):  # fmt: skip
        self.newton, state = newton, state or (lambda d: {"pressure": 250.0})
        super().__init__(reservoir, add, folder, bhp, dt, physics, state)

    def set_solver(self):
        super().set_solver()
        newton = dict(tolerance=1e-9, well_tolerance_multiplier=1e5) | self.newton
        self.nonlinear_solver = NewtonSolver(**newton)
        self.linear_solver.spec = SuperLUSolverSpec()


def link(model, a, b):
    """Return the index of the engine link from block ``a`` to block ``b`` in the mesh of ``model``."""
    mesh = model.reservoir.mesh
    m, p = np.asarray(mesh.block_m), np.asarray(mesh.block_p)
    return int(np.flatnonzero((m == a) & (p == b))[0])


def well_links(model, name):
    """Return the connection links (well block to cell, in perforation order) and the inner links of well ``name``."""
    w, mesh = well(model, name), model.reservoir.mesh
    perf = [link(model, w.well_body_idx + p[0], p[1]) for p in w.perforations]
    inside = lambda b: (b >= w.well_head_idx) & (b <= w.well_bottom_idx)
    m, p = np.asarray(mesh.block_m), np.asarray(mesh.block_p)
    return perf, np.flatnonzero(inside(m) & inside(p))


def fluxes(model):
    """Return the molar flux [kmol/day] of every link at the last assembly, summed over phases and components."""
    f = np.asarray(model.physics.engine.darcy_fluxes)
    return f.reshape(len(model.reservoir.mesh.block_m), -1).sum(axis=1)


def operators(model):
    """Return the operator values per block at the last assembly and their layout, the same for well blocks."""
    v = np.asarray(model.physics.engine.op_vals_arr)
    layout = model.physics.reservoir_operators[0]
    return v.reshape(model.reservoir.mesh.n_blocks, -1), layout


class PipeWater(DFMPipeModel):
    """DFM model of a 3 x 3 x 3 water box of 20 m cells with the IAPWS physics of the U-shaped CI model."""

    def __init__(self):
        from dartsflash.components import CompData
        from dartsflash.libflash import EoS
        from dartsflash.mixtures import IAPWS, DARTSFlash

        from darts.physics.iapws_physics import IAPWSPhysics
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
        pc.output_props = {  # the phase properties that DFM pipes interpolate
            f"{q}{p}": lambda a=a, j=j: getattr(pc, a)[j]
            for j, p in enumerate(phases)
            for q, a in (("s", "sat"), ("rho", "dens"), ("mu", "mu"))
        }
        self.physics.add_property_region(pc)
        self.ts_control.dt_first, self.ts_control.dt_max = 1 / 86400, 10 / 86400

    def set_solver(self):
        super().set_solver()
        newton = dict(tolerance=1e-3, max_iterations=20, chop=ChopSpec(mode="local"))
        self.nonlinear_solver = NewtonSolver(coupled_well_res_norm_method=2, **newton)
        self.linear_solver.spec = SuperLUSolverSpec(tolerance=1e-4, max_iterations=20)

    def set_initial_conditions(self):
        mesh = self.reservoir.mesh
        depth = np.asarray(mesh.depth)[: mesh.n_res_blocks]
        values = {"pressure": 1.0 + 0.0961 * depth, "temperature": 330.0 + 0 * depth}
        self.physics.set_initial_conditions_from_array(mesh, values)
        for name, pipe in self.wells.items():
            ic = pipe.initial_conditions.initial_conditions_vector
            self.reservoir.get_well(name).init_state = value_vector(ic)

    def set_well_controls(self):
        control(self, self.reservoir.wells[0].name, BHP, 90.0)


def add_pipe(model, traj, completions=None, rules=None):
    """Add a DFM producer 'D' along ``traj`` and its Pipe to a PipeWater model, and return its WellGeometry."""
    from darts.pipes.pipe import Pipe
    from darts.pipes.set_initial_conditions import LinearAmbientTemperature

    dfm = dict(model="dfm", rules=rules)
    g = add_trajectory_well(model.reservoir, "D", traj, completions, **dfm)
    pipe, tvd = g.pipe_geometry, g.segments["tvd_face"]
    fluid = {"phases_names": ["L"], "phases_compositions": [[1.0]]}
    fluid["pipe_intervals"] = [[tvd[0], tvd[-1]]]  # TVDs are absolute
    head = (1.0 + 0.0961 * pipe.TVD_segments[0], 330.0, 0.0, 0)  # like the cells
    ic = LinearAmbientTemperature("D", pipe, model.physics, *head, "segment_idx", fluid)
    dfm = dict(drift_flux_model="tang_2019")
    model.wells = {"D": Pipe("D", pipe, model.physics, model.reservoir, ic, **dfm)}
    return g


# --- hydrostatics, heads, controls and heat ---------------------------------------------------------------------


class StaticPipe(PipeWater):
    """
    PipeWater model with a DFM producer 'D' from inside the grid down an oblique path, under a THP control.

    The THP control holds the initial cell pressure at segment 0, a 1 m control volume in the first cell. The Newton
    tolerance is 1e-8 on the normalized residual, as the absolute one counts the pipe's energy in kJ.
    """

    def __init__(self):
        super().__init__()
        self.ts_control.dt_first = self.ts_control.dt_max = 1.0

    def set_solver(self):
        super().set_solver()
        chop = ChopSpec(mode="local")
        self.nonlinear_solver = NewtonSolver(tolerance=1e-8, chop=chop)

    def set_wells(self):
        traj = Trajectory.from_xyz([[5, 5, 1002.0], [55, 55, 1058.0]])
        rules = SegmentRules(top_length=1.0, min_length=0.1)
        self.geometry = add_pipe(self, traj, rules=rules)

    def set_well_controls(self):
        p = 1.0 + 0.0961 * self.geometry.pipe_geometry.TVD_segments[0]
        control(self, "D", BHP, p)


@pytest.mark.parametrize("kind", ["epm", "dfm"])
def test_static_oblique_well(kind, tmp_path):
    """
    Check that oblique EPM and DFM wells in hydrostatic equilibrium carry no flow.

    Each well is shut for 5 days while the cells reach the engine's discrete equilibrium, where a link uses the mean
    density of its blocks, then reopened at the control pressure of that rule. In 20 one-day timesteps each flux stays
    below 1e-5 of its flux at a 1 bar drawdown, or 1e-4 for the semi-explicit DFM well.
    """
    if kind == "epm":
        res = struct(4, 4, 5, 20.0, 20.0, 10.0, start_z=1000.0)
        g = build_well_geometry(res, "P", OBLIQUE)
        bhp = hydrostatic(g.segments["tvd_node"][0])["pressure"]  # at the root node
        m = Model(res, lambda r: write_well(r, g), tmp_path, state=hydrostatic, bhp=bhp)
        half, tol = 5.0, 1e-5  # dz / 2
    else:
        m, half, tol = StaticPipe(), 10.0, 1e-4
        m.init()
        m.set_output(output_folder=str(tmp_path), save_initial=False)
        g = m.geometry
    offset = np.abs(g.connections["depth_cell"] - g.connections["depth_node"])
    assert half / 2 < offset.max() <= half
    e, w, cf = m.physics.engine, m.reservoir.wells[0], g.connections["cf"].copy()
    set_connection_factors(m, w.name, scale=0)
    m.run(5.0, **QUIET)
    t, (md, tvd) = g.intervals, (g.segments[k][0] for k in ("md_node", "tvd_node"))
    c = t["local"][np.searchsorted(t["md1"], md)]  # the control node's cell
    v, o = operators(m)
    # Only one phase is present, so the sum over the phases is its density. The control node's density comes from
    # its current state, whose pressure the starting BHP keeps within a small fraction of a bar of the target.
    rho = v[:, o.GRAV_OP : o.GRAV_OP + m.physics.nph].sum(axis=1)
    mean, p = (rho[c] + rho[w.well_head_idx]) / 2, np.asarray(e.X)[c * m.physics.n_vars]
    dz = np.asarray(m.reservoir.mesh.depth)[c] - tvd
    control(m, w.name, BHP, p - mean * GRAVITY * dz)
    set_connection_factors(m, w.name, cf=cf)
    cells, wi = (np.array([q[i] for q in w.perforations]) for i in (1, 2))
    nph, ne = m.physics.nph, o.ne
    lam = v[cells, o.LAMBDA_OP : o.LAMBDA_OP + nph]
    rho_m = v[cells, o.FLUX_OP : o.FLUX_OP + nph * ne].reshape(-1, nph, ne)[..., 0]
    unit, (perf, inner) = wi * (lam * rho_m).sum(axis=1), well_links(m, w.name)
    e.enable_flux_output()
    # Check every timestep, because the closed box drains or fills within days, and a BHP off the hydrostatic
    # pressure at the root node shows only in the first timesteps.
    for _ in range(20):
        m.run(1.0, **QUIET)
        f = np.abs(fluxes(m))
        assert np.all(f[perf] < tol * unit) and np.all(f[inner] < tol * unit.sum())


@pytest.mark.parametrize("node_depth", ["path", "cell"])
def test_absent_phase_perforation_head(node_depth, tmp_path):
    """
    Check the water flux between a water-filled cell and a gas-filled EPM node in one assembly.

    In water-hydrostatic balance, with the node 4.9 m above the cell centre or at its depth (node_depth='cell'), the
    link's mean water density ρ_w/2 gives the bias T·λ_w·(ρ_w/2)·g·Δz of docs/technical_reference/well_traj.md.
    """
    res = struct(2, 1, 1, 10.0, 10.0, 10.0, start_z=1000.0)  # conn_mesh needs a link
    traj = Trajectory.from_xyz([[-5, 5, 1000.1], [5, 5, 1000.1]])  # into cell 0
    add = lambda r: add_trajectory_well(r, "P", traj, node_depth=node_depth)
    state = lambda d: {"pressure": 200.0, "g": EPS}  # water
    m = Model(res, add, tmp_path, physics=gas_water, state=state)
    e, w, nv = m.physics.engine, res.wells[0], m.physics.n_vars
    c, b = w.perforations[0][1], w.well_body_idx
    k = link(m, c, b)
    gdz = np.asarray(res.mesh.grav_coef)[k]  # g·Δz
    dz = 4.9 if node_depth == "path" else 0.0
    assert gdz == pytest.approx(dz * GRAVITY, rel=1e-12)
    e.enable_flux_output()
    e.assemble_linear_system(1.0)
    v, o = operators(m)
    x = np.asarray(e.X)
    x[b * nv : b * nv + 2] = x[c * nv] - v[c, o.GRAV_OP + 1] * gdz, 1 - EPS  # gas
    e.assemble_linear_system(1.0)
    v, o = operators(m)
    flux = np.asarray(e.darcy_fluxes).reshape(-1, 2, 2)[k]  # by phase and component
    assert v[b, o.GRAV_OP + 1] == 0 and not flux[0].any()
    lam, rho = v[c, o.LAMBDA_OP + 1], v[c, o.GRAV_OP + 1]
    beta = v[c, o.FLUX_OP + 2 : o.FLUX_OP + 4]  # water's x_c·ρ_m per component
    expected = np.asarray(res.mesh.tran)[k] * lam * rho / 2 * gdz * beta
    np.testing.assert_allclose(flux[1], expected, rtol=1e-10, atol=1e-12)


def test_rate_control_with_datum(tmp_path):
    """
    Check rate control of an oblique EPM producer whose BHP reference (datum) lies inside the grid.

    The head block and the root node sit at the datum's TVD, so the link between them has no gravity term.
    """
    res = struct(4, 4, 5, 20.0, 20.0, 10.0, start_z=1000.0)
    add = lambda r: add_trajectory_well(r, "P", OBLIQUE, datum_md=40.0)
    m = Model(res, add, tmp_path)
    w, depth = res.wells[0], np.asarray(res.mesh.depth)
    datum = pytest.approx(OBLIQUE.position(40.0)[2], abs=1e-12)
    assert depth[w.well_head_idx] == depth[w.well_body_idx] == datum
    control(m, "P", well_control_iface.MOLAR_RATE, 500.0, phase_name="wat")
    m.physics.engine.enable_flux_output()
    m.run(3.0, **QUIET)
    q = fluxes(m)[link(m, w.well_body_idx, w.well_head_idx)]
    assert q == pytest.approx(500.0, rel=1e-6)


class HeatWell(PipeWater):
    """PipeWater model with a thermal EPM well 'H' without completions, whose connections carry heat only."""

    def set_wells(self):
        traj = Trajectory.from_xyz([[30, 30, 990.0], [30, 30, 1010.0]])
        self.geometry = add_trajectory_well(self.reservoir, "H", traj, [], thermal=True)


def test_heat_only_record_conduction():
    """
    Check the heat flux of a heat-only connection (WI 0) between a cell at 330 K and a well block at 350 K.

    It equals WID·(1 - φ)·λ·ΔT with the porosity φ and rock conductivity λ of the cell, as the well block has no rock.
    """
    m = HeatWell()
    m.init()
    con, w, mesh = m.geometry.connections, m.reservoir.wells[0], m.reservoir.mesh
    e = m.physics.engine
    assert con["kind"].tolist() == [HEAT] and con["cf"].tolist() == [0]
    c, b, nv = int(con["local"][0]), w.well_body_idx, m.physics.n_vars
    np.asarray(e.X)[b * nv + 1] = 350.0
    e.enable_flux_output()
    e.assemble_linear_system(1.0)
    rock = (1 - np.asarray(mesh.poro)[c]) * np.asarray(mesh.rock_cond)[c]
    expected = con["wid"][0] * rock * (330.0 - 350.0)
    fourier = np.asarray(e.fourier_fluxes).reshape(-1, m.physics.nph + 1)
    assert fourier[link(m, c, b), -1] == pytest.approx(expected, rel=1e-12)


# --- DFM, fractures and MPFA meshes -----------------------------------------------------------------------------


class CpgPipe(PipeWater):
    """PipeWater model on a corner-point box with 10-degree dip and a deviated DFM producer 'D' with lumped needles."""

    def __init__(self):
        super().__init__()
        self.reservoir = cpg(size=(DX, DY, DZ), dip=10.0)
        self.reservoir.grav_acceleration_for_spe = 9.80665

    def set_wells(self):
        traj = Trajectory.from_xyz([[15, 10, 960.0], [15, 10, 995.0], [75, 50, 1036.0]])
        ids = traj.add_fishbones([60.0], 4, length=12, exit_angle=90, build_angle=0)
        comps = [Completion(40.0, 200.0)] + [Completion(60.0, 72.0, b) for b in ids]
        add_pipe(self, traj, comps)


def test_dfm_on_dipping_cpg(tmp_path):
    """
    Check a run of the deviated DFM producer of CpgPipe on a corner-point grid with dipping layers.

    In 10 one-second timesteps it holds its THP, draws down its cells and closes the mass balance of its pipe.
    test_builder.test_records_per_family checks its connections.
    """
    m = CpgPipe()
    m.init()
    m.set_output(output_folder=str(tmp_path), save_initial=False)
    e, w, mesh = m.physics.engine, m.reservoir.wells[0], m.reservoir.mesh
    body = np.arange(w.well_body_idx, w.well_head_idx + w.num_segments)
    pv = np.asarray(mesh.volume)[body] * np.asarray(mesh.poro)[body]
    mass = lambda ops: pv @ np.asarray(ops).reshape(mesh.n_blocks, -1)[body, 0]
    start, (perf, _) = mass(e.op_vals_arr_n), well_links(m, "D")
    head, p0 = link(m, w.well_body_idx, w.well_head_idx), np.asarray(e.X)[::2].copy()
    e.enable_flux_output()
    net = through = 0.0
    for _ in range(10):
        t = e.t
        m.run(1 / 86400, **QUIET)
        f = fluxes(m)
        net += (e.t - t) * (-f[perf].sum() - f[head])
        through += (e.t - t) * f[head]
    assert abs(net - (mass(e.op_vals_arr) - start)) <= 1e-6 * through
    assert wellhead_pressure(m, "D") == pytest.approx(90.0, rel=1e-8)
    cells = [q[1] for q in w.perforations]
    assert np.all(np.asarray(e.X)[::2][cells] < p0[cells])


def test_fracture_record(tmp_path):
    """
    Check the connection of a well that crosses a 1 mm fracture at right angles.

    The well crosses the fracture between two unit hexahedra at MD 1.5 m and gets one FRACTURE connection there, with
    the factor darcy·2π·k_f·a/ln(0.14·sqrt(D_1² + D_2²)/r_w) for the aperture a, k_f = a²/12 and D_1 = D_2 = 1 m.
    """
    res, (g,) = fractured_pair_well(tmp_path)
    m = Model(res, lambda r: None, tmp_path / "run", dt=1e-3)
    con, frac = g.connections, g.connections["kind"] == FRACTURE
    md = g.segments["md_node"][con["segment"][frac]]
    np.testing.assert_allclose(md, [1.5], rtol=1e-12)  # one connection, at MD 1.5
    a, rw = 1e-3, 0.2159 / 2
    cf = DARCY * 2 * np.pi * (a**2 / 12 * 1e15) * a / np.log(0.14 * 2**0.5 / rw)
    np.testing.assert_allclose(con["cf"][frac], cf, rtol=1e-12)
    m.physics.engine.enable_flux_output()
    m.run(1e-3, **QUIET)
    perf, _ = well_links(m, g.name)
    assert fluxes(m)[np.array(perf)[frac]] < 0  # the fracture produces into the well
    m.run(2e-3, **QUIET)


def test_m_well(mpfa_reservoir_module, monkeypatch, request, tmp_path):
    """
    Check a deviated EPM well on the MPFA mesh meshes/wedge.msh of models/2ph_do_thermal_mpfa.

    It uses that model's reservoir and physics and has one connection per node, in node order, as add_wells_mpfa
    requires. Under an oil rate target the engine's and Output's rates meet the target, and the rates per connection add
    up to the wellhead rate once the storage of the well blocks has decayed. A datum raises ValueError, and
    set_connection_factors refuses a well of add_well, as the mesh keeps its WIs in the stencils.
    """
    threads = getattr(darts.engines, "get_num_threads", lambda: 0)()
    if threads:  # with OpenMP, the MPFA engine needs one thread, as in its main.py
        darts.engines.set_num_threads(1)
        request.addfinalizer(lambda: darts.engines.set_num_threads(threads))
    monkeypatch.setitem(sys.modules, "reservoir", mpfa_reservoir_module)  # for model.py
    module = load(MPFA / "model.py", "mpfa_model")
    xyz = [[100.0, 200.0, -2.0], [500.0, 650.0, 4.0], [900.0, 700.0, 12.0]]
    traj = Trajectory.from_xyz(xyz)

    class M(module.Model):
        def set_wells(self):
            mesh_view(self.reservoir, z_down=True)  # gravity is off
            add_trajectory_well(self.reservoir, "P", traj)

        def set_boundary_conditions(self):
            oil = dict(phase_name="oil")
            control(self, "P", well_control_iface.VOLUMETRIC_RATE, 20.0, **oil)

    m = M(mesh_file=str(MPFA / "meshes/wedge.msh"))
    m.init()
    m.set_output(output_folder=str(tmp_path), save_initial=False)
    w = m.reservoir.wells[0]
    assert [p[0] for p in w.perforations] == list(range(len(w.perforations)))
    with pytest.raises(ValueError, match="not on M meshes"):
        build_well_geometry(m.reservoir, "Q", traj, datum_md=300.0)
    m.ts_control.dt_first = m.ts_control.dt_max = 0.01
    for _ in range(3):
        m.run(0.01, **SAVE)
    out = m.output.store_well_time_data()
    rates = m.physics.engine.time_data["P : oil rate (m3/day)"]
    wellhead = out["well_P_volumetric_rate_oil_at_wh"]
    np.testing.assert_allclose([rates, wellhead], -20.0, rtol=1e-6)
    n = len(w.perforations)
    perf = np.array([out[f"well_P_perf_{i}_volumetric_rate_oil"] for i in range(n)])
    assert perf.shape == (n, 3)
    np.testing.assert_allclose(perf[:, -1].sum(), wellhead[-1], rtol=1e-3)
    del m.reservoir.trajectory_wells["P"]  # treat P as a well of add_well
    with pytest.raises(NotImplementedError, match="stencils"):
        set_connection_factors(m, "P", scale=0)


# --- completions in time ----------------------------------------------------------------------------------------


def test_completion_shut_and_reopen(tmp_path):
    """
    Check shutting and reopening one completion of an oblique EPM producer during a run.

    set_connection_factors shuts its completion of multiplier 2 after 3 timesteps and reopens it from ``cf_open`` after
    6 timesteps. Output computes every stored row with the current WIs, so the shut completion shows production in the
    shut timesteps, as docs/technical_reference/well_traj.md documents.
    """
    res = struct(4, 4, 5, 20.0, 20.0, 10.0, start_z=1000.0)
    s = build_well_geometry(res, "P", OBLIQUE).segments  # open hole, one node per visit
    j = int(np.argmax(s["md1"] - s["md0"]))
    a, b = s["md0"][j], s["md1"][j]
    comps = [Completion(0.0, a), Completion(a, b, multiplier=2.0), Completion(b, 200.0)]
    add = lambda r: add_trajectory_well(r, "P", OBLIQUE, comps)
    m = Model(res, add, tmp_path, dt=1e-3)
    con, w, e = res.trajectory_wells["P"].connections, res.wells[0], m.physics.engine
    assert con["segment"][j] == j  # connection j belongs to visit j
    wi, tran = [p[2] for p in w.perforations], np.asarray(res.mesh.tran).copy()
    perf, _ = well_links(m, "P")
    i_w, cell = w.perforations[j][:2]
    shut = [perf[j], link(m, cell, w.well_body_idx + i_w)]  # both directions
    e.enable_flux_output()
    m.run(3e-3, **SAVE)
    cf = np.where(np.arange(len(wi)) == j, 0.0, con["cf"])
    set_connection_factors(m, "P", cf=cf)
    assert [p[2] for p in w.perforations] == cf.tolist()
    for _ in range(3):
        m.run(1e-3, **SAVE)
        f = fluxes(m)
        assert not f[shut].any() and np.all(np.delete(f[perf], j) < 0)
    set_connection_factors(m, "P", cf=con["cf_open"])
    assert [p[2] for p in w.perforations] == wi
    np.testing.assert_array_equal(res.mesh.tran, tran)
    m.run(3e-3, **SAVE)
    rate = np.asarray(e.time_data[f"P : p {j} c 0 rate (Kmol/day)"])
    assert rate.size == 9 and not rate[3:6].any()
    assert np.all(np.delete(rate, [3, 4, 5]) < 0)
    out = m.output.store_well_time_data()
    rows = np.array([out[f"well_P_perf_{i}_molar_rate_w"] for i in range(len(wi))])
    np.testing.assert_allclose(rows[:, -1], fluxes(m)[perf], rtol=1e-12)
    assert np.all(rows[j, 3:6] < 0)


# --- productivity -----------------------------------------------------------------------------------------------


def steady_pi(res, traj, folder, boundary):
    """
    Return the steady productivity index [kmol/(day·bar)] of a BHP producer along ``traj`` in ``res``.

    The cells of the mask ``boundary`` get 1e8 times their volume, so they keep their initial pressure. Four one-day
    timesteps reach steady state, and the index is the head-link flux over the drawdown at the head block.
    """
    np.asarray(res.mesh.volume)[: boundary.size][boundary] *= 1e8
    add = lambda r: add_trajectory_well(r, "P", traj)
    m = Model(res, add, folder, state=hydrostatic, norm=Norm.LINF)
    m.physics.engine.enable_flux_output()
    m.run(4.0, **QUIET)
    w, depth = res.wells[0], np.asarray(res.mesh.depth)
    drawdown = hydrostatic(depth[w.well_head_idx])["pressure"] - m.bhp
    return fluxes(m)[link(m, w.well_body_idx, w.well_head_idx)] / drawdown


def test_orientation_invariance(tmp_path):
    """
    Check that the steady productivity index of a horizontal well does not depend on its direction in the grid.

    The cylinder of fixed pressure around the well is close enough for the WIs to take a sizeable share of the drawdown.
    """
    n, c = 21, 105.0
    x = (np.arange(n) + 0.5) * 10.0
    boundary = np.tile((np.hypot(*np.meshgrid(x - c, x - c)) > 80.0).ravel(), 7)
    pi = []
    for azimuth in (90.0, 30.0):
        res = struct(n, n, 7, 10.0, 10.0, 10.0, perm=(100.0,) * 3, start_z=1000.0)
        u = np.array([np.sin(np.radians(azimuth)), np.cos(np.radians(azimuth)), 0.0])
        start = np.array([c, c, 1035.0]) - 30.0 * u
        traj = Trajectory.from_survey([0, 60], [90, 90], [azimuth] * 2, start)
        pi.append(steady_pi(res, traj, tmp_path / str(azimuth), boundary))
    assert pi[1] == pytest.approx(pi[0], rel=0.05)


def test_hex_and_tet_pi(record_property, tmp_path):
    """
    Compare the steady productivity index of a deviated well on hexahedra and on tetrahedra.

    The ratio is reported as pi_tet_over_hex, an uncalibrated comparison, and checked only to be within 25 % of 1.
    """
    e = np.arange(13) * 10.0
    nodes, hexes = hex_rows(e, e, 1000.0 + e[:4])
    i, j = (np.arange(hexes.shape[0]) // d % 12 for d in (1, 12))
    ring = (np.minimum(i, j) == 0) | (np.maximum(i, j) == 11)
    traj = Trajectory.from_xyz([[30.0, 40.0, 1001.0], [90.0, 80.0, 1029.0]])
    pi, tets = [], np.concatenate([hexes[:, t] for t in TETS])
    for kind, rows in (("hexahedron", hexes), ("tetra", tets)):
        path = tmp_path / f"{kind}.msh"
        write_msh(path, nodes, [(kind, rows, np.ones(len(rows), int))])
        res = unstruct(path, {"matrix": [1]})
        boundary = np.tile(ring, len(rows) // len(hexes))  # tetrahedron h + n·t in h
        pi.append(steady_pi(res, traj, tmp_path / kind, boundary))
    record_property("pi_tet_over_hex", pi[1] / pi[0])
    assert pi[1] == pytest.approx(pi[0], rel=0.25)
