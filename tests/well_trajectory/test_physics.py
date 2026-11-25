"""
Physics and consistency tests of trajectory wells in the engines: the hydrostatic equilibrium of oblique EPM and DFM
wells, the perforation head (one for all phases), rate control with a datum, the conduction of a heat-only record, the
mass balance of a DFM well with lumped needles on a dipping corner-point grid, a fracture record, an EPM well on an
MPFA mesh, a completion shut and reopened in time, and the steady productivity index of wells across grid
orientations and cell shapes. Fluxes are those the engine assembles (enable_flux_output); expected values come from
the engine's operator values and the closed forms of the well indices.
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
SAVE = QUIET | dict(save_well_data=True)  # well states of every step, for Output
# through 8 cells of 20 x 20 x 10 m from TVD 1000, its nodes up to nearly dz/2 off the cell centres
OBLIQUE = Trajectory.from_xyz([[5, 5, 990.0], [75, 75, 1048.0]])


def water(timer):
    """Single-phase water of one component: conftest.dead_oil_water without its trace oil component, whose residual,
    normalized by its tiny mass, stops Newton above round-off."""
    pc = PropertyContainer(["wat"], ["w"], [18.015], eps_z=EPS, temperature=1.0)
    pc.flash_ev, pc.density_ev = SinglePhase(1), dict(wat=DensityBasic(1014.0, 1e-5))
    pc.viscosity_ev, pc.rel_perm_ev = dict(wat=ConstFunc(0.3)), dict(wat=ConstFunc(1.0))
    axes = dict(axes_step=[2.5], axes_origin=[0.0])
    spec = PhysicsBase.StateSpecification.P
    physics = PhysicsBase(["w"], ["wat"], timer, state_spec=spec, **axes)
    physics.add_property_region(pc)
    return physics


def gas_water(timer):
    """Gas and water with constant K-values, whose flash reports a phase without fraction as absent, with zero
    density."""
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
    """Water close to hydrostatic equilibrium: 250 bar at TVD 1000 m, 0.0997 bar/m."""
    return {"pressure": 250.0 + 0.0997 * (np.asarray(depth) - 1000.0)}


def well(model, name):
    """The engine well of that name (model-local reservoirs have no get_well)."""
    return next(w for w in model.reservoir.wells if w.name == name)


def control(model, name, kind, target, **kw):
    """Set the control of a producer: the pressure of segment 0 (BHP: an EPM well's BHP, a DFM wellhead's THP) or a
    rate (well_control_iface types)."""
    if kind == BHP:
        dfm = well(model, name).ms_type == darts.engines.ms_well.MS_Type.DFM
        return model.set_well_control(name, **{"thp" if dfm else "bhp": target}, **kw)
    model.set_well_control(name, rate=abs(target), rate_type=kind, **kw)


class Model(RunModel):
    """RunModel with physics(timer) (default: water) and fixed steps of dt days (default 1) solved to round-off:
    SuperLU and a Newton tolerance of 1e-9, 1e-4 for the wells, whose residual has the round-off of the 1e5 links
    between EPM blocks."""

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
    """Index of the engine link from block a to block b."""
    mesh = model.reservoir.mesh
    m, p = np.asarray(mesh.block_m), np.asarray(mesh.block_p)
    return int(np.flatnonzero((m == a) & (p == b))[0])


def well_links(model, name):
    """The links of a well's records (well block to cell, in perforation order) and the links between its blocks."""
    w, mesh = well(model, name), model.reservoir.mesh
    perf = [link(model, w.well_body_idx + p[0], p[1]) for p in w.perforations]
    inside = lambda b: (b >= w.well_head_idx) & (b <= w.well_bottom_idx)
    m, p = np.asarray(mesh.block_m), np.asarray(mesh.block_p)
    return perf, np.flatnonzero(inside(m) & inside(p))


def fluxes(model):
    """Molar flux [kmol/day] of every engine link at the last assembly, summed over phases and components."""
    f = np.asarray(model.physics.engine.darcy_fluxes)
    return f.reshape(len(model.reservoir.mesh.block_m), -1).sum(axis=1)


def operators(model):
    """Operator values per block at the last assembly, and the operator layout (that of the well operators too)."""
    v = np.asarray(model.physics.engine.op_vals_arr)
    layout = model.physics.reservoir_operators[0]
    return v.reshape(model.reservoir.mesh.n_blocks, -1), layout


class PipeWater(DFMPipeModel):
    """A 3 x 3 x 3 S box of 20 m cells from TVD 1000 m holding water with the physics of
    models/dfm_well/1ph_1comp_u_shaped_well (IAPWS, PT), for DFM producers under wellhead-pressure control."""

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
    """A DFM producer 'D' along traj and its Pipe (tang_2019), initially hydrostatic with liquid water at 330 K from
    its wellhead, at the reservoir's initial pressure there."""
    from darts.pipes.pipe import Pipe
    from darts.pipes.set_initial_conditions import LinearAmbientTemperature

    dfm = dict(model="dfm", rules=rules)
    g = add_trajectory_well(model.reservoir, "D", traj, completions, **dfm)
    pipe, tvd = g.pipe_geometry, g.segments["tvd_face"]
    fluid = {"phases_names": ["L"], "phases_compositions": [[1.0]]}
    fluid["pipe_intervals"] = [[tvd[0], tvd[-1]]]  # TVDs are absolute
    head = (1.0 + 0.0961 * pipe.TVD_segments[0], 330.0, 0.0, 0)  # PipeWater's cells'
    ic = LinearAmbientTemperature("D", pipe, model.physics, *head, fluid)
    dfm = dict(drift_flux_model="tang_2019")
    model.wells = {"D": Pipe("D", pipe, model.physics, model.reservoir, ic, **dfm)}
    return g


# --- hydrostatics, heads, controls and heat ---------------------------------------------------------------------


class StaticPipe(PipeWater):
    """PipeWater with a DFM producer from inside the grid (segment 0, the wellhead CV and control block, carved in
    its first cell) down an oblique path, one CV per cell visit, under BHP control at about the reservoir's pressure.
    One-day steps take the normalized residual: the absolute one counts the pipe's energy in kJ, which Newton does
    not bring to 1e-3 with such steps."""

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
    """Oblique EPM 'cells' and DFM wells in boxes of water, their nodes up to dz/2 off the cell centres, shut in
    (set_connection_factors(scale=0)) while the cells reach the engine's discrete hydrostatic equilibrium, then
    reopened with BHP = the pressure at the control node (EPM: the root, whose depth the wellhead takes; DFM:
    segment 0) from the cell holding it, by the head of a well-cell link (the cell's density). In each of 20 one-day
    steps, each record's flux is below 1e-5 (EPM) or 1e-4 (DFM, semi-explicit pipe velocities) of its flux at a 1
    bar drawdown, and each flux between the well's blocks below that fraction of the well's."""
    if kind == "epm":
        res = struct(4, 4, 5, 20.0, 20.0, 10.0, start_z=1000.0)
        g = build_well_geometry(res, "P", OBLIQUE)
        bhp = hydrostatic(g.segments["tvd_node"][0])["pressure"]  # at the root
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
    assert w.mixture_head
    set_connection_factors(m, w.name, scale=0)
    m.run(5.0, **QUIET)
    t, (md, tvd) = g.intervals, (g.segments[k][0] for k in ("md_node", "tvd_node"))
    c = t["local"][np.searchsorted(t["md1"], md)]  # the control node's cell
    v, o = operators(m)
    rho = v[
        c, o.GRAV_OP : o.GRAV_OP + m.physics.nph
    ].sum()  # one phase: the cell's mixture density
    p, dz = (
        np.asarray(e.X)[c * m.physics.n_vars],
        np.asarray(m.reservoir.mesh.depth)[c] - tvd,
    )
    control(m, w.name, BHP, p - rho * GRAVITY * dz)
    set_connection_factors(m, w.name, cf=cf)
    cells, wi = (np.array([q[i] for q in w.perforations]) for i in (1, 2))
    nph, ne = m.physics.nph, o.ne
    lam = v[cells, o.LAMBDA_OP : o.LAMBDA_OP + nph]
    rho_m = v[cells, o.FLUX_OP : o.FLUX_OP + nph * ne].reshape(-1, nph, ne)[..., 0]
    unit, (perf, inner) = wi * (lam * rho_m).sum(axis=1), well_links(m, w.name)
    e.enable_flux_output()
    # every step: the closed box drains or fills within days, so a BHP off the hydrostatic pressure at the root
    # shows in the first steps only
    for _ in range(20):
        m.run(1.0, **QUIET)
        f = np.abs(fluxes(m))
        assert np.all(f[perf] < tol * unit) and np.all(f[inner] < tol * unit.sum())


def two_cells(tmp_path, state, node_depth=None):
    """Gas and water in two cells of 10 m (a link for conn_mesh) and an EPM producer whose node is 4.9 m above the
    centre of cell 0 on its path ('cell': at its depth), with flux output; the model, its cell and node."""
    res = struct(2, 1, 1, 10.0, 10.0, 10.0, start_z=1000.0)
    traj = Trajectory.from_xyz([[-5, 5, 1000.1], [5, 5, 1000.1]])  # into cell 0
    add = lambda r: add_trajectory_well(r, "P", traj, node_depth=node_depth)
    m = Model(res, add, tmp_path, physics=gas_water, state=lambda d: state)
    m.physics.engine.enable_flux_output()
    return m, res.wells[0].perforations[0][1], res.wells[0].well_body_idx


def gas_node(m, c, b):
    """Fill block b with gas in water-hydrostatic balance with the water of cell c, p_c - p_b = ρ_w·g·Δz, and
    assemble; their link, its g·Δz, the link's fluxes (phase, component) and the operator values."""
    e, nv, k = m.physics.engine, m.physics.n_vars, link(m, c, b)
    gdz = np.asarray(m.reservoir.mesh.grav_coef)[k]
    e.assemble_linear_system(1.0)
    v, o = operators(m)
    x = np.asarray(e.X)
    x[b * nv : b * nv + 2] = x[c * nv] - v[c, o.GRAV_OP + 1] * gdz, 1 - EPS
    e.assemble_linear_system(1.0)
    return k, gdz, np.asarray(e.darcy_fluxes).reshape(-1, 2, 2)[k], *operators(m)


WATER = {"pressure": 200.0, "g": EPS}


@pytest.mark.parametrize("node_depth", ["path", "cell"])
def test_perforation_head(node_depth, tmp_path):
    """One assembly: a water-filled cell and a gas-filled node in water-hydrostatic balance. The well's link takes
    one head for all phases, from the cell's mixture density Σ S_q·ρ_q (water here), so neither phase flows (1e-12
    of the water flux at a drawdown of 1 bar), where the mean of the two blocks' phase densities would give water,
    absent in the node, half its head."""
    m, c, b = two_cells(tmp_path, WATER, node_depth)
    k, gdz, flux, v, o = gas_node(m, c, b)
    assert m.reservoir.wells[0].mixture_head
    assert gdz == pytest.approx((4.9 if node_depth == "path" else 0) * GRAVITY)
    assert v[b, o.GRAV_OP + 1] == 0 and v[c, o.SAT_OP + 1] == 1  # water in c only
    unit = m.reservoir.mesh.tran[k] * v[c, o.LAMBDA_OP + 1] * v[c, o.FLUX_OP + 3]
    np.testing.assert_allclose(flux, 0.0, atol=1e-12 * unit)


def test_perforation_head_legacy_well(tmp_path):
    """A well of add_well() with one block (ms_epm=False) at the depth of the upper of its two cells, gas-filled and
    in water-hydrostatic balance with the lower one, next to a trajectory well: without mixture_head, its link to the
    lower cell keeps the mean of the two blocks' phase densities, and water, absent in the block, flows from that
    cell by half its head over the 10 m (1e-10). The engine's mask, of which Python gets a copy, marks the blocks of
    the trajectory well only."""

    def add(r):
        r.add_well("P")
        for k in (1, 2):
            r.add_perforation("P", (1, 1, k))
        add_trajectory_well(r, "T", Trajectory.from_xyz([[15, 5, 990], [15, 5, 1030]]))

    res = struct(2, 1, 2, 10.0, 10.0, 10.0, start_z=1000.0)
    m = Model(res, add, tmp_path, physics=gas_water, state=lambda d: WATER)
    m.physics.engine.enable_flux_output()
    w, t = res.wells
    assert not w.mixture_head and [p[0] for p in w.perforations] == [0, 0]
    mask = res.mesh.mixture_head_block
    assert mask[w.well_body_idx] == 0 and mask[t.well_body_idx] == 1
    mask[t.well_body_idx] = 0
    assert res.mesh.mixture_head_block[t.well_body_idx] == 1
    c = w.perforations[1][1]  # the lower cell
    k, gdz, flux, v, o = gas_node(m, c, w.well_body_idx)
    assert gdz == pytest.approx(10.0 * GRAVITY)
    beta = v[c, o.FLUX_OP + 2 : o.FLUX_OP + 4]  # water's x_c·ρ_m per component
    rho = v[c, o.GRAV_OP + 1]
    expected = res.mesh.tran[k] * v[c, o.LAMBDA_OP + 1] * rho / 2 * gdz * beta
    np.testing.assert_allclose(flux[1], expected, rtol=1e-10)


def test_perforation_head_two_phase(tmp_path):
    """One link of a two-phase cell and a two-phase node 0.5 bar below the cell's pressure at the node's depth by
    the cell's mixture density ρ_mix = Σ S_q·ρ_q: both phases flow out of the cell by the one potential difference
    -0.5 bar, as the engine's fluxes give (1e-10), and the node's and the cell's Jacobian blocks by both blocks'
    variables equal central differences of the residual (1e-7 of each block), the head depending on the cell's
    variables only. The wellhead block, 1 mbar above the node, keeps the residual of the node, and so the noise of
    the differences, small."""
    # states inside OBL hypercubes; the other cell 0.4 bar higher, so that the reservoir
    # link has no upwind tie
    m, c, b = two_cells(tmp_path, {"pressure": 200.3, "g": 0.307})
    e, nv, k, mesh = m.physics.engine, m.physics.n_vars, link(m, c, b), m.reservoir.mesh
    x = np.asarray(e.X)
    x[(1 - c) * nv] += 0.4
    e.assemble_linear_system(1.0)
    v, o = operators(m)
    rho = v[c, o.SAT_OP : o.SAT_OP + 2] @ v[c, o.GRAV_OP : o.GRAV_OP + 2]
    x[b * nv : b * nv + 2] = x[c * nv] - rho * mesh.grav_coef[k] - 0.5, 0.503
    h = m.reservoir.wells[0].well_head_idx
    x[h * nv : h * nv + 2] = x[b * nv] + 1e-3, x[b * nv + 1]
    e.assemble_linear_system(1.0)
    v, o = operators(m)
    assert 0 < v[c, o.SAT_OP] < 1 and 0 < v[b, o.SAT_OP] < 1
    beta = v[c, o.FLUX_OP : o.FLUX_OP + 4].reshape(2, 2)  # x_c·ρ_m per phase, component
    lam = v[c, o.LAMBDA_OP : o.LAMBDA_OP + 2, None]
    flux = np.asarray(e.darcy_fluxes).reshape(-1, 2, 2)[k]
    np.testing.assert_allclose(flux, 0.5 * mesh.tran[k] * lam * beta, rtol=1e-10)

    rows, cols, x0 = np.asarray(e.jac_rows), np.asarray(e.jac_cols), x.copy()
    jac = np.asarray(e.jac_vals).reshape(-1, nv, nv).copy()  # equation, variable

    def block(i, j):  # the Jacobian block of row i and column j
        return jac[rows[i] + np.flatnonzero(cols[rows[i] : rows[i + 1]] == j)[0]]

    for j in (b, c):
        for var, h in ((0, 1e-6), (1, 1e-7)):  # pressure, gas fraction
            rhs = []
            for sign in (1, -1):
                x[j * nv + var] += sign * h
                e.assemble_linear_system(1.0)
                rhs.append(np.array(e.RHS).reshape(-1, nv))
                x[:] = x0
            fd = (rhs[0] - rhs[1]) / (2 * h)
            for i in (b, c):
                d = block(i, j)
                atol = 1e-7 * np.abs(d).max()
                np.testing.assert_allclose(fd[i], d[:, var], 1e-7, atol)


def test_output_rates_two_phase(tmp_path):
    """An oblique EPM producer with its nodes up to nearly dz/2 off the cell centres in gas and water, Pc-free and
    single-region: Output's perforation rates of the last stored row, with the cells' mixture density on their
    links, are the engine's fluxes of its last assembly (1e-10)."""
    res = struct(4, 4, 5, 20.0, 20.0, 10.0, start_z=1000.0)
    add = lambda r: add_trajectory_well(r, "P", OBLIQUE)
    state = lambda d: {"pressure": 200.5 + 0.05 * (d - 1000.0), "g": 0.3}
    m = Model(res, add, tmp_path, physics=gas_water, state=state, bhp=199.0)
    m.physics.engine.enable_flux_output()
    m.run(2.0, **SAVE)
    out = m.output.store_well_time_data()
    perf = well_links(m, "P")[0]
    assert np.abs(np.asarray(res.mesh.grav_coef)[perf]).max() > 4.0 * GRAVITY
    flux = np.asarray(m.physics.engine.darcy_fluxes).reshape(-1, 2, 2)[perf]
    rate = lambda i, n: out[f"well_P_perf_{i}_molar_rate_{n}"][-1]
    rates = [[rate(i, "g"), rate(i, "w")] for i in range(len(perf))]
    np.testing.assert_allclose(rates, flux.sum(axis=1), rtol=1e-10)


def test_rate_control_with_datum(tmp_path):
    """An oblique EPM producer under water rate control with its datum inside the grid: the wellhead sits at the
    datum's TVD, the root's, so the head link has no gravity term and its converged flux equals the target of the
    gravity-free rate equation (1e-6)."""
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
    """PipeWater with an EPM well of heat-only records in one cell."""

    def set_wells(self):
        traj = Trajectory.from_xyz([[30, 30, 990.0], [30, 30, 1010.0]])
        self.geometry = add_trajectory_well(self.reservoir, "H", traj, [], thermal=True)


def test_heat_only_record_conduction():
    """One assembly with a heat-only record (WI 0) between a cell at 330 K and its well block at 350 K: the Fourier
    flux of the link is WID·(1 - φ)λ·ΔT with the cell's porosity and rock conductivity, the well block (porosity 1,
    no rock) adding none (1e-12)."""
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
    """PipeWater on a CPG box whose layers dip 10 degrees, with a deviated DFM producer from above the grid and one
    sub of four completed 12 m needles (lumped)."""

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
    """A deviated DFM producer (tang_2019) with lumped needles on a gen_cpg_grid with dipping layers, 10 one-second
    steps under wellhead-pressure control: it meets its wellhead pressure, draws down its perforated cells, and the
    inflow through its records minus the outflow at its wellhead equals the change of its mass, 1e-6 of the
    throughput. A run check: these hold for any records (pinned by test_builder.test_records_per_family)."""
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
    """A well along x through two unit hexahedra whose shared face is a vertical 1 mm fracture, crossed normally at
    MD 1.5: one FRACTURE record, its node at the mid-MD of its piece [1.4995, 1.5005] and with the CF of a normal
    crossing, darcy·2π·k_f·a/ln(0.14·sqrt(D_1² + D_2²)/r_w), k_f = a²/12, D the unit polygon's sizes (1e-12); in a
    run of 3 steps the producer drains the fracture through it."""
    res, (g,) = fractured_pair_well(tmp_path)
    m = Model(res, lambda r: None, tmp_path / "run", dt=1e-3)
    con, frac = g.connections, g.connections["kind"] == FRACTURE
    md = g.segments["md_node"][con["segment"][frac]]
    np.testing.assert_allclose(md, [1.5], rtol=1e-12)  # one record
    a, rw = 1e-3, 0.2159 / 2
    cf = DARCY * 2 * np.pi * (a**2 / 12 * 1e15) * a / np.log(0.14 * 2**0.5 / rw)
    np.testing.assert_allclose(con["cf"][frac], cf, rtol=1e-12)
    m.physics.engine.enable_flux_output()
    m.run(1e-3, **QUIET)
    perf, _ = well_links(m, g.name)
    assert fluxes(m)[np.array(perf)[frac]] < 0  # the fracture produces into the well
    m.run(2e-3, **QUIET)


def test_m_well(mpfa_reservoir_module, monkeypatch, request, tmp_path):
    """A deviated EPM 'cells' chain (node_depth='cell', thermal=False: WID 0 as in every MPFA model) on
    meshes/wedge.msh with the model-local reservoir and the physics of models/2ph_do_thermal_mpfa, on one thread as
    that model runs: its records, one per node in node order, pass the order rule of add_wells_mpfa; a datum raises;
    under an oil rate target for 3 steps, the target is met, and Output's well time data have the target at the
    wellhead and a rate per record, which add up to it at the last row (1e-3: the start-up storage of the well
    blocks has decayed). Taken as a well of add_well, set_connection_factors refuses it: the mesh keeps WIs in
    stencils."""
    threads = getattr(darts.engines, "get_num_threads", lambda: 0)()
    if threads:  # OpenMP build: the MPFA engine needs one thread (its main.py)
        darts.engines.set_num_threads(1)
        request.addfinalizer(lambda: darts.engines.set_num_threads(threads))
    monkeypatch.setitem(sys.modules, "reservoir", mpfa_reservoir_module)  # model.py's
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
    del m.reservoir.trajectory_wells["P"]  # as a well of add_well and add_perforation
    with pytest.raises(NotImplementedError, match="stencils"):
        set_connection_factors(m, "P", scale=0)


# --- completions in time ----------------------------------------------------------------------------------------


def test_completion_shut_and_reopen(tmp_path):
    """An oblique EPM 'cells' producer whose longest visit is a completion of multiplier 2, shut by
    set_connection_factors after step 3 and reopened from connections['cf_open'] after step 6, with Pc-free
    single-region physics: well.perforations follows each change; the shut record's links carry no flux and its
    engine time_data rate is exactly 0 in the steps it is shut, while the others produce; reopened, the WIs are the
    originals bitwise (cf_open carries the multiplier). Output's rates of the last stored row are the engine's
    fluxes of its last assembly (1e-12); it reports every stored row with the WIs current at its call, so the shut
    record produces in the rows of the shut steps (the documented limitation)."""
    res = struct(4, 4, 5, 20.0, 20.0, 10.0, start_z=1000.0)
    s = build_well_geometry(res, "P", OBLIQUE).segments  # open hole: one node per visit
    j = int(np.argmax(s["md1"] - s["md0"]))
    a, b = s["md0"][j], s["md1"][j]
    comps = [Completion(0.0, a), Completion(a, b, multiplier=2.0), Completion(b, 200.0)]
    add = lambda r: add_trajectory_well(r, "P", OBLIQUE, comps)
    m = Model(res, add, tmp_path, dt=1e-3)
    con, w, e = res.trajectory_wells["P"].connections, res.wells[0], m.physics.engine
    assert con["segment"][j] == j  # record j is visit j's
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
    """Productivity index [kmol/(day·bar)] of a BHP producer along traj in res at steady state, the cells boundary
    keeping their initial hydrostatic pressure (volume × 1e8): its head-link flux over the drawdown at the head's
    depth. Four one-day steps, many times the cells' diffusion time, reach steady state; the residual is normalized
    per cell."""
    np.asarray(res.mesh.volume)[: boundary.size][boundary] *= 1e8
    add = lambda r: add_trajectory_well(r, "P", traj)
    m = Model(res, add, folder, state=hydrostatic, norm=Norm.LINF)
    m.physics.engine.enable_flux_output()
    m.run(4.0, **QUIET)
    w, depth = res.wells[0], np.asarray(res.mesh.depth)
    drawdown = hydrostatic(depth[w.well_head_idx])["pressure"] - m.bhp
    return fluxes(m)[link(m, w.well_body_idx, w.well_head_idx)] / drawdown


def test_orientation_invariance(tmp_path):
    """Horizontal 60 m wells through the centre of a box of 21 x 21 x 7 cells of 10 m (isotropic K), along x and at
    30 degrees azimuth, inside a constant-pressure cylinder of radius 80 m, close enough for the WIs to take a
    sizeable share of the drawdown: their steady PIs agree within 5 %."""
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
    """One deviated well in a box of 12 x 12 x 3 hexahedra of 10 m (U) and in its split into 6 tetrahedra per
    hexahedron, the outer ring of hexahedra at constant pressure: the ratio of the steady PIs is reported (an
    uncalibrated comparison), with a sanity bound of 25 %."""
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
