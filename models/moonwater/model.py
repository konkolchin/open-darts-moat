"""Thermal extraction of water from icy lunar regolith: a heater in a borehole sublimates the pore ice, a producer
perforated over the heated interval takes the vapour (Situm et al., https://gitlab.com/open-darts/moonwater).

Physics. Water as vapour, the fluid, and as ice, an immobile explicit solid. Sublimation is an equilibrium reaction
(IceSublimation): a fast relaxation of ice and vapour to equal fugacities of water in both, from the darts-flash EoS
(Ballard's ice EoS and the ideal gas). The vapour flows by Darcy's law with the permeability times the
Beskok-Karniadakis rarefaction factor of the local Knudsen number, which grows from 1 in the continuum regime to ~6e3 at
1 Pa. Heat moves by conduction (grains, ice, vapour) and with the vapour; the grains store sensible heat with their
volumetric heat capacity. The latent heat comes with the absolute enthalpies of ice and vapour: the reaction carries no
heat term.

Unknowns [p, zc*_H2O, h]. Components H2O, in the vapour, and ICE, an open-darts explicit solid (nc_sol = np_sol = 1);
phases steam and ice. open-darts keeps modified compositions zc* with explicit solids: the zc* of a solid is its volume
fraction of the pore volume (ice included), that of a fluid component is the fluid's volume fraction of that pore volume
times the component's molar fraction in the fluid. Water is the only fluid component, so zc*_H2O = 1 - s_ice is a
volume fraction, the vapour's, with s_ice the ice volume fraction of the pore volume. h is the molar enthalpy of the
fluid (per kmol of vapour), which a PH flash of darts-flash over the fluid EoS turns into the temperature; a liquid EoS
in this flash would add liquid water. A PH flash of ice and vapour together would instead put an icy cell just above
the ice enthalpy, by an amount that scales with the pressure, with its ice saturation inverse to that distance: a stiff
state at low pressure. With the ice explicit, the operators are linear in p (ideal gas) and in zc*_H2O, apart from the
rarefaction factor (about 1 / p), and h only sets the temperature, on which the ice fugacity depends exponentially.

Geometry and conditions. Axisymmetric r-z: a column 3 m high around a borehole of radius 0.1 m, the radial cells
growing geometrically from 5 mm at the borehole wall to the outer radius 3.1 m. The upper half of the borehole wall
holds the heater, at a fixed 600 K, and the perforations of the producer, at the initial pressure. The top and the
bottom are closed and adiabatic. The outer radius is the impermeable wall of a closed crucible (config='closed') or
opens to a far field that keeps the initial state (config='open'): vapour leaves there, or enters at the initial
state when the cell pressure is below it. The regolith starts at 5.6 wt% ice (LCROSS) at the initial pressure p0,
1 Pa by default, and at the sublimation temperature of p0, 212 K at 1 Pa.

Numerics. The heater, the producer and the far field are sources in apply_rhs_flux (with their Jacobians), not
open-darts wells: an EPM well block starts with the state of its reservoir cell, i.e. with ice that it would produce.
set_physics sets the OBL box and resolution, set_solver the time stepping and Newton (WaterNewton).
"""

from math import pi, sqrt

import numpy as np
from dartsflash.components import CompData
from dartsflash.dartsflash import DARTSFlash, R
from dartsflash.libflash import EoS, IdealGas, PureSolid
from scipy.optimize import brentq

from darts.engines import value_vector
from darts.linear_solvers import SuperLUSolverSpec
from darts.models.darts_model import DartsModel
from darts.nonlinear_solvers import ChopSpec, NewtonSolver, OBLBoundsSpec
from darts.physics.base.physics import PhysicsBase
from darts.physics.base.property_container import PropertyContainer
from darts.physics.properties.basic import ConstFunc
from darts.physics.properties.eos_properties import EoSDensity, EoSEnthalpy
from darts.physics.properties.kinetics import Kinetics
from darts.reservoirs.mesh.struct_discretizer import StructDiscretizer
from darts.reservoirs.struct_radial_reservoir import StructRadialReservoir

T_MIN, T_MAX = 150.0, 750.0  # temperature range of the flash and of the OBL [K]


def sublimation_temperature(ice, vapour, p):
    """Temperature [K] at which water has the same fugacity in the ice and in the vapour EoS at the pressure p [bar]."""
    return brentq(lambda T: np.log(ice.fugacity(p, T, [1.0])[0] / vapour.fugacity(p, T, [1.0])[0]), T_MIN, T_MAX,
                  xtol=1e-12)


class IdealGasDensity(EoSDensity):
    """Ideal-gas density [kg/m3]; darts-flash 0.14.0 IdealGas.V() returns -1."""

    def evaluate(self, pressure, temperature, x):
        Mw = np.sum(np.array(x) * self.eos.get_comp_data().Mw)
        return Mw * 1e-3 / (R * 1e-5 * temperature / pressure)  # R T / p in m3/mol for p in bar


class IceDensity(EoSDensity):
    """Density of the pure-ice EoS [kg/m3]; open-darts evaluates the density of an explicit solid at (p, T) only."""

    def evaluate(self, pressure, temperature, x=(1.0,)):
        return super().evaluate(pressure, temperature, list(x))


class RarefiedVapour(PropertyContainer):
    """Vapour mobility times the Beskok-Karniadakis factor (Beskok and Karniadakis 1999) of the Knudsen number
    Kn = lambda / r_p, with the mean free path and the rarefaction coefficient of Civan (2010), Eqs. 5 and 12."""

    r_p = 8.4e-6  # equivalent hydraulic pore radius [m]

    def evaluate(self, state):
        super().evaluate(state)
        j = 0  # the vapour
        if self.kr[j] > 0:
            mfp = self.mu[j] * 1e-3 / (self.pressure * 1e5) * sqrt(pi * 8314.462618 * self.temperature / (2 * self.Mw[0]))
            kn = mfp / self.r_p
            alpha = 1.358 / (1 + 0.1780 * kn**-0.4348)
            self.kr[j] *= (1 + alpha * kn) * (1 + 4 * kn / (1 + kn))


class IceSublimation(Kinetics):
    """Sublimation of the ice as an equilibrium reaction: a fast relaxation to the ice-vapour equilibrium of the
    darts-flash EoS. The rate k A (1 - f_v / f_ice) [kmol of ice per m3 of bulk volume per day] is positive when the ice
    sublimates; f_v and f_ice are the fugacities of water in the vapour and in the ice at (p, T), so f_v / f_ice is the
    saturation ratio of the vapour over the ice, 1 at equilibrium, and the rate is linear in p. The departure from
    equilibrium 1 - f_v / f_ice that carries a given rate is that rate over k A, at any pressure. The relative area A is
    s / s0 while the ice sublimates and (s + s_seed) / s0 while vapour deposits, with s the ice volume fraction of the
    pore volume (ice included) above the engine's floor s_min and s0 its initial value: the ice of a cell sublimates
    away, a dry cell takes ice from supersaturated vapour. Without ice above the floor nothing sublimates: the floor,
    where the engine holds the ice volume fraction of a dry cell, is the OBL vertex at s_min, where the interpolated
    rate is that of the vertex, zero."""

    def __init__(self, ice, vapour, k, s0, s_min, s_seed=1e-3):
        super().__init__(stoich=[-1.0, 1.0])  # open-darts sink sign: the vapour gains, the ice loses what sublimates
        self.ice, self.vapour, self.k, self.s0, self.s_min, self.s_seed = ice, vapour, k, s0, s_min, s_seed

    def evaluate(self, pressure, temperature, x, sat):
        """Mass sources of H2O and ICE (sinks positive) and the departure from equilibrium 1 - f_v / f_ice at the
        temperature, the fluid phase compositions x (x[0] the vapour) and the ice saturation sat."""
        omega = (self.vapour.fugacity(pressure, temperature, list(x[0]))[0]
                 / self.ice.fugacity(pressure, temperature, [1.0])[0])
        s = max(sat - self.s_min, 0.0)
        area = (s if omega < 1 else s + self.s_seed) / self.s0
        return np.multiply(self.stoich, self.k * area * (1 - omega)), 1 - omega


class WaterNewton(NewtonSolver):
    """Newton with the L2 residual norm of open-darts but both mass equations, of the vapour and of the ice, divided by
    the water (vapour and ice) of the cells instead of their own component. The vapour holds a small fraction of the
    water, the smaller the lower the pressure, and in the icy cells its equation balances the reaction term, which is
    large and stiff, so the round-off of that term over the vapour alone stays above any tolerance that fits the ice and
    the energy; divided by the water, the two mass equations hold the water to the tolerance."""

    def compute_reservoir_residual(self):
        e, mesh = self.engine, self.model.reservoir.mesh
        nb, nv = mesh.n_res_blocks, self.model.physics.n_vars
        rhs = np.asarray(e.RHS)[: nb * nv].reshape(nb, nv)
        PV = np.asarray(mesh.volume)[:nb] * np.asarray(mesh.poro)[:nb]
        acc = PV[:, None] * np.asarray(e.op_vals_arr).reshape(-1, self.model.physics.n_ops)[:nb, :nv]
        water, energy = np.sum((acc[:, 0] + acc[:, 1]) ** 2), np.sum(acc[:, 2] ** 2)
        return np.sqrt(max(np.sum(rhs[:, 0] ** 2) / water, np.sum(rhs[:, 1] ** 2) / water,
                           np.sum(rhs[:, 2] ** 2) / energy))


class Model(DartsModel):
    """Heater and producer on the upper half of a borehole in icy regolith, 28 days; config 'closed' (crucible wall
    at the outer radius) or 'open' (far field at the initial state behind it), the initial pressure p0 [bar] and the
    rate constant k of IceSublimation [kmol/(m3 day)].

    After a run, produced, lost and heat hold the vapour taken by the producer and lost to the far field [kmol] and the
    heat given by the heater [kJ]; series holds them per time step (time [day], produced, lost, heat)."""

    def __init__(self, config='closed', p0=1e-5, k=1e6):
        super().__init__()
        self.timer.node["initialization"].start()
        self.config, self.p0, self.k = config, p0, k
        self.ice_wt = 0.056  # initial ice mass fraction of the icy regolith (LCROSS)
        self.T_heater = 600.0  # heater temperature [K]
        self.set_reservoir()
        self.set_physics()  # set_solver() runs in init(), once the time-step control has a slot per variable
        self.timer.node["initialization"].stop()

    def init(self, *args, parallel_evaluation=True, n_workers=4, **kwargs):
        """DartsModel.init with the OBL supporting points evaluated by 4 worker processes. Generating them takes most
        of the run time, and the results do not depend on the number of workers."""
        super().init(*args, parallel_evaluation=parallel_evaluation, n_workers=n_workers, **kwargs)

    def set_reservoir(self):
        """r-z grid, rock properties, the cells of the heater and producer (upper half of the borehole wall) and of the
        far field (outer ring, 'open' only)."""
        nr, nz = 40, 12
        self.r_heater, height, dr0 = 0.1, 3.0, 0.005  # borehole radius, column height, cell next to the wall [m]
        self.poro, self.rho_grain = 0.4, 3100.0  # -, kg/m3
        self.rcond = 0.02 * 86.4  # dry-regolith conductivity parameter 0.02 W/(m K) in kJ/(m day K)
        dz = height / nz
        # the cells grow geometrically from dr0 at the borehole wall over 3 m: the crucible wall is at r = 3.1 m
        self.reservoir = StructRadialReservoir(self.timer, nr=nr, nz=nz, dr=dr0, dz=dz, R0=self.r_heater, R1=3.0,
                                               logspace=True, permr=2e3, permz=2e3, poro=self.poro,
                                               hcap=0.92 * self.rho_grain, rcond=self.rcond, depth=dz / 2)
        self.reservoir.well_dict = {}  # no wells: the producer and the far field are sinks in apply_rhs_flux
        self.heater_cells = [k * nr for k in range(nz // 2)]  # upper half of the borehole wall
        # heater at T_heater on the wall: conductance A 2 k / dr0 of the half cell next to it [kJ/(day K)]; with the
        # fine dr0 the wall temperature is close to T_heater whatever k
        self.heater_conductance = 2 * pi * self.r_heater * dz * 2 * self.rcond / dr0
        self.wi = 10 * dz  # producer well index 10 m3 cP/(day bar) per metre of perforation (Situm et al., Eq. 16)
        # far field behind the outer radius: Darcy transmissibility of the outer half cell [m3 cP/(day bar)]
        rv = self.reservoir.r_vertices
        self.far_cells = [k * nr + nr - 1 for k in range(nz)] if self.config == 'open' else []
        self.far_trans = StructDiscretizer.darcy_constant * 2e3 * 2 * pi * rv[-1] * dz / ((rv[-1] - rv[-2]) / 2)
        self.produced = self.lost = self.heat = 0.0  # vapour to the producer and the far field [kmol], heat [kJ]
        self.series = []  # (time [day], produced, lost, heat) after every time step

    def set_physics(self):
        """Vapour (fluid, flashed in PH) and ice (explicit solid) of water with IceSublimation between them; constant
        viscosity and conductivities (kJ/(m day K)); the OBL box and its resolution."""
        components, phases = ['H2O', 'ICE'], ['steam', 'ice']
        comp_data = CompData(components=['H2O'], setprops=True)  # darts-flash holds the fluid components only

        pc = RarefiedVapour(phases_name=phases, components_name=components, Mw=[comp_data.Mw[0]] * 2, nc_sol=1,
                            np_sol=1, eps_z=1e-13, temperature=None)

        steam = IdealGas(comp_data)
        ice = PureSolid(comp_data, PureSolid.SolidType.Ice)
        ice.set_eos_ptrange(T_max=np.inf)  # ice EoS valid above 275 K too
        self.T0 = sublimation_temperature(ice, steam, self.p0)  # equilibrium temperature at p0

        # For PH-formulation, specify two flash objects; for PT-formulation, only one
        state_spec = PhysicsBase.StateSpecification.PH
        if state_spec == PhysicsBase.StateSpecification.PH:
            # PH-formulation (not actually required in 1-comp, 1-phase flash here)
            state_specs, flash_types = ([PhysicsBase.StateSpecification.PT, PhysicsBase.StateSpecification.PH],
                                        [DARTSFlash.FlashType.PTFlash, DARTSFlash.FlashType.PHFlash])
        else:
            # PT-formulation
            state_specs, flash_types = ([PhysicsBase.StateSpecification.PT],
                                        [DARTSFlash.FlashType.PTFlash])

        pc.flash_ev = {}
        for spec, flash_type in zip(state_specs, flash_types):
            from dartsflash.mixtures import Mixture
            pc.flash_ev[spec] = Mixture(comp_data=comp_data)
            pc.flash_ev[spec].add_eos('steam', steam)
            pc.flash_ev[spec].init_flash(flash_type=flash_type, eos_order=['steam'],
                                               pxflash_ftol=1e-13, pxflash_ttol=1e-11, t_min=T_MIN, t_max=T_MAX)

        pc.density_ev = {'steam': IdealGasDensity(eos=steam, root_flag=EoS.RootFlag.MAX), 'ice': IceDensity(eos=ice)}
        pc.enthalpy_ev = {'steam': EoSEnthalpy(eos=steam, root_flag=EoS.RootFlag.MAX), 'ice': EoSEnthalpy(eos=ice)}
        pc.viscosity_ev = {'steam': ConstFunc(0.0185)}  # cP
        pc.conductivity_ev = {'steam': ConstFunc(0.864), 'ice': ConstFunc(180.0)}
        pc.rel_perm_ev = {'steam': ConstFunc(1.0)}
        # ice mass per bulk volume: ice_wt / (1 - ice_wt) times that of the grains, the vapour mass is negligible
        rho_ice = pc.density_ev['ice'].evaluate(self.p0, self.T0)
        self.s_ice0 = self.ice_wt / (1 - self.ice_wt) * (1 - self.poro) * self.rho_grain / (self.poro * rho_ice)
        # compositions: the OBL axis of zc*_H2O runs from eps to the engine's clamp 1 - sim_eps, where it has a vertex;
        # a dry cell, held at s_ice = sim_eps, sits on that vertex
        eps, sim_eps_multiplier = 1e-12, 1.25
        pc.kinetic_rate_ev = {0: IceSublimation(ice, steam, self.k, self.s_ice0, eps * sim_eps_multiplier)}
        pc.output_props = {'temperature': lambda: pc.temperature, 'satI': lambda: pc.sat[1],
                           'disequilibrium': lambda: pc.dX[0]}

        # every operator is linear in p and zc*_H2O but the vapour mobility, whose rarefaction factor goes as 1 / p:
        # steps of p0 / 25 in p (an OBL axis holds at most 2^31 points: p0 above ~6e-9 bar); the ice fugacity grows by
        # ~10 % per K: steps of ~0.12 K in h. The p axis starts at p0 / 100: the producer and the far field hold p0 and
        # an icy cell holds p_sat(T) with T >= T0, so only Newton iterates go below p0.
        if state_spec == PhysicsBase.StateSpecification.PH:
            thermal_min, thermal_max = (pc.enthalpy_ev['steam'].evaluate(self.p0, T, [1.0]) for T in (T_MIN, T_MAX))
        else:
            thermal_min, thermal_max = T_MIN, T_MAX  # the third variable is the temperature itself
        axes_min = [self.p0 / 100, eps, thermal_min]
        axes_max = [0.5, 1 - eps * sim_eps_multiplier, thermal_max]
        n_points = [round(12.5 / self.p0), 1001, 5001]
        axes_step = [(hi - lo) / (n - 1) for lo, hi, n in zip(axes_min, axes_max, n_points, strict=True)]
        self.physics = PhysicsBase(components=components, phases=phases, timer=self.timer, axes_step=axes_step,
                                   axes_origin=axes_min, epsilon_z=eps, sim_eps_multiplier=sim_eps_multiplier,
                                   state_spec=state_spec)
        self.physics.add_property_region(pc)
        # the PT grid of the thermal variable bounds the temperature of the Newton updates (engine correction)
        if state_spec == PhysicsBase.StateSpecification.PH:
            self.physics.thermal_var_axes_origin[-1] = T_MIN
        self.obl_bounds = OBLBoundsSpec(mode='obl_axes', axis_min=axes_min, axis_max=axes_max)

    def set_solver(self):
        """28 days from a 1e-6 day first step. The time step grows only while no ice volume fraction s_ice changes by
        more than 0.01 in a step: Newton converges at the largest steps of the time-step control, whose backward-Euler
        error would show in the water produced. Newton (WaterNewton) has no chop: the state h, the vapour enthalpy,
        passes 0 at the reference temperature of the ideal gas (298.15 K), where the global chop takes any change of h
        for a large relative change and scales the whole update down. SuperLU solves the linear systems."""
        self.ts_control.dt_first = 1e-6
        self.ts_control.dt_mult = 2
        self.ts_control.dt_max = 0.25
        self.ts_control.runtime = 28
        self.ts_control.regrowth_hold_steps = 5  # after a failed step, regrow from the cut size only after 5 steps
        self.ts_control.eta[1] = 0.01  # zc*_H2O = 1 - s_ice
        self.nonlinear_solver = WaterNewton(tolerance=1e-9, max_iterations=20, chop=ChopSpec(mode=None),
                                            obl_bounds=self.obl_bounds)
        self.linear_solver.spec = SuperLUSolverSpec()

    def set_initial_conditions(self):
        """Uniform p0, the ice volume fraction s_ice0 of the ice mass fraction ice_wt and the temperature T0."""
        pc = self.physics.property_containers[0]
        if self.physics.state_spec == PhysicsBase.StateSpecification.PH:
            thermal0 = pc.enthalpy_ev['steam'].evaluate(self.p0, self.T0, [1.0])
            thermal = {'enthalpy': thermal0}
        else:
            thermal0 = self.T0
            thermal = {'temperature': thermal0}
        self.s_vap0 = 1 - self.s_ice0
        self.physics.set_initial_conditions_from_array(self.reservoir.mesh,
                                                       {'pressure': self.p0, 'H2O': self.s_vap0, **thermal})
        self.t_last = 0.0
        # the far field stays at the initial state
        self.far_mobility = self.vapour_mobility([self.p0, self.s_vap0, thermal0])

    def vapour_mobility(self, state):
        """Mobilities of the vapour (phase 0) at the state, one per equation: rho kr/mu of the water, 0 of the ice and
        h rho kr/mu of the energy."""
        ops = self.physics.reservoir_operators[0]
        values = value_vector(np.zeros(self.physics.n_ops))
        ops.evaluate(value_vector(state), values)
        return np.array(values)[ops.FLUX_OP : ops.FLUX_OP + self.physics.n_vars] * values[ops.LAMBDA_OP]

    def cell_state(self):
        """Per reservoir cell at the current time: pressure [bar], molar enthalpy of the water (ice and vapour)
        [kJ/kmol], temperature [K] and the vapour volume fraction of the pore volume (ice included)."""
        ops, nb, nv = self.physics.reservoir_operators[0], self.reservoir.mesh.n_res_blocks, self.physics.n_vars
        X = np.asarray(self.physics.engine.X)[: nb * nv].reshape(nb, nv)
        vals = np.asarray(self.physics.engine.op_vals_arr).reshape(-1, self.physics.n_ops)[:nb]
        n = vals[:, ops.ACC_OP : ops.ACC_OP + 2]  # vapour and ice [kmol per m3 of pore volume]
        h = np.sum(n * vals[:, ops.ENTH_OP : ops.ENTH_OP + 2], axis=1) / np.sum(n, axis=1)
        return dict(p=X[:, 0].copy(), h=h, T=vals[:, ops.TEMP_OP].copy(), sv=X[:, 1].copy())

    def sublimation_line(self, P):
        """Sublimation temperature [K] of the ice and vapour EoS and the ice and vapour enthalpies on it [kJ/kmol] at
        the pressures P [bar]."""
        pc = self.physics.property_containers[0]
        reaction = pc.kinetic_rate_ev[0]
        P = np.atleast_1d(P)
        T = np.array([sublimation_temperature(reaction.ice, reaction.vapour, p) for p in P])
        h_ice = np.array([pc.enthalpy_ev['ice'].evaluate(p, t, [1.0]) for p, t in zip(P, T, strict=True)])
        h_vap = np.array([pc.enthalpy_ev['steam'].evaluate(p, t, [1.0]) for p, t in zip(P, T, strict=True)])
        return T, h_ice, h_vap

    def sinks(self, vals, ders):
        """Vapour leaving through the producer and the far field: (cell, transmissibility, F, dF/dX, p - p0) with F the
        vapour mobilities of vapour_mobility [kmol, kJ per m3 cP]. The rate is trans F (p - p0) with upstream
        weighting: the far field supplies its initial vapour when the cell pressure is below p0; the producer does not
        inject."""
        ops = self.physics.reservoir_operators[0]
        nv, nops = self.physics.n_vars, self.physics.n_ops
        f0, l0 = ops.FLUX_OP, ops.LAMBDA_OP  # the vapour is phase 0
        X = np.asarray(self.physics.engine.X)
        rows = []
        for c in self.heater_cells + self.far_cells:
            dp = X[c * nv] - self.p0
            producer = c in self.heater_cells
            if producer and dp <= 0:
                continue
            if dp >= 0:
                a, lam = vals[c * nops + f0 : c * nops + f0 + nv], vals[c * nops + l0]
                da = ders[(c * nops + f0) * nv : (c * nops + f0 + nv) * nv].reshape(nv, nv)
                dlam = ders[(c * nops + l0) * nv : (c * nops + l0 + 1) * nv]
                F, dF = a * lam, da * lam + np.outer(a, dlam)
            else:
                F, dF = self.far_mobility, np.zeros((nv, nv))
            rows.append((c, self.wi if producer else self.far_trans, F, dF, dp))
        return rows

    def apply_rhs_flux(self, dt, t):
        """Heater, producer and far field in the residual (RHS) and the diagonal Jacobian blocks of their cells, at the
        Newton iterate: heat dt cond (T_heater - T) into the energy equation, and dt trans F (p - p0) out of all."""
        e = self.physics.engine
        ops = self.physics.reservoir_operators[0]
        nv, nops = self.physics.n_vars, self.physics.n_ops
        vals, ders = np.asarray(e.op_vals_arr), np.asarray(e.op_ders_arr)
        rhs, jac, diags = np.asarray(e.RHS), np.asarray(e.jac_vals), np.asarray(e.jac_diags)
        for c in self.heater_cells:
            k = c * nops + ops.TEMP_OP
            rhs[c * nv + nv - 1] -= dt * self.heater_conductance * (self.T_heater - vals[k])
            b = diags[c] * nv * nv + (nv - 1) * nv  # energy row of the diagonal block
            jac[b : b + nv] += dt * self.heater_conductance * ders[k * nv : (k + 1) * nv]
        for c, trans, F, dF, dp in self.sinks(vals, ders):
            rhs[c * nv : (c + 1) * nv] += dt * trans * F * dp
            block = jac[diags[c] * nv * nv : (diags[c] + 1) * nv * nv].reshape(nv, nv)
            block += dt * trans * dF * dp
            block[:, 0] += dt * trans * F

    def after_converged_timestep(self):
        """Add the vapour produced and lost and the heat of the step, at its new state as in the residual (backward
        Euler): the inventories then balance them to the Newton tolerance."""
        super().after_converged_timestep()
        e = self.physics.engine
        dt, self.t_last = e.t - self.t_last, e.t
        vals = np.asarray(e.op_vals_arr)
        for c, trans, F, _, dp in self.sinks(vals, np.asarray(e.op_ders_arr)):
            if c in self.heater_cells:
                self.produced += dt * trans * F[0] * dp
            else:
                self.lost += dt * trans * F[0] * dp
        T = vals[np.array(self.heater_cells) * self.physics.n_ops + self.physics.reservoir_operators[0].TEMP_OP]
        self.heat += dt * self.heater_conductance * np.sum(self.T_heater - T)
        self.series.append((e.t, self.produced, self.lost, self.heat))
