"""Closed two-region column, a gas column under a seal: the gravity operator of an absent phase against analytics.

Cell 0 is the bottom cell. The lower region (sand) holds a gas column of height H in capillary-gravity equilibrium
on the closed base; the upper region (seal: lower permeability and porosity, higher entry pressure) is filled with
water. The fluid is a binary two-phase constant-K mixture with constant densities and viscosities, Brooks-Corey
relative permeabilities and capillary pressure, so the height at which the column enters the seal is known in
closed form (README.md).

``absent_density`` selects the gravity operator of a phase that is absent from a cell: ``'zero'`` (the open-DARTS
default: the operator holds 0) or ``'incipient'`` (the density of the phase that would form in that cell,
``AbsentPhaseDensityOperators``).
"""
import numpy as np
from darts.engines import value_vector

from darts.models.darts_model import DartsModel
from darts.nonlinear_solvers import NewtonSolver
from darts.physics.base.operator_evaluator import ReservoirOperators
from darts.physics.base.physics import PhysicsBase
from darts.physics.base.property_container import PropertyContainer
from darts.physics.properties.basic import CapillaryPressure, ConstFunc, PhaseRelPerm
from darts.physics.properties.density import DensityBasic
from darts.physics.properties.flash import ConstantK
from darts.reservoirs.struct_reservoir import StructReservoir

G = 9.80665                    # m/s2
PA_PER_BAR = 1e5
COMPONENTS = ['gas', 'water']
PHASES = ['gas', 'water']      # phase 0 (gas) is the engine's reference phase: p is the gas pressure, p_w = p - p_c
MW = [44.01, 18.015]           # g/mol
K_VALUES = [1000.0, 1e-3]      # K_i = y_i / x_i: 0.1 % gas in the water phase, 0.1 % water in the gas phase
RHO_GAS, RHO_WATER = 850.0, 1010.0   # phase mass densities [kg/m3], about CO2 and brine at SPE11 conditions
PE_SAND, PE_SEAL = 0.1, 2.0    # Brooks-Corey entry pressures [bar] of the sand and of the seal
SWC, SGR, LABDA = 0.1, 0.05, 2.0     # Brooks-Corey residual saturations and pore-size index
P_BASE = 300.0                 # water pressure at the base of the column [bar]
Z_STEP = 5e-4                  # OBL step of the composition axis (the capillary operator is steep in z)
SG_NEUTRAL = 0.6               # gas saturation of the layer in the neutral-buoyancy case


class AbsentPhaseDensityOperators(ReservoirOperators):
    """ReservoirOperators whose gravity operator of an absent phase holds the density of the incipient phase.

    The base class fills ``GRAV_OP + j`` (the mass density of phase j, which the engine averages between the two
    cells of a connection) only for the phases the flash returns, so an absent phase keeps the 0 the operator
    vector is reset to. Here that 0 is replaced by the density the phase would have if it formed in the cell: the
    flash at the cell pressure and an overall composition inside the two-phase window. For a binary mixture at
    fixed p (and T) the phase compositions, and so the densities, do not depend on the overall composition, so the
    value is unique. States are isothermal, [p, z_gas].
    """

    incipient_z = 0.5          # any overall gas fraction strictly inside the two-phase window gives both phases

    def evaluate(self, state, values):
        if self.apply_extrapolation(state, values):      # state outside the composition box (never for a binary)
            return 0
        ret = super().evaluate(state, values)            # every operator, GRAV_OP of the present phases included
        prop = self.property
        absent = [j for j in range(prop.np_fl) if j not in np.atleast_1d(prop.ph)]
        if absent:
            prop.evaluate(np.array([np.asarray(state)[0], self.incipient_z]))   # two-phase flash at the cell p
            values.to_numpy()[[self.GRAV_OP + j for j in absent]] = prop.dens[absent]
        return ret


class ColumnPhysics(PhysicsBase):
    """PhysicsBase whose reservoir operators are replaced by ``AbsentPhaseDensityOperators`` on request."""

    def __init__(self, *args, absent_density='zero', **kwargs):
        self.absent_density = absent_density
        super().__init__(*args, **kwargs)

    def set_operators(self):
        super().set_operators()                          # one ReservoirOperators per region, wells, rates
        if self.absent_density == 'incipient':
            for region in self.regions:
                self.reservoir_operators[region] = AbsentPhaseDensityOperators(
                    self.property_containers[region], self.thermal, extrapolation_flag=self.extrapolation_flag,
                    dz=self.dz)


class Model(DartsModel):
    """Closed column of 1 x 1 x (n_gas + n_top) cells, cell 0 at the bottom, no wells.

    :param n_gas: cells of the gas column (sand: 1000 mD, porosity 0.25), standing on the closed base
    :param n_top: cells of the water-filled region above it (seal: 0.1 mD, porosity 0.1)
    :param dz: cell height [m]
    :param rho_gas, rho_water: constant phase mass densities [kg/m3]
    :param p_entry_sand, p_entry_seal: Brooks-Corey entry pressures [bar] of the two regions
    :param absent_density: 'zero' or 'incipient'
    """

    def __init__(self, n_gas, n_top, dz=10.0, rho_gas=RHO_GAS, rho_water=RHO_WATER, p_entry_sand=PE_SAND,
                 p_entry_seal=PE_SEAL, absent_density='zero'):
        super().__init__()
        self.n_gas, self.n_top, self.dz = n_gas, n_top, dz
        self.rho = {'gas': rho_gas, 'water': rho_water}
        self.p_entry = {'sand': p_entry_sand, 'seal': p_entry_seal}
        self.absent_density = absent_density
        self.discr_type = 'tpfa'
        self.timer.node["initialization"].start()        # the DartsModel idiom
        self.set_reservoir()
        self.set_physics()
        self.timer.node["initialization"].stop()

    # ------------------------------------------------------------------ reservoir
    def set_reservoir(self):
        n = self.n_gas + self.n_top
        self.seal = np.arange(n) >= self.n_gas                        # region of every cell, bottom cell first
        perm = np.where(self.seal, 0.1, 1000.0)                       # [mD]: the seal is tight but permeable
        poro = np.where(self.seal, 0.1, 0.25)
        self.depth = 1000.0 + (n - 1 - np.arange(n) + 0.5) * self.dz    # cell-centre depth [m]
        # 10 x 10 m footprint; only the depth difference of the cell centres enters the gravity term
        self.reservoir = StructReservoir(self.timer, nx=1, ny=1, nz=n, dx=10.0, dy=10.0, dz=self.dz, permx=perm,
                                         permy=perm, permz=perm, poro=poro, depth=self.depth,
                                         op_num=self.seal.astype(int))
        self.depth_base = self.depth[0] + 0.5 * self.dz               # the closed base, where p_c = p_entry,sand

    # closed column: no wells and no boundary conditions (StructReservoir is no-flow by default)
    def set_wells(self):
        pass

    def set_well_controls(self):
        pass

    def set_boundary_conditions(self):
        pass

    # ------------------------------------------------------------------ physics
    def set_physics(self):
        zero = 1e-9            # minimum composition: origin of the OBL composition axis and eps_z of the flash
        self.containers = {}
        for region, facies in ((0, 'sand'), (1, 'seal')):
            # isothermal container (300 K); the regions differ in the capillary entry pressure only
            pc = PropertyContainer(phases_name=PHASES, components_name=COMPONENTS, Mw=MW, eps_z=zero, temperature=300.0)
            pc.flash_ev = ConstantK(len(COMPONENTS), K_VALUES, zero)           # nearly immiscible binary flash
            pc.density_ev = {'gas': DensityBasic(dens0=self.rho['gas'], compr=0.0),       # constant densities
                             'water': DensityBasic(dens0=self.rho['water'], compr=0.0)}
            pc.viscosity_ev = {'gas': ConstFunc(0.05), 'water': ConstFunc(0.5)}          # [cP], constant
            pc.rel_perm_ev = {'gas': PhaseRelPerm('gas', swc=SWC, sgr=SGR, n=2.0),       # Corey exponent 2
                              'water': PhaseRelPerm('water', swc=SWC, sgr=SGR, n=2.0)}
            # p_c = p_entry S_e^(-1/labda) for the water phase, 0 for the reference phase (gas)
            pc.capillary_pressure_ev = CapillaryPressure(nph=2, p_entry=self.p_entry[facies], swc=SWC, labda=LABDA)
            self.containers[region] = pc
        # OBL grid: pressure step 1 bar from 1 bar, composition step Z_STEP from `zero`; isothermal unknowns
        # [p, z_gas] per cell; no extrapolation outside the box
        self.physics = ColumnPhysics(COMPONENTS, PHASES, self.timer, axes_step=[1.0, Z_STEP], axes_origin=[1.0, zero],
                                     epsilon_z=zero, extrapolation_flag=False,
                                     state_spec=PhysicsBase.StateSpecification.P, absent_density=self.absent_density)
        for region, pc in self.containers.items():
            self.physics.add_property_region(pc, region)

    def set_solver(self):
        # time stepping: start at 1e-3 d, double after every accepted step, cap at 1 year
        self.ts_control.dt_first = 1e-3
        self.ts_control.dt_min = 1e-10
        self.ts_control.dt_mult = 2.0
        self.ts_control.dt_max = 365.0
        super().set_solver()                             # the default linear solver of DartsModel
        # tight tolerances, so that the tests measure the discretisation and not the solvers
        self.nonlinear_solver = NewtonSolver(tolerance=1e-6, max_iterations=20)
        self.linear_solver.spec.tolerance = 1e-8

    # ------------------------------------------------------------------ analytics
    @property
    def two_phase_window(self):
        """Overall gas mole fractions of saturated water (x) and of the gas phase (y) for the constant-K flash.

        Binary Rachford-Rice: x = (1 - K_w) / (K_g - K_w) is the gas fraction of the water phase, y = K_g x that of
        the gas phase; a cell is two-phase for x < z_gas < y and single-phase water for z_gas <= x.
        """
        kg, kw = K_VALUES
        x = (1.0 - kw) / (kg - kw)
        return x, kg * x

    @property
    def molar_density(self):
        """Molar densities [kmol/m3] of the two equilibrium phases, each with the molar mass of its own composition,
        as the property container computes them (dens_m = dens / sum_i Mw_i x_i)."""
        x, y = self.two_phase_window
        return {'gas': self.rho['gas'] / (y * MW[0] + (1.0 - y) * MW[1]),
                'water': self.rho['water'] / (x * MW[0] + (1.0 - x) * MW[1])}

    def z_from_sg(self, sg):
        """Overall gas mole fraction of a cell with gas saturation sg (the inverse of the flash and saturations)."""
        rm = self.molar_density
        nu = sg * rm['gas'] / (sg * rm['gas'] + (1.0 - sg) * rm['water'])     # mole fraction of the gas phase
        x, y = self.two_phase_window
        return nu * y + (1.0 - nu) * x                                         # lever rule

    def pc_equilibrium(self, height):
        """Capillary pressure [bar] at `height` above the base in capillary-gravity equilibrium: both phases are
        hydrostatic, so p_c = p_g - p_w grows by (rho_w - rho_g) g per metre from p_entry,sand at the base."""
        return self.p_entry['sand'] + (self.rho['water'] - self.rho['gas']) * G * height / PA_PER_BAR

    def sw_from_pc(self, pc):
        """Brooks-Corey inverse: water saturation of the sand at capillary pressure pc [bar]."""
        se = min((self.p_entry['sand'] / pc) ** LABDA, 1.0)     # effective saturation; 1 (all water) below p_entry
        return SWC + (1.0 - SWC) * se

    def set_initial_conditions(self):
        """Hydrostatic water pressure throughout, the gas column in capillary-gravity equilibrium, the seal water-filled."""
        p_w = P_BASE + self.rho['water'] * G * (self.depth - self.depth_base) / PA_PER_BAR
        # single-phase water: p_c(s_w = 1) = p_entry, so the engine's gas pressure p = p_w + p_entry of the region
        # and its water pressure p - PC_OP is the hydrostatic p_w
        p = p_w + np.where(self.seal, self.p_entry['seal'], self.p_entry['sand'])
        z = np.full(p.size, 1e-6)                          # water cells: a trace of gas, far below saturation
        neutral = self.rho['gas'] == self.rho['water'] or self.p_entry['sand'] == 0.0   # no equilibrium profile
        for i in range(self.n_gas):
            pc = self.p_entry['sand'] if neutral else self.pc_equilibrium(self.depth_base - self.depth[i])
            sg = SG_NEUTRAL if neutral else 1.0 - self.sw_from_pc(pc)
            z[i], p[i] = self.z_from_sg(sg), p_w[i] + pc    # the engine's pressure is the gas pressure
        self.physics.set_initial_conditions_from_array(self.reservoir.mesh, {'pressure': p, 'gas': z})

    # ------------------------------------------------------------------ diagnostics
    def cell_properties(self):
        """Per-cell gas saturation, capillary pressure, pressure and gas-component mass [kg] from the engine state."""
        n, nv = self.seal.size, self.physics.n_vars
        X = np.asarray(self.physics.engine.X)[:n * nv].reshape(n, nv)         # [p, z_gas] per cell
        vol = np.asarray(self.reservoir.mesh.volume)[:n]
        poro = np.asarray(self.reservoir.mesh.poro)[:n]
        sg, pc, mass_gas = np.zeros(n), np.zeros(n), np.zeros(n)
        for i in range(n):
            c = self.containers[int(self.seal[i])]        # the property container of the cell's region
            c.evaluate(value_vector(X[i]))                # flash, saturations, densities and p_c at the cell state
            sg[i], pc[i] = c.sat[0], c.pc[1]
            # gas-component mass = sum over the present phases of pore volume x s_j x rho_m,j x x_gas,j x Mw_gas
            for j in np.atleast_1d(c.ph):
                mass_gas[i] += poro[i] * vol[i] * c.sat[j] * c.dens_m[j] * c.x[j][0] * MW[0]
        return {'sg': sg, 'pc': pc, 'p': X[:, 0], 'z': X[:, 1], 'mass_gas': mass_gas}
