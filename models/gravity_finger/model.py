"""One finger of CO2-rich brine with a deterministic onset: the single-mode problem of Tilton & Riaz (2014) and
Tilton (2018).

A closed layer of brine lies below a top boundary that keeps the brine saturated with CO2, as the gas cap of a CO2
plume does. Dissolved CO2 makes the brine denser, so the diffusive boundary layer that grows below the top is
gravitationally unstable. One horizontal Fourier mode of wavenumber k is triggered, which grows into one finger per
wavelength, in either of two published ways:
- the porosity varies as 1 + eps_poro cos(k x) cos(2 pi z / H) (Tilton 2018, Eq. 4.2 with lambda_z = 1, beta = 0);
- at the time t_p the concentration is perturbed with the mode of their shape and of the magnitude eps_mode
  (Tilton & Riaz 2014, Eqs. 2.4-2.6).
The model holds half a wavelength, from the axis of the finger at x = 0 to the axis of the upwelling between two
fingers, so that its closed sides are planes of symmetry. It starts at t_p from the diffusion profile of that time.

Scales (theirs): length H, the layer thickness; velocity U = K drho g / mu; time phi H / U;
Ra = U H / (phi D), with phi the mean porosity. The layer is Ra L thick, with L = phi D / U.

The fluid is one aqueous phase of two components with constant viscosity. Its mass density rises linearly with the
CO2 mole fraction, and the CO2 has the molar mass that keeps the molar density constant, so that the molar balances
of the engine are the volume balances of the Boussinesq model of the references.
"""
import numpy as np
from scipy.special import erfc
from theory import dominant_mode, magnitude

from darts.models.darts_model import DartsModel
from darts.nonlinear_solvers import NewtonSolver
from darts.nonlinear_solvers.base import Norm
from darts.physics.base.physics import PhysicsBase
from darts.physics.base.property_container import PropertyContainer
from darts.physics.properties.basic import ConstFunc
from darts.physics.properties.density import DensityBrineCO2
from darts.physics.properties.flash import SinglePhase
from darts.reservoirs.struct_reservoir import StructReservoir

G = 9.80665                    # m/s2
PA_PER_BAR = 1e5
DARCY = 0.008526714671916011   # mD bar / cP -> m2/day, the constant of StructDiscretizer
COMPONENTS, PHASES = ['CO2', 'H2O'], ['wat']
X_S = 0.02                     # CO2 mole fraction of the saturated brine
RHO_BRINE, D_RHO = 1000.0, 10.0          # density of the CO2-free brine and its rise at saturation [kg/m3]
MW_WATER = 18.015                        # g/mol
MW = [MW_WATER * (1.0 + D_RHO / (RHO_BRINE * X_S)), MW_WATER]     # the molar density is then RHO_BRINE / MW_WATER
PERM, PORO, VISCOSITY = 100.0, 0.25, 0.5                          # mD, -, cP
ROCK_COMPRESSIBILITY = 1e-6              # 1/bar: the only compressibility, it makes the pressure of the closed box unique
DIFFUSION = 2e-9 * 86400.0               # m2/day
# pressure [bar] and depth [m] of the top of the layer. No fluid property depends on the pressure, so its level is
# free: at the reference pressure of the rock compressibility the pore volume is that of the mesh, and a low level
# keeps the round-off of the pressure differences, which drive the flow, far below the Newton tolerance
P_TOP, DEPTH_TOP = 1.0, 10.0
N_FINE = 20000                           # cells over the layer on which the magnitude of the initial mode is measured

U = DARCY * PERM / VISCOSITY * D_RHO * G / PA_PER_BAR             # buoyancy velocity (a Darcy flux) [m/day]
L = PORO * DIFFUSION / U                 # m: the layer is Ra L thick
TAU = L**2 / DIFFUSION                   # day: the time unit phi H / U is Ra TAU


def crossing(level, profile, coordinate):
    """Coordinate at which a profile falls below `level` for the last time, between two of its points; NaN if it
    starts below the level or ends above it."""
    above = np.flatnonzero(profile >= level)
    if not above.size or above[-1] == profile.size - 1:
        return np.nan
    i = above[-1]
    return coordinate[i] + (profile[i] - level) / (profile[i] - profile[i + 1]) * (coordinate[i + 1] - coordinate[i])


class Model(DartsModel):
    """Half a wavelength of the layer, nx x 1 x nz cells below a row of boundary cells.

    :param ra: Rayleigh number
    :param k: wavenumber of the triggered mode [1/H]; the model is pi / k wide
    :param eps_poro: amplitude of the porosity variation; 0: uniform porosity
    :param eps_mode: magnitude E_k of the concentration mode at t_p; 0: none
    :param t_p: time at which the simulation starts [phi H / U]
    :param nx, nz: cells across the half wavelength and over the layer
    """

    def __init__(self, ra=500.0, k=30.0, eps_poro=1e-2, eps_mode=0.0, t_p=0.01, nx=52, nz=500):
        super().__init__()
        self.ra, self.k, self.eps_poro, self.eps_mode, self.t_p, self.nx, self.nz = ra, k, eps_poro, eps_mode, t_p, nx, nz
        self.time_unit = ra * TAU                          # days in phi H / U
        xf = np.linspace(0.0, np.pi / k, nx + 1)           # cell faces [H]
        self.cos = np.diff(np.sin(k * xf)) / (k * np.diff(xf))                # cell averages of cos(k x)
        self.discr_type = 'tpfa'
        self.timer.node["initialization"].start()          # the DartsModel idiom
        self.set_reservoir()
        self.set_physics()
        self.timer.node["initialization"].stop()

    # ------------------------------------------------------------------ reservoir
    def set_reservoir(self):
        nx, nz = self.nx, self.nz + 1                      # layer 0 holds the boundary cells
        height, width = self.ra * L, np.pi / self.k * self.ra * L
        dz = np.full((nx, 1, nz), height / self.nz)
        perm = np.full((nx, 1, nz), PERM)
        # boundary cells: thin, so that their state sits at the top of the layer; impermeable, so that only
        # diffusion crosses the top; and of a volume that keeps their state fixed
        dz[:, :, 0] *= 1e-6
        perm[:, :, 0] = 0.0
        poro = self.porosity(np.concatenate([[-1e-6 / self.nz], np.linspace(0.0, 1.0, self.nz + 1)]))
        self.phi_hat = poro[:, 0, 1:].T / PORO             # of the cells of the layer, as (nz, nx)
        self.reservoir = StructReservoir(self.timer, nx=nx, ny=1, nz=nz, dx=width / nx, dy=1.0, dz=dz, permx=perm,
                                         permy=perm, permz=perm, poro=poro, start_z=DEPTH_TOP - dz[0, 0, 0])
        self.reservoir.boundary_volumes['xy_minus'] = 1e12

    def porosity(self, zf):
        """Porosity of the layers between the depths zf [H], as (nx, 1, layers): the cell averages of
        PORO (1 + eps_poro cos(k x) cos(2 pi z / H))."""
        cos_z = np.diff(np.sin(2.0 * np.pi * zf)) / (2.0 * np.pi * np.diff(zf))
        return PORO * (1.0 + self.eps_poro * self.cos[:, None, None] * cos_z)

    # closed box: no wells and no boundary conditions (StructReservoir is no-flow by default)
    def set_wells(self):
        pass

    def set_well_controls(self):
        pass

    def set_boundary_conditions(self):
        pass

    # ------------------------------------------------------------------ physics
    def set_physics(self):
        zero = 1e-12           # minimum composition
        pc = PropertyContainer(phases_name=PHASES, components_name=COMPONENTS, Mw=MW, eps_z=zero, temperature=300.0,
                               rock_comp=ROCK_COMPRESSIBILITY)
        pc.flash_ev = SinglePhase(len(COMPONENTS))
        pc.density_ev = {'wat': DensityBrineCO2(COMPONENTS, dens0=RHO_BRINE, co2_mult=D_RHO / X_S)}
        pc.viscosity_ev = {'wat': ConstFunc(VISCOSITY)}
        pc.rel_perm_ev = {'wat': ConstFunc(1.0)}
        pc.diffusion_ev = {'wat': ConstFunc(np.full(len(COMPONENTS), DIFFUSION))}
        # every operator is linear in the composition, so the OBL interpolation is exact for any composition step
        self.physics = PhysicsBase(COMPONENTS, PHASES, self.timer, axes_step=[1.0, 1e-3], axes_origin=[0.0, zero],
                                   epsilon_z=zero, extrapolation_flag=False,
                                   state_spec=PhysicsBase.StateSpecification.P)
        self.physics.add_property_region(pc, 0)

    def set_solver(self):
        # time step: from 1e-3 TAU, doubling, up to a Courant number of about 0.5 at the speed of the finger
        self.ts_control.dt_first = 1e-3 * TAU
        self.ts_control.dt_min = 1e-12
        self.ts_control.dt_mult = 2.0
        self.ts_control.dt_max = 2.5 * self.ra / self.nz * TAU
        super().set_solver()                               # the default linear solver of DartsModel
        # the residual of every cell is measured against the content of that cell: the boundary cells, with their
        # volume, would hide all others in a norm over the whole mesh
        self.nonlinear_solver = NewtonSolver(tolerance=1e-8, max_iterations=20, norm=Norm.LINF)
        self.linear_solver.spec.tolerance = 1e-10

    # ------------------------------------------------------------------ initial state
    def initial_concentration(self):
        """c of the cells of the layer at t_p, as (nz, nx): the cell averages of the diffusion profile erfc(xi) plus
        the mode 2 a xi exp(-xi^2) cos(k x), xi = z sqrt(Ra / (4 t_p)); a gives the mode the magnitude eps_mode.
        Far below the boundary layer the mode exceeds the profile, so c is slightly negative there on the side of
        the upwelling; the engine raises every composition below its floor to the floor."""
        nz = self.nz
        zf = np.linspace(0.0, 1.0, nz + 1)                 # faces of the layers [H]
        s = np.sqrt(4.0 * self.t_p / self.ra)
        ierfc = lambda x: x * erfc(x) - np.exp(-x**2) / np.sqrt(np.pi)        # an antiderivative of erfc
        shape, integral = dominant_mode(self.ra, self.t_p)
        a = self.eps_mode / magnitude(self.k, shape((np.arange(N_FINE) + 0.5) / N_FINE))        # independent of the mesh
        return (s * np.diff(ierfc(zf / s)) * nz)[:, None] + 2.0 * a * (np.diff(integral(zf)) * nz)[:, None] * self.cos

    def set_initial_conditions(self):
        """The layer below the boundary cells, which hold c = 1, at the hydrostatic pressure of the diffusion
        profile: the density between two layers is the average of the two, as in the engine."""
        c = np.vstack([np.ones(self.nx), self.initial_concentration()])
        rho = RHO_BRINE + D_RHO * c.mean(axis=1)           # the mode has no mean
        dz = self.ra * L / self.nz
        step = np.concatenate([[0.0, 0.5 * dz], np.full(self.nz - 1, dz)])    # between the centres of the layers
        p = P_TOP + np.cumsum(0.5 * (rho + np.roll(rho, 1)) * G * step) / PA_PER_BAR
        self.physics.set_initial_conditions_from_array(self.reservoir.mesh, {'pressure': np.repeat(p, self.nx),
                                                                             'CO2': X_S * c.ravel()})

    # ------------------------------------------------------------------ diagnostics
    def concentration(self):
        """c = x_CO2 / x_s of the cells of the layer, as (nz, nx): row 0 is the top layer, column 0 the finger axis."""
        nx, nz, nv = self.nx, self.nz + 1, self.physics.n_vars
        return np.asarray(self.physics.engine.X)[:nx * nz * nv].reshape(nz, nx, nv)[1:, :, 1] / X_S

    def mode(self, c):
        """c(z) of the mode 2 c(z) cos(k x) in the field c: the projection of every layer on cos(k x)."""
        return 0.5 * c @ self.cos / (self.cos @ self.cos)

    def measures(self):
        """Of the present state, in the units of the references:
        flux: J, the mean over x of -(1/Ra) dc/dz at the top of the layer (not weighted with the porosity, as in
        Tilton 2018); dissolved: the CO2 of the layer over what it holds when saturated;
        E_k: the magnitude of the mode k, with the velocities that the mode of c would drive below a closed top
        (theory.py), not those of the engine;
        contrast: c on the axis x = 0 minus c on the axis x = pi / k, at the depth where they differ most; the
        finger runs along the axis with the larger c there, the other is that of the upwelling;
        tip_finger, tip_upwelling: the depths at which c falls below 0.1 on the two axes (the cell columns next to
        them); front: the thickness of the front of the finger, from c = 0.5 to c = 0.1 on its axis;
        half_width: the distance from the axis of the finger at which c is halfway between the two axes, at the
        depth of the contrast. Depths and widths are NaN where the level is not crossed."""
        c = self.concentration()
        zc = np.concatenate([[0.0], (np.arange(self.nz) + 0.5) / self.nz])            # with the top, where c = 1
        xc = (np.arange(self.nx) + 0.5) * np.pi / (self.k * self.nx)
        difference = c[:, 0] - c[:, -1]
        j = int(np.argmax(np.abs(difference)))
        finger, other = (0, -1) if difference[j] >= 0.0 else (-1, 0)
        tip, core, up = (crossing(level, np.concatenate([[1.0], c[:, column]]), zc)
                         for level, column in ((0.1, finger), (0.5, finger), (0.1, other)))
        across = c[j] if finger == 0 else c[j, ::-1]                # from the axis of the finger outwards
        return dict(flux=2.0 * self.nz / self.ra * (1.0 - c[0].mean()), dissolved=(self.phi_hat * c).mean(),
                    E_k=magnitude(self.k, self.mode(c)), tip_finger=tip, tip_upwelling=up, front=tip - core,
                    contrast=difference[j], half_width=crossing(0.5 * (across[0] + across[-1]), across, xc))
