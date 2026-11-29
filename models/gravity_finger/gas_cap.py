"""The finger of model.py below a gas cap: two phases, so that the upwinding of the phase fluxes matters.

    python gas_cap.py [--cells 0.25 0.5 1] [--h-c 10] [--out results]

The saturated top of model.py stands for a zone of free CO2. Here that zone is part of the model: a gas zone of the
same rock above the brine layer, with gas and brine in capillary-gravity equilibrium above the gas-water contact,
which lies at the top of the brine layer (z = 0). The brine of the gas zone is saturated with CO2 and stays so while
gas is present; it is mobile in the capillary transition zone, through which the convection below exchanges brine
(Elenius et al. 2014; Martinez & Hesse 2016). The top layer of the gas zone has a large volume: a supply of gas at
constant pressure. The finger is triggered as in model.py.

The capillary length h_c = p_e / ((rho_w - rho_g) g), with p_e the entry pressure, sets the thickness of the
transition zone: in equilibrium the brine saturation is (1 + h / h_c)^(-LABDA) at the height h above the contact.

Run as a script, it compares six approximations of the phase fluxes on the meshes of --cells (cells per length L):
the two upwinding schemes of the engine, phase-potential upwinding (PPU) and implicit hybrid upwinding (IHU), each
with three densities of the gravity term (GasCapModel): the phase-present average, the incipient density and the
saturation-weighted average. It reports the onset time, the CO2 dissolved and the gas
below the contact, and the measures of the finger. Writes results/gas_cap.csv (the runs at their end),
results/gas_cap_series.csv (their measures in time), results/gas_cap_fields.npz (c and the gas saturation at the
end), results/gas_cap_fields.png and results/gas_cap_onset.png (the two schemes with the incipient density).
"""
import argparse
import csv
from pathlib import Path

import numpy as np
from darts.engines import redirect_darts_output, sim_params
from model import (
    COMPONENTS,
    D_RHO,
    DEPTH_TOP,
    DIFFUSION,
    MW,
    P_TOP,
    PA_PER_BAR,
    PERM,
    PORO,
    RHO_BRINE,
    ROCK_COMPRESSIBILITY,
    VISCOSITY,
    X_S,
    G,
    L,
    Model,
)

from darts.physics.base.operator_evaluator import ReservoirOperators
from darts.physics.base.physics import PhysicsBase
from darts.physics.base.property_container import PropertyContainer
from darts.physics.properties.basic import CapillaryPressure, ConstFunc, PhaseRelPerm
from darts.physics.properties.density import DensityBasic, DensityBrineCO2
from darts.physics.properties.flash import ConstantK
from darts.reservoirs.struct_reservoir import StructReservoir

PHASES = ['gas', 'wat']        # phase 0 (gas) is the engine's reference phase: p is the gas pressure, p_w = p - p_c
RHO_GAS, VISCOSITY_GAS = 700.0, 0.05     # kg/m3, cP
Y_WATER = 1e-3                 # water mole fraction of the gas
K_VALUES = [(1.0 - Y_WATER) / X_S, Y_WATER / (1.0 - X_S)]         # y_i / x_i: the brine is saturated at x_CO2 = X_S
RHO_M = [RHO_GAS / ((1.0 - Y_WATER) * MW[0] + Y_WATER * MW[1]), RHO_BRINE / MW[1]]    # molar densities [kmol/m3]
LABDA, COREY = 2.0, 3.0        # Brooks-Corey pore-size index; exponent of the relative permeabilities
SW_FLOOR = 1e-3                # CapillaryPressure evaluates the capillary pressure of no brine saturation below this
Z_STEP = 5e-4                  # OBL step of the composition axis: a node lies at X_S, where the gas appears
T_END = 6.0                    # end of the runs
SCHEMES, DENSITIES = ('ppu', 'ihu'), ('present', 'incipient', 'saturation')


def overall(s_w):
    """Overall CO2 fraction of a cell with the brine saturation s_w, with both phases saturated."""
    gas = (1.0 - s_w) * RHO_M[0] / ((1.0 - s_w) * RHO_M[0] + s_w * RHO_M[1])          # molar fraction of the gas
    return gas * (1.0 - Y_WATER) + (1.0 - gas) * X_S


def saturation(z):
    """Brine saturation of a cell with the overall CO2 fraction z: the inverse of overall(); 1 without gas."""
    gas = np.clip((z - X_S) / (1.0 - Y_WATER - X_S), 0.0, 1.0)
    return (1.0 - gas) / RHO_M[1] / ((1.0 - gas) / RHO_M[1] + gas / RHO_M[0])


class AbsentPhaseDensityOperators(ReservoirOperators):
    """ReservoirOperators whose gravity operator of an absent phase holds the density of the incipient phase: that
    of the phase in a two-phase state at the cell pressure, which is unique for a binary mixture. The base class
    leaves it at 0."""

    def evaluate(self, state, values):
        if self.apply_extrapolation(state, values):
            return 0
        ret = super().evaluate(state, values)
        prop = self.property
        absent = [j for j in range(prop.np_fl) if j not in np.atleast_1d(prop.ph)]
        if absent:
            prop.evaluate(np.array([np.asarray(state)[0], 0.5]))       # an overall composition with both phases
            values.to_numpy()[[self.GRAV_OP + j for j in absent]] = prop.dens[absent]
        return ret


class IncipientDensityPhysics(PhysicsBase):
    """PhysicsBase with AbsentPhaseDensityOperators as its reservoir operators."""

    def set_operators(self):
        super().set_operators()
        for region in self.regions:
            self.reservoir_operators[region] = AbsentPhaseDensityOperators(
                self.property_containers[region], self.thermal, extrapolation_flag=self.extrapolation_flag, dz=self.dz)


class PresenceOperators(AbsentPhaseDensityOperators):
    """AbsentPhaseDensityOperators whose saturation operator holds 1 for a present phase and 0 for an absent one. With
    the engine's saturation-weighted face density (weights s + 1e-10) the gravity term then takes the mean over the
    cells that hold the phase: the phase-present average. In this isothermal model without wells the saturation
    operator enters only these weights."""

    def evaluate(self, state, values):
        ret = super().evaluate(state, values)
        sat = values.to_numpy()[self.SAT_OP:self.SAT_OP + self.property.np_fl]
        sat[:] = sat > 0.0                                # the base fills the saturations of the present phases only
        return ret


class PresencePhysics(PhysicsBase):
    """PhysicsBase with PresenceOperators as its reservoir operators."""

    def set_operators(self):
        super().set_operators()
        for region in self.regions:
            self.reservoir_operators[region] = PresenceOperators(
                self.property_containers[region], self.thermal, extrapolation_flag=self.extrapolation_flag, dz=self.dz)


class GasCapModel(Model):
    """model.Model with a gas zone above the brine layer.

    :param h_c: capillary length [L]
    :param h_gas: thickness of the gas zone [L]
    :param scheme: upwinding of the phase fluxes, 'ppu' or 'ihu'
    :param density: density of a phase in the gravity term of a connection: 'present' (the mean over the cells that
        hold the phase), 'incipient' (the mean of the two cells, with the density of the incipient phase where it is
        absent) or 'saturation' (the mean weighted with the saturations); the operators hold the density of the
        incipient phase where a phase is absent for all three
    """

    def __init__(self, h_c=10.0, h_gas=60.0, scheme='ppu', density='incipient', **kwargs):
        self.h_gas, self.scheme, self.density = h_gas, scheme, density
        if (1.0 + h_gas / h_c) ** -LABDA < SW_FLOOR:
            raise ValueError(f'h_c = {h_c:g} is too small for a gas zone of {h_gas:g} L: the brine saturation of the '
                             'equilibrium at its top is below the floor of the capillary pressure')
        self.p_entry = h_c * L * (RHO_BRINE + D_RHO - RHO_GAS) * G / PA_PER_BAR       # bar
        super().__init__(**kwargs)

    def set_reservoir(self):
        self.n_gas = max(int(round(self.h_gas * self.nz / self.ra)), 1)    # layers of the gas zone
        nx, nz = self.nx, self.n_gas + self.nz
        dz, width = self.ra * L / self.nz, np.pi / self.k * self.ra * L
        poro = self.porosity(np.linspace(-self.n_gas / self.nz, 1.0, nz + 1))
        self.phi_hat = poro[:, 0, self.n_gas:].T / PORO    # of the cells below the contact, as (nz, nx)
        self.reservoir = StructReservoir(self.timer, nx=nx, ny=1, nz=nz, dx=width / nx, dy=1.0, dz=dz, permx=PERM,
                                         permy=PERM, permz=PERM, poro=poro, start_z=DEPTH_TOP - self.n_gas * dz)
        self.reservoir.boundary_volumes['xy_minus'] = 1e12

    def set_physics(self):
        zero = 1e-12
        pc = PropertyContainer(phases_name=PHASES, components_name=COMPONENTS, Mw=MW, eps_z=zero, temperature=300.0,
                               rock_comp=ROCK_COMPRESSIBILITY)
        pc.flash_ev = ConstantK(len(COMPONENTS), K_VALUES, zero)
        pc.density_ev = {'gas': DensityBasic(dens0=RHO_GAS),
                         'wat': DensityBrineCO2(COMPONENTS, dens0=RHO_BRINE, co2_mult=D_RHO / X_S)}
        pc.viscosity_ev = {'gas': ConstFunc(VISCOSITY_GAS), 'wat': ConstFunc(VISCOSITY)}
        pc.rel_perm_ev = {'gas': PhaseRelPerm('gas', n=COREY), 'wat': PhaseRelPerm('wat', n=COREY)}     # s^n
        pc.capillary_pressure_ev = CapillaryPressure(nph=2, p_entry=self.p_entry, labda=LABDA)   # p_e s_w^(-1/labda)
        pc.diffusion_ev = {'gas': ConstFunc(np.zeros(len(COMPONENTS))),
                           'wat': ConstFunc(np.full(len(COMPONENTS), DIFFUSION))}
        self.container = pc
        physics = PresencePhysics if self.density == 'present' else IncipientDensityPhysics
        self.physics = physics(COMPONENTS, PHASES, self.timer, axes_step=[1.0, Z_STEP], axes_origin=[0.0, zero],
                               epsilon_z=zero, extrapolation_flag=False, state_spec=PhysicsBase.StateSpecification.P)
        self.physics.add_property_region(pc, 0)

    def init(self, *args, **kwargs):
        self.params.gravity_face_density = (sim_params.grav_density_saturation if self.density in ('present', 'saturation')
                                            else sim_params.grav_density_mean)
        super().init(*args, **kwargs)
        self.physics.engine.flux_scheme = self.scheme

    def set_initial_conditions(self):
        """Gas zone: capillary-gravity equilibrium above the contact, p_c = p_e + (rho_w - rho_g) g h at the height
        h, with saturated brine. Brine layer: the initial state of model.py. Hydrostatic brine throughout."""
        nx, n_gas = self.nx, self.n_gas
        dz = self.ra * L / self.nz
        h = (n_gas - np.arange(n_gas) - 0.5) * dz
        p_c = self.p_entry + (RHO_BRINE + D_RHO - RHO_GAS) * G * h / PA_PER_BAR
        c = self.initial_concentration()
        rho = np.concatenate([np.full(n_gas, RHO_BRINE + D_RHO), RHO_BRINE + D_RHO * c.mean(axis=1)])
        # brine pressure, from the gas pressure P_TOP of the top layer down; the engine's pressure is that of the
        # gas, p_w + p_c, with p_c = p_e where there is no gas
        p_w = P_TOP - p_c[0] + np.cumsum(0.5 * (rho + np.roll(rho, 1)) * G * dz * (np.arange(rho.size) > 0)) / PA_PER_BAR
        p = p_w + np.concatenate([p_c, np.full(self.nz, self.p_entry)])
        z = np.vstack([np.repeat(overall((self.p_entry / p_c) ** LABDA)[:, None], nx, axis=1), X_S * c])
        self.physics.set_initial_conditions_from_array(self.reservoir.mesh, {'pressure': np.repeat(p, nx),
                                                                             'CO2': z.ravel()})

    def state(self):
        """Engine state as (layers, nx, [p, z_CO2]), gas zone first."""
        nx, nz, nv = self.nx, self.n_gas + self.nz, self.physics.n_vars
        return np.asarray(self.physics.engine.X)[:nx * nz * nv].reshape(nz, nx, nv)

    def concentration(self):
        """c = x_CO2 / x_s of the brine of the cells below the contact, as in model.py: 1 where there is gas."""
        return np.minimum(self.state()[self.n_gas:, :, 1] / X_S, 1.0)

    def gas(self):
        """Gas saturation of the cells below the contact, as (nz, nx)."""
        return 1.0 - saturation(self.state()[self.n_gas:, :, 1])

    def measures(self):
        """Those of model.py for the brine below the contact, with
        dissolved: the CO2 dissolved below the contact over what the layer holds when saturated; it rises with all
        CO2 that dissolves there, also from gas that has moved below the contact;
        gas_below: the gas below the contact, as the height [L] of the column of rock of mean porosity it would fill.
        The flux J is the rate of change of `dissolved`, which is left to the caller: there is no boundary at which
        to measure it. The magnitude E_k does not apply: the top is not closed."""
        s_g = self.gas()
        return dict(super().measures(), flux=np.nan, E_k=np.nan,
                    dissolved=(self.phi_hat * (1.0 - s_g) * self.concentration()).mean(),
                    gas_below=(self.phi_hat * s_g).mean(axis=1).sum() * self.ra / self.nz)


def main():
    from main import COLORS, RA, T_P, K, plot_fields, simulate, style, turning_point

    ap = argparse.ArgumentParser(description='finger below a gas cap: six flux approximations (README.md)')
    ap.add_argument('--cells', type=float, nargs='+', default=[0.25, 0.5, 1.0], help='cells per length L, per mesh')
    ap.add_argument('--h-c', type=float, default=10.0, help='capillary length [L]')
    ap.add_argument('--out', default='results', help='output folder')
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    redirect_darts_output(str(out / 'gas_cap.log'))
    table, series, runs = [], [], []
    print(f'== finger below a gas cap, capillary length {args.h_c:g} L, at t = {T_END:g}')
    for cells in sorted(args.cells):
        nx, nz = int(round(np.pi / K * RA * cells)), int(round(RA * cells))
        for scheme in SCHEMES:
            for density in DENSITIES:
                m = GasCapModel(h_c=args.h_c, scheme=scheme, density=density, ra=RA, k=K, t_p=T_P, nx=nx, nz=nz)
                rows, fields, stats = simulate(m, T_END, out, (T_END,))
                t, dissolved, gas = (np.array([r[key] for r in rows]) for key in ('t', 'dissolved', 'gas_below'))
                flux = np.gradient(dissolved, t)
                t_on, j_on = turning_point(t, flux, first=5)
                last, tag = rows[-1], dict(scheme=scheme, density=density, cells=cells)
                table.append(dict(tag, nx=nx, nz=nz, gas_layers=m.n_gas, t_on=t_on, J_on=j_on,
                                  **{key: last[key] for key in ('dissolved', 'gas_below', 'tip_finger', 'tip_upwelling',
                                                                'front', 'contrast', 'half_width')}, **stats))
                series += [dict(tag, **dict(row, flux=j)) for row, j in zip(rows, flux, strict=True)]
                runs.append(dict(tag, t=t, flux=flux, gas=gas, field=fields[T_END], gas_field=m.gas()))
                print(f"  {scheme} {density:10s} {nx:3d} x {nz:4d} + {m.n_gas:2d} layers: t_on = {t_on:.4f}, dissolved "
                      f"{last['dissolved']:.5f}, gas below the contact {last['gas_below']:.4f} L, tip at "
                      f"{last['tip_finger']:.4f}, front {last['front']:.4f}, contrast {last['contrast']:+.4f}; "
                      f"{stats['steps']} steps ({stats['cut']} cut), {stats['newton']} Newton, {stats['wall_s']:.0f} s")
    for name, content in (('gas_cap.csv', table), ('gas_cap_series.csv', series)):
        with open(out / name, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(content[0]))
            w.writeheader()
            w.writerows(content)
    np.savez(out / 'gas_cap_fields.npz', **{f"{key}_{run['scheme']}_{run['density']}_{run['cells']:g}": run[name]
                                            for run in runs for key, name in (('c', 'field'), ('gas', 'gas_field'))})

    runs = [run for run in runs if run['density'] == 'incipient']         # the figures: the incipient density
    plot_fields([(f'{scheme.upper()}, $t$ = {T_END:g}', {f"cells of {1.0 / run['cells']:g} $L$": run['field']
                                                         for run in runs if run['scheme'] == scheme})
                 for scheme in SCHEMES], out / 'gas_cap_fields.png')
    plt, ink, _ = style()
    fig, (ax_j, ax_g) = plt.subplots(1, 2, figsize=(6.6, 2.9), layout='constrained')
    for run in runs:
        color = COLORS[sorted(args.cells).index(run['cells']) % len(COLORS)]
        line = dict(color=color, ls='-' if run['scheme'] == 'ppu' else (0, (4, 2)),
                    label=f"{run['scheme'].upper()}, cells of {1.0 / run['cells']:g} $L$")
        ax_j.plot(run['t'][2:], run['flux'][2:], **line)
        ax_g.plot(run['t'], run['gas'], **line)
    tb = np.linspace(0.2, T_END, 300)
    diffusion, = ax_j.plot(tb, 1.0 / np.sqrt(np.pi * RA * tb), color=ink, lw=0.8, ls=(0, (1.2, 2.4)), label='diffusion only')
    ax_j.set(xlabel='time $t$', ylabel='rate of dissolution below the contact $J$', ylim=(0.008, 0.040))
    ax_g.set(xlabel='time $t$', ylabel='gas below the contact / $L$')
    ax_j.set_title('(a) Dissolution', loc='left')
    ax_g.set_title('(b) Gas in the brine layer', loc='left')
    ax_j.legend(handles=[diffusion], loc='upper right')
    ax_g.legend(loc='upper left')
    fig.savefig(out / 'gas_cap_onset.png', dpi=200)
    plt.close(fig)
    print('figure', out / 'gas_cap_onset.png')


if __name__ == '__main__':
    main()
