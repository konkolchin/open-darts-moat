"""The two tests of main.py for all six Darcy-flux approximations: PPU or IHU with the phase-present average, the
incipient density or the saturation-weighted average as the gravity face density.

    python approximations.py [--dz 20 10 5] [--years 20] [--out results]

Writes results/approximations.csv and results/seal_entry_approximations.png. IHU acts inside a property region and
keeps PPU on faces between regions, so the seal face and the top face of the neutral layer are PPU faces in every
run. At a front all three give the face the density of the cell where the phase is present, so they share the entry
threshold of the incipient density.
"""
import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np
from darts.engines import redirect_darts_output, sim_params
from main import ENTRY_KG, H_STAR, SG_TOL, thresholds
from model import AbsentPhaseDensityOperators, ColumnPhysics, Model

APPROX = [(scheme, density) for scheme in ('ppu', 'ihu') for density in ('present', 'incipient', 'saturation')]
COLOR = {'present': '#C3312F', 'incipient': '#00A6D6', 'saturation': '#E69F00'}
MARKER = {'present': 'o', 'incipient': 's', 'saturation': '^'}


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


class PresencePhysics(ColumnPhysics):
    """ColumnPhysics with PresenceOperators in every region."""

    def set_operators(self):
        super().set_operators()
        for region in self.regions:
            self.reservoir_operators[region] = PresenceOperators(
                self.property_containers[region], self.thermal, extrapolation_flag=self.extrapolation_flag, dz=self.dz)


def build(scheme, density, out, *args, **kwargs):
    """A fresh, initialised Model(*args, **kwargs) with the given approximation; the operators hold the incipient
    density of an absent phase for all three densities."""
    m = Model(*args, absent_density='incipient', **kwargs)
    if density == 'present':
        m.physics.__class__ = PresencePhysics             # before init, which builds the operators
    m.params.gravity_face_density = (sim_params.grav_density_saturation if density in ('present', 'saturation')
                                     else sim_params.grav_density_mean)
    m.init(discr_type='tpfa', platform='cpu', verbose=False)
    m.physics.engine.flux_scheme = scheme
    m.set_output(output_folder=str(out / 'tmp'), save_initial=False, verbose=False)
    m.output.verbose = False
    return m


def run(scheme, density, years, out, *args, **kwargs):
    """build(), then run for `years`; returns the model, the initial and final cell properties, the Newton
    statistics and the wall time [s]."""
    m = build(scheme, density, out, *args, **kwargs)
    initial = m.cell_properties()
    t0 = time.perf_counter()
    m.run(years * 365.0, save_reservoir_data=False, save_well_data=False, save_well_data_after_run=False,
          verbose=False)
    return m, initial, m.cell_properties(), m.nonlinear_solver.stats, time.perf_counter() - t0


def row(test, dz, H, scheme, density, predicted, m, ini, fin, st, wall):
    """One result row: entry into the seal cells (dissolved or free gas) and the solver cost of the run."""
    gained = float((fin['mass_gas'] - ini['mass_gas'])[m.seal].sum())
    return dict(test=test, dz=dz, H=H, scheme=scheme, density=density, predicted_entry=predicted,
                continuum_entry=test == 'seal_entry' and H > H_STAR, entered=gained > ENTRY_KG,
                gas_gained_kg=gained, free_gas=bool(fin['sg'][m.seal].max() > SG_TOL),
                max_dsg_column=float(np.abs(fin['sg'] - ini['sg'])[~m.seal].max()),
                pc_top=float(fin['pc'][m.n_gas - 1]),
                steps=st.n_timesteps_total, cut=st.n_timesteps_wasted, newton=st.n_newton_total,
                newton_wasted=st.n_newton_wasted, linear=st.n_linear_total, linear_wasted=st.n_linear_wasted,
                wall_s=round(wall, 3))


def sweep(dz, years, out):
    """Seal entry (column heights as in main.py) and neutral buoyancy on cells of height dz, all approximations."""
    rows = []
    thr = thresholds(dz)
    heights = sorted({int(round(h / dz)) for h in np.arange(0.5 * H_STAR, 1.15 * H_STAR + dz, dz)})
    n_top = max(2, int(round(30 / dz)))
    for n_gas in heights:
        for scheme, density in APPROX:
            predicted = n_gas * dz > thr['incipient']
            rows.append(row('seal_entry', dz, n_gas * dz, scheme, density, predicted,
                            *run(scheme, density, years, out, n_gas, n_top, dz=dz)))
    n_gas, n_top = max(2, int(round(40 / dz))), max(4, int(round(100 / dz)))
    for scheme, density in APPROX:
        rows.append(row('neutral', dz, n_gas * dz, scheme, density, False,
                        *run(scheme, density, years, out, n_gas, n_top, dz=dz, rho_gas=1000.0, rho_water=1000.0,
                             p_entry_sand=0.0, p_entry_seal=0.0)))
    return rows


def plot(rows, dzs, years, path):
    """Gas gained by the seal against the column height H, one panel per dz, one line per approximation."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    n = len(dzs)
    fig, axs = plt.subplots(1, n, figsize=(4.4 * n, 5.0), layout='constrained', sharey=True)
    fig.suptitle(f'Seal-entry sweep, six Darcy-flux approximations: each marker is one {years:g}-year run with a gas '
                 f'column of height H under the seal; y = gas the seal gained in that run', fontsize=10)
    seal = [r for r in rows if r['test'] == 'seal_entry']
    hs = [r['H'] for r in seal]
    for k, (ax, dz) in enumerate(zip(np.atleast_1d(axs), dzs, strict=True)):
        thr = thresholds(dz)
        ax.axvspan(H_STAR, max(hs) + 5.0, color='#fdf0d5', lw=0, label='H > H*: entry expected by the physics')
        for scheme, density in APPROX:
            s = [r for r in seal if r['dz'] == dz and r['scheme'] == scheme and r['density'] == density]
            ppu = scheme == 'ppu'
            # PPU: filled marker on a solid line; IHU: a larger open marker on a dashed line, so that a run where
            # both give the same result shows a filled marker inside a ring. 1e-2 kg stands for "nothing entered".
            size = (6.5 if ppu else 11.0) * (0.7 if density == 'saturation' else 1.0)   # nested if equal
            ax.plot([r['H'] for r in s], [max(r['gas_gained_kg'], 1e-2) for r in s], color=COLOR[density],
                    marker=MARKER[density], ms=size, mfc=COLOR[density] if ppu else 'none',
                    mew=1.3, ls='-' if ppu else '--', lw=1.5 if ppu else 1.2, zorder=3 if ppu else 2,
                    label=f'{scheme.upper()}, {density} density')
        ax.axvline(thr['incipient'], color='k', ls=':', lw=1.2,
                   label='all densities: predicted entry above the dotted line')
        ax.axvline(H_STAR, color='k', lw=1.3, label=f'continuum seal capacity H* = {H_STAR:.0f} m')
        ax.text(thr['incipient'], 5e4, f"{thr['incipient']:.0f} m ", fontsize=8, ha='right')
        ax.set_yscale('log')
        ax.set_ylim(7e-3, 2e5)
        ax.set_xlim(min(hs) - 5.0, max(hs) + 5.0)
        ax.set_xlabel('height H of the gas column under the seal [m]')
        ax.set_title(f'Δz = {dz:g} m', loc='left', fontsize=10)
        ax.grid(True, color='#e8e8e8')
        if not k:
            ax.set_ylabel(f'gas gained by the seal in {years:g} y [kg] (1e-2 = none)')
    handles, labels = np.atleast_1d(axs)[0].get_legend_handles_labels()
    order = list(range(1, len(labels))) + [0]                  # PPU, IHU, thresholds, then the H > H* band
    fig.legend([handles[i] for i in order], [labels[i] for i in order], loc='outside lower center', ncol=4,
               fontsize=8, frameon=False)
    fig.savefig(path, dpi=130)
    plt.close(fig)
    print('figure', path)


def main():
    ap = argparse.ArgumentParser(description='main.py tests for PPU/IHU x present/incipient/saturation face density')
    ap.add_argument('--dz', type=float, nargs='+', default=[20.0, 10.0, 5.0], help='cell heights [m]')
    ap.add_argument('--years', type=float, default=20.0, help='simulated time per run [years]')
    ap.add_argument('--out', default='results', help='output folder')
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    redirect_darts_output(str(out / 'darts_approximations.log'))
    rows = [r for dz in args.dz for r in sweep(dz, args.years, out)]
    with open(out / 'approximations.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    ok = all(r['entered'] == r['predicted_entry'] for r in rows)
    print(f"all {len(rows)} runs behave as the discrete analysis predicts: {ok}; results in {out / 'approximations.csv'}")
    for r in rows:
        if r['entered'] != r['predicted_entry']:
            print('  not as predicted:', {k: r[k] for k in ('test', 'dz', 'H', 'scheme', 'density', 'gas_gained_kg')})
    plot(rows, args.dz, args.years, out / 'seal_entry_approximations.png')
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
