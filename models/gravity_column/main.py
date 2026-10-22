"""Gravity operator of absent phases against analytics: seal entry and neutral buoyancy on a closed column.

    python main.py [--dz 20 10 5] [--years 20] [--out results] [--no-plot]

Test 1, seal entry: a gas column of height H in capillary-gravity equilibrium under a seal enters it, in the
continuum, for H > H* = (p_e,seal - p_e,sand) / ((rho_w - rho_g) g); the discrete schemes enter for
H > H* - dz/2 (incipient density) and H > H* - dz/2 - rho_g dz / (2 (rho_w - rho_g)) (zero density).
Test 2, neutral buoyancy: a gas layer under water with rho_g = rho_w and no capillary pressure; the exact solution
is static. Every run is a fresh `Model` (model.py) with one of the two schemes; what is measured is whether gas
crosses the face it must not cross, and how much.
"""
import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np
from darts.engines import redirect_darts_output
from model import LABDA, PA_PER_BAR, PE_SAND, PE_SEAL, RHO_GAS, RHO_WATER, SWC, G, Model

H_STAR = (PE_SEAL - PE_SAND) * PA_PER_BAR / ((RHO_WATER - RHO_GAS) * G)   # continuum seal capacity [m]
ENTRY_KG = 1.0            # gain of gas-component mass in the receiving cells that counts as entry
SG_TOL = 1e-6             # gas saturation that counts as free gas
SCHEMES = ('zero', 'incipient')                                     # treatments of GRAV_OP of an absent phase
STYLE = {'zero': ('#C3312F', 'o'), 'incipient': ('#00A6D6', 's')}  # colour and marker per scheme in the figure


def thresholds(dz):
    """Entry heights [m] of the two discrete schemes on cells of height dz.

    Both schemes see the capillary pressure of the top gas cell at its centre, dz/2 below the seal face, hence the
    dz/2; the zero scheme also averages the gas density with the 0 of the water cell, which adds rho_g g dz / 2 to
    the upward drive and lowers the threshold by rho_g dz / (2 (rho_w - rho_g)) more.
    """
    return {'incipient': H_STAR - dz / 2.0,
            'zero': H_STAR - dz / 2.0 - RHO_GAS * dz / (2.0 * (RHO_WATER - RHO_GAS))}


def run(model, years, out):
    """Initialise `model`, run it for `years`; returns (initial, final) cell properties, Newton statistics, wall [s]."""
    model.init(discr_type='tpfa', platform='cpu', verbose=False)
    model.set_output(output_folder=str(out / 'tmp'), save_initial=False, verbose=False)   # no reservoir output files
    model.output.verbose = False
    initial = model.cell_properties()
    t0 = time.perf_counter()
    model.run(years * 365.0, save_reservoir_data=False, save_well_data=False, save_well_data_after_run=False,
              verbose=False)
    return initial, model.cell_properties(), model.nonlinear_solver.stats, time.perf_counter() - t0


def seal_entry(dz, years, out):
    """Test 1 on cells of height dz: sweep the gas column height H for both schemes; one result row per run."""
    thr = thresholds(dz)
    print(f'\n== seal entry, dz = {dz:g} m: predicted entry for H > {thr["incipient"]:.1f} m (incipient), '
          f'{thr["zero"]:.1f} m (zero)')
    # column heights from 0.5 H* to 1.15 H* in whole cells: the sweep brackets both discrete thresholds and H*
    heights = sorted({int(round(h / dz)) for h in np.arange(0.5 * H_STAR, 1.15 * H_STAR + dz, dz)})
    n_top = max(2, int(round(30 / dz)))                   # a 30 m seal, at least two cells
    rows = []
    for n_gas in heights:
        H = n_gas * dz
        for scheme in SCHEMES:
            m = Model(n_gas, n_top, dz=dz, absent_density=scheme)
            ini, fin, st, wall = run(m, years, out)
            # entry = the seal gains gas-component mass, dissolved or free: gas entering the undersaturated seal
            # water dissolves first, so free gas alone would miss it; free gas is reported separately
            gained = float((fin['mass_gas'] - ini['mass_gas'])[m.seal].sum())
            entered = gained > ENTRY_KG
            # drift of the gas column itself: below the threshold it must stay at the analytic equilibrium
            d_sg = float(np.abs(fin['sg'] - ini['sg'])[~m.seal].max())
            row = dict(test='seal_entry', dz=dz, H=H, scheme=scheme, predicted_entry=H > thr[scheme],
                       continuum_entry=H > H_STAR, entered=entered, gas_gained_kg=gained,
                       free_gas=bool(fin['sg'][m.seal].max() > SG_TOL), max_dsg_column=d_sg,
                       pc_top=float(fin['pc'][m.n_gas - 1]), steps=int(st.n_timesteps_total),
                       cut=int(st.n_timesteps_wasted), newton=int(st.n_newton_total), wall_s=round(wall, 2))
            rows.append(row)
            flag = 'as predicted' if entered == row['predicted_entry'] else 'NOT as predicted'
            print(f"  H = {H:6.1f} m  {scheme:9s}: entered {str(entered):5s} ({flag}; continuum: "
                  f"{'entry' if row['continuum_entry'] else 'no entry'}), gas gained by the seal {gained:9.2f} kg"
                  f"{' (free gas)' if row['free_gas'] else ''}, max |ds_g| in the column {d_sg:.1e}, "
                  f"{st.n_timesteps_total} steps ({st.n_timesteps_wasted} cut), {st.n_newton_total} Newton, "
                  f"{wall:.1f} s")
    return rows


def neutral_buoyancy(dz, years, out):
    """Test 2 on cells of height dz: a 40 m gas layer under 100 m of water at rho_g = rho_w and p_c = 0.

    The exact solution is static, so any gas-component mass gained by the water cells above the layer is a
    discretisation error: the zero scheme is predicted to lift gas (its face density rho/2 leaves a drive of
    rho g dz / 2 at the top of the layer), the incipient scheme not. One result row per run.
    """
    rows = []
    n_gas, n_top = max(2, int(round(40 / dz))), max(4, int(round(100 / dz)))
    for scheme in SCHEMES:
        m = Model(n_gas, n_top, dz=dz, rho_gas=1000.0, rho_water=1000.0, p_entry_sand=0.0, p_entry_seal=0.0,
                  absent_density=scheme)
        ini, fin, st, wall = run(m, years, out)
        n_invaded = int(np.sum(fin['sg'][m.seal] > SG_TOL))
        gained = float((fin['mass_gas'] - ini['mass_gas'])[m.seal].sum())
        d_sg = float(np.abs(fin['sg'] - ini['sg']).max())
        rows.append(dict(test='neutral', dz=dz, H=n_gas * dz, scheme=scheme, predicted_entry=(scheme == 'zero'),
                         continuum_entry=False, entered=gained > ENTRY_KG, gas_gained_kg=gained,
                         free_gas=n_invaded > 0, max_dsg_column=d_sg, pc_top=0.0, steps=int(st.n_timesteps_total),
                         cut=int(st.n_timesteps_wasted), newton=int(st.n_newton_total), wall_s=round(wall, 2)))
        print(f"  dz = {dz:4g} m  {scheme:9s}: gas in {n_invaded:2d} of {n_top} water cells above the layer after "
              f"{years:g} y, gas gained above the layer {gained:.2f} kg, max |ds_g| {d_sg:.1e}, "
              f"{st.n_timesteps_total} steps, {st.n_newton_total} Newton, {wall:.1f} s")
    return rows


def plot_setup(path):
    """Sketch of the column at H = H*: the initial capillary-pressure and saturation profiles and the seal face."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    grad = (RHO_WATER - RHO_GAS) * G / PA_PER_BAR             # rise of p_c per metre of gas column [bar/m]
    h = np.linspace(0.0, H_STAR, 200)
    pc = PE_SAND + grad * h                                                  # capillary-gravity equilibrium
    sg = 1.0 - (SWC + (1.0 - SWC) * (PE_SAND / pc) ** LABDA)                 # inverse Brooks-Corey
    top = H_STAR + 36.0
    fig, ax = plt.subplots(figsize=(5.4, 5.6), constrained_layout=True)
    for y0, y1, c, y_lab, lab in ((0.0, H_STAR, '#fde0b0', 0.5 * H_STAR, 'gas column of height H\n(drawn for H = H*)'),
                                  (H_STAR, top, '#d9d9d9', H_STAR + 6.0, 'water-filled seal: 0.1 mD, p_e = 2 bar')):
        ax.axhspan(y0, y1, color=c, lw=0)
        ax.text(0.03, y_lab, lab, fontsize=8, va='center', transform=ax.get_yaxis_transform())
    ax.plot(pc, h, color='k', lw=1.6)
    ax.vlines(PE_SEAL, H_STAR, top, color='#C3312F', ls='--', lw=1.2)
    ax.plot([PE_SEAL], [H_STAR], 'o', color='#C3312F', ms=5)
    ax.annotate(f'closed base: p_c = p_e,sand = {PE_SAND:g} bar', (PE_SAND, 0.0), (0.9, 6.0), fontsize=8,
                arrowprops=dict(arrowstyle='->', lw=0.8))
    ax.annotate(f'seal face: gas enters when p_c > p_e,seal = {PE_SEAL:g} bar,\ni.e. for H > H* = {H_STAR:.0f} m',
                (PE_SEAL, H_STAR), (0.6, H_STAR + 24.0), fontsize=8, arrowprops=dict(arrowstyle='->', lw=0.8))
    ax.text(1.05, 0.3 * H_STAR, f'p_c(h) = p_e,sand + (ρ_w − ρ_g) g h\n= {PE_SAND:g} bar + {grad:.4f} bar/m · h:\n'
            f'the buoyancy of the column\nthat the seal has to hold', fontsize=8, va='center')
    ax.text(0.05, 0.84 * H_STAR, f'initial state: hydrostatic water,\ngas column in capillary-gravity\n'
            f'equilibrium, s_w from Brooks-Corey\n(λ = {LABDA:g}, s_wc = {SWC:g})', fontsize=8, va='center')
    ax.set_xlim(0.0, 2.6)
    ax.set_ylim(-5.0, top)
    ax.set_xlabel('capillary pressure p_c = p_g − p_w [bar] (solid line)')
    ax.set_ylabel('height above the base [m]')
    ax.set_title('the column of the seal-entry test and its initial state', loc='left', fontsize=10)
    ax2 = ax.twiny()
    ax2.plot(sg, h, color='#00A6D6', ls=':', lw=1.4)
    ax2.set_xlim(0.0, 1.0)
    ax2.set_xlabel('initial gas saturation (dotted line)', fontsize=9)
    fig.savefig(path, dpi=130)
    plt.close(fig)
    print('figure', path)


def plot(rows, dzs, years, path):
    """Gas gained by the seal in each run against the column height H of that run, one panel per dz."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    n = len(dzs)
    fig, axs = plt.subplots(1, n, figsize=(4.0 * n, 4.6), constrained_layout=True, sharey=True)
    fig.suptitle(f'Seal-entry sweep: each marker is one {years:g}-year run with a gas column of height H under the '
                 f'seal; y = gas the seal gained in that run', fontsize=10)
    hs = [r['H'] for r in rows if r['test'] == 'seal_entry']
    for k, (ax, dz) in enumerate(zip(np.atleast_1d(axs), dzs, strict=True)):
        thr = thresholds(dz)
        ax.axvspan(H_STAR, max(hs) + 5.0, color='#fdf0d5', lw=0, label='H > H*: entry expected by the physics')
        for scheme in SCHEMES:
            color, mk = STYLE[scheme]
            s = [r for r in rows if r['test'] == 'seal_entry' and r['dz'] == dz and r['scheme'] == scheme]
            # logarithmic y axis: the floor of 1e-2 kg stands for "nothing entered"
            ax.plot([r['H'] for r in s], [max(r['gas_gained_kg'], 1e-2) for r in s], mk + '-', color=color,
                    label=f'{scheme} density' + (' (open-DARTS default)' if scheme == 'zero' else ''))
            ax.axvline(thr[scheme], color=color, ls=':', lw=1.2, label=f'{scheme}: predicted entry above '
                       f'{thr[scheme]:.0f} m')
        ax.axvline(H_STAR, color='k', lw=1.3, label=f'continuum seal capacity H* = {H_STAR:.0f} m')
        ax.set_yscale('log')
        ax.set_ylim(7e-3, None)
        ax.set_xlim(min(hs) - 5.0, max(hs) + 5.0)
        ax.set_xlabel('height H of the gas column under the seal [m]')
        ax.set_title(f'Δz = {dz:g} m', loc='left', fontsize=10)
        ax.grid(True, color='#e8e8e8')
        ax.legend(fontsize=7, loc='upper left')
        if not k:
            ax.set_ylabel(f'gas gained by the seal in {years:g} y [kg] (1e-2 = none)')
    fig.savefig(path, dpi=130)
    plt.close(fig)
    print('figure', path)


def main():
    ap = argparse.ArgumentParser(description='gravity operator of absent phases against analytics (README.md)')
    ap.add_argument('--dz', type=float, nargs='+', default=[20.0, 10.0, 5.0], help='cell heights [m]')
    ap.add_argument('--years', type=float, default=20.0, help='simulated time per run [years]')
    ap.add_argument('--out', default='results', help='output folder')
    ap.add_argument('--no-plot', action='store_true', help='skip the figures')
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    redirect_darts_output(str(out / 'darts.log'))      # engine output goes to the log, the terminal gets the summary

    print(f'continuum entry height H* = {H_STAR:.1f} m  (p_e,seal {PE_SEAL} bar, p_e,sand {PE_SAND} bar, '
          f'rho_w - rho_g = {RHO_WATER - RHO_GAS:.0f} kg/m3)')
    rows = []
    for dz in args.dz:                                   # test 1
        rows += seal_entry(dz, args.years, out)
    print('\n== neutral buoyancy (rho_g = rho_w = 1000 kg/m3, p_c = 0): the exact solution is static')
    for dz in args.dz:                                   # test 2
        rows += neutral_buoyancy(dz, args.years, out)

    with open(out / 'results.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    # the verdict: every run entered, or did not, exactly as the discrete analysis of its scheme predicts
    ok = all(r['entered'] == r['predicted_entry'] for r in rows)
    print(f"\nall runs behave as the discrete analysis predicts: {ok}; results in {out / 'results.csv'}")
    # and how often each scheme contradicts the continuum threshold: the incipient scheme only within dz/2 of H*
    for scheme in SCHEMES:
        n = sum(r['entered'] != r['continuum_entry'] for r in rows if r['test'] == 'seal_entry' and r['scheme'] == scheme)
        print(f'seal-entry runs of the {scheme} scheme that contradict the continuum threshold: {n}')
    if not args.no_plot:
        plot_setup(out / 'setup.png')
        plot(rows, args.dz, args.years, out / 'seal_entry.png')
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
