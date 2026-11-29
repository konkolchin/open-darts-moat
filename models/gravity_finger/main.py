"""The single finger against the published onset times, linear theory and itself on finer meshes.

    python main.py [--cells 0.25 0.5 1] [--out results] [--no-plot]

Reference case: Ra = 500, wavenumber k = 30, started at t_p = 0.01 (model.py), with the two published triggers:
- a concentration mode of magnitude eps at t_p (Tilton & Riaz 2014): their direct numerical simulations give the
  onset time t_on = 2.629 for eps = 1e-3 and 5.487 for eps = 1e-5, linear theory the critical time t_c = 0.219;
- a porosity variation of amplitude eps (Tilton 2018): t_on = 3.446 for eps = 1e-2.
Measures, in their units (time phi H / U):
- J(t), the flux of CO2 through the top of the layer; t_on is the time at which it stops falling (dJ/dt = 0);
- E_k(t), the magnitude of the mode k; t_c is the time at which it stops decaying (dE_k/dt = 0);
- of the finger: its length, the thickness of its front and its width (Model.measures).
The runs: every case on the finest mesh of --cells (cells per length L in both directions), with the linear
evolution of the mode; the first case of either trigger on every mesh, with the onset time extrapolated to zero cell
size; and three checks of determinism on the coarsest mesh: a repeated run, a looser Newton tolerance and a run
without trigger. Writes results/series_*.csv, results/results.csv, results/finger.png, results/onset.png and
results/convergence.png.
"""
import argparse
import contextlib
import csv
import io
import sys
import time
from pathlib import Path

import numpy as np
import theory
from darts.engines import redirect_darts_output
from model import Model
from scipy.interpolate import CubicSpline

RA, K, T_P = 500.0, 30.0, 0.01
T_C = 0.219           # Tilton & Riaz (2014), Sec. 4.1
# trigger and its magnitude, the published onset time (Tilton & Riaz 2014, Sec. 5.1; Tilton 2018, Sec. 4.1), the
# end of the run and the times of the fields of finger.png
CASES = [dict(trigger='mode', eps=1e-3, t_on=2.629, t_end=6.4, shots=(2.6, 3.4, 4.6, 6.4)),
         dict(trigger='porosity', eps=1e-2, t_on=3.446, t_end=7.2, shots=(3.4, 4.2, 5.4, 7.2)),
         dict(trigger='mode', eps=1e-5, t_on=5.487, t_end=9.0, shots=())]
REPORT = 0.02         # interval of the measures
COLORS = ['#2a78d6', '#eb6834', '#1baf7a']


def simulate(m, t_end, out, snapshots=(), tolerance=None):
    """Run `m` to t_end; returns the series of its measures at t_p and at the multiples of REPORT, the fields c at
    the times `snapshots` and the solver statistics. `tolerance` replaces the Newton tolerance of the model."""
    with contextlib.redirect_stdout(io.StringIO()):       # DartsModel prints its settings at every init and run
        m.init(discr_type='tpfa', platform='cpu', verbose=False)
        m.set_output(output_folder=str(out / 'tmp'), save_initial=False, verbose=False)
    m.output.verbose = False
    if tolerance:
        m.nonlinear_solver.spec.tolerance = tolerance
    on_report = lambda t: abs(t / REPORT - round(t / REPORT)) < 1e-9
    assert on_report(t_end) and all(map(on_report, snapshots)), f'the end of the run and the snapshots are multiples of {REPORT}'
    # the report interval is a whole number of largest steps: lengthen these by a hair, so that the last step of
    # an interval is cut to its end (a full step that ends within round-off of it leaves DartsModel.run a zero step)
    m.ts_control.dt_max *= 1.0 + 1e-9
    times = np.concatenate([[m.t_p], REPORT * np.arange(int(m.t_p / REPORT + 1e-9) + 1, int(round(t_end / REPORT)) + 1)])
    keep = {int(round(t / REPORT)): t for t in snapshots}
    rows, fields, t0 = [], {}, time.perf_counter()
    for i, t in enumerate(times):
        if i:
            with contextlib.redirect_stdout(io.StringIO()):
                m.run((t - times[i - 1]) * m.time_unit, save_reservoir_data=False, save_well_data=False,
                      save_well_data_after_run=False, verbose=False)
        rows.append(dict(t=t, **m.measures()))
        if i in keep:
            fields[keep[i]] = m.concentration()
    st = m.nonlinear_solver.stats
    stats = dict(steps=st.n_timesteps_total, cut=st.n_timesteps_wasted, newton=st.n_newton_total,
                 wall_s=round(time.perf_counter() - t0, 1))
    return rows, fields, stats


def turning_point(t, y, first=1):
    """Time and value of the lowest local minimum of y(t) after index `first`: that of the cubic spline through the
    samples, between the neighbours of the lowest sample."""
    inner = np.flatnonzero((y[first + 1:-1] < y[first:-2]) & (y[first + 1:-1] <= y[first + 2:])) + first + 1
    if not inner.size:
        return np.nan, np.nan
    i = inner[np.argmin(y[inner])]
    spline = CubicSpline(t, y)
    at = min((r for r in spline.derivative().roots(extrapolate=False) if t[i - 1] <= r <= t[i + 1]), key=spline, default=t[i])
    return float(at), float(spline(at))


def case(spec, cells, out, tolerance=None):
    """One run of the case `spec` on a mesh of `cells` cells per L in both directions."""
    nx, nz = int(round(np.pi / K * RA * cells)), int(round(RA * cells))
    mode = spec['trigger'] == 'mode'
    m = Model(ra=RA, k=K, t_p=T_P, nx=nx, nz=nz, eps_mode=spec['eps'] * mode, eps_poro=spec['eps'] * (not mode))
    mode0 = m.mode(m.initial_concentration())             # the mode k of the initial state
    rows, fields, stats = simulate(m, spec['t_end'], out, (*spec['shots'], spec['t_end']), tolerance)
    t, e, flux, dissolved = (np.array([r[key] for r in rows]) for key in ('t', 'E_k', 'flux', 'dissolved'))
    t_on, j_on = turning_point(t, flux, first=5)
    t_inventory = turning_point(t, np.gradient(dissolved, t), first=5)[0]     # the onset as gas_cap.py measures it
    t_c = turning_point(t, e, first=0)[0] if mode and spec['eps'] else np.nan       # otherwise the mode does not decay
    return dict(spec, cells=cells, nx=nx, nz=nz, rows=rows, fields=fields, t=t, E_k=e, flux=flux, t_c=t_c, t_found=t_on,
                J_on=j_on, t_inventory=t_inventory, mode0=mode0, **stats)


def restrict(c, nz, nx):
    """Block averages of the field c on a mesh of nz x nx cells (the meshes are nested in z, not always in x)."""
    c = c.reshape(nz, c.shape[0] // nz, c.shape[1]).mean(axis=1)
    edges = np.linspace(0.0, c.shape[1], nx + 1)
    cum = np.concatenate([np.zeros((nz, 1)), np.cumsum(c, axis=1)], axis=1)
    at = lambda e: cum[:, np.minimum(e.astype(int), c.shape[1] - 1)] + (e - np.minimum(e.astype(int), c.shape[1] - 1)) \
        * c[:, np.minimum(e.astype(int), c.shape[1] - 1)]
    return (at(edges[1:]) - at(edges[:-1])) / np.diff(edges)


def label(spec):
    name = 'concentration mode' if spec['trigger'] == 'mode' else 'porosity variation'
    return f"{name}, $\\epsilon$ = $10^{{{np.log10(spec['eps']):g}}}$"


def style():
    import matplotlib
    matplotlib.use('Agg')
    ink, ink2 = '#0b0b0b', '#52514e'
    matplotlib.rcParams.update({
        'font.family': 'serif', 'font.serif': ['STIXGeneral'], 'mathtext.fontset': 'stix', 'font.size': 8,
        'axes.labelsize': 8.5, 'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5, 'axes.linewidth': 0.6,
        'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'xtick.major.size': 2.5, 'ytick.major.size': 2.5,
        'axes.edgecolor': ink2, 'xtick.color': ink2, 'ytick.color': ink2, 'axes.labelcolor': ink, 'text.color': ink,
        'legend.fontsize': 7, 'legend.frameon': False, 'lines.linewidth': 1.2, 'axes.titlesize': 8.5})
    import matplotlib.pyplot as plt
    return plt, ink, ink2


def plot_fields(groups, path, depth=0.8):
    """The concentration fields of `groups`, a list of (title, {panel title: field}), the half wavelength mirrored
    about the axis of the finger."""
    plt, _, _ = style()
    half = np.pi / K
    panels = [(title if not i else None, name, c) for title, fields in groups for i, (name, c) in enumerate(fields.items())]
    fig, axs = plt.subplots(1, len(panels), figsize=(1.02 * len(panels) + 1.0, 4.4), layout='constrained', sharey=True)
    for ax, (title, name, c) in zip(axs, panels, strict=True):
        im = ax.imshow(np.hstack([c[:, ::-1], c]), extent=(-half, half, 1.0, 0.0), aspect='equal', cmap='coolwarm',
                       vmin=0.0, vmax=1.0, interpolation='nearest')
        ax.set_ylim(depth, 0.0)
        ax.set_xticks([-0.1, 0.0, 0.1], ['$-0.1$', '0', '0.1'])
        ax.set_xlabel('$x$ / $H$')
        ax.set_title(name, loc='left')
        if title:              # heads its group of panels
            ax.annotate(title, (0.0, 1.0), xycoords='axes fraction', xytext=(0.0, 20.0), textcoords='offset points',
                        fontsize=8.5, fontweight='bold').set_in_layout(False)
    axs[0].set_ylabel('depth $z$ / $H$')
    fig.colorbar(im, ax=axs, shrink=0.8, pad=0.02, label='CO$_2$ concentration $c$')
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print('figure', path)


def plot_onset(runs, linear, path):
    """E_k and the flux J against time for every case, with linear theory and the published times."""
    plt, ink, ink2 = style()
    fig, (ax_e, ax_j) = plt.subplots(1, 2, figsize=(6.6, 2.9), layout='constrained')
    for run, color in zip(runs, COLORS, strict=False):
        ax_e.semilogy(run['t'][1:], run['E_k'][1:], color=color, label=label(run))
        ax_j.plot(run['t'], run['flux'], color=color, label=label(run))
        for ax in (ax_e, ax_j):
            ax.axvline(run['t_on'], color=color, lw=0.7, ls=(0, (1.2, 2.4)))
    ax_e.semilogy(linear[0], linear[1], color=ink, lw=0.8, ls=(0, (4, 2)), label='linear theory')
    ax_e.axvline(T_C, color=ink2, lw=0.7, ls=(0, (1.2, 2.4)))
    tb = np.linspace(0.2, max(run['t'][-1] for run in runs), 300)
    ax_j.plot(tb, 1.0 / np.sqrt(np.pi * RA * tb), color=ink, lw=0.8, ls=(0, (4, 2)), label='diffusion only')
    ax_e.set(xlabel='time $t$', ylabel='magnitude of the mode $E_k$', ylim=(1e-6, 1.0))
    ax_j.set(xlabel='time $t$', ylabel='flux through the top $J$', ylim=(0.008, 0.030))
    ax_e.set_title('(a) Perturbed mode', loc='left')
    ax_j.set_title('(b) Dissolution flux', loc='left')
    ax_e.legend(loc='lower right')
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print('figure', path)


def plot_convergence(sequences, path):
    """Per trigger, the onset time against the cell size with the parabola through the three finest meshes and the
    published value; and the L1 difference of c from the finest mesh."""
    plt, ink, ink2 = style()
    fig, axs = plt.subplots(1, len(sequences) + 1, figsize=(7.4, 2.7), layout='constrained')
    for ax, seq, color, tag in zip(axs, sequences, COLORS, 'ab', strict=False):
        h = np.array([1.0 / run['cells'] for run in seq])
        t_on = [run['t_found'] for run in seq]
        if len(seq) > 2:
            hh = np.linspace(0.0, h.max(), 50)
            ax.plot(hh, np.polyval(np.polyfit(h[-3:], t_on[-3:], 2), hh), color=color, lw=0.8)
        ax.plot(h, t_on, 'o', color=color, ms=3.5, label='this model')
        ax.plot(0.0, seq[0]['t_on'], 's', color=ink, ms=4.5, mfc='none', clip_on=False, zorder=5, label='published')
        ax.set(xlabel='cell size / $L$', ylabel='onset time $t_{on}$', xlim=(0.0, None))
        ax.set_title(f'({tag}) {label(seq[0]).capitalize()}', loc='left')
        ax.legend(loc='best')
        axs[-1].loglog(h[:-1], [run['l1'] for run in seq[:-1]], 'o-', color=color, ms=3.5, label=label(seq[0]))
    # a first-order error differs from that of the finest mesh in proportion to the difference of the cell sizes
    axs[-1].loglog(h[:-1], sequences[0][0]['l1'] * (h[:-1] - h[-1]) / (h[0] - h[-1]), color=ink2, lw=0.7, ls=(0, (4, 2)),
                   label='first order')
    axs[-1].set(xlabel='cell size / $L$', ylabel='$L_1$ difference of $c$ from the finest mesh')
    axs[-1].xaxis.set_minor_locator(plt.NullLocator())
    axs[-1].set_xticks(h[:-1], [f'{x:g}' for x in h[:-1]])
    axs[-1].set_title('(c) Concentration field at the end', loc='left')
    axs[-1].legend(loc='upper left')
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print('figure', path)


def main():
    ap = argparse.ArgumentParser(description='single finger with a deterministic onset (README.md)')
    ap.add_argument('--cells', type=float, nargs='+', default=[0.25, 0.5, 1.0],
                    help='cells per length L, per mesh; the layers of the meshes must nest')
    ap.add_argument('--out', default='results', help='output folder')
    ap.add_argument('--no-plot', action='store_true', help='skip the figures')
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    redirect_darts_output(str(out / 'darts.log'))      # engine output goes to the log, the terminal gets the summary
    meshes = sorted(args.cells)
    layers = [int(round(RA * cells)) for cells in meshes]
    if len(set(layers)) < len(layers) or any(layers[-1] % n for n in layers) or np.pi / K * RA * meshes[0] < 1.5:
        ap.error('--cells: distinct meshes of at least two columns, whose layers nest in those of the finest')
    table = []

    def record(test, run, **extra):
        last = run['rows'][-1]
        table.append(dict(test=test, trigger=run['trigger'], eps=run['eps'], cells=run['cells'], nx=run['nx'], nz=run['nz'],
                          t_c=run['t_c'], t_on=run['t_found'], t_on_published=run['t_on'] if run['eps'] else np.nan,
                          J_on=run['J_on'], t_on_inventory=run['t_inventory'], l1=np.nan,
                          **{key: last[key] for key in ('tip_finger', 'tip_upwelling', 'front', 'contrast', 'half_width')},
                          steps=run['steps'], cut=run['cut'], newton=run['newton'], wall_s=run['wall_s'], **extra))
        print(f"  {run['trigger']:8s} eps {run['eps']:g}, {run['nx']:3d} x {run['nz']:4d} cells: t_on = {run['t_found']:.4f} "
              f"({table[-1]['t_on_published']}), t_c = {run['t_c']:.4f}; {run['steps']} steps ({run['cut']} cut), "
              f"{run['newton']} Newton, {run['wall_s']:.0f} s")

    print(f'== reference cases on {meshes[-1]:g} cells per L: Ra = {RA:g}, k = {K:g}, t_p = {T_P:g}; in brackets: published')
    runs = [case(spec, meshes[-1], out) for spec in CASES]
    for run in runs:
        record('reference', run)
        with open(out / f"series_{run['trigger']}_{run['eps']:g}.csv", 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(run['rows'][0]))
            w.writeheader()
            w.writerows(run['rows'])

    # linear theory: the mode of the first case from the initial state of the run, on its vertical mesh
    t_lin = runs[0]['t'][1:]
    e_lin = np.array([theory.magnitude(K, c) for c in theory.linear(RA, K, runs[0]['mode0'], T_P, t_lin, dt=REPORT / 40.0)])
    e_run = runs[0]['E_k'][1:]
    early = t_lin <= 1.5
    print(f"  linear theory: t_c = {turning_point(t_lin, e_lin, first=0)[0]:.4f} (published {T_C}); E_k of the first case "
          f"differs from it by at most {100 * np.abs(e_run[early] / e_lin[early] - 1).max():.1f} % up to t = 1.5")

    print('== mesh convergence; L1: difference of c from the finest mesh at the end of the run')
    sequences = []
    for spec, fine in zip(CASES[:2], runs[:2], strict=True):
        seq = [case(spec, cells, out) for cells in meshes[:-1]] + [fine]
        for run in seq:
            run['l1'] = float(np.abs(run['fields'][spec['t_end']] - restrict(fine['fields'][spec['t_end']], run['nz'], run['nx'])).mean())
            record('convergence', run)
            table[-1]['l1'] = run['l1']
            last = run['rows'][-1]
            print(f"      L1 {run['l1']:.3e}; tip at {last['tip_finger']:.4f}, front {last['front']:.4f} thick; c = 0.1 on the "
                  f"upwelling axis at {last['tip_upwelling']:.4f}; contrast {last['contrast']:.4f}, half width {last['half_width']:.4f}")
        # the time step is refined with the mesh only where the report interval is a whole number of largest steps
        steps = [REPORT * run['nz'] / 2.5 for run in seq[-3:]]
        if len(seq) > 2 and all(n > 1.0 - 1e-9 and abs(n - round(n)) < 1e-9 for n in steps):
            t_zero = np.polyfit([1.0 / run['cells'] for run in seq[-3:]], [run['t_found'] for run in seq[-3:]], 2)[-1]
            print(f"      onset time extrapolated to zero cell size from the three finest meshes: {t_zero:.4f} "
                  f"(published {spec['t_on']})")
        sequences.append(seq)

    print('== determinism, first case on the coarsest mesh')
    base, t_end = sequences[0][0], CASES[0]['t_end']
    again = case(CASES[0], meshes[0], out)
    loose = case(CASES[0], meshes[0], out, tolerance=1e-6)
    still = case(dict(CASES[0], eps=0.0), meshes[0], out)
    for test, run in (('repeat', again), ('tolerance', loose), ('no trigger', still)):
        record(test, run)
    print(f"  repeated run: largest difference of c {np.abs(again['fields'][t_end] - base['fields'][t_end]).max():.1e}; Newton "
          f"tolerance 1e-6 instead of 1e-8: {np.abs(loose['fields'][t_end] - base['fields'][t_end]).max():.1e}")
    print(f"  no trigger: largest difference of c between the two axes {max(abs(r['contrast']) for r in still['rows']):.1e}"
          f" (with trigger: {max(r['contrast'] for r in base['rows']):.2f}); no onset: {np.isnan(still['t_found'])}")

    with open(out / 'results.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
    ok = all(abs(run['t_found'] / run['t_on'] - 1.0) < 0.02 for run in runs)
    print(f"\nonset times on the finest mesh within 2 % of the published ones: {ok}; results in {out / 'results.csv'}")
    if not args.no_plot:
        plot_fields([(label(run), {f'$t$ = {t:g}': run['fields'][t] for t in run['shots']}) for run in runs if run['shots']],
                    out / 'finger.png')
        plot_onset(runs, (t_lin, e_lin), out / 'onset.png')
        plot_convergence(sequences, out / 'convergence.png')
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
