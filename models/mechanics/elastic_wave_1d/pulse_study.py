"""Profiles, L1 / L2 / Linf convergence and spectra of four time integrators for a rectangular and a smooth pulse
on the thesis column (the figures of ../elastic_wave_3d/convergence.py).

Joint dz / dt refinement at CFL 0.706; errors against the cell averages of the d'Alembert solution at t_end, before
the first reflection at H / c_p = 14.2 ms. Runs are cached in <out>/pulse_runs/.

Kelvin-Voigt damping (KV): the damped variants of the second-order schemes against the undamped ones, against the
exact solution and against the damped exact one (to leading order in the viscosity eta: the exact solution blurred in
time by a Gaussian of variance eta * travel time).

Usage: python pulse_study.py [--nz 50,100,200,400,800] [--out figures] [--kv]
Writes <out>/pulse_{profiles,convergence,spectra}.png, with --kv <out>/pulse_{kv_profiles,kv_convergence,kv_sweep}.png.
"""

import argparse
import json
import multiprocessing
import os

import matplotlib
import numpy as np

matplotlib.use('Agg')
from matplotlib import pyplot as plt
from scipy.special import erf

import main as drv

H, T_END, NZ_PROFILES = 10.0, 0.012, 100  # column height [m], end time [s], grid of the profile figure
PULSES = {'rect': 1e-3, 'smooth': 4e-3}  # duration [s]: rectangular pulse of the thesis, sin^4 pulse
SCHEMES = {'backward_euler': {}, 'newmark': {}, 'generalized_alpha': {'rho_inf': 0.5}, 'bathe': {}}
# Kelvin-Voigt damped variants: kv_damping q adds q K (u^{n+1} - u^n) per engine call, i.e. the viscosity eta = q dt
# (Bathe: two calls over dt / 2, eta = q dt / 2)
KV = {f'{s}_kv{q:g}': dict(SCHEMES[s], kv_damping=q) for s, qs in (('newmark', (0.02, 0.05, 0.1, 0.2, 0.5)),
      ('generalized_alpha', (0.1,)), ('bathe', (0.1,))) for q in qs}
NORMS = ('l1', 'l2', 'linf')


def q_of(scheme):
    return float(scheme.split('_kv')[1]) if '_kv' in scheme else 0.0


def shape(pulse, t, sigma=0.0):
    """Pulse shape f(t) (the top displacement is u_pulse f): box on (0, T] or sin^4 on (0, T); convolved with the
    unit Gaussian of standard deviation sigma (> 0: Kelvin-Voigt attenuation exp(-sigma^2 omega^2 / 2))."""
    T = PULSES[pulse]
    if np.any(sigma) and pulse == 'rect':
        return (erf(t / (np.sqrt(2) * sigma)) - erf((t - T) / (np.sqrt(2) * sigma))) / 2
    if np.any(sigma):
        xi, wi = np.polynomial.hermite_e.hermegauss(24)
        return sum(w * shape(pulse, t - sigma * x) for x, w in zip(xi, wi / wi.sum(), strict=True))
    if pulse == 'rect':
        return ((t > 0) & (t <= T * (1 + 1e-9))).astype(float)
    return np.where((t > 0) & (t < T), np.sin(np.pi * np.clip(t, 0, T) / T) ** 4, 0.0)


def run_case(pulse, scheme, nz, out):
    """main.run of one case (cached): layer-averaged u_z and the cell averages of the exact solution and of the
    damped one (Kelvin-Voigt viscosity eta: time blur of variance eta * travel time) at t_end / 4 .. t_end."""
    d, params = os.path.join(out, 'pulse_runs', f'{pulse}_{scheme}_nz{nz}'), {**SCHEMES, **KV}[scheme]
    if not os.path.isfile(os.path.join(d, 'results.json')):
        drv.run(scheme.split('_kv')[0], nz=nz, t_end=T_END, snapshots=T_END * np.arange(1, 5) / 4, out_dir=d,
                scheme_params=params, t_pulse=PULSES[pulse],
                u_top=lambda m, t: m.u_pulse * float(shape(pulse, np.asarray(t))))
    with open(os.path.join(d, 'results.json')) as f:
        r = json.load(f)
    z, snaps = np.array(r['z']), list(r['snapshots'].values())
    zz = z[:, None] + (np.arange(32) - 15.5) / 32 * r['dz']  # 32 points per cell
    eta = q_of(scheme) * r['dt_s'] * (0.5 if scheme.startswith('bathe') else 1.0)
    ex = [[-0.01 * shape(pulse, s['t'] - (H - zz) / r['c_p'], np.sqrt(e * (H - zz) / r['c_p'])).mean(axis=1)
           for s in snaps] for e in (0.0, eta)]
    return dict(z=z, h=r['dz'], t=[s['t'] for s in snaps], u=[np.array(s['uz']) for s in snaps], exact=ex[0],
                exact_kv=ex[1])


def study(nzs, out, kv=False):
    """R[pulse][scheme] = list of run_case results over nzs (runs in parallel); kv: with the damped variants KV."""
    schemes = {**SCHEMES, **(KV if kv else {})}
    cases = [(p, s, nz, out) for p in PULSES for s in schemes for nz in nzs]
    with multiprocessing.Pool(min(len(cases), 16)) as pool:
        runs = iter(pool.starmap(run_case, cases))
    return {p: {s: [next(runs) for _ in nzs] for s in schemes} for p in PULSES}


def norms(e):
    return np.array([np.abs(e).sum(), np.sqrt((e ** 2).sum()), np.abs(e).max()])


def plot_profiles(R):
    """u_z(z) at four times on the grid NZ_PROFILES: every scheme against the exact solution."""
    fig, axes = plt.subplots(2, 4, figsize=(18, 7), sharex=True)
    for i, pulse in enumerate(PULSES):
        runs = {s: next(r for r in R[pulse][s] if round(H / r['h']) == NZ_PROFILES) for s in SCHEMES}
        for j, t in enumerate(runs['newmark']['t']):
            for s, r in runs.items():
                axes[i, j].plot(r['z'], r['u'][j], lw=0.8, label=s)
            axes[i, j].plot(r['z'], r['exact'][j], 'k--', lw=1, label='exact')
            axes[i, j].set_title(f'{pulse} pulse, t = {t * 1e3:.1f} ms', fontsize=9)
    axes[0, 0].legend(fontsize=8)
    fig.supxlabel('z, m')
    fig.supylabel('u_z, m')
    fig.suptitle(f'column, nz = {NZ_PROFILES}, CFL 0.706')
    return fig


def style(s):
    """Colour of the undamped scheme, dashed for its Kelvin-Voigt damped variants."""
    return dict(color=f'C{list(SCHEMES).index(s.split("_kv")[0])}', ls='--' if '_kv' in s else '-')


def plot_convergence(R, schemes=tuple(SCHEMES), damped=False):
    """Relative errors at t_end vs dz (damped: also L2 vs the damped exact solution); legend: order between the two
    finest grids."""
    cols = [('exact', k) for k in range(3)] + [('exact_kv', 1)] * damped
    fig, axes = plt.subplots(2, len(cols), figsize=(5 * len(cols), 8), sharex=True)
    for i, pulse in enumerate(PULSES):
        for s in schemes:
            h = np.array([r['h'] for r in R[pulse][s]])
            for j, (ref, k) in enumerate(cols):
                e = np.array([norms(r['u'][-1] - r[ref][-1])[k] / norms(r[ref][-1])[k] for r in R[pulse][s]])
                p = np.log(e[-2] / e[-1]) / np.log(h[-2] / h[-1])
                axes[i, j].loglog(h, e, marker='o', label=f'{s}: {p:.2f}', **style(s))
                title = f'{pulse} pulse, relative {NORMS[k]} error' + ' vs damped exact' * (ref != 'exact')
                axes[i, j].set_title(title)
                axes[i, j].legend(fontsize=7)
    fig.supxlabel('dz, m')
    fig.suptitle('column, CFL 0.706')
    return fig


def spectrum(r, u, lam):
    """Fourier transform of the profile u along the travel distance s = H - z (u vanishes at both ends)."""
    return np.exp(-2j * np.pi * np.outer(1 / lam, H - r['z'])) @ u * r['h']


def plot_spectra(R, ref='newmark'):
    """At t_end vs wavelength: (a) amplitude spectra of all schemes and of the exact solution on the finest grid,
    (b) error spectra of `ref` on every grid, (c) order between the two finest grids of every scheme."""
    fig, axes = plt.subplots(2, 3, figsize=(16, 8), sharex=True)
    for i, pulse in enumerate(PULSES):
        fine = R[pulse][ref][-1]
        lam = np.geomspace(2 * fine['h'], H, 300)
        amp = np.abs(spectrum(fine, fine['exact'][-1], lam))
        axes[i, 0].loglog(lam, amp, 'k--', lw=1, label='exact')
        for s in SCHEMES:
            runs = R[pulse][s]
            axes[i, 0].loglog(lam, np.abs(spectrum(runs[-1], runs[-1]['u'][-1], lam)), lw=0.8, label=s)
            e = [np.abs(spectrum(r, r['u'][-1] - r['exact'][-1], lam)) for r in runs]
            ok = lam > 4 * runs[-2]['h']
            axes[i, 2].semilogx(lam[ok], (np.log(e[-2] / e[-1]) / np.log(runs[-2]['h'] / runs[-1]['h']))[ok], lw=0.8,
                                label=s)
            for r, er in zip(runs, e, strict=True):
                if s == ref:
                    axes[i, 1].loglog(lam[lam > 2 * r['h']], er[lam > 2 * r['h']] / amp.max(), lw=0.8,
                                      label=f'nz = {round(H / r["h"])}')
        axes[i, 0].set_ylim(1e-4 * amp.max(), 2 * amp.max())
        axes[i, 1].set_ylim(1e-5, 2)
        axes[i, 2].set_ylim(0, 3)
        for ax, title in zip(axes[i], ('amplitude spectrum', f'error spectrum, {ref}', 'order'), strict=True):
            ax.set_title(f'{pulse} pulse, {title}')
            ax.legend(fontsize=8)
    fig.supxlabel('wavelength, m')
    fig.suptitle('column, CFL 0.706')
    return fig


def plot_kv_profiles(R):
    """u_z(z) at t_end on the grid NZ_PROFILES: the undamped scheme and its Kelvin-Voigt damped variants (solid, the
    damped exact solutions dotted in the same colour) against the exact solution (dashed)."""
    fig, axes = plt.subplots(3, 2, figsize=(15, 10), sharex=True)
    for j, pulse in enumerate(PULSES):
        for i, base in enumerate(dict.fromkeys(k.split('_kv')[0] for k in KV)):
            for s in sorted((s for s in R[pulse] if s.split('_kv')[0] == base), key=q_of):
                r = next(r for r in R[pulse][s] if round(H / r['h']) == NZ_PROFILES)
                line, = axes[i, j].plot(r['z'], r['u'][-1], lw=0.8, label=f'q = {q_of(s):g}')
                if q_of(s):
                    axes[i, j].plot(r['z'], r['exact_kv'][-1], ':', lw=1, color=line.get_color())
            axes[i, j].plot(r['z'], r['exact'][-1], 'k--', lw=1, label='exact')
            axes[i, j].plot([], [], 'k:', label='damped exact')
            axes[i, j].set_title(f'{base}, {pulse} pulse, t = {r["t"][-1] * 1e3:.1f} ms', fontsize=9)
            axes[i, j].legend(fontsize=7)
    fig.supxlabel('z, m')
    fig.supylabel('u_z, m')
    fig.suptitle(f'Kelvin-Voigt damping q (eta = q dt, Bathe q dt / 2); column, nz = {NZ_PROFILES}, CFL 0.706')
    return fig


def plot_kv_sweep(R, base='newmark'):
    """Kelvin-Voigt coefficient q of `base`: relative L2 error at t_end vs q on every grid (solid: vs the exact
    solution, dotted: vs the damped one) and, on the grid NZ_PROFILES, the spectral damping |U_q| / |U_0| (solid)
    against that of the damped exact solution (dotted)."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 8))
    for i, pulse in enumerate(PULSES):
        variants = sorted((s for s in R[pulse] if s.split('_kv')[0] == base), key=q_of)
        for k, r0 in enumerate(R[pulse][base]):
            for ref, ls in (('exact', 'o-'), ('exact_kv', 'o:')):
                e = [norms(R[pulse][s][k]['u'][-1] - R[pulse][s][k][ref][-1])[1] / norms(R[pulse][s][k][ref][-1])[1]
                     for s in variants]
                axes[i, 0].plot([q_of(s) for s in variants], e, ls, color=f'C{k}',
                                label=f'nz = {round(H / r0["h"])}' if ref == 'exact' else None)
        axes[i, 0].plot([], [], 'k:', label='vs damped exact')
        k = next(k for k, r in enumerate(R[pulse][base]) if round(H / r['h']) == NZ_PROFILES)
        r0 = R[pulse][base][k]
        lam = np.geomspace(2 * r0['h'], H, 300)
        u0, e0 = np.abs(spectrum(r0, r0['u'][-1], lam)), np.abs(spectrum(r0, r0['exact'][-1], lam))
        ok = np.where((e0 > 1e-2 * e0.max()) & (u0 > 1e-2 * u0.max()), 1.0, np.nan)  # away from the spectral zeros
        for s in variants[1:]:
            r = R[pulse][s][k]
            line, = axes[i, 1].semilogx(lam, ok * np.abs(spectrum(r, r['u'][-1], lam)) / u0, lw=0.8,
                                        label=f'q = {q_of(s):g}')
            axes[i, 1].semilogx(lam, ok * np.abs(spectrum(r, r['exact_kv'][-1], lam)) / e0, ':', color=line.get_color())
        axes[i, 0].set(yscale='log', xlabel='q', title=f'{base}, {pulse} pulse, relative L2 error')
        axes[i, 0].set_xscale('symlog', linthresh=0.01)
        axes[i, 0].set_xlim(-0.003, 0.7)
        axes[i, 1].set(ylim=(0, 1.2), xlabel='wavelength, m',
                       title=f'{base}, {pulse} pulse, damping |U_q| / |U_0|, nz = {NZ_PROFILES}')
        for ax in axes[i]:
            ax.legend(fontsize=7)
    fig.suptitle('Kelvin-Voigt damping q (eta = q dt); column, CFL 0.706')
    return fig


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--nz', default='50,100,200,400,800')
    ap.add_argument('--out', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'figures'))
    ap.add_argument('--kv', action='store_true', help='Kelvin-Voigt damping study')
    a = ap.parse_args()
    R = study([int(n) for n in a.nz.split(',')], a.out, a.kv)
    figs = dict(profiles=plot_profiles(R), convergence=plot_convergence(R), spectra=plot_spectra(R))
    if a.kv:
        kv = [s for k in KV if k.endswith('_kv0.1') for s in (k.split('_kv')[0], k)]
        figs = dict(kv_profiles=plot_kv_profiles(R), kv_convergence=plot_convergence(R, kv, damped=True),
                    kv_sweep=plot_kv_sweep(R))
    for name, fig in figs.items():
        fig.tight_layout()
        fig.savefig(os.path.join(a.out, f'pulse_{name}.png'), dpi=120)
