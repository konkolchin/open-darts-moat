"""Convergence studies of main.run (h and dt refined together at fixed CFL) and their figures.

Usage: python convergence.py [--medium homogeneous|two_layer] [--mesh hex|tet] [--ns 16,24,32,48,64] [--out results]
                             [--kv]
Writes <out>/<medium>_<mesh>_{profiles_<pulse>,convergence,spectra}.png, with --kv the Kelvin-Voigt damping study
<out>/<medium>_<mesh>_{kv_profiles_<pulse>,kv_convergence,kv_sweep}.png; runs already in <out> are reused.
"""

import argparse
import json
import os

import matplotlib
import numpy as np

matplotlib.use('Agg')
from matplotlib import pyplot as plt

from main import HERE, KV, KV_SWEEP, MEDIA, NORMS, PULSES, SCHEMES, run

NS = {('homogeneous', 'hex'): '16,24,32,48,64', ('homogeneous', 'tet'): '16,24,32,40,48',
      ('two_layer', 'hex'): '32,64,96,128,192,256', ('two_layer', 'tet'): '16,24,32,40,48'}  # default cells per box edge
SWEEP_N = {('homogeneous', 'hex'): 32, ('homogeneous', 'tet'): 32, ('two_layer', 'hex'): 128, ('two_layer', 'tet'): 32}


def study(medium, mesh, ns, out, kv=False):
    """Results of main.run for every n (loaded from out/ if present); kv: with the Kelvin-Voigt damped variants (and
    the q sweep KV_SWEEP on the grid SWEEP_N) merged in."""
    res = []
    for n in ns:
        for tag in ('', '_kv')[:1 + kv]:
            fn = os.path.join(out, f'{medium}_{mesh}_n{n}{tag}.json')
            if not os.path.isfile(fn):
                run(medium, mesh, n, out, schemes={**KV, **(KV_SWEEP if n == SWEEP_N[medium, mesh] else {})}
                    if tag else SCHEMES, tag=tag)
            with open(fn) as f:
                r = json.load(f)
            if tag:
                for p in PULSES:
                    res[-1][p].update(r[p])
            else:
                res.append(r)
    return res


def q_of(scheme):
    return float(scheme.split('_kv')[1]) if '_kv' in scheme else 0.0


def style(s):
    """Colour of the undamped scheme, dashed for its Kelvin-Voigt damped variants."""
    return dict(color=f'C{list(SCHEMES).index(s.split("_kv")[0])}', ls='--' if '_kv' in s else '-')


def plot_profiles(r, pulse):
    """Velocity components along s at four times: every scheme against the exact solution."""
    fig, axes = plt.subplots(4, 3, figsize=(15, 11), sharex=True)
    for i, t in enumerate(r['t']):
        for d in range(3):
            for scheme in SCHEMES:
                axes[i, d].plot(r['s'], np.array(r[pulse][scheme]['v'][i])[:, d], lw=0.8, label=scheme)
            axes[i, d].plot(r['s'], np.array(r[pulse]['exact'][i])[:, d], 'k--', lw=1, label='exact')
            axes[i, d].set_title(f'v_{"xyz"[d]} [m/s], t = {t:.3f} s', fontsize=9)
    axes[0, 0].legend(fontsize=8)
    fig.supxlabel('s, m')
    fig.suptitle(f'{r["medium"]}, {pulse} pulse, {r["mesh"]} n = {r["n"]}')
    return fig


def plot_convergence(res, schemes=tuple(SCHEMES), damped=False):
    """Relative errors at t_end vs h (damped: also L2 vs the damped exact solution); legend: order between the two
    finest grids."""
    cols = [('err', k) for k in range(3)] + [('err_kv', 1)] * damped
    fig, axes = plt.subplots(2, len(cols), figsize=(5 * len(cols), 8), sharex=True)
    h = np.array([r['h'] for r in res])
    for i, pulse in enumerate(PULSES):
        for j, (key, k) in enumerate(cols):
            for s in schemes:
                e = np.array([r[pulse][s].get(key, r[pulse][s]['err'])[-1][k] for r in res])
                axes[i, j].loglog(h, e, marker='o', label=f'{s}: {np.log(e[-2] / e[-1]) / np.log(h[-2] / h[-1]):.2f}',
                                  **style(s))
            axes[i, j].set_title(f'{pulse} pulse, relative {NORMS[k]} error' + ' vs damped exact' * (key != 'err'))
            axes[i, j].legend(fontsize=7)
    fig.supxlabel('h, m')
    fig.suptitle(f'{res[0]["medium"]}, {res[0]["mesh"]}')
    return fig


def spectrum(r, v, lam, S):
    """Fourier transform of the Hann-windowed part 0 < s < S of the velocity profile v at the wavelengths lam."""
    s = np.array(r['s'])
    m = (s > 0) & (s < S)
    return np.exp(-2j * np.pi * np.outer(1 / lam, s[m])) @ (np.array(v)[m] * np.sin(np.pi * s[m, None] / S) ** 2) * r['ds']


def plot_spectra(res, ref='newmark'):
    """Spectral counterparts at t_end vs wavelength: (a) amplitude spectra of all schemes and of the exact solution on
    the finest grid, (b) error spectra of `ref` on every grid, (c) order between the two finest grids of every scheme."""
    fig, axes = plt.subplots(2, 3, figsize=(16, 8), sharex=True)
    S = min(r['s'][-1] for r in res)
    lam = np.geomspace(2 * res[-1]['h'], S, 300)
    for i, pulse in enumerate(PULSES):
        amp = np.linalg.norm(spectrum(res[-1], res[-1][pulse]['exact'][-1], lam, S), axis=1)
        axes[i, 0].loglog(lam, amp, 'k--', lw=1, label='exact')
        for scheme in SCHEMES:
            axes[i, 0].loglog(lam, np.linalg.norm(spectrum(res[-1], res[-1][pulse][scheme]['v'][-1], lam, S), axis=1),
                              lw=0.8, label=scheme)
            e = [np.linalg.norm(spectrum(r, np.subtract(r[pulse][scheme]['v'][-1], r[pulse]['exact'][-1]), lam, S), axis=1)
                 for r in res]
            ok = lam > 4 * res[-2]['h']
            axes[i, 2].semilogx(lam[ok], (np.log(e[-2] / e[-1]) / np.log(res[-2]['h'] / res[-1]['h']))[ok], lw=0.8, label=scheme)
            for r, er in zip(res, e, strict=True):
                if scheme == ref:
                    axes[i, 1].loglog(lam[lam > 2 * r['h']], er[lam > 2 * r['h']] / amp.max(), lw=0.8, label=f'n = {r["n"]}')
        axes[i, 0].set_ylim(1e-4 * amp.max(), 2 * amp.max())
        axes[i, 1].set_ylim(1e-5, 2)
        axes[i, 2].set_ylim(0, 3)
        for ax, title in zip(axes[i], ('amplitude spectrum', f'error spectrum, {ref}', 'order'), strict=True):
            ax.set_title(f'{pulse} pulse, {title}')
            ax.legend(fontsize=8)
    fig.supxlabel('wavelength, m')
    fig.suptitle(f'{res[0]["medium"]}, {res[0]["mesh"]}')
    return fig


def plot_kv_profiles(r, pulse):
    """Velocity at t_end on one grid: the undamped scheme and its Kelvin-Voigt damped variants (solid, the damped
    exact solutions dotted in the same colour) against the exact solution (dashed)."""
    fig, axes = plt.subplots(3, 3, figsize=(15, 10), sharex=True)
    for i, base in enumerate(k.split('_kv')[0] for k in KV):
        for s in sorted((s for s in r[pulse] if s.split('_kv')[0] == base), key=q_of):
            for d in range(3):
                line, = axes[i, d].plot(r['s'], np.array(r[pulse][s]['v'][-1])[:, d], lw=0.8, label=f'q = {q_of(s):g}')
                if q_of(s):
                    axes[i, d].plot(r['s'], np.array(r[pulse][s]['exact_kv'][-1])[:, d], ':', color=line.get_color())
        for d in range(3):
            axes[i, d].plot(r['s'], np.array(r[pulse]['exact'][-1])[:, d], 'k--', lw=1, label='exact')
            axes[i, d].set_title(f'{base}, v_{"xyz"[d]} [m/s], t = {r["t"][-1]:.3f} s', fontsize=9)
        axes[i, 0].plot([], [], 'k:', label='damped exact')
        axes[i, 0].legend(fontsize=7)
    fig.supxlabel('s, m')
    fig.suptitle(f'{r["medium"]}, {pulse} pulse, {r["mesh"]} n = {r["n"]}: Kelvin-Voigt damping q (eta = q dt, '
                 'Bathe q dt / 2)')
    return fig


def plot_kv_sweep(r, base='newmark'):
    """Kelvin-Voigt coefficient q of `base` on one grid: relative L1, L2, Linf errors at t_end vs q (solid: vs the
    exact solution, dotted: L2 vs the damped one)."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    for ax, pulse in zip(axes, PULSES, strict=True):
        variants = sorted((s for s in r[pulse] if s.split('_kv')[0] == base), key=q_of)
        qs = [q_of(s) for s in variants]
        for k, norm in enumerate(NORMS):
            ax.plot(qs, [r[pulse][s]['err'][-1][k] for s in variants], 'o-', color=f'C{k}', label=norm)
        ax.plot(qs, [r[pulse][s].get('err_kv', r[pulse][s]['err'])[-1][1] for s in variants], 'o:', color='C1',
                label='l2 vs damped exact')
        ax.set(yscale='log', xlabel='q', xlim=(-0.003, 0.7), title=f'{base}, {pulse} pulse, relative errors')
        ax.set_xscale('symlog', linthresh=0.01)
        ax.legend(fontsize=7)
    fig.suptitle(f'{r["medium"]}, {r["mesh"]} n = {r["n"]}: Kelvin-Voigt damping q (eta = q dt)')
    return fig


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--medium', default='homogeneous', choices=list(MEDIA))
    ap.add_argument('--mesh', default='hex', choices=['hex', 'tet'])
    ap.add_argument('--ns')
    ap.add_argument('--out', default=os.path.join(HERE, 'results'))
    ap.add_argument('--kv', action='store_true')
    a = ap.parse_args()
    res = study(a.medium, a.mesh, [int(n) for n in (a.ns or NS[a.medium, a.mesh]).split(',')], a.out, a.kv)
    if a.kv:
        figs = dict(kv_convergence=plot_convergence(res, [s for k in KV for s in (k.split('_kv')[0], k)], damped=True))
        for r in (r for r in res if r['n'] == SWEEP_N[a.medium, a.mesh]):
            figs.update({f'kv_profiles_{p}': plot_kv_profiles(r, p) for p in PULSES}, kv_sweep=plot_kv_sweep(r))
    else:
        figs = {f'profiles_{pulse}': plot_profiles(res[-1], pulse) for pulse in PULSES}
        figs.update(convergence=plot_convergence(res), spectra=plot_spectra(res))
    for name, fig in figs.items():
        fig.tight_layout()
        fig.savefig(os.path.join(a.out, f'{a.medium}_{a.mesh}_{name}.png'), dpi=120)
