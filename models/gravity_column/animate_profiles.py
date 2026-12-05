"""Profiles of the gravity column in time for the six Darcy-flux approximations of approximations.py.

    python animate_profiles.py [--dz 10] [--heights 80 100 120 140] [--years 20] [--out results]

Every approximation runs with stops at log-spaced times from 1e-3 d to `years`. Writes, per column height H,
results/profiles_dz<dz>_H<H>.mp4 and .gif (gas saturation, water-pressure change and capillary pressure against
height, and the gas the seal gained against time); results/profiles_dz<dz>.png (the final profiles of all heights);
results/top_pc_approximations.png (the final capillary pressure of the top gas cell in every seal-entry run of
results/approximations.csv, written by approximations.py).
"""
import argparse
import contextlib
import csv
import io
import sys
from pathlib import Path

import numpy as np
from approximations import APPROX, COLOR, MARKER, build
from darts.engines import redirect_darts_output
from main import H_STAR, thresholds
from model import PA_PER_BAR, PE_SAND, PE_SEAL, RHO_GAS, RHO_WATER, G

FRAMES_PER_DECADE = 9
T_FIRST = 1e-3                 # first stop [d]: the first time step of every run
FLOOR = 1e-2                   # gas gained by the seal below this [kg] is drawn at it ("none")
NAVY, GREY, SEAL = '#0C2340', '#6b6b6b', '#e4e4e4'


def history(scheme, density, dz, H, years, out):
    """One run with stops at t = 0 and log-spaced times: the stop times [d] and, per stop, the cell profiles."""
    n_gas, n_top = int(round(H / dz)), max(2, int(round(30 / dz)))
    stops = np.logspace(np.log10(T_FIRST), np.log10(years * 365.0),
                        int(round(FRAMES_PER_DECADE * np.log10(years * 365.0 / T_FIRST))) + 1)
    with contextlib.redirect_stdout(io.StringIO()):      # DartsModel prints its settings at every init and run
        m = build(scheme, density, out, n_gas, n_top, dz=dz)
        props, t = [m.cell_properties()], 0.0
        for stop in stops:
            m.run(stop - t, save_reservoir_data=False, save_well_data=False, save_well_data_after_run=False,
                  verbose=False)
            t = stop
            props.append(m.cell_properties())
    sg, pc, p, mass = (np.array([q[k] for q in props]) for k in ('sg', 'pc', 'p', 'mass_gas'))
    pw = p - pc                                          # the engine pressure is the gas pressure
    return dict(t=np.concatenate([[0.0], stops]), sg=sg, pc=pc, dpw=pw - pw[0],
                seal_gain=(mass - mass[0])[:, m.seal].sum(axis=1), height=(np.arange(sg.shape[1]) + 0.5) * dz,
                n_gas=n_gas, top=(n_gas + n_top) * dz)


def regime(H, dz):
    """What the discrete analysis expects for a column of height H on cells of height dz."""
    thr = thresholds(dz)
    if H <= thr['zero']:
        return f"below every entry threshold ({thr['zero']:.0f} and {thr['incipient']:.0f} m): the exact solution is static"
    if H <= thr['incipient']:
        return f"above the zero-density threshold ({thr['zero']:.0f} m), below that of the incipient and saturation densities ({thr['incipient']:.0f} m)"
    if H <= H_STAR:
        return f"above every discrete threshold, below the continuum seal capacity H* = {H_STAR:.0f} m"
    return f"above the continuum seal capacity H* = {H_STAR:.0f} m: gas must enter the seal"


def style(scheme, density):
    """Line style of an approximation, as in seal_entry_approximations.png."""
    ppu = scheme == 'ppu'
    size = (4.5 if ppu else 8.0) * (0.7 if density == 'saturation' else 1.0)
    return dict(color=COLOR[density], marker=MARKER[density], ms=size, mfc=COLOR[density] if ppu else 'none',
                mew=1.1, ls='-' if ppu else '--', lw=1.4 if ppu else 1.1, zorder=3 if ppu else 2,
                label=f'{scheme.upper()}, {density}' + (' (open-DARTS default)' if ppu and density == 'zero' else ''))


def profile_axes(axs, h, dz, H):
    """Seal band, labels and the t = 0 profiles on the three profile axes (s_g, water-pressure change, p_c)."""
    first = next(iter(h.values()))
    for ax in axs:
        ax.axhspan(H, first['top'], color=SEAL, lw=0, zorder=0)
        ax.set_ylim(0.0, first['top'])
        ax.grid(True, color='#ececec', zorder=0)
    axs[0].text(0.97, H + 0.5 * (first['top'] - H), 'seal', transform=axs[0].get_yaxis_transform(), va='center',
                ha='right', fontsize=8, color=GREY)
    axs[0].plot(first['sg'][0], first['height'], color='k', lw=0.8, label='t = 0: capillary-gravity equilibrium')
    axs[2].plot(first['pc'][0], first['height'], color='k', lw=0.8)
    axs[2].axvline(PE_SEAL, color=GREY, ls=':', lw=1.0)
    axs[2].text(PE_SEAL, 0.02, ' seal entry\n pressure', transform=axs[2].get_xaxis_transform(), fontsize=7,
                color=GREY, va='bottom')
    axs[0].set_xlim(0.0, 1.0)
    dp = max(max(abs(r['dpw']).max() for r in h.values()), 1e-3) * 1.15
    axs[1].set_xlim(-dp, dp)
    axs[1].axvline(0.0, color='k', lw=0.6)
    axs[2].set_xlim(0.0, max(2.3, max(r['pc'].max() for r in h.values()) * 1.05))
    for ax, title, label in zip(axs, ('gas saturation', 'water pressure − its t = 0 value', 'capillary pressure'),
                                ('s_g', 'Δp_w [bar]', 'p_c [bar]'), strict=True):
        ax.set_title(title, fontsize=9)
        ax.set_xlabel(label)
    for ax in axs[1:]:
        ax.sharey(axs[0])
        ax.tick_params(labelleft=False)
    axs[0].set_ylabel('height above the base [m]')


def gain_axes(ax, h, years):
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlim(T_FIRST, years * 365.0 * 1.6)        # room for the dots at the last time
    top = max(r['seal_gain'].max() for r in h.values())
    ax.set_ylim(FLOOR * 0.7, max(10 * FLOOR, top * 3))
    ax.set_xlabel('time [d]')
    ax.set_title(f'gas gained by the seal [kg] ({FLOOR:g} = none)', fontsize=9)
    ax.yaxis.tick_right()
    ax.grid(True, color='#ececec')


def animate(h, dz, H, years, base):
    """MP4 and GIF of the profiles and of the seal gas of one column height, one line per approximation."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.animation import FFMpegWriter, FuncAnimation, PillowWriter

    fig = plt.figure(figsize=(12.8, 7.2), dpi=100)
    gs = fig.add_gridspec(1, 4, width_ratios=[1, 1, 1, 1.3], left=0.06, right=0.95, top=0.83, bottom=0.22,
                          wspace=0.12)
    axs = [fig.add_subplot(gs[0, i]) for i in range(3)]
    gain = fig.add_subplot(gs[0, 3])
    profile_axes(axs, h, dz, H)
    gain_axes(gain, h, years)
    fig.text(0.01, 0.97, f'Gravity column, H = {H:g} m on {dz:g} m cells: six Darcy-flux approximations',
             fontsize=14, fontweight='bold', color=NAVY, va='top')
    fig.text(0.01, 0.925, regime(H, dz), fontsize=10, color=GREY, va='top')
    clock = fig.text(0.01, 0.015, '', family='monospace', fontsize=11, color=NAVY)
    lines = {}
    for key, r in h.items():
        st = style(*key)
        lines[key] = [ax.plot([], [], **st)[0] for ax in axs]
        gain.plot(r['t'][1:], np.maximum(r['seal_gain'][1:], FLOOR), color=st['color'], ls=st['ls'], lw=0.8,
                  alpha=0.25)
        lines[key].append(gain.plot([], [], **{**st, 'marker': None})[0])
        lines[key].append(gain.plot([], [], **{**st, 'ls': 'none'})[0])
    cursor = gain.axvline(T_FIRST, color=GREY, lw=0.8)
    handles, labels = axs[0].get_legend_handles_labels()
    order = list(range(1, len(labels))) + [0]
    fig.legend([handles[i] for i in order], [labels[i] for i in order], loc='lower center', ncol=4, fontsize=9,
               frameon=False, bbox_to_anchor=(0.5, 0.04))
    t = next(iter(h.values()))['t']

    def draw(k):
        for key, r in h.items():
            ls = lines[key]
            ls[0].set_data(r['sg'][k], r['height'])
            ls[1].set_data(r['dpw'][k], r['height'])
            ls[2].set_data(r['pc'][k], r['height'])
            ls[3].set_data(r['t'][1:k + 1], np.maximum(r['seal_gain'][1:k + 1], FLOOR))
            ls[4].set_data(r['t'][k:k + 1] if k else [], np.maximum(r['seal_gain'][k:k + 1], FLOOR) if k else [])
        cursor.set_xdata([max(t[k], T_FIRST)] * 2)
        clock.set_text(f't = {t[k]:.3g} d = {t[k] / 365.0:.3g} y' if k else 't = 0: initial state')
        return []

    frames = [0] * 8 + list(range(len(t))) + [len(t) - 1] * 16      # hold the first and the last state
    anim = FuncAnimation(fig, draw, frames=frames, blit=False)
    anim.save(base.with_suffix('.mp4'), writer=FFMpegWriter(fps=8, codec='libx264',
                                                            extra_args=['-pix_fmt', 'yuv420p']), dpi=100)
    anim.save(base.with_suffix('.gif'), writer=PillowWriter(fps=8), dpi=75)
    plt.close(fig)
    print('animation', base.with_suffix('.mp4'), base.with_suffix('.gif'))


def summary(hs, dz, years, path):
    """The final profiles of all heights (one row per H) and the seal gas against time."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    n = len(hs)
    fig = plt.figure(figsize=(13.0, 3.6 * n + 0.9), layout='constrained')
    fig.suptitle(f'Gravity column on {dz:g} m cells: profiles after {years:g} y (lines) against t = 0 (black), and the '
                 f'gas the seal gained in time, for six Darcy-flux approximations', fontsize=11)
    for sub, (H, h) in zip(np.atleast_1d(fig.subfigures(n, 1)), hs.items(), strict=True):
        row = sub.subplots(1, 4, gridspec_kw=dict(width_ratios=[1, 1, 1, 1.3]))
        sub.suptitle(f'H = {H:g} m: {regime(H, dz)}', x=0.01, ha='left', fontsize=10, fontweight='bold')
        axs = list(row[:3])
        profile_axes(axs, h, dz, H)
        gain_axes(row[3], h, years)
        for key, r in h.items():
            st = style(*key)
            for ax, v in zip(axs, (r['sg'][-1], r['dpw'][-1], r['pc'][-1]), strict=True):
                ax.plot(v, r['height'], **st)
            row[3].plot(r['t'][1:], np.maximum(r['seal_gain'][1:], FLOOR), **{**st, 'marker': None})
    handles, labels = axs[0].get_legend_handles_labels()
    order = list(range(1, len(labels))) + [0]
    fig.legend([handles[i] for i in order], [labels[i] for i in order], loc='outside lower center', ncol=4,
               fontsize=8, frameon=False)
    fig.savefig(path, dpi=130)
    plt.close(fig)
    print('figure', path)


def top_pc(csv_path, path):
    """Final capillary pressure of the top gas cell against H for every seal-entry run, one panel per dz."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rows = [r for r in csv.DictReader(open(csv_path)) if r['test'] == 'seal_entry']
    dzs = sorted({float(r['dz']) for r in rows}, reverse=True)
    fig, axs = plt.subplots(1, len(dzs), figsize=(4.4 * len(dzs), 4.8), layout='constrained', sharey=True)
    fig.suptitle('Capillary pressure of the top gas cell after 20 y: the analytic equilibrium holds it at '
                 'p_e,sand + (ρ_w − ρ_g) g (H − Δz/2) until gas enters the seal', fontsize=10)
    for k, (ax, dz) in enumerate(zip(np.atleast_1d(axs), dzs, strict=True)):
        hs = np.array(sorted({float(r['H']) for r in rows if float(r['dz']) == dz}))
        eq = PE_SAND + (RHO_WATER - RHO_GAS) * G * (hs - dz / 2) / PA_PER_BAR
        ax.plot(hs, eq, color='k', lw=0.9, label='analytic equilibrium of the top cell')
        ax.axhline(PE_SEAL, color=GREY, ls=':', lw=1.0, label=f'seal entry pressure {PE_SEAL:g} bar')
        ax.axvline(H_STAR, color='k', lw=1.3, label=f'continuum seal capacity H* = {H_STAR:.0f} m')
        for scheme, density in APPROX:
            s = sorted((float(r['H']), float(r['pc_top'])) for r in rows
                       if float(r['dz']) == dz and r['scheme'] == scheme and r['density'] == density)
            ax.plot([x for x, _ in s], [y for _, y in s], **style(scheme, density))
        ax.set_title(f'Δz = {dz:g} m', loc='left', fontsize=10)
        ax.set_xlabel('height H of the gas column under the seal [m]')
        ax.grid(True, color='#ececec')
        if not k:
            ax.set_ylabel('capillary pressure of the top gas cell after 20 y [bar]')
    handles, labels = np.atleast_1d(axs)[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='outside lower center', ncol=5, fontsize=8, frameon=False)
    fig.savefig(path, dpi=130)
    plt.close(fig)
    print('figure', path)


def main():
    ap = argparse.ArgumentParser(description='profiles of the gravity column in time, six approximations')
    ap.add_argument('--dz', type=float, default=10.0, help='cell height [m]')
    ap.add_argument('--heights', type=float, nargs='+', default=[80.0, 100.0, 120.0, 140.0], help='column heights [m]')
    ap.add_argument('--years', type=float, default=20.0, help='simulated time [years]')
    ap.add_argument('--out', default='results', help='output folder')
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    redirect_darts_output(str(out / 'darts_profiles.log'))
    hs = {}
    for H in args.heights:
        hs[H] = {key: history(*key, args.dz, H, args.years, out) for key in APPROX}
        animate(hs[H], args.dz, H, args.years, out / f'profiles_dz{args.dz:g}_H{H:g}')
    summary(hs, args.dz, args.years, out / f'profiles_dz{args.dz:g}.png')
    if (out / 'approximations.csv').exists():
        top_pc(out / 'approximations.csv', out / 'top_pc_approximations.png')
    return 0


if __name__ == '__main__':
    sys.exit(main())
