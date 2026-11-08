"""Figures and animation of the moonwater model: main.py collects the frames of a run and calls save(), which writes
them to <folder>/frames.npz; render() draws them, from main.py (animate) or as `python plotting.py <folder> ...` without
the model.

render() draws one figure per report, <folder>/frame_NNN.png, and the video <folder>/animation.mp4
(animation.gif when Matplotlib finds no ffmpeg): on the left the r-z maps of temperature, vapour saturation and
pressure and the performance of the extraction (water produced, specific energy consumption); on the right the state
of every cell on the P-T and P-h diagrams of the model's own thermodynamics. summary() puts several runs (the closed
crucible and the open far field) side by side at their last report.

Lines of the diagrams: the sublimation line of the model (its ice and ideal-gas vapour EoS), with the two-phase
ice + vapour band between the ice and the vapour enthalpy on it in P-h; the sublimation and the liquid vapour pressure
of Murphy and Koop (2005) and the triple point for reference. Liquid water would be stable in the shaded region above
the triple point, but the model has no liquid: cells there sublimate and condense as ice. The cells are coloured by
their radius (blue at the borehole, red at the outer radius). Maps use Cool to Warm centred on the initial state: red
is hotter, drier (more pore volume of vapour) or at a higher pressure than initially, blue the opposite.
"""

import glob
import os
import sys

import numpy as np
from matplotlib import animation, colormaps
from matplotlib.colors import LogNorm, TwoSlopeNorm
from matplotlib.figure import Figure

KG = 18.015  # kg/kmol of water
COLORS = [colormaps['coolwarm'](x) for x in (0.0, 0.28, 0.72, 1.0)]  # series colours from the ends of Cool to Warm
P_TRIPLE, T_TRIPLE = 611.657e-5, 273.16  # triple point of water [bar, K]
NAMES = {'closed': 'closed crucible', 'open': 'open far field'}


def p_ice(T):
    """Sublimation pressure of ice [bar], Murphy and Koop (2005), Eq. 7 (T > 110 K)."""
    return 1e-5 * np.exp(9.550426 - 5723.265 / T + 3.53068 * np.log(T) - 0.00728332 * T)


def p_liquid(T):
    """Vapour pressure of liquid water [bar], Murphy and Koop (2005), Eq. 10 (123 K < T < 332 K)."""
    lnp = (54.842763 - 6763.22 / T - 4.210 * np.log(T) + 0.000367 * T
           + np.tanh(0.0415 * (T - 218.8)) * (53.878 - 1331.22 / T - 9.44523 * np.log(T) + 0.014025 * T))
    return 1e-5 * np.exp(lnp)


def frame(m):
    """The state of the run m at its current time: t [day]; per reservoir cell p [bar], h [kJ/kmol], T [K] and the
    vapour saturation (m.cell_state()); the vapour produced and lost to the far field [kmol] and the heat of the heater
    [kJ] so far."""
    return dict(t=m.physics.engine.t, **m.cell_state(), produced=m.produced, lost=m.lost, heat=m.heat)


def save(m, folder, frames):
    """Writes the frames (frame() at each report) and the time series of the run m (per time step: time, vapour
    produced and lost, heat) with the lines of the diagrams to folder/frames.npz, for render() and summary()."""
    pc, res = m.physics.property_containers[0], m.reservoir
    p_all = np.concatenate([f['p'] for f in frames])
    P = np.geomspace(min(p_all.min(), P_TRIPLE) / 1.05, p_all.max() * 1.05, 120)
    T_sat, h_ice, h_vap = m.sublimation_line(P)
    isotherms = np.array([pc.enthalpy_ev['steam'].evaluate(P[0], T, [1.0]) for T in (300.0, 400.0, 500.0, 600.0)])
    os.makedirs(folder, exist_ok=True)
    data = {k: np.array([f[k] for f in frames]) for k in frames[0]}
    np.savez_compressed(os.path.join(folder, 'frames.npz'), **data, series=np.array(m.series), P=P, T_sat=T_sat,
                        h_ice=h_ice, h_vap=h_vap, isotherms=isotherms, r=res.r_vertices, z=res.z_vertices,
                        heater=res.z_vertices[[0, len(m.heater_cells)]], config=m.config, T0=m.T0, p0=m.p0,
                        sv0=m.s_vap0, T_heater=m.T_heater)


def t_label(t):
    """Report time t [day] in min, h or days."""
    s = t * 86400
    return f'{s / 60:.3g} min' if s < 3600 else f'{s / 3600:.3g} h' if s < 86400 else f'{t:.3g} d'


def performance(series):
    """Time [day], water produced and lost to the far field [kg] and the specific energy consumption [MJ per kg
    produced] of the time series (NaN before the first 10 g)."""
    t, produced, lost, heat = (series[:, k] for k in range(4))
    water = produced * KG
    with np.errstate(divide='ignore', invalid='ignore'):
        sec = np.where(water > 0.01, heat / 1e3 / water, np.nan)
    return t, water, lost * KG, sec


def draw_map(ax, d, values, norm, title):
    """r-z map of the cell values (log radius, depth down) with the heater interval as a bar on the borehole wall."""
    shape = (len(d['z']) - 1, len(d['r']) - 1)
    qm = ax.pcolormesh(d['r'], d['z'], values.reshape(shape), cmap='coolwarm', norm=norm)
    ax.plot([d['r'][0]] * 2, d['heater'], color='k', lw=3, solid_capstyle='butt', clip_on=False)
    ax.set_xscale('log')
    ax.set_xticks([0.1, 0.2, 0.5, 1, 2, 3], ['0.1', '0.2', '0.5', '1', '2', '3'])
    ax.minorticks_off()
    ax.set_title(title, loc='left')
    return qm


def map_norms(d):
    """Cool to Warm norms of the maps centred on the initial state."""
    def centred(x, x0, pad):
        return TwoSlopeNorm(x0, min(x.min(), x0 - pad), max(x.max(), x0 + pad))

    return dict(T=centred(d['T'], float(d['T0']), 1.0), sv=centred(d['sv'], float(d['sv0']), 1e-3),
                p=centred(d['p'], float(d['p0']), 1e-5))


def render(folder, dpi=120):
    """Draws folder/frames.npz: frame_NNN.png per report and the video (numpy and Matplotlib only)."""
    d = np.load(os.path.join(folder, 'frames.npz'))
    t, P = d['t'], d['P']
    fig = Figure(figsize=(16, 9), layout='constrained')  # 1920 x 1080 px; no pyplot: nothing global, any backend
    left, right = fig.subfigures(1, 2, width_ratios=[3, 2])

    axes = left.subplots(2, 2)
    norm = map_norms(d)
    maps = {}
    for ax, (k, label) in zip(axes.flat[:3], (('T', 'temperature [K]'), ('sv', 'vapour saturation [-]'),
                                               ('p', 'pressure [bar]'))):
        maps[k] = draw_map(ax, d, d[k][0], norm[k], label)
        left.colorbar(maps[k], ax=ax, pad=0.01)
        ax.set(xlabel='radius [m]', ylabel='depth [m]')
        ax.invert_yaxis()

    # performance of the extraction: water and specific energy consumption over time, cursor at the report
    perf = axes[1, 1].get_subplotspec().subgridspec(2, 1, hspace=0.05)
    axes[1, 1].remove()
    ax_w, ax_e = left.add_subplot(perf[0]), left.add_subplot(perf[1])
    ts, water, lost, sec = performance(d['series'])
    ax_w.plot(ts, water, color=COLORS[0], lw=2, label='produced')
    if lost.max() > 0:
        ax_w.plot(ts, lost, color=COLORS[3], lw=2, ls='--', label='lost to the far field')
    ax_e.plot(ts, sec, color=COLORS[0], lw=2)
    ax_w.set(ylabel='water [kg]', xlim=(0, ts[-1]))
    ax_w.tick_params(labelbottom=False)
    ax_w.legend(loc='upper left', frameon=False)
    ax_w.set_title('extraction performance', loc='left')
    finite = sec[np.isfinite(sec)]
    ax_e.set(xlabel='time [day]', ylabel='SEC [MJ/kg water]', xlim=(0, ts[-1]))  # specific energy consumption
    if finite.size:  # from the heating before the first water down to the final value
        ax_e.set_ylim(0, 3 * finite[-1])
    cursors = [ax.axvline(t[0], color='#898781', lw=1) for ax in (ax_w, ax_e)]

    # P-T and P-h diagrams: the cells on the lines of the model's thermodynamics
    radius = np.tile((d['r'][1:] + d['r'][:-1]) / 2, len(d['z']) - 1)
    norm_r = LogNorm(d['r'][0], d['r'][-1])
    rims = colormaps['coolwarm'](norm_r(radius)) * [0.6, 0.6, 0.6, 1.0]  # darker rims keep pale points visible
    size = np.clip(2e4 / radius.size, 8, 30)
    ylim = (P[0], P[-1])
    ax_t, ax_h = right.subplots(2, 1)
    T_liq = np.linspace(T_TRIPLE, 330.0, 200)
    above = p_liquid(T_liq) <= P[-1]
    ax_t.fill_betweenx(p_liquid(T_liq[above]), T_TRIPLE, T_liq[above], color='#e6f0fc', lw=0,
                       label='liquid water stable (not in the model)')
    ax_t.plot(d['T_sat'], P, color='k', lw=1.5, label='sublimation line of the model')
    ax_t.plot(T_liq, p_liquid(T_liq), color='#898781', lw=1, ls='--', label='liquid water (Murphy and Koop)')
    T_ice = np.linspace(d['T_sat'].min() - 5, T_TRIPLE, 100)
    ax_t.plot(T_ice, p_ice(T_ice), color='#898781', lw=1, ls=':', label='ice (Murphy and Koop)')
    ax_t.plot([T_TRIPLE], [P_TRIPLE], 'o', color='k', ms=5, label='triple point')
    ax_h.fill_betweenx(P, d['h_ice'], d['h_vap'], color='#f0f0ee', lw=0, label='ice + vapour')
    ax_h.plot(d['h_ice'], P, color='k', lw=1.5, label='ice / vapour on the sublimation line')
    ax_h.plot(d['h_vap'], P, color='k', lw=1.5)
    for h, T in zip(d['isotherms'], (300, 400, 500, 600)):
        ax_h.axvline(h, color='#898781', lw=0.8, ls=':')
        ax_h.text(h, P[-1], f' {T} K', fontsize=8, color='#898781', va='top', rotation=90)
    clouds = {}
    for ax, k in ((ax_t, 'T'), (ax_h, 'h')):
        clouds[k] = ax.scatter(d[k][0], d['p'][0], s=size, c=radius, cmap='coolwarm', norm=norm_r, edgecolors=rims,
                               lw=0.5, zorder=3)
        ax.set(ylim=ylim, yscale='log', ylabel='pressure [bar]')
    ax_t.set(xlim=(min(d['T'].min(), d['T_sat'].min()) - 5, float(d['T_heater']) + 10), xlabel='temperature [K]')
    ax_t.set_title('P-T: the cells, coloured by radius', loc='left')
    ax_h.set(xlim=(d['h_ice'].min() - 2e3, max(d['h'].max(), d['isotherms'][-1]) + 2e3),
             xlabel='molar enthalpy [kJ/kmol]')
    ax_h.set_title('P-h: the cells, coloured by radius', loc='left')
    bar = right.colorbar(clouds['T'], ax=[ax_t, ax_h], pad=0.01, label='radius [m]')
    bar.set_ticks([0.1, 0.2, 0.5, 1, 2, 3], labels=['0.1', '0.2', '0.5', '1', '2', '3'])
    bar.minorticks_off()
    handles = ax_t.get_legend_handles_labels()
    right.legend(*handles, loc='outside lower center', ncols=2, frameon=False)
    clock = fig.suptitle(' ', fontsize=20, fontweight='bold')
    name = NAMES.get(str(d['config']), str(d['config']))

    def draw(i):
        sec_i = d['heat'][i] / 1e3 / (d['produced'][i] * KG) if d['produced'][i] * KG > 0.01 else np.nan
        clock.set_text(f'{name}   t = {t_label(t[i])}   water {d["produced"][i] * KG:.2f} kg   '
                       f'{sec_i:.0f} MJ/kg' if np.isfinite(sec_i) else f'{name}   t = {t_label(t[i])}')
        for k, qm in maps.items():
            qm.set_array(d[k][i])
        for k, cloud in clouds.items():
            cloud.set_offsets(np.c_[d[k][i], d['p'][i]])
        for c in cursors:
            c.set_xdata([t[i]])

    write_video(fig, folder, 'frame', 'animation', len(t), draw, dpi)


def write_video(fig, folder, png, video, n, draw, dpi):
    """draw(i) for each of the n frames: folder/<png>_NNN.png and the video <video>.mp4 (<video>.gif without ffmpeg)."""
    for pattern in (f'{png}_*.png', f'{video}.mp4', f'{video}.gif'):  # of an earlier run
        for old in glob.glob(os.path.join(glob.escape(folder), pattern)):
            os.remove(old)
    mp4 = animation.writers.is_available('ffmpeg')
    writer = (animation.FFMpegWriter if mp4 else animation.PillowWriter)(fps=min(max(n / 15, 1), 8))  # ~15 s
    with writer.saving(fig, os.path.join(folder, f'{video}.' + ('mp4' if mp4 else 'gif')), dpi):
        for i in range(n):
            draw(i)
            fig.savefig(os.path.join(folder, f'{png}_{i:03d}.png'), dpi=dpi)
            fig.set_layout_engine('none')  # the layout of the first frame for all of them
            writer.grab_frame()


def summary(folders, out, dpi=120):
    """The runs of folders side by side at their last report (temperature and vapour saturation maps, one row per run)
    with their water and heater power over time: out (png)."""
    runs = [np.load(os.path.join(f, 'frames.npz')) for f in folders]
    fig = Figure(figsize=(15, 3.6 * len(runs) + 0.4), layout='constrained')
    axes = fig.subplots(len(runs), 3, squeeze=False)
    for row, (d, color) in enumerate(zip(runs, (COLORS[0], COLORS[3], COLORS[1], COLORS[2]))):
        norm = map_norms(d)
        name = NAMES.get(str(d['config']), str(d['config']))
        for ax, (k, label) in zip(axes[row, :2], (('T', 'temperature [K]'), ('sv', 'vapour saturation [-]'))):
            qm = draw_map(ax, d, d[k][-1], norm[k], f'{name}, t = {t_label(d["t"][-1])}: {label}')
            fig.colorbar(qm, ax=ax, pad=0.01)
            ax.set(xlabel='radius [m]', ylabel='depth [m]')
            ax.invert_yaxis()
        ts, water, lost, sec = performance(d['series'])
        lw = 4 if row == 0 else 1.5  # runs can coincide: the first one underneath
        axes[0, 2].plot(ts, water, color=color, lw=lw, label=f'{name}: produced')
        if lost.max() > 0:
            axes[0, 2].plot(ts, lost, color=color, ls='--', label=f'{name}: lost to the far field')
        if len(runs) > 1:
            power = np.diff(d['series'][:, 3]) / np.diff(ts) / 86.4  # kJ/day -> W
            axes[1, 2].plot(ts[1:], power, color=color, lw=lw, label=name)
    axes[0, 2].set(xlabel='time [day]', ylabel='water [kg]')
    axes[0, 2].legend(frameon=False)
    if len(runs) > 1:
        axes[1, 2].set(xlabel='time [day]', ylabel='heater power [W]', yscale='log')
        axes[1, 2].legend(frameon=False)
    for ax in axes[2:, 2]:
        ax.axis('off')
    fig.savefig(out, dpi=dpi)


if __name__ == '__main__':
    for f in sys.argv[1:]:
        render(f)
