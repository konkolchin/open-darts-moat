"""Slip-area-vs-time curve + slip-onset detection, then the 1D fault_plot.png overlaid at
onset + 0/100/200/300 ms.

Slip area = summed area of fault cells whose shear slip |g_local_t| exceeds SLIP_EPS. Cell areas are
computed once from the (fixed) fault-quad geometry. Onset = first reporting time with any slipping
cell. The multi-time fault_plot.png reuses main.plot_profiles (no duplicated plotting code).
"""
import os
import re
import sys
import numpy as np
import meshio
from matplotlib import pyplot as plt
from main import read_pvd, plot_profiles

# result folder: first command-line argument, e.g. `python plot_slip_area.py <folder>`
data_folder = (sys.argv[1] if len(sys.argv) > 1
               else 'sol_mixed_uniform_slip_weakening_new_setup_coarse_longerfault.geo')
SLIP_EPS = 1e-4              # m; a cell counts as "slipping" above this shear-slip magnitude (0.1 mm)
DT_DYN_S = 1.0              # s; onset = first step whose dt drops below this (entry to dynamic stepping).
                            # During slow depletion dt ~ days; at rupture nucleation it collapses to ~us.
OFFSETS_MS = [100, 200, 300]   # times (ms) after onset for the fault_plot overlay (propagation phase)
N_SMALL_PATCH = 3              # how many extra snapshots to add from the small-patch nucleation phase
SMALL_PATCH_FRAC = 0.05        # nucleation phase = steps whose slipping area is below this fraction of max


def quad_areas(points, quads):
    """Planar-quad area = 0.5*|diag1 x diag2| for each cell."""
    p = points[quads]                       # (n,4,3)
    d1 = p[:, 2] - p[:, 0]
    d2 = p[:, 3] - p[:, 1]
    return 0.5 * np.linalg.norm(np.cross(d1, d2), axis=1)


def step_of(fname):
    return int(re.search(r'solution_fault(\d+)\.vtu', fname).group(1))


def main():
    times, files = read_pvd(os.path.join(data_folder, 'solution_fault.pvd'))
    times = np.asarray(times)               # days

    # cell areas from the first file (mesh geometry is fixed)
    m0 = meshio.read(os.path.join(data_folder, files[0]))
    quads = m0.cells_dict['quad']
    areas = quad_areas(m0.points, quads)
    total_area = areas.sum()

    slip_area = np.zeros(len(files))
    for i, f in enumerate(files):
        g = meshio.read(os.path.join(data_folder, f)).cell_data_dict['g_local']['quad']
        slip_mag = np.sqrt(g[:, 1] ** 2 + g[:, 2] ** 2)
        slip_area[i] = areas[slip_mag > SLIP_EPS].sum()

    # onset of the DYNAMIC rupture: first step whose dt collapses to the sub-second dynamic stepping.
    # (A slip-magnitude threshold instead catches the slow aseismic creep during depletion, not the
    # seismic event the +ms offsets are meant to sample.)
    dt_s = np.diff(times) * 86400.0
    dyn = np.nonzero(dt_s < DT_DYN_S)[0]
    if dyn.size == 0:
        raise SystemExit('No dynamic (sub-%g s) stepping found.' % DT_DYN_S)
    i0 = dyn[0] + 1
    t0_days = times[i0]
    print('Fault starts to slip (dynamic rupture) at step %d (file %s):' % (i0, files[i0]))
    print('  t = %.9f days = %.4f s  (%.3f%% of fault area slipping)'
          % (t0_days, t0_days * 86400.0, 100.0 * slip_area[i0] / total_area))

    # slip-area curve, x-axis = ms since onset
    t_ms = (times - t0_days) * 86400.0 * 1000.0
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(t_ms, slip_area, '-b', lw=1.2)
    ax.axvline(0.0, color='k', ls='--', lw=0.8, label='slip onset')
    ax.set_xlabel('time since slip onset, ms')
    ax.set_ylabel(r'slipping fault area, m$^2$')
    ax.set_xlim(-20, (t_ms.max() if t_ms.max() < 400 else 400))
    ax.legend()
    fig.tight_layout()
    out = os.path.join(data_folder, 'slip_area_vs_time.png')
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print('wrote', out)

    # snapshots for the overlaid fault_plot: a few from the small-patch nucleation phase, plus the
    # requested propagation offsets. Collected as file-index positions, then de-duplicated and time-sorted.
    max_area = slip_area.max()
    chosen = []

    # nucleation phase = from onset until the patch first grows past SMALL_PATCH_FRAC of the max area
    grown = np.nonzero(slip_area[i0:] > SMALL_PATCH_FRAC * max_area)[0]
    i_prop = i0 + int(grown[0]) if grown.size else len(files) - 1
    small_idx = np.unique(np.linspace(i0, i_prop, N_SMALL_PATCH, dtype=int))
    print('small-patch (nucleation) snapshots, area < %.0f%% of max:' % (100 * SMALL_PATCH_FRAC))
    for j in small_idx:
        print('  step %d  +%.2f ms  area %.2e m2 (%.2f%%)'
              % (step_of(files[j]), (times[j] - t0_days) * 86400e3, slip_area[j],
                 100 * slip_area[j] / max_area))
    chosen += list(small_idx)

    # propagation offsets after onset
    for dms in OFFSETS_MS:
        target_days = t0_days + dms / 1000.0 / 86400.0
        if target_days > times.max():
            print('  skip +%d ms: beyond last record (%.4f s available after onset)'
                  % (dms, (times.max() - t0_days) * 86400.0))
            continue
        chosen.append(int(np.argmin(np.abs(times - target_days))))

    chosen = sorted(set(chosen))
    fault_steps = [step_of(files[j]) for j in chosen]
    labels = ['+%.1f ms' % ((times[j] - t0_days) * 86400e3) for j in chosen]
    print('fault_plot steps:', fault_steps, labels)

    plot_profiles(data_folder=data_folder, labels=labels, analytics=None, animate=False,
                  fault_steps=fault_steps, signed_slip=True)
    print('wrote', os.path.join(data_folder, 'fault_plot.png'))


if __name__ == '__main__':
    main()
