"""Analysis of the YY strain (eps_yy = engine 'strain' Voigt component 1) around the fault:
 - 2D x-depth maps of eps_yy at onset + {0,100,200,300} ms
 - time (ms since onset) vs depth contour of eps_yy on the fault (x=0)
 - eps_yy time-series at a few probe points (on/off fault, above/below reservoir)
 - near-fault eps_yy distribution (percentiles + min/max) vs time, and a histogram at peak

Reads one VTU per sampled step (fault onset = dt collapse). The dynamic window is strided so the
total number of big-file reads stays well under the meshio memory-leak ceiling (~300).
Outputs figures into <case>/strain_yy_report/.
"""
import os
import re
import numpy as np
from scipy.spatial import cKDTree
from matplotlib import pyplot as plt
from main import read_pvd, read_vtk

data_folder = 'sol_mixed_well_slip_weakening_new_setup_coarse_longer.geo'
out_dir = os.path.join(data_folder, 'strain_yy_report')
os.makedirs(out_dir, exist_ok=True)

MESH_TOP = 2250.0              # depth = MESH_TOP - y
DT_DYN_S = 1.0                # onset = first step whose dt drops below this (dynamic stepping)
MAP_OFFSETS_MS = [0, 100, 200, 300]
STRIDE_TARGET = 130          # ~how many strided reads for the time analysis
MAP_HALF = 1200.0            # +/- window (m) around the fault for the 2D maps
NEARFAULT_X = 300.0          # |x| < this and |depth-reservoir| < this defines the near-fault zone
NEARFAULT_DY = 300.0
RES_DEPTH = 2250.0

# vertical sampling line on the fault (x=0) and probe points (x, y) in mesh coords
Y_LINE = np.arange(1000., -1000., -5.0)
PROBES = [(0.0,    0.0, 'on-fault, reservoir (2250 m)'),
          (0.0,  150.0, 'on-fault, above (2100 m)'),
          (0.0, -150.0, 'on-fault, below (2400 m)'),
          (500.0,  0.0, 'off-fault 500 m (2250 m)')]


def step_of(fname):
    return int(re.search(r'solution(\d+)\.vtu', fname).group(1))


def eps_yy_of(props):
    return props['strain'][0][:, 1]


def main():
    times, files = read_pvd(os.path.join(data_folder, 'solution.pvd'))
    times = np.asarray(times)

    # dynamic-rupture onset
    dt_s = np.diff(times) * 86400.0
    dyn = np.nonzero(dt_s < DT_DYN_S)[0]
    i0 = int(dyn[0]) + 1
    t0 = times[i0]
    print('onset step %d, t=%.9f d = %.3f s' % (i0, t0, t0 * 86400.0))

    def ms(i):
        return (times[i] - t0) * 86400e3

    # ---- 2D maps at onset + offsets (one full read each) ----
    map_steps = []
    for dms in MAP_OFFSETS_MS:
        tgt = t0 + dms / 1000.0 / 86400.0
        if tgt <= times.max():
            map_steps.append(int(np.argmin(np.abs(times - tgt))))
    fig, axes = plt.subplots(2, 2, figsize=(13, 11), sharex=True, sharey=True)
    vmax = 0.0
    map_cache = []
    for j in map_steps:
        c, p, _, _ = read_vtk(os.path.join(data_folder, files[j]), ['strain'])
        eyy = eps_yy_of(p)
        depth = MESH_TOP - c[:, 1]
        sel = (np.abs(c[:, 0]) < MAP_HALF) & (np.abs(depth - RES_DEPTH) < MAP_HALF)
        map_cache.append((c[sel, 0], depth[sel], eyy[sel]))
        vmax = max(vmax, np.abs(eyy[sel]).max())
    for ax, j, (x, d, e) in zip(axes.ravel(), map_steps, map_cache):
        cs = ax.tricontourf(x, d, e, levels=40, cmap='seismic', vmin=-vmax, vmax=vmax)
        ax.set_title('+%.0f ms (step %d)' % (ms(j), step_of(files[j])))
        ax.invert_yaxis()
        ax.set_xlabel('x, m'); ax.set_ylabel('depth, m')
        fig.colorbar(cs, ax=ax, label=r'$\varepsilon_{yy}$')
    fig.suptitle(r'$\varepsilon_{yy}$ around the fault (x=0) during rupture')
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, 'eps_yy_maps.png'), dpi=140)
    plt.close(fig)
    print('wrote eps_yy_maps.png for steps', [step_of(files[j]) for j in map_steps])

    # ---- strided time window (onset -> end) for contour / probes / stats ----
    idx_all = np.arange(i0, len(files))
    stride = max(1, len(idx_all) // STRIDE_TARGET)
    tidx = idx_all[::stride]
    print('time analysis: %d strided reads (stride %d), steps %d..%d'
          % (len(tidx), stride, step_of(files[tidx[0]]), step_of(files[tidx[-1]])))

    line_pts = np.column_stack([np.zeros_like(Y_LINE), Y_LINE, np.full_like(Y_LINE, 250.0)])
    probe_pts = np.array([[px, py, 250.0] for px, py, _ in PROBES])

    eyy_line = np.zeros((Y_LINE.size, tidx.size))
    eyy_probe = np.zeros((len(PROBES), tidx.size))
    stat_p05 = np.zeros(tidx.size); stat_p50 = np.zeros(tidx.size); stat_p95 = np.zeros(tidx.size)
    stat_min = np.zeros(tidx.size); stat_max = np.zeros(tidx.size)
    t_ms = np.array([ms(i) for i in tidx])
    peak_field = None; peak_val = 0.0

    for k, i in enumerate(tidx):
        c, p, _, _ = read_vtk(os.path.join(data_folder, files[i]), ['strain'])
        eyy = eps_yy_of(p)
        tree = cKDTree(c)
        eyy_line[:, k] = eyy[tree.query(line_pts)[1]]
        eyy_probe[:, k] = eyy[tree.query(probe_pts)[1]]
        depth = MESH_TOP - c[:, 1]
        nf = (np.abs(c[:, 0]) < NEARFAULT_X) & (np.abs(depth - RES_DEPTH) < NEARFAULT_DY)
        e_nf = eyy[nf]
        stat_p05[k], stat_p50[k], stat_p95[k] = np.percentile(e_nf, [5, 50, 95])
        stat_min[k], stat_max[k] = e_nf.min(), e_nf.max()
        if np.abs(e_nf).max() > peak_val:
            peak_val = np.abs(e_nf).max(); peak_field = (e_nf.copy(), t_ms[k], step_of(files[i]))
        del c, p, tree

    depth_line = MESH_TOP - Y_LINE

    # time-depth contour on the fault
    fig, ax = plt.subplots(figsize=(10, 7))
    vm = np.abs(eyy_line).max()
    cs = ax.pcolormesh(t_ms, depth_line, eyy_line, cmap='seismic', vmin=-vm, vmax=vm, shading='auto')
    ax.invert_yaxis()
    ax.set_xlabel('time since onset, ms'); ax.set_ylabel('depth, m')
    ax.set_title(r'$\varepsilon_{yy}$ on the fault (x=0) vs time and depth')
    fig.colorbar(cs, ax=ax, label=r'$\varepsilon_{yy}$')
    fig.tight_layout(); fig.savefig(os.path.join(out_dir, 'eps_yy_time_depth.png'), dpi=140); plt.close(fig)
    print('wrote eps_yy_time_depth.png')

    # probe time-series
    fig, ax = plt.subplots(figsize=(10, 6))
    for r, (_, _, lbl) in enumerate(PROBES):
        ax.plot(t_ms, eyy_probe[r], lw=1.2, label=lbl)
    ax.set_xlabel('time since onset, ms'); ax.set_ylabel(r'$\varepsilon_{yy}$')
    ax.set_title(r'$\varepsilon_{yy}$ time-series at probe points'); ax.legend(fontsize=9); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(os.path.join(out_dir, 'eps_yy_probes.png'), dpi=140); plt.close(fig)
    print('wrote eps_yy_probes.png')

    # near-fault distribution over time
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.fill_between(t_ms, stat_p05, stat_p95, alpha=0.25, color='b', label='5-95 pct')
    ax.plot(t_ms, stat_p50, 'b-', lw=1.5, label='median')
    ax.plot(t_ms, stat_max, 'r--', lw=1, label='max')
    ax.plot(t_ms, stat_min, 'g--', lw=1, label='min')
    ax.set_xlabel('time since onset, ms'); ax.set_ylabel(r'$\varepsilon_{yy}$')
    ax.set_title(r'Near-fault $\varepsilon_{yy}$ distribution vs time (|x|<%g m, |depth-%g|<%g m)'
                 % (NEARFAULT_X, RES_DEPTH, NEARFAULT_DY))
    ax.legend(fontsize=9); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(os.path.join(out_dir, 'eps_yy_stats.png'), dpi=140); plt.close(fig)
    print('wrote eps_yy_stats.png')

    # histogram at peak time
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.hist(peak_field[0], bins=60, color='slateblue', alpha=0.85)
    ax.set_xlabel(r'$\varepsilon_{yy}$'); ax.set_ylabel('near-fault cell count')
    ax.set_title(r'Near-fault $\varepsilon_{yy}$ histogram at peak (+%.1f ms, step %d)'
                 % (peak_field[1], peak_field[2]))
    ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(os.path.join(out_dir, 'eps_yy_hist.png'), dpi=140); plt.close(fig)
    print('wrote eps_yy_hist.png')

    # dump a small stats table for the report
    with open(os.path.join(out_dir, 'stats.txt'), 'w') as f:
        f.write('onset_step %d  t0_days %.9f  t0_s %.3f\n' % (i0, t0, t0 * 86400.0))
        f.write('time_window_ms %.3f..%.3f  n_reads %d  stride %d\n'
                % (t_ms[0], t_ms[-1], tidx.size, stride))
        f.write('near_fault_peak_abs_eps_yy %.4e at +%.2f ms (step %d)\n'
                % (peak_val, peak_field[1], peak_field[2]))
        f.write('near_fault_eps_yy final median %.4e  p05 %.4e  p95 %.4e  min %.4e  max %.4e\n'
                % (stat_p50[-1], stat_p05[-1], stat_p95[-1], stat_min[-1], stat_max[-1]))
    print('wrote stats.txt')


if __name__ == '__main__':
    main()
