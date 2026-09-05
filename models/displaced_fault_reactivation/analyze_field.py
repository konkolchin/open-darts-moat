"""Generalized around-the-fault analysis for a chosen cell field (parametrized version of
analyze_strain_yy.py). Produces, for FIELD component COMPONENT:
 - 2D x-depth maps at onset + {0,100,200,300} ms
 - time (ms since onset) vs depth contour on the fault (x=0)
 - time-series at probe points
 - near-fault distribution vs time + histogram at peak

The absolute onset (reference) time is written into every figure caption, so "+x ms" is unambiguous.
One VTU per sampled step; the dynamic window is strided to stay under the meshio memory-leak ceiling.
"""
import os
import re
import numpy as np
from scipy.spatial import cKDTree
from matplotlib import pyplot as plt
from main import read_pvd, read_vtk

data_folder = 'sol_mixed_well_slip_weakening_new_setup_coarse_longer.geo'

# ---- field configuration (switch these to analyze a different field) ----
FIELD = 'eff_stress'          # cell_data name
COMPONENT = 1                 # Voigt index (1 = yy)
UNIT_SCALE = 0.1             # bars -> MPa
UNIT = 'MPa'
SYMBOL = r'$\sigma^{\mathrm{eff}}_{yy}$'
OUT_SUB = 'eff_stress_report'
DIVERGING = False            # False: sequential cmap + percentile range; True: seismic centered at 0
CMAP = 'viridis'

out_dir = os.path.join(data_folder, OUT_SUB)
os.makedirs(out_dir, exist_ok=True)

MESH_TOP = 2250.0
DT_DYN_S = 1.0
MAP_OFFSETS_MS = [0, 100, 200, 300]
STRIDE_TARGET = 130
MAP_HALF = 1200.0
NEARFAULT_X = 300.0
NEARFAULT_DY = 300.0
RES_DEPTH = 2250.0

Y_LINE = np.arange(1000., -1000., -5.0)
PROBES = [(0.0,    0.0, 'on-fault, reservoir (2250 m)'),
          (0.0,  150.0, 'on-fault, above (2100 m)'),
          (0.0, -150.0, 'on-fault, below (2400 m)'),
          (500.0,  0.0, 'off-fault 500 m (2250 m)')]


def step_of(fname):
    return int(re.search(r'solution(\d+)\.vtu', fname).group(1))


def field_of(props):
    return props[FIELD][0][:, COMPONENT] * UNIT_SCALE


def color_range(vals):
    """(vmin, vmax) for maps/contours: symmetric about 0 if DIVERGING else 2-98 percentile."""
    if DIVERGING:
        v = np.abs(vals).max()
        return -v, v
    return np.percentile(vals, 2), np.percentile(vals, 98)


def main():
    times, files = read_pvd(os.path.join(data_folder, 'solution.pvd'))
    times = np.asarray(times)

    dt_s = np.diff(times) * 86400.0
    i0 = int(np.nonzero(dt_s < DT_DYN_S)[0][0]) + 1
    t0 = times[i0]
    t0_s, t0_d = t0 * 86400.0, t0
    refcap = 'reference $t_0$ = %.3f s (%.6f d); "+x ms" is measured from $t_0$' % (t0_s, t0_d)
    print('onset step %d, t0 = %.9f d = %.3f s' % (i0, t0_d, t0_s))

    def ms(i):
        return (times[i] - t0) * 86400e3

    cmap = 'seismic' if DIVERGING else CMAP

    # ---- 2D maps at onset + offsets (shared color scale) ----
    map_steps = [int(np.argmin(np.abs(times - (t0 + d / 1000.0 / 86400.0))))
                 for d in MAP_OFFSETS_MS if (t0 + d / 1000.0 / 86400.0) <= times.max()]
    map_cache, allvals = [], []
    for j in map_steps:
        c, p, _, _ = read_vtk(os.path.join(data_folder, files[j]), [FIELD])
        val = field_of(p)
        depth = MESH_TOP - c[:, 1]
        sel = (np.abs(c[:, 0]) < MAP_HALF) & (np.abs(depth - RES_DEPTH) < MAP_HALF)
        map_cache.append((c[sel, 0], depth[sel], val[sel]))
        allvals.append(val[sel])
    vmin, vmax = color_range(np.concatenate(allvals))
    levels = np.linspace(vmin, vmax, 41)

    fig, axes = plt.subplots(2, 2, figsize=(13, 11), sharex=True, sharey=True)
    for ax, j, (x, d, e) in zip(axes.ravel(), map_steps, map_cache):
        cs = ax.tricontourf(x, d, np.clip(e, vmin, vmax), levels=levels, cmap=cmap, extend='both')
        ax.set_title('+%.0f ms (step %d)' % (ms(j), step_of(files[j])))
        ax.set_xlabel('x, m'); ax.set_ylabel('depth, m')
        fig.colorbar(cs, ax=ax, label='%s, %s' % (SYMBOL, UNIT))
    axes[0, 0].invert_yaxis()  # once only: axes share y, so per-axis inverts would cancel out
    fig.suptitle('%s around the fault (x=0) during rupture\n%s' % (SYMBOL, refcap))
    fig.tight_layout(); fig.savefig(os.path.join(out_dir, 'maps.png'), dpi=140); plt.close(fig)
    print('wrote maps.png for steps', [step_of(files[j]) for j in map_steps])

    # ---- strided time window ----
    idx_all = np.arange(i0, len(files))
    stride = max(1, len(idx_all) // STRIDE_TARGET)
    tidx = idx_all[::stride]
    t_ms = np.array([ms(i) for i in tidx])
    print('time analysis: %d reads (stride %d), steps %d..%d'
          % (len(tidx), stride, step_of(files[tidx[0]]), step_of(files[tidx[-1]])))

    line_pts = np.column_stack([np.zeros_like(Y_LINE), Y_LINE, np.full_like(Y_LINE, 250.0)])
    probe_pts = np.array([[px, py, 250.0] for px, py, _ in PROBES])

    v_line = np.zeros((Y_LINE.size, tidx.size))
    v_probe = np.zeros((len(PROBES), tidx.size))
    p05 = np.zeros(tidx.size); p50 = np.zeros(tidx.size); p95 = np.zeros(tidx.size)
    vmn = np.zeros(tidx.size); vmx = np.zeros(tidx.size)
    peak = (None, 0.0, 0.0, 0)

    for k, i in enumerate(tidx):
        c, p, _, _ = read_vtk(os.path.join(data_folder, files[i]), [FIELD])
        val = field_of(p)
        tree = cKDTree(c)
        v_line[:, k] = val[tree.query(line_pts)[1]]
        v_probe[:, k] = val[tree.query(probe_pts)[1]]
        depth = MESH_TOP - c[:, 1]
        nf = (np.abs(c[:, 0]) < NEARFAULT_X) & (np.abs(depth - RES_DEPTH) < NEARFAULT_DY)
        e = val[nf]
        p05[k], p50[k], p95[k] = np.percentile(e, [5, 50, 95])
        vmn[k], vmx[k] = e.min(), e.max()
        if np.abs(e).max() > peak[1]:
            peak = (e.copy(), np.abs(e).max(), t_ms[k], step_of(files[i]))
        del c, p, tree

    depth_line = MESH_TOP - Y_LINE

    # time-depth contour on the fault
    lvmin, lvmax = color_range(v_line.ravel())
    fig, ax = plt.subplots(figsize=(10, 7))
    cs = ax.pcolormesh(t_ms, depth_line, np.clip(v_line, lvmin, lvmax),
                       cmap=cmap, vmin=lvmin, vmax=lvmax, shading='auto')
    ax.invert_yaxis(); ax.set_xlabel('time since onset $t_0$, ms'); ax.set_ylabel('depth, m')
    ax.set_title('%s on the fault (x=0) vs time and depth' % SYMBOL)
    fig.colorbar(cs, ax=ax, label='%s, %s' % (SYMBOL, UNIT))
    fig.text(0.5, 0.005, refcap, ha='center', fontsize=8)
    fig.tight_layout(rect=[0, 0.03, 1, 1]); fig.savefig(os.path.join(out_dir, 'time_depth.png'), dpi=140); plt.close(fig)
    print('wrote time_depth.png')

    # probe time-series
    fig, ax = plt.subplots(figsize=(10, 6))
    for r, (_, _, lbl) in enumerate(PROBES):
        ax.plot(t_ms, v_probe[r], lw=1.2, label=lbl)
    ax.set_xlabel('time since onset $t_0$, ms'); ax.set_ylabel('%s, %s' % (SYMBOL, UNIT))
    ax.set_title('%s time-series at probe points' % SYMBOL); ax.legend(fontsize=9); ax.grid(alpha=0.3)
    fig.text(0.5, 0.005, refcap, ha='center', fontsize=8)
    fig.tight_layout(rect=[0, 0.03, 1, 1]); fig.savefig(os.path.join(out_dir, 'probes.png'), dpi=140); plt.close(fig)
    print('wrote probes.png')

    # near-fault distribution vs time
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.fill_between(t_ms, p05, p95, alpha=0.25, color='b', label='5-95 pct')
    ax.plot(t_ms, p50, 'b-', lw=1.5, label='median')
    ax.plot(t_ms, vmx, 'r--', lw=1, label='max'); ax.plot(t_ms, vmn, 'g--', lw=1, label='min')
    ax.set_xlabel('time since onset $t_0$, ms'); ax.set_ylabel('%s, %s' % (SYMBOL, UNIT))
    ax.set_title('Near-fault %s distribution vs time (|x|<%g m, |depth-%g|<%g m)'
                 % (SYMBOL, NEARFAULT_X, RES_DEPTH, NEARFAULT_DY))
    ax.legend(fontsize=9); ax.grid(alpha=0.3)
    fig.text(0.5, 0.005, refcap, ha='center', fontsize=8)
    fig.tight_layout(rect=[0, 0.03, 1, 1]); fig.savefig(os.path.join(out_dir, 'stats.png'), dpi=140); plt.close(fig)
    print('wrote stats.png')

    # histogram at peak
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.hist(peak[0], bins=60, color='slateblue', alpha=0.85)
    ax.set_xlabel('%s, %s' % (SYMBOL, UNIT)); ax.set_ylabel('near-fault cell count')
    ax.set_title('Near-fault %s histogram at peak (+%.1f ms, step %d)' % (SYMBOL, peak[2], peak[3]))
    ax.grid(alpha=0.3)
    fig.text(0.5, 0.005, refcap, ha='center', fontsize=8)
    fig.tight_layout(rect=[0, 0.03, 1, 1]); fig.savefig(os.path.join(out_dir, 'hist.png'), dpi=140); plt.close(fig)
    print('wrote hist.png')

    with open(os.path.join(out_dir, 'stats.txt'), 'w') as f:
        f.write('field %s comp %d unit %s\n' % (FIELD, COMPONENT, UNIT))
        f.write('onset_step %d  t0_days %.9f  t0_s %.3f\n' % (i0, t0_d, t0_s))
        f.write('time_window_ms %.3f..%.3f  n_reads %d  stride %d\n'
                % (t_ms[0], t_ms[-1], tidx.size, stride))
        f.write('near_fault_peak_abs %.4e %s at +%.2f ms (step %d)\n' % (peak[1], UNIT, peak[2], peak[3]))
        f.write('near_fault final median %.4e  p05 %.4e  p95 %.4e  min %.4e  max %.4e (%s)\n'
                % (p50[-1], p05[-1], p95[-1], vmn[-1], vmx[-1], UNIT))
    print('wrote stats.txt')


if __name__ == '__main__':
    main()
