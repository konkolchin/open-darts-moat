"""Generalized around-the-fault analysis for one or more chosen cell fields. For each entry in
FIELDS, produces:
 - 2D x-depth maps at onset + {0,100,200,300} ms
 - time (ms since onset) vs depth contour on the fault (x=0)
 - time-series at probe points
 - near-fault distribution vs time + histogram at peak

The absolute onset (reference) time is written into every figure caption, so "+x ms" is unambiguous.
One VTU read per sampled step covers ALL requested fields at once (read_vtk takes a list of cell_data
names), so adding fields to FIELDS does not multiply the (dominant) file-read cost -- the dynamic
window is still strided to stay under the meshio memory-leak ceiling regardless.
"""
import os
import re
import sys
import numpy as np
from scipy.spatial import cKDTree
from matplotlib import pyplot as plt
from darts.tools.vtk_io import read_vtk
from main import read_pvd

# result folder: first command-line argument, e.g. `python analyze_field.py <folder>`
data_folder = sys.argv[1] if len(sys.argv) > 1 else 'sol_mixed_well_slip_weakening_new_setup_coarse_longerfault.geo'

# ---- field configuration: one dict per field to analyze, all produced from the same VTU reads ----
# FIELD: cell_data name. COMPONENT: None for a scalar cell field (u_y, v_y, p, ...), or a Voigt
# index (0..5) into a tensor field (strain, stress, eff_stress, ... -- 1 = yy). OUT_SUB: per-field
# output subfolder, so each field's report lands in its own <data_folder>/<OUT_SUB>/.
FIELDS = [
    dict(FIELD='eff_stress', COMPONENT=1, UNIT_SCALE=0.1, UNIT='MPa',
         SYMBOL=r'$\sigma^{\mathrm{eff}}_{yy}$', OUT_SUB='eff_stress_report',
         DIVERGING=False, CMAP='viridis'),
    dict(FIELD='u_y', COMPONENT=None, UNIT_SCALE=1000.0, UNIT='mm',
         SYMBOL=r'$u_y$', OUT_SUB='u_y_report',
         DIVERGING=True, CMAP='viridis'),
]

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


def field_of(props, cfg):
    arr = props[cfg['FIELD']][0]
    # scalar cell fields (u_y, v_y, p, porosity, ...) are stored 1D, with no Voigt axis to index;
    # tensor fields (strain, stress, eff_stress, ...) are (N, 6) and need COMPONENT to pick one.
    if cfg['COMPONENT'] is None:
        return arr * cfg['UNIT_SCALE']
    return arr[:, cfg['COMPONENT']] * cfg['UNIT_SCALE']


def color_range(vals, cfg):
    """(vmin, vmax) for maps/contours: symmetric about 0 if DIVERGING else 2-98 percentile."""
    if cfg['DIVERGING']:
        v = np.abs(vals).max()
        return -v, v
    return np.percentile(vals, 2), np.percentile(vals, 98)


def main():
    field_names = sorted(set(cfg['FIELD'] for cfg in FIELDS))  # read once per file, for every field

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

    # ---- 2D maps at onset + offsets (shared color scale, one read per step for all fields) ----
    map_steps = [int(np.argmin(np.abs(times - (t0 + d / 1000.0 / 86400.0))))
                 for d in MAP_OFFSETS_MS if (t0 + d / 1000.0 / 86400.0) <= times.max()]
    map_cache = {cfg['FIELD']: [] for cfg in FIELDS}
    allvals = {cfg['FIELD']: [] for cfg in FIELDS}
    map_xd = []
    for j in map_steps:
        c, p, _, _ = read_vtk(os.path.join(data_folder, files[j]), field_names)
        depth = MESH_TOP - c[:, 1]
        sel = (np.abs(c[:, 0]) < MAP_HALF) & (np.abs(depth - RES_DEPTH) < MAP_HALF)
        map_xd.append((c[sel, 0], depth[sel]))
        for cfg in FIELDS:
            val = field_of(p, cfg)[sel]
            map_cache[cfg['FIELD']].append(val)
            allvals[cfg['FIELD']].append(val)

    # ---- strided time window (one read per step for all fields) ----
    idx_all = np.arange(i0, len(files))
    stride = max(1, len(idx_all) // STRIDE_TARGET)
    tidx = idx_all[::stride]
    t_ms = np.array([ms(i) for i in tidx])
    print('time analysis: %d reads (stride %d), steps %d..%d'
          % (len(tidx), stride, step_of(files[tidx[0]]), step_of(files[tidx[-1]])))

    line_pts = np.column_stack([np.zeros_like(Y_LINE), Y_LINE, np.full_like(Y_LINE, 250.0)])
    probe_pts = np.array([[px, py, 250.0] for px, py, _ in PROBES])
    depth_line = MESH_TOP - Y_LINE

    v_line = {cfg['FIELD']: np.zeros((Y_LINE.size, tidx.size)) for cfg in FIELDS}
    v_probe = {cfg['FIELD']: np.zeros((len(PROBES), tidx.size)) for cfg in FIELDS}
    p05 = {cfg['FIELD']: np.zeros(tidx.size) for cfg in FIELDS}
    p50 = {cfg['FIELD']: np.zeros(tidx.size) for cfg in FIELDS}
    p95 = {cfg['FIELD']: np.zeros(tidx.size) for cfg in FIELDS}
    vmn = {cfg['FIELD']: np.zeros(tidx.size) for cfg in FIELDS}
    vmx = {cfg['FIELD']: np.zeros(tidx.size) for cfg in FIELDS}
    peak = {cfg['FIELD']: (None, 0.0, 0.0, 0) for cfg in FIELDS}

    for k, i in enumerate(tidx):
        c, p, _, _ = read_vtk(os.path.join(data_folder, files[i]), field_names)
        tree = cKDTree(c)
        line_idx = tree.query(line_pts)[1]
        probe_idx = tree.query(probe_pts)[1]
        depth = MESH_TOP - c[:, 1]
        nf = (np.abs(c[:, 0]) < NEARFAULT_X) & (np.abs(depth - RES_DEPTH) < NEARFAULT_DY)
        for cfg in FIELDS:
            fname = cfg['FIELD']
            val = field_of(p, cfg)
            v_line[fname][:, k] = val[line_idx]
            v_probe[fname][:, k] = val[probe_idx]
            e = val[nf]
            p05[fname][k], p50[fname][k], p95[fname][k] = np.percentile(e, [5, 50, 95])
            vmn[fname][k], vmx[fname][k] = e.min(), e.max()
            if np.abs(e).max() > peak[fname][1]:
                peak[fname] = (e.copy(), np.abs(e).max(), t_ms[k], step_of(files[i]))
        del c, p, tree

    # ---- per-field figures and report ----
    for cfg in FIELDS:
        fname, symbol, unit = cfg['FIELD'], cfg['SYMBOL'], cfg['UNIT']
        cmap = 'seismic' if cfg['DIVERGING'] else cfg['CMAP']
        out_dir = os.path.join(data_folder, cfg['OUT_SUB'])
        os.makedirs(out_dir, exist_ok=True)

        vmin, vmax = color_range(np.concatenate(allvals[fname]), cfg)
        levels = np.linspace(vmin, vmax, 41)

        fig, axes = plt.subplots(2, 2, figsize=(13, 11), sharex=True, sharey=True)
        for ax, j, (x, d), e in zip(axes.ravel(), map_steps, map_xd, map_cache[fname]):
            cs = ax.tricontourf(x, d, np.clip(e, vmin, vmax), levels=levels, cmap=cmap, extend='both')
            ax.set_title('+%.0f ms (step %d)' % (ms(j), step_of(files[j])))
            ax.set_xlabel('x, m'); ax.set_ylabel('depth, m')
            fig.colorbar(cs, ax=ax, label='%s, %s' % (symbol, unit))
        axes[0, 0].invert_yaxis()  # once only: axes share y, so per-axis inverts would cancel out
        fig.suptitle('%s around the fault (x=0) during rupture\n%s' % (symbol, refcap))
        fig.tight_layout(); fig.savefig(os.path.join(out_dir, 'maps.png'), dpi=140); plt.close(fig)
        print('wrote %s/maps.png for steps' % cfg['OUT_SUB'], [step_of(files[j]) for j in map_steps])

        # time-depth contour on the fault
        lvmin, lvmax = color_range(v_line[fname].ravel(), cfg)
        fig, ax = plt.subplots(figsize=(10, 7))
        cs = ax.pcolormesh(t_ms, depth_line, np.clip(v_line[fname], lvmin, lvmax),
                           cmap=cmap, vmin=lvmin, vmax=lvmax, shading='auto')
        ax.invert_yaxis(); ax.set_xlabel('time since onset $t_0$, ms'); ax.set_ylabel('depth, m')
        ax.set_title('%s on the fault (x=0) vs time and depth' % symbol)
        fig.colorbar(cs, ax=ax, label='%s, %s' % (symbol, unit))
        fig.text(0.5, 0.005, refcap, ha='center', fontsize=8)
        fig.tight_layout(rect=[0, 0.03, 1, 1]); fig.savefig(os.path.join(out_dir, 'time_depth.png'), dpi=140); plt.close(fig)
        print('wrote %s/time_depth.png' % cfg['OUT_SUB'])

        # probe time-series
        fig, ax = plt.subplots(figsize=(10, 6))
        for r, (_, _, lbl) in enumerate(PROBES):
            ax.plot(t_ms, v_probe[fname][r], lw=1.2, label=lbl)
        ax.set_xlabel('time since onset $t_0$, ms'); ax.set_ylabel('%s, %s' % (symbol, unit))
        ax.set_title('%s time-series at probe points' % symbol); ax.legend(fontsize=9); ax.grid(alpha=0.3)
        fig.text(0.5, 0.005, refcap, ha='center', fontsize=8)
        fig.tight_layout(rect=[0, 0.03, 1, 1]); fig.savefig(os.path.join(out_dir, 'probes.png'), dpi=140); plt.close(fig)
        print('wrote %s/probes.png' % cfg['OUT_SUB'])

        # near-fault distribution vs time
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.fill_between(t_ms, p05[fname], p95[fname], alpha=0.25, color='b', label='5-95 pct')
        ax.plot(t_ms, p50[fname], 'b-', lw=1.5, label='median')
        ax.plot(t_ms, vmx[fname], 'r--', lw=1, label='max'); ax.plot(t_ms, vmn[fname], 'g--', lw=1, label='min')
        ax.set_xlabel('time since onset $t_0$, ms'); ax.set_ylabel('%s, %s' % (symbol, unit))
        ax.set_title('Near-fault %s distribution vs time (|x|<%g m, |depth-%g|<%g m)'
                     % (symbol, NEARFAULT_X, RES_DEPTH, NEARFAULT_DY))
        ax.legend(fontsize=9); ax.grid(alpha=0.3)
        fig.text(0.5, 0.005, refcap, ha='center', fontsize=8)
        fig.tight_layout(rect=[0, 0.03, 1, 1]); fig.savefig(os.path.join(out_dir, 'stats.png'), dpi=140); plt.close(fig)
        print('wrote %s/stats.png' % cfg['OUT_SUB'])

        # histogram at peak
        pk = peak[fname]
        fig, ax = plt.subplots(figsize=(9, 5))
        ax.hist(pk[0], bins=60, color='slateblue', alpha=0.85)
        ax.set_xlabel('%s, %s' % (symbol, unit)); ax.set_ylabel('near-fault cell count')
        ax.set_title('Near-fault %s histogram at peak (+%.1f ms, step %d)' % (symbol, pk[2], pk[3]))
        ax.grid(alpha=0.3)
        fig.text(0.5, 0.005, refcap, ha='center', fontsize=8)
        fig.tight_layout(rect=[0, 0.03, 1, 1]); fig.savefig(os.path.join(out_dir, 'hist.png'), dpi=140); plt.close(fig)
        print('wrote %s/hist.png' % cfg['OUT_SUB'])

        with open(os.path.join(out_dir, 'stats.txt'), 'w') as f:
            f.write('field %s comp %s unit %s\n' % (fname, cfg['COMPONENT'], unit))
            f.write('onset_step %d  t0_days %.9f  t0_s %.3f\n' % (i0, t0_d, t0_s))
            f.write('time_window_ms %.3f..%.3f  n_reads %d  stride %d\n'
                    % (t_ms[0], t_ms[-1], tidx.size, stride))
            f.write('near_fault_peak_abs %.4e %s at +%.2f ms (step %d)\n' % (pk[1], unit, pk[2], pk[3]))
            f.write('near_fault final median %.4e  p05 %.4e  p95 %.4e  min %.4e  max %.4e (%s)\n'
                    % (p50[fname][-1], p05[fname][-1], p95[fname][-1], vmn[fname][-1], vmx[fname][-1], unit))
        print('wrote %s/stats.txt' % cfg['OUT_SUB'])


if __name__ == '__main__':
    main()
