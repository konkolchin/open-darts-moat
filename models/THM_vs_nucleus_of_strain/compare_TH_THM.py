"""
Compare the TH run (main_TH.run_TH) of a case with its THM run (main.run): cell pressure and temperature
at every reported step and the well BHP/BHT time series.

The two discretizers may number the cells differently, so cells are matched by their centres.
"""
import os
import re
import numpy as np
import meshio
import pandas as pd
from scipy.spatial import cKDTree

from main_TH import get_output_directory_TH
from set_case import get_case_output_directory, set_input_data

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def read_pvd(folder):
    """{step: time [days]} of solution<step>.vtu listed in solution.pvd."""
    with open(os.path.join(folder, 'solution.pvd')) as f:
        return {int(step): float(t) for t, step in
                re.findall(r'timestep="([^"]+)"[^>]*file="solution(\d+)\.vtu"', f.read())}


def read_cells(fname, props=('pressure', 'temperature')):
    """Cell centres (mean of the nodes) and cell data of the 3D cells of a vtu file."""
    mesh = meshio.read(fname)
    centres, data = [], {p: [] for p in props}
    for i, block in enumerate(mesh.cells):
        if block.type not in ('hexahedron', 'tetra', 'wedge', 'pyramid'):
            continue
        centres.append(mesh.points[block.data].mean(axis=1))
        for p in props:
            data[p].append(np.asarray(mesh.cell_data[p][i]).ravel())
    return np.vstack(centres), {p: np.concatenate(v) for p, v in data.items()}


def cell_map(c_from, c_to):
    """Index into c_from for every cell of c_to."""
    dist, idx = cKDTree(c_from).query(c_to)
    assert dist.max() < 1e-3 * np.ptp(c_to, axis=0).max(), 'the meshes of the two runs differ'
    return idx


def compare(case='thm_rect_17x17x15', out_dir=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    idata = set_input_data(case)
    thm_dir = os.path.join(BASE_DIR, get_case_output_directory(case))
    th_dir = os.path.join(BASE_DIR, get_output_directory_TH(case))
    out_dir = out_dir or os.path.join(th_dir, 'compare_TH_THM')
    os.makedirs(out_dir, exist_ok=True)
    print('THM:', thm_dir, '\nTH: ', th_dir)

    t_thm, t_th = read_pvd(thm_dir), read_pvd(th_dir)
    c_thm, _ = read_cells(os.path.join(thm_dir, 'solution0.vtu'))
    c_th, _ = read_cells(os.path.join(th_dir, 'solution0.vtu'))
    idx = cell_map(c_th, c_thm)  # TH values in THM cell order

    o = idata.other
    rsv = ((c_thm[:, 2] >= o.rsv_top) & (c_thm[:, 2] <= o.rsv_bottom)
           & (np.abs(c_thm[:, 0]) <= o.rsv_xy) & (np.abs(c_thm[:, 1]) <= o.rsv_xy))

    rows = []
    fields = {}
    for step in sorted(set(t_thm) & set(t_th)):
        if step > 0 and abs(t_thm[step] - t_th[step]) > 1e-6:
            print('[WARN] step %d: THM t=%g, TH t=%g days' % (step, t_thm[step], t_th[step]))
        _, thm = read_cells(os.path.join(thm_dir, 'solution%d.vtu' % step))
        _, th = read_cells(os.path.join(th_dir, 'solution%d.vtu' % step))
        row = {'step': step, 'time_days': t_thm[step]}
        for p in ('pressure', 'temperature'):
            a, b = thm[p], th[p][idx]
            fields.setdefault(p, {})[step] = (a, b)
            d = b - a
            row['max|d%s|' % p[0]] = np.abs(d).max()
            row['max|d%s|_rsv' % p[0]] = np.abs(d[rsv]).max()
            ref0 = fields[p][0][0]
            change = np.abs(a - ref0).max()
            row['max|%s-%s0|_THM' % (p[0], p[0])] = change
        rows.append(row)
    table = pd.DataFrame(rows)
    pd.set_option('display.width', 200)
    print(table.to_string(index=False, float_format=lambda x: '%.4g' % x))
    table.to_csv(os.path.join(out_dir, 'field_differences.csv'), index=False)

    # well time series
    w_thm = pd.DataFrame(pd.read_pickle(os.path.join(thm_dir, 'well_time_data.pkl')))
    w_th = pd.DataFrame(pd.read_pickle(os.path.join(th_dir, 'well_time_data.pkl')))
    # the first THM row belongs to the equilibration step (t = 1e8 days)
    w_thm = w_thm[w_thm['time'] < 1e7].reset_index(drop=True)
    keys = [k for k in w_th.columns if re.fullmatch(r'well_\w+_(BHP|BHT)', k) and k in w_thm.columns]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for k in keys:
        ax = axes[0] if k.endswith('BHP') else axes[1]
        line, = ax.plot(w_thm['time'] / 365.25, w_thm[k], label=k[5:] + ' THM')
        ax.plot(w_th['time'] / 365.25, w_th[k], '--', color=line.get_color(), label=k[5:] + ' TH')
        common = np.intersect1d(np.round(w_thm['time'], 6), np.round(w_th['time'], 6))
        a = w_thm.set_index(np.round(w_thm['time'], 6)).loc[common, k]
        b = w_th.set_index(np.round(w_th['time'], 6)).loc[common, k]
        if len(common):
            print('%-16s max |TH - THM| over %d common times: %.4g' % (k, len(common), np.abs(b - a).max()))
    axes[0].set(xlabel='years', ylabel='BHP [bar]')
    axes[1].set(xlabel='years', ylabel='BHT [K, relative]')
    for ax in axes:
        ax.grid(True, ls='--', alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, 'wells_TH_vs_THM.png'), dpi=150)
    plt.close(fig)

    # profiles along the doublet line: the row of cells closest to y = 0 at the mid-reservoir depth
    z_mid = 0.5 * (o.rsv_top + o.rsv_bottom)
    line_cells = np.flatnonzero((np.abs(c_thm[:, 1] - c_thm[np.argmin(np.abs(c_thm[:, 1])), 1]) < 1e-6)
                                & (np.abs(c_thm[:, 2] - c_thm[np.argmin(np.abs(c_thm[:, 2] - z_mid)), 2]) < 1e-6))
    line_cells = line_cells[np.argsort(c_thm[line_cells, 0])]
    steps = sorted(fields['pressure'])
    show = sorted(set([steps[min(len(steps) - 1, k)] for k in (1, len(steps) // 4, len(steps) // 2, len(steps) - 1)]))
    fig, axes = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
    for ax, p in zip(axes, ('pressure', 'temperature')):
        for step in show:
            a, b = fields[p][step]
            line, = ax.plot(c_thm[line_cells, 0], a[line_cells], label='THM t=%.2f y' % (t_thm[step] / 365.25))
            ax.plot(c_thm[line_cells, 0], b[line_cells], '--', color=line.get_color(), label='TH')
        ax.set(ylabel=p, xlim=(-3 * o.rsv_xy, 3 * o.rsv_xy))
        ax.grid(True, ls='--', alpha=0.3)
        ax.legend(fontsize=7, ncol=2)
    axes[-1].set_xlabel('x [m] (y = %.0f m, z = %.0f m)' % (c_thm[line_cells[0], 1], c_thm[line_cells[0], 2]))
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, 'profiles_TH_vs_THM.png'), dpi=150)
    plt.close(fig)
    print('plots and table in', out_dir)
    return table


if __name__ == '__main__':
    import sys
    compare(*(sys.argv[1:2] or ['thm_rect_17x17x15']))
