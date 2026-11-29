"""Mesh convergence of the fault result: homog_k0 / heter_k0, 2D and 3D, on the 400 m mesh against the
refined meshes (2D *_lc200, *_lc100; 3D *_lc200_y250 with 250 m y layers over y 4 to 6 km). mesh_lc is
the far-field size; the fault trace is meshed at 0.1 lc.

For each case, against time: the FSP maximum, the share of fault area over the criterion and the fault
temperature change minimum, from fault*.vtu recomputed with fault.fault_stability (friction 0.6, no
cohesion). Cases without fault120.vtu (60 years) are skipped. Prints a table at 60 years and the first
time over the criterion.

Writes results/mesh_refinement_2d.png and results/mesh_refinement_3d.png.
"""
import os
import sys

import matplotlib.pyplot as plt
import meshio
import numpy as np

MODEL = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, MODEL)
import fault  # noqa: E402

RES = os.path.join(MODEL, 'results')
FAMILIES = {'2d': ['homog_k0_2D', 'heter_k0_2D'], '3d': ['homog_k0', 'heter_k0']}
# the 3D refined case also has 250 m y layers over y 4 to 6 km (refine_mesh_along_strike)
LCS = {'lc 400 m': '', 'lc 200 m': '_lc200', 'lc 100 m': '_lc100', 'lc 200 m, y 250 m': '_lc200_y250'}
LC_STYLE = {'lc 400 m': dict(color='#8A94A6', lw=2.0), 'lc 200 m': dict(color='#1D4E89', lw=2.0),
            'lc 100 m': dict(color='#D64545', lw=2.0, ls='--'), 'lc 200 m, y 250 m': dict(color='#D64545', lw=2.0, ls='--')}


def fault_series(case):
    """FSP max, area share over the criterion [%] and fault dT min [K] at every fault*.vtu of a case."""
    folder = os.path.join(RES, 'single_phase_thermal_doublet_' + case)
    steps = sorted(int(f[5:-4]) for f in os.listdir(folder) if f.startswith('fault') and f.endswith('.vtu'))
    out = {'t': [], 'fsp': [], 'area': [], 'dT': [], 'mcc': []}
    T0 = None
    for k in steps:
        m = meshio.read(os.path.join(folder, 'fault%d.vtu' % k))
        g = lambda n: np.concatenate(m.cell_data[n])  # noqa: E731
        s = fault.fault_stability(g('traction'), g('normal'), g('pressure'), friction=0.6)
        A = np.concatenate([fault.polygon_areas_normals(m.points[c.data])[0] for c in m.cells])
        T = g('temperature')
        T0 = T if T0 is None else T0
        out['t'].append(k / 2.)  # fault output every half year
        out['fsp'].append(np.nanmax(s['FSP']))
        out['mcc'].append(s['mcc'].max())
        out['area'].append(100. * (A * s['slip']).sum() / A.sum())
        out['dT'].append((T - T0).min())
    out = {k: np.array(v) for k, v in out.items()}
    out['n_faces'] = len(A)
    return out


def first_slip(d):
    i = np.flatnonzero(d['area'] > 0)
    return d['t'][i[0]] if len(i) else np.nan


for dim, cases in FAMILIES.items():
    fig, axes = plt.subplots(len(cases), 3, figsize=(15, 4.2 * len(cases)), constrained_layout=True)
    print('==== %s: at 60 years' % dim)
    print('%-22s %6s %7s %8s %9s %10s %8s' % ('case', 'faces', 'FSPmax', 'mcc max', 'area [%]', 'dT min [K]', '1st slip'))
    for row, base in zip(axes, cases):
        for lc, suffix in LCS.items():
            case = base + suffix
            if not os.path.isfile(os.path.join(RES, 'single_phase_thermal_doublet_' + case, 'fault120.vtu')):
                continue  # not run, or not finished
            d = fault_series(case)
            print('%-22s %6d %7.3f %+8.1f %9.2f %10.2f %8.1f' % (case, d['n_faces'], d['fsp'][-1], d['mcc'][-1], d['area'][-1],
                                                                 d['dT'][-1], first_slip(d)))
            label = '%s (%d fault faces)' % (lc, d['n_faces'])
            row[0].plot(d['t'], d['fsp'], label=label, **LC_STYLE[lc])
            row[1].plot(d['t'], d['area'], label=label, **LC_STYLE[lc])
            row[2].plot(d['t'], d['dT'], label=label, **LC_STYLE[lc])
        row[0].axhline(0.6, color='k', lw=0.8, ls=':')
        for ax, ylab in zip(row, ('FSP max', 'area over the criterion [%]', 'fault dT min [K]')):
            ax.set_title(base)
            ax.set_xlabel('time [years]')
            ax.set_ylabel(ylab)
            ax.grid(alpha=0.3)
        row[0].legend(frameon=False)
    out = os.path.join(RES, 'mesh_refinement_%s.png' % dim)
    fig.savefig(out, dpi=130)
    print('->', out)
