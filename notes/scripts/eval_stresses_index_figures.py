"""Figures for notes/eval_stresses_fault_faces.md (python notes/scripts/eval_stresses_index_figures.py ...).

usage: python stress_index_figures.py <stress_index_hm.npz> <lab_old_top_point.csv> <lab_new_top_point.csv> <out_dir>
"""
import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch

npz, lab_old, lab_new, out = sys.argv[1:5]
os.makedirs(out, exist_ok=True)
D = np.load(npz)
C_OLD, C_NEW, C_FAULT = '#c0392b', '#1f77b4', '#7f7f7f'
plt.rcParams.update({'font.size': 10})


# 1. schematic: one fault-adjacent cell, its faces, engine connections and stress_approx slices
def schematic():
    fig, ax = plt.subplots(figsize=(11, 4.6))
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 5.2)
    ax.axis('off')

    def box(x, y, w, h, txt, fc, ec='k', fs=9, ls='-'):
        ax.add_patch(Rectangle((x, y), w, h, fc=fc, ec=ec, lw=1.2, ls=ls))
        ax.text(x + w / 2, y + h / 2, txt, ha='center', va='center', fontsize=fs)

    # adjacency faces of cell i
    ax.text(0.1, 4.75, 'adj faces of cell i\n(adj_matrix)', fontsize=9, va='center')
    faces = ['MAT_MAT', 'MAT_MAT', 'MAT_FRAC', 'MAT_MAT', 'MAT_BOUND']
    for k, f in enumerate(faces):
        box(2.0 + k * 1.15, 4.4, 1.1, 0.7, 'f%d\n%s' % (k, f), '#f2d7d5' if f == 'MAT_FRAC' else '#eaf2f8', fs=8)

    # engine connections (block_m == i)
    ax.text(0.1, 3.25, 'engine connections\n(block_m == i)', fontsize=9, va='center')
    conns = [('f0', '#eaf2f8'), ('f1', '#eaf2f8'), ('f2 traction\n-> m2', '#f2d7d5'), ('f2 flow\n-> f', '#f2d7d5'),
             ('f3', '#eaf2f8'), ('f4', '#eaf2f8')]
    for k, (t, c) in enumerate(conns):
        box(2.0 + k * 0.96, 2.9, 0.92, 0.7, t, c, fs=7.5)
    for k_face, k_conn in [(0, 0), (1, 1), (2, 2), (2, 3), (3, 4), (4, 5)]:
        ax.add_patch(FancyArrowPatch((2.55 + k_face * 1.15, 4.4), (2.46 + k_conn * 0.96, 3.6),
                                     arrowstyle='-|>', mutation_scale=8, color='#555', lw=0.8))

    # stress_approx slices
    ax.text(0.1, 1.45, 'stress_approx\n(18 values per face)', fontsize=9, va='center')
    x0 = 2.0
    box(x0, 1.1, 1.6, 0.7, 'cells < i\n(fault faces left out)', '#eeeeee', fs=7.5)
    box(x0 + 1.6, 1.1, 4.0, 0.7, 'slice of cell i: 4 faces (f0 f1 f3 f4)', '#d6eaf8', fs=8.5)
    box(x0 + 5.6, 1.1, 1.6, 0.7, 'cell i+1 ...', '#eeeeee', fs=7.5)
    # fixed start
    ax.annotate('', xy=(x0 + 1.6, 1.08), xytext=(x0 + 1.6, 0.45),
                arrowprops=dict(arrowstyle='-|>', color=C_NEW, lw=2))
    ax.text(x0 + 1.6, 0.25, 'fixed: 18 * face_offset[i]', color=C_NEW, ha='center', fontsize=9)
    # old start (shifted by the fault faces of the cells before i)
    ax.annotate('', xy=(x0 + 2.6, 1.08), xytext=(x0 + 3.4, 0.62),
                arrowprops=dict(arrowstyle='-|>', color=C_OLD, lw=2))
    ax.text(x0 + 4.9, 0.25, 'old: 18 * adj_matrix_offset[i]\n(+1 face per earlier fault face)', color=C_OLD,
            ha='center', fontsize=9)

    ax.text(9.25, 3.75, 'old: counter = 6\n(both f2 connections,\nstride 3*6 per component)',
            color=C_OLD, fontsize=9, va='center')
    ax.text(9.25, 2.35, 'fixed: f2 skipped,\ncounter = 4', color=C_NEW, fontsize=9, va='center')
    fig.tight_layout()
    fig.savefig(os.path.join(out, 'eval_stresses_layout.png'), dpi=150)
    plt.close(fig)


# 2. per-cell offset shift and the read past the end
def offsets():
    off, face_off = D['off'], D['face_off']
    n = len(off) - 1
    shift = off[:n] - face_off[:n]
    frac = D['frac_cells']
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    ax[0].step(np.arange(n), shift, where='post', color=C_OLD)
    ax[0].plot(frac, shift[frac], '.', color=C_FAULT, ms=4, label='fault-adjacent cells (%d)' % len(frac))
    ax[0].set_xlabel('matrix cell i')
    ax[0].set_ylabel('adj_matrix_offset[i] - face_offset[i]\n[faces]')
    ax[0].set_title('start of the stress slice: old - fixed')
    ax[0].legend(loc='upper left', fontsize=8)
    ax[0].grid(alpha=0.3)

    # last index read per cell (old indexing) vs array size
    cnt = D['cnt_old']
    end_old = 18 * off[:n] + 18 * cnt
    end_new = 18 * face_off[1:n + 1]
    k = np.arange(n - 300, n)
    ax[1].plot(k, end_new[k], color=C_NEW, label='fixed')
    ax[1].plot(k, end_old[k], color=C_OLD, label='old')
    ax[1].axhline(int(D['n_sa']), color='k', ls='--', lw=1, label='len(stress_approx) = %d' % int(D['n_sa']))
    ax[1].set_xlabel('matrix cell i (last 300)')
    ax[1].set_ylabel('end of the slice read')
    ax[1].set_title('old indexing reads past the end (%d cells)' % int(D['oob_old'].sum()))
    ax[1].legend(fontsize=8)
    ax[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(out, 'eval_stresses_offsets.png'), dpi=150)
    plt.close(fig)


# 3. equilibrium total stress, old vs fixed indexing (heter 1-layer HM, x-z section)
def stress_maps():
    cen, s_new, s_old = D['cen'], D['s_new'], D['s_old']
    frac = D['frac_cells']
    comps = [(2, 'sigma_zz'), (0, 'sigma_xx')]
    fig, ax = plt.subplots(2, 3, figsize=(13, 7.5), sharex=True, sharey=True)
    for r, (c, name) in enumerate(comps):
        vmin, vmax = np.nanpercentile(s_new[:, c], [1, 99])
        for col, (vals, title) in enumerate([(s_new[:, c], 'fixed'), (s_old[:, c], 'old indexing')]):
            sc = ax[r, col].scatter(cen[:, 0], cen[:, 2], c=vals, s=4, cmap='viridis', vmin=vmin, vmax=vmax)
            ax[r, col].set_title('%s, %s [bar]' % (name, title))
            fig.colorbar(sc, ax=ax[r, col], shrink=0.85)
        diff = np.abs(s_old[:, c] - s_new[:, c])
        sc = ax[r, 2].scatter(cen[:, 0], cen[:, 2], c=diff, s=4, cmap='magma_r',
                              vmin=0, vmax=np.nanpercentile(diff, 99))
        ax[r, 2].scatter(cen[np.isnan(diff), 0], cen[np.isnan(diff), 2], s=10, c='cyan', label='read past the end')
        ax[r, 2].plot(cen[frac, 0], cen[frac, 2], '.', color='w', ms=2, label='fault-adjacent')
        ax[r, 2].set_title('|old - fixed| [bar]')
        fig.colorbar(sc, ax=ax[r, 2], shrink=0.85)
        if r == 0:
            ax[r, 2].legend(fontsize=7, loc='lower left')
    for a in ax[-1]:
        a.set_xlabel('x [m]')
    for a in ax[:, 0]:
        a.set_ylabel('z [m]')
        a.invert_yaxis()
    fig.suptitle('heter_1layer_biot09_hm_contact, equilibrium state, total stress (compression > 0)')
    fig.tight_layout()
    fig.savefig(os.path.join(out, 'eval_stresses_maps.png'), dpi=150)
    plt.close(fig)


# 4. lab case: top-point stresses over the loading, old vs fixed
def lab():
    a, b = pd.read_csv(lab_old), pd.read_csv(lab_new)
    step = np.arange(len(a))
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    for col, ls in [('total_stress_zz[MPa]', '-'), ('total_stress_xx[MPa]', '--')]:
        ax[0].plot(step, a[col], ls, color=C_OLD, label='old ' + col.split('[')[0])
        ax[0].plot(step, b[col], ls, color=C_NEW, label='fixed ' + col.split('[')[0])
    ax[0].set_xlabel('load step')
    ax[0].set_ylabel('MPa')
    ax[0].set_title('top point, cell-centred total stress\n(axial load along z)')
    ax[0].legend(fontsize=8)
    ax[0].grid(alpha=0.3)
    ax[1].plot(step, b['Stress_shear_traction[MPa]'], 'k-', lw=2, label='from fault tractions (unchanged)')
    ax[1].plot(step, a['Stress_shear[MPa]'], color=C_OLD, label='from cell stress, old')
    ax[1].plot(step, b['Stress_shear[MPa]'], color=C_NEW, label='from cell stress, fixed')
    ax[1].set_xlabel('load step')
    ax[1].set_ylabel('MPa')
    ax[1].set_title('fault shear stress at the top point')
    ax[1].legend(fontsize=8)
    ax[1].grid(alpha=0.3)
    fig.suptitle('lab_uniform sawcut_resol_11 (mech_discretizer, contact)')
    fig.tight_layout()
    fig.savefig(os.path.join(out, 'eval_stresses_lab.png'), dpi=150)
    plt.close(fig)


schematic()
offsets()
stress_maps()
lab()

# 256-colour palette: keeps the scatter maps under the 500 KB limit of the pre-commit large-file check
from PIL import Image
for name in ('layout', 'offsets', 'maps', 'lab'):
    f = os.path.join(out, 'eval_stresses_%s.png' % name)
    Image.open(f).convert('RGB').quantize(colors=256, method=Image.Quantize.MEDIANCUT).save(f, optimize=True)
print('written to', out)
