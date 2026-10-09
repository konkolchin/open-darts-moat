"""Seismic moment / moment magnitude from the VTK output, purely in post-processing.

Everything needed is already written by the simulation, so no re-run is required:

  slip   D_i  : solution_fault<N>.vtu, cell_data 'g_local' -- shear slip is the tangential part,
                sqrt(g_local[1]^2 + g_local[2]^2) (component 0 is the normal/opening component;
                this matches the slip_norm used by FrictionModel::SLIP_DEPENDENT in contact.cpp);
  area   A_i  : the fault quads' own corner coordinates in the same file;
  modulus G   : solution<N>.vtu, cell_data 'E' and 'poisson' -> G = E / (2(1+nu)), in bars.

    M0 = sum_i G * A_i * D_i          [N m]
    Mw = (2/3) * (log10(M0) - 9.1)

CAVEAT on the area: this is a 2D plane-strain-style model extruded 500 m in z, so A_i is the fault
patch area *within that slab*. M0 therefore scales linearly with the arbitrary slab thickness -- it
is meaningful for comparing runs on the same mesh, not as an absolute event size.
"""
import os
import sys
import numpy as np
import meshio

BAR_TO_PA = 1.0e5
SLIP_EPS = 1.0e-5      # m; cells below this are treated as not ruptured (for the area report)


def quad_areas(points, conn):
    """Area of each quad, split into two triangles (handles the non-planar case too)."""
    q = points[conn]
    a = 0.5 * np.linalg.norm(np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]), axis=1)
    b = 0.5 * np.linalg.norm(np.cross(q[:, 2] - q[:, 0], q[:, 3] - q[:, 0]), axis=1)
    return a + b


def shear_modulus_pa(folder, step):
    """G from the volume output at the given step, in Pa (E/poisson are stored in bars)."""
    m = meshio.read(os.path.join(folder, 'solution%d.vtu' % step))
    geom = next(iter(m.cells_dict))
    E = m.cell_data_dict['E'][geom]
    nu = m.cell_data_dict['poisson'][geom]
    return (E / (2.0 * (1.0 + nu))) * BAR_TO_PA          # per matrix cell


def seismic_moment(folder, step, G_pa):
    """(M0 [N m], Mw, ruptured area [m2], mean slip [m], max slip [m]) at one reporting step."""
    m = meshio.read(os.path.join(folder, 'solution_fault%d.vtu' % step))
    geom, conn = next(iter(m.cells_dict.items()))
    A = quad_areas(m.points, conn)
    g = m.cell_data_dict['g_local'][geom]
    D = np.sqrt(g[:, 1] ** 2 + g[:, 2] ** 2)             # tangential (shear) slip magnitude
    M0 = float(np.sum(G_pa * A * D))
    ruptured = D > SLIP_EPS
    Mw = (2.0 / 3.0) * (np.log10(M0) - 9.1) if M0 > 0 else float('nan')
    mean_slip = float(D[ruptured].mean()) if ruptured.any() else 0.0
    return M0, Mw, float(A[ruptured].sum()), mean_slip, float(D.max())


def last_step(folder):
    n = 0
    while os.path.exists(os.path.join(folder, 'solution_fault%d.vtu' % (n + 1))):
        n += 1
    return n


if __name__ == '__main__':
    folders = sys.argv[1:] or [
        'sol_mixed_well_slip_weakening_new_setup_coarse.geo',
        'sol_mixed_well_slip_weakening_new_setup_coarse.geo_PREV_nograv',
        'sol_mixed_well_slip_weakening_new_setup_coarse_longerfault.geo_PREV',
    ]
    print('%-52s %-6s %-11s %-6s %-12s %-11s %s'
          % ('run', 'step', 'M0 (N m)', 'Mw', 'rupt. area', 'mean slip', 'max slip'))
    print('-' * 118)
    for f in folders:
        if not os.path.isdir(f):
            print('%-52s  (folder not found)' % f)
            continue
        s = last_step(f)
        # G is uniform here, but take it per-run from the output rather than hard-coding 65000 bars
        G = shear_modulus_pa(f, s)
        M0, Mw, area, mean_slip, max_slip = seismic_moment(f, s, float(np.mean(G)))
        print('%-52s %-6d %-11.4g %-6.2f %-12.4g %-11.4g %.4g'
              % (f[:52], s, M0, Mw, area, mean_slip, max_slip))
