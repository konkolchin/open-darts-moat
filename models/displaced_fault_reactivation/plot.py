import numpy as np
import os
from main import read_vtk
from scipy.spatial import cKDTree
from matplotlib import pyplot as plt

vtk_directory = 'sol_mixed_well_slip_weakening_new_setup_coarse_longer.geo'
prop_names = ['strain', 'strain_rate', 'v_y', 'u_y', 'v_x', 'u_x']

# DAS gauge length (m): the kinematic strain eps_yy = d(u_y)/dy is evaluated as a centered
# finite difference over this length along the fiber, mimicking a real DAS interrogator and
# giving a controlled spatial resolution instead of the mesh-dependent nearest-neighbor staircase.
das_gauge_length = 10.0

# Horizontal positions (x, m) of the vertical fibers to sample. Each is written into its own
# subfolder plots/x<offset>/. x=0 is on the fault; larger offsets sit progressively further away.

well_offsets = [250.0, 500.0] # 2 vertical lines, X coordinates here

# Depths (y, m) of the horizontal fibers to sample. Each is written into its own subfolder
# plots/y<depth>/. The mesh top (surface) is at y=2250 m; 2240 m is 10 m below it.
mesh_top = 2250.0
horizontal_depths = [mesh_top - 10.0] # DAS on the surface (buried at 10 m depth)
horizontal_depths = [] # don't plot horiz lines 

output_directory = os.path.join(vtk_directory, 'plots')
os.makedirs(output_directory, exist_ok=True)


def das_strain(signal, coord, gauge_length):
    """Kinematic axial strain d(signal)/d(coord) via a centered difference over gauge_length.

    coord is assumed uniformly spaced (may be descending); edges are filled with the nearest
    valid gauge value. This is the strain a DAS fiber of the given gauge length would report.
    """
    signal = np.asarray(signal, dtype=float)
    coord = np.asarray(coord, dtype=float)
    dcoord = abs(coord[1] - coord[0])
    half = max(1, int(round(0.5 * gauge_length / dcoord)))
    strain = np.zeros_like(signal)
    if signal.size <= 2 * half:  # gauge longer than the line: single one-sided estimate
        strain[:] = (signal[-1] - signal[0]) / (coord[-1] - coord[0])
        return strain
    strain[half:-half] = (signal[2 * half:] - signal[:-2 * half]) / (coord[2 * half:] - coord[:-2 * half])
    strain[:half] = strain[half]
    strain[-half:] = strain[-half - 1]
    return strain

def add_tstep_range_plot(tstep_plot_dict, name : str, timestep_start : int, timestep_end : int, timestep_stride : int):
    tstep_plot = np.arange(timestep_start, timestep_end, timestep_stride, dtype=np.int32)
    tstep_plot_dict[name] = tstep_plot

tstep_plot_dict = dict()

#add_tstep_range_plot(tstep_plot_dict, name='all_step10', timestep_start = 1, timestep_end = 1500, timestep_stride = 10)
#add_tstep_range_plot(tstep_plot_dict, name='all_step1', timestep_start = 1, timestep_end = 1500, timestep_stride = 1)
#add_tstep_range_plot(tstep_plot_dict, name='before_slip', timestep_start = 1,   timestep_end = 370,  timestep_stride = 1)
# NB: stride>1 is required for wide windows. meshio.read leaks memory across repeated reads, so
# reading more than ~300 VTU files in one run gets the process OS-killed (no Python traceback).
# 650 steps over the ~0.3 s dynamic window is far more than a contour needs anyway.
add_tstep_range_plot(tstep_plot_dict, name='during_slip', timestep_start = 350, timestep_end = 1000,  timestep_stride = 5)
#add_tstep_range_plot(tstep_plot_dict, name='after_slip',  timestep_start = 700, timestep_end = 1500, timestep_stride = 1)
#add_tstep_range_plot(tstep_plot_dict, name='after_slip2',  timestep_start = 1300, timestep_end = 1500, timestep_stride = 1)

def plot_contour(fname_prefix, array_dict, output_folder, points_x=None, points_y=None, layer=0,
                 xlabel='Timestep index'):
    # plot contours XY plane, 1 layer by z
    for arr_name, arr in array_dict.items():
        if len(arr.shape) == 3:
            arr_layer = arr[:, :, layer]
        else:
            arr_layer = arr
        if points_x is None or points_y is None:
            cs = plt.contourf(arr_layer, levels=10)
        else:
            # Render the (time x coordinate) field as an image. The fiber samples lie on a regular
            # grid, so pcolormesh is the correct primitive: it is orders of magnitude faster and far
            # lighter on memory than scattering one marker per grid point (which OOM-killed the run).
            cs = plt.pcolormesh(points_x, points_y, arr_layer, cmap='plasma', shading='auto')
        plt.colorbar(cs)
        #plt.gca().set_aspect('equal')
        #plt.tight_layout()
        plt.xlabel(xlabel)
        plt.ylabel('Coordinate(m)')
        plt.title(arr_name)
        plt.savefig(os.path.join(output_folder, fname_prefix + arr_name + '.png'))
        plt.close()

def plot_strain(tstep_plot_name, tstep_plot, well_offsets=(0.0,)):
    """Sample the DAS quantities along one or more vertical fibers (at x = each value in
    well_offsets, m) and write time-vs-depth contours into a per-offset subfolder
    plots/x<offset>/. Each VTK file is read once and interpolated (nearest cell) to every fiber
    via a single KD-tree, so adding offsets does not multiply the (dominant) file-read cost.
    """
    fname_prefix = tstep_plot_name + '_'

    # physical times (seconds, relative to the window start) of the selected reporting steps.
    # During the dynamic phase dt spans days down to ~us, so a timestep-index axis is strongly
    # non-uniform in time and distorts wave move-out; use physical time for the contours.
    t_plot_sec = None
    if True:  # set False for an unfinished run with no solution.pvd yet
        from main import read_pvd
        times, _ = read_pvd(os.path.join(vtk_directory, 'solution.pvd'))  # physical times (days)
        t_steps = np.asarray(times)[tstep_plot]
        t_plot_sec = (t_steps - t_steps[0]) * 86400.0  # days -> seconds, relative to window start
        print("Timesteps for plotting:", t_steps[:5], '...', t_steps[-5:])
        print("Window absolute model time: start = %.6f d (%.3f s), end = %.6f d (%.3f s), span = %.6f s"
              % (t_steps[0], t_steps[0] * 86400.0, t_steps[-1], t_steps[-1] * 86400.0, t_plot_sec[-1]))

    vtk_files = [os.path.join(vtk_directory, 'solution' + str(ti) + '.vtu') for ti in tstep_plot]

    # vertical fiber(s): shared depth range and out-of-plane slice, one x per offset.
    # 1 m spacing is already finer than the mesh (nearest-neighbor sampling just repeats each cell's
    # value), so a smaller step only inflates memory/time without adding resolution.
    y_range_well = np.arange(2000., -2000., -1.0)
    n_points_well = y_range_well.size
    fiber_points = {}
    for xo in well_offsets:
        pts = np.zeros((n_points_well, 3))
        pts[:, 0] = xo
        pts[:, 1] = y_range_well
        pts[:, 2] = 250.
        fiber_points[xo] = pts

    # per-offset accumulators, one 1D profile appended per timestep
    acc = {xo: {'strain_yy': [], 'strain_rate_yy': [], 'strain_yy_kin': [], 'strain_rate_yy_kin': []}
           for xo in well_offsets}

    for filename in vtk_files:
        centroids, props, __, __ = read_vtk(filename=filename, props=prop_names)

        # Voigt notation
        strain_yy = props['strain'][0][:, 1]
        strain_rate_yy = props['strain_rate'][0][:, 1] if 'strain_rate' in props else np.zeros_like(strain_yy)
        v_y = props['v_y'][0] if 'v_y' in props else np.zeros_like(strain_yy)
        u_y = props['u_y'][0] if 'u_y' in props else np.zeros_like(strain_yy)

        # one KD-tree per file (nearest cell), queried for every fiber offset
        tree = cKDTree(centroids)
        for xo in well_offsets:
            _, idx = tree.query(fiber_points[xo])
            v_y_well = v_y[idx]
            acc[xo]['strain_yy'].append(strain_yy[idx])
            acc[xo]['strain_rate_yy'].append(strain_rate_yy[idx])
            # Kinematic (displacement-gradient) fields: what a DAS fiber actually measures,
            # independent of the stress reconstruction / moduli / Biot assumptions.
            acc[xo]['strain_yy_kin'].append(das_strain(u_y[idx], y_range_well, das_gauge_length))
            acc[xo]['strain_rate_yy_kin'].append(das_strain(v_y_well, y_range_well, das_gauge_length))

    # contour axes: physical time when available, otherwise timestep index
    if t_plot_sec is not None:
        contour_x, contour_xlabel = t_plot_sec, 'Time, s'
    else:
        contour_x, contour_xlabel = tstep_plot, 'Timestep index'
    y_range_well_rsv = (-350 < y_range_well) & (y_range_well < 350)  # reservoir/fault zoom

    def to_2d(list_of_1d):
        arr = np.zeros((list_of_1d[0].size, len(list_of_1d)))
        for k, col in enumerate(list_of_1d):
            arr[:, k] = col
        return arr

    for xo in well_offsets:
        out = os.path.join(vtk_directory, 'plots', 'x%d' % int(round(xo)))
        os.makedirs(out, exist_ok=True)
        specs = [('Strain_YY_well_contour', acc[xo]['strain_yy']),
                 ('Strain_rate_YY_well_contour', acc[xo]['strain_rate_yy']),
                 ('Strain_YY_kinematic_well_contour', acc[xo]['strain_yy_kin']),
                 ('Strain_rate_YY_kinematic_well_contour', acc[xo]['strain_rate_yy_kin'])]
        for name, lst in specs:
            arr = to_2d(lst)
            plot_contour(fname_prefix, {name: arr}, points_x=contour_x,
                         points_y=y_range_well, output_folder=out, xlabel=contour_xlabel)
            plot_contour(fname_prefix, {name + '_rsv': arr[y_range_well_rsv, :]}, points_x=contour_x,
                         points_y=y_range_well[y_range_well_rsv], output_folder=out, xlabel=contour_xlabel)
        print('wrote contours for fiber x=%g into %s' % (xo, out))


def plot_strain_horizontal(tstep_plot_name, tstep_plot, depths=(2240.0,)):
    """Sample the DAS quantities along one or more HORIZONTAL fibers (at depth y = each value in
    depths, m) and write coordinate-vs-time contours into a per-depth subfolder plots/y<depth>/.
    Along a horizontal fiber the axial component is X, so this plots eps_xx / strain_rate_xx and the
    kinematic d(u_x)/dx and d(v_x)/dx (vs the Y components used for the vertical fibers).
    Each VTK file is read once and interpolated (nearest cell) to every depth via a single KD-tree.
    """
    fname_prefix = tstep_plot_name + '_'

    t_plot_sec = None
    if True:  # set False for an unfinished run with no solution.pvd yet
        from main import read_pvd
        times, _ = read_pvd(os.path.join(vtk_directory, 'solution.pvd'))  # physical times (days)
        t_steps = np.asarray(times)[tstep_plot]
        t_plot_sec = (t_steps - t_steps[0]) * 86400.0  # days -> seconds, relative to window start
        print("Timesteps for plotting:", t_steps[:5], '...', t_steps[-5:])
        print("Window absolute model time: start = %.6f d (%.3f s), end = %.6f d (%.3f s), span = %.6f s"
              % (t_steps[0], t_steps[0] * 86400.0, t_steps[-1], t_steps[-1] * 86400.0, t_plot_sec[-1]))

    vtk_files = [os.path.join(vtk_directory, 'solution' + str(ti) + '.vtu') for ti in tstep_plot]

    # horizontal fiber(s): shared x-extent and out-of-plane slice, one y (depth) per fiber.
    # 1 m spacing is already finer than the mesh; see note on y_range_well in plot_strain.
    x_range_line = np.arange(-2000., 2000., 1.0)
    n_points_line = x_range_line.size
    fiber_points = {}
    for yd in depths:
        pts = np.zeros((n_points_line, 3))
        pts[:, 0] = x_range_line
        pts[:, 1] = yd
        pts[:, 2] = 250.
        fiber_points[yd] = pts

    acc = {yd: {'strain_xx': [], 'strain_rate_xx': [], 'strain_xx_kin': [], 'strain_rate_xx_kin': []}
           for yd in depths}

    for filename in vtk_files:
        centroids, props, __, __ = read_vtk(filename=filename, props=prop_names)

        # Voigt notation, X (axial along a horizontal fiber) is component 0
        strain_xx = props['strain'][0][:, 0]
        strain_rate_xx = props['strain_rate'][0][:, 0] if 'strain_rate' in props else np.zeros_like(strain_xx)
        v_x = props['v_x'][0] if 'v_x' in props else np.zeros_like(strain_xx)
        u_x = props['u_x'][0] if 'u_x' in props else np.zeros_like(strain_xx)

        tree = cKDTree(centroids)
        for yd in depths:
            _, idx = tree.query(fiber_points[yd])
            v_x_line = v_x[idx]
            acc[yd]['strain_xx'].append(strain_xx[idx])
            acc[yd]['strain_rate_xx'].append(strain_rate_xx[idx])
            acc[yd]['strain_xx_kin'].append(das_strain(u_x[idx], x_range_line, das_gauge_length))
            acc[yd]['strain_rate_xx_kin'].append(das_strain(v_x_line, x_range_line, das_gauge_length))

    if t_plot_sec is not None:
        contour_x, contour_xlabel = t_plot_sec, 'Time, s'
    else:
        contour_x, contour_xlabel = tstep_plot, 'Timestep index'
    x_range_rsv = (-350 < x_range_line) & (x_range_line < 350)  # near-fault zoom

    def to_2d(list_of_1d):
        arr = np.zeros((list_of_1d[0].size, len(list_of_1d)))
        for k, col in enumerate(list_of_1d):
            arr[:, k] = col
        return arr

    for yd in depths:
        out = os.path.join(vtk_directory, 'plots', 'y%d' % int(round(yd)))
        os.makedirs(out, exist_ok=True)
        specs = [('Strain_XX_line_contour', acc[yd]['strain_xx']),
                 ('Strain_rate_XX_line_contour', acc[yd]['strain_rate_xx']),
                 ('Strain_XX_kinematic_line_contour', acc[yd]['strain_xx_kin']),
                 ('Strain_rate_XX_kinematic_line_contour', acc[yd]['strain_rate_xx_kin'])]
        for name, lst in specs:
            arr = to_2d(lst)
            plot_contour(fname_prefix, {name: arr}, points_x=contour_x,
                         points_y=x_range_line, output_folder=out, xlabel=contour_xlabel)
            plot_contour(fname_prefix, {name + '_rsv': arr[x_range_rsv, :]}, points_x=contour_x,
                         points_y=x_range_line[x_range_rsv], output_folder=out, xlabel=contour_xlabel)
        print('wrote contours for horizontal fiber y=%g into %s' % (yd, out))


if __name__ == '__main__':
    for tstep_plot_name in tstep_plot_dict.keys():
        plot_strain(tstep_plot_name, tstep_plot_dict[tstep_plot_name], well_offsets=well_offsets)
        plot_strain_horizontal(tstep_plot_name, tstep_plot_dict[tstep_plot_name], depths=horizontal_depths)
