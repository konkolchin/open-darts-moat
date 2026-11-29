import numpy as np
import os
import sys
from darts.tools.vtk_io import read_vtk
from scipy.spatial import cKDTree
from matplotlib import pyplot as plt

# result folder: first command-line argument, e.g. `python plot.py <folder>`
vtk_directory = sys.argv[1] if len(sys.argv) > 1 else 'sol_mixed_well_slip_weakening_new_setup_coarse_longerfault.geo'
prop_names = ['strain', 'strain_rate']

# Horizontal positions (x, m) of the vertical fibers to sample. Each is written into its own
# subfolder plots/x<offset>/. x=0 is on the fault; larger offsets sit progressively further away.

well_offsets = [250.0, 500.0] # 2 vertical lines, X coordinates here

# Depths (y, m) of the horizontal fibers to sample. Each is written into its own subfolder
# plots/y<depth>/. The mesh top (surface) is at y=2250 m; 2240 m is 10 m below it.
mesh_top = 2250.0
#horizontal_depths = [mesh_top - 10.0] # DAS on the surface (buried at 10 m depth)
horizontal_depths = [] # don't plot horiz lines

output_directory = os.path.join(vtk_directory, 'plots')
os.makedirs(output_directory, exist_ok=True)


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
add_tstep_range_plot(tstep_plot_dict, name='during_slip', timestep_start = 350, timestep_end = 1000,  timestep_stride = 1)
add_tstep_range_plot(tstep_plot_dict, name='after_slip',  timestep_start = 700, timestep_end = 1500, timestep_stride = 1)
add_tstep_range_plot(tstep_plot_dict, name='after_slip2',  timestep_start = 1300, timestep_end = 2300, timestep_stride = 1)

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
        from main import read_pvd, format_simulation_time
        times, _ = read_pvd(os.path.join(vtk_directory, 'solution.pvd'))  # physical times (days)
        # A run in progress (or one that stopped early) may not have written every step the caller
        # asked for yet; clip the window to what solution.pvd actually lists rather than crashing.
        n_avail = len(times)
        if tstep_plot.size and tstep_plot[-1] >= n_avail:
            requested_end = tstep_plot[-1]
            tstep_plot = tstep_plot[tstep_plot < n_avail]
            print("Requested steps up to %d, but only %d are available (run in progress?); "
                  "clipped window to up to step %d" % (requested_end, n_avail,
                  tstep_plot[-1] if tstep_plot.size else -1))
            if tstep_plot.size == 0:
                print("Window '%s' has no available steps yet -- skipping" % tstep_plot_name)
                return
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
    acc = {xo: {'strain_yy': [], 'strain_rate_yy': []} for xo in well_offsets}

    for filename in vtk_files:
        centroids, props, __, __ = read_vtk(filename=filename, props=prop_names)

        # Voigt notation
        strain_yy = props['strain'][0][:, 1]
        strain_rate_yy = props['strain_rate'][0][:, 1] if 'strain_rate' in props else np.zeros_like(strain_yy)

        # one KD-tree per file (nearest cell), queried for every fiber offset
        tree = cKDTree(centroids)
        for xo in well_offsets:
            _, idx = tree.query(fiber_points[xo])
            acc[xo]['strain_yy'].append(strain_yy[idx])
            acc[xo]['strain_rate_yy'].append(strain_rate_yy[idx])

    # contour axes: physical time when available, otherwise timestep index
    if t_plot_sec is not None:
        contour_x, contour_xlabel = t_plot_sec, 'Time, s (from t0 = %s)' % format_simulation_time(t_steps[0])
    else:
        contour_x, contour_xlabel = tstep_plot, 'Timestep index'

    def to_2d(list_of_1d):
        arr = np.zeros((list_of_1d[0].size, len(list_of_1d)))
        for k, col in enumerate(list_of_1d):
            arr[:, k] = col
        return arr

    for xo in well_offsets:
        out = os.path.join(vtk_directory, 'plots', 'x%d' % int(round(xo)))
        os.makedirs(out, exist_ok=True)
        specs = [('Strain_YY_well_contour', acc[xo]['strain_yy']),
                 ('Strain_rate_YY_well_contour', acc[xo]['strain_rate_yy'])]
        for name, lst in specs:
            arr = to_2d(lst)
            plot_contour(fname_prefix, {name: arr}, points_x=contour_x,
                         points_y=y_range_well, output_folder=out, xlabel=contour_xlabel)
        print('wrote contours for fiber x=%g into %s' % (xo, out))


def plot_strain_horizontal(tstep_plot_name, tstep_plot, depths=(2240.0,)):
    """Sample the DAS quantities along one or more HORIZONTAL fibers (at depth y = each value in
    depths, m) and write coordinate-vs-time contours into a per-depth subfolder plots/y<depth>/.
    Along a horizontal fiber the axial component is X, so this plots eps_xx / strain_rate_xx
    (vs the Y components used for the vertical fibers).
    Each VTK file is read once and interpolated (nearest cell) to every depth via a single KD-tree.
    """
    fname_prefix = tstep_plot_name + '_'

    t_plot_sec = None
    if True:  # set False for an unfinished run with no solution.pvd yet
        from main import read_pvd, format_simulation_time
        times, _ = read_pvd(os.path.join(vtk_directory, 'solution.pvd'))  # physical times (days)
        # A run in progress (or one that stopped early) may not have written every step the caller
        # asked for yet; clip the window to what solution.pvd actually lists rather than crashing.
        n_avail = len(times)
        if tstep_plot.size and tstep_plot[-1] >= n_avail:
            requested_end = tstep_plot[-1]
            tstep_plot = tstep_plot[tstep_plot < n_avail]
            print("Requested steps up to %d, but only %d are available (run in progress?); "
                  "clipped window to up to step %d" % (requested_end, n_avail,
                  tstep_plot[-1] if tstep_plot.size else -1))
            if tstep_plot.size == 0:
                print("Window '%s' has no available steps yet -- skipping" % tstep_plot_name)
                return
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

    acc = {yd: {'strain_xx': [], 'strain_rate_xx': []} for yd in depths}

    for filename in vtk_files:
        centroids, props, __, __ = read_vtk(filename=filename, props=prop_names)

        # Voigt notation, X (axial along a horizontal fiber) is component 0
        strain_xx = props['strain'][0][:, 0]
        strain_rate_xx = props['strain_rate'][0][:, 0] if 'strain_rate' in props else np.zeros_like(strain_xx)

        tree = cKDTree(centroids)
        for yd in depths:
            _, idx = tree.query(fiber_points[yd])
            acc[yd]['strain_xx'].append(strain_xx[idx])
            acc[yd]['strain_rate_xx'].append(strain_rate_xx[idx])

    if t_plot_sec is not None:
        contour_x, contour_xlabel = t_plot_sec, 'Time, s (from t0 = %s)' % format_simulation_time(t_steps[0])
    else:
        contour_x, contour_xlabel = tstep_plot, 'Timestep index'

    def to_2d(list_of_1d):
        arr = np.zeros((list_of_1d[0].size, len(list_of_1d)))
        for k, col in enumerate(list_of_1d):
            arr[:, k] = col
        return arr

    for yd in depths:
        out = os.path.join(vtk_directory, 'plots', 'y%d' % int(round(yd)))
        os.makedirs(out, exist_ok=True)
        specs = [('Strain_XX_line_contour', acc[yd]['strain_xx']),
                 ('Strain_rate_XX_line_contour', acc[yd]['strain_rate_xx'])]
        for name, lst in specs:
            arr = to_2d(lst)
            plot_contour(fname_prefix, {name: arr}, points_x=contour_x,
                         points_y=x_range_line, output_folder=out, xlabel=contour_xlabel)
        print('wrote contours for horizontal fiber y=%g into %s' % (yd, out))


if __name__ == '__main__':
    for tstep_plot_name in tstep_plot_dict.keys():
        plot_strain(tstep_plot_name, tstep_plot_dict[tstep_plot_name], well_offsets=well_offsets)
        #plot_strain_horizontal(tstep_plot_name, tstep_plot_dict[tstep_plot_name], depths=horizontal_depths)
