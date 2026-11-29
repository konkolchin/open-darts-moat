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
horizontal_depths = [] # empty: no horizontal fibers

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

# Fiber geometry per axis. Every fiber is a straight line of 1 m spaced points in the z = 250 m
# slice: 'line' is the coordinate along the fiber, 'along' its axis index, and the fiber position
# (the values passed to plot_strain) sets the other in-plane coordinate. A fiber measures the axial
# strain, so 'component' is the Voigt index of the strain along it (1 = yy, 0 = xx). 1 m is already
# finer than the mesh: nearest-cell sampling just repeats each cell's value.
FIBERS = {
    'vertical':   dict(line=np.arange(2000., -2000., -1.0), along=1, component=1,
                       folder='x', name='YY_well', what='fiber x'),
    'horizontal': dict(line=np.arange(-2000., 2000., 1.0), along=0, component=0,
                       folder='y', name='XX_line', what='horizontal fiber y'),
}


def plot_strain(tstep_plot_name, tstep_plot, positions=(0.0,), axis='vertical'):
    """Sample the axial strain and strain rate along one or more straight DAS fibers and write
    time-vs-coordinate contours, one subfolder per fiber.

    axis='vertical': fibers at x = each value in positions (m), strain_yy, into plots/x<offset>/.
    axis='horizontal': fibers at depth y = each value in positions (m), strain_xx, into plots/y<depth>/.
    Each VTK file is read once and interpolated (nearest cell) to every fiber via a single KD-tree,
    so adding fibers does not multiply the (dominant) file-read cost.
    """
    fiber = FIBERS[axis]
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

    line = fiber['line']
    across = 1 - fiber['along']  # the other in-plane axis, fixed at the fiber position
    fiber_points = {}
    for pos in positions:
        pts = np.zeros((line.size, 3))
        pts[:, fiber['along']] = line
        pts[:, across] = pos
        pts[:, 2] = 250.
        fiber_points[pos] = pts

    # per-fiber accumulators, one 1D profile appended per timestep
    acc = {pos: {'strain': [], 'strain_rate': []} for pos in positions}

    for filename in vtk_files:
        centroids, props, __, __ = read_vtk(filename=filename, props=prop_names)

        # Voigt notation
        strain = props['strain'][0][:, fiber['component']]
        strain_rate = (props['strain_rate'][0][:, fiber['component']] if 'strain_rate' in props
                       else np.zeros_like(strain))

        # one KD-tree per file (nearest cell), queried for every fiber
        tree = cKDTree(centroids)
        for pos in positions:
            _, idx = tree.query(fiber_points[pos])
            acc[pos]['strain'].append(strain[idx])
            acc[pos]['strain_rate'].append(strain_rate[idx])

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

    for pos in positions:
        out = os.path.join(vtk_directory, 'plots', '%s%d' % (fiber['folder'], int(round(pos))))
        os.makedirs(out, exist_ok=True)
        specs = [('Strain_%s_contour' % fiber['name'], acc[pos]['strain']),
                 ('Strain_rate_%s_contour' % fiber['name'], acc[pos]['strain_rate'])]
        for name, lst in specs:
            plot_contour(fname_prefix, {name: to_2d(lst)}, points_x=contour_x,
                         points_y=line, output_folder=out, xlabel=contour_xlabel)
        print('wrote contours for %s=%g into %s' % (fiber['what'], pos, out))


if __name__ == '__main__':
    for tstep_plot_name, tstep_plot in tstep_plot_dict.items():
        plot_strain(tstep_plot_name, tstep_plot, positions=well_offsets, axis='vertical')
        if horizontal_depths:
            plot_strain(tstep_plot_name, tstep_plot, positions=horizontal_depths, axis='horizontal')
