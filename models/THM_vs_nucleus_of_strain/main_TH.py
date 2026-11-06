import os
import shutil
import time
import numpy as np

from model_TH import ModelTH
from set_case import get_output_directory, set_input_data

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
str_splitter = '-' * 100 + '\n'


def get_output_directory_TH(case):
    """results/TH_<THM output folder name>: next to the THM results of the same case."""
    idata = set_input_data(case)
    thm_dir = get_output_directory(case, idata.other.physics_type, idata.other.wells_type)
    return os.path.join(os.path.dirname(thm_dir), 'TH_' + os.path.basename(thm_dir))


def print_peak_memory(label, case):
    """
    Peak memory of this process so far, in the format of the THM timings (results/performance_measurement):
    peak committed memory (Windows PeakPagefileUsage, i.e. allocated) and peak working set (resident).
    On other platforms only the peak resident size is known.
    """
    from darts.tools.memory import get_peak_memory_in_bytes, print_allocated_memory
    print_allocated_memory()
    GB = 1024 ** 3
    try:
        import psutil
        info = psutil.Process(os.getpid()).memory_info()
        commit, wset = getattr(info, 'peak_pagefile', None), getattr(info, 'peak_wset', None)
    except ImportError:
        commit = wset = None
    if wset is None:
        wset = get_peak_memory_in_bytes()
    fmt_gb = lambda v: 'nan' if v is None else '%.2f' % (v / GB)
    print('PEAKMEM %s %s peak_commit_GB %s peak_working_set_GB %s' % (label, case, fmt_gb(commit), fmt_gb(wset)))


def run_timesteps(m, days):
    """Advance by `days` with the time-step control of main.run_python (dt_first, dt_mult growth and cut, dt_max)."""
    t = m.physics.engine.t
    if np.fabs(t) < 1e-15:
        dt = m.ts_control.dt_first
    else:
        dt = m.ts_control.dt_max
    runtime = t + days
    ts = 0
    while t < runtime:
        converged = m.nonlinear_solver.run_timestep(dt, t)
        if converged:
            t += dt
            ts += 1
            print("# %d \tT = %f (days), %f (years)\tDT = %f\tNI = %d\tLI=%d"
                  % (ts, t, t / 365.25, dt, m.nonlinear_solver.status.n_newton, m.nonlinear_solver.status.n_linear))
            dt = min(dt * m.ts_control.dt_mult, m.ts_control.dt_max)
            if t + dt > runtime:
                dt = runtime - t
        else:
            dt /= m.ts_control.dt_mult
            print("Cut timestep to %.5e" % dt)
    m.physics.engine.t = runtime
    m.output.save_data_to_h5(kind="well")


def run_TH(case, sim_time=None, report_step=None, generate_mesh=True, rock_heat_capacity=None,
           clear_output_dir=True):
    '''
    TH (no mechanics) run of a thermal case, the twin of main.run for the same case.
    :param sim_time: [days] simulated time; None: idata.other.runtime_years (THM: after the equilibration)
    :param report_step: [days] vtk output interval; None: idata.other.report_step
    :param rock_heat_capacity: [kJ/m3/K]; None: idata.rock.heat_capacity
    :return: the model and the output folder
    '''
    t_wall_start = time.time()
    idata = set_input_data(case)
    if report_step is None:
        report_step = idata.other.report_step
    if sim_time is None:
        sim_time = idata.other.runtime_years * 365.25

    output_directory = get_output_directory_TH(case)
    if clear_output_dir and os.path.exists(output_directory):
        shutil.rmtree(output_directory, ignore_errors=True)
    os.makedirs(output_directory, exist_ok=True)

    if hasattr(idata.other, 'nx'):  # struct-like box, meshed by the TH reservoir itself
        mesh_filename = os.path.join(BASE_DIR, output_directory, 'mesh.msh')
    else:  # the generated mesh of the THM run
        if generate_mesh:
            from main import generate_unstructured_mesh
            generate_unstructured_mesh(case, idata=idata)
        mesh_filename = os.path.join(BASE_DIR, idata.other.mesh_root, idata.other.mesh_dir, 'mesh.msh')
        generate_mesh = False

    m = ModelTH(model_folder=case, idata=idata, mesh_filename=mesh_filename, generate_mesh=generate_mesh,
                rock_heat_capacity=rock_heat_capacity)
    m.init()
    m.output_directory = output_directory
    m.set_output(output_folder=output_directory, save_initial=False)
    m.write_to_vtk(output_directory, 0)
    t_wall_init = time.time() - t_wall_start
    print('Initialization (mesh, discretization, physics, initial state): %.1fs' % t_wall_init)

    m.ts_control.dt_max = report_step
    m.ts_control.dt_first = min(m.ts_control.dt_first, report_step)
    m.set_well_controls_after_initialization()

    shut_in_time = getattr(idata.other, 'shut_in_time', None)
    ith_step = 0
    while m.physics.engine.t < sim_time:
        days = report_step
        if shut_in_time is not None and m.physics.engine.t < shut_in_time:
            days = min(days, shut_in_time - m.physics.engine.t)
        run_timesteps(m, days)
        if shut_in_time is not None and abs(m.physics.engine.t - shut_in_time) < 1e-6:
            print('t = %g days: wells shut in (rate 0)' % m.physics.engine.t)
            m.shut_in_wells()
        ith_step += 1
        m.write_to_vtk(output_directory, ith_step)

    t_wall_total = time.time() - t_wall_start
    print('Total elapsed: %.1fs (initialization %.1fs, time steps %.1fs)'
          % (t_wall_total, t_wall_init, t_wall_total - t_wall_init))
    m.print_timers()
    m.output.store_well_time_data(save_output_files=True)
    stats = m.nonlinear_solver.stats
    print("TS = %d(%d), NI = %d(%d), LI = %d(%d)" % (stats.n_timesteps_total, stats.n_timesteps_wasted,
                                                     stats.n_newton_total, stats.n_newton_wasted,
                                                     stats.n_linear_total, stats.n_linear_wasted))
    print('Output folder:', output_directory, 'Timesteps:', ith_step, 't=', m.physics.engine.t, 'days')
    print('cells', len(m.reservoir.centers), 'blocks', m.reservoir.mesh.n_blocks,
          'DOF', m.physics.n_vars * m.reservoir.mesh.n_blocks)
    print_peak_memory('th', case)
    return m, output_directory


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='TH (no mechanics) twin of the THM run of a case')
    parser.add_argument('case', nargs='?', default='thm_rect_17x17x15')
    parser.add_argument('--sim-time', type=float, default=None, help='[days]')
    parser.add_argument('--report-step', type=float, default=None, help='[days]')
    parser.add_argument('--rock-heat-capacity', type=float, default=None,
                        help='[kJ/m3/K]; default: idata.rock.heat_capacity of the case')
    parser.add_argument('--threads', type=int, default=1,
                        help='OpenMP threads of the engine (main.run runs THM on all available threads)')
    args = parser.parse_args()
    try:
        from darts.engines import set_num_threads
        set_num_threads(args.threads)
    except ImportError:  # a build without OpenMP
        pass
    run_TH(args.case, sim_time=args.sim_time, report_step=args.report_step,
           rock_heat_capacity=args.rock_heat_capacity)
