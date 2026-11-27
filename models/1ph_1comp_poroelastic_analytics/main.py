from model import Model
from darts.engines import *
import numpy as np
import meshio
from math import fabs
import os
import sys
from scipy.interpolate import interp1d
import subprocess
from darts.tools.gen_msh import generate_box_3d
from convergence_plot import plot_conv_main

from matplotlib import pyplot as plt
from matplotlib import rcParams
import shutil

rcParams["text.usetex"]=False
plt.rc('xtick',labelsize=16)
plt.rc('ytick',labelsize=16)
font = {'family' : 'normal',
        'size'   : 18}
plt.rc('legend',fontsize=12)

# number of OpenMP threads can be controlled with the OMP_NUM_THREADS environment variable
# or with darts.engines.set_num_threads()

def _pkl_suffix():
    '''
    Solver/platform suffix of the reference files: '' (open-source CPU) / '_iter' / '_gpu'.
    Shares the suite-wide helper, as SPE10_mech does, so the name matches the tracked references;
    with another suffix the test finds no reference and compares nothing.
    Falls back to the same rule when main.py
    is run standalone from this directory, where models/ is not on sys.path.
    '''
    models_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if models_dir not in sys.path:
        sys.path.append(models_dir)
    try:
        from compare_well_time_series import get_pkl_suffix
        return get_pkl_suffix()
    except ImportError:
        if os.getenv('TEST_GPU') == '1':
            return '_gpu'
        return '_iter' if os.getenv('ODLS') == '-a' else ''

def generate_mesh(mesh='rect'):
    '''
    generate mesh and output a .msh file with a resolution NX, where NX is taken from mesh str argument: rect_NX
    reads meshes/transfinite_template.geo
    :param mesh: 'rect' or 'rect_N' with integer NX
    '''

    nx = 30  # default case - if there is no '_' symbol in the "mesh" argument
    suffix = ''
    filename = os.path.join('meshes', 'transfinite')
    if len(mesh.split('_')) > 1:  # for the convergence_analysis
        nx = int(mesh.split('_')[1])
        suffix = '_' + str(nx)
    msh_filename = filename + suffix + '.msh'

    tags = dict()
    tags['BND_X-'] = 991
    tags['BND_X+'] = 992
    tags['BND_Y-'] = 993
    tags['BND_Y+'] = 994
    tags['BND_Z-'] = 995
    tags['BND_Z+'] = 996
    tags['MATRIX'] = 99991

    generate_box_3d(X=100., Y=100., Z=10., NX=nx, NY=nx, NZ=1, filename=msh_filename, tags=tags,
                    is_transfinite=True, is_recombine=True, refinement_mult=1)

def run_python(m, days=0, restart_dt=0, log_3d_body_path=0, init_step = False):
    if days:
        runtime = days
    else:
        runtime = m.ts_control.runtime

    mult_dt = m.ts_control.dt_mult
    max_dt = m.ts_control.dt_max
    m.e = m.physics.engine

    # get current engine time
    t = m.e.t

    # same logic as in engine.run
    if fabs(t) < 1e-15:
        dt = m.ts_control.dt_first
    elif restart_dt > 0:
        dt = restart_dt
    else:
        dt = m.ts_control.dt_max

    # evaluate end time
    runtime += t
    ts = 0

    while t < runtime:
        if init_step:   new_time = t
        else:           new_time = t + dt

        if not init_step:
            m.timer.node["update"].start()
            # store boundaries taken at previous time step
            m.reservoir.update(dt=dt, time=new_time)
            # evaluate and assign transient boundaries or sources / sinks
            if m.case == 'mandel':
                m.reservoir.update_mandel_boundary(time=new_time, idata=m.idata)
            # update transient boundaries or sources / sinks
            m.reservoir.update_trans(dt, m.physics.engine.X)
            m.timer.node["update"].stop()

        converged = m.nonlinear_solver.run_timestep(dt, t)
        if converged:
            t += dt
            ts = ts + 1
            print("# %d \tT = %3g\tDT = %2g\tNI = %d\tLI=%d"
                   % (ts, t, dt, m.nonlinear_solver.status.n_newton, m.nonlinear_solver.status.n_linear))

            dt *= 1.5
            if dt > max_dt:
               dt = max_dt

            if t + dt > runtime:
               dt = runtime - t
        else:
            new_time -= dt
            dt /= mult_dt
            print("Cut timestep to %.5e" % dt)
            if dt <= m.ts_control.dt_min:
                raise RuntimeError('Stop simulation. Reason: reached min. timestep '
                                   + str(m.ts_control.dt_min) + ' dt=' + str(dt))
    # update current engine time
    m.e.t = runtime

    stats = m.nonlinear_solver.stats
    print("TS = %d(%d), NI = %d(%d), LI = %d(%d)" % (stats.n_timesteps_total, stats.n_timesteps_wasted,
                                                        stats.n_newton_total, stats.n_newton_wasted,
                                                        stats.n_linear_total, stats.n_linear_wasted))
def test(case='mandel', discr_name='mech_discretizer', mesh='rect', overwrite='0'):
    '''
    :param case: mandel/terzaghi
    :param scheme: stabilized/non_stabilized
    :param mesh: cells shape hex/rect/wedge
    :param overwrite: write pkl file even if it exists
    :return: tuple (bool failed, float64 time)
    '''
    print('case:' + case, 'discr_name:' + discr_name, 'mesh: ' + mesh, 'overwrite: ' + overwrite, sep=', ')
    import platform

    if 'rect' in mesh:
        generate_mesh(mesh=mesh)
    m = Model(case=case, discretizer=discr_name, mesh=mesh)
    m.init()
    # the model's own schedule, as in run_and_plot: 60 log-spaced steps (bai 1e-7..0.1 days, others 1e-3..30 days).
    # the steps are short relative to the elapsed time, so backward Euler stays close to the analytical solution
    t = m.idata.sim.time_steps
    redirect_darts_output('log.txt')
    # output_directory = 'sol_{:s}'.format(m.physics_type)
    m.timer.node["update"] = timer_node()
    m.physics.engine.find_equilibrium = False

    time = 0.0
    data = []

    pkl_suffix = _pkl_suffix()
    file_name = os.path.join('ref', 'perf_' + platform.system().lower()[:3] + pkl_suffix +
                             '_' + case + '_' + discr_name + '_' + mesh + '.pkl')
    failed = 0

    is_plk_exist = os.path.isfile(file_name)
    compare = is_plk_exist
    if is_plk_exist:
        ref_data = m.load_performance_data(file_name=file_name)
        if len(ref_data) != t.size:
            # e.g. after a schedule change: fail instead of an IndexError, and still save with overwrite
            print('Reference', file_name, 'has', len(ref_data), 'time steps, the run has', t.size, '- not compared')
            compare = False
            failed += 1

    for ith_step, dt in enumerate(t):
        time += dt
        m.ts_control.dt_first = dt
        m.ts_control.dt_max = dt
        run_python(m, dt)

        # write a vtk snapshot
        # m.reservoir.write_to_vtk(output_directory, ith_step + 1, m.physics)
        data.append(m.get_performance_data(is_last_ts=(ith_step == t.size - 1)))
        if compare:
            # to compare with analytic need only solution vector
            if False:
                an_data_step = {'solution' : get_analytic_solution(m, discr_name, t=time)['solution']}
                sol_data_step = {'solution' : get_solution_slice(m, discr_name, mesh, data[ith_step])['solution']}
                for k in ['reservoir blocks', 'variables']:
                    an_data_step[k] = sol_data[k] = data[ith_step][k]
            else:
                sol_data_step = data[ith_step]
                ref_data_step = ref_data[ith_step]
            failed += m.check_performance_data(ref_data_step, sol_data_step, failed, plot=False,
                                             png_suffix=case+'_'+discr_name+'_'+mesh+'_'+str(ith_step))

    if not is_plk_exist or overwrite == '1':
        m.save_performance_data(data=data, file_name=file_name)
        return False, 0.0
    # m.print_timers()

    if is_plk_exist:
        return (failed > 0), m.timer.node['simulation'].get_timer()
    else:
        return False, -1.0
def run_and_plot(case='mandel', discretizer='mech_discretizer', mesh='rect', convergence_analysis=False):
    # GeosX
    # t = np.empty(shape=(0,), dtype=np.float64)
    # t = np.append(t, 60 * np.ones(int((600 - 0) / 60)) / 86400)
    # t = np.append(t, 600 * np.ones(int((3600-600) / 600)) / 86400)
    # t = np.append(t, 3600 * np.ones(int((86400-3600) / 3600)) / 86400)
    # t = np.append(t, 86400 * np.ones(int((17280000-86400) / 86400)) / 86400)
    # nt = t.size
    if 'rect' in mesh:
        generate_mesh(mesh=mesh)
    m = Model(case=case, discretizer=discretizer, mesh=mesh)
    m.init()

    if convergence_analysis:  # uniform dt, except the last timestep
        # T = self.idata.sim.time_steps.sum()
        if case == 'bai':
            T = 10 / 60 / 24 # 0.5
            nx = int(m.idata.mesh.mesh_filename.split('_')[-2])
            dt = T / 10 / nx
        else:
            T = 10.
            nx = int(m.idata.mesh.mesh_filename.split('_')[-1].split('.')[0])
            dt = T / nx
        nt = int(T / dt)
        print('convergence_analysis: dt=', dt)
        m.idata.sim.time_steps = np.zeros(nt) + dt
        if m.idata.sim.time_steps.sum() < T:
            m.idata.sim.time_steps = np.append(m.idata.sim.time_steps, T - m.idata.sim.time_steps.sum())

    redirect_darts_output('log.txt')
    m.output_directory = 'sol_' + case + '_' + discretizer + '_' + mesh
    shutil.rmtree(m.output_directory, ignore_errors=True)
    os.makedirs(m.output_directory, exist_ok=True)
    m.timer.node["update"] = timer_node()
    # m.physics.engine.find_equilibrium = False

    t = m.idata.sim.time_steps
    nt = len(m.idata.sim.time_steps)

    # for rectangular grid
    if discretizer == 'pm_discretizer':
        nx = np.unique(np.array([m.reservoir.unstr_discr.mat_cell_info_dict[i].centroid[0] for i in range(m.reservoir.unstr_discr.mat_cells_tot)]).round(decimals=4)).size
        ny = int(m.reservoir.unstr_discr.mat_cells_tot / nx)
        x = np.array([m.reservoir.unstr_discr.mat_cell_info_dict[i * ny].centroid[0] for i in range(nx)])
        xc = np.array([m.reservoir.unstr_discr.mat_cell_info_dict[i * ny].centroid for i in range(nx)])
    elif discretizer == 'mech_discretizer':
        xc = np.array([np.array(c.values) for c in m.reservoir.discr_mesh.centroids[:m.reservoir.n_matrix]])
        if case == 'bai':
            y_loc = np.array([0.0, 1.4, 4.2, 5.6, 7.0])
            ny = y_loc.size
            y_num, id_num = np.unique(np.round(xc[:,1], decimals=6), return_index=True)

            # pressure
            pres = {'name': 'p', 'darts': {0.0: np.zeros(nt + 1), 4.2: np.zeros(nt + 1), 5.6: np.zeros(nt + 1) },
                    'analytics': {}, 'x' : [0.0, 4.2, 5.6], 'time': np.zeros(nt + 1) }
            pres['analytics'][0.0] = np.loadtxt('bai_analytics/thermoConsolidationPressure_0m.csv', delimiter=',')
            pres['analytics'][4.2] = np.loadtxt('bai_analytics/thermoConsolidationPressure_4p2m.csv', delimiter=',')
            pres['analytics'][5.6] = np.loadtxt('bai_analytics/thermoConsolidationPressure_5p6m.csv', delimiter=',')

            # temperature
            temp = {'name': 't', 'darts': {0.0: np.zeros(nt + 1), 4.2: np.zeros(nt + 1), 5.6: np.zeros(nt + 1) },
                    'analytics': {}, 'x': [0.0, 4.2, 5.6], 'time': np.zeros(nt + 1)}
            temp['analytics'][0.0] = np.loadtxt('bai_analytics/thermoConsolidationTemp_0m.csv', delimiter=',')
            temp['analytics'][4.2] = np.loadtxt('bai_analytics/thermoConsolidationTemp_4p2m.csv', delimiter=',')
            temp['analytics'][5.6] = np.loadtxt('bai_analytics/thermoConsolidationTemp_5p6m.csv', delimiter=',')

            # vertical displacements
            disp = {'name': 'uy', 'darts': {1.4: np.zeros(nt + 1), 4.2: np.zeros(nt + 1), 7.0: np.zeros(nt + 1) },
                  'analytics': {}, 'x': [1.4, 4.2, 7.0], 'time': np.zeros(nt + 1)}
            disp['analytics'][1.4] = np.loadtxt('bai_analytics/thermoConsolidationDisp_1p4m.csv', delimiter=',')
            disp['analytics'][4.2] = np.loadtxt('bai_analytics/thermoConsolidationDisp_4p2m.csv', delimiter=',')
            disp['analytics'][7.0] = np.loadtxt('bai_analytics/thermoConsolidationDisp_7m.csv', delimiter=',')
        else:
            nx = np.unique(np.round(xc[:,0], decimals=6)).size
            ny = int(m.reservoir.n_matrix / nx)
            x = xc[::ny, 0]
            xc = xc[::ny]

    if case == 'mandel':
        pres = {'name': 'p', 'darts': np.zeros((nt + 1, nx)), 'analytics': np.zeros((nt + 1, nx)),
                'time': np.zeros(nt + 1), 'x': x}
        disp = {'name': 'u', 'darts': np.zeros((nt + 1, nx)), 'analytics': np.zeros((nt + 1, nx)),
                'time': np.zeros(nt + 1), 'x': x}
        pres['analytics'][0] = m.reservoir.mandel_exact_pressure(idata=m.idata, t=0.0, xc=x)
        p,ux,uy = m.reservoir.mandel_exact_displacements(idata=m.idata, t=0.0, xc=xc)
        disp['analytics'][0] = ux
    elif case == 'terzaghi':
        pres = {'name': 'p', 'darts': np.zeros((nt + 1, nx)), 'analytics': np.zeros((nt + 1, nx)),
                'time': np.zeros(nt + 1), 'x': x}
        disp = {'name': 'u', 'darts': np.zeros((nt + 1, nx)), 'analytics': np.zeros((nt + 1, nx)),
                'time': np.zeros(nt + 1), 'x': x}
        pres['analytics'][0] = m.reservoir.terzaghi_exact_pressure(idata=m.idata, t=0.0, xc=x)
        disp['analytics'][0] = m.reservoir.terzaghi_exact_displacements(idata=m.idata, t=0.0, xc=x)
    elif case == 'terzaghi_two_layers':
        pres = {'name': 'p', 'darts': np.zeros((nt + 1, nx)), 'analytics': np.zeros((nt + 1, nx)),
                'time': np.zeros(nt + 1), 'x': x}
        disp = {'name': 'u', 'darts': np.zeros((nt + 1, nx)), 'analytics': np.zeros((nt + 1, nx)),
                'time': np.zeros(nt + 1), 'x': x}
        pres['analytics'][0] = m.reservoir.terzaghi_two_layers_exact_pressure(t=0, xc=x)
        disp['analytics'][0] = m.reservoir.terzaghi_two_layers_exact_displacement(t=0, xc=x)

    time = 0.0
    for ith_step, dt in enumerate(t):
        time += dt
        m.ts_control.dt_first = dt
        m.ts_control.dt_max = dt
        run_python(m, dt)

        X = np.array(m.physics.engine.X, copy=False)
        engine_n_vars = m.physics.engine.get_n_vars()
        if case == 'mandel':
            pres['darts'][ith_step + 1] = X[m.physics.engine.P_VAR::engine_n_vars][::ny]  # for rectangular grid
            disp['darts'][ith_step + 1] = X[m.physics.engine.U_VAR::engine_n_vars][::ny]  # for rectangular grid
            pres['analytics'][ith_step + 1] = m.reservoir.mandel_exact_pressure(idata=m.idata, t=time, xc=x)
            p,ux,uy = m.reservoir.mandel_exact_displacements(idata=m.idata, t=time, xc=xc)
            disp['analytics'][ith_step + 1] = ux
        elif case == 'terzaghi':
            pres['darts'][ith_step + 1] = X[m.physics.engine.P_VAR::engine_n_vars][::ny]  # for rectangular grid
            disp['darts'][ith_step + 1] = X[m.physics.engine.U_VAR::engine_n_vars][::ny]  # for rectangular grid
            pres['analytics'][ith_step + 1] = m.reservoir.terzaghi_exact_pressure(idata=m.idata, t=time, xc=x)
            disp['analytics'][ith_step + 1] = m.reservoir.terzaghi_exact_displacements(idata=m.idata,t=time, xc=x)
        elif case == 'terzaghi_two_layers':
            pres['darts'][ith_step + 1] = X[m.physics.engine.P_VAR::engine_n_vars][::ny]  # for rectangular grid
            disp['darts'][ith_step + 1] = X[m.physics.engine.U_VAR::engine_n_vars][::ny]  # for rectangular grid
            pres['analytics'][ith_step + 1] = m.reservoir.terzaghi_two_layers_exact_pressure(t=time, xc=x)
            disp['analytics'][ith_step + 1] = m.reservoir.terzaghi_two_layers_exact_displacement(t=time, xc=x)
        elif case == 'bai':
            p_num = X[m.physics.engine.P_VAR::engine_n_vars][id_num]
            t_num = X[m.physics.engine.T_VAR::engine_n_vars][id_num]
            u_num = X[m.physics.engine.U_VAR + 1::engine_n_vars][id_num]
            fp = interp1d(y_num, p_num, kind='linear', fill_value='extrapolate')
            ft = interp1d(y_num, t_num, kind='linear', fill_value='extrapolate')
            fu = interp1d(y_num, u_num, kind='linear', fill_value='extrapolate')
            for y_cur in y_loc:
                if y_cur in pres['darts'].keys():
                    pres['darts'][y_cur][ith_step + 1] = fp(y_cur)
                if y_cur in temp['darts'].keys():
                    temp['darts'][y_cur][ith_step + 1] = ft(y_cur)
                if y_cur in disp['darts'].keys():
                    disp['darts'][y_cur][ith_step + 1] = fu(y_cur)

            temp['time'][ith_step + 1] = time

        pres['time'][ith_step + 1] = time
        disp['time'][ith_step + 1] = time
        # write a vtk snapshot
        m.reservoir.write_to_vtk(m.output_directory, ith_step + 1, m.physics.engine)

    m.print_timers()

    if case != 'terzaghi_two_layers_no_analytics' and case != 'bai':
        save_data = True
        plot_comparison(m, pres, discretizer, case, save_data=save_data)
        plot_comparison(m, disp, discretizer, case, save_data=save_data)
    elif case == 'bai':
        plot_bai_comparison(m, pres, save_data=True)
        plot_bai_comparison(m, temp, save_data=True)
        plot_bai_comparison(m, disp, save_data=True)

def plot_comparison(m, data, discretizer, case, save_data=False):
    prefix = m.output_directory
    tD, dataD = m.reservoir.tD, m.reservoir.pD
    name = data['name']
    if name == 'u':
        dataD = 1.0

    fig, ax = plt.subplots(nrows=1, ncols=2, sharex=False, figsize=(15, 6))

    # initial pressure increase
    ax[0].axhline(y=data['analytics'][1,0] / dataD, linestyle='--', color='k')

    darts_name = 'DARTS ' + discretizer
    an_linestyle = '-'
    darts_linestyle = '--'
    colors = ['b', 'r', 'g', 'm', 'c', 'y', 'k']
    # pressure against time
    ax[0].semilogx(data['time'][1:] / tD, data['analytics'][1:,0] / dataD, color='b', linewidth=1, linestyle=an_linestyle, label='Analytics')
    ax[0].semilogx(data['time'][1:] / tD, data['darts'][1:,0] / dataD, color='b', linewidth=1, linestyle=darts_linestyle, label=darts_name)

    # pressure over domain
    nt = data['time'].size
    id_snaps = [1, int(nt / 2) + 1, int(0.8 * nt)]
    for i in range(len(id_snaps)):
        t_id = id_snaps[i]
        if name == 'p':
            ax[1].plot(data['x'], np.fabs(data['analytics'][t_id]) / dataD, color=colors[i], linestyle=an_linestyle, label=r'Analytics: $t = $' + '{:.2e}'.format(data['time'][t_id] / tD) + r' $t_D$')
        elif name == 'u':
            ax[1].plot(data['x'], data['analytics'][t_id] / dataD, color=colors[i], linestyle=an_linestyle,
                       label=r'Analytics: $t = $' + '{:.2e}'.format(data['time'][t_id] / tD) + r' $t_D$')
        ax[1].plot(data['x'], data['darts'][t_id] / dataD, color=colors[i], linestyle=darts_linestyle, label=darts_name + r': $t = $' + '{:.2e}'.format(data['time'][t_id] / tD) + r' $t_D$')

    if case == 'mandel':
        y_label = r'$2p\;/\;F$'
    elif case == 'terzaghi':
        y_label = r'$p\;/\;F$'
    elif case == 'terzaghi_two_layers':
        y_label = r'$p$'
    if name == 'u':
        y_label = r'$u$'

    ax[0].set_xlabel(r'$t\;/\;t_D$', fontsize=20)
    ax[0].set_ylabel(y_label, fontsize=20)
    ax[0].grid(True)
    ax[0].legend(loc='lower left', prop={'size': 14})

    ax[1].set_ylabel(y_label, fontsize=20)
    ax[1].set_xlabel(r'$x$', fontsize=20)
    ax[1].grid(True)
    ax[1].legend(loc='lower left', prop={'size': 14 }, framealpha=0.5)

    plt.xticks(fontsize=14)
    plt.yticks(fontsize=14)
    fig.tight_layout()
    if name == 'p':
        plt.savefig(os.path.join(prefix, 'pressure_' + discretizer + '_' + case + '.png'))
    elif name == 'u':
        plt.savefig(os.path.join(prefix, 'displacement_' + discretizer + '_' + case + '.png'))
    # plt.show()

    if save_data:
        filename = os.path.join(prefix, name + '_data.txt')
        A = np.zeros((data['time'].shape[0], data['x'].shape[0], 2))
        A[:, :, 0] = data['time'][:, np.newaxis]
        A[:, :, 1] = data['x'][np.newaxis, :]
        np.savetxt(filename, np.c_[A[:,:,0].flatten(), A[:,:,1].flatten(), data['darts'].flatten(), data['analytics'].flatten()])
    plt.close()
def plot_bai_comparison(m, data, save_data=False):
    prefix = m.output_directory
    colors = ['b', 'r', 'g']

    darts_mult = 1.0
    an_mult = 1.0
    if data['name'] == 'p':
        y_label = r'Pressure, Pa'
        darts_mult = 1.e+5
    elif data['name'] == 't':
        y_label = r'Temperature, $^\circ$C'
    elif data['name'] == 'uy':
        y_label = r'Vertical displacement, mm'
        an_mult = -1000.0
        darts_mult = 1000.0

    fig, ax = plt.subplots(nrows=1, ncols=1, figsize=(8, 6))

    for i, y_cur in enumerate(data['x']):
        darts_label = 'DARTS: y = ' + str(y_cur) + ' m'
        ax.semilogx(data['time'][1:] * 86400, darts_mult * data['darts'][y_cur][1:], linestyle='--', color=colors[i], label=darts_label)
        analytics_label = 'Analytics: y = ' + str(y_cur) + ' m'
        ax.semilogx(data['analytics'][y_cur][:, 0], an_mult * data['analytics'][y_cur][:, 1], linestyle='-', color=colors[i], label=analytics_label)

    ax.set_ylabel(y_label, fontsize=20)
    ax.set_xlabel(r'Time, sec', fontsize=20)
    ax.grid(True)
    ax.legend(loc='lower left', prop={'size': 14 }, framealpha=0.5)

    plt.xticks(fontsize=14)
    plt.yticks(fontsize=14)
    fig.tight_layout()
    plt.savefig(os.path.join(prefix, data['name'] + '_bai.png'))
    # plt.show()
    plt.close()

    if save_data:
        filename = os.path.join(prefix, data['name'] + '_data.txt')
        A = np.zeros((data['time'].shape[0], len(data['x']), 2))
        A[:, :, 0] = data['time'][:, np.newaxis]
        A[:, :, 1] = np.array(data['x'])[np.newaxis, :]
        darts_data = np.array([v for k, v in data['darts'].items()])
        # interpolation of analytics to the common time grid
        interpolated_data = []
        for v in data['analytics'].values():
            times = v[:, 0] / 86400 # Extract time values
            values = v[:, 1]  # Extract data values
            # Create an interpolating function
            f_interp = interp1d(times, values, kind='linear', bounds_error=False, fill_value='extrapolate')
            # Interpolate on the common time array
            interpolated_data.append(f_interp(data['time']))
        analytics_data = np.array(interpolated_data)
        # darts_data and analytics_data are (location, time); transpose them to the (time, location) order of A,
        # so every row holds the values of its own time and location
        np.savetxt(filename, np.c_[A[:,:,0].flatten(), A[:,:,1].flatten(), darts_data.T.flatten(), analytics_data.T.flatten()])

def run(case='mandel', discretizer='mech_discretizer', mesh='rect'):
    if 'rect' in mesh:
        generate_mesh(mesh=mesh)
    m = Model(case=case, discretizer=discretizer, mesh=mesh)
    m.init()

    redirect_darts_output('log.txt')
    m.output_directory = 'sol_' + case + '_' + discretizer + '_' + mesh
    ith_step = 0
    m.timer.node["update"] = timer_node()
    # set equilibrium (including boundary conditions)
    # m.reservoir.set_equilibrium()
    # m.physics.engine.find_equilibrium = True
    # m.ts_control.dt_first = 1
    # run_python(m, 1.0)
    # m.reinit_reference(output_directory)
    # m.physics.engine.find_equilibrium = False

    # m.physics.engine.print_linear_system = True
    m.reservoir.write_to_vtk(m.output_directory, 0, m.physics.engine)

    time = 0.0
    for ith_step, dt in enumerate(m.idata.sim.time_steps):
        time += dt
        m.ts_control.dt_first = dt
        m.ts_control.dt_max = dt
        run_python(m, dt)
        m.reservoir.write_to_vtk(m.output_directory, ith_step + 1, m.physics.engine)

    m.print_timers()

def run_test(args: list = [], platform='cpu'):
    if len(args) == 4:
        return test(case=args[0], discr_name=args[1], mesh=args[2], overwrite=args[3])
    else:
        print('Wrong number of arguments provided to the run_test:', args)
        return 1, 0.0


def get_x(m, discr_name):
    # for rectangular grid
    if discr_name == 'pm_discretizer':
        nx = np.unique(np.array([m.reservoir.unstr_discr.mat_cell_info_dict[i].centroid[0] for i in range(m.reservoir.unstr_discr.mat_cells_tot)]).round(decimals=4)).size
        ny = int(m.reservoir.unstr_discr.mat_cells_tot / nx)
        x = np.array([m.reservoir.unstr_discr.mat_cell_info_dict[i * ny].centroid[0] for i in range(nx)])
        xc = np.array([m.reservoir.unstr_discr.mat_cell_info_dict[i * ny].centroid for i in range(nx)])
    elif discr_name == 'mech_discretizer':
        xc = np.array([np.array(c.values) for c in m.reservoir.discr_mesh.centroids[:m.reservoir.n_matrix]])
        nx = np.unique(np.round(xc[:,0], decimals=6)).size
        ny = m.reservoir.n_matrix // nx
        x = xc[::ny, 0]
        xc = xc[::ny]
    return nx, ny, x, xc

def get_analytic_solution(m, discr_name, t):
    '''
    :param m: Model
    :param discr_name: 'pm_discretizer' (poroelasticity) or 'mech_discretizer' (thermoporoelasticity)
    :param t: time (double)
    :return:
    '''
    # get analytic solution
    ref_data = {}
    ref_data['reservoir blocks'] = m.reservoir.mesh.n_blocks
    ref_data['variables'] = ['ux', 'uy', 'uz']
    ref_data['variables'].insert(m.reservoir.p_var, 'p')

    nx, ny, x, xc = get_x(m, discr_name)

    uy = uz = -999  # undefined
    if case == 'mandel':
        pressure = m.reservoir.mandel_exact_pressure(t=t, xc=x)  # 1D
        p,ux,uy = m.reservoir.mandel_exact_displacements(t=t, xc=xc)  # 2D
    elif case == 'terzaghi':
        pressure = m.reservoir.terzaghi_exact_pressure(t=t, xc=x)
        ux = m.reservoir.terzaghi_exact_displacements(t=t, xc=x)
    elif case == 'terzaghi_two_layers':
        pressure = m.reservoir.terzaghi_two_layers_exact_pressure(t=t, xc=x)
        ux = m.reservoir.terzaghi_two_layers_exact_displacement(t=t, xc=x)

    nvars = m.physics.engine.get_n_vars()
    ref_data['solution'] = np.zeros(nvars * nx)
    ref_data['solution'][m.reservoir.p_var::nvars] = pressure
    ref_data['solution'][m.reservoir.u_var::nvars] = ux
    ref_data['solution'][m.reservoir.u_var+1::nvars] = uy
    ref_data['solution'][m.reservoir.u_var+2::nvars] = uz
    return ref_data

def get_solution_slice(m, discr_name, mesh, sol_data):
    nx, ny, x, xc = get_x(m, discr_name)
    nvars = m.physics.engine.get_n_vars()
    sol_data_slice = sol_data.copy()  # copy keys of the dictionary
    sol_data_slice['solution'] = np.zeros(nx * nvars)
    for v in range(nvars):
        if mesh == 'rect':
            sol_data_slice['solution'][v::nvars] = sol_data['solution'][v::nvars][::ny]
        else:
            assert False  #TODO implement for unstructured grid

    return sol_data_slice

if __name__ == '__main__':
    # Rectangular grid, comparison to analytics
    run_and_plot(case='terzaghi', discretizer='mech_discretizer', mesh='rect')
    #run_and_plot(case='terzaghi', discretizer='pm_discretizer', mesh='rect')
    run_and_plot(case='mandel', discretizer='mech_discretizer', mesh='rect')
    #run_and_plot(case='mandel', discretizer='pm_discretizer', mesh='rect')
    #run_and_plot(case='terzaghi_two_layers', discretizer='pm_discretizer', mesh='rect')
    run_and_plot(case='terzaghi_two_layers', discretizer='mech_discretizer', mesh='rect')
    run_and_plot(case='bai', discretizer='mech_discretizer', mesh='rect')

    # Wedge (triangular) grid
    #run(case='terzaghi', discretizer='mech_discretizer', mesh='wedge')
    #run(case='terzaghi', discretizer='pm_discretizer', mesh='wedge')
    # run(case='mandel', discretizer='mech_discretizer', mesh='wedge')
    # run(case='mandel', discretizer='pm_discretizer', mesh='wedge')
    #run_and_plot(case='bai', discretizer='mech_discretizer', mesh='wedge')

    # Unstructured hexahedral grid
    #run(case='terzaghi', discretizer='mech_discretizer', mesh='hex')
    # run(case='terzaghi', discretizer='pm_discretizer', mesh='hex')
    # run(case='mandel', discretizer='mech_discretizer', mesh='hex')
    # run(case='mandel', discretizer='pm_discretizer', mesh='hex')
    #run_and_plot(case='bai', discretizer='mech_discretizer', mesh='hex')

    test_all = False
    #test_all = True
    cases_list = ['terzaghi', 'mandel', 'terzaghi_two_layers', 'bai']
    if test_all:
        for case in cases_list:
            for mesh in ['rect', 'wedge', 'hex']:
                if case == 'terzaghi_two_layers' and mesh == 'hex':
                    continue
                mech_res = test(case=case, discr_name='mech_discretizer', mesh=mesh)
                if case != 'bai':  # is not supported by poroelastic as bai is thermoporoelasticity
                    pm_res   = test(case=case, discr_name='pm_discretizer',   mesh=mesh)

        print('Ok')

    convergence_analysis = False
    #convergence_analysis = True  #the FS_CPR preconditioner option is recommended to use for larger mesh cases (nx=50 and larger).
    if convergence_analysis:
        cases_list = ['terzaghi', 'mandel', 'bai']
        nx_list = [5, 15, 50]
        for case in cases_list:
            for nx in nx_list:
                mech_result = run_and_plot(case=case, discretizer='mech_discretizer', mesh='rect_' + str(nx), convergence_analysis=True)

        plot_conv_main(nx_list=nx_list, case=case)

        print('Ok')
