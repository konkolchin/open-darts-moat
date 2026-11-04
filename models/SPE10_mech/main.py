from model import Model
import numpy as np
import os
import sys
from darts.engines import redirect_darts_output


def _pkl_suffix():
    """Solver/platform suffix of the reference file: empty (open-source CPU) / ``_iter`` / ``_gpu``.

    Shares the suite-wide helper so the name matches what ``models/archive_pkl.sh``
    collects into the CI artifact; a suffix of its own would leave the references
    outside the archive globs. Falls back to the same rule when ``main.py`` is
    run standalone from this directory, where ``models/`` is not on ``sys.path``.

    :returns: the suffix string
    :rtype: str
    """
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

try:
    # if compiled with OpenMP, set to run with 1 thread, as mech tests are not working in the multithread version yet
    from darts.engines import set_num_threads
    set_num_threads(1)
except:
    pass

def run(model_folder, physics_type, is_finalize=True):
    m = Model(model_folder=model_folder, physics_type=physics_type, uniform_props=False)
    m.params.finalize_mpi = is_finalize
    m.init()
    #redirect_darts_output('log.txt')
    # Properties for writing to vtk format:
    m.output_directory = 'sol_cpp_' + physics_type + model_folder.split('data')[-1]
    m.set_output(output_folder=m.output_directory)

    # intialization: the equilibrium state is the reference for the displacements
    m.run_equilibrium(dt=1.e+8, zero_conduction=True)
    m.reservoir.write_to_vtk(m.output_directory, 0, m.physics.engine)

    size_report_step = 1
    m.ts_control.dt_max = size_report_step
    m.ts_control.dt_first = size_report_step
    m.set_boundary_conditions_after_initialization()

    sim_time = 20 # days
    m.time_steps = []
    data = []
    # Run over all reporting time-steps:
    ith_step = 0
    while m.physics.engine.t < sim_time:
        m.run(size_report_step)
        m.reservoir.write_to_vtk(m.output_directory, ith_step + 1, m.physics.engine)
        ith_step += 1
        m.time_steps.append(m.physics.engine.t)
        data.append(m.get_performance_data(is_last_ts=(m.physics.engine.t >= sim_time)))

    m.print_timers()
    m.print_stat()

    return m, data

def test(mesh_type, physics_type, overwrite='0'):
    '''
    :param overwrite: write pkl file even if it exists
    :return: tuple (bool failed, float64 time)
    '''
    print('mesh_type:' + mesh_type, 'physics_type:' + physics_type, 'overwrite: ' + overwrite, sep=', ')
    import platform

    try:
        # if compiled with OpenMP, set to run with 1 thread, as mech tests are not working in the multithread version yet
        from darts.engines import set_num_threads
        set_num_threads(1)
    except:
        pass

    m, data = run(mesh_type, physics_type)

    pkl_suffix = _pkl_suffix()
    file_name = os.path.join('ref', 'perf_' + platform.system().lower()[:3] + pkl_suffix +
                             '_' + mesh_type + '_' + physics_type + '.pkl')
    failed = 0

    is_plk_exist = os.path.isfile(file_name)
    if is_plk_exist:
        ref_data = m.load_performance_data(file_name=file_name)

    for ith_step, dt in enumerate(m.time_steps):
        if is_plk_exist:
            sol_data_step = data[ith_step]
            ref_data_step = ref_data[ith_step]
            failed += m.check_performance_data(ref_data_step, sol_data_step, failed, plot=False,
                                             png_suffix=mesh_type+'_'+physics_type+'_'+str(ith_step))

    if not is_plk_exist or overwrite == '1':
        m.save_performance_data(data=data, file_name=file_name)
        return False, 0.0

    if is_plk_exist:
        return (failed > 0), m.timer.node['simulation'].get_timer()
    else:
        return False, -1.0

def run_test(args: list = [], platform='cpu'):
    if len(args) == 3:
        return test(mesh_type=args[0], physics_type=args[1], overwrite=args[2])
    else:
        print('Wrong number of arguments provided to the run_test:', args)
        return 1, 0.0

if __name__ == '__main__':
    try:
        # if compiled with OpenMP, set to run with 1 thread, as mech tests are not working in the multithread version yet
        from darts.engines import set_num_threads
        set_num_threads(1)
    except:
        pass

    #test_all = False
    test_all = True
    physics_list = ['single_phase', 'single_phase_thermal', 'dead_oil', 'dead_oil_thermal']
    meshes_list = ['data_10_10_10', 'data_20_40_40']
    if test_all:
        is_finalize = False
        for physics in physics_list:
            for mesh in meshes_list:
                if physics == physics_list[-1] and mesh == meshes_list[-1]:
                    is_finalize = True
                run(model_folder=mesh, physics_type=physics, is_finalize=is_finalize)

    #run(model_folder='data_10_10_10', physics_type='single_phase')
    #run(model_folder='data_10_10_10', physics_type='single_phase_thermal')
    #run(model_folder='data_10_10_10', physics_type='dead_oil')
    #run(model_folder='data_10_10_10', physics_type='dead_oil_thermal')

    #run(model_folder='data_20_40_40', physics_type='single_phase')
    #run(model_folder='data_20_40_40', physics_type='single_phase_thermal')
    #run(model_folder='data_20_40_40', physics_type='dead_oil')
    #run(model_folder='data_20_40_40', physics_type='dead_oil_thermal')

    # runs and checks with the reference
    #test(mesh_type='data_10_10_10', physics_type='single_phase')
    #test(mesh_type='data_10_10_10', physics_type='single_phase_thermal')
    #test(mesh_type='data_10_10_10', physics_type='dead_oil_thermal')
