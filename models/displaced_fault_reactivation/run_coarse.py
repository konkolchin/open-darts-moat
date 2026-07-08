from main import *


if __name__ == '__main__':

    case = {'mode': 'mixed',
              'timesteps': np.ones(25),
              'depletion': {'mode': 'uniform', 'value': -290.6 / 25},
              'friction_law': 'slip_weakening',
              #'use_pardiso': True,
              'mesh_file': 'meshes/new_setup_coarse.geo'}
    
    run_and_plot(config=case)

    # labels = ['DARTS: slip_weakening']
    # output_directory = 'sol_mixed_uniform_slip_weakening'
    # plot_profiles(data_folder=output_directory, labels=labels, analytics=None, animate=True)
