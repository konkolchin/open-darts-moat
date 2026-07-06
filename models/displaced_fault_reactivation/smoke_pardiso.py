"""Fast validation of the pypardiso linear-solver path: init + one quasi-static step."""
from main import run_and_plot

config = {
    'mode': 'quasi_static',
    'timesteps': [1.0],
    'depletion': {'mode': 'uniform', 'value': -250.0},
    'friction_law': 'static',
    'mesh_file': 'meshes/new_setup_coarse.geo',
    'cache_discretizer': True,
    'use_pardiso': True,
}

if __name__ == '__main__':
    run_and_plot(config=config, plot_analytics=False)
    print('SMOKE_PARDISO_OK')
