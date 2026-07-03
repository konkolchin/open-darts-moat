"""Run the full dynamic (acoustic) displaced-fault reactivation simulation with a production
well, slip-weakening friction, using pypardiso as the linear solver. Produces the
sol_mixed_well_slip_weakening VTK series consumed by plot.py for the DAS strain-rate plots.
"""
import numpy as np
from main import run_and_plot

config = {
    'mode': 'mixed',                                    # quasi-static -> dynamic on rupture
    'timesteps': 5 * np.ones(4),                        # 4 x 5-day depletion steps
    'depletion': {'mode': 'well', 'value': -250.0},
    'friction_law': 'slip_weakening',
    'mesh_file': 'meshes/new_setup_coarse.geo',
    'use_pardiso': True,
}

if __name__ == '__main__':
    run_and_plot(config=config, plot_analytics=False)
