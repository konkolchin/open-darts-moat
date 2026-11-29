# Section of the Python code where we import all dependencies on third party Python modules/libaries or our own
# libraries (exposed C++ code to Python, i.e. darts.engines && darts.physics)
import os
import numpy as np
import pandas as pd
from model import Model
from darts.engines import redirect_darts_output
import shutil
from datetime import datetime
from darts.tools.plot_darts import plot_temp_darts
import pickle
from darts.input.input_data import InputData
from set_case import set_input_data
from darts.tools.well_rates import add_history_to_time_data

def run_simulation(idata : InputData, platform : str ='cpu'):
    print('Running simulation for case', idata.geom['case_name'])

    output_directory = 'sol_' + idata.geom['case_name']

    os.makedirs(output_directory, exist_ok=True)

    redirect_darts_output(os.path.join(output_directory, 'simulation.log'))

    m = Model(idata)

    m.init(verbose = True, platform=platform)
    m.set_output(output_folder = output_directory)

    output_properties_main = m.physics.vars  # only main variables
    output_properties_with_temperature = output_properties_main + ['temperature']

    timesteps, property_array = m.output.output_properties(output_properties=output_properties_with_temperature,
                                                           ts_idx=0, engine=True)

    # add custom arrays to property_array: fracture index and fracture aperture to be saved to vtk files
    n_fracs = m.reservoir.discretizer.frac_cells_tot
    #frac_index = np.arange(n_fracs).reshape((1, n_fracs))
    frac_aper = m.reservoir.frac_aper if not np.isscalar(m.reservoir.frac_aper) else np.zeros((1, n_fracs)) + m.reservoir.frac_aper
    custom_arrays = {'frac_aperture': frac_aper} #'frac_index': frac_index
    if n_fracs > 0:
        property_array.update(custom_arrays)

    m.output.output_to_vtk(output_data=[timesteps, property_array], ith_step=0, output_directory=output_directory)

    # m.output.save_data_to_h5(kind = 'reservoir')
    ###m.output.output_to_vtk(ith_step=0, output_directory=output_directory)

    m.print_range(0., part='cells')
    m.print_range(0., part='fracs')

    # run over the report steps of idata.sim.time_steps with the well controls scheduled in idata;
    # Model.do_after_step writes VTK and prints the ranges after each step
    m.output_vtk_period = 12  # VTK output of every 12th report step
    m.vtk_properties = output_properties_with_temperature
    m.run_simulation()  # on a failed step it stops there; the results so far are still saved below

    m.print_timers()
    m.print_stat()

    # compute and save well time data, with the history data if the case has it
    time_data = pd.DataFrame(m.output.store_well_time_data())
    if hasattr(m.idata.well_data, 'history'):
        time_data = add_history_to_time_data(time_data, m.idata.well_data.history)
    file_base = os.path.join(output_directory, 'well_time_data')
    time_data.to_pickle(file_base + '.pkl')
    time_data.to_excel(file_base + '.xlsx', index=False)

    # plot mass and volumetric rates (perforations, by_sum_perfs and at_wh) and BHP/BHT, with the history if any
    m.output.plot_well_time_data(phase_molar_rate=False,
                                 phase_mass_rate=True,
                                 phase_volumetric_rate=True,
                                 component_molar_rate=False,
                                 component_mass_rate=False,
                                 energy_rate=False)

    return m

if __name__ == "__main__":

    t1 = datetime.now()
    print(t1)

    input_data = set_input_data('case_1')
    run_simulation(input_data)

    t2 = datetime.now()
    print((t2 - t1).total_seconds())
