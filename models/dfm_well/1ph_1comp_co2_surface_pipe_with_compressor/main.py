"""
CO2 surface pipeline with a compressor.
"""

from pathlib import Path

import numpy as np
from darts.engines import redirect_darts_output
from model import Model
from plot_results import plot_results


def main():
    output = Path(__file__).resolve().parent / 'results'
    output.mkdir(parents=True, exist_ok=True)
    redirect_darts_output(str(output / 'run.log'))
    model = Model()
    model.ts_control.runtime = 10. / 86400
    model.init()
    model.set_output(output_folder=str(output), save_initial=False)
    initial = model.physical_state().copy()
    initial_temperature = model.evaluate_temperatures(initial) - 273.15
    model.run(verbose=1, save_well_data=False, save_well_data_after_run=False, save_reservoir_data=False)
    model.print_timers()
    if not np.isclose(model.physics.engine.t, model.ts_control.runtime, rtol=0., atol=1e-12):
        raise RuntimeError('The simulation did not reach the requested end time')
    fields = list(model.history[0])
    np.savetxt(output / 'trends.csv', [[row[name] for name in fields] for row in model.history], delimiter=',', header=','.join(fields), comments='')
    final = model.physical_state()
    np.savez_compressed(output / 'profiles.npz', distance_m=model.cell_centers, time_s=[0., model.physics.engine.t * 86400], pressure_bar=np.vstack([initial[:, 0], final[:, 0]]), temperature_C=np.vstack([initial_temperature, model.evaluate_temperatures(final) - 273.15]))
    plot_results(output)


if __name__ == '__main__':
    main()
