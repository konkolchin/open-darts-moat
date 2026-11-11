"""
Run the 40-year geothermal doublet, or use the configured duration for the CPU test suite.
"""

import argparse
from pathlib import Path

import numpy as np
from export import write_pipe_output
from model import SECONDS_PER_DAY, Model

from darts.engines import redirect_darts_output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('platform', nargs='?', choices=['cpu'], help='Use the configured model duration for the CPU test suite')
    parser.add_argument('--40-years', dest='forty_years', action='store_true', help='Run 40 years instead of the configured duration')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.output is None:
        args.output = Path(__file__).with_name('output')
    args.output.mkdir(parents=True, exist_ok=True)
    redirect_darts_output(str(args.output / 'run.log'))
    model = Model()
    if args.forty_years or args.platform is None:
        model.ts_control.runtime = 40.0 * 365.0
    model.init(platform=args.platform or 'cpu')
    model.set_output(output_folder=str(args.output))
    properties = list(dict.fromkeys(model.physics.vars + model.output.properties))
    pipe_entries = []

    def write_output(index):
        write_pipe_output(model, index, properties, args.output / 'vtp_files', pipe_entries)
        model.output.output_to_vtk(ith_step=index, output_properties=properties, engine=True)

    write_output(0)
    report_times = [1 / SECONDS_PER_DAY, 10 / SECONDS_PER_DAY, 30 / SECONDS_PER_DAY, 60 / SECONDS_PER_DAY, 300 / SECONDS_PER_DAY,
        600 / SECONDS_PER_DAY, 1 / 24, 6 / 24, 1.0, 7.0, 30.0, 90.0, 180.0] + [365.0 * year for year in range(1, 41)]
    report_times = [target for target in report_times if target < model.ts_control.runtime] + [model.ts_control.runtime]
    for index, target in enumerate(report_times, start=1):
        elapsed = model.physics.engine.t
        if elapsed >= 365.0:
            maximum_step = 20
        elif elapsed >= 30.0:
            maximum_step = 10
        elif elapsed >= 1.0:
            maximum_step = 6 / 24
        elif elapsed >= 5 / 24:
            maximum_step = 30 / 24 / 60
        elif elapsed >= 1 / 24:
            maximum_step = 10 / 24 / 60
        else:
            maximum_step = 2 / 24 / 60
        model.ts_control.dt_max = maximum_step
        model.run(target - elapsed)
        if not np.isclose(model.physics.engine.t, target, atol=1e-9, rtol=0.0):
            raise RuntimeError(f'Simulation stopped before report time {target} day')
        write_output(index)
    print(f'Completed {model.ts_control.runtime:g} days.')
    model.print_timers()


if __name__ == '__main__':
    main()
