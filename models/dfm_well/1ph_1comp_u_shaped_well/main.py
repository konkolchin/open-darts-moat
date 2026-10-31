from model import Model
from plot_results import plot_results

from darts.engines import redirect_darts_output


redirect_darts_output("run.log")

model = Model()
model.ts_control.runtime = 20 * 365
model.init()
model.set_output()

output_properties = model.physics.vars + model.output.properties
model.output.well_output_to_vtp(ith_step=0, output_properties=output_properties)
model.output.output_to_vtk(ith_step=0, output_properties=output_properties, engine=True)

SECONDS_PER_DAY = 24 * 60 * 60

# Report-step lengths in days. Output is dense during the first day, followed
# by reports at 7, 30, 90, 180, and 365 days, then annually through year 20.
report_steps = [
    1 / SECONDS_PER_DAY, 1 / SECONDS_PER_DAY, 3 / SECONDS_PER_DAY,
    5 / SECONDS_PER_DAY, 10 / SECONDS_PER_DAY, 10 / SECONDS_PER_DAY,
    30 / SECONDS_PER_DAY, 60 / SECONDS_PER_DAY, 180 / SECONDS_PER_DAY,
    300 / SECONDS_PER_DAY, 300 / SECONDS_PER_DAY, 300 / SECONDS_PER_DAY,
    600 / SECONDS_PER_DAY, 1800 / SECONDS_PER_DAY, 3600 / SECONDS_PER_DAY,
    14400 / SECONDS_PER_DAY, 21600 / SECONDS_PER_DAY, 43200 / SECONDS_PER_DAY,
    6, 23, 60, 90, 185,
] + [365] * 19
assert abs(sum(report_steps) - model.ts_control.runtime) < 1e-12

elapsed_time = 0
for report_index, report_step in enumerate(report_steps, start=1):
    if elapsed_time >= 2 * 365:
        max_timestep = 40
    elif elapsed_time >= 365:
        max_timestep = 20
    elif elapsed_time >= 90:
        max_timestep = 10
    elif elapsed_time >= 30:
        max_timestep = 2
    elif elapsed_time >= 7:
        max_timestep = 16 / 24
    elif elapsed_time >= 1:
        max_timestep = 4 / 24
    elif elapsed_time >= 6 / 24:
        max_timestep = 1000 / SECONDS_PER_DAY
    elif elapsed_time >= 1 / 24:
        max_timestep = 500 / SECONDS_PER_DAY
    elif elapsed_time >= 900 / SECONDS_PER_DAY:
        max_timestep = 200 / SECONDS_PER_DAY
    elif elapsed_time >= 300 / SECONDS_PER_DAY:
        max_timestep = 80 / SECONDS_PER_DAY
    else:
        max_timestep = 40 / SECONDS_PER_DAY
    model.ts_control.dt_max = max_timestep

    model.run(report_step)
    elapsed_time += report_step
    model.output.well_output_to_vtp(ith_step=report_index, output_properties=output_properties)
    model.output.output_to_vtk(ith_step=report_index, output_properties=output_properties, engine=True)

plot_results(model)
