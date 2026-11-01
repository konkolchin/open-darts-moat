"""
Export each pipe's own state slice and the current pump operating points.
"""

import csv
from pathlib import Path

import numpy as np

from darts.tools.vtk_io import write_lines_vtp, write_pvd


def write_pipe_output(model, index, properties, directory, entries):
    """
    Slice the combined well state by physical block ID before writing each VTP.
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    time, output = model.output.well_output_properties(output_properties=properties)
    for part, well in enumerate(model.reservoir.wells):
        geometry = model.geometries[well.name]
        start = well.well_head_idx - model.reservoir.mesh.n_res_blocks
        selected = slice(start, start + geometry.num_segments)
        fields = {name: np.asarray(values)[0, selected] for name, values in output.items()}
        nodes = geometry.xyz_nodes.copy()
        nodes[:, 2] *= -1
        filename = f'{well.name}_{index:03d}.vtp'
        write_lines_vtp(str(directory / filename), nodes, output_properties=fields)
        entries.append((time, filename, well.name, part))
    write_pvd(str(directory / 'pipes.pvd'), entries)
    path = directory.parent / 'pump_performance.csv'
    columns, values = ['time_days'], [time]
    for name, interface in model.pump_interfaces.items():
        pipe = model.wells[name]
        native = pipe.native
        if native is None:
            rate, pressure, power = 0.0, 0.0, 0.0
        else:
            nf = pipe.geometry.num_interfaces
            rate = (native.effective_velocities()[nf + interface] * pipe.geometry.pipe_internal_A / 86400.0)
            pressure = native.diagnostic('equipment_pressure')[interface]
            power = native.diagnostic('equipment_power')[interface]
        columns.extend([f'{name}_rate_m3_s', f'{name}_pressure_rise_Pa', f'{name}_power_W'])
        values.extend([rate, pressure, power])
    with path.open('w' if index == 0 else 'a', newline='') as stream:
        writer = csv.writer(stream)
        if index == 0:
            writer.writerow(columns)
        writer.writerow(values)
