"""
Radial material grids around surface pipelines and wells.
"""

import importlib.util
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.optimize import brentq


def well_surrounding_grid(**kwargs):
    """
    Use the reference example's actual completion builder without copying data.
    """
    name = '_surface_well_reference_completion'
    if name not in sys.modules:
        path = (Path(__file__).resolve().parents[1] / '1ph_1comp_u_shaped_well/completion.py')
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name].build_completion_grid(**kwargs)


# AIR at 25 degC and 1 atm: Cengel Table A-9, reproduced by Penn State.
# https://www.me.psu.edu/cimbala/me320/Links/Table_A_9_CC_Properties_of_Air.pdf
AIR_THERMAL_CONDUCTIVITY = 0.02551  # W/(m K)
AIR_VOLUMETRIC_HEAT_CAPACITY = 1.184 * 1007.0 / 1000.0  # rho * cp, kJ/(m3 K)


def surface_pipe_surrounding_grid(num_segments: int, pipe_inner_radius: float, outer_radius: float, num_radial_cells: int):
    """
    Keep the reference steel wall and surround it directly with uniform AIR cells.

    AIR is represented in the rock conductivity and volumetric heat-capacity
    fields. Its negligible pore volume retains the single-component water
    physics without adding an air fluid phase. This is a conduction-only medium.

    :param num_segments: Number of surface-pipeline segments.
    :param pipe_inner_radius: Inner pipe radius [m].
    :param outer_radius: Outer radius of the air envelope [m].
    :param num_radial_cells: Total radial count, including three steel cells.
    :return: Steel/AIR dimensions and properties; no cement or formation cells.
    """
    reference = well_surrounding_grid(num_segments=num_segments, pipe_inner_radius=pipe_inner_radius,
        outer_radius=outer_radius, num_radial_cells=num_radial_cells)
    steel_count = 3
    steel_dr = reference.radial_cell_sizes[:steel_count]
    air_count = num_radial_cells - steel_count
    air_extent = outer_radius - pipe_inner_radius - steel_dr.sum()
    first_air_dr = 0.01
    if air_count < 2 or air_extent <= air_count * first_air_dr:
        raise ValueError('The surface envelope must leave room for at least two growing AIR cells')
    last_air_dr = brentq(lambda width: np.geomspace(first_air_dr, width, air_count).sum() - air_extent,
        first_air_dr, air_extent)
    radial_cell_sizes = np.r_[steel_dr, np.geomspace(first_air_dr, last_air_dr, air_count)]
    shape = (num_radial_cells, num_segments)
    porosity = np.full(shape, 1e-10)
    permeability = np.full(shape, 1e-10)
    conductivity = np.full(shape, AIR_THERMAL_CONDUCTIVITY * 86.4)
    heat_capacity = np.full(shape, AIR_VOLUMETRIC_HEAT_CAPACITY)
    conductivity[:steel_count] = reference.thermal_conductivity.reshape(shape, order='F')[:steel_count]
    heat_capacity[:steel_count] = reference.heat_capacity.reshape(shape, order='F')[:steel_count]
    return replace(reference, radial_cell_sizes=radial_cell_sizes, porosity=porosity,
        radial_permeability=permeability, axial_permeability=permeability.copy(),
        thermal_conductivity=conductivity.flatten(order='F'), heat_capacity=heat_capacity.flatten(order='F'))
