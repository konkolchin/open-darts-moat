from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq


@dataclass(frozen=True)
class CompletionGrid:
    radial_cell_sizes: np.ndarray
    porosity: np.ndarray
    radial_permeability: np.ndarray
    axial_permeability: np.ndarray
    thermal_conductivity: np.ndarray
    heat_capacity: np.ndarray


def build_completion_grid(
    num_segments: int,
    pipe_inner_radius: float,
    outer_radius: float = 10.0,
    num_radial_cells: int = 60,
) -> CompletionGrid:
    """
    Build the radial completion and near-well formation properties.

    Completion dimensions and material properties match the numerical lateral
    heat-exchange setup in ``2026_EAGE_ECMOR/hydrate_sim/model.py``.

    :param num_segments: Number of axial well segments.
    :param pipe_inner_radius: Inner tubing radius [m].
    :param outer_radius: Outer radius of the near-well formation grid [m].
    :param num_radial_cells: Total radial cell count.
    :return: Radial dimensions and cell properties.
    """
    completion_thicknesses = np.array([6.4515, 32.255, 9.9195, 23.3045]) * 1.0e-3
    completion_cell_counts = np.array([3, 5, 3, 3])
    completion_dr = np.repeat(
        completion_thicknesses / completion_cell_counts,
        completion_cell_counts,
    )

    num_formation_cells = num_radial_cells - completion_dr.size
    if num_formation_cells < 2:
        raise ValueError("num_radial_cells must leave at least two formation cells")

    first_formation_dr = 0.01
    formation_extent = outer_radius - pipe_inner_radius - np.sum(completion_dr)
    if formation_extent <= num_formation_cells * first_formation_dr:
        raise ValueError("outer_radius is too small for the requested radial grid")

    def residual(last_dr: float) -> float:
        return (
            np.sum(
                np.geomspace(first_formation_dr, last_dr, num_formation_cells)
            )
            - formation_extent
        )

    last_formation_dr = brentq(
        residual,
        first_formation_dr,
        formation_extent,
    )
    formation_dr = np.geomspace(
        first_formation_dr,
        last_formation_dr,
        num_formation_cells,
    )
    radial_cell_sizes = np.concatenate((completion_dr, formation_dr))

    porosity = np.full((num_radial_cells, num_segments), 0.21)
    # This standalone completion envelope exchanges heat but has no hydraulic
    # connection to the DFM well. A negligible permeability prevents its dummy
    # CO2 state from producing formation flow along the swept grid.
    permeability = np.full((num_radial_cells, num_segments), 1.0e-10)
    thermal_conductivity = np.full(
        (num_radial_cells, num_segments),
        3.0 * 86.4,
    )
    heat_capacity = np.full((num_radial_cells, num_segments), 5250.0)

    tubing_cells = slice(0, 3)
    brine_cells = slice(3, 8)
    casing_cells = slice(8, 11)
    cement_cells = slice(11, 14)

    porosity[tubing_cells] = 1.0e-10
    permeability[tubing_cells] = 1.0e-10
    thermal_conductivity[tubing_cells] = 48.0 * 86.4
    heat_capacity[tubing_cells] = 3920.0

    porosity[brine_cells] = 1.0e-10
    permeability[brine_cells] = 1.0e-10
    thermal_conductivity[brine_cells] = 0.56 * 86.4
    heat_capacity[brine_cells] = 3850.0

    porosity[casing_cells] = 1.0e-10
    permeability[casing_cells] = 1.0e-10
    thermal_conductivity[casing_cells] = 48.0 * 86.4
    heat_capacity[casing_cells] = 3920.0

    porosity[cement_cells] = 0.2
    permeability[cement_cells] = 1.0e-10

    return CompletionGrid(
        radial_cell_sizes=radial_cell_sizes,
        porosity=porosity,
        radial_permeability=permeability,
        axial_permeability=np.array(permeability, copy=True),
        thermal_conductivity=thermal_conductivity.flatten(order="F"),
        heat_capacity=heat_capacity.flatten(order="F"),
    )
