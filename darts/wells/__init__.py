"""
Wells along arbitrary trajectories.

The function mesh_view shadows its module as a package attribute; the module's names
import as from darts.wells.mesh_view import GAP.
"""

from darts.wells.mesh_view import MeshView, mesh_view, release
from darts.wells.segments import (
    Completion,
    EarthProfile,
    SegmentRules,
    earth_thermal_props,
)
from darts.wells.trajectory import Branch, Trajectory
from darts.wells.well_index import WIOptions, radial_resistance

__all__ = [
    "Branch",
    "Completion",
    "EarthProfile",
    "MeshView",
    "SegmentRules",
    "Trajectory",
    "WIOptions",
    "earth_thermal_props",
    "mesh_view",
    "radial_resistance",
    "release",
]
