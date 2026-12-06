"""Discretization and approximation choices of a model: ``model.discretization``.

The spec selects and parametrizes the existing implementations (TPFA/MPFA flux,
SPU/WENO2 advection, PPU/IHU upwinding, term switches and face rules, the density of an
absent phase, the mechanics discretizers, contacts and time integration) without
changing them. :mod:`~darts.discretization.binding` writes it into
sim_params, the engine, the reservoir and the discretizer objects at fixed points, and
raises for requests the engine does not implement (:data:`SUPPORT`, printed by
:func:`support_table`).
"""

from darts.discretization.binding import SUPPORT, effective, support_table
from darts.discretization.specs import (
    FLOW_TIME,
    FLUX,
    IHU,
    MECHANICS,
    MPFA,
    NATIVE,
    PPU,
    SPU,
    TPFA,
    TRANSPORT,
    UPWINDING,
    WENO2,
    AbsentPhaseDensity,
    BackwardEuler,
    ContactSpec,
    DiscretizationSpec,
    MechDiscretizer,
    PMDiscretizer,
    TermsSpec,
    TimeSpec,
    UnsupportedApproximationError,
)

__all__ = [
    # approximations, by family
    "TPFA",
    "MPFA",
    "SPU",
    "WENO2",
    "PPU",
    "IHU",
    "AbsentPhaseDensity",
    "MechDiscretizer",
    "PMDiscretizer",
    "BackwardEuler",
    # name -> class
    "FLUX",
    "TRANSPORT",
    "UPWINDING",
    "MECHANICS",
    "FLOW_TIME",
    # containers
    "DiscretizationSpec",
    "TermsSpec",
    "ContactSpec",
    "TimeSpec",
    # native values, support data, errors
    "NATIVE",
    "SUPPORT",
    "support_table",
    "effective",
    "UnsupportedApproximationError",
]
