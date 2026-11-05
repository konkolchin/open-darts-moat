"""Discretization and approximation choices of a model: ``model.discretization``.

The spec selects and parametrizes the existing implementations (TPFA/MPFA flux,
SPU/WENO2 advection, term switches, the mechanics discretizers, contacts, time
integration and the a posteriori limiter) without changing them. :mod:`~darts.discretization.binding` writes it into
sim_params, the engine, the reservoir and the discretizer objects at fixed points, and
raises for requests the engine does not implement (:data:`SUPPORT`, printed by
:func:`support_table`).
"""

from darts.discretization.binding import SUPPORT, effective, support_table
from darts.discretization.specs import (
    BDF2,
    FLOW_TIME,
    FLUX,
    LIMITER,
    MECHANICS,
    MOOD,
    MPFA,
    NATIVE,
    SPU,
    TPFA,
    TRANSPORT,
    WENO2,
    BackwardEuler,
    ContactSpec,
    DiscretizationSpec,
    MechDiscretizer,
    NoLimiter,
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
    "MechDiscretizer",
    "PMDiscretizer",
    "BackwardEuler",
    "BDF2",
    "NoLimiter",
    "MOOD",
    # name -> class
    "FLUX",
    "TRANSPORT",
    "MECHANICS",
    "FLOW_TIME",
    "LIMITER",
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
