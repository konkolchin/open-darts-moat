"""
Shared exception types for geochemical-equilibrium (flash) backends.

A single base class lets the Newton loop treat a non-convergence from *any* flash
backend (PHREEQC, Reaktoro, ...) as a failed trial state and cut the timestep, without
coupling the backends to each other or masking unrelated bugs.
"""

from darts.nonlinear_solvers.base import RecoverableEvaluationError


class FlashError(RecoverableEvaluationError):
    """
    Base class for flash (chemical/VLE equilibrium) non-convergence errors.

    Backends raise a subclass when equilibrium cannot be computed for a given state.
    As a :class:`~darts.nonlinear_solvers.base.RecoverableEvaluationError` it ends the
    Newton attempt through the failed-step path (engine rollback, timestep cut).
    """
