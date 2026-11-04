"""Nonlinear convergence monitors for DARTS models.

- :class:`DarcyFluxMonitor` — per-iteration switch counts and Taylor remainders
  of the Darcy face fluxes of ``engine_super_cpu`` / ``engine_super_gpu``, and
  fixed-timestep probes from the last accepted state.
"""

from darts.monitors.darcy_flux_monitor import DarcyFluxMonitor

__all__ = [
    "DarcyFluxMonitor",
]
