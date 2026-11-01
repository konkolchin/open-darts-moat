from dataclasses import dataclass
from enum import Enum

import numpy as np

from darts.engines import ms_well, operator_set_evaluator_iface, value_vector


class PI_Type(Enum):
    MOLAR = "molar"
    MASS = "mass"
    VOLUMETRIC = "volumetric"


@dataclass(frozen=True)
class LinearDFMWellIPRConnection:
    well_name: str
    perforation_index: int
    pi: float
    pi_type: PI_Type
    ipr_pressure_offset: float = 0.0
    ipr_intercept: float = 0.0


class _IPRPhaseProperties(operator_set_evaluator_iface):
    """
    Expose raw phase fields for native IPR thermodynamic aggregation.
    """

    def __init__(self, physics):
        super().__init__()
        self.physics = physics
        self.enthalpy = (
            physics.thermal and physics.state_spec != physics.StateSpecification.PH
        )

    def evaluate(self, state, values):
        pc = self.physics.property_containers[0]
        pc.evaluate(state)
        np.asarray(values)[:] = 0.0
        for phase in pc.ph:
            offset = 4 * phase
            values[offset] = pc.sat[phase]
            values[offset + 1] = pc.dens_m[phase]
            values[offset + 2] = pc.nu[phase]
            if self.enthalpy:
                evaluator = pc.enthalpy_ev[pc.phases_name[phase]]
                old_flag = getattr(evaluator, 'evaluate_PT_bool', False)
                evaluator.evaluate_PT_bool = False
                try:
                    values[offset + 3] = evaluator.evaluate(
                        pc.pressure, pc.temperature, pc.x[phase, :]
                    )
                finally:
                    evaluator.evaluate_PT_bool = old_flag
        return 0


class LinearDFMWellIPR:
    """
    Configure a native linear total-rate IPR at existing DFM perforations.

    The signed total rate is intercept + pi*(p_well - p_reservoir - offset).
    Positive flow leaves the well; upstream composition, enthalpy and potential
    determine conservative component and energy transfer. Both well indices
    must be zero to avoid duplicate engine fluxes. Call apply from the model's
    apply_rhs_flux hook. Thermodynamic property evaluation uses the configured
    PropertyContainer; numerical conversion, differentiation and assembly are C++.

    The productivity pi has units kmol/day/bar, kg/day/bar or m3/day/bar for
    PI_Type.MOLAR, MASS or VOLUMETRIC respectively; the intercept has the matching
    rate units. Pressures and the offset are in bar. Upstream properties convert
    the signed total rate to conservative component molar and energy fluxes.

    Define connections after creating their perforations. In apply_rhs_flux,
    call super().apply_rhs_flux(dt, t) before self.linear_ipr.apply(dt=dt, t=t).
    Zero WI/WID disables the engine's ordinary perforation flux, so
    Output.store_well_time_data() reports zero ordinary perforation rates for
    these connections; that output does not include the separately assembled IPR.
    """

    def __init__(
        self,
        model,
        connections: list[LinearDFMWellIPRConnection],
        pressure_eps_bar: float = 1e-7,
        composition_eps: float = 1e-8,
        thermal_eps: float = 1e-6,
    ):
        self.model = model
        self.connections = tuple(connections)
        self.pressure_eps_bar = float(pressure_eps_bar)
        self.composition_eps = float(composition_eps)
        self.thermal_eps = float(thermal_eps)
        self._native = None
        self._engine = None
        self._backend = None

    def _configure_native(self):
        from darts.engines import (
            pipe_ipr_connection,
            pipe_ipr_thermodynamics,
            pipe_linear_ipr,
        )

        physics = self.model.physics
        resolved = []
        for connection in self.connections:
            well = self.model.reservoir.get_well(connection.well_name)
            if well.ms_type != ms_well.MS_Type.DFM:
                raise NotImplementedError('LinearDFMWellIPR supports only DFM wells')
            if not 0 <= connection.perforation_index < len(well.perforations):
                raise IndexError('IPR perforation index is out of bounds')
            segment, reservoir_block, wi, wid = well.perforations[
                connection.perforation_index
            ]
            if wi != 0.0 or wid != 0.0:
                raise ValueError(
                    'LinearDFMWellIPR requires zero well_index and well_indexD to avoid double-counting'
                )
            if not isinstance(connection.pi_type, PI_Type):
                raise ValueError(f'Unsupported PI type: {connection.pi_type!r}')
            entry = pipe_ipr_connection()
            entry.well_block = well.well_body_idx + segment
            entry.reservoir_block = reservoir_block
            entry.rate_type = {
                PI_Type.MOLAR: 0,
                PI_Type.MASS: 1,
                PI_Type.VOLUMETRIC: 2,
            }[connection.pi_type]
            entry.pi = connection.pi
            entry.offset = connection.ipr_pressure_offset
            entry.intercept = connection.ipr_intercept
            resolved.append(entry)
        self._phase_backend = _IPRPhaseProperties(physics)
        self._backend = pipe_ipr_thermodynamics(
            self._phase_backend,
            physics.property_containers[0].np_fl,
            bool(self._phase_backend.enthalpy),
        )
        steps = [self.pressure_eps_bar] + [self.composition_eps] * (physics.nc - 1)
        if physics.thermal:
            steps.append(self.thermal_eps)
        self._native = pipe_linear_ipr(
            physics.nc,
            physics.n_vars,
            bool(physics.thermal),
            physics.state_spec == physics.StateSpecification.PH,
            getattr(physics, 'sim_eps', 1e-12),
            value_vector(physics.property_containers[0].Mw[: physics.nc]),
            value_vector(steps),
            self._backend,
        )
        self._resolved_connections = resolved
        self._engine = physics.engine

    def apply(self, dt: float, t: float = None):
        """
        Add native conservative residuals and four endpoint Jacobian blocks.
        """
        del t
        if not self.connections:
            return
        if self._native is None or self._engine is not self.model.physics.engine:
            self._configure_native()
        self._native.apply(self.model.physics.engine, self._resolved_connections, dt)
