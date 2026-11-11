"""
Compiled equipment characteristics for explicit configuration and verification.

EquipmentCurve takes strictly increasing abscissae and matching ordinates.
Its evaluate method returns (value, slope), using the right interval at interior
curve points and rejecting extrapolation.

IncompressibleLiquidPump takes reference head and efficiency curves, reference
speed and gravity [m/s2]. The default interpolation='suter' requires an explicit
positive rated_flow [m3/s]. At reference speed, head/(1 + v**2) and power per
density/(1 + v**2) are interpolated against atan(v), where v = Q/rated_flow.
Reference power is derived from g*Q*head/efficiency at the input points; at fixed
speed this is equivalent to interpolating torque. Different head/efficiency grids
are supported by adding efficiency curve points to the power curve using Suter head.
Use interpolation='linear' for direct head/efficiency interpolation; rated_flow
is then unused and may be omitted. EquipmentCurve itself remains linear.

Its evaluate(Q, density, speed) uses inlet Q [m3/s]
and liquid density [kg/m3]. Results contain pressure rise [Pa], fluid power [W],
enthalpy rise [J/kg] and partial derivatives ordered as (Q, density, speed).
Head is scaled by speed squared, power by speed cubed and flow by speed.
In linear mode efficiency is evaluated at the reference reduced flow. In Suter
mode power and enthalpy come from the interpolated power curve, not from a
separately interpolated efficiency. All represented shaft losses heat the fluid.
Sparse input curves can give nonphysical effective efficiencies between curve points;
these are not silently clamped. A nonzero head curve needs at least one
positive-flow, positive-head power curve point. The interpolated head must be nonincreasing over
the common forward-flow interval for implicit DFM coupling. The zero-flow work
limit is numerical and does not represent physical shutoff heating.
Stopped and reverse operation require separate constitutive laws.

isentropic_compressor_work(mass_rate, inlet_h, outlet_h_is, efficiency) takes
kg/s and J/kg. The caller supplies outlet_h_is from an EOS PS flash at discharge
pressure and inlet entropy/composition. Result partials are ordered as
(mass_rate, inlet_h, outlet_h_is, efficiency); chain them with EOS derivatives.

For thermal DFM pipes, Pipe.add_pump(interface, pump, speed) attaches a liquid
pump before native configuration. The native runtime solves the head curve
implicitly and deposits shaft work once into the discharge energy equation.
This coupling requires a nonincreasing head curve, forward flow and single-phase
liquid at both endpoints. Curves reject extrapolation; reverse/stopped operation,
cavitation, storage and external motor heat require additional models.
The incompressible approximation must be selected deliberately, especially for
liquid CO2.

FixedSpeedGasCompressor takes pressure-ratio and isentropic-efficiency curves
against actual inlet volumetric rate [m3/s] at one specified speed and stated
inlet-condition domain. It assumes no gas affinity law or corrected-flow law.
Pressure ratio must be at least one and nonincreasing. Attach it with
Pipe.add_compressor(interface, compressor, thermodynamics), supplying a matching
EOS/PS-flash adapter from compressor_thermodynamics. This requires single-phase
gas at both endpoints and at the isentropic discharge. Native finite differences
include the implicit operating point and EOS work; choose flash tolerances that
resolve the configured perturbations and interpolation cell sizes.
"""

from darts.engines import (
    pipe_equipment_curve as EquipmentCurve,
)
from darts.engines import (
    pipe_fixed_speed_gas_compressor as FixedSpeedGasCompressor,
)
from darts.engines import (
    pipe_incompressible_liquid_pump as IncompressibleLiquidPump,
)
from darts.engines import (
    pipe_isentropic_compressor_work as isentropic_compressor_work,
)

__all__ = [
    "EquipmentCurve",
    "IncompressibleLiquidPump",
    "FixedSpeedGasCompressor",
    "isentropic_compressor_work",
]
