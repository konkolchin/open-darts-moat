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

For thermal DFM pipes, Pipe.add_pump(interface, pump, speed) attaches a liquid
pump before native configuration. The native runtime solves the head curve
implicitly and deposits shaft work once into the discharge energy equation.
This coupling requires a nonincreasing head curve, forward flow and single-phase
liquid at both endpoints. Curves reject extrapolation; reverse/stopped operation,
cavitation, storage and external motor heat require additional models.
The incompressible approximation must be selected deliberately, especially for
liquid CO2.

GasCompressor takes corrected mass-flow [kg/s] and speed [rpm] axes, pressure-
and temperature-ratio tables (rows: flow; columns: speed), and a surge-flow curve.
Default reference conditions are 288 K and 101300 Pa absolute. Corrected flow
is mass_rate*sqrt(T/Tref)/(p/pref); corrected speed is rpm/sqrt(T/Tref).
Maps use bilinear interpolation, holding the highest-speed curve above the
maximum corrected speed. Lower speeds and out-of-range flows are rejected.
Actual rpm and corrected flow are unchanged. Pressure ratio must be
nonincreasing with flow. polytropic_compressor_work(p, rho, ratio_p, ratio_T)
returns J/kg using Pa and kg/m3, with a continuous isothermal limit.
Attach with Pipe.add_compressor(interface, compressor, speed, inlet_properties),
using CompressorInletProperties from compressor_properties. Native code solves
the mass flow implicitly, adds mass_rate*specific_work once to downstream energy,
and differentiates the complete connection at the configured endpoint steps.
There is no extra efficiency divisor or PS flash. Mapped temperature ratio is a
work input, not an imposed downstream temperature. Single-phase gas is required.
Surge flow is diagnostic; surge dynamics, recycle, stopped/reverse operation,
and liquid compression require additional models.
"""

from darts.engines import (
    pipe_equipment_curve as EquipmentCurve,
)
from darts.engines import (
    pipe_gas_compressor as GasCompressor,
)
from darts.engines import (
    pipe_incompressible_liquid_pump as IncompressibleLiquidPump,
)
from darts.engines import (
    pipe_polytropic_compressor_work as polytropic_compressor_work,
)

__all__ = [
    "EquipmentCurve",
    "IncompressibleLiquidPump",
    "GasCompressor",
    "polytropic_compressor_work",
]
