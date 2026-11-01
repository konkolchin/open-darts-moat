"""
Compiled equipment characteristics for explicit configuration and verification.

EquipmentCurve takes strictly increasing abscissae and matching ordinates.
Its evaluate method returns (value, slope), using the right interval at interior
knots and rejecting extrapolation.

IncompressibleLiquidPump takes reference head and efficiency curves, reference
speed and gravity [m/s2]. Its evaluate(Q, density, speed) uses inlet Q [m3/s]
and liquid density [kg/m3]. Results contain pressure rise [Pa], fluid power [W],
enthalpy rise [J/kg] and partial derivatives ordered as (Q, density, speed).
Head is scaled by speed squared and flow by speed; efficiency is evaluated at
the reference reduced flow. All represented shaft losses heat the fluid.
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
