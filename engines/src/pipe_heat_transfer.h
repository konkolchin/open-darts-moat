#pragma once

#include <cmath>

namespace darts_pipe {

enum class semi_analytical_lateral_heat_exchange_time_function { ramey, chiu_thakur, zhang };

double formation_resistance(
    double seconds, double diffusivity, double radius, semi_analytical_lateral_heat_exchange_time_function time_function);

// Constant prescribed overall U, inner radius m, conductivity W/(m K),
// length m and dimensionless formation resistance give conductance W/K.
// Layer-based evaluation of U using Willhite's formula is not implemented.
double formation_conductance(
    double conductivity, double length, double resistance, double inside_radius, double overall_u);

} // namespace darts_pipe
