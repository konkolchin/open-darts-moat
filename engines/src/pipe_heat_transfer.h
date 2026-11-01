#pragma once

#include <cmath>

#ifdef __CUDACC__
#define DARTS_HEAT_HD __host__ __device__
#else
#define DARTS_HEAT_HD
#endif

namespace darts_pipe {

enum class formation_time_model { ramey, chiu_thakur, zhang };

DARTS_HEAT_HD inline double formation_resistance(
    double seconds, double diffusivity, double radius, formation_time_model model)
{
    const double pi = 3.14159265358979323846;
    // Ramey's long-time asymptote is unsuitable at early times (roughly the
    // first seven days in the reference use case; the domain depends on inputs).
    // The host adapter rejects negative resistance instead of reversing heat.
    if (model == formation_time_model::ramey)
        return -::log(radius / (2 * ::sqrt(diffusivity * seconds))) - 0.29;
    // Chiu-Thakur approximates transient exchange without Ramey's early-time
    // discontinuity; Zhang supplies early/late dimensionless-time branches.
    if (model == formation_time_model::chiu_thakur)
        return 0.982 * ::log(1 + 1.81 * ::sqrt(diffusivity * seconds) / radius);
    const double td = diffusivity * seconds / (radius * radius);
    if (td < 2.8) {
        const double beta = ::pow(pi * td, -0.5) + 0.5 - 0.25 * ::sqrt(td / pi) + 0.125 * td;
        return 1 / beta;
    }
    const double logarithm = ::log(4 * td) - 2 * 0.57722;
    return 1 / (2 * (1 / logarithm - 0.57722 / (logarithm * logarithm)));
}

// Constant prescribed overall U, inner radius m, conductivity W/(m K),
// length m and dimensionless formation resistance give conductance W/K.
// Layer-based evaluation of U using Willhite's formula is not implemented.
DARTS_HEAT_HD inline double formation_conductance(
    double conductivity, double length, double resistance, double inside_radius, double overall_u)
{
    return 2 * 3.14159265358979323846 * conductivity * length
        / (resistance + conductivity / (inside_radius * overall_u));
}

} // namespace darts_pipe

#undef DARTS_HEAT_HD
