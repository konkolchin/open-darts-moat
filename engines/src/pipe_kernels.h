#pragma once

#include <cmath>

#ifdef __CUDACC__
#define DARTS_PIPE_HD __host__ __device__
#else
#define DARTS_PIPE_HD
#endif

namespace darts_pipe {

// SI units. Coefficients c0 and drift are fixed during a Newton iteration.
struct phase_face {
    double sg, sl, rg, rl, c0, mass_flux, adjusted_density, drift;
};

struct phase_face_derivative {
    double sg, sl, rg, rl, mass_flux, adjusted_density;
};

struct phase_velocity {
    double gas, liquid;
};

DARTS_PIPE_HD inline phase_velocity velocity(const phase_face& f)
{
    phase_velocity v{0.0, 0.0};
    if (f.sg != 0.0)
        v.gas = (f.c0 * f.mass_flux + f.rl * f.drift) / f.adjusted_density;
    if (f.sl > 0.0)
        v.liquid = ((1.0 - f.c0 * f.sg) * f.mass_flux - f.sg * f.rg * f.drift)
                 / (f.sl * f.adjusted_density);
    return v;
}

// Differentiate only the local face fields. Accepted profile/drift coefficients
// are frozen; their derivatives are intentionally excluded.
DARTS_PIPE_HD inline phase_velocity velocity_derivative(
    const phase_face& f, const phase_face_derivative& d)
{
    phase_velocity v{0.0, 0.0};
    if (f.sg != 0.0)
        v.gas = (f.c0 * (d.mass_flux * f.adjusted_density - d.adjusted_density * f.mass_flux)
                 + f.drift * (d.rl * f.adjusted_density - d.adjusted_density * f.rl))
                / (f.adjusted_density * f.adjusted_density);
    if (f.sl > 0.0) {
        const double den = f.sl * f.adjusted_density;
        const double dden = d.sl * f.adjusted_density + f.sl * d.adjusted_density;
        const double num = (1.0 - f.c0 * f.sg) * f.mass_flux - f.sg * f.rg * f.drift;
        const double dnum = -f.c0 * d.sg * f.mass_flux + (1.0 - f.c0 * f.sg) * d.mass_flux
                           - f.drift * (d.sg * f.rg + f.sg * d.rg);
        v.liquid = (dnum * den - num * dden) / (den * den);
    }
    return v;
}

// Fanning Colebrook solve: u + 4*log10(roughness/3.7065 + 1.2613*u/Re) = 0,
// where u=1/sqrt(f_F) and f_F=f_Darcy/4. Start at f_F=0.005 and halve u for
// nonpositive proposals to keep the logarithm defined. Stop at relative change
// 1e-13 or 30 iterations and return the final estimate without a convergence flag.
// The friction dispatcher uses this for Re>=2400 and laminar friction below it.
DARTS_PIPE_HD inline double colebrook_fanning(double reynolds, double roughness)
{
    double u = 1.0 / ::sqrt(0.005);
    const double coefficient = 1.2613 / reynolds;
    for (int k = 0; k < 30; ++k) {
        const double arg = roughness / 3.7065 + coefficient * u;
        const double residual = u + 4.0 * ::log10(arg);
        const double derivative = 1.0 + 4.0 * coefficient / (::log(10.0) * arg);
        double candidate = u - residual / derivative;
        if (candidate <= 0.0) candidate = u / 2.0;
        if (::fabs(candidate - u) <= 1e-13 * u) {
            u = candidate;
            break;
        }
        u = candidate;
    }
    return 1.0 / (u * u);
}

struct mixture_properties {
    double density, adjusted_density;
};

// Mobile-mixture density is normalized by sG+sL. The adjusted density retains
// (1-C0*sG)*rhoL; immobile holdup is not a separate solid-blockage closure.
DARTS_PIPE_HD inline mixture_properties mixture(double sg, double sl, double rg, double rl, double c0)
{
    return {(sg * rg + sl * rl) / (sg + sl), c0 * sg * rg + (1 - c0 * sg) * rl};
}

DARTS_PIPE_HD inline mixture_properties mixture_derivative(
    double sg, double sl, double rg, double rl, double c0,
    double dsg, double dsl, double drg, double drl)
{
    const double den = sg + sl, num = sg * rg + sl * rl;
    return {((dsg * rg + sg * drg + dsl * rl + sl * drl) * den - (dsg + dsl) * num) / (den * den),
            c0 * (dsg * rg + sg * drg) - c0 * dsg * rl + (1 - c0 * sg) * drl};
}

// Pressures are Pa, distances m and timestep s; output is kg/m2/s.
// Convective transport and previous momentum are accepted-state quantities.
DARTS_PIPE_HD inline double mixture_mass_flux(
    double left_pressure, double right_pressure, double distance, double gravity_projection,
    double density, double weight, double previous_density, double previous_velocity,
    double left_transport, double right_transport, double area, double timestep)
{
    return -weight * (right_pressure - left_pressure) / distance
           + weight * gravity_projection * density
           - weight * ((right_transport - left_transport) / (area * distance)
                       - previous_density * previous_velocity / timestep);
}

DARTS_PIPE_HD inline double mixture_mass_flux_derivative(
    double left_pressure_derivative, double right_pressure_derivative,
    double density_derivative, double distance, double gravity_projection, double weight)
{
    return -weight * (right_pressure_derivative - left_pressure_derivative) / distance
           + weight * gravity_projection * density_derivative;
}

} // namespace darts_pipe

#undef DARTS_PIPE_HD
