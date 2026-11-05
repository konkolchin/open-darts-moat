#pragma once

#include <cmath>

#ifdef __CUDACC__
#define DARTS_PIPE_HD __host__ __device__ inline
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

DARTS_PIPE_HD phase_velocity velocity(const phase_face& f);

// Differentiate only the local face fields. Accepted profile/drift coefficients
// are frozen; their derivatives are intentionally excluded.
DARTS_PIPE_HD phase_velocity velocity_derivative(
    const phase_face& f, const phase_face_derivative& d);

// Fanning Colebrook solve: u + 4*log10(roughness/3.7065 + 1.2613*u/Re) = 0,
// where u=1/sqrt(f_F) and f_F=f_Darcy/4. Start at f_F=0.005 and halve u for
// nonpositive proposals to keep the logarithm defined. Stop at relative change
// 1e-13 or 30 iterations and return the final estimate without a convergence flag.
// The friction dispatcher uses this for Re>=2400 and laminar friction below it.
DARTS_PIPE_HD double colebrook_fanning(double reynolds, double roughness);

struct mixture_properties {
    double density, adjusted_density;
};

// Mobile-mixture density is normalized by sG+sL. The adjusted density retains
// (1-C0*sG)*rhoL; immobile holdup is not a separate solid-blockage closure.
DARTS_PIPE_HD mixture_properties mixture(double sg, double sl, double rg, double rl, double c0);

DARTS_PIPE_HD mixture_properties mixture_derivative(
    double sg, double sl, double rg, double rl, double c0,
    double dsg, double dsl, double drg, double drl);

// Pressures are Pa, distances m and timestep s; output is kg/m2/s.
// Convective transport and previous momentum are accepted-state quantities.
DARTS_PIPE_HD double mixture_mass_flux(
    double left_pressure, double right_pressure, double distance, double gravity_projection,
    double density, double weight, double previous_density, double previous_velocity,
    double left_transport, double right_transport, double area, double timestep);

DARTS_PIPE_HD double mixture_mass_flux_derivative(
    double left_pressure_derivative, double right_pressure_derivative,
    double density_derivative, double distance, double gravity_projection, double weight);

#ifdef __CUDACC__
#include "pipe_kernels.inl"
#endif

} // namespace darts_pipe

#undef DARTS_PIPE_HD
