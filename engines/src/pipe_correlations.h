#pragma once

#include <cmath>
#include <cfloat>
#include "pipe_kernels.h"

#ifdef __CUDACC__
#define DARTS_CORRELATION_HD __host__ __device__ inline
#else
#define DARTS_CORRELATION_HD
#endif

namespace darts_pipe {

enum class drift_flux_model { shi, tang_olgas, tang_tuffp, bai, bhagwat_ghajar, bravo };

struct drift_flux_parameters {
    drift_flux_model model = drift_flux_model::shi;
    double diameter = 0.1, relative_roughness = 0.0005, gravity = 9.80665;
    double profile_max = 1.2, flooding_multiplier = 1;
};

struct accepted_face {
    double sg, sl, rg, rl, mug, mul, vm, vg, vl, sigma, inclination;
};

struct drift_flux_coefficients {
    double profile = 1, drift = 0, kutateladze = 0, capillary_velocity = 0;
};

DARTS_CORRELATION_HD double clamp(double x, double lo, double hi);

// Wang et al. (2014) supercritical-CO2 correlation, adopted by Bai et al.
// Returns a Darcy factor; the momentum closure uses Fanning = Darcy / 4.
DARTS_CORRELATION_HD double wang_darcy(double re, double roughness);

DARTS_CORRELATION_HD double fanning_friction(double re, double roughness, bool wang);

// Gas superficial Froude number for the B&G-family closure. theta is measured
// from horizontal; jg is m/s, densities kg/m3, diameter m and gravity m/s2.
DARTS_CORRELATION_HD double gas_froude(double jg, double rg, double rl,
                                              double theta, double diameter, double gravity);

DARTS_CORRELATION_HD drift_flux_coefficients drift_flux_closure(
    const accepted_face& f, const drift_flux_parameters& p, bool enable_profile, bool enable_drift);

#ifdef __CUDACC__
#include "pipe_correlations.inl"
#endif

} // namespace darts_pipe

#undef DARTS_CORRELATION_HD
