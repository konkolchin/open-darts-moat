#pragma once

#include <cmath>
#include <cfloat>
#include "pipe_kernels.h"

namespace darts_pipe {

enum class drift_flux_model { shi, tang_olgas, tang_tuffp, bai, bhagwat_ghajar, bravo };

struct drift_flux_parameters {
    drift_flux_model model = drift_flux_model::shi;
    double diameter = 0.1, relative_roughness = 0.0005, gravity = 9.80665;
    double profile_max = 1.2, flooding_multiplier = 1.0;
};

struct accepted_face {
    double sg, sl, rg, rl, mug, mul, vm, vg, vl, sigma, inclination;
};

struct drift_flux_coefficients {
    double profile = 1.0, drift = 0.0, kutateladze = 0.0, capillary_velocity = 0.0;
};

double clamp(double x, double lo, double hi);

// Wang et al. (2014) supercritical-CO2 correlation, adopted by Bai et al.
// Returns a Darcy factor; the momentum closure uses Fanning = Darcy / 4.
double wang_darcy(double re, double roughness);

double fanning_friction(double re, double roughness, bool wang);

// Gas superficial Froude number for the B&G-family closure. theta is measured
// from horizontal; jg is m/s, densities kg/m3, diameter m and gravity m/s2.
double gas_froude(double jg, double rg, double rl,
                                              double theta, double diameter, double gravity);

drift_flux_coefficients drift_flux_closure(
    const accepted_face& f, const drift_flux_parameters& p, bool enable_profile, bool enable_drift);

} // namespace darts_pipe
