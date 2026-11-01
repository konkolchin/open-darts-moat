#pragma once

#include <cmath>
#include <cfloat>
#include "pipe_kernels.h"

#ifdef __CUDACC__
#define DARTS_CORRELATION_HD __host__ __device__
#else
#define DARTS_CORRELATION_HD
#endif

namespace darts_pipe {

enum class drift_model { shi, tang_olgas, tang_tuffp, bai, bhagwat_ghajar, bravo };

struct drift_parameters {
    drift_model model = drift_model::shi;
    double diameter = 0.1, relative_roughness = 0.0005, gravity = 9.80665;
    double profile_max = 1.2, flooding_multiplier = 1;
};

struct accepted_face {
    double sg, sl, rg, rl, mug, mul, vm, vg, vl, sigma, inclination;
};

struct drift_coefficients {
    double profile = 1, drift = 0, kutateladze = 0, capillary_velocity = 0;
};

DARTS_CORRELATION_HD inline double clamp(double x, double lo, double hi)
{
    return ::fmin(::fmax(x, lo), hi);
}

// Wang et al. (2014) supercritical-CO2 correlation, adopted by Bai et al.
// Returns a Darcy factor; the momentum closure uses Fanning = Darcy / 4.
DARTS_CORRELATION_HD inline double wang_darcy(double re, double roughness)
{
    if (re <= 0) return 0;
    if (re < 2400) return 64 / re;
    const double inner = ::pow(roughness / 29.36, 0.95) + ::pow(18.35 / re, 1.108);
    const double argument = roughness / 1.72 - (9.26 / re) * ::log10(inner);
    if (argument <= 0) return 4 * colebrook_fanning(re, roughness);
    return ::pow(-2.34 * ::log10(argument), -2);
}

DARTS_CORRELATION_HD inline double fanning_friction(double re, double roughness, bool wang)
{
    if (wang) return wang_darcy(re, roughness) / 4;
    if (re <= 0) return 0;
    if (re < 2400) return 16 / re;
    return colebrook_fanning(re, roughness);
}

// Gas superficial Froude number for the B&G-family closure. theta is measured
// from horizontal; jg is m/s, densities kg/m3, diameter m and gravity m/s2.
DARTS_CORRELATION_HD inline double gas_froude(double jg, double rg, double rl,
                                              double theta, double diameter, double gravity)
{
    if (rl - rg <= 0 || ::cos(theta) <= DBL_EPSILON) return HUGE_VAL;
    return ::sqrt(rg / (rl - rg)) * ::fabs(jg) / ::sqrt(gravity * diameter * ::cos(theta));
}

DARTS_CORRELATION_HD inline drift_coefficients drift_closure(
    const accepted_face& f, const drift_parameters& p, bool enable_profile, bool enable_drift)
{
    drift_coefficients out;
    if (f.sg <= 0 || f.sl <= 0) return out;
    const double pi = 3.14159265358979323846;
    // Geometry uses inclination from downward vertical; these correlations use
    // theta from horizontal. Positive pipe velocity follows the segment order.
    const double theta = f.inclination - pi / 2;
    double jg = f.sg * f.vg, jl = f.sl * f.vl;
    const double superficial = jg + jl;
    // Bravo et al., Geothermics 143, 103862, equations 11-12:
    // DOI 10.1016/j.geothermics.2026.103862. The fit uses speed magnitude,
    // reference speed 1 m/s and viscosity 0.001 Pa.s, with first-power ratios.
    // It is based on water/nitrogen at 20-180 degC; hotter steam is extrapolation.
    if (p.model == drift_model::bravo) {
        if (enable_profile) out.profile = 1 + 0.5 * ::exp(-0.5 * ::fabs(superficial));
        if (enable_drift) {
            const double cosine = ::cos(f.inclination);
            const double direction = cosine > 0 ? -1.0 : (cosine < 0 ? 1.0 : 0.0);
            out.drift = direction * 1.53
                * ::pow(::fmax(f.sigma * p.gravity * (f.rl - f.rg), 0.0) / (f.rl * f.rl), 0.25)
                * (0.001 / f.mul) * ::fabs(superficial) * ::sqrt(clamp(1 - f.sg, 0, 1));
        }
        return out;
    }
    if (jg == 0 && jl == 0) {
        jg = f.sg * f.vm;
        jl = f.sl * f.vm;
    }
    const bool bai = p.model == drift_model::bai;
    if (bai || p.model == drift_model::bhagwat_ghajar) {
        const double rho = bai ? (f.sg * f.rg + f.sl * f.rl) / (f.sg + f.sl) : f.rl;
        const double mu = bai ? (f.sg * f.mug + f.sl * f.mul) / (f.sg + f.sl) : f.mul;
        const double re = rho * ::fabs(f.vm) * p.diameter / ::fmax(mu, DBL_EPSILON);
        const double ff = fanning_friction(re, p.relative_roughness, bai);
        const double total = ::fabs(jg) + ::fabs(jl);
        const double beta = total <= 0 ? 0 : ::fabs(jg) / total;
        const double mass = f.rg * ::fabs(jg) + f.rl * ::fabs(jl);
        const double quality = mass <= 0 ? 0 : f.rg * ::fabs(jg) / mass;
        const double fr = gas_froude(jg, f.rg, f.rl, theta, p.diameter, p.gravity);
        const double degrees = theta * (180 / pi);
        const double ratio = f.rg / f.rl, cosine = ::cos(theta);
        if (enable_profile) {
            const double c01 = degrees >= -50 && degrees <= 0 && fr <= 0.1 ? 0 :
                0.2 * (1 - ::sqrt(ratio)) * (::pow(2.6 - beta, 0.15) - ::sqrt(::fmax(ff, 0)))
                * ::pow(1 - quality, 1.5);
            const double base = ::sqrt(::fmax((1 + ratio * ratio * cosine)
                / ::fmax(1 + cosine, DBL_EPSILON), DBL_EPSILON));
            // Bai equation 13 uses sL^(2/5) as the exponent of base. This is
            // distinct from multiplying sL by 2/5 in B&G equation 10; the power
            // convention is explicit here for both configured B&G-family models.
            out.profile = (2 - ratio * ratio) / (1 + ::pow(re / 1000, 2))
                + (::pow(base, ::pow(f.sl, 0.4)) + c01)
                / (1 + ::pow(1000 / ::fmax(re, DBL_EPSILON), 2));
        }
        if (enable_drift) {
            const double viscosity_ratio = f.mul / 0.001;
            const double c2 = viscosity_ratio > 10 ? ::pow(0.434 / ::log10(viscosity_ratio), 0.15) : 1;
            const double la = ::sqrt(f.sigma / (p.gravity * (f.rl - f.rg))) / p.diameter;
            const double c3 = (bai ? la > 0.025 : la < 0.025) ? ::pow(la / 0.025, 0.9) : 1;
            const bool negative = degrees >= -50 && (bai ? degrees <= 0 : degrees < 0) && fr <= 0.1;
            out.drift = (0.35 * ::sin(theta) + 0.45 * cosine)
                * ::sqrt(p.gravity * p.diameter * (f.rl - f.rg) / f.rl)
                * (bai ? f.sl : ::sqrt(f.sl)) * c2 * c3 * (negative ? -1 : 1);
        }
        return out;
    }
    const bool tang = p.model == drift_model::tang_olgas || p.model == drift_model::tang_tuffp;
    const bool tuffp = p.model == drift_model::tang_tuffp;
    const double nb = p.diameter * p.diameter * p.gravity * (f.rl - f.rg) / f.sigma;
    out.kutateladze = tang ? clamp(3.587 - 19.105 / (::sqrt(nb) + 3.333), 0, 3.2)
        : ::sqrt(142 / ::sqrt(nb) * (::sqrt(1 + nb / (142 * 142 * 0.008)) - 1));
    out.capillary_velocity = ::pow(p.gravity * f.sigma * (f.rl - f.rg) / (f.rl * f.rl), 0.25);
    const double gas_flooding = out.kutateladze * ::sqrt(f.rl / f.rg) * out.capillary_velocity;
    const double a = tang ? (tuffp ? 1.088 : 1.0) : p.profile_max;
    // Shi interpolates/extrapolates the anchor-point parameters at Cmax=1 and
    // Cmax=1.2. The admissible configuration interval is [1, 1.5]; extrapolation
    // outside the anchors is a modeling choice, not additional calibration data.
    const double b = tang ? (tuffp ? 0.833 : 0.773) : 2 / a - 1.0667;
    if (enable_profile) {
        const double flood = (tang ? 1 : p.flooding_multiplier) * f.sg * ::fabs(f.vm) / gas_flooding;
        // T2Well bounds beta to [0, 1]; the Shi branch also bounds eta.
        const double beta = clamp(::fmax(f.sg, flood), 0, 1);
        double eta = (beta - b) / (1 - b);
        if (!tang) eta = clamp(eta, 0, 1);
        out.profile = a / (1 + (a - 1) * ::fmin(eta * eta, 1));
    }
    if (!enable_drift) return out;
    const double a1 = tang ? (tuffp ? 0.577 : 0.591) : 0.06;
    const double a2 = tang ? (tuffp ? 0.769 : 0.786) : 0.21 + (a - 1) / 0.2 * (0.12 - 0.21);
    // Smooth cosine transition from bubble rise (1.53) to film flooding (C0*Ku).
    // Disabling the profile parameter still permits nonzero drift with C0=1.
    double k = 1.53;
    if (f.sg > a1) {
        if (f.sg < a2) k += (out.profile * out.kutateladze - 1.53) / 2
                             * (1 - ::cos(pi * (f.sg - a1) / (a2 - a1)));
        else k = out.profile * out.kutateladze;
    }
    const double rg = ::fmax(f.rg, DBL_EPSILON), rl = ::fmax(f.rl, DBL_EPSILON);
    const double denominator = out.profile * f.sg * ::sqrt(rg / rl) + 1 - out.profile * f.sg;
    if (tang) {
        const double mu = ::fmax(f.mul, DBL_EPSILON);
        const double vdv = (1 - out.profile * f.sg) * out.capillary_velocity * k / ::fmax(denominator, DBL_EPSILON);
        const double nl = mu / ::fmax((rl - rg) * ::pow(p.diameter, 1.5) * ::sqrt(p.gravity), DBL_EPSILON);
        const double neo = p.gravity * (rl - rg) * p.diameter * p.diameter / ::fmax(f.sigma, DBL_EPSILON);
        const double vdh = ::sqrt(p.gravity * p.diameter)
            * ((tuffp ? 1.981 : 1.968) - 1.759 * ::pow(nl, 0.477) / ::fmax(::pow(neo, 0.574), DBL_EPSILON))
            * f.sg * f.sl;
        const double argument = 50 * ::sin(theta + (tuffp ? 2.303 : 2.3) * f.vm * pi / 180);
        const double transition = 1 - 2 / (1 + ::exp(clamp(argument, -700, 700)));
        const double re = ::fabs(f.vm) * rl * p.diameter / mu;
        out.drift = ((tuffp ? 1.017 : 1) * vdv * ::sin(theta) + transition * vdh * ::cos(theta))
                    * (1 + 1000 / (re + 1000));
    } else {
        // Shi mist-regime adjustment f(G,X): X is gas mass fraction and G is
        // mobile-mixture mass flux magnitude [kg/m2/s]. X does not include C0;
        // an alternative C0-weighted definition has not been established here.
        const double quality = f.sg * f.rg / (f.sg * f.rg + f.sl * f.rl);
        const double mass = (f.sg * f.rg + f.sl * f.rl) / (f.sg + f.sl) * ::fabs(f.vm);
        const double dm = 0.001 * (quality * (300 - 700) - mass * (1 - 0.94) + (700 - 0.94 * 300))
            / ::sqrt(::pow(0.94 - 1, 2) + ::pow(0.001 * 700 - 0.001 * 300, 2));
        const double mist = ::fmax(0, 1 - ::fmin(1, mass / 300) * ::exp(-199 * dm * ::fabs(dm)));
        const double m0 = 1.85 + (a - 1) / 0.2 * (1.27 - 1.85);
        const double n1 = 0.21 + (a - 1) / 0.2 * (0.24 - 0.21);
        const double n2 = 0.95 + (a - 1) / 0.2 * (1.08 - 0.95);
        const double orientation = m0 * ::pow(::cos(f.inclination), n1) * ::pow(1 + ::sin(f.inclination), n2);
        // Upward gas slip is negative in downward-positive pipe coordinates.
        out.drift = -(1 - out.profile * f.sg) * out.capillary_velocity * k * orientation * mist / denominator;
    }
    return out;
}

} // namespace darts_pipe

#undef DARTS_CORRELATION_HD
