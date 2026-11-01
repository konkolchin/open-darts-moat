#pragma once
#include <cmath>

#include "dfm_well.h"

/// phi = f Re, the Fanning friction factor times the Reynolds number, and dphi/dRe. Friction enters the face residual
/// as kappa mu phi(Re) G/(d rho), which is smooth through G = 0 because phi is 16 on the laminar branch.
struct dfm_phi
{
  value_t phi, dphi;
};

/// u = f^-1/2 of the Colebrook-White Fanning factor: Newton on F(u) = u + 4 log10(rr/3.7065 + 1.2613 u/Re) from u,
/// with the steps and the |du| <= 1e-13 u stop of darts.pipes._velocity._colebrook_fanning. F is increasing and
/// concave, so Newton converges from any u > 0, but a start far from the root can need more than its 30 steps;
/// bisection then finishes deterministically. NaN outside that function's range 0 <= rr < 3.7065.
DFM_HD inline value_t dfm_colebrook_u(value_t Re, value_t rr, value_t u)
{
  if (!(rr >= 0.0 && rr < 3.7065)) return NAN;  // from 3.7065 on, F(u) > 0 for every u > 0
  const value_t c = 1.2613 / Re;
  for (int it = 0; it < 30; it++)
  {
    const value_t a = rr / 3.7065 + c * u;
    value_t un = u - (u + 4.0 * std::log10(a)) / (1.0 + 4.0 * c / (std::log(10.0) * a));
    if (un <= 0) un = u / 2;
    const bool done = std::fabs(un - u) <= 1e-13 * u;
    u = un;
    if (done) return u;
  }
  auto F = [&](value_t v) { return v + 4.0 * std::log10(rr / 3.7065 + c * v); };
  value_t lo = 0.0, hi = 1.0;  // F(0+) < 0 in that range; the caps bind only on non-finite or extreme input
  for (int it = 0; it < 64 && F(hi) < 0.0; it++) hi *= 2.0;
  for (int it = 0; it < 100 && hi - lo > 1e-13 * hi; it++)
  {
    const value_t m = 0.5 * (lo + hi);
    if (F(m) < 0.0) lo = m; else hi = m;
  }
  return hi;
}

/// Colebrook phi and dphi/dRe; u is the start in and the root out. With F_u = 1 + c and F_Re = -c u/Re,
/// c = 4 (1.2613/Re)/(ln 10 a), the implicit function theorem gives dphi/dRe = d(Re/u^2)/dRe = f (1 - c)/(1 + c).
DFM_HD inline dfm_phi dfm_colebrook_phi(value_t Re, value_t rr, value_t& u)
{
  u = dfm_colebrook_u(Re, rr, u);
  const value_t cr = 1.2613 / Re, c = 4.0 * cr / (std::log(10.0) * (rr / 3.7065 + cr * u)), f = 1.0 / (u * u);
  return {f * Re, f * (1.0 - c) / (1.0 + c)};
}

/// Pipe.wang_darcy_friction_factor (Wang et al. 2014, Darcy) over 4, the Fanning convention of the other laws. Its
/// log argument A is positive for Re >= 2400 and rr >= 0; elsewhere Colebrook replaces it, as the Python fallback does.
DFM_HD inline dfm_phi dfm_wang_phi(value_t Re, value_t rr, value_t& u)
{
  const value_t q = std::pow(18.35 / Re, 1.108), B = std::pow(rr / 29.36, 0.95) + q;
  const value_t A = rr / 1.72 - (9.26 / Re) * std::log10(B);
  if (A <= 0.0) return dfm_colebrook_phi(Re, rr, u);
  const value_t L = std::log10(A), f = std::pow(-2.34 * L, -2.0) / 4.0, ln10 = std::log(10.0);
  const value_t dA = (9.26 / (Re * Re)) * (std::log10(B) + 1.108 * q / (B * ln10));  // dA/dRe
  return {f * Re, f * (1.0 - 2.0 * Re * dA / (A * ln10 * L))};
}

/// phi(Re) of the implicit presets: 16 below re_lo, the turbulent law of P from re_hi on, and a C1 cosine blend in
/// between; re_lo == re_hi is a step and never divides. u: Colebrook start in, root out.
DFM_HD inline dfm_phi dfm_friction_phi(const dfm_params& P, value_t Re, value_t& u)
{
  if (Re < P.re_lo) return {16.0, 0.0};
  const dfm_phi t = P.friction_model == 1 ? dfm_wang_phi(Re, P.rough_rel, u) : dfm_colebrook_phi(Re, P.rough_rel, u);
  if (Re >= P.re_hi) return t;
  const value_t pi = 3.141592653589793, h = P.re_hi - P.re_lo, x = pi * (Re - P.re_lo) / h;
  const value_t w = 0.5 * (1.0 - std::cos(x)), dw = 0.5 * pi * std::sin(x) / h;
  return {16.0 + w * (t.phi - 16.0), w * t.dphi + dw * (t.phi - 16.0)};
}
