#pragma once
#include <cmath>

#include "dfm_friction.h"

/// Friction term F(G) of the face residual [kg/m2/s2], its slope dF/dG and its secant F/G [1/s].
struct dfm_fric
{
  value_t F, FG, sec;
};

/// Current wall friction of one face: F = Phi(G)/rho_M = k phi(Re) G with k = kappa mu_M/(d rho_M) and
/// Re = |G| d/mu_M. Colebrook's u carries over as the warm start of the next evaluation.
struct dfm_wall_friction
{
  const dfm_params& P;
  value_t k, d_mu, u = 1.0 / std::sqrt(0.005);
  DFM_HD dfm_wall_friction(const dfm_params& P_, value_t rhoM, value_t muM)
      : P(P_), k(P_.kappa * muM / (P_.diam * rhoM)), d_mu(P_.diam / muM) {}
  DFM_HD dfm_fric operator()(value_t G)
  {
    const value_t Re = std::fabs(G) * d_mu;
    const dfm_phi f = dfm_friction_phi(P, Re, u);
    return {k * f.phi * G, k * (f.phi + Re * f.dphi), k * f.phi};
  }
};

/// Face root and what the derivative columns and the out rows need from it.
struct dfm_face_root
{
  value_t G;      ///< root [kg/m2/s]
  value_t RG;     ///< outer slope dR/dG [1/s]; its friction part is the secant where G flipped against flow_sign
  value_t F, R;   ///< friction term and residual at G [kg/m2/s2]; at the last iterate unless DFM_OK
  index_t nit;    ///< face-solve iterations
  uint8_t status; ///< DFM_OK, DFM_MAXIT or DFM_NONFINITE
};

/// The face-solve stop |dG| <= DFM_FACE_TOL max(|G|, rho_M 1e-3 m/s) and its evaluation cap, also those of the
/// fully implicit per-well Newton
constexpr value_t DFM_FACE_TOL = 1e-10;
constexpr index_t DFM_FACE_MAXIT = 30;

/// Face-local Newton on R(G) = G/dt + F(G) - b. With F increasing and F(G) G >= 0, the root is unique for a continuous
/// phi (dfm_face_momentum handles the step law's jump) and lies in [0, dt b]: Newton from the closed form w0 b, capped
/// by the laminar closed form, bisecting any step that leaves the shrinking bracket or does not halve the step before
/// last, until DFM_FACE_TOL or DFM_FACE_MAXIT evaluations. The inner Newton keeps dF/dG; where G flipped
/// against the nonzero committed sign, the outer slope takes the secant F/G instead: near G = 0 at large dt the root
/// behaves as sign(b)|b|^(1/alpha), whose exact slope sends the outer Newton through zero at every iteration.
template <class FR>
DFM_HD dfm_face_root dfm_face_newton(FR& fr, value_t b, value_t w0, value_t dt, value_t rhoM, int8_t sign,
                                     bool safeguard)
{
  value_t lo = b < 0.0 ? dt * b : 0.0, hi = b < 0.0 ? 0.0 : dt * b, G = w0 * b;
  // phi >= 16 bounds |root| by the laminar closed form Gl, so a start beyond it moves there; the bracket stays, because
  // a laminar Newton step lands on Gl only up to rounding and a bracket ending at Gl would reject it
  const value_t Gl = b / (1.0 / dt + fr(0.0).sec);
  G = b < 0.0 ? (G < Gl ? Gl : G) : (G > Gl ? Gl : G);  // comparisons keep a NaN start
  G = G < lo ? lo : (G > hi ? hi : G);                   // w0 <= dt holds only up to rounding
  dfm_face_root r{G, 0.0, 0.0, 0.0, 0, DFM_MAXIT};
  dfm_fric e{};
  value_t dG1 = hi - lo, dG2 = dG1;  // the last two steps
  while (r.nit < DFM_FACE_MAXIT)
  {
    r.nit++;
    e = fr(G);
    r.F = e.F;
    r.R = (G / dt + e.F) - b;
    if (!std::isfinite(r.R) || !std::isfinite(e.FG))
    {
      r.status = DFM_NONFINITE;
      G = NAN;  // non-finite input reaches the outputs
      break;
    }
    if (r.R < 0.0) lo = G; else hi = G;
    value_t Gn = G - r.R / (1.0 / dt + e.FG);
    // inclusive, since G is a bracket end and a converged step can round onto it; the halving test (rtsafe) breaks
    // the 2-cycles between the laminar and the turbulent branch that the bracket test alone admits
    if (!(Gn >= lo && Gn <= hi) || std::fabs(Gn - G) > 0.5 * std::fabs(dG2)) Gn = 0.5 * (lo + hi);
    const value_t dG = Gn - G;
    dG2 = dG1, dG1 = dG;
    G = Gn;
    if (std::fabs(dG) <= DFM_FACE_TOL * std::fmax(std::fabs(G), rhoM * 1e-3))
    {
      r.status = DFM_OK;
      break;
    }
  }
  // slopes and residual at the returned root; at the last iterate they would depend on the iteration path
  if (r.status == DFM_OK) e = fr(G), r.F = e.F, r.R = (G / dt + e.F) - b;
  const int8_t s = (G > 0.0) - (G < 0.0);
  r.G = G;
  r.RG = 1.0 / dt + (safeguard && sign != 0 && s != sign ? e.sec : e.FG);
  return r;
}

/// Momentum stage of dfm_interface<face_newton, ·>, value pass: the root of the face momentum residual with the
/// momentum flux lagged in S_m, b = -(p_b - p_a)/dz + g cos(theta) rho_M - S_m; dp = p_b - p_a [Pa], dt [s], sign =
/// flow_sign of the face. The step law (re_lo == re_hi) makes R jump up at |G| = Gj = re_hi mu/d, as phi(re_hi) > 16
/// for re_hi above about 1120; a b inside the jump has no root, and the solution is Gj itself, which does not move with
/// X (RG infinite).
DFM_HD inline dfm_face_root dfm_face_momentum(const dfm_params& P, value_t dp, value_t dz, value_t gcos, value_t rhoM,
                                              value_t Sm, value_t w0, value_t muM, value_t dt, int8_t sign)
{
  dfm_wall_friction fr(P, rhoM, muM);
  const value_t b = ((-dp) / dz + gcos * rhoM) - Sm;
  if (P.re_lo == P.re_hi)
  {
    // phi at re_hi itself: |Gj| d/mu can round below it, onto the laminar branch
    const value_t Gj = std::copysign(P.re_hi / fr.d_mu, b), phi_t = dfm_friction_phi(P, P.re_hi, fr.u).phi;
    if (((Gj / dt + fr.k * 16.0 * Gj) - b < 0.0) != ((Gj / dt + fr.k * phi_t * Gj) - b < 0.0))
      return {Gj, INFINITY, b - Gj / dt, 0.0, 1, DFM_OK};
  }
  return dfm_face_newton(fr, b, w0, dt, rhoM, sign, P.safeguard);
}

/// Column j of dG/dX by the implicit function theorem: (db_j + (Phi/rho_M^2) drho_M_j)/R_G, where
/// db_j = -ddp_j/dz + g cos(theta) drho_M_j; ddp_j = d(p_b - p_a)/dX_j from the PRES rows, drho_M_j from SAT and GRAV.
DFM_HD inline value_t dfm_face_dG(const dfm_face_root& r, value_t rhoM, value_t dz, value_t gcos, value_t ddp,
                                  value_t drhoM)
{
  return (((-ddp) / dz + gcos * drhoM) + (r.F / rhoM) * drhoM) / r.RG;
}
