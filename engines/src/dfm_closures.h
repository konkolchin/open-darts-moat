#pragma once
#include <cfloat>
#include <cmath>
#include <type_traits>

#include "dfm_well.h"

/// Forward-mode dual number: a value and its partials over N face quantities. The closures use N = 5 over
/// q = (G, ŝ_G, ŝ_L, rho_G, rho_L), so N does not grow with n_vars and no array has a runtime length.
/// Mixed operations give a scalar no partials, so 0 * inf never enters them.
template <int N> struct dual
{
  value_t v, d[N];
  DFM_HD dual(value_t x = 0.0) : v(x), d{} {}
};

DFM_HD inline value_t val(value_t x) { return x; }
template <int N> DFM_HD value_t val(const dual<N>& a) { return a.v; }

/// f(a) by the chain rule, given f = f(a.v) and df = f'(a.v).
template <int N> DFM_HD dual<N> chain(const dual<N>& a, value_t f, value_t df)
{
  dual<N> r(f);
  for (int i = 0; i < N; i++) r.d[i] = df * a.d[i];
  return r;
}

template <int N> DFM_HD dual<N> operator-(const dual<N>& a) { return chain(a, -a.v, -1.0); }
template <int N> DFM_HD dual<N> operator+(const dual<N>& a, const dual<N>& b)
{
  dual<N> r(a.v + b.v);
  for (int i = 0; i < N; i++) r.d[i] = a.d[i] + b.d[i];
  return r;
}
template <int N> DFM_HD dual<N> operator-(const dual<N>& a, const dual<N>& b) { return a + (-b); }
template <int N> DFM_HD dual<N> operator*(const dual<N>& a, const dual<N>& b)
{
  dual<N> r(a.v * b.v);
  for (int i = 0; i < N; i++) r.d[i] = a.d[i] * b.v + a.v * b.d[i];
  return r;
}
template <int N> DFM_HD dual<N> operator/(const dual<N>& a, const dual<N>& b)
{
  dual<N> r(a.v / b.v);
  for (int i = 0; i < N; i++) r.d[i] = (a.d[i] - r.v * b.d[i]) / b.v;
  return r;
}
template <int N> DFM_HD dual<N> operator+(const dual<N>& a, value_t b) { return chain(a, a.v + b, 1.0); }
template <int N> DFM_HD dual<N> operator+(value_t a, const dual<N>& b) { return chain(b, a + b.v, 1.0); }
template <int N> DFM_HD dual<N> operator-(const dual<N>& a, value_t b) { return chain(a, a.v - b, 1.0); }
template <int N> DFM_HD dual<N> operator-(value_t a, const dual<N>& b) { return chain(b, a - b.v, -1.0); }
template <int N> DFM_HD dual<N> operator*(const dual<N>& a, value_t b) { return chain(a, a.v * b, b); }
template <int N> DFM_HD dual<N> operator*(value_t a, const dual<N>& b) { return chain(b, a * b.v, a); }
template <int N> DFM_HD dual<N> operator/(const dual<N>& a, value_t b) { return chain(a, a.v / b, 1.0 / b); }
template <int N> DFM_HD dual<N> operator/(value_t a, const dual<N>& b)
{
  const value_t r = a / b.v;
  return chain(b, r, -r / b.v);
}

template <int N> DFM_HD dual<N> sqrt(const dual<N>& a)
{
  const value_t s = sqrt(a.v);
  return chain(a, s, 0.5 / s);
}
template <int N> DFM_HD dual<N> log(const dual<N>& a) { return chain(a, log(a.v), 1.0 / a.v); }
template <int N> DFM_HD dual<N> log10(const dual<N>& a) { return chain(a, log10(a.v), 1.0 / (a.v * log(10.0))); }
template <int N> DFM_HD dual<N> exp(const dual<N>& a)
{
  const value_t e = exp(a.v);
  return chain(a, e, e);
}
template <int N> DFM_HD dual<N> sin(const dual<N>& a) { return chain(a, sin(a.v), cos(a.v)); }
template <int N> DFM_HD dual<N> cos(const dual<N>& a) { return chain(a, cos(a.v), -sin(a.v)); }
/// a^c for a constant c; the slope c a^(c-1) stays finite at a = 0 for c >= 1.
template <int N> DFM_HD dual<N> pow(const dual<N>& a, value_t c)
{
  return chain(a, pow(a.v, c), c * pow(a.v, c - 1.0));
}
template <int N> DFM_HD dual<N> fabs(const dual<N>& a) { return a.v < 0.0 ? -a : a; }

/// Sum of the partials of f times one derivative column dq of its coordinates: a total derivative.
template <int N> DFM_HD value_t dfm_dot(const dual<N>& f, const value_t (&dq)[N])
{
  value_t s = 0.0;
  for (int i = 0; i < N; i++) s += f.d[i] * dq[i];
  return s;
}

/// min(a, b) joined over |a - b| < e by (a + b)/2 - ((a - b)^2 + e^2)/(4 e): C1, monotone, and exact outside the band
/// and for e = 0, which reproduces the raw closures. A NaN operand gives NaN, as numpy. b is not deduced, so a
/// constant converts to T.
template <class T> DFM_HD T smin(const T& a, const std::type_identity_t<T>& b, value_t e)
{
  const value_t d = val(a) - val(b);
  if (d != d) return a + b;
  if (!(fabs(d) < e)) return d < 0.0 ? a : b;
  const T x = a - b;
  return (a + b) * 0.5 - (x * x / e + e) * 0.25;
}
template <class T> DFM_HD T smax(const T& a, const std::type_identity_t<T>& b, value_t e)
{
  return -smin(-a, -b, e);
}
template <class T> DFM_HD T sclip(const T& x, value_t lo, value_t hi, value_t e) { return smin(smax(x, lo, e), hi, e); }
/// |x| smoothed to sqrt(x^2 + e^2); |x| for e = 0.
template <class T> DFM_HD T sabs(const T& x, value_t e) { return e > 0.0 ? sqrt(x * x + e * e) : fabs(x); }

constexpr value_t dfm_g = 9.80665; ///< gravitational acceleration [m/s2], Pipe.g
constexpr value_t dfm_pi = 3.141592653589793;

/// Current face state q = (G, ŝ_G, ŝ_L, rho_G, rho_L) [kg/m2/s, -, -, kg/m3, kg/m3], with ŝ_j = s_j/(s_G + s_L), and
/// the mixture density rho_M = ŝ_G rho_G + ŝ_L rho_L over it.
template <class T> struct dfm_face
{
  T G, sg, sl, rg, rl, rm;
};

/// q as the first 5 coordinates of dual<N>; rm keeps the kernel's rho_M,f with the partials of ŝ_G rho_G + ŝ_L rho_L.
template <int N = 5>
DFM_HD dfm_face<dual<N>> dfm_seed(value_t G, value_t sg, value_t sl, value_t rg, value_t rl, value_t rm)
{
  dfm_face<dual<N>> q{G, sg, sl, rg, rl, rm};
  q.G.d[0] = q.sg.d[1] = q.sl.d[2] = q.rg.d[3] = q.rl.d[4] = 1.0;
  q.rm.d[1] = rg;
  q.rm.d[2] = rl;
  q.rm.d[3] = sg;
  q.rm.d[4] = sl;
  return q;
}

/// K of both closures: 1.53 up to s_G = a1, C0 Ku from a2, joined by T2Well's cosine, C1 for a1 < a2 (CMAME A.13).
template <class T> DFM_HD T dfm_blend_K(const T& sg, const T& CKu, value_t a1, value_t a2)
{
  if (val(sg) <= a1) return T(1.53);
  if (!(val(sg) < a2)) return CKu;
  return 1.53 + (CKu - 1.53) / 2.0 * (1.0 - cos(dfm_pi * (sg - a1) / (a2 - a1)));
}

/// shi_t2well (Pipe.update_profile_parameter, update_drift_velocity) at the current face, on ŝ and with the smoothing
/// of P: C0* and v_d* [m/s], equal to Pipe.vD0, which negates the Shi formula (+ from segment m to m + 1). sig:
/// lagged sigma [N/m]; m: m(theta) of GEO_INCL; P.c: Cmax, B, a1, a2, Fv, Cku, Cw, Xm1, Xm2, Gm1, Gm2, alpha, lambda.
template <class T>
DFM_HD void dfm_shi_t2well(const dfm_face<T>& q, value_t sig, value_t m, const dfm_params& P, T& C0, T& vd)
{
  const value_t *c = P.c, e = P.clip_eps, d = P.diam;
  const T vM = q.G / q.rm, avM = sabs(vM, P.v_eps), dr = q.rl - q.rg, NB = (d * d) * (dfm_g * dr / sig);
  // Just above rho_L = rho_G, Ku^2 rounds to 0: Ku = 0 with zero partials there, not the infinite slope of sqrt at 0.
  const T Ku2 = c[5] / sqrt(NB) * (sqrt(1.0 + NB / (c[5] * c[5] * c[6])) - 1.0);
  const T Ku = val(Ku2) == 0.0 ? T(0.0) : sqrt(Ku2);
  const T vC = pow(dfm_g * sig * dr / (q.rl * q.rl), 0.25);
  // Without gas (rho_G = 0) the terms in sqrt(rho_G) take their limit 0 with zero partials: no dual sqrt at 0.
  const bool gas = val(q.rg) > 0.0;
  const T ff = gas ? c[4] * q.sg * avM / (Ku * sqrt(q.rl / q.rg) * vC) : T(0.0);
  // The raw clips of beta and eta for ŝ_G in [0, 1]. Only the clips that can act are smoothed, so C0* = 1 at
  // ŝ_G = 1 unless the face floods (ff > 1 - clip_eps).
  const T eta = smax((smax(q.sg, smin(ff, 1.0, e), e) - c[1]) / (1.0 - c[1]), 0.0, e);
  C0 = c[0] / (1.0 + (c[0] - 1.0) * (eta * eta));
  const T K = dfm_blend_K(q.sg, C0 * Ku, c[2], c[3]), Cs = C0 * q.sg;
  const T X = q.sg * q.rg / (q.sg * q.rg + q.sl * q.rl), G0 = q.rm * avM;
  // Mist factor f0 from the signed distance Dm of (X, alpha G0) to the line through (Xm1, alpha Gm1), (Xm2, alpha Gm2).
  const value_t mx = c[8] - c[7], mg = c[11] * c[10] - c[11] * c[9], mn = sqrt(mx * mx + mg * mg);
  const T Dm = c[11] * (X * (c[9] - c[10]) - G0 * (c[7] - c[8]) + (c[7] * c[10] - c[8] * c[9])) / mn;
  const T f0 = smax(1.0 - smin(G0 / c[9], 1.0, e) * exp(-c[12] * Dm * fabs(Dm)), 0.0, e);
  vd = -((1.0 - Cs) * vC * K * m * f0 / ((gas ? Cs * sqrt(q.rg / q.rl) : T(0.0)) + 1.0 - Cs));
}

/// tang_2019 (same sources) at the current face, on ŝ, with Python's floors at machine epsilon (rho_G among them):
/// C0* and v_d* [m/s], whose sign is part of the formula. mul: lagged mu_L [Pa s]; th: theta - pi/2 of GEO_INCL;
/// P.c: A, B, a1, a2, N1, N2, N3, N4, m1, m2, m3.
template <class T>
DFM_HD void dfm_tang_2019(const dfm_face<T>& q, value_t sig, value_t mul, value_t th, const dfm_params& P, T& C0,
                          T& vd)
{
  const value_t *c = P.c, e = P.clip_eps, d = P.diam, eps = DBL_EPSILON;
  const T vM = q.G / q.rm, avM = sabs(vM, P.v_eps), dr = q.rl - q.rg, NB = (d * d) * (dfm_g * dr / sig);
  // dfm_closure takes rho_L <= rho_G; a NaN density contrast gives NaN, so the well falls back.
  if (!(val(dr) > 0.0))
  {
    C0 = vd = T(nan(""));
    return;
  }
  // Ku depends on the current densities through N_B, so its clip is smoothed like those of beta and eta.
  const T Ku = sclip(3.587 - 19.105 / (sqrt(NB) + 3.333), 0.0, 3.2, e);
  const T vC = pow(dfm_g * sig * dr / (q.rl * q.rl), 0.25);
  const T ff = val(q.rg) > 0.0 ? q.sg * avM / (Ku * sqrt(q.rl / q.rg) * vC) : T(0.0);
  // As in shi_t2well, with min(eta^2, 1) = max(eta, -1)^2 for eta <= 1.
  const T eta = smax((smax(q.sg, smin(ff, 1.0, e), e) - c[1]) / (1.0 - c[1]), -1.0, e);
  C0 = c[0] / (1.0 + (c[0] - 1.0) * (eta * eta));
  const T K = dfm_blend_K(q.sg, C0 * Ku, c[2], c[3]), Cs = C0 * q.sg;
  const T rg = smax(q.rg, eps, 0.0), rl = smax(q.rl, eps, 0.0);
  const value_t ml = smax(mul, eps, 0.0);
  const T vDv = (1.0 - Cs) * vC * K / smax(Cs * sqrt(rg / rl) + 1.0 - Cs, eps, 0.0);
  const T Nl = ml / smax((rl - rg) * pow(d, 1.5) * sqrt(dfm_g), eps, 0.0);
  const T NEo = dfm_g * (rl - rg) * (d * d) / smax(sig, eps, 0.0);
  const T vDh = sqrt(dfm_g * d) * (c[4] - c[5] * pow(Nl, c[7]) / smax(pow(NEo, c[6]), eps, 0.0)) * q.sg * q.sl;
  const T tr = 1.0 - 2.0 / (1.0 + exp(50.0 * sin(th + c[9] * vM * (dfm_pi / 180.0))));
  const T ReL = avM * rl * d / ml;
  vd = (c[8] * vDv * sin(th) + tr * vDh * cos(th)) * pow(1.0 + 1000.0 / (ReL + 1000.0), c[10]);
}

/// Current C0* and v_d* of one face by P.drift_model (0 shi_t2well, 1 tang_2019; any other value gives NaN).
/// They are evaluated only where ŝ_L > 0 and rho_L > rho_G: without liquid the face takes the density of an absent
/// liquid, 0, where v_c would be NaN, and at rho_L <= rho_G, as for a trace of liquid whose OBL density lies below the
/// gas density, N_B <= 0. There C0* = 1 and v_d* = 0 with zero partials, no slip, as Pipe._closure_faces gives the
/// lagged closures, so the weighted terms of dfm_split vanish exactly. A NaN density stays NaN.
template <class T>
DFM_HD void dfm_closure(const dfm_face<T>& q, value_t sig, value_t mul, value_t incl, const dfm_params& P, T& C0, T& vd)
{
  if (!(val(q.sl) > 0.0) || val(q.rl) - val(q.rg) <= 0.0)
  {
    C0 = T(1.0);
    vd = T(0.0);
  }
  else if (P.drift_model == 1) dfm_tang_2019(q, sig, mul, incl, P, C0, vd);
  else if (P.drift_model == 0) dfm_shi_t2well(q, sig, incl, P, C0, vd);
  else C0 = vd = T(nan(""));
}

/// Liquid two-phase weight w = S(x), x = ŝ_L/s_eps, with the C2 smootherstep S(x) = x^3 (6x^2 - 15x + 10) below 1,
/// and W = w/ŝ_L = x^2 (6x^2 - 15x + 10)/s_eps without the quotient: W and its slope vanish at ŝ_L = 0, so v_L is C1
/// across the ŝ_L = 0 gate also near flooding, where the clips leave C0* - 1 = O(clip_eps) as ŝ_G -> 1. W reaches
/// 1.2/s_eps and carries that remainder into v_L, so s_eps >= clip_eps (Pipe.bind_engine). w = 1, W = 1/ŝ_L above.
/// s_eps = 0 gives w = [ŝ_L > 0], with W = 0 at ŝ_L = 0.
template <class T> DFM_HD void dfm_weight(const T& sl, value_t s_eps, T& w, T& W)
{
  if (val(sl) >= 0.0 && val(sl) < s_eps)
  {
    const T x = sl / s_eps;
    W = ((6.0 * x - 15.0) * x + 10.0) * x * x / s_eps;
    w = W * sl;
  }
  else
  {
    w = T(val(sl) > 0.0 ? 1.0 : 0.0);
    W = val(sl) > 0.0 ? 1.0 / sl : T(0.0);
  }
}

/// Phase velocities [m/s] of the mobile-normalised split and the weighted C0 and v_d it used (out rows).
template <class T> struct dfm_vel
{
  T vG, vL, C0, vd;
};

/// Mobile-normalised drift-flux split from C0*, v_d* (current, or C00, vD0 under F|A): C0 = 1 + w (C0* - 1),
/// v_d = w v_d*, rho* = rho_M + w (C0* - 1) ŝ_G (rho_G - rho_L), v_G = (C0 G + rho_L v_d)/rho*, and v_L in the
/// cancellation-free form (G - W [(C0* - 1) ŝ_G G + ŝ_G rho_G v_d*])/rho*: no 1/ŝ_L, so v_L = G/rho_M at w = 0 and
/// every partial is finite at ŝ_L = 0. With rho_M = ŝ_G rho_G + ŝ_L rho_L, ŝ_G rho_G v_G + ŝ_L rho_L v_L = G for any
/// C0* and v_d*.
template <class T> DFM_HD dfm_vel<T> dfm_split(const dfm_face<T>& q, const T& C0s, const T& vds, value_t s_eps)
{
  T w, W;
  dfm_weight(q.sl, s_eps, w, W);
  const T dC = C0s - 1.0, C0 = 1.0 + w * dC, vd = w * vds, rs = q.rm + w * dC * q.sg * (q.rg - q.rl);
  return {(C0 * q.G + q.rl * vd) / rs, (q.G - W * (dC * q.sg * q.G + q.sg * q.rg * vds)) / rs, C0, vd};
}
