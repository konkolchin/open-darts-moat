#ifndef DFM_KERNEL_H
#define DFM_KERNEL_H

// The drift-flux kernel of DFM wells. Include it only in TUs built without floating-point contraction (dfm_well.cpp:
// -ffp-contract=off, /fp:precise): semi_explicit reproduces darts.pipes._velocity bit for bit, in its association.

#include <cmath>

#include "dfm_closures.h"
#include "dfm_face_newton.h"
#include "dfm_well.h"

/// How an interface whose momentum flux is lagged finds G: the closed form w0 b, or the face Newton of the current
/// friction
enum class dfm_mode : uint8_t { closed_form, face_newton };

/// One interface; filled from per-well vectors (CPU) or from the device arena (GPU)
struct dfm_if_view
{
  const value_t *Xa, *Xb, *va, *vb, *da, *db; ///< X, op_vals and op_ders rows of segments a and b
  dfm_layout L;
  index_t g, l, l2;                         ///< mobile phases; l2 < 0 with two mobile phases
  bool top;                                 ///< exclude_top && m == 0
  value_t dz, gcos, incl, C00, vD0, w0, Sm; ///< semi_explicit inputs; incl from GEO_INCL
  const value_t* lag;                       ///< rows LAG_GN..LAG_AL of this interface, lag_stride apart
  index_t lag_stride;
  const dfm_params* P;
  value_t dt_s;                             ///< timestep [s]
  const int8_t* sign;                       ///< flow_sign of this interface (read)
  int8_t* sign_cur;                         ///< flow_sign_cur of this interface (written)
  value_t *vel, *der, *out;                 ///< phase p at vel[p vel_ps], der[p der_ps + j]; out row r at out[r out_ps]
  index_t vel_ps, der_ps, out_ps, nph;
};

/// One fully implicit well: views into dfm_well::fi and fi_dir (CPU) or the arena (GPU, same offsets)
struct dfm_well_view
{
  dfm_if_view* face;                ///< interface views, top to toe
  index_t n_if, n_seg, n_vars, nph;
  const value_t *GN, *bmom;         ///< row LAG_GN; bmom (2, 3)
  uint8_t pol;                      ///< effective policy byte
  value_t *jgg, *dGdX, *dvdG;       ///< 4 n_if (pivoted LU: dl, d, du, du2) | n_if n_seg n_vars | nph n_if
  value_t* u;                       ///< 2 n_if nph n_vars, d(row)/d(v) of the row loop
  int8_t *dir, *piv;                ///< nph n_if frozen upwind directions | n_if LU row swaps
};

/// Saturations and mass densities of gas and the combined liquid in one segment, from its operator values v
DFM_HD inline void dfm_segment(const dfm_if_view& V, const value_t* v, value_t& sG, value_t& sL, value_t& rG,
                               value_t& rL)
{
  const index_t s = V.L.sat_op, r = V.L.grav_op;
  sG = v[s + V.g], rG = v[r + V.g], sL = v[s + V.l], rL = v[r + V.l];
  if (V.l2 >= 0)  // two mobile liquids, combined as Pipe._operator_props does
  {
    const value_t s1 = sL, r1 = rL, s2 = v[s + V.l2], r2 = v[r + V.l2];
    sL = s1 + s2;
    rL = sL > 0 ? (r1 * s1 + r2 * s2) / sL : 0.0;
  }
}

/// Derivatives of dfm_segment with respect to variable j of the segment, from its operator derivatives d
DFM_HD inline void dfm_segment_d(const dfm_if_view& V, const value_t* v, const value_t* d, index_t j, value_t& dsG,
                                 value_t& dsL, value_t& drG, value_t& drL)
{
  const index_t nv = V.L.n_vars, s = V.L.sat_op, r = V.L.grav_op;
  dsG = d[(s + V.g) * nv + j], drG = d[(r + V.g) * nv + j], dsL = d[(s + V.l) * nv + j], drL = d[(r + V.l) * nv + j];
  if (V.l2 >= 0)  // the quotient rule of Pipe.evaluate
  {
    const value_t s1 = v[s + V.l], r1 = v[r + V.l], s2 = v[s + V.l2], r2 = v[r + V.l2], sL = s1 + s2;
    const value_t ds1 = dsL, dr1 = drL, ds2 = d[(s + V.l2) * nv + j], dr2 = d[(r + V.l2) * nv + j];
    dsL = ds1 + ds2;
    drL = sL > 0 ? ((s1 + s2) * (((s1 * dr1 + r1 * ds1) + s2 * dr2) + r2 * ds2) - (r1 * s1 + r2 * s2) * (ds1 + ds2)) /
                       (sL * sL)
                 : 0.0;
  }
}

/// Face values of one interface: the segment saturations, the face saturations and mass densities of gas and the
/// combined liquid, the mixture density and p_b - p_a [Pa]
struct dfm_recon
{
  value_t sGa, sGb, sLa, sLb, sG, sL, rG, rL, rM, dp;
  uint8_t pick_g, pick_l; ///< face density of gas and liquid: 0 the mean, 1 that of segment b, 2 that of segment a
};
/// Derivative column j of the face values: variable j of segment a for j < n_vars, else variable j - n_vars of b
struct dfm_recon_d
{
  value_t sG, sL, rG, rL, rM, dp;
};

/// Stage reconstruct, values (_velocity._dfm_iteration): saturations are means, a density comes from the other side
/// where the phase is absent, exclude_top takes segment b, and rho_M is the mixture density of the face
DFM_HD inline dfm_recon dfm_reconstruct(const dfm_if_view& V)
{
  dfm_recon F;
  value_t rGa, rLa, rGb, rLb;
  dfm_segment(V, V.va, F.sGa, F.sLa, rGa, rLa);
  dfm_segment(V, V.vb, F.sGb, F.sLb, rGb, rLb);
  F.pick_g = (V.top || F.sGa == 0) ? 1 : F.sGb == 0 ? 2 : 0;
  F.pick_l = (V.top || F.sLa == 0) ? 1 : F.sLb == 0 ? 2 : 0;
  F.sG = V.top ? F.sGb : (F.sGa + F.sGb) / 2;
  F.sL = V.top ? F.sLb : (F.sLa + F.sLb) / 2;
  F.rG = F.pick_g == 1 ? rGb : F.pick_g == 2 ? rGa : (rGa + rGb) / 2;
  F.rL = F.pick_l == 1 ? rLb : F.pick_l == 2 ? rLa : (rLa + rLb) / 2;
  F.rM = (F.sG * F.rG + F.sL * F.rL) / (F.sG + F.sL);
  F.dp = V.Xb[V.L.p_var] * 1e5 - V.Xa[V.L.p_var] * 1e5;
  return F;
}

/// Stage reconstruct, derivative column j. The half-blocks of the other segment are +0.0, as those of
/// Pipe._interface_derivative_blocks: means (d_a + 0.0)/2 | (0.0 + d_b)/2, picks [d_a | +0.0] or [+0.0 | d_b] and
/// pressure differences 0.0 - dp_a | dp_b - 0.0, which keep the signed zeros of numpy.
DFM_HD inline dfm_recon_d dfm_reconstruct_d(const dfm_if_view& V, const dfm_recon& F, index_t j)
{
  const index_t nv = V.L.n_vars;
  const bool b = j >= nv;
  const index_t jj = b ? j - nv : j;
  value_t dsG, dsL, drG, drL;
  dfm_segment_d(V, b ? V.vb : V.va, b ? V.db : V.da, jj, dsG, dsL, drG, drL);
  const auto mean = [b](value_t x) { return b ? (0.0 + x) / 2 : (x + 0.0) / 2; };
  const auto pick = [b, &mean](uint8_t p, value_t x) { return p == 0 ? mean(x) : (p == 1) == b ? x : 0.0; };
  dfm_recon_d D;
  D.sG = V.top ? (b ? dsG : 0.0) : mean(dsG);
  D.sL = V.top ? (b ? dsL : 0.0) : mean(dsL);
  D.rG = pick(F.pick_g, drG);
  D.rL = pick(F.pick_l, drL);
  const value_t dp = (b ? V.db : V.da)[V.L.pres_op * nv + jj] * 1e5;
  D.dp = b ? dp - 0.0 : 0.0 - dp;
  const value_t num = F.sG * F.rG + F.sL * F.rL, den = F.sG + F.sL;
  D.rM = ((((D.sG * F.rG + F.sG * D.rG) + D.sL * F.rL) + F.sL * D.rL) * den - (D.sG + D.sL) * num) / (den * den);
  return D;
}

/// Derivative column dq = (dG, dŝ_G, dŝ_L, drho_G, drho_L) of the closure coordinates q from the face column D, with
/// dŝ_j of ŝ_j = s_j/(s_G + s_L) by the quotient rule
DFM_HD inline void dfm_dq(const dfm_recon& F, const dfm_recon_d& D, value_t dG, value_t (&dq)[5])
{
  const value_t S = F.sG + F.sL, dS = D.sG + D.sL, SS = S * S;
  dq[0] = dG, dq[1] = (D.sG * S - F.sG * dS) / SS, dq[2] = (D.sL * S - F.sL * dS) / SS, dq[3] = D.rG, dq[4] = D.rL;
}

/// Stage split with the lagged C00 and vD0 (_velocity._phase_velocity_kernel): the adjusted mixture density rMa,
/// the gated velocities and their zeroing where the upstream segment holds no such phase
struct dfm_lagged_split
{
  value_t rMa, c1, q, vG, vL;
  bool gas, liq; ///< vG, vL and their derivatives are computed, not +0.0
};

DFM_HD inline dfm_lagged_split dfm_split_lagged(const dfm_if_view& V, const dfm_recon& F, value_t mv)
{
  dfm_lagged_split S;
  S.rMa = (V.C00 * F.sG) * F.rG + (1 - V.C00 * F.sG) * F.rL;
  S.c1 = 1 - V.C00 * F.sG;
  S.q = F.sL * S.rMa;
  S.gas = F.sG != 0, S.liq = F.sL > 0;
  S.vG = S.gas ? (V.C00 * mv) / S.rMa + (F.rL * V.vD0) / S.rMa : 0.0;
  S.vL = S.liq ? (S.c1 * mv) / S.q - ((F.sG * F.rG) * V.vD0) / S.q : 0.0;
  if ((S.vG > 0 && F.sGa == 0) || (S.vG < 0 && F.sGb == 0))
    S.gas = false, S.vG = 0.0;
  if ((S.vL > 0 && F.sLa == 0) || (S.vL < 0 && F.sLb == 0))
    S.liq = false, S.vL = 0.0;
  return S;
}

/// Stage split, derivative column: dvG and dvL from the columns D of the face values and dmv of the mass flux
DFM_HD inline void dfm_split_lagged_d(const dfm_if_view& V, const dfm_recon& F, const dfm_lagged_split& S, value_t mv,
                                      const dfm_recon_d& D, value_t dmv, value_t& dvG, value_t& dvL)
{
  const value_t drMa = (V.C00 * (D.sG * F.rG + F.sG * D.rG) - (V.C00 * D.sG) * F.rL) + (1 - V.C00 * F.sG) * D.rL;
  const value_t B = D.sL * S.rMa + F.sL * drMa;
  dvG = S.gas ? (V.C00 * (dmv * S.rMa - drMa * mv)) / (S.rMa * S.rMa) +
                    (V.vD0 * (D.rL * S.rMa - drMa * F.rL)) / (S.rMa * S.rMa)
              : 0.0;
  dvL = S.liq ? ((((-V.C00) * D.sG) * mv + S.c1 * dmv) * F.sL * S.rMa - (B * S.c1) * mv) / (S.q * S.q) -
                    ((V.vD0 * (D.sG * F.rG + F.sG * D.rG)) * S.q - ((B * F.sG) * F.rG) * V.vD0) / (S.q * S.q)
              : 0.0;
}

/// Stage split with the current closures (implicit_local): C0* and v_d* of the face in dual<5> over
/// q = (G, ŝ_G, ŝ_L, rho_G, rho_L), ŝ_j = s_j/(s_G + s_L), with the lagged sigma and mu_L of the face, and the
/// mobile-normalised split of the liquid-weighted C0 and v_d, without presence gates or zeroing: a face without gas
/// keeps the slip of its gas velocity, and one without liquid has v_L = G/rho_M
struct dfm_current_split
{
  dfm_vel<dual<5>> s;
  value_t vG, vL, S; ///< velocities [m/s] and s_G + s_L of the face
};

DFM_HD inline dfm_current_split dfm_split_current(const dfm_if_view& V, const dfm_recon& F, value_t mv)
{
  dfm_current_split C;
  C.S = F.sG + F.sL;
  const dfm_face<dual<5>> q = dfm_seed(mv, F.sG / C.S, F.sL / C.S, F.rG, F.rL, F.rM);
  const value_t sig = V.lag[(LAG_SIG0 - LAG_GN) * V.lag_stride], mul = V.lag[(LAG_MUL0 - LAG_GN) * V.lag_stride];
  dual<5> C0s, vds;
  dfm_closure(q, sig, mul, V.incl, *V.P, C0s, vds);
  C.s = dfm_split(q, C0s, vds, V.P->s_eps);
  C.vG = C.s.vG.v, C.vL = C.s.vL.v;
  return C;
}

/// Stage split with the current closures, derivative column: the partials over q times the column dq_j of dfm_dq
DFM_HD inline void dfm_split_current_d(const dfm_recon& F, const dfm_current_split& C, const dfm_recon_d& D,
                                       value_t dmv, value_t& dvG, value_t& dvL)
{
  value_t dq[5];
  dfm_dq(F, D, dmv, dq);
  dvG = dfm_dot(C.s.vG, dq), dvL = dfm_dot(C.s.vL, dq);
}

/// flow_sign_cur of a face: sign(G) where |G| > rho_M v_eps, else 0
DFM_HD inline int8_t dfm_flow_sign(value_t G, value_t rM, value_t v_eps)
{
  return std::fabs(G) > rM * v_eps ? (G > 0 ? 1 : -1) : 0;
}

/// One interface of a well whose momentum flux is lagged, MODE and CUR_CLOSURES by its level: the stages
/// reconstruct, momentum and split on the values, then on the derivative columns one at a time. Writes the
/// velocities [m/day] and their derivatives of every phase into vel and der (+0.0 for the immobile phases, L_a and
/// L_b both the liquid's), the out rows and flow_sign_cur.
/// @return dfm_status bits of the face solve, and DFM_NONFINITE if a velocity or derivative is not finite
template <dfm_mode MODE, bool CUR_CLOSURES> DFM_HD int dfm_interface(const dfm_if_view& V)
{
  static_assert(MODE == dfm_mode::face_newton || !CUR_CLOSURES, "the current closures need the current friction");
  const dfm_recon F = dfm_reconstruct(V);
  // momentum, with the momentum flux lagged in S_m: the closed form G = w0 b of Pipe.evaluate's rhoM_vM with the
  // lagged friction, or the root of the face residual with the current friction
  dfm_face_root fn{};
  if constexpr (MODE == dfm_mode::closed_form)
    fn.G = (((-V.w0) * F.dp) / V.dz + (V.w0 * V.gcos) * F.rM) - V.w0 * V.Sm;
  else
    fn = dfm_face_momentum(*V.P, F.dp, V.dz, V.gcos, F.rM, V.Sm, V.w0, V.lag[(LAG_MUM0 - LAG_GN) * V.lag_stride],
                           V.dt_s, *V.sign);
  const value_t mv = fn.G;
  std::conditional_t<CUR_CLOSURES, dfm_current_split, dfm_lagged_split> S;
  if constexpr (CUR_CLOSURES)
    S = dfm_split_current(V, F, mv);
  else
    S = dfm_split_lagged(V, F, mv);
  // units of Pipe._engine_layout: m/s to m/day as ((v*24)*60)*60, derivatives with one *86400.0
  const value_t vG = ((S.vG * 24) * 60) * 60, vL = ((S.vL * 24) * 60) * 60;
  for (index_t p = 0; p < V.nph; p++)
    V.vel[p * V.vel_ps] = p == V.g ? vG : (p == V.l || p == V.l2) ? vL : 0.0;
  bool finite = std::isfinite(vG) && std::isfinite(vL);
  for (index_t j = 0; j < 2 * V.L.n_vars; j++)
  {
    const dfm_recon_d D = dfm_reconstruct_d(V, F, j);
    const value_t dmv = MODE == dfm_mode::closed_form ? ((-V.w0) * D.dp) / V.dz + (V.w0 * V.gcos) * D.rM
                                                      : dfm_face_dG(fn, F.rM, V.dz, V.gcos, D.dp, D.rM);
    value_t dvG, dvL;
    if constexpr (CUR_CLOSURES)
      dfm_split_current_d(F, S, D, dmv, dvG, dvL);
    else
      dfm_split_lagged_d(V, F, S, mv, D, dmv, dvG, dvL);
    dvG = dvG * 86400.0, dvL = dvL * 86400.0;
    finite = finite && std::isfinite(dvG) && std::isfinite(dvL);
    for (index_t p = 0; p < V.nph; p++)
      V.der[p * V.der_ps + j] = p == V.g ? dvG : (p == V.l || p == V.l2) ? dvL : 0.0;
  }
  value_t* o = V.out;
  const index_t r = V.out_ps;
  o[OUT_VG * r] = S.vG, o[OUT_VL * r] = S.vL, o[OUT_VM * r] = mv / F.rM, o[OUT_G * r] = mv, o[OUT_RHOM * r] = F.rM;
  o[OUT_SG * r] = F.sG, o[OUT_SL * r] = F.sL, o[OUT_RHOG * r] = F.rG, o[OUT_RHOL * r] = F.rL;
  if constexpr (CUR_CLOSURES)
    o[OUT_C0 * r] = S.s.C0.v, o[OUT_VD * r] = S.s.vd.v;
  else
    o[OUT_C0 * r] = V.C00, o[OUT_VD * r] = V.vD0;
  // the face residual at the root over the hydrostatic gradient rho_M g [m/s2], and the face-solve evaluations
  o[OUT_RF * r] = MODE == dfm_mode::closed_form ? 0.0 : std::fabs(fn.R) / (F.rM * dfm_g);
  o[OUT_NIT * r] = fn.nit;
  *V.sign_cur = dfm_flow_sign(mv, F.rM, V.P->v_eps);
  return fn.status | (finite ? DFM_OK : DFM_NONFINITE);
}

/// Non-local block (row r, segment s) of a dense well, gather form: the sum over the faces f in {r - 1, r} that do not
/// touch s and over the phases p of u_{r,f,p} (dv_p,f/dG_f)(dG_f/dX_s), added to blk (n_vars x n_vars, row-major); the
/// layout of u, dvdG and dGdX is that of dfm_well::fi
DFM_HD inline void fi_nonlocal(const dfm_well_view& W, index_t r, index_t s, value_t* blk)
{
  const index_t K = W.n_if, nv = W.n_vars;
  for (index_t f = r - 1; f <= r; f++)
  {
    if (f < 0 || f >= K || s == f || s == f + 1)
      continue;
    for (index_t p = 0; p < W.nph; p++)
    {
      const value_t* u = W.u + ((2 * f + (f == r ? 0 : 1)) * W.nph + p) * nv;
      const value_t a = W.dvdG[p * K + f];
      for (index_t e = 0; e < nv; e++)
        for (index_t v = 0; v < nv; v++)
          blk[e * nv + v] += (u[e] * a) * W.dGdX[(s * nv + v) * K + f];
    }
  }
}

#endif /* DFM_KERNEL_H */
