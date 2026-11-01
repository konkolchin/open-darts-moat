// Fully implicit momentum of one DFM well: DFM_HD stages shared by the CPU driver dfm_well_fi and the device kernel.
// G is eliminated at every assembly: the stages solve the face momentum residuals of the well at the current X and
// condense dG/dX = -J_GG^-1 J_GX. SI inside; vel, der and dvdG leave in m/day like the other presets.
#pragma once
#include <cmath>
#include "dfm_kernel.h"
#include "dfm_face_newton.h"  // dfm_wall_friction, dfm_face_momentum
#include "dfm_closures.h"     // dual<5>, dfm_seed, dfm_closure, dfm_split

constexpr index_t DFM_FI_HALVINGS = 5;
constexpr index_t DFM_FI_REFREEZE = 2;
constexpr value_t DFM_FI_PIVOT = 1e-12;  // |pivot of U| >= 1e-12 * 1-norm of its row of J_GG
constexpr value_t DFM_FI_XTOL = 1e-6;    // [m/s] direction dead band (Tonkin 6.40)

DFM_HD inline value_t& fi_out(const dfm_if_view& V, index_t r) { return V.out[r * V.out_ps]; }
DFM_HD inline value_t fi_lag(const dfm_if_view& V, index_t r) { return V.lag[(r - LAG_GN) * V.lag_stride]; }
/// NaN-propagating max, as the engine's residual norms
DFM_HD inline value_t fi_max(value_t m, value_t x) { return (std::isnan(x) || x > m) ? x : m; }
/// Stage 1, face f: the face values into out, and the predictor G into out[OUT_G], the root of the face residual with
/// the lagged momentum flux S_m (the root of implicit_friction and implicit_local).
DFM_HD inline void fi_predict(const dfm_well_view& W, index_t f)
{
  const dfm_if_view& V = W.face[f];
  const dfm_recon F = dfm_reconstruct(V);
  fi_out(V, OUT_SG) = F.sG;
  fi_out(V, OUT_SL) = F.sL;
  fi_out(V, OUT_RHOG) = F.rG;
  fi_out(V, OUT_RHOL) = F.rL;
  fi_out(V, OUT_RHOM) = F.rM;
  fi_out(V, OUT_G) = dfm_face_momentum(*V.P, F.dp, V.dz, V.gcos, F.rM, V.Sm, V.w0, fi_lag(V, LAG_MUM0), V.dt_s, 0).G;
}

/// Stage 2, face f at G = out[OUT_G]: the mobile-normalised split in dual<5> over q = (G, sG, sL, rhoG, rhoL)
/// with the current closures, or the lagged C00 and vD0 as constants under F|A (C = false). vG, vL [m/s] and the C0,
/// vd used go into out, dv/dG into dvdG and, with cond, the local dv/dX at fixed G into the der rows of g and l (SI
/// until fi_finish).
template <bool C> DFM_HD int fi_split(const dfm_well_view& W, index_t f, bool cond)
{
  const dfm_if_view& V = W.face[f];
  const index_t K = W.n_if;
  const value_t sG = fi_out(V, OUT_SG), sL = fi_out(V, OUT_SL), den = sG + sL;
  const dfm_face<dual<5>> q =
      dfm_seed(fi_out(V, OUT_G), sG / den, sL / den, fi_out(V, OUT_RHOG), fi_out(V, OUT_RHOL), fi_out(V, OUT_RHOM));
  dual<5> C0s(V.C00), vds(V.vD0);
  if constexpr (C)
    dfm_closure(q, fi_lag(V, LAG_SIG0), fi_lag(V, LAG_MUL0), V.incl, *V.P, C0s, vds);
  const dfm_vel<dual<5>> s = dfm_split(q, C0s, vds, V.P->s_eps);
  fi_out(V, OUT_VG) = s.vG.v;
  fi_out(V, OUT_VL) = s.vL.v;
  fi_out(V, OUT_C0) = s.C0.v;
  fi_out(V, OUT_VD) = s.vd.v;
  W.dvdG[V.g * K + f] = s.vG.d[0];
  W.dvdG[V.l * K + f] = s.vL.d[0];
  if (cond)
  {
    const dfm_recon F = dfm_reconstruct(V);
    for (index_t j = 0; j < 2 * W.n_vars; j++)
    {
      value_t dq[5];
      dfm_dq(F, dfm_reconstruct_d(V, F, j), 0.0, dq);
      V.der[V.g * V.der_ps + j] = dfm_dot(s.vG, dq);
      V.der[V.l * V.der_ps + j] = dfm_dot(s.vL, dq);
    }
  }
  const bool ok = std::isfinite(s.vG.v) && std::isfinite(s.vL.v);
  return ok && std::isfinite(s.vG.d[0]) && std::isfinite(s.vL.d[0]) ? 0 : DFM_NONFINITE;
}

/// Stage 3, face f: freeze the upwind direction of each split phase from its predictor velocity; inside
/// the dead band |v_j| < X_tol the sign of the mean of the adjacent faces' v_j decides, upward (-1) unless positive.
DFM_HD inline void fi_freeze(const dfm_well_view& W, index_t f)
{
  const dfm_if_view& V = W.face[f];
  const index_t K = W.n_if, row[2] = {OUT_VG, OUT_VL}, ph[2] = {V.g, V.l};
  for (int j = 0; j < 2; j++)
  {
    value_t v = fi_out(V, row[j]);
    if (std::fabs(v) < DFM_FI_XTOL)
      v = (f > 0 ? fi_out(W.face[f - 1], row[j]) : 0.0) + (f + 1 < K ? fi_out(W.face[f + 1], row[j]) : 0.0);
    W.dir[ph[j] * K + f] = v > 0 ? 1 : -1;
  }
}

/// Momentum flux Phi_j = A rho_j hs_j v_j^2 [kg m/s2] of split phase j (0 gas, 1 liquid) at face f and dPhi_j/dG_f.
DFM_HD inline void fi_phi(const dfm_well_view& W, index_t f, int j, value_t& Phi, value_t& dPhi)
{
  const dfm_if_view& V = W.face[f];
  const value_t sG = fi_out(V, OUT_SG), sL = fi_out(V, OUT_SL), v = fi_out(V, j ? OUT_VL : OUT_VG);
  const value_t c = (V.P->area * fi_out(V, j ? OUT_RHOL : OUT_RHOG)) * ((j ? sL : sG) / (sG + sL));
  Phi = (c * v) * v;
  dPhi = (2.0 * c * v) * W.dvdG[(j ? V.l : V.g) * W.n_if + f];
}

/// Momentum flux [kg m/s2] of split phase j from the sources at the top (fo < 0) or bottom exterface; the bmom
/// columns are the mobile phases G, L (L_a), L_b
DFM_HD inline value_t fi_bmom(const dfm_well_view& W, index_t fo, int j)
{
  const value_t* b = W.bmom + (fo < 0 ? 0 : 3);
  return j ? b[1] + b[2] : b[0];
}

/// Coefficients k[o][j] of Phi_j at face f - 1 + o in A dz_f M_f: 'upwind' differences each phase in its frozen
/// direction (Tonkin 4.18); 'centred' is CMAME's stencil with the 1/D centroid weights of Pipe's lagged momentum flux,
/// whose end distances repeat the first and last dz (PipeGeometry.D).
DFM_HD inline void fi_mom_coeffs(const dfm_well_view& W, index_t f, value_t k[3][2])
{
  const dfm_if_view& V = W.face[f];
  const index_t K = W.n_if;
  if (W.pol & POL_UPWIND)
    for (int j = 0; j < 2; j++)
    {
      const bool down = W.dir[(j ? V.l : V.g) * K + f] > 0;
      k[0][j] = down ? -1.0 : 0.0;
      k[1][j] = down ? 1.0 : -1.0;
      k[2][j] = down ? 0.0 : 1.0;
    }
  else
  {
    const value_t dz = V.dz, dm = f > 0 ? W.face[f - 1].dz : dz, dp = f + 1 < K ? W.face[f + 1].dz : dz;
    const value_t c[3] = {-dz / (dm + dz), dp / (dz + dp) - dm / (dm + dz), dz / (dz + dp)};
    for (int o = 0; o < 3; o++)
      k[o][0] = k[o][1] = c[o];
  }
}

/// Stage 4, face f: the face residual R_f with the current momentum flux into out[OUT_RF] and row f of J_GG into jgg;
/// with cond also the secant friction slope where the flow reversed against the committed sign and row f of -J_GX
/// into the dGdX columns s n_vars + v (faces f - 1 .. f + 1 reach segments f - 1 .. f + 2).
DFM_HD inline int fi_row(const dfm_well_view& W, index_t f, bool cond)
{
  const dfm_if_view& V = W.face[f];
  const dfm_params& P = *V.P;
  const index_t K = W.n_if, nv = W.n_vars;
  const value_t G = fi_out(V, OUT_G), rM = fi_out(V, OUT_RHOM), dt = V.dt_s, Adz = P.area * V.dz;
  const dfm_fric fr = dfm_wall_friction(P, rM, fi_lag(V, LAG_MUM0))(G);
  value_t k[3][2], M = 0, dM[3] = {0, 0, 0};
  fi_mom_coeffs(W, f, k);
  for (int o = 0; o < 3; o++)
    for (int j = 0; j < 2; j++)
    {
      const index_t fo = f - 1 + o;
      if (k[o][j] == 0)
        continue;
      value_t Phi, dPhi = 0;
      if (fo >= 0 && fo < K)
        fi_phi(W, fo, j, Phi, dPhi);
      else
        Phi = fi_bmom(W, fo, j);
      M += k[o][j] * Phi;
      dM[o] += k[o][j] * dPhi;
    }
  const value_t b = (W.GN[f] / dt - (V.Xb[V.L.p_var] * 1e5 - V.Xa[V.L.p_var] * 1e5) / V.dz) + V.gcos * rM;
  const value_t R = ((G / dt + fr.F) + M / Adz) - b;  // b factored out, so the round-off stays at its scale
  fi_out(V, OUT_RF) = R;
  const bool flip = cond && P.safeguard && *V.sign != 0 && dfm_flow_sign(G, rM, P.v_eps) == -*V.sign;
  W.jgg[K + f] = (1.0 / dt + (flip ? fr.sec : fr.FG)) + dM[1] / Adz;
  if (f > 0)
    W.jgg[f - 1] = dM[0] / Adz;  // dl[f - 1] = J_GG(f, f - 1)
  if (f + 1 < K)
    W.jgg[2 * K + f] = dM[2] / Adz;  // du[f] = J_GG(f, f + 1)
  if (cond)
  {
    for (index_t c = 0; c < W.n_seg * nv; c++)
      W.dGdX[c * K + f] = 0.0;
    const dfm_recon Ff = dfm_reconstruct(V);
    for (index_t j = 0; j < 2 * nv; j++)  // friction and b(X) on segments f, f + 1
    {
      const dfm_recon_d D = dfm_reconstruct_d(V, Ff, j);
      W.dGdX[(f * nv + j) * K + f] -= ((-fr.F / rM) * D.rM + D.dp / V.dz) - V.gcos * D.rM;
    }
    for (int o = 0; o < 3; o++)  // momentum flux of faces f - 1 .. f + 1
    {
      const index_t fo = f - 1 + o;
      if (fo < 0 || fo >= K || (k[o][0] == 0 && k[o][1] == 0))
        continue;
      const dfm_if_view& Vo = W.face[fo];
      const dfm_recon Fo = dfm_reconstruct(Vo);
      const value_t den = Fo.sG + Fo.sL, hG = Fo.sG / den, hL = Fo.sL / den;
      const value_t vG = fi_out(Vo, OUT_VG), vL = fi_out(Vo, OUT_VL);
      for (index_t j = 0; j < 2 * nv; j++)  // dPhi_j/dX = A ((drho hs + rho dhs) v^2 + 2 rho hs v dv/dX|_G)
      {
        const dfm_recon_d D = dfm_reconstruct_d(Vo, Fo, j);
        value_t dq[5];
        dfm_dq(Fo, D, 0.0, dq);
        const value_t dvG = Vo.der[Vo.g * Vo.der_ps + j], dvL = Vo.der[Vo.l * Vo.der_ps + j];
        const value_t dPG = P.area * ((D.rG * hG + Fo.rG * dq[1]) * vG * vG + 2.0 * (Fo.rG * hG) * vG * dvG);
        const value_t dPL = P.area * ((D.rL * hL + Fo.rL * dq[2]) * vL * vL + 2.0 * (Fo.rL * hL) * vL * dvL);
        W.dGdX[(fo * nv + j) * K + f] -= (k[o][0] * dPG + k[o][1] * dPL) / Adz;
      }
    }
  }
  return std::isfinite(R) ? 0 : DFM_NONFINITE;
}

/// Stage 5: partially pivoted LU of the tridiagonal J_GG in jgg = dl | d | du | du2 as LAPACK dgttrf, with the row
/// swaps in piv (1 where rows i, i + 1 were exchanged); DFM_PIVOT if a pivot of U is below 1e-12 of its row's 1-norm
/// in J_GG. Needs n_if >= 1.
DFM_HD inline int fi_factor(const dfm_well_view& W)
{
  const index_t n = W.n_if;
  value_t *dl = W.jgg, *d = W.jgg + n, *du = W.jgg + 2 * n, *du2 = W.jgg + 3 * n;
  int st = 0;
  value_t nrm = std::fabs(d[0]) + (n > 1 ? std::fabs(du[0]) : 0.0);  // row 0, before it changes
  for (index_t i = 0; i < n - 1; i++)
  {
    const value_t nrm1 = (std::fabs(dl[i]) + std::fabs(d[i + 1])) + (i + 2 < n ? std::fabs(du[i + 1]) : 0.0);
    W.piv[i] = 0;
    if (i + 2 < n)
      du2[i] = 0.0;
    if (std::fabs(d[i]) >= std::fabs(dl[i]))
    {
      if (d[i] != 0)
      {
        const value_t fact = dl[i] / d[i];
        dl[i] = fact;
        d[i + 1] = d[i + 1] - fact * du[i];
      }
    }
    else
    {
      const value_t fact = d[i] / dl[i], temp = du[i];
      d[i] = dl[i];
      dl[i] = fact;
      du[i] = d[i + 1];
      d[i + 1] = temp - fact * d[i + 1];
      if (i + 2 < n)
      {
        du2[i] = du[i + 1];
        du[i + 1] = -fact * du[i + 1];
      }
      W.piv[i] = 1;
    }
    if (!(std::fabs(d[i]) >= DFM_FI_PIVOT * nrm) || d[i] == 0)
      st = DFM_PIVOT;
    nrm = nrm1;
  }
  W.piv[n - 1] = 0;
  if (!(std::fabs(d[n - 1]) >= DFM_FI_PIVOT * nrm) || d[n - 1] == 0)
    st = DFM_PIVOT;
  return st;
}

/// Stage 6: J_GG x = b in place on column c of dGdX with fi_factor's LU, replaying its row swaps in the forward pass
/// (dgtts2); column 0 is the Newton step, every column a dG/dX column at the condensation. Needs n_if >= 1.
DFM_HD inline void fi_solve(const dfm_well_view& W, index_t c)
{
  const index_t n = W.n_if;
  const value_t *dl = W.jgg, *d = W.jgg + n, *du = W.jgg + 2 * n, *du2 = W.jgg + 3 * n;
  value_t* x = W.dGdX + c * n;
  for (index_t i = 0; i < n - 1; i++)
    if (!W.piv[i])
      x[i + 1] = x[i + 1] - dl[i] * x[i];
    else
    {
      const value_t t = x[i];
      x[i] = x[i + 1];
      x[i + 1] = t - dl[i] * x[i];
    }
  x[n - 1] = x[n - 1] / d[n - 1];
  if (n > 1)
    x[n - 2] = (x[n - 2] - du[n - 2] * x[n - 1]) / d[n - 2];
  for (index_t i = n - 3; i >= 0; i--)
    x[i] = ((x[i] - du[i] * x[i + 1]) - du2[i] * x[i + 2]) / d[i];
}

/// Stage 7, face f at the converged velocities: re-freeze each direction that |v_j| > max(eps_v, X_tol)
/// contradicts, by sign(v_j) and with magnitude 2 + pass, which marks the re-check that changed it. Returns the number
/// of re-frozen directions and adds to back those the first re-check had changed: a second re-check that changes
/// exactly those restores the predictor's direction set. A phase without momentum flux at faces f - 1 .. f + 1
/// (zero saturation at a face, zero bmom at an exterface), whose direction changes neither R nor J_GG, is re-frozen
/// with magnitude 1 and not counted, so it costs no restart.
DFM_HD inline index_t fi_recheck(const dfm_well_view& W, index_t f, index_t pass, index_t& back)
{
  const dfm_if_view& V = W.face[f];
  const value_t tol = std::fmax(V.P->v_eps, DFM_FI_XTOL);
  const index_t row[2] = {OUT_VG, OUT_VL}, ph[2] = {V.g, V.l};
  index_t n = 0;
  for (int j = 0; j < 2; j++)
  {
    const value_t v = fi_out(V, row[j]);
    int8_t& d = W.dir[ph[j] * W.n_if + f];
    if (!(std::fabs(v) > tol && (v > 0) != (d > 0)))
      continue;
    bool flux = false;
    for (index_t fo = f - 1; fo <= f + 1; fo++)
      flux = flux || (fo >= 0 && fo < W.n_if ? fi_out(W.face[fo], j ? OUT_SL : OUT_SG) != 0 : fi_bmom(W, fo, j) != 0);
    back += flux && (d == 2 || d == -2);
    d = int8_t((v > 0 ? 1 : -1) * (flux ? 2 + pass : 1));
    n += flux;
  }
  return n;
}

/// Stage 8, face f: total derivatives dv/dX|_G + (dv/dG) dG_f/dX on segments f, f + 1 into der, v into vel and dv/dG
/// into dvdG, all in m/day like the other presets; other phases +0.0. dvdG and dGdX are the factors of
/// add_dfm_nonlocal (fi_nonlocal). DFM_NONFINITE if an output or row f of dGdX is not finite.
DFM_HD inline int fi_finish(const dfm_well_view& W, index_t f)
{
  const dfm_if_view& V = W.face[f];
  const index_t K = W.n_if, nv = W.n_vars, ph[2] = {V.g, V.l};
  const value_t v[2] = {fi_out(V, OUT_VG), fi_out(V, OUT_VL)};
  bool ok = true;
  for (index_t c = 0; c < W.n_seg * nv; c++)
    ok = ok && std::isfinite(W.dGdX[c * K + f]);
  for (index_t p = 0; p < W.nph; p++)
    if (p != V.g && p != V.l)
    {
      V.vel[p * V.vel_ps] = 0.0;
      W.dvdG[p * K + f] = 0.0;
      for (index_t c = 0; c < 2 * nv; c++)
        V.der[p * V.der_ps + c] = 0.0;
    }
  for (int j = 0; j < 2; j++)
  {
    value_t* d = V.der + ph[j] * V.der_ps;
    const value_t a = W.dvdG[ph[j] * K + f];
    for (index_t c = 0; c < 2 * nv; c++)  // dGdX column of local column c: segment f or f + 1 = f nv + c
    {
      d[c] = (d[c] + a * W.dGdX[(f * nv + c) * K + f]) * 86400.0;
      ok = ok && std::isfinite(d[c]);
    }
    V.vel[ph[j] * V.vel_ps] = ((v[j] * 24) * 60) * 60;
    W.dvdG[ph[j] * K + f] = a * 86400.0;
    ok = ok && std::isfinite(V.vel[ph[j] * V.vel_ps]) && std::isfinite(W.dvdG[ph[j] * K + f]);
  }
  if (V.l2 >= 0)  // a second liquid L_b moves with the combined liquid
  {
    V.vel[V.l2 * V.vel_ps] = V.vel[V.l * V.vel_ps];
    W.dvdG[V.l2 * K + f] = W.dvdG[V.l * K + f];
    W.dir[V.l2 * K + f] = W.dir[V.l * K + f];
    for (index_t c = 0; c < 2 * nv; c++)
      V.der[V.l2 * V.der_ps + c] = V.der[V.l * V.der_ps + c];
  }
  const value_t G = fi_out(V, OUT_G), rM = fi_out(V, OUT_RHOM);
  fi_out(V, OUT_VM) = G / rM;
  fi_out(V, OUT_RF) = std::fabs(fi_out(V, OUT_RF)) / (rM * dfm_g);
  *V.sign_cur = dfm_flow_sign(G, rM, V.P->v_eps);
  return ok ? 0 : DFM_NONFINITE;
}

/// R and J_GG at the G in out over the whole well.
template <bool C> int fi_eval(const dfm_well_view& W)
{
  int st = 0;
  for (index_t f = 0; f < W.n_if; f++)
    st |= fi_split<C>(W, f, false);
  for (index_t f = 0; f < W.n_if; f++)
    st |= fi_row(W, f, false);
  return st;
}

inline value_t fi_rnorm(const dfm_well_view& W)
{
  value_t m = 0;
  for (index_t f = 0; f < W.n_if; f++)
    m = fi_max(m, std::fabs(fi_out(W.face[f], OUT_RF)));
  return m;
}

/// Damped Newton on the face system at frozen directions from the G in out: the LU step, halved while
/// ||R||_inf grows (at most DFM_FI_HALVINGS times), until max_f |dG_f| <= tol max_f max(|G_f|, rho_M,f 1e-3 m/s).
/// Columns 0 and 1 of dGdX hold the step and the iterate before it until the condensation.
template <bool C> int fi_newton(const dfm_well_view& W, index_t& nit)
{
  const index_t K = W.n_if;
  value_t *dG = W.dGdX, *G0 = W.dGdX + K;
  int st = fi_eval<C>(W);
  value_t rn = fi_rnorm(W);
  for (index_t it = 0; it < DFM_FACE_MAXIT; it++)
  {
    if (st || (st = fi_factor(W)))
      return st;
    for (index_t f = 0; f < K; f++)
    {
      dG[f] = -fi_out(W.face[f], OUT_RF);
      G0[f] = fi_out(W.face[f], OUT_G);
    }
    fi_solve(W, 0);
    nit++;
    value_t step = 0, scale = 0;
    for (index_t f = 0; f < K; f++)
    {
      step = fi_max(step, std::fabs(dG[f]));
      scale = fi_max(scale, std::fmax(std::fabs(G0[f] + dG[f]), fi_out(W.face[f], OUT_RHOM) * 1e-3));
    }
    if (step <= DFM_FACE_TOL * scale)  // a converged step is taken whole: its R can sit at the round-off floor
    {
      for (index_t f = 0; f < K; f++)
        fi_out(W.face[f], OUT_G) = G0[f] + dG[f];
      return 0;
    }
    value_t lam = 1.0;
    for (index_t h = 0;; h++, lam *= 0.5)
    {
      for (index_t f = 0; f < K; f++)
        fi_out(W.face[f], OUT_G) = G0[f] + lam * dG[f];
      st = fi_eval<C>(W);
      const value_t rt = fi_rnorm(W);
      if (!st && rt <= rn)
      {
        rn = rt;
        break;
      }
      if (h == DFM_FI_HALVINGS)
        return st ? st : int(DFM_DAMP);
    }
  }
  return DFM_MAXIT;
}

/// CPU driver of one fully implicit well: predictor, frozen directions ('upwind' only), damped Newton with at most
/// two direction re-checks, then the condensation dG/dX = -J_GG^-1 J_GX with one LU and n_seg n_vars solves. Returns
/// 0 or dfm_status bits; on bits evaluate_dfm_wells drops the well one level (dfm_fallback_level).
template <bool C> int dfm_well_fi(const dfm_well_view& W)
{
  const index_t K = W.n_if;
  if (K < 1)  // a single segment has no interface, and the LU stages need one row
    return 0;
  const bool up = W.pol & POL_UPWIND;  // 'centred' reads no directions
  int st = 0;
  index_t nit = 0, n1 = 0;
  for (index_t f = 0; f < K; f++)
    fi_predict(W, f);
  if (up)
  {
    for (index_t f = 0; f < K; f++)
      st |= fi_split<C>(W, f, false);
    if (st)
      return st;
    for (index_t f = 0; f < K; f++)
      fi_freeze(W, f);
  }
  for (index_t pass = 0;; pass++)
  {
    if ((st = fi_newton<C>(W, nit)))
      return st;
    for (index_t f = 0; f < K; f++)
      st |= fi_split<C>(W, f, true);
    if (st)
      return st;
    index_t n = 0, back = 0;
    for (index_t f = 0; up && f < K; f++)
      n += fi_recheck(W, f, pass, back);
    if (n == 0)
      break;
    if (pass == DFM_FI_REFREEZE || (pass == 1 && n == n1 && back == n))
      return DFM_DIRS;
    if (pass == 0)
      n1 = n;
  }
  for (index_t f = 0; f < K; f++)
    st |= fi_row(W, f, true);
  if (st || (st = fi_factor(W)))
    return st;
  for (index_t c = 0; c < W.n_seg * W.n_vars; c++)
    fi_solve(W, c);
  for (index_t f = 0; f < K; f++)
  {
    st |= fi_finish(W, f);
    fi_out(W.face[f], OUT_NIT) = value_t(nit);
  }
  return st;
}
