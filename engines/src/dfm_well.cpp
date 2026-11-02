#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>

#include "dfm_fi.h"

/// Throw unless the kernel evaluates the momentum policy p on well w: 0 (semi_explicit), F (implicit_friction), F|C
/// (implicit_local), or F|A and F|C|A (fully_implicit with lagged or current closures), U ('upwind') only with A; A
/// also needs the factor arrays, which allocate sizes only for a dense well
static void dfm_check_policy(const dfm_well& w, uint8_t p, const std::string& what)
{
    if (p != 0 && (!(p & POL_FRICTION) || p > 15 || ((p & POL_UPWIND) && !(p & POL_ACCEL))))
        throw std::invalid_argument(what + " " + std::to_string(p) + " is not implemented; 0 (semi_explicit), 1 "
            "(implicit_friction), 3 (implicit_local) and 5, 7, 13 or 15 (fully_implicit) are");
    if ((p & POL_ACCEL) && w.n_if > 0 && w.fi.empty())
        throw std::invalid_argument(what + " " + std::to_string(p) + " needs a dense DFM well, flagged before "
            "allocate (engine.init)");
}

/// Fill v with x, after sizing the empty v of a first allocate to n (a later allocate keeps every size)
template <typename T> static void dfm_refill(std::vector<T>& v, size_t n, std::type_identity_t<T> x)
{
    v.resize(n);
    std::fill(v.begin(), v.end(), x);
}

void dfm_well::allocate(index_t n_seg_, index_t nph_, const dfm_layout& L_)
{
    // the kernel reads the nph operators from sat_op and from grav_op, operator pres_op and variable p_var
    const auto in_ops = [&L_](index_t op, index_t n) { return op >= 0 && op < L_.n_ops && n <= L_.n_ops - op; };
    if (n_seg_ < 1 || nph_ < 1 || L_.p_var < 0 || L_.p_var >= L_.n_vars || !in_ops(L_.sat_op, nph_) ||
        !in_ops(L_.grav_op, nph_) || !in_ops(L_.pres_op, 1))
        throw std::invalid_argument("A DFM well needs n_seg >= 1, nph >= 1, 0 <= p_var < n_vars and a layout with the "
            "nph operators from sat_op and from grav_op and operator pres_op among its n_ops");
    const index_t K = n_seg_ - 1, nv = L_.n_vars;
    const size_t n_fi = dense ? (4 + n_seg_ * nv + nph_ + 2 * nph_ * nv) * K : 0;
    // numpy views of the arrays keep the well alive but not its buffers, which therefore never move
    if (n_seg > 0 && (n_seg_ != n_seg || nph_ != nph || nv != L.n_vars || n_fi != fi.size()))
        throw std::invalid_argument("A DFM well keeps the sizes of its first allocate: n_seg, nph, n_vars and dense");
    n_seg = n_seg_, n_if = K, nph = nph_, L = L_;
    const value_t nan = std::numeric_limits<value_t>::quiet_NaN();
    dfm_refill(geom, N_GEO * K, nan);
    dfm_refill(lag, N_LAG * K, nan);
    dfm_refill(bmom, 2 * 3, 0.0);
    dfm_refill(flow_sign, K, 0);
    dfm_refill(flow_sign_cur, K, 0);
    dfm_refill(out, N_OUT * K, 0.0);
    dfm_refill(fi, n_fi, 0.0);
    dfm_refill(fi_dir, dense ? (nph + 1) * K : 0, 0);
    level = policy, n_fallback = 0, lag_valid = false;
}

void dfm_well::set_mobile_phases(index_t g, index_t l, index_t l2)
{
    if (g < 0 || l < 0 || l2 < -1 || g >= nph || l >= nph || l2 >= nph || g == l || g == l2 || l == l2)
        throw std::invalid_argument("The mobile phases of a DFM well must be distinct phases below nph = " +
            std::to_string(nph) + ", with l2 = -1 for one liquid");
    mobile = { g, l, l2 };
}

void dfm_well::commit_lag()
{
    lag_valid = true, lag_epoch++, level = policy, n_fallback = 0;
    std::fill(flow_sign.begin(), flow_sign.end(), 0);
    std::fill(flow_sign_cur.begin(), flow_sign_cur.end(), 0);
}

void dfm_well::commit_static()
{
    dfm_check_policy(*this, policy, "DFM momentum policy");
    if (mobile[0] < 0 || mobile[1] < 0)
        throw std::invalid_argument("Set the mobile phases of a DFM well before commit_static");
    // Colebrook has no root outside 0 <= rr < 3.7065, and the jump of a step law needs phi(re_hi) > 16
    if ((policy & POL_FRICTION) && !(P.diam > 0 && P.rough_rel >= 0 && P.rough_rel < 3.7065 && P.re_lo <= P.re_hi &&
                                     (P.re_lo < P.re_hi || P.re_hi >= 1200)))
        throw std::invalid_argument("The current friction of a DFM well needs diam > 0, 0 <= rough_rel < 3.7065 and "
            "re_lo < re_hi, or a step re_lo == re_hi >= 1200");
    // the K blend jumps unless a1 < a2, and the liquid weight carries O(clip_eps) of the clips into v_L as
    // clip_eps/s_eps
    if ((policy & POL_CLOSURES) && !(P.drift_model <= 1 && P.c[2] < P.c[3] && P.s_eps >= P.clip_eps))
        throw std::invalid_argument("The current closures of a DFM well need drift_model 0 (shi_t2well) or 1 "
            "(tang_2019), a1 < a2 (shi_t2well: Cmax < 4/3) and s_eps >= clip_eps");
    if ((policy & POL_ACCEL) && !(P.area > 0))
        throw std::invalid_argument("The current momentum flux of a DFM well needs area > 0");
    static_epoch++;
}

/// View of interface m of well w, with vel and der in the layout of ms_well::phases_vels(_ders)
static dfm_if_view dfm_face_view(dfm_well& w, index_t m, const value_t* X, const value_t* vals, const value_t* ders,
                                 value_t dt_s, value_t* vel, value_t* der)
{
    const index_t nv = w.L.n_vars, no = w.L.n_ops, K = w.n_if;
    dfm_if_view V;
    V.Xa = X + m * nv, V.Xb = V.Xa + nv;
    V.va = vals + m * no, V.vb = V.va + no;
    V.da = ders + m * no * nv, V.db = V.da + no * nv;
    V.L = w.L, V.g = w.mobile[0], V.l = w.mobile[1], V.l2 = w.mobile[2];
    V.top = w.exclude_top && m == 0;
    V.dz = w.geom[GEO_DZ * K + m], V.gcos = w.geom[GEO_GCOS * K + m], V.incl = w.geom[GEO_INCL * K + m];
    V.C00 = w.lag[LAG_C00 * K + m], V.vD0 = w.lag[LAG_VD0 * K + m];
    V.w0 = w.lag[LAG_W0 * K + m], V.Sm = w.lag[LAG_SM * K + m];
    V.lag = &w.lag[LAG_GN * K + m], V.lag_stride = K;
    V.P = &w.P, V.dt_s = dt_s;
    V.sign = &w.flow_sign[m], V.sign_cur = &w.flow_sign_cur[m];
    V.vel = vel + m, V.der = der + m * 2 * nv, V.out = &w.out[m];
    V.vel_ps = K, V.der_ps = K * 2 * nv, V.out_ps = K, V.nph = w.nph;
    return V;
}

uint8_t dfm_well::evaluate_face(index_t m, const value_t* X, const value_t* vals, const value_t* ders, value_t dt_s,
                                uint8_t lvl, value_t* vel, value_t* der)
{
    const dfm_if_view V = dfm_face_view(*this, m, X, vals, ders, dt_s, vel, der);
    switch (lvl)
    {
    case 0:
        return dfm_interface<dfm_mode::closed_form, false>(V);
    case POL_FRICTION:
        return dfm_interface<dfm_mode::face_newton, false>(V);
    case POL_FRICTION | POL_CLOSURES:
        return dfm_interface<dfm_mode::face_newton, true>(V);
    default: // a fully implicit level, or one commit_static does not accept
        return DFM_NONFINITE;
    }
}

uint8_t dfm_well::evaluate_fi(const value_t* X, const value_t* vals, const value_t* ders, value_t dt_s, uint8_t lvl,
                              value_t* vel, value_t* der)
{
    const index_t nv = L.n_vars;
    std::vector<dfm_if_view> face(n_if);
    for (index_t m = 0; m < n_if; m++)
        face[m] = dfm_face_view(*this, m, X, vals, ders, dt_s, vel, der);
    dfm_well_view W;
    W.face = face.data(), W.n_if = n_if, W.n_seg = n_seg, W.n_vars = nv, W.nph = nph;
    W.GN = lag.data() + LAG_GN * n_if, W.bmom = bmom.data(), W.pol = lvl;
    W.jgg = fi.data(), W.dGdX = W.jgg + 4 * n_if, W.dvdG = W.dGdX + n_if * n_seg * nv, W.u = W.dvdG + nph * n_if;
    W.dir = fi_dir.data(), W.piv = W.dir + nph * n_if;
    return uint8_t((lvl & POL_CLOSURES) ? dfm_well_fi<true>(W) : dfm_well_fi<false>(W));
}

uint8_t dfm_well::check_face(index_t m, const value_t* vel, const value_t* der) const
{
    const index_t nd = 2 * L.n_vars;
    for (index_t p = 0; p < nph; p++)
    {
        const value_t* d = der + (p * n_if + m) * nd;
        if (!std::isfinite(vel[p * n_if + m]) || !std::all_of(d, d + nd, [](value_t x) { return std::isfinite(x); }))
            return DFM_NONFINITE;
    }
    return DFM_OK;
}

uint8_t dfm_well::evaluate(const value_t* X, const value_t* vals, const value_t* ders, value_t dt, uint8_t lvl,
                           value_t* vel, value_t* der)
{
    if (mobile[0] < 0 || mobile[1] < 0)
        throw std::invalid_argument("Set the mobile phases of a DFM well before evaluate");
    dfm_check_policy(*this, lvl, "DFM level");
    const value_t dt_s = ((dt * 24) * 60) * 60;
    if (lvl & POL_ACCEL)
        return evaluate_fi(X, vals, ders, dt_s, lvl, vel, der);
    uint8_t status = DFM_OK;
    for (index_t m = 0; m < n_if; m++)
        status |= evaluate_face(m, X, vals, ders, dt_s, lvl, vel, der);
    return status;
}

void dfm_well::add_nonlocal(value_t* jac, const index_t* diag)
{
    const index_t nv = L.n_vars;
    dfm_well_view W{};
    W.n_if = n_if, W.n_seg = n_seg, W.n_vars = nv, W.nph = nph;
    W.dGdX = fi.data() + 4 * n_if, W.dvdG = W.dGdX + n_if * n_seg * nv, W.u = W.dvdG + nph * n_if;
    for (index_t r = 0; r < n_seg; r++)
        for (index_t s = 0; s < n_seg; s++)
            fi_nonlocal(W, r, s, jac + (diag[r] - r + s) * nv * nv);
}

void dfm_add_source(value_t* rhs, const value_t* src, index_t n_vars, value_t dt)
{
    for (index_t v = 0; v < n_vars; v++)
        rhs[v] += src[v] * dt;
}

void dfm_test_friction(const dfm_params& P, index_t n, const value_t* Re, value_t* phi, value_t* dphi)
{
    for (index_t i = 0; i < n; i++)
    {
        value_t u = 1.0 / std::sqrt(0.005);
        const dfm_phi f = dfm_friction_phi(P, Re[i], u);
        phi[i] = f.phi, dphi[i] = f.dphi;
    }
}

value_t dfm_test_colebrook_u(value_t Re, value_t rr, value_t u)
{
    return dfm_colebrook_u(Re, rr, u);
}

void dfm_test_closure(const dfm_params& P, index_t n, const value_t* q, const value_t* sig, const value_t* mul,
                      const value_t* incl, value_t* C0, value_t* vd, value_t* dC0, value_t* dvd)
{
    for (index_t i = 0; i < n; i++)
    {
        const value_t* r = q + 6 * i;
        dual<5> c, v;
        dfm_closure(dfm_seed(r[0], r[1], r[2], r[3], r[4], r[5]), sig[i], mul[i], incl[i], P, c, v);
        C0[i] = c.v, vd[i] = v.v;
        std::copy_n(c.d, 5, dC0 + 5 * i), std::copy_n(v.d, 5, dvd + 5 * i);
    }
}

void dfm_test_split(const dfm_params& P, index_t n, const value_t* q, const value_t* sig, const value_t* mul,
                    const value_t* incl, const value_t* C00, const value_t* vD0, value_t* vG, value_t* vL, value_t* C0,
                    value_t* vd, value_t* dvG, value_t* dvL)
{
    for (index_t i = 0; i < n; i++)
    {
        const value_t* r = q + 6 * i;
        const dfm_face<dual<5>> f = dfm_seed(r[0], r[1], r[2], r[3], r[4], r[5]);
        dual<5> c(C00 ? C00[i] : 0.0), v(vD0 ? vD0[i] : 0.0);
        if (!C00)
            dfm_closure(f, sig[i], mul[i], incl[i], P, c, v);
        const dfm_vel<dual<5>> s = dfm_split(f, c, v, P.s_eps);
        vG[i] = s.vG.v, vL[i] = s.vL.v, C0[i] = s.C0.v, vd[i] = s.vd.v;
        std::copy_n(s.vG.d, 5, dvG + 5 * i), std::copy_n(s.vL.d, 5, dvL + 5 * i);
    }
}
