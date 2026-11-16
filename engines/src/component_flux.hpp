#ifndef OPENDARTS_COMPONENT_FLUX_HPP
#define OPENDARTS_COMPONENT_FLUX_HPP

#include <cmath>
#include "globals.h"   // OPENDARTS_HOST_DEVICE
#include "ihu_flux.hpp" // gravity_face_weights

// Component hybrid upwinding (CHU): the flux of a component (and of the energy) is split into the motion with the
// whole fluid and the motion of the phases against each other. Any number of phases. Two variants:
//
//   CHU_TOTAL (flux_scheme 'chu_t'): mean potential and component buoyancy.
//   CHU_EXCHANGE (flux_scheme 'chu_x'): total flux and a zero-sum exchange between the phases.
//
// With beta_cp = x_cp rho_p lambda_p (FLUX_OP * LAMBDA_OP) the amount of component c that phase p carries per unit
// potential drop and Psi_p = p_i - p_j - rho_p,ij g dz + (pc_p,j - pc_p,i) the potential drop of phase p over the face
// (the one of PPU), both use the smooth weights of IHU,
//
//   w_p = omega_p lambda_p,i + (1 - omega_p) lambda_p,j,
//   omega_p = 1/2 + atan(gamma Psi_p / (|g dz| rho_ref)) / pi   (1/2 for gamma = 0; gamma = chu_smoothing).
//
// CHU_TOTAL. The mean potential is the total volume flux over the total mobility, Psi_T = sum_p w_p Psi_p / sum_p w_p,
// and the flux is
//
//   F_c = T sum_p [ beta_cp,up(Psi_T) Psi_T + beta_cp,donor(Psi_p - Psi_T) (Psi_p - Psi_T) ].
//
// Psi_p - Psi_T = (rho_T - rho_p,ij) g dz + capillary part, with the mixture density rho_T = sum_p w_p rho_p,ij /
// sum_p w_p, holds no pressure: phases lighter than the mixture give from below, heavier ones from above, whatever the
// pressure solution. Summed over the phases, the relative part is T g dz Lambda_c (rho_T - rho_c) with the component
// mobility Lambda_c = sum_p beta_cp and the component density rho_c = sum_p beta_cp rho_p,ij / Lambda_c of the donor
// cells: the buoyancy of the component in the mixture. The phase volume flux is
// q_p = T (lambda_p,up Psi_T + lambda_p,donor (Psi_p - Psi_T)). The slope of the total flux in pressure jumps between
// the total mobilities of the two cells where Psi_T changes sign.
//
// CHU_EXCHANGE (component_face_flux_exchange below). The total flux has one slope, T sum_p w_p, on both sides of zero.
//
// Both variants define one volume flux per phase, and every row is that flux times what the phase holds in the cell
// it is taken from. The energy row is treated as the mass rows (in a thermal engine the potential energy
// GRAV_OP * cell_spe is added to the enthalpy density, as in the PPU flux): the enthalpy moves with the mass.
//
// The flux is positive from cell i to cell j; flux[p][c] is the part carried by phase p (output only), der_i/der_j are
// the derivatives of sum_p flux[p][c], phase_volume_flux is q_p.
enum component_flux_mode_t { CHU_TOTAL = 0, CHU_EXCHANGE = 1 };

// CHU_EXCHANGE (flux_scheme 'chu_x'): total flux and a zero-sum exchange between the phases, driven by the whole
// potential difference (gravity and capillarity together).
//
//   u_T = T sum_p w_p Psi_p, on a face without a gravity term with the upstream mobilities (omega_p = 1 or 0);
//   q_p = lambda_p,up(u_T) / lambda_T,up u_T + T sum_q E_pq (Psi_p - Psi_q),
//   E_pq = l_p l_q / (l_p + l_q + sum_{r != p,q} w_r),  l_p the mobility of p in the cell it leaves by the sign of
//   Psi_p - Psi_q, l_q the mobility of q in the other cell.
//
// The exchange carries no net volume (the phase fluxes sum to u_T) and vanishes with the mobility of either partner.
// For two phases it is the gravity part of IHU with one donor pair for gravity and capillarity, so that a
// capillary-gravity equilibrium (Psi_p = 0 for the mobile phases) is a rest state; the sum over the other phases in
// E_pq makes the scheme consistent for more phases. Every row takes what a phase holds from the cell whose mobility it
// is moved with.
template <class Engine, uint8_t GRAV_DENS>
OPENDARTS_HOST_DEVICE void component_face_flux_exchange(const value_t* oi, const value_t* oj, const value_t* odi,
                                                        const value_t* odj, value_t pi, value_t pj,
                                                        value_t transmissibility, value_t gravity, value_t spe_i,
                                                        value_t spe_j, value_t gamma, value_t reference_density,
                                                        value_t (&flux)[Engine::NP_][Engine::NE],
                                                        value_t (&der_i)[Engine::NE][Engine::N_VARS],
                                                        value_t (&der_j)[Engine::NE][Engine::N_VARS],
                                                        value_t (&phase_volume_flux)[Engine::NP_])
{
    constexpr int NV = Engine::N_VARS;
    constexpr int NE = Engine::NE;
    constexpr int NP = Engine::NP_;
    constexpr bool THERMAL = Engine::NE > Engine::NC_;
    constexpr int ND = 2 * NV;
    constexpr value_t inv_pi = 0.31830988618379067154;
    const value_t* o[2] = {oi, oj};
    const value_t* od[2] = {odi, odj};
    const value_t spe[2] = {spe_i, spe_j};
    value_t der[NE][ND];

    for (int c = 0; c < NE; ++c)
    {
        for (int p = 0; p < NP; ++p)
            flux[p][c] = 0;
        for (int k = 0; k < ND; ++k)
            der[c][k] = 0;
        for (int v = 0; v < NV; ++v)
            der_i[c][v] = der_j[c][v] = 0;
    }
    for (int p = 0; p < NP; ++p)
        phase_volume_flux[p] = 0;

    // what row c takes from phase p of cell k, and its derivative with respect to variable v of that cell
    const auto carried = [&](int k, int p, int c) {
        value_t value = o[k][Engine::FLUX_OP + p * NE + c];
        if constexpr (THERMAL)
            if (c == NE - 1)
                value += o[k][Engine::GRAV_OP + p] * spe[k];
        return value;
    };
    const auto dcarried = [&](int k, int p, int c, int v) {
        value_t value = od[k][(Engine::FLUX_OP + p * NE + c) * NV + v];
        if constexpr (THERMAL)
            if (c == NE - 1)
                value += od[k][(Engine::GRAV_OP + p) * NV + v] * spe[k];
        return value;
    };

    const value_t scale = fabs(gravity) * reference_density;
    value_t psi[NP], dpsi[NP][ND], w[NP], dw[NP][ND], u = 0, du[ND];
    for (int k = 0; k < ND; ++k)
        du[k] = 0;
    for (int p = 0; p < NP; ++p)
    {
        value_t c_i, c_j, e_i, e_j;
        gravity_face_weights<GRAV_DENS>(oi[Engine::SAT_OP + p], oj[Engine::SAT_OP + p],
                                        oi[Engine::GRAV_OP + p], oj[Engine::GRAV_OP + p], c_i, c_j, e_i, e_j);
        psi[p] = pi - pj - gravity * (c_i * oi[Engine::GRAV_OP + p] + c_j * oj[Engine::GRAV_OP + p]) / 2
                 + oj[Engine::PC_OP + p] - oi[Engine::PC_OP + p];
        for (int v = 0; v < NV; ++v)
        {
            dpsi[p][v] = -gravity * c_i * odi[(Engine::GRAV_OP + p) * NV + v] / 2 - odi[(Engine::PC_OP + p) * NV + v];
            dpsi[p][NV + v] = -gravity * c_j * odj[(Engine::GRAV_OP + p) * NV + v] / 2 + odj[(Engine::PC_OP + p) * NV + v];
            if constexpr (GRAV_DENS == sim_params::GRAV_DENSITY_SATURATION)
            {
                dpsi[p][v] -= gravity * e_i * odi[(Engine::SAT_OP + p) * NV + v];
                dpsi[p][NV + v] -= gravity * e_j * odj[(Engine::SAT_OP + p) * NV + v];
            }
        }
        dpsi[p][Engine::P_VAR] += 1;
        dpsi[p][NV + Engine::P_VAR] -= 1;

        value_t omega = 0.5, domega = 0;
        if (!(scale > 0))
            omega = psi[p] >= 0 ? 1.0 : 0.0;
        else if (gamma > 0)
        {
            const value_t arg = gamma * psi[p] / scale;
            omega = 0.5 + inv_pi * atan(arg);
            domega = inv_pi * gamma / scale / (1 + arg * arg);
        }
        const value_t l_i = oi[Engine::LAMBDA_OP + p], l_j = oj[Engine::LAMBDA_OP + p];
        w[p] = omega * l_i + (1 - omega) * l_j;
        for (int v = 0; v < NV; ++v)
        {
            dw[p][v] = omega * odi[(Engine::LAMBDA_OP + p) * NV + v] + domega * dpsi[p][v] * (l_i - l_j);
            dw[p][NV + v] = (1 - omega) * odj[(Engine::LAMBDA_OP + p) * NV + v] + domega * dpsi[p][NV + v] * (l_i - l_j);
        }
        u += w[p] * psi[p];
        for (int k = 0; k < ND; ++k)
            du[k] += dw[p][k] * psi[p] + w[p] * dpsi[p][k];
    }

    // the flowing mixture of the upstream cell with the total flux
    const int up = u >= 0 ? 0 : 1;
    value_t l_up = 0;
    for (int p = 0; p < NP; ++p)
        l_up += o[up][Engine::LAMBDA_OP + p];
    if (l_up > 0)
        for (int p = 0; p < NP; ++p)
        {
            const value_t fraction = o[up][Engine::LAMBDA_OP + p] / l_up;
            const value_t q = transmissibility * fraction * u;
            phase_volume_flux[p] += q;
            value_t dq[ND];
            for (int k = 0; k < ND; ++k)
                dq[k] = transmissibility * fraction * du[k];
            for (int v = 0; v < NV; ++v)
            {
                value_t dl = 0;
                for (int r = 0; r < NP; ++r)
                    dl += od[up][(Engine::LAMBDA_OP + r) * NV + v];
                dq[up * NV + v] += transmissibility * u * (od[up][(Engine::LAMBDA_OP + p) * NV + v] - fraction * dl) / l_up;
            }
            for (int c = 0; c < NE; ++c)
            {
                const value_t content = carried(up, p, c);
                flux[p][c] += q * content;
                for (int k = 0; k < ND; ++k)
                    der[c][k] += dq[k] * content;
                for (int v = 0; v < NV; ++v)
                    der[c][up * NV + v] += q * dcarried(up, p, c, v);
            }
        }

    // exchange of every pair of phases
    for (int p = 0; p < NP; ++p)
        for (int r = p + 1; r < NP; ++r)
        {
            const value_t difference = psi[p] - psi[r];
            const int a = difference >= 0 ? 0 : 1, b = 1 - a; // p leaves cell a, r leaves cell b
            const value_t l_p = o[a][Engine::LAMBDA_OP + p], l_r = o[b][Engine::LAMBDA_OP + r];
            value_t sum = l_p + l_r, dsum[ND];
            for (int k = 0; k < ND; ++k)
                dsum[k] = 0;
            for (int v = 0; v < NV; ++v)
            {
                dsum[a * NV + v] += od[a][(Engine::LAMBDA_OP + p) * NV + v];
                dsum[b * NV + v] += od[b][(Engine::LAMBDA_OP + r) * NV + v];
            }
            for (int other = 0; other < NP; ++other)
                if (other != p && other != r)
                {
                    sum += w[other];
                    for (int k = 0; k < ND; ++k)
                        dsum[k] += dw[other][k];
                }
            if (!(sum > 0))
                continue;
            const value_t exchange = l_p * l_r / sum;
            const value_t q = transmissibility * exchange * difference;
            value_t dq[ND];
            for (int k = 0; k < ND; ++k)
                dq[k] = transmissibility * (exchange * (dpsi[p][k] - dpsi[r][k]) - exchange / sum * dsum[k] * difference);
            for (int v = 0; v < NV; ++v)
            {
                dq[a * NV + v] += transmissibility * difference * od[a][(Engine::LAMBDA_OP + p) * NV + v] * l_r / sum;
                dq[b * NV + v] += transmissibility * difference * od[b][(Engine::LAMBDA_OP + r) * NV + v] * l_p / sum;
            }
            phase_volume_flux[p] += q;
            phase_volume_flux[r] -= q;
            for (int c = 0; c < NE; ++c)
            {
                const value_t content_p = carried(a, p, c), content_r = carried(b, r, c);
                flux[p][c] += q * content_p;
                flux[r][c] -= q * content_r;
                for (int k = 0; k < ND; ++k)
                    der[c][k] += dq[k] * (content_p - content_r);
                for (int v = 0; v < NV; ++v)
                {
                    der[c][a * NV + v] += q * dcarried(a, p, c, v);
                    der[c][b * NV + v] -= q * dcarried(b, r, c, v);
                }
            }
        }

    for (int c = 0; c < NE; ++c)
        for (int v = 0; v < NV; ++v)
        {
            der_i[c][v] = der[c][v];
            der_j[c][v] = der[c][NV + v];
        }
}

template <class Engine, uint8_t GRAV_DENS>
OPENDARTS_HOST_DEVICE void component_face_flux(const value_t* oi, const value_t* oj, const value_t* odi,
                                               const value_t* odj, value_t pi, value_t pj, value_t transmissibility,
                                               value_t gravity, value_t spe_i, value_t spe_j, int mode, value_t gamma,
                                               value_t reference_density,
                                               value_t (&flux)[Engine::NP_][Engine::NE],
                                               value_t (&der_i)[Engine::NE][Engine::N_VARS],
                                               value_t (&der_j)[Engine::NE][Engine::N_VARS],
                                               value_t (&phase_volume_flux)[Engine::NP_])
{
    if (mode == CHU_EXCHANGE)
    {
        component_face_flux_exchange<Engine, GRAV_DENS>(oi, oj, odi, odj, pi, pj, transmissibility, gravity, spe_i,
                                                        spe_j, gamma, reference_density, flux, der_i, der_j,
                                                        phase_volume_flux);
        return;
    }
    constexpr int NV = Engine::N_VARS;
    constexpr int NE = Engine::NE;
    constexpr int NP = Engine::NP_;
    constexpr bool THERMAL = Engine::NE > Engine::NC_;
    constexpr int ND = 2 * NV;
    constexpr value_t inv_pi = 0.31830988618379067154;
    const value_t* o[2] = {oi, oj};
    const value_t* od[2] = {odi, odj};
    const value_t spe[2] = {spe_i, spe_j};

    for (int c = 0; c < NE; ++c)
    {
        for (int p = 0; p < NP; ++p)
            flux[p][c] = 0;
        for (int v = 0; v < NV; ++v)
            der_i[c][v] = der_j[c][v] = 0;
    }
    for (int p = 0; p < NP; ++p)
        phase_volume_flux[p] = 0;

    // phase potential drops from i to j, the smooth weights and their derivatives with respect to
    // [variables of i, variables of j]
    const value_t scale = fabs(gravity) * reference_density;
    value_t psi[NP], dpsi[NP][ND], w[NP], dw[NP][ND], w_sum = 0, num = 0;
    for (int p = 0; p < NP; ++p)
    {
        value_t c_i, c_j, e_i, e_j;
        gravity_face_weights<GRAV_DENS>(oi[Engine::SAT_OP + p], oj[Engine::SAT_OP + p],
                                        oi[Engine::GRAV_OP + p], oj[Engine::GRAV_OP + p], c_i, c_j, e_i, e_j);
        psi[p] = pi - pj - gravity * (c_i * oi[Engine::GRAV_OP + p] + c_j * oj[Engine::GRAV_OP + p]) / 2
                 + oj[Engine::PC_OP + p] - oi[Engine::PC_OP + p];
        for (int v = 0; v < NV; ++v)
        {
            dpsi[p][v] = -gravity * c_i * odi[(Engine::GRAV_OP + p) * NV + v] / 2 - odi[(Engine::PC_OP + p) * NV + v];
            dpsi[p][NV + v] = -gravity * c_j * odj[(Engine::GRAV_OP + p) * NV + v] / 2 + odj[(Engine::PC_OP + p) * NV + v];
            if constexpr (GRAV_DENS == sim_params::GRAV_DENSITY_SATURATION)
            {
                dpsi[p][v] -= gravity * e_i * odi[(Engine::SAT_OP + p) * NV + v];
                dpsi[p][NV + v] -= gravity * e_j * odj[(Engine::SAT_OP + p) * NV + v];
            }
        }
        dpsi[p][Engine::P_VAR] += 1;
        dpsi[p][NV + Engine::P_VAR] -= 1;

        value_t omega = 0.5, domega = 0;
        if (gamma > 0 && scale > 0)
        {
            const value_t arg = gamma * psi[p] / scale;
            omega = 0.5 + inv_pi * atan(arg);
            domega = inv_pi * gamma / scale / (1 + arg * arg);
        }
        const value_t l_i = oi[Engine::LAMBDA_OP + p], l_j = oj[Engine::LAMBDA_OP + p];
        w[p] = omega * l_i + (1 - omega) * l_j;
        for (int v = 0; v < NV; ++v)
        {
            dw[p][v] = omega * odi[(Engine::LAMBDA_OP + p) * NV + v] + domega * dpsi[p][v] * (l_i - l_j);
            dw[p][NV + v] = (1 - omega) * odj[(Engine::LAMBDA_OP + p) * NV + v] + domega * dpsi[p][NV + v] * (l_i - l_j);
        }
        w_sum += w[p];
        num += w[p] * psi[p];
    }
    if (!(w_sum > 0))
        return; // nothing is mobile on either side

    // mean potential Psi_T
    const value_t psi_t = num / w_sum;
    value_t dpsi_t[ND];
    for (int k = 0; k < ND; ++k)
    {
        dpsi_t[k] = 0;
        for (int p = 0; p < NP; ++p)
            dpsi_t[k] += dw[p][k] * (psi[p] - psi_t) + w[p] * dpsi[p][k];
        dpsi_t[k] /= w_sum;
    }
    const int up = psi_t >= 0 ? 0 : 1;
    value_t mean = psi_t, dmean[ND];
    for (int k = 0; k < ND; ++k)
        dmean[k] = dpsi_t[k];

    for (int p = 0; p < NP; ++p)
    {
        const value_t rel = psi[p] - psi_t;
        const int donor = rel >= 0 ? 0 : 1;
        phase_volume_flux[p] = transmissibility * (o[up][Engine::LAMBDA_OP + p] * mean
                                                   + o[donor][Engine::LAMBDA_OP + p] * rel);
        for (int c = 0; c < NE; ++c)
        {
            // beta[k]: amount of the row quantity carried by the phase per unit potential drop, mobilities of cell k
            value_t beta[2], dbeta[2][NV];
            for (int k = 0; k < 2; ++k)
            {
                const int index = Engine::FLUX_OP + p * NE + c;
                value_t carried = o[k][index];
                const value_t lambda = o[k][Engine::LAMBDA_OP + p];
                if constexpr (THERMAL)
                    if (c == NE - 1)
                        carried += o[k][Engine::GRAV_OP + p] * spe[k];
                beta[k] = carried * lambda;
                for (int v = 0; v < NV; ++v)
                {
                    value_t dcarried = od[k][index * NV + v];
                    if constexpr (THERMAL)
                        if (c == NE - 1)
                            dcarried += od[k][(Engine::GRAV_OP + p) * NV + v] * spe[k];
                    dbeta[k][v] = dcarried * lambda + carried * od[k][(Engine::LAMBDA_OP + p) * NV + v];
                }
            }
            flux[p][c] = transmissibility * (beta[up] * mean + beta[donor] * rel);
            for (int v = 0; v < NV; ++v)
            {
                der_i[c][v] += transmissibility * (beta[up] * dmean[v] + beta[donor] * (dpsi[p][v] - dpsi_t[v])
                    + (up == 0 ? dbeta[0][v] * mean : 0) + (donor == 0 ? dbeta[0][v] * rel : 0));
                der_j[c][v] += transmissibility * (beta[up] * dmean[NV + v] + beta[donor] * (dpsi[p][NV + v] - dpsi_t[NV + v])
                    + (up == 1 ? dbeta[1][v] * mean : 0) + (donor == 1 ? dbeta[1][v] * rel : 0));
            }
        }
    }
}

#endif
