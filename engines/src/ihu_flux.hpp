#ifndef OPENDARTS_IHU_FLUX_HPP
#define OPENDARTS_IHU_FLUX_HPP

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>
#include <vector>
#include "globals.h"  // OPENDARTS_HOST_DEVICE

// Face density of a phase in the gravity term of the super engines, PPU and IHU, rho_ij = (c_i rho_i + c_j rho_j) / 2,
// from the cell densities rho and saturations s (sim_params::gravity_face_density_t):
//   GRAV_DENSITY_MEAN:       c = 1;
//   GRAV_DENSITY_SATURATION: c_i = 2 w_i / (w_i + w_j) with w = max(s, 0) + 1e-10.
// The derivative is d rho_ij = (c_i d rho_i + c_j d rho_j) / 2 + e_i d s_i + e_j d s_j; e is nonzero for the
// saturation weights only, so the mean keeps the expressions of the plain mean.
template <uint8_t MODE>
OPENDARTS_HOST_DEVICE inline void gravity_face_weights(value_t s_i, value_t s_j, value_t rho_i, value_t rho_j,
                                                       value_t &c_i, value_t &c_j, value_t &e_i, value_t &e_j)
{
    if constexpr (MODE == sim_params::GRAV_DENSITY_SATURATION)
    {
        const value_t w_i = (s_i > 0 ? s_i : 0.0) + 1e-10, w_j = (s_j > 0 ? s_j : 0.0) + 1e-10;
        const value_t inv_w = 1 / (w_i + w_j); // one division: FP64 divisions are slow on most GPUs
        c_i = 2 * w_i * inv_w;
        c_j = 2 * w_j * inv_w;
        e_i = s_i > 0 ? w_j * (rho_i - rho_j) * inv_w * inv_w : 0.0;
        e_j = s_j > 0 ? w_i * (rho_j - rho_i) * inv_w * inv_w : 0.0;
    }
    else
    {
        c_i = c_j = 1.0;
        e_i = e_j = 0.0;
    }
}

// Two-phase WA-HU TV flux of every equation, positive from cell i to cell j, and its derivatives with respect to the
// variables of cell i (der_i) and of cell j (der_j).
// FLUX_OP values hold what an equation transports in a phase: molar density times component mole fraction, and in the
// energy row of a thermal engine the enthalpy density, to which the potential energy of the phase mass,
// GRAV_OP * cell_spe, is added as in the PPU flux. The viscous, gravity and capillary parts each take these values from
// their own donor cell (Eqs. (37)-(38)).
// GRAV_DENS selects the face density of the gravity term (gravity_face_weights; the saturation weights are Eq. (14)).
// gamma is one value for both phases, where Eq. (30) gives one per phase, and the reference potential of Eq. (26) has
// no capillary part.
// With enable_permporo the permeability multiplier of a phase, the harmonic face average of MULT_OP + p as in the PPU
// flux, scales the mobilities of that phase in both cells, and so every part of its flux.
// Bosma et al. (2022), doi:10.1016/j.cma.2021.114288, Eqs. (14), (25)-(27) and (32)-(38).
template <class Engine, uint8_t GRAV_DENS>
OPENDARTS_HOST_DEVICE void ihu_face_flux(const value_t* oi, const value_t* oj, const value_t* odi, const value_t* odj,
                                         value_t pi, value_t pj, value_t transmissibility, value_t gravity,
                                         value_t spe_i, value_t spe_j, value_t gamma, value_t reference_density,
                                         bool enable_permporo, value_t (&flux)[2][Engine::NE],
                                         value_t (&der_i)[Engine::NE][Engine::N_VARS],
                                         value_t (&der_j)[Engine::NE][Engine::N_VARS],
                                         value_t (&phase_volume_flux)[2])
{
    constexpr int NV = Engine::N_VARS;
    constexpr int NE = Engine::NE;
    constexpr bool THERMAL = Engine::NE > Engine::NC_;
    constexpr int ND = 2 * NV;
    constexpr value_t inv_pi = 0.31830988618379067154;
    value_t mobility[2][2], dmobility[2][2][ND] = {};
    value_t gravity_potential[2], dgravity[2][ND] = {};
    value_t capillary_potential[2], dcapillary[2][ND] = {};
    value_t total_flux = 0, dtotal[ND] = {};
    const value_t scale = fabs(gravity) * reference_density;

    for (int c = 0; c < NE; ++c)
    {
        flux[0][c] = flux[1][c] = 0;
        for (int v = 0; v < NV; ++v)
            der_i[c][v] = der_j[c][v] = 0;
    }
    phase_volume_flux[0] = phase_volume_flux[1] = 0;

    for (int p = 0; p < 2; ++p)
    {
        mobility[p][0] = oi[Engine::LAMBDA_OP + p];
        mobility[p][1] = oj[Engine::LAMBDA_OP + p];
        value_t c_i, c_j, e_i, e_j;
        gravity_face_weights<GRAV_DENS>(oi[Engine::SAT_OP + p], oj[Engine::SAT_OP + p],
                                        oi[Engine::GRAV_OP + p], oj[Engine::GRAV_OP + p], c_i, c_j, e_i, e_j);
        gravity_potential[p] = gravity * (c_i * oi[Engine::GRAV_OP + p] + c_j * oj[Engine::GRAV_OP + p]) / 2;
        capillary_potential[p] = oj[Engine::PC_OP + p] - oi[Engine::PC_OP + p];
        for (int v = 0; v < NV; ++v)
        {
            dmobility[p][0][v] = odi[(Engine::LAMBDA_OP + p) * NV + v];
            dmobility[p][1][NV + v] = odj[(Engine::LAMBDA_OP + p) * NV + v];
            dgravity[p][v] = gravity * (c_i * odi[(Engine::GRAV_OP + p) * NV + v]) / 2;
            dgravity[p][NV + v] = gravity * (c_j * odj[(Engine::GRAV_OP + p) * NV + v]) / 2;
            if constexpr (GRAV_DENS == sim_params::GRAV_DENSITY_SATURATION)
            {
                dgravity[p][v] += gravity * e_i * odi[(Engine::SAT_OP + p) * NV + v];
                dgravity[p][NV + v] += gravity * e_j * odj[(Engine::SAT_OP + p) * NV + v];
            }
            dcapillary[p][v] = -odi[(Engine::PC_OP + p) * NV + v];
            dcapillary[p][NV + v] = odj[(Engine::PC_OP + p) * NV + v];
        }
        if (enable_permporo)
        {
            const value_t mult_i = oi[Engine::MULT_OP + p], mult_j = oj[Engine::MULT_OP + p];
            const value_t mult_sum = mult_i + mult_j;
            // a phase blocked on both sides carries no flux; 0/0 would give NaN
            const value_t mult = mult_sum == 0 ? 0 : 2 * mult_i * mult_j / mult_sum;
            const value_t dmult_i = mult_sum == 0 ? 0 : 2 * mult_j * mult_j / (mult_sum * mult_sum);
            const value_t dmult_j = mult_sum == 0 ? 0 : 2 * mult_i * mult_i / (mult_sum * mult_sum);
            for (int s = 0; s < 2; ++s)
            {
                for (int v = 0; v < NV; ++v)
                {
                    dmobility[p][s][v] = mult * dmobility[p][s][v]
                        + mobility[p][s] * dmult_i * odi[(Engine::MULT_OP + p) * NV + v];
                    dmobility[p][s][NV + v] = mult * dmobility[p][s][NV + v]
                        + mobility[p][s] * dmult_j * odj[(Engine::MULT_OP + p) * NV + v];
                }
                mobility[p][s] *= mult;
            }
        }
        const value_t potential = pi - pj - gravity_potential[p] + capillary_potential[p];
        value_t beta = potential >= 0 ? 1 : 0;
        value_t dbeta_dpotential = 0;
        if (scale > 0)
        {
            const value_t argument = gamma * potential / scale;
            beta = 0.5 + inv_pi * atan(argument);
            dbeta_dpotential = inv_pi * gamma / scale / (1 + argument * argument);
        }
        const value_t flow_mobility = beta * mobility[p][0] + (1 - beta) * mobility[p][1];
        total_flux += transmissibility * flow_mobility * potential;
        for (int k = 0; k < ND; ++k)
        {
            const value_t dpressure = (k == Engine::P_VAR ? 1 : 0) - (k == NV + Engine::P_VAR ? 1 : 0);
            const value_t dpotential = dpressure - dgravity[p][k] + dcapillary[p][k];
            const value_t dflow_mobility = beta * dmobility[p][0][k] + (1 - beta) * dmobility[p][1][k]
                + dbeta_dpotential * dpotential * (mobility[p][0] - mobility[p][1]);
            dtotal[k] += transmissibility * (dflow_mobility * potential + flow_mobility * dpotential);
        }
    }

    // Each force has its own mobility and transported-quantity donor.
    for (int force = 0; force < 3; ++force)
    {
        value_t q[2] = {}, dq[2][ND] = {};
        const value_t force_difference = force == 1
            ? gravity_potential[1] - gravity_potential[0]
            : capillary_potential[0] - capillary_potential[1];
        const int donor0 = (force == 0 ? total_flux : force_difference) >= 0 ? 0 : 1;
        const int donor1 = force == 0 ? donor0 : 1 - donor0;
        const value_t l0 = mobility[0][donor0], l1 = mobility[1][donor1];
        const value_t sum = l0 + l1;
        if (sum <= 0)
            continue;
        if (force == 0)
        {
            q[0] = l0 / sum * total_flux;
            q[1] = l1 / sum * total_flux;
            for (int k = 0; k < ND; ++k)
            {
                const value_t dl0 = dmobility[0][donor0][k], dl1 = dmobility[1][donor1][k];
                const value_t dfraction0 = (l1 * dl0 - l0 * dl1) / (sum * sum);
                dq[0][k] = dfraction0 * total_flux + l0 / sum * dtotal[k];
                dq[1][k] = -dfraction0 * total_flux + l1 / sum * dtotal[k];
            }
        }
        else
        {
            const value_t exchange_mobility = l0 * l1 / sum;
            q[0] = transmissibility * exchange_mobility * force_difference;
            q[1] = -q[0];
            for (int k = 0; k < ND; ++k)
            {
                const value_t dl0 = dmobility[0][donor0][k], dl1 = dmobility[1][donor1][k];
                const value_t dexchange = (l1 * l1 * dl0 + l0 * l0 * dl1) / (sum * sum);
                const value_t dforce = force == 1
                    ? dgravity[1][k] - dgravity[0][k]
                    : dcapillary[0][k] - dcapillary[1][k];
                dq[0][k] = transmissibility * (dexchange * force_difference + exchange_mobility * dforce);
                dq[1][k] = -dq[0][k];
            }
        }
        for (int p = 0; p < 2; ++p)
        {
            phase_volume_flux[p] += q[p];
            const bool from_i = q[p] >= 0;
            const value_t* op = from_i ? oi : oj;
            const value_t* dop = from_i ? odi : odj;
            for (int c = 0; c < NE; ++c)
            {
                const int index = Engine::FLUX_OP + p * Engine::NE + c;
                value_t coefficient = op[index];
                if constexpr (THERMAL)
                    if (c == NE - 1)
                        coefficient += op[Engine::GRAV_OP + p] * (from_i ? spe_i : spe_j);
                flux[p][c] += q[p] * coefficient;
                for (int v = 0; v < NV; ++v)
                {
                    value_t dcoefficient = dop[index * NV + v];
                    if constexpr (THERMAL)
                        if (c == NE - 1)
                            dcoefficient += dop[(Engine::GRAV_OP + p) * NV + v] * (from_i ? spe_i : spe_j);
                    der_i[c][v] += dq[p][v] * coefficient + (from_i ? q[p] * dcoefficient : 0);
                    der_j[c][v] += dq[p][NV + v] * coefficient + (from_i ? 0 : q[p] * dcoefficient);
                }
            }
        }
    }
}

// The faces that take the IHU flux: connections between reservoir cells of one property region. conn_face maps every
// connection to its face (-1 for the other connections; both directions of a face share it), face_conn every face to
// its connection from the smaller to the larger block index.
inline void ihu_faces(const std::vector<index_t>& block_m, const std::vector<index_t>& block_p,
                      const std::vector<index_t>& op_num, index_t n_res_blocks,
                      std::vector<index_t>& conn_face, std::vector<index_t>& face_conn)
{
    const index_t n_conns = static_cast<index_t>(block_m.size());
    const auto face = [&](index_t c) { return std::minmax(block_m[c], block_p[c]); };
    std::vector<index_t> conns;
    for (index_t c = 0; c < n_conns; ++c)
        if (block_m[c] < n_res_blocks && block_p[c] < n_res_blocks && op_num[block_m[c]] == op_num[block_p[c]])
            conns.push_back(c);
    std::sort(conns.begin(), conns.end(), [&](index_t x, index_t y) { return face(x) < face(y); });
    conn_face.assign(n_conns, -1);
    face_conn.clear();
    for (size_t k = 0; k < conns.size(); k += 2)
    {
        if (k + 1 == conns.size() || face(conns[k]) != face(conns[k + 1]) || block_m[conns[k]] == block_m[conns[k + 1]])
            throw std::runtime_error("IHU requires each reservoir connection stored once in each direction");
        conn_face[conns[k]] = conn_face[conns[k + 1]] = static_cast<index_t>(face_conn.size());
        face_conn.push_back(block_m[conns[k]] < block_p[conns[k]] ? conns[k] : conns[k + 1]);
    }
}

#endif
