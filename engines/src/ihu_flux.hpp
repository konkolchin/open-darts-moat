#ifndef OPENDARTS_IHU_FLUX_HPP
#define OPENDARTS_IHU_FLUX_HPP

#include <cmath>

// Two-phase compositional WA-HU TV flux, positive from cell i to cell j.
// Existing FLUX_OP values contain phase molar density times component mole fraction.
// Gravity densities retain the arithmetic face average used by the PPU engine.
// Bosma et al. (2021), doi:10.1016/j.cma.2021.114288, Eqs. 25-26 and 33-39.
template <class Engine>
void ihu_face_flux(const value_t* oi, const value_t* oj,
                   const value_t* odi, const value_t* odj,
                   value_t pi, value_t pj, value_t transmissibility, value_t gravity,
                   value_t gamma, value_t reference_density,
                   value_t (&flux)[2][Engine::NC_],
                   value_t (&der_i)[Engine::NC_][Engine::N_VARS],
                   value_t (&der_j)[Engine::NC_][Engine::N_VARS],
                   value_t (&phase_volume_flux)[2])
{
    constexpr int NV = Engine::N_VARS;
    constexpr int NC = Engine::NC_;
    constexpr int ND = 2 * NV;
    constexpr value_t inv_pi = 0.31830988618379067154;
    value_t mobility[2][2], dmobility[2][2][ND] = {};
    value_t gravity_potential[2], dgravity[2][ND] = {};
    value_t capillary_potential[2], dcapillary[2][ND] = {};
    value_t total_flux = 0, dtotal[ND] = {};
    const value_t scale = std::abs(gravity) * reference_density;

    for (int c = 0; c < NC; ++c)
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
        gravity_potential[p] = gravity * (oi[Engine::GRAV_OP + p] + oj[Engine::GRAV_OP + p]) / 2;
        capillary_potential[p] = oj[Engine::PC_OP + p] - oi[Engine::PC_OP + p];
        for (int v = 0; v < NV; ++v)
        {
            dmobility[p][0][v] = odi[(Engine::LAMBDA_OP + p) * NV + v];
            dmobility[p][1][NV + v] = odj[(Engine::LAMBDA_OP + p) * NV + v];
            dgravity[p][v] = gravity * odi[(Engine::GRAV_OP + p) * NV + v] / 2;
            dgravity[p][NV + v] = gravity * odj[(Engine::GRAV_OP + p) * NV + v] / 2;
            dcapillary[p][v] = -odi[(Engine::PC_OP + p) * NV + v];
            dcapillary[p][NV + v] = odj[(Engine::PC_OP + p) * NV + v];
        }
        const value_t potential = pi - pj - gravity_potential[p] + capillary_potential[p];
        value_t beta = potential >= 0 ? 1 : 0;
        value_t dbeta_dpotential = 0;
        if (scale > 0)
        {
            const value_t argument = gamma * potential / scale;
            beta = 0.5 + inv_pi * std::atan(argument);
            dbeta_dpotential = inv_pi * gamma / scale / (1 + argument * argument);
        }
        const value_t flow_mobility = beta * mobility[p][0] + (1 - beta) * mobility[p][1];
        total_flux += transmissibility * flow_mobility * potential;
        for (int v = 0; v < ND; ++v)
        {
            const value_t dpotential = (v == 0 ? 1 : 0) - (v == NV ? 1 : 0)
                                      - dgravity[p][v] + dcapillary[p][v];
            const value_t dflow_mobility = beta * dmobility[p][0][v] + (1 - beta) * dmobility[p][1][v]
                + dbeta_dpotential * dpotential * (mobility[p][0] - mobility[p][1]);
            dtotal[v] += transmissibility * (dflow_mobility * potential + flow_mobility * dpotential);
        }
    }

    // Each force has its own mobility and transported-composition donor.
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
            for (int v = 0; v < ND; ++v)
            {
                const value_t dl0 = dmobility[0][donor0][v], dl1 = dmobility[1][donor1][v];
                const value_t dfraction0 = (l1 * dl0 - l0 * dl1) / (sum * sum);
                dq[0][v] = dfraction0 * total_flux + l0 / sum * dtotal[v];
                dq[1][v] = -dfraction0 * total_flux + l1 / sum * dtotal[v];
            }
        }
        else
        {
            const value_t exchange_mobility = l0 * l1 / sum;
            q[0] = transmissibility * exchange_mobility * force_difference;
            q[1] = -q[0];
            for (int v = 0; v < ND; ++v)
            {
                const value_t dl0 = dmobility[0][donor0][v], dl1 = dmobility[1][donor1][v];
                const value_t dexchange = (l1 * l1 * dl0 + l0 * l0 * dl1) / (sum * sum);
                const value_t dforce = force == 1
                    ? dgravity[1][v] - dgravity[0][v]
                    : dcapillary[0][v] - dcapillary[1][v];
                dq[0][v] = transmissibility * (dexchange * force_difference + exchange_mobility * dforce);
                dq[1][v] = -dq[0][v];
            }
        }
        for (int p = 0; p < 2; ++p)
        {
            phase_volume_flux[p] += q[p];
            const bool from_i = q[p] >= 0;
            const value_t* op = from_i ? oi : oj;
            const value_t* dop = from_i ? odi : odj;
            for (int c = 0; c < NC; ++c)
            {
                const int index = Engine::FLUX_OP + p * Engine::NE + c;
                const value_t coefficient = op[index];
                flux[p][c] += q[p] * coefficient;
                for (int v = 0; v < NV; ++v)
                {
                    der_i[c][v] += dq[p][v] * coefficient + (from_i ? q[p] * dop[index * NV + v] : 0);
                    der_j[c][v] += dq[p][NV + v] * coefficient + (from_i ? 0 : q[p] * dop[index * NV + v]);
                }
            }
        }
    }
}

#endif
