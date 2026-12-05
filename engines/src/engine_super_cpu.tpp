#include <algorithm>
#include <time.h>
#include <functional>
#include <string>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <iomanip>
#include <limits>
#include <math.h>
#include <stdexcept>

#include "engine_super_cpu.hpp"
#include "ihu_flux.hpp"
#include <stdexcept>
#include "conn_mesh.h"
#include "engine_super_adjoint.hpp"

#ifdef OPENDARTS_LINEAR_SOLVERS
#include "linsolv_superlu.hpp"
#else
#include "linsolv_bos_gmres.h"
#include "linsolv_bos_bilu0.h"
#include "linsolv_bos_cpr.h"
#include "linsolv_bos_amg.h"
#include "linsolv_amg1r5.h" // Not available in opendarts_linear_solvers
#include "linsolv_superlu.h"
#endif // OPENDARTS_LINEAR_SOLVERS

#ifdef OPENDARTS_LINEAR_SOLVERS
using namespace opendarts::linear_solvers;
#endif // OPENDARTS_LINEAR_SOLVERS

template <uint8_t NC, uint8_t NP, bool THERMAL>
int engine_super_cpu<NC, NP, THERMAL>::init(conn_mesh *mesh_, std::vector<ms_well *> &well_list_,
                                            std::vector<operator_set_gradient_evaluator_iface *> &acc_flux_op_set_list_,
                                            operator_set_gradient_evaluator_iface* thermal_var_etor_,
                                            sim_params *params_, timer_node *timer_)
{
  weno_check_setup(mesh_, params_, opt_history_matching);
  ihu_faces_ready = false; // the first IHU assembly maps the faces of this mesh

  // prepare dg_dx_n_temp for adjoint method
  if (opt_history_matching)
  {

    if (!dg_dx_n_temp)
    {
      dg_dx_n_temp = new csr_matrix<N_VARS>;
      dg_dx_n_temp->type = MATRIX_TYPE_CSR_FIXED_STRUCTURE;
    }

      // allocate Adjoint matrices
      (static_cast<csr_matrix<N_VARS>*>(dg_dx_n_temp))->init(mesh_->n_blocks, mesh_->n_blocks, N_VARS, mesh_->n_conns + mesh_->n_blocks);
  }

  engine_base::init_base<N_VARS>(mesh_, well_list_, acc_flux_op_set_list_, thermal_var_etor_, params_, timer_);
  this->expose_jacobian();

  // Initialize phase velocities at all connections including DFM wells
  one_way_phase_vels.resize(mesh_->n_conns / 2);
  phase_vels.resize(mesh_->n_conns);
  phases_vels.resize(mesh_->n_conns * NP);   // velocities are stored phase-wise

  // Initialize derivatives of phase velocities at all connections including DFM wells
  one_way_phase_vels_ders.resize(mesh_->n_conns / 2 * vel_der_size);
  two_way_phase_vels_ders.resize(mesh_->n_conns * vel_der_size);
  phase_vels_ders.resize(mesh_->n_conns * vel_der_size);
  phases_vels_ders.resize(mesh_->n_conns * vel_der_size * NP);   // velocities derivatives are stored phase-wise

  if constexpr (THERMAL)
  {
      min_axis_temp = thermal_var_etor->get_axis_min(T_VAR);
      max_axis_temp = thermal_var_etor->get_axis_max(T_VAR);
  }

  return 0;
}

template <uint8_t NC, uint8_t NP, bool THERMAL>
void engine_super_cpu<NC, NP, THERMAL>::enable_flux_output()
{
  enabled_flux_output = true;

  if (darcy_fluxes.empty())
  {
    // mass fluxes
    darcy_fluxes.resize(NC * NP * mesh->n_conns);
    diffusion_fluxes.resize(NP * NC * mesh->n_conns);

    // energy fluxes
    if (THERMAL)
    {
      heat_darcy_advection_fluxes.resize(NP * mesh->n_conns);
      heat_diffusion_advection_fluxes.resize(NP * NC * mesh->n_conns);
      fourier_fluxes.resize((NP + 1) * mesh->n_conns);
    }
  }
}

template <uint8_t NC, uint8_t NP, bool THERMAL>
int engine_super_cpu<NC, NP, THERMAL>::assemble_jacobian_array(value_t dt, std::vector<value_t>& X, csr_matrix_base* jacobian, std::vector<value_t>& RHS)
{
    const bool use_ihu = flux_scheme == "ihu";
    if (flux_scheme != "ppu" && !use_ihu)
        throw std::invalid_argument("flux_scheme must be 'ppu' or 'ihu'");
    if (use_ihu && (NP != 2 || mesh->has_dfm_well || opt_history_matching))
        throw std::invalid_argument("IHU supports two-phase flow without DFM wells or adjoints");
    if (use_ihu && params->transport_scheme != sim_params::SPU)
        throw std::invalid_argument("IHU is not available with WENO2 transport");
    if (use_ihu && (!std::isfinite(ihu_smoothing) || ihu_smoothing < 0
        || !std::isfinite(ihu_reference_density) || ihu_reference_density <= 0))
        throw std::invalid_argument("IHU requires finite nonnegative smoothing and positive reference density");
    if (opt_history_matching && params->gravity_face_density != sim_params::GRAV_DENSITY_MEAN)
        throw std::invalid_argument("The adjoint assembly supports the mean face density only");

    // sim_params::gravity_face_density and flux_scheme select the instantiation; a single phase is present wherever
    // it flows, and IHU is compiled for two phases only
    const bool saturation = params->gravity_face_density == sim_params::GRAV_DENSITY_SATURATION;
    if constexpr (NP == 2)
        if (use_ihu)
            return saturation ? assemble_jacobian_array<sim_params::GRAV_DENSITY_SATURATION, true>(dt, X, jacobian, RHS)
                              : assemble_jacobian_array<sim_params::GRAV_DENSITY_MEAN, true>(dt, X, jacobian, RHS);
    if constexpr (NP > 1)
        if (saturation)
            return assemble_jacobian_array<sim_params::GRAV_DENSITY_SATURATION, false>(dt, X, jacobian, RHS);
    return assemble_jacobian_array<sim_params::GRAV_DENSITY_MEAN, false>(dt, X, jacobian, RHS);
}

template <uint8_t NC, uint8_t NP, bool THERMAL>
template <uint8_t GRAV_DENS, bool IHU>
int engine_super_cpu<NC, NP, THERMAL>::assemble_jacobian_array(value_t dt, std::vector<value_t>& X, csr_matrix_base* jacobian, std::vector<value_t>& RHS)
{
    index_t n_blocks = mesh->n_blocks;
    index_t n_res_blocks = mesh->n_res_blocks;
    index_t n_conns = mesh->n_conns;
    const std::vector<value_t>& tran = mesh->tran;
    const std::vector<value_t>& tranD = mesh->tranD;
    const std::vector<value_t>& hcap = mesh->heat_capacity;
    const std::vector<value_t>& kin_fac = mesh->kin_factor; // default value of 1
    const std::vector<value_t>& grav_coef = mesh->grav_coef;
    const std::vector<value_t>& velocity_appr = mesh->velocity_appr;
    const std::vector<index_t>& velocity_offset = mesh->velocity_offset;
    const std::vector<index_t>& op_num = mesh->op_num;
    const std::vector<value_t>& cell_spe = mesh->cell_spe;
    const bool use_weno = params->transport_scheme == sim_params::WENO2;

    if (use_weno)
        weno_prepare_fields<NP, NE, N_VARS, N_OPS, FLUX_OP, LAMBDA_OP, GRAV_OP, THERMAL>(
            n_res_blocks, op_vals_arr, op_ders_arr, weno_field_values, weno_field_derivatives);

    value_t* Jac = jacobian->get_values();
    index_t* diag_ind = jacobian->get_diag_ind();
    index_t* rows = jacobian->get_rows_ptr();
    index_t* row_thread_starts = jacobian->get_row_thread_starts();

    if (params->phase_existence_ramp > 0 && opt_history_matching)
        throw std::invalid_argument("sim_params.phase_existence_ramp is not supported with adjoints");

    // for reconstruction of phase velocities
    if (!mesh->velocity_appr.empty() && darcy_velocities.empty())
        darcy_velocities.resize(n_res_blocks * NP * ND);

    if (!mesh->velocity_appr.empty() && !dispersivity.empty())
    {
      if (dispersion_fluxes.empty())
        dispersion_fluxes.resize(NP * NC * n_conns);

      if (THERMAL && heat_dispersion_advection_fluxes.empty())
        heat_dispersion_advection_fluxes.resize(NP * NC * n_conns);
    }

    std::fill(darcy_velocities.begin(), darcy_velocities.end(), 0.0);

    // if velocity reconstruction enabled, also provide molar weights
    if (!mesh->velocity_appr.empty())
    {
      if (molar_weights.empty())
      {
        printf("Velocity reconstruction is enabled. Provide molar weights!");
        exit(-1);
      }
    }

    // fill fourier_fluxes with zeros
    std::fill(fourier_fluxes.begin(), fourier_fluxes.end(), 0.0);

    if (mesh->has_dfm_well)
    {
        update_two_way_phase_vels_and_ders();
    }

    CFL_max = 0;

    // The diffusion/conduction block [3] is an exact zero when no reservoir block has a non-zero gradient (chi)
    // operator or chi derivative: chi or its derivative multiplies every term. Track the mass rows (c < NC) and
    // the energy row (c == NC) separately, so conduction without molecular diffusion still skips the mass rows.
    if (!grad_mass_seen || (THERMAL && !grad_energy_seen))
    {
        const value_t* ov = op_vals_arr.data();
        const value_t* od = op_ders_arr.data();
        const bool scan_mass = !grad_mass_seen, scan_energy = THERMAL && !grad_energy_seen;
        bool mass_act = false, energy_act = false;
#ifdef _OPENMP
#pragma omp parallel for reduction(||: mass_act, energy_act) schedule(static)
#endif
        for (index_t i = 0; i < n_res_blocks; i++)
        {
            for (uint8_t p = 0; p < NP; p++)
            {
                for (uint8_t c = 0; c < NE; c++)
                {
                    if (c < NC ? !scan_mass : !scan_energy)
                        continue;
                    const index_t op = i * N_OPS + GRAD_OP + p * NE + c;
                    bool nz = ov[op] != 0.0;
                    for (uint8_t v = 0; v < N_VARS; v++)
                        nz |= od[op * N_VARS + v] != 0.0;
                    if (c < NC)
                        mass_act |= nz;
                    else
                        energy_act |= nz;
                }
            }
        }
        grad_mass_seen |= mass_act;
        grad_energy_seen |= energy_act;
    }
    const bool grad_mass_active = grad_mass_seen, grad_energy_active = grad_energy_seen;

    // IHU fluxes once per face, positive from the smaller block index; the connection loop takes them with the sign of
    // its direction
    if constexpr (IHU)
    {
        if (!ihu_faces_ready) // static mesh
        {
            ihu_faces(mesh->block_m, mesh->block_p, op_num, n_res_blocks, ihu_conn_face, ihu_face_conn);
            ihu_faces_ready = true;
        }
        const index_t n_faces = static_cast<index_t>(ihu_face_conn.size());
        ihu_face_results.resize(n_faces);
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (index_t f = 0; f < n_faces; ++f)
        {
            const index_t c = ihu_face_conn[f], a = mesh->block_m[c], b = mesh->block_p[c];
            ihu_face_t& r = ihu_face_results[f];
            ihu_face_flux<engine_super_cpu<NC, NP, THERMAL>, GRAV_DENS>(
                &op_vals_arr[a * N_OPS], &op_vals_arr[b * N_OPS], &op_ders_arr[a * N_OPS * N_VARS],
                &op_ders_arr[b * N_OPS * N_VARS], X[a * N_VARS + P_VAR], X[b * N_VARS + P_VAR], tran[c], grav_coef[c],
                cell_spe[a], cell_spe[b], ihu_smoothing, ihu_reference_density, params->enable_permporo, r.flux,
                r.der_i, r.der_j, r.volume_flux);
        }
    }

#ifdef _OPENMP
    //#pragma omp parallel reduction (max: CFL_max)
#pragma omp parallel
    {
        int id = omp_get_thread_num();
        index_t start = row_thread_starts[id];
        index_t end = row_thread_starts[id + 1];

        numa_set(Jac, 0, rows[start] * N_VARS_SQ, rows[end] * N_VARS_SQ);
#else
    index_t start = 0;
    index_t end = n_blocks;
    memset(Jac, 0, rows[end] * N_VARS_SQ * sizeof(value_t));
#endif //_OPENMP

    index_t j, diag_idx, jac_idx;
    value_t p_diff, gamma_p_diff, t_diff, gamma_t_i, gamma_t_j, gamma_t, mult_i, mult_j;
    value_t CFL_in[NC], CFL_out[NC];
    value_t CFL_max_local = 0;
    index_t cell_conn_idx = 0, cell_conn_num = 0;
    std::array<value_t, NP> phase_fluxes;
    uint64_t weno_geometry_fallback_local = 0;
    uint64_t weno_bound_fallback_local = 0;

    // fluxes for output
    value_t *cur_darcy_fluxes = 0, *cur_diffusion_fluxes = 0, *cur_dispersion_fluxes = 0;
    value_t *cur_heat_darcy_advection_fluxes = 0, *cur_heat_diffusion_advection_fluxes = 0,
            *cur_heat_dispersion_advection_fluxes = 0, *cur_fourier_fluxes = 0;

    int connected_with_well;

    for (index_t i = start; i < end; ++i)
    { // loop over grid blocks

      // initialize the CFL_in and CFL_out
        for (uint8_t c = 0; c < NC; c++)
        {
            CFL_out[c] = 0;
            CFL_in[c] = 0;
            connected_with_well = 0;
        }

        // index of diagonal block entry for block i in CSR values array
        diag_idx = N_VARS_SQ * diag_ind[i];

        // [1] fill diagonal part for both mass (and energy equations if needed, only fluid energy is involved here)
        for (uint8_t c = 0; c < NE; c++)
        {
            RHS[i * N_VARS + c] = PV[i] * (op_vals_arr[i * N_OPS + ACC_OP + c] - op_vals_arr_n[i * N_OPS + ACC_OP + c]); // acc operators only

            // Add reaction term to diagonal of reservoir cells (here the volume is pore volume or block volume):
            if (i < n_res_blocks)
                RHS[i * N_VARS + c] += (PV[i] + RV[i]) * dt * op_vals_arr[i * N_OPS + KIN_OP + c] * kin_fac[i]; // kinetics

            // Add potential energy accumulation
            if (THERMAL && c == (NE - 1))
            {
                value_t sat_dens_sum = 0.;
                for (uint8_t p = 0; p < NP; p++)
                {
                    sat_dens_sum += op_vals_arr[i * N_OPS + SAT_OP + p] * op_vals_arr[i * N_OPS + GRAV_OP + p]
                                    - op_vals_arr_n[i * N_OPS + SAT_OP + p] * op_vals_arr_n[i * N_OPS + GRAV_OP + p];
                }
                RHS[i * N_VARS + c] += PV[i] * cell_spe[i] * sat_dens_sum;
            }

            for (uint8_t v = 0; v < N_VARS; v++)
            {
                Jac[diag_idx + c * N_VARS + v] = PV[i] * op_ders_arr[(i * N_OPS + ACC_OP + c) * N_VARS + v]; // der of accumulation term

                // Include derivatives for reaction term if part of reservoir cells:
                if (i < n_res_blocks)
                {
                    Jac[diag_idx + c * N_VARS + v] += (PV[i] + RV[i]) * dt * op_ders_arr[(i * N_OPS + KIN_OP + c) * N_VARS + v] * kin_fac[i]; // derivative kinetics
                }

                // Include derivatives for potential energy term
                if (THERMAL && c == (NE - 1))
                {
                    value_t sat_dens_sum_der = 0.;
                    for (uint8_t p = 0; p < NP; p++)
                    {
                        sat_dens_sum_der += op_ders_arr[(i * N_OPS + SAT_OP + p) * N_VARS + v] * op_vals_arr[i * N_OPS + GRAV_OP + p]
                                            + op_vals_arr[i * N_OPS + SAT_OP + p] * op_ders_arr[(i * N_OPS + GRAV_OP + p) * N_VARS + v];
                    }
                    Jac[diag_idx + c * N_VARS + v] += PV[i] * cell_spe[i] * sat_dens_sum_der; // der of potential energy accumulation term
                }
            }
        }

        // for velocity reconstruction
        if (!velocity_offset.empty() && i < n_res_blocks)
            cell_conn_num = velocity_offset[i + 1] - velocity_offset[i];

        cell_conn_idx = 0;
        for (index_t conn_idx = mesh->physical_row_offset[i];
             conn_idx < mesh->physical_row_offset[i + 1]; ++conn_idx)
        { // loop over physical connections; WENO-only columns are not fluxes

            j = mesh->block_p[conn_idx];
            jac_idx = N_VARS_SQ * mesh->connection_jacobian_slot[conn_idx];

            bool DFM_conn = mesh->is_dfm_conn[conn_idx];

            // fluxes for current connection
            if (enabled_flux_output)
            {
                cur_darcy_fluxes = &darcy_fluxes[NP * NC * conn_idx];
                cur_diffusion_fluxes = &diffusion_fluxes[NP * NC * conn_idx];
                if constexpr (THERMAL)
                {
                    cur_heat_darcy_advection_fluxes = &heat_darcy_advection_fluxes[NP * conn_idx];
                    cur_heat_diffusion_advection_fluxes = &heat_diffusion_advection_fluxes[NP * NC * conn_idx];
                    cur_fourier_fluxes = &fourier_fluxes[(NP + 1) * conn_idx];
                }
            }

            // per-phase transmissibility multiplier: harmonic interface average of MULT_OP + p
            value_t trans_mult[NP];
            value_t trans_mult_der_i[NP * N_VARS];
            value_t trans_mult_der_j[NP * N_VARS];
            if (params->enable_permporo && i < n_res_blocks && j < n_res_blocks)
            {
                for (uint8_t p = 0; p < NP; p++)
                {
                    mult_i = op_vals_arr[i * N_OPS + MULT_OP + p];
                    mult_j = op_vals_arr[j * N_OPS + MULT_OP + p];
                    // a phase blocked on both sides carries no flux; 0/0 would give NaN
                    if (mult_i + mult_j == 0)
                    {
                        trans_mult[p] = 0;
                        for (uint8_t v = 0; v < N_VARS; v++)
                            trans_mult_der_i[p * N_VARS + v] = trans_mult_der_j[p * N_VARS + v] = 0;
                        continue;
                    }
                    trans_mult[p] = 2 * mult_i * mult_j / (mult_i + mult_j);
                    const value_t mult_sum_sq = (mult_i + mult_j) * (mult_i + mult_j);
                    for (uint8_t v = 0; v < N_VARS; v++)
                    {
                        trans_mult_der_i[p * N_VARS + v] = 2 * mult_j * mult_j / mult_sum_sq * op_ders_arr[(i * N_OPS + MULT_OP + p) * N_VARS + v];
                        trans_mult_der_j[p * N_VARS + v] = 2 * mult_i * mult_i / mult_sum_sq * op_ders_arr[(j * N_OPS + MULT_OP + p) * N_VARS + v];
                    }
                }
            }
            else
            {
                for (uint8_t p = 0; p < NP; p++)
                {
                    trans_mult[p] = 1;
                    for (uint8_t v = 0; v < N_VARS; v++)
                        trans_mult_der_i[p * N_VARS + v] = trans_mult_der_j[p * N_VARS + v] = 0;
                }
            }

            p_diff = X[j * N_VARS + P_VAR] - X[i * N_VARS + P_VAR];

            if (j >= n_res_blocks)
                connected_with_well = 1;

            // [2] fill offdiagonal part + contribute to diagonal, only fluid part is considered in energy equation
            // IHU inside a property region (ihu_faces); a connection between regions keeps the PPU flux, which holds
            // the entry pressure condition of their different capillary pressure curves: the separate gravity and
            // capillary donors of IHU let buoyancy drive the non-wetting phase into a cell it cannot enter.
            bool ppu_connection = true;
            if constexpr (IHU)
            {
                if (ihu_conn_face[conn_idx] >= 0)
                {
                    ppu_connection = false;
                    const ihu_face_t& face = ihu_face_results[ihu_conn_face[conn_idx]];
                    const bool first = i < j;
                    const value_t sign = first ? 1.0 : -1.0;
                    const auto& flux = face.flux;
                    for (uint8_t p = 0; p < 2; ++p)
                    {
                        phase_fluxes[p] = sign * face.volume_flux[p];
                        for (uint8_t c = 0; c < NC; ++c)
                        {
                            const value_t component_flux = sign * flux[p][c];
                            if (enabled_flux_output)
                                cur_darcy_fluxes[p * NC + c] = component_flux;
                            CFL_out[c] += dt * std::max(component_flux, value_t(0));
                            CFL_in[c] -= dt * std::min(component_flux, value_t(0));
                        }
                        if constexpr (THERMAL)
                            if (enabled_flux_output)
                                cur_heat_darcy_advection_fluxes[p] = sign * flux[p][NE - 1];
                    }
                    for (uint8_t c = 0; c < NE; ++c)
                    {
                        const value_t flux_sum = sign * (flux[0][c] + flux[1][c]);
                        RHS[i * N_VARS + c] += dt * flux_sum;
                        for (uint8_t v = 0; v < N_VARS; ++v)
                        {
                            const value_t deri = sign * (first ? face.der_i[c][v] : face.der_j[c][v]);
                            const value_t derj = sign * (first ? face.der_j[c][v] : face.der_i[c][v]);
                            Jac[diag_idx + c * N_VARS + v] += dt * deri;
                            Jac[jac_idx + c * N_VARS + v] += dt * derj;
                        }
                    }
                }
            }
            if (ppu_connection)
            {
            for (uint8_t p = 0; p < NP; p++)
            { // loop over number of phases for convective operator

                value_t phase_p_diff;
                value_t grav_pc_der_i[N_VARS];
                value_t grav_pc_der_j[N_VARS];
                if (!DFM_conn)
                {
                    // calculate gravity term for phase p with the face density (c_i * rho_i + c_j * rho_j) / 2 of
                    // sim_params::gravity_face_density (gravity_face_weights in ihu_flux.hpp)
                    value_t c_i, c_j, e_i, e_j;
                    gravity_face_weights<GRAV_DENS>(op_vals_arr[i * N_OPS + SAT_OP + p], op_vals_arr[j * N_OPS + SAT_OP + p],
                                                    op_vals_arr[i * N_OPS + GRAV_OP + p], op_vals_arr[j * N_OPS + GRAV_OP + p],
                                                    c_i, c_j, e_i, e_j);
                    value_t avg_density = (c_i * op_vals_arr[i * N_OPS + GRAV_OP + p] + c_j * op_vals_arr[j * N_OPS + GRAV_OP + p]) / 2;

                    // p = 1 means oil phase, it's reference phase. pw=po-pcow, pg=po-(-pcog).
                    phase_p_diff = p_diff + avg_density * grav_coef[conn_idx] - op_vals_arr[j * N_OPS + PC_OP + p] + op_vals_arr[i * N_OPS + PC_OP + p];

                    // calculate partial derivatives for gravity and capillary terms
                    for (uint8_t v = 0; v < N_VARS; v++)
                    {
                        grav_pc_der_i[v] = (op_ders_arr[(i * N_OPS + GRAV_OP + p) * N_VARS + v]) * grav_coef[conn_idx] * c_i / 2 + op_ders_arr[(i * N_OPS + PC_OP + p) * N_VARS + v];
                        grav_pc_der_j[v] = (op_ders_arr[(j * N_OPS + GRAV_OP + p) * N_VARS + v]) * grav_coef[conn_idx] * c_j / 2 - op_ders_arr[(j * N_OPS + PC_OP + p) * N_VARS + v];
                        if constexpr (GRAV_DENS == sim_params::GRAV_DENSITY_SATURATION)
                        {
                            grav_pc_der_i[v] += e_i * op_ders_arr[(i * N_OPS + SAT_OP + p) * N_VARS + v] * grav_coef[conn_idx];
                            grav_pc_der_j[v] += e_j * op_ders_arr[(j * N_OPS + SAT_OP + p) * N_VARS + v] * grav_coef[conn_idx];
                        }
                    }
                }
                else if (DFM_conn)
                {
                    phase_p_diff = phases_vels[p * n_conns + conn_idx];   // value of phase_p_diff is not important, only its sign is used for DFM connections
                }

                phase_fluxes[p] = 0.0;

                // WENO2 changes only the upstream transport coefficients.  The
                // existing two-point phase potential remains the sign selector
                // and multiplier.  Wells, DFM links, and unsupported target
                // sides continue through the bit-for-bit SPU branch below.
                if (use_weno && !DFM_conn && i < n_res_blocks && j < n_res_blocks)
                {
                    const bool target_is_m = phase_p_diff < 0.0;
                    const index_t target_cell = target_is_m ? i : j;
                    const bool face_is_eligible = target_is_m ?
                        mesh->weno_face_status_m[conn_idx] : mesh->weno_face_status_p[conn_idx];
                    if (face_is_eligible)
                    {
                        const index_t coefficient_begin = target_is_m ?
                            mesh->weno_connection_candidate_coefficient_offset_m[conn_idx] :
                            mesh->weno_connection_candidate_coefficient_offset_p[conn_idx];
                        const std::vector<value_t>& candidate_coefficients = target_is_m ?
                            mesh->weno_connection_candidate_coefficient_m :
                            mesh->weno_connection_candidate_coefficient_p;
                        const value_t *candidate_face_coefficient =
                            &candidate_coefficients[coefficient_begin];
                        const index_t dependency_begin = mesh->weno_cell_dependency_offset[target_cell];
                        const index_t slot_begin = target_is_m ?
                            mesh->weno_connection_dependency_offset_m[conn_idx] :
                            mesh->weno_connection_dependency_offset_p[conn_idx];
                        const std::vector<index_t>& dependency_slots = target_is_m ?
                            mesh->weno_connection_dependency_slot_m :
                            mesh->weno_connection_dependency_slot_p;

                        auto field_storage_index = [p](index_t cell, uint8_t field)
                        {
                            return (static_cast<size_t>(cell) * NP + p) *
                                   WENO_FIELDS_PER_PHASE + field;
                        };
                        auto scatter_reconstruction = [&](const WenoReconstruction& reconstruction,
                                                          uint8_t field, uint8_t equation,
                                                          value_t multiplier)
                        {
                            for (index_t dependency = 0;
                                 dependency < reconstruction.n_dependencies; ++dependency)
                            {
                                const index_t source_cell =
                                    mesh->weno_cell_dependency_cell[dependency_begin + dependency];
                                const index_t jacobian_slot = dependency_slots[slot_begin + dependency];
                                const size_t field_index = field_storage_index(source_cell, field);
                                const value_t scalar_sensitivity = reconstruction.derivative[dependency];
                                for (uint8_t v = 0; v < N_VARS; ++v)
                                    Jac[N_VARS_SQ * jacobian_slot + equation * N_VARS + v] -=
                                        multiplier * scalar_sensitivity *
                                        weno_field_derivatives[field_index * N_VARS + v];
                            }
                        };

                        WenoReconstruction reconstruction;
                        // Reconstructed phase mobility feeds only CFL/velocity output,
                        // so its analytic sensitivities are not scattered.
                        reconstruct_weno_scalar(target_cell, p, WENO_LAMBDA_FIELD,
                                                candidate_face_coefficient, true, false,
                                                reconstruction);
                        if (reconstruction.bound_fallback)
                            ++weno_bound_fallback_local;
                        phase_fluxes[p] = -trans_mult[p] * tran[conn_idx] *
                                          phase_p_diff * reconstruction.value;

                        const value_t advective_multiplier =
                            dt * tran[conn_idx] * trans_mult[p] * phase_p_diff;
                        for (uint8_t c = 0; c < NE; ++c)
                        {
                            const uint8_t field = WENO_FLUX_FIELD + c;
                            reconstruct_weno_scalar(target_cell, p, field,
                                                    candidate_face_coefficient, c < NC,
                                                    true, reconstruction);
                            if (reconstruction.bound_fallback)
                                ++weno_bound_fallback_local;

                            const value_t flux = advective_multiplier * reconstruction.value;
                            RHS[i * N_VARS + c] -= flux;
                            scatter_reconstruction(reconstruction, field, c, advective_multiplier);

                            if (c < NC)
                            {
                                if (target_is_m)
                                    CFL_out[c] -= flux;
                                else
                                    CFL_in[c] += flux;
                                if (enabled_flux_output)
                                    cur_darcy_fluxes[p * NC + c] =
                                        -tran[conn_idx] * trans_mult[p] * phase_p_diff *
                                        reconstruction.value;
                            }
                            else if (enabled_flux_output)
                                cur_heat_darcy_advection_fluxes[p] =
                                    -tran[conn_idx] * trans_mult[p] * phase_p_diff *
                                    reconstruction.value;

                            for (uint8_t v = 0; v < N_VARS; ++v)
                            {
                                const value_t phase_p_diff_der_i = grav_pc_der_i[v] -
                                    (v == P_VAR ? 1.0 : 0.0);
                                const value_t phase_p_diff_der_j = grav_pc_der_j[v] +
                                    (v == P_VAR ? 1.0 : 0.0);
                                const value_t multiplier_der_i = dt * tran[conn_idx] *
                                    (trans_mult_der_i[p * N_VARS + v] * phase_p_diff +
                                     trans_mult[p] * phase_p_diff_der_i);
                                const value_t multiplier_der_j = dt * tran[conn_idx] *
                                    (trans_mult_der_j[p * N_VARS + v] * phase_p_diff +
                                     trans_mult[p] * phase_p_diff_der_j);
                                Jac[diag_idx + c * N_VARS + v] -=
                                    multiplier_der_i * reconstruction.value;
                                Jac[jac_idx + c * N_VARS + v] -=
                                    multiplier_der_j * reconstruction.value;
                            }

                            if constexpr (THERMAL)
                            {
                                if (c == NE - 1)
                                {
                                    reconstruct_weno_scalar(target_cell, p, WENO_POTENTIAL_FIELD,
                                                            candidate_face_coefficient, true,
                                                            true, reconstruction);
                                    if (reconstruction.bound_fallback)
                                        ++weno_bound_fallback_local;
                                    const value_t potential_multiplier =
                                        dt * tran[conn_idx] * phase_p_diff * cell_spe[target_cell];
                                    RHS[i * N_VARS + c] -=
                                        potential_multiplier * reconstruction.value;
                                    scatter_reconstruction(reconstruction, WENO_POTENTIAL_FIELD, c,
                                                           potential_multiplier);
                                    for (uint8_t v = 0; v < N_VARS; ++v)
                                    {
                                        const value_t phase_p_diff_der_i = grav_pc_der_i[v] -
                                            (v == P_VAR ? 1.0 : 0.0);
                                        const value_t phase_p_diff_der_j = grav_pc_der_j[v] +
                                            (v == P_VAR ? 1.0 : 0.0);
                                        Jac[diag_idx + c * N_VARS + v] -=
                                            dt * tran[conn_idx] * cell_spe[target_cell] *
                                            phase_p_diff_der_i * reconstruction.value;
                                        Jac[jac_idx + c * N_VARS + v] -=
                                            dt * tran[conn_idx] * cell_spe[target_cell] *
                                            phase_p_diff_der_j * reconstruction.value;
                                    }
                                }
                            }
                        }
                        continue;
                    }
                    ++weno_geometry_fallback_local;
                }

                if (phase_p_diff < 0)
                {
                    // mass and energy outflow
                    // calculate phase volumetric rate and partial derivatives for phase volumetric rate
                    value_t phase_volumetric_rate;
                    value_t phase_vol_rate_der_i[N_VARS];
                    value_t phase_vol_rate_der_j[N_VARS];
                    if (!DFM_conn)
                    {
                        // calculate phase volumetric rate at reservoir connection using Darcy's law
                        phase_volumetric_rate = tran[conn_idx] * op_vals_arr[i * N_OPS + LAMBDA_OP + p] * phase_p_diff;

                        // calculate partial derivatives of phase volumetric rate at reservoir connection
                        for (uint8_t v = 0; v < N_VARS; v++)
                        {
                            phase_vol_rate_der_i[v] = tran[conn_idx] * (op_ders_arr[(i * N_OPS + LAMBDA_OP + p) * N_VARS + v] * phase_p_diff + op_vals_arr[i * N_OPS + LAMBDA_OP + p] * grav_pc_der_i[v]);
                            phase_vol_rate_der_j[v] = tran[conn_idx] * op_vals_arr[i * N_OPS + LAMBDA_OP + p] * grav_pc_der_j[v];
                        }
                    }
                    else if (DFM_conn)
                    {
                        // calculate phase volumetric rate at DFM well connection
                        value_t phase_velocity = phases_vels[p * n_conns + conn_idx];

                        phase_volumetric_rate = tran[conn_idx] * op_vals_arr[i * N_OPS + SAT_OP + p] * phase_velocity;

                        // get partial derivatives of phase volumetric rate at DFM well connection
                        for (uint8_t v = 0; v < N_VARS; v++)
                        {
                            value_t phase_velocity_der_i;
                            value_t phase_velocity_der_j;

                            index_t a = (i < j) ? 0 : N_VARS;
                            index_t b = (i < j) ? N_VARS : 0;
                            phase_velocity_der_i = phases_vels_ders[p * n_conns * vel_der_size + conn_idx * vel_der_size + a + v];
                            phase_velocity_der_j = phases_vels_ders[p * n_conns * vel_der_size + conn_idx * vel_der_size + b + v];

                            phase_vol_rate_der_i[v] = tran[conn_idx] * (op_ders_arr[(i * N_OPS + SAT_OP + p) * N_VARS + v] * phase_velocity + op_vals_arr[i * N_OPS + SAT_OP + p] * phase_velocity_der_i);
                            phase_vol_rate_der_j[v] = tran[conn_idx] * op_vals_arr[i * N_OPS + SAT_OP + p] * phase_velocity_der_j;
                        }
                    }
                    // mass and energy outflow with effect of gravity and capillarity
                    for (uint8_t c = 0; c < NE; c++)
                    {
                        value_t c_flux_coef = trans_mult[p] * op_vals_arr[i * N_OPS + FLUX_OP + p * NE + c] * dt;

                        if (c < NC)
                        {
                            CFL_out[c] -= phase_volumetric_rate * c_flux_coef; // subtract negative value of flux
                            if (!molar_weights.empty())
                                phase_fluxes[p] += op_vals_arr[i * N_OPS + FLUX_OP + p * NE + c] * op_vals_arr[i * N_OPS + LAMBDA_OP + p] * molar_weights[NC * op_num[i] + c];
                            if (enabled_flux_output) cur_darcy_fluxes[p * NC + c] = -phase_volumetric_rate * c_flux_coef / dt;
                        }
                        else
                            if (enabled_flux_output) cur_heat_darcy_advection_fluxes[p] = -phase_volumetric_rate * c_flux_coef / dt;

                        RHS[i * N_VARS + c] -= phase_volumetric_rate * c_flux_coef;

                        // Add potential energy flux
                        if (THERMAL && c == (NE - 1))
                        {
                            RHS[i * N_VARS + c] -= dt * phase_volumetric_rate * op_vals_arr[i * N_OPS + GRAV_OP + p] * cell_spe[i];
                        }

                        for (uint8_t v = 0; v < N_VARS; v++)
                        {
                            Jac[diag_idx + c * N_VARS + v] -= (phase_volumetric_rate * trans_mult[p] * op_ders_arr[(i * N_OPS + FLUX_OP + p * NE + c) * N_VARS + v] * dt +
                                phase_volumetric_rate * trans_mult_der_i[p * N_VARS + v] * op_vals_arr[i * N_OPS + FLUX_OP + p * NE + c] * dt);
                            // the harmonic trans_mult depends on the downstream cell j as well
                            Jac[jac_idx + c * N_VARS + v] -= phase_volumetric_rate * trans_mult_der_j[p * N_VARS + v] * op_vals_arr[i * N_OPS + FLUX_OP + p * NE + c] * dt;
                            Jac[diag_idx + c * N_VARS + v] -= phase_vol_rate_der_i[v] * trans_mult[p] * op_vals_arr[i * N_OPS + FLUX_OP + p * NE + c] * dt;
                            Jac[jac_idx + c * N_VARS + v] -= phase_vol_rate_der_j[v] * trans_mult[p] * op_vals_arr[i * N_OPS + FLUX_OP + p * NE + c] * dt;

                            if (!DFM_conn)   // Add derivatives with respect to pressure
                            {
                                if (v == 0)
                                {
                                    Jac[jac_idx + c * N_VARS + v] -= c_flux_coef * tran[conn_idx] * op_vals_arr[i * N_OPS + LAMBDA_OP + p];
                                    Jac[diag_idx + c * N_VARS + v] += c_flux_coef * tran[conn_idx] * op_vals_arr[i * N_OPS + LAMBDA_OP + p];
                                }
                            }

                            // Add derivatives of potential energy
                            if (THERMAL && c == (NE - 1))
                            {
                                Jac[diag_idx + c * N_VARS + v] -= dt * (phase_vol_rate_der_i[v] * op_vals_arr[i * N_OPS + GRAV_OP + p] + phase_volumetric_rate * op_ders_arr[(i * N_OPS + GRAV_OP + p) * N_VARS + v]) * cell_spe[i];
                                Jac[jac_idx + c * N_VARS + v] -= dt * phase_vol_rate_der_j[v] * op_vals_arr[i * N_OPS + GRAV_OP + p] * cell_spe[i];

                                if (!DFM_conn)   // Add derivatives with respect to pressure
                                {
                                    if (v == 0)
                                    {
                                        Jac[diag_idx + c * N_VARS + v] += dt * tran[conn_idx] * op_vals_arr[i * N_OPS + LAMBDA_OP + p] * op_vals_arr[i * N_OPS + GRAV_OP + p] * cell_spe[i];
                                        Jac[jac_idx + c * N_VARS + v] -= dt * tran[conn_idx] * op_vals_arr[i * N_OPS + LAMBDA_OP + p] * op_vals_arr[i * N_OPS + GRAV_OP + p] * cell_spe[i];
                                    }
                                }
                            }
                        }
                    }
                    if (phase_fluxes[p] != 0.0)
                        phase_fluxes[p] *= -trans_mult[p] * tran[conn_idx] * phase_p_diff / op_vals_arr[i * N_OPS + GRAV_OP + p];
                }
                else
                {
                    // mass and energy inflow
                    // calculate phase volumetric rate and partial derivatives for phase volumetric rate
                    value_t phase_volumetric_rate;
                    value_t phase_vol_rate_der_i[N_VARS];
                    value_t phase_vol_rate_der_j[N_VARS];
                    if (!DFM_conn)
                    {
                        // calculate phase volumetric rate at reservoir connection using Darcy's law
                        phase_volumetric_rate = tran[conn_idx] * op_vals_arr[j * N_OPS + LAMBDA_OP + p] * phase_p_diff;

                        // calculate partial derivatives of phase volumetric rate at reservoir connection
                        for (uint8_t v = 0; v < N_VARS; v++)
                        {
                            phase_vol_rate_der_i[v] = tran[conn_idx] * op_vals_arr[j * N_OPS + LAMBDA_OP + p] * grav_pc_der_i[v];
                            phase_vol_rate_der_j[v] = tran[conn_idx] * (op_ders_arr[(j * N_OPS + LAMBDA_OP + p) * N_VARS + v] * phase_p_diff + op_vals_arr[j * N_OPS + LAMBDA_OP + p] * grav_pc_der_j[v]);
                        }
                    }
                    else if (DFM_conn)
                    {
                        // calculate phase volumetric rate at DFM well connection
                        value_t phase_velocity = phases_vels[p * n_conns + conn_idx];

                        phase_volumetric_rate = tran[conn_idx] * op_vals_arr[j * N_OPS + SAT_OP + p] * phase_velocity;

                        // get partial derivatives of phase volumetric rate at DFM well connection
                        for (uint8_t v = 0; v < N_VARS; v++)
                        {
                            value_t phase_velocity_der_i;
                            value_t phase_velocity_der_j;

                            index_t a = (i < j) ? 0 : N_VARS;
                            index_t b = (i < j) ? N_VARS : 0;
                            phase_velocity_der_i = phases_vels_ders[p * n_conns * vel_der_size + conn_idx * vel_der_size + a + v];
                            phase_velocity_der_j = phases_vels_ders[p * n_conns * vel_der_size + conn_idx * vel_der_size + b + v];

                            phase_vol_rate_der_i[v] = tran[conn_idx] * op_vals_arr[j * N_OPS + SAT_OP + p] * phase_velocity_der_i;
                            phase_vol_rate_der_j[v] = tran[conn_idx] * (op_ders_arr[(j * N_OPS + SAT_OP + p) * N_VARS + v] * phase_velocity + op_vals_arr[j * N_OPS + SAT_OP + p] * phase_velocity_der_j);
                        }
                    }
                    // mass and energy inflow with effect of gravity and capillarity
                    for (uint8_t c = 0; c < NE; c++)
                    {
                        value_t c_flux_coef = trans_mult[p] * op_vals_arr[j * N_OPS + FLUX_OP + p * NE + c] * dt;

                        if (c < NC)
                        {
                            CFL_in[c] += phase_volumetric_rate * c_flux_coef;
                            if (!molar_weights.empty())
                                phase_fluxes[p] += op_vals_arr[j * N_OPS + FLUX_OP + p * NE + c] * op_vals_arr[j * N_OPS + LAMBDA_OP + p] * molar_weights[NC * op_num[j] + c];
                            if (enabled_flux_output) cur_darcy_fluxes[p * NC + c] = -phase_volumetric_rate * c_flux_coef / dt;
                        }
                        else
                            if (enabled_flux_output) cur_heat_darcy_advection_fluxes[p] = -phase_volumetric_rate * c_flux_coef / dt;

                        RHS[i * N_VARS + c] -= phase_volumetric_rate * c_flux_coef;

						// Add potential energy flux
                        if (THERMAL && c == (NE - 1))
                        {
                            RHS[i * N_VARS + c] -= dt * phase_volumetric_rate * op_vals_arr[j * N_OPS + GRAV_OP + p] * cell_spe[j];
                        }

                        for (uint8_t v = 0; v < N_VARS; v++)
                        {
                            Jac[jac_idx + c * N_VARS + v] -= (phase_volumetric_rate * trans_mult[p] * op_ders_arr[(j * N_OPS + FLUX_OP + p * NE + c) * N_VARS + v] * dt +
                                phase_volumetric_rate * trans_mult_der_j[p * N_VARS + v] * op_vals_arr[j * N_OPS + FLUX_OP + p * NE + c] * dt);
                            // the harmonic trans_mult depends on the downstream cell i as well
                            Jac[diag_idx + c * N_VARS + v] -= phase_volumetric_rate * trans_mult_der_i[p * N_VARS + v] * op_vals_arr[j * N_OPS + FLUX_OP + p * NE + c] * dt;
                            Jac[diag_idx + c * N_VARS + v] -= phase_vol_rate_der_i[v] * trans_mult[p] * op_vals_arr[j * N_OPS + FLUX_OP + p * NE + c] * dt;
                            Jac[jac_idx + c * N_VARS + v] -= phase_vol_rate_der_j[v] * trans_mult[p] * op_vals_arr[j * N_OPS + FLUX_OP + p * NE + c] * dt;

                            if (!DFM_conn)   // Add derivatives with respect to pressure
                            {
                                if (v == 0)
                                {
                                    Jac[diag_idx + c * N_VARS + v] += c_flux_coef * tran[conn_idx] * op_vals_arr[j * N_OPS + LAMBDA_OP + p];
                                    Jac[jac_idx + c * N_VARS + v] -= c_flux_coef * tran[conn_idx] * op_vals_arr[j * N_OPS + LAMBDA_OP + p];
                                }
                            }

                            // Add derivatives of potential energy
                            if (THERMAL && c == (NE - 1))
                            {
                                Jac[diag_idx + c * N_VARS + v] -= dt * phase_vol_rate_der_i[v] * op_vals_arr[j * N_OPS + GRAV_OP + p] * cell_spe[j];
                                Jac[jac_idx + c * N_VARS + v] -= dt * (phase_vol_rate_der_j[v] * op_vals_arr[j * N_OPS + GRAV_OP + p] + phase_volumetric_rate * op_ders_arr[(j * N_OPS + GRAV_OP + p) * N_VARS + v]) * cell_spe[j];

                                if (!DFM_conn)   // Add derivatives with respect to pressure
                                {
                                    if (v == 0)
                                    {
                                        Jac[diag_idx + c * N_VARS + v] += dt * tran[conn_idx] * op_vals_arr[j * N_OPS + LAMBDA_OP + p] * op_vals_arr[j * N_OPS + GRAV_OP + p] * cell_spe[j];
                                        Jac[jac_idx + c * N_VARS + v] -= dt * tran[conn_idx] * op_vals_arr[j * N_OPS + LAMBDA_OP + p] * op_vals_arr[j * N_OPS + GRAV_OP + p] * cell_spe[j];
                                    }
                                }
                            }
                        }
                    }
                    if (phase_fluxes[p] != 0.0)
                        phase_fluxes[p] *= -trans_mult[p] * tran[conn_idx] * phase_p_diff / op_vals_arr[j * N_OPS + GRAV_OP + p];
                }
            } // end of loop over number of phases for convective operator with gravity and capillarity
            } // PPU reservoir or well connection

            // [3] Additional diffusion code here:   (phi_p * S_p) * (rho_p * D_cp * Delta_x_cp)  or (phi_p * S_p) * (kappa_p * Delta_T)
            // Only if block connection is between reservoir and reservoir cells!
            if (i < n_res_blocks && j < n_res_blocks)
            {
                // Add diffusion term to the residual:
                for (uint8_t c = 0; c < NE; c++)
                {
                    // no gradient operator anywhere in this row: every term below is an exact zero
                    if (c < NC ? !grad_mass_active : !grad_energy_active)
                    {
                        if (enabled_flux_output)
                        {
                            for (uint8_t p = 0; p < NP; p++)
                            {
                                if (c < NC)
                                {
                                    cur_diffusion_fluxes[p * NC + c] = 0.0;
                                    if (THERMAL && is_fickian_energy_transport_on)
                                        cur_heat_diffusion_advection_fluxes[p * NC + c] = 0.0;
                                }
                                else
                                    cur_fourier_fluxes[p] = 0.0;
                            }
                        }
                        continue;
                    }
                    for (uint8_t p = 0; p < NP; p++)
                    {
                        value_t grad_con = op_vals_arr[j * N_OPS + GRAD_OP + p * NE + c] - op_vals_arr[i * N_OPS + GRAD_OP + p * NE + c];

                        // nothing diffuses through a phase that is absent on either side of the connection; with
                        // phase_existence_ramp the term fades out with the weight gate (dgate = dgate/dP, P = ups_i ups_j)
                        const value_t ups_i = op_vals_arr[i * N_OPS + UPSAT_OP + p], ups_j = op_vals_arr[j * N_OPS + UPSAT_OP + p];
                        value_t dgate;
                        const value_t gate = phase_existence_weight(ups_i * ups_j, params->phase_existence_tolerance,
                                                                    params->phase_existence_ramp, dgate);
                        if (gate == 0)
                        {
                          // the output fluxes that are not zero-filled before the assembly still have to be reset
                          if (enabled_flux_output && c < NC)
                          {
                            cur_diffusion_fluxes[p * NC + c] = 0.0;
                            if (THERMAL && is_fickian_energy_transport_on)
                              cur_heat_diffusion_advection_fluxes[p * NC + c] = 0.0;
                          }
                          continue;
                        }

						value_t diff_mob_ups_m;
                        // gate multiplies every term below as an outer factor, so gate = 1 leaves the terms
                        // unchanged (bitwise, unless FMA contraction meets a subnormal term)
                        if (c < NC)
                            diff_mob_ups_m = gate * (dt * mesh->tranD[conn_idx] * (mesh->poro[i] * op_vals_arr[i * N_OPS + DENS_OP + p] * op_vals_arr[i * N_OPS + UPSAT_OP + p] +
                                                                           mesh->poro[j] * op_vals_arr[j * N_OPS + DENS_OP + p] * op_vals_arr[j * N_OPS + UPSAT_OP + p]) / 2);
                        else
                            // energy
                            diff_mob_ups_m = gate * (dt * mesh->tranD[conn_idx] * (mesh->poro[i] * op_vals_arr[i * N_OPS + UPSAT_OP + p] +
                                                                           mesh->poro[j] * op_vals_arr[j * N_OPS + UPSAT_OP + p]) / 2);

                        RHS[i * N_VARS + c] -= diff_mob_ups_m * grad_con; // diffusion term
                        if (enabled_flux_output)
                        {
                            if (c < NC)
                                cur_diffusion_fluxes[p * NC + c] = -diff_mob_ups_m * grad_con / dt;
                            else
                                cur_fourier_fluxes[p] = -diff_mob_ups_m * grad_con / dt;
                        }

                        // Add diffusion terms to Jacobian:
                        for (uint8_t v = 0; v < N_VARS; v++){
                            // wrt gradient
                            Jac[diag_idx + c * N_VARS + v] += diff_mob_ups_m * op_ders_arr[(i * N_OPS + GRAD_OP + p * NE + c) * N_VARS + v];
                            Jac[jac_idx + c * N_VARS + v] -= diff_mob_ups_m * op_ders_arr[(j * N_OPS + GRAD_OP + p * NE + c) * N_VARS + v];

                            if (c < NC) {
                                // wrt saturation
                                Jac[diag_idx + c * N_VARS + v] -= gate * (grad_con * dt * mesh->tranD[conn_idx] *
                                    mesh->poro[i] * op_vals_arr[i * N_OPS + DENS_OP + p] * op_ders_arr[(i * N_OPS + UPSAT_OP + p) * N_VARS + v] / 2);
                                Jac[jac_idx + c * N_VARS + v] -= gate * (grad_con * dt * mesh->tranD[conn_idx] *
                                    mesh->poro[j] * op_vals_arr[j * N_OPS + DENS_OP + p] * op_ders_arr[(j * N_OPS + UPSAT_OP + p) * N_VARS + v] / 2);

                                // wrt density
                                Jac[diag_idx + c * N_VARS + v] -= gate * (grad_con * dt * mesh->tranD[conn_idx] *
                                    mesh->poro[i] * op_ders_arr[(i * N_OPS + DENS_OP + p) * N_VARS + v] * op_vals_arr[i * N_OPS + UPSAT_OP + p] / 2);
                                Jac[jac_idx + c * N_VARS + v] -= gate * (grad_con * dt * mesh->tranD[conn_idx] *
                                    mesh->poro[j] * op_ders_arr[(j * N_OPS + DENS_OP + p) * N_VARS + v] * op_vals_arr[j * N_OPS + UPSAT_OP + p] / 2);
							}
                            else
                            // energy equation
                            {
                                // wrt saturation
                                Jac[diag_idx + c * N_VARS + v] -= gate * (grad_con * dt * mesh->tranD[conn_idx] *
                                        mesh->poro[i] * op_ders_arr[(i * N_OPS + UPSAT_OP + p) * N_VARS + v] / 2);
                                Jac[jac_idx + c * N_VARS + v] -= gate * (grad_con * dt * mesh->tranD[conn_idx] *
                                        mesh->poro[j] * op_ders_arr[(j * N_OPS + UPSAT_OP + p) * N_VARS + v] / 2);
							}

                            // wrt the weight: dP/dx = ups_j dups_i (cell i) and ups_i dups_j (cell j)
                            if (dgate != 0)
                            {
                                const value_t f = dgate * diff_mob_ups_m / gate * grad_con;
                                Jac[diag_idx + c * N_VARS + v] -= f * ups_j * op_ders_arr[(i * N_OPS + UPSAT_OP + p) * N_VARS + v];
                                Jac[jac_idx + c * N_VARS + v] -= f * ups_i * op_ders_arr[(j * N_OPS + UPSAT_OP + p) * N_VARS + v];
                            }
                        }
                        if (is_fickian_energy_transport_on)
                        {
                            // respective heat flux
                            if constexpr (THERMAL)
                            {
                                if (c < NC)
                                {
                                    value_t avg_enthalpy = (op_vals_arr[i * N_OPS + ENTH_OP + p] + op_vals_arr[j * N_OPS + ENTH_OP + p]) / 2.;
                                    RHS[i * N_VARS + NC] -= avg_enthalpy * diff_mob_ups_m * grad_con;
                                    if (enabled_flux_output) cur_heat_diffusion_advection_fluxes[p * NC + c] = -avg_enthalpy * diff_mob_ups_m * grad_con / dt;

                                    for (uint8_t v = 0; v < N_VARS; v++)
                                    {
                                        Jac[diag_idx + NC * N_VARS + v] += avg_enthalpy * diff_mob_ups_m * op_ders_arr[(i * N_OPS + GRAD_OP + p * NE + c) * N_VARS + v];
                                        Jac[jac_idx + NC * N_VARS + v] -= avg_enthalpy * diff_mob_ups_m * op_ders_arr[(j * N_OPS + GRAD_OP + p * NE + c) * N_VARS + v];

                                        // saturation
                                        Jac[diag_idx + NC * N_VARS + v] -= gate * (avg_enthalpy * grad_con * dt * mesh->tranD[conn_idx] * mesh->poro[i] *
                                            op_vals_arr[i * N_OPS + DENS_OP + p] * op_ders_arr[(i * N_OPS + UPSAT_OP + p) * N_VARS + v] / 2);
                                        Jac[jac_idx + NC * N_VARS + v] -= gate * (avg_enthalpy * grad_con * dt * mesh->tranD[conn_idx] * mesh->poro[j] *
                                            op_vals_arr[j * N_OPS + DENS_OP + p] * op_ders_arr[(j * N_OPS + UPSAT_OP + p) * N_VARS + v] / 2);

                                        // density
                                        Jac[diag_idx + NC * N_VARS + v] -= gate * (avg_enthalpy * grad_con * dt * mesh->tranD[conn_idx] * mesh->poro[i] *
                                            op_ders_arr[(i * N_OPS + DENS_OP + p) * N_VARS + v] * op_vals_arr[i * N_OPS + UPSAT_OP + p]/ 2);
                                        Jac[jac_idx + NC * N_VARS + v] -= gate * (avg_enthalpy * grad_con * dt * mesh->tranD[conn_idx] * mesh->poro[j] *
                                            op_ders_arr[(j * N_OPS + DENS_OP + p) * N_VARS + v] * op_vals_arr[j * N_OPS + UPSAT_OP + p]/ 2);

                                        // enthalpy
                                        Jac[diag_idx + NC * N_VARS + v] -= op_ders_arr[(i * N_OPS + ENTH_OP + p) * N_VARS + v] * diff_mob_ups_m * grad_con / 2;
                                        Jac[jac_idx + NC * N_VARS + v] -= op_ders_arr[(j * N_OPS + ENTH_OP + p) * N_VARS + v] * diff_mob_ups_m * grad_con / 2;

                                        // weight
                                        if (dgate != 0)
                                        {
                                            const value_t f = avg_enthalpy * dgate * diff_mob_ups_m / gate * grad_con;
                                            Jac[diag_idx + NC * N_VARS + v] -= f * ups_j * op_ders_arr[(i * N_OPS + UPSAT_OP + p) * N_VARS + v];
                                            Jac[jac_idx + NC * N_VARS + v] -= f * ups_i * op_ders_arr[(j * N_OPS + UPSAT_OP + p) * N_VARS + v];
                                        }
                                    }
                                }
                            }
                        }
                    }
                }

                // assemble velocities, dispersion is assembled in a separate loop as it requires multiple velocities
                if (!velocity_appr.empty())
                {
                    index_t vel_idx = ND * velocity_offset[i];
                    for (uint8_t p = 0; p < NP; p++)
                    {
                        for (uint8_t d = 0; d < ND; d++)
                            darcy_velocities[NP * ND * i + p * ND + d] += velocity_appr[vel_idx + d * cell_conn_num + cell_conn_idx] * phase_fluxes[p];
                    }
                }
            }

            // [4] add rock conduction (between reservoir cells and between DFM well segments and surrounding formations to accound for lateral heat exchange for DFM wells)
            if (THERMAL)
            {
                t_diff = op_vals_arr[j * N_OPS + TEMP_OP] - op_vals_arr[i * N_OPS + TEMP_OP];
                gamma_t_i = tranD[conn_idx] * dt * (1 - mesh->poro[i]) * mesh->rock_cond[i];
                gamma_t_j = tranD[conn_idx] * dt * (1 - mesh->poro[j]) * mesh->rock_cond[j];

                // rock heat transfers flows from cell i to j
                RHS[i * N_VARS + NC] -= t_diff * (gamma_t_i + gamma_t_j) / 2;
                if (enabled_flux_output) cur_fourier_fluxes[NP] = -t_diff * (gamma_t_i + gamma_t_j) / 2 / dt;
                for (uint8_t v = 0; v < N_VARS; v++)
                {
                    Jac[jac_idx + NC * N_VARS + v] -= op_ders_arr[(j * N_OPS + TEMP_OP) * N_VARS + v] * (gamma_t_i + gamma_t_j) / 2;
                    Jac[diag_idx + NC * N_VARS + v] += op_ders_arr[(i * N_OPS + TEMP_OP) * N_VARS + v] * (gamma_t_i + gamma_t_j) / 2;
                }
            }
            if (j < n_res_blocks)
                cell_conn_idx++;
        }

        // [5] finally add rock energy
        // + rock energy (no rock compressibility included in these computations)
        if (THERMAL)
        {
          RHS[i * N_VARS + NC] += RV[i] * (op_vals_arr[i * N_OPS + TEMP_OP] - op_vals_arr_n[i * N_OPS + TEMP_OP]) * hcap[i];

          for (uint8_t v = 0; v < N_VARS; v++)
          {
            Jac[diag_idx + NC * N_VARS + v] += RV[i] * op_ders_arr[(i * N_OPS + TEMP_OP) * N_VARS + v] * hcap[i];
          } // end of fill offdiagonal part + contribute to diagonal
        }

        // calc CFL for reservoir cells, not connected with wells
        if (i < n_res_blocks && !connected_with_well)
        {
            for (uint8_t c = 0; c < NC; c++)
            {
              double denominator = PV[i] * op_vals_arr[i * N_OPS + ACC_OP + c];
              if (denominator != 0.0)
              {
                CFL_max_local = std::max(CFL_max_local, CFL_in[c] / denominator);
                CFL_max_local = std::max(CFL_max_local, CFL_out[c] / denominator);
              }
            }
        }

    } // end of loop over grid blocks
#ifdef _OPENMP
#pragma omp critical
    {
        if (CFL_max < CFL_max_local)
            CFL_max = CFL_max_local;
        weno_geometry_fallback_count += weno_geometry_fallback_local;
        weno_bound_fallback_count += weno_bound_fallback_local;
    }
  } // end of omp parallel
#else
    CFL_max = CFL_max_local;
    weno_geometry_fallback_count += weno_geometry_fallback_local;
    weno_bound_fallback_count += weno_bound_fallback_local;
#endif

    // dispersion
    if (!velocity_appr.empty() && !dispersivity.empty())
    {
        value_t avg_dispersivity;
        value_t *cur_dispersion_fluxes, *cur_heat_dispersion_advection_fluxes;
        std::array<value_t, ND> avg_velocity;

        for (index_t i = 0; i < n_res_blocks; ++i)
        { // loop over grid blocks
            if (i > n_res_blocks) // skip wells
                continue;
            // index of diagonal block entry for block i in CSR values array
            index_t diag_idx = N_VARS_SQ * diag_ind[i];
            for (index_t conn_idx = mesh->physical_row_offset[i];
                 conn_idx < mesh->physical_row_offset[i + 1]; ++conn_idx)
            {
                index_t j = mesh->block_p[conn_idx];
                index_t jac_idx = N_VARS_SQ * mesh->connection_jacobian_slot[conn_idx];

                if (enabled_flux_output)
                {
                  cur_dispersion_fluxes = &dispersion_fluxes[NP * NC * conn_idx];
                  if constexpr (THERMAL)
                    cur_heat_dispersion_advection_fluxes = &heat_dispersion_advection_fluxes[NP * NC * conn_idx];
                }

                if (j < n_res_blocks)
                {
                    for (uint8_t p = 0; p < NP; p++)
                    {
                        value_t avg_enthalpy = (op_vals_arr[i * N_OPS + ENTH_OP + p] + op_vals_arr[j * N_OPS + ENTH_OP + p]) / 2.;

                        // approximate facial velocity
                        index_t vel_idx_i = ND * NP * i;
                        index_t vel_idx_j = ND * NP * j;
                        for (uint8_t d = 0; d < ND; d++)
                            avg_velocity[d] = (op_vals_arr[i * N_OPS + DENS_OP + p] * darcy_velocities[vel_idx_i + p * ND + d] +
                                                op_vals_arr[j * N_OPS + DENS_OP + p] * darcy_velocities[vel_idx_j + p * ND + d]) / 2.0;

                        for (uint8_t c = 0; c < NC; c++)
                        {
                            value_t grad_con = op_vals_arr[j * N_OPS + GRAD_OP + p * NE + c] - op_vals_arr[i * N_OPS + GRAD_OP + p * NE + c];

                            // Diffusion flows from cell i to j (high to low), use upstream quantity from cell i for compressibility and saturation (mass or energy):
                            value_t vel_norm = sqrt(avg_velocity[0] * avg_velocity[0] +
                                avg_velocity[1] * avg_velocity[1] +
                                avg_velocity[2] * avg_velocity[2]);

                            value_t arith_mean_dispersivity = (dispersivity[NP * NC * op_num[i] + p * NC + c] + dispersivity[NP * NC * op_num[j] + p * NC + c]) / 2.;
                            if (arith_mean_dispersivity > 0.)
                                avg_dispersivity = dispersivity[NP * NC * op_num[i] + p * NC + c] * dispersivity[NP * NC * op_num[j] + p * NC + c] / arith_mean_dispersivity;
                            else
                                avg_dispersivity = 0.0;

                            value_t disp = dt * avg_dispersivity * mesh->tranD[conn_idx] * vel_norm;

                            RHS[i * N_VARS + c] -= disp * grad_con; // diffusion term
                            if (enabled_flux_output) cur_dispersion_fluxes[p * NC + c] = -disp * grad_con;

                            // Add diffusion terms to Jacobian:
                            for (uint8_t v = 0; v < N_VARS; v++){
                                Jac[diag_idx + c * N_VARS + v] += disp * op_ders_arr[(i * N_OPS + GRAD_OP + p * NE + c) * N_VARS + v];
                                Jac[jac_idx + c * N_VARS + v] -= disp * op_ders_arr[(j * N_OPS + GRAD_OP + p * NE + c) * N_VARS + v];

                                Jac[diag_idx + c * N_VARS + v] += -dt * avg_dispersivity * mesh->tranD[conn_idx] * vel_norm * grad_con * op_ders_arr[(i * N_OPS + DENS_OP + p * NE) * N_VARS + v] / 2;
                                Jac[jac_idx + c * N_VARS + v] += -dt * avg_dispersivity * mesh->tranD[conn_idx] * vel_norm * grad_con * op_ders_arr[(j * N_OPS + DENS_OP + p * NE) * N_VARS + v] / 2;
                            }

                            // respective heat fluxes
                            if (is_fickian_energy_transport_on)
                            {
                              if constexpr (THERMAL)
                              {
                                RHS[i * N_VARS + NC] -= avg_enthalpy * disp * grad_con;
                                if (enabled_flux_output) cur_heat_dispersion_advection_fluxes[p * NC + c] = -avg_enthalpy * disp * grad_con;

                                for (uint8_t v = 0; v < N_VARS; v++)
                                {
                                  // fraction gradient derivatives
                                  Jac[diag_idx + NC * N_VARS + v] += avg_enthalpy * disp * op_ders_arr[(i * N_OPS + GRAD_OP + p * NE + c) * N_VARS + v];
                                  Jac[jac_idx + NC * N_VARS + v] -= avg_enthalpy * disp * op_ders_arr[(j * N_OPS + GRAD_OP + p * NE + c) * N_VARS + v];

                                  Jac[diag_idx + NC * N_VARS + v] -= avg_enthalpy * dt * avg_dispersivity * mesh->tranD[conn_idx] * vel_norm * grad_con * op_ders_arr[(i * N_OPS + DENS_OP + p * NE) * N_VARS + v] / 2;
                                  Jac[jac_idx + NC * N_VARS + v] -= avg_enthalpy * dt * avg_dispersivity * mesh->tranD[conn_idx] * vel_norm * grad_con * op_ders_arr[(j * N_OPS + DENS_OP + p * NE) * N_VARS + v] / 2;

                                  // enthalpy
                                  Jac[diag_idx + NC * N_VARS + v] -= op_ders_arr[(i * N_OPS + ENTH_OP + p) * N_VARS + v] * disp * grad_con / 2;
                                  Jac[jac_idx + NC * N_VARS + v] -= op_ders_arr[(j * N_OPS + ENTH_OP + p) * N_VARS + v] * disp * grad_con / 2;
                                }
                              }
                            }
                        }
                    }
                }
            }
        }
    }

  for (ms_well *w : wells)
  {
      if (w->control.get_well_control_type() > well_control_iface::WellControlType::NONE)
      {
          value_t* jac_well_head = &(jacobian->get_values()[jacobian->get_rows_ptr()[w->well_head_idx] * n_vars * n_vars]);
          w->add_to_jacobian(dt, X, jac_well_head, RHS);
      }
  }

  return 0;
};

template <uint8_t NC, uint8_t NP, bool THERMAL>
int engine_super_cpu<NC, NP, THERMAL>::adjoint_gradient_assembly(value_t dt, std::vector<value_t>& X, csr_matrix_base* jacobian, std::vector<value_t>& RHS)
{
  // Body shared with engine_super_gpu -- see engine_super_adjoint.hpp.
  return super_engine_adjoint_assembly(*this, dt, X, jacobian, RHS);
};

/**
 * @brief Update two-way phase velocities and their corresponding derivatives based on the new phase velocities and derivatives for DFM wells.
 *
 * This function is only applicable when at least one DFM well exists.
 *
 * @return void.
 */
template <uint8_t NC, uint8_t NP, bool THERMAL>
void engine_super_cpu<NC, NP, THERMAL>::update_two_way_phase_vels_and_ders()
{
    for (uint8_t p = 0; p < NP; p++)
    {
        for (ms_well* w : wells)
        {
            if (w->ms_type == ms_well::MS_Type::DFM)
            {
                const size_t well_n_conns = w->num_segments - 1;

                std::vector<value_t> well_phase_vels(well_n_conns);
                std::vector<value_t> well_phase_vels_ders(well_n_conns * vel_der_size);

                // Get the velocities of the phase in the DFM well (DFM phase velocities and derivatives are evaluated in Python)
                std::copy_n(w->phases_vels.begin() + p * well_n_conns, well_n_conns, well_phase_vels.begin());
                std::copy_n(w->phases_vels_ders.begin() + p * well_n_conns * vel_der_size, well_n_conns * vel_der_size, well_phase_vels_ders.begin());

                // Update one-way phase velocities
                std::copy(well_phase_vels.begin(), well_phase_vels.end(), one_way_phase_vels.begin() + w->well_head_conn_idx);

                // Update one-way phase velocities derivatives
                std::copy(well_phase_vels_ders.begin(), well_phase_vels_ders.end(), one_way_phase_vels_ders.begin() + w->well_head_conn_idx * vel_der_size);
            }
        }
        // Reverse and sort one-way phase velocities
        mesh->reverse_and_sort_one_way(one_way_phase_vels, phase_vels);
        // Reverse and sort one-way phase velocities derivatives
        mesh->reverse_and_sort_one_way<value_t, true>(one_way_phase_vels_ders, phase_vels_ders);

        // Update the array containing velocities of all phases
        std::copy(phase_vels.begin(), phase_vels.end(), phases_vels.begin() + p * mesh->n_conns);
        std::copy(phase_vels_ders.begin(), phase_vels_ders.end(), phases_vels_ders.begin() + p * mesh->n_conns * vel_der_size);
    }
}

template <uint8_t NC, uint8_t NP, bool THERMAL>
void engine_super_cpu<NC, NP, THERMAL>::apply_thermal_var_correction(std::vector<value_t>& X, std::vector<value_t>& dX)
{
    index_t n_thermal_var_corr{ 0 };  // Number of states corrected for temperature under-/overshoot

    index_t nb = mesh->n_blocks;

    std::vector<value_t> state(n_vars);

    std::vector<value_t> X_new(nb * n_vars);
    std::vector<value_t> op_vals_arr_new(n_ops * nb);
    std::vector<value_t> op_ders_arr_new(n_ops * nb * n_vars);

    for (index_t i = 0; i < dX.size(); i++)
    {
        X_new[i] = X[i] - dX[i];
    }

    for (int r = 0; r < acc_flux_op_set_list.size(); r++)
    {
        int result = acc_flux_op_set_list[r]->evaluate_with_derivatives(X_new, block_idxs[r], op_vals_arr_new, op_ders_arr_new);
        //if (result < 0)
        //	return 0;
    }

    for (index_t i = 0; i < nb; i++)
    {
        // If TEMP_OP out of [T_min, T_max] bounds, use thermal_var_etor to calculate thermal variable at p and T_bound
        value_t new_temperature = op_vals_arr_new[i * n_ops + TEMP_OP];
        if (new_temperature < min_axis_temp || new_temperature > max_axis_temp)
        {
            // Define PT-state
            for (index_t c = 0; c < n_vars - 1; c++)
            {
                state[c] = X[i * n_vars + c] - dX[i * n_vars + c];
            }
            state[T_VAR] = (new_temperature < min_axis_temp) ? min_axis_temp : max_axis_temp;

            // Evaluate thermal_var_etor
            std::vector<value_t> thermal_var_op(1);
            this->thermal_var_etor->evaluate(state, thermal_var_op);

            dX[i * n_vars + T_VAR] = X[i * n_vars + T_VAR] - thermal_var_op[0];

            if (n_thermal_var_corr == 0)
			{
				std::cout << "Thermal variable correction: block " << i;
                std::cout << ((new_temperature < min_axis_temp)
                    ? " shoots under T axis limit of "
                    : " shoots over T axis limit of ");
                std::cout << state[T_VAR] << " to " << new_temperature << "\n";
			}
            new_temperature = state[T_VAR];
            n_thermal_var_corr++;
        }

        // Cap maximum temperature change between updates (needs further investigation)
        if (false)
        {
            value_t dT = std::abs(new_temperature - op_vals_arr_n[i * n_ops + TEMP_OP]);
            value_t dT_max = 20.;

            //value_t ds = std::abs(op_vals_arr_new[i * n_ops + SAT_OP] - op_vals_arr_n[i * n_ops + SAT_OP]);
            //value_t ds_max = 0.2;

            if (dT > dT_max)
            //if (ds > ds_max)
            {
                value_t chopping_factor = dT_max / dT;
                //value_t chopping_factor = ds_max / ds;
                //dX[i * n_vars + P_VAR] *= chopping_factor;
                dX[i * n_vars + T_VAR] *= chopping_factor;
            }
        }
    }

    if (n_thermal_var_corr)
	{
		std::cout << "Thermal variable correction applied " << n_thermal_var_corr << " time(s) \n";
	}
}

//template<uint8_t NC, uint8_t NP, , bool THERMAL>
//double
//engine_super_cpu<NC, NP, THERMAL>::calc_newton_residual()
//{
//  double residual = 0, res;
//
//  std::vector <value_t> &hcap = mesh->heat_capacity;
//
//  residual = 0;
//  for (int i = 0; i < mesh->n_blocks; i++)
//  {
//    for (int c = 0; c < NC; c++)
//    {
//      res = fabs(RHS[i * N_VARS + c] / (PV[i] * op_vals_arr[i * N_OPS + c]));
//      if (res > residual)
//        residual = res;
//    }
//
//    if (THERMAL)
//    {
//      res = fabs(RHS[i * N_VARS + T_VAR] / (PV[i] * op_vals_arr[i * N_OPS + NC] + RV[i] * op_vals_arr[i * N_OPS + TEMP_OP] * hcap[i]));
//      if (res > residual)
//        residual = res;
//    }
//  }
//  return residual;
//}

// compositional, kinetic (H2O, CO2, Ca+2, CO3-2, CaCO3):
//template class engine_super_cpu<2, 2, 1>;
//template struct recursive_instantiator_nc_np<engine_super_cpu, 2, MAX_NC, 1>;
//template struct recursive_instantiator_nc_np<engine_super_cpu, 2, MAX_NC, 2>;
//template struct recursive_instantiator_nc_np<engine_super_cpu, 2, MAX_NC, 3>;
