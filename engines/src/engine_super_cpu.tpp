#include <algorithm>
#include <time.h>
#include <functional>
#include <string>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <iomanip>
#include <math.h>

#include "engine_super_cpu.hpp"
#include "conn_mesh.h"

#ifdef OPENDARTS_LINEAR_SOLVERS
#include "openDARTS/linear_solvers/linsolv_bos_gmres.hpp"
#include "openDARTS/linear_solvers/linsolv_bos_bilu0.hpp"
#include "openDARTS/linear_solvers/linsolv_bos_cpr.hpp"
#include "openDARTS/linear_solvers/linsolv_bos_amg.hpp"
#include "openDARTS/linear_solvers/linsolv_superlu.hpp"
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

  // Cache the directed reservoir-to-well connection index for every EPM
  // perforation. The sign convention of grav_coef at that connection is used
  // directly by the perforation control residual.
  const index_t* rows = Jacobian->get_rows_ptr();
  const index_t* cols = Jacobian->get_cols_ind();
  for (ms_well* w : wells)
  {
    w->perforation_connection_indices.clear();
    if (w->ms_type != ms_well::MS_Type::EPM)
      continue;
    const bool needs_perforation_stencil =
        w->perforation_rate_control_enabled ||
        w->control.get_rate_control_location() == well_control_iface::RateControlLocation::PERFORATIONS ||
        w->constraint.get_rate_control_location() == well_control_iface::RateControlLocation::PERFORATIONS;
    if (!needs_perforation_stencil)
      continue;
    for (const auto& perf : w->perforations)
    {
      const index_t well_block = w->well_body_idx + std::get<0>(perf);
      const index_t reservoir_block = std::get<1>(perf);
      const index_t* first = cols + rows[reservoir_block];
      const index_t* last = cols + rows[reservoir_block + 1];
      const index_t* entry = std::lower_bound(first, last, well_block);
      if (entry == last || *entry != well_block)
        throw std::runtime_error("Unable to locate EPM perforation in Jacobian structure for well " + w->name);
      const index_t csr_idx = static_cast<index_t>(entry - cols);
      const index_t conn_idx = jacobian_connection_idx[csr_idx];
      if (conn_idx < 0)
        throw std::runtime_error("EPM perforation has no physical connection for well " + w->name);
      w->perforation_connection_indices.push_back(conn_idx);
    }
  }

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
int engine_super_cpu<NC, NP, THERMAL>::assemble_well_control(
    value_t dt, ms_well* well, std::vector<value_t>& X,
    csr_matrix_base* jacobian, std::vector<value_t>& RHS)
{
  value_t* jac = jacobian->get_values();
  const index_t* rows = jacobian->get_rows_ptr();
  const index_t* cols = jacobian->get_cols_ind();
  const index_t row_begin = rows[well->well_head_idx];
  const index_t row_end = rows[well->well_head_idx + 1];

  // Preserve the original two-block assembly byte-for-byte when this well's
  // control row has not been augmented for a perforation stencil.
  if (row_end - row_begin == 2 &&
      well->control.get_rate_control_location() !=
          well_control_iface::RateControlLocation::PERFORATIONS)
  {
    well->add_to_jacobian(dt, X, jac + row_begin * N_VARS_SQ, RHS, true);
    return 0;
  }

  std::fill(jac + row_begin * N_VARS_SQ, jac + row_end * N_VARS_SQ, 0.0);

  // Reuse the established two-block implementation for BHP/wellhead rate
  // control and for all non-control ghost equations, then scatter head/body
  // blocks into the augmented row.
  std::vector<value_t> local_jacobian(2 * N_VARS_SQ, 0.0);
  well->add_to_jacobian(dt, X, local_jacobian.data(), RHS, true);
  for (index_t csr_idx = row_begin; csr_idx < row_end; ++csr_idx)
  {
    if (cols[csr_idx] == well->well_head_idx)
      std::copy(local_jacobian.begin(), local_jacobian.begin() + N_VARS_SQ,
                jac + csr_idx * N_VARS_SQ);
    else if (cols[csr_idx] == well->well_body_idx)
      std::copy(local_jacobian.begin() + N_VARS_SQ, local_jacobian.end(),
                jac + csr_idx * N_VARS_SQ);
  }

  if (well->control.get_rate_control_location() !=
      well_control_iface::RateControlLocation::PERFORATIONS)
    return 0;

  if (well->ms_type != ms_well::MS_Type::EPM)
    throw std::runtime_error("Perforation-rate control is not supported for DFM wells yet.");
  if (well->control.get_well_control_type() <= well_control_iface::WellControlType::BHP ||
      well->control.get_well_control_type() >= well_control_iface::WellControlType::NUMBER_OF_RATE_TYPES)
    throw std::runtime_error("PERFORATIONS is valid only for rate-controlled EPM wells.");
  if (well->perforation_connection_indices.size() != well->perforations.size())
    throw std::runtime_error("Incomplete EPM perforation connection map for well " + well->name);

  // Replace only the first ghost equation. Composition/temperature equations
  // remain those produced by the established well-control implementation.
  for (index_t csr_idx = row_begin; csr_idx < row_end; ++csr_idx)
    std::fill(jac + csr_idx * N_VARS_SQ + P_VAR * N_VARS,
              jac + csr_idx * N_VARS_SQ + (P_VAR + 1) * N_VARS, 0.0);

  value_t& control_residual = RHS[well->well_head_idx * N_VARS + P_VAR];
  control_residual = -well->control.get_target();
  const auto control_type = well->control.get_well_control_type();
  const auto& selected_phase = well->control.get_phase_idx();

  auto rate_factor = [&](index_t block, index_t phase) -> value_t
  {
    const value_t mobility = op_vals_arr[block * N_OPS + LAMBDA_OP + phase];
    if (control_type == well_control_iface::WellControlType::VOLUMETRIC_RATE)
      return mobility;
    if (control_type == well_control_iface::WellControlType::MASS_RATE)
      return mobility * op_vals_arr[block * N_OPS + GRAV_OP + phase];
    value_t molar_density = 0.0;
    for (index_t component = 0; component < NC; ++component)
      molar_density += op_vals_arr[block * N_OPS + FLUX_OP + phase * NE + component];
    if (control_type == well_control_iface::WellControlType::MOLAR_RATE)
      return mobility * molar_density;
    return mobility * molar_density * op_vals_arr[block * N_OPS + ENTH_OP + phase];
  };

  auto rate_factor_derivative = [&](index_t block, index_t phase, index_t variable) -> value_t
  {
    const value_t mobility = op_vals_arr[block * N_OPS + LAMBDA_OP + phase];
    const value_t d_mobility = op_ders_arr[(block * N_OPS + LAMBDA_OP + phase) * N_VARS + variable];
    if (control_type == well_control_iface::WellControlType::VOLUMETRIC_RATE)
      return d_mobility;

    value_t density = 0.0;
    value_t d_density = 0.0;
    if (control_type == well_control_iface::WellControlType::MASS_RATE)
    {
      density = op_vals_arr[block * N_OPS + GRAV_OP + phase];
      d_density = op_ders_arr[(block * N_OPS + GRAV_OP + phase) * N_VARS + variable];
    }
    else
    {
      for (index_t component = 0; component < NC; ++component)
      {
        density += op_vals_arr[block * N_OPS + FLUX_OP + phase * NE + component];
        d_density += op_ders_arr[(block * N_OPS + FLUX_OP + phase * NE + component) * N_VARS + variable];
      }
    }
    value_t derivative = d_mobility * density + mobility * d_density;
    if (control_type == well_control_iface::WellControlType::ADVECTIVE_HEAT_RATE)
    {
      const value_t enthalpy = op_vals_arr[block * N_OPS + ENTH_OP + phase];
      const value_t d_enthalpy = op_ders_arr[(block * N_OPS + ENTH_OP + phase) * N_VARS + variable];
      derivative = derivative * enthalpy + mobility * density * d_enthalpy;
    }
    return derivative;
  };

  auto add_derivative = [&](index_t block, index_t variable, value_t derivative)
  {
    const index_t* first = cols + row_begin;
    const index_t* last = cols + row_end;
    const index_t* entry = std::lower_bound(first, last, block);
    if (entry == last || *entry != block)
      throw std::runtime_error("Missing perforation-control Jacobian column for well " + well->name);
    const index_t csr_idx = static_cast<index_t>(entry - cols);
    jac[csr_idx * N_VARS_SQ + P_VAR * N_VARS + variable] += derivative;
  };

  for (index_t perf_idx = 0; perf_idx < static_cast<index_t>(well->perforations.size()); ++perf_idx)
  {
    const auto& perf = well->perforations[perf_idx];
    const index_t well_block = well->well_body_idx + std::get<0>(perf);
    const index_t reservoir_block = std::get<1>(perf);
    const value_t well_index = std::get<2>(perf);
    const value_t gravity_coefficient = mesh->grav_coef[well->perforation_connection_indices[perf_idx]];

    for (index_t phase = 0; phase < NP; ++phase)
    {
      if (selected_phase.has_value() && selected_phase.value() != phase)
        continue;

      const value_t density_well = op_vals_arr[well_block * N_OPS + GRAV_OP + phase];
      const value_t density_reservoir = op_vals_arr[reservoir_block * N_OPS + GRAV_OP + phase];
      const value_t phase_potential =
          X[well_block * N_VARS + P_VAR] - X[reservoir_block * N_VARS + P_VAR]
          + 0.5 * (density_well + density_reservoir) * gravity_coefficient
          - op_vals_arr[well_block * N_OPS + PC_OP + phase]
          + op_vals_arr[reservoir_block * N_OPS + PC_OP + phase];
      const index_t upstream_block = phase_potential >= 0.0 ? well_block : reservoir_block;
      const value_t factor = rate_factor(upstream_block, phase);
      control_residual += well_index * factor * phase_potential;

      for (index_t variable = 0; variable < N_VARS; ++variable)
      {
        value_t potential_derivative_well =
            0.5 * gravity_coefficient
                * op_ders_arr[(well_block * N_OPS + GRAV_OP + phase) * N_VARS + variable]
            - op_ders_arr[(well_block * N_OPS + PC_OP + phase) * N_VARS + variable];
        value_t potential_derivative_reservoir =
            0.5 * gravity_coefficient
                * op_ders_arr[(reservoir_block * N_OPS + GRAV_OP + phase) * N_VARS + variable]
            + op_ders_arr[(reservoir_block * N_OPS + PC_OP + phase) * N_VARS + variable];
        if (variable == P_VAR)
        {
          potential_derivative_well += 1.0;
          potential_derivative_reservoir -= 1.0;
        }

        value_t derivative_well = well_index * factor * potential_derivative_well;
        value_t derivative_reservoir = well_index * factor * potential_derivative_reservoir;
        if (upstream_block == well_block)
          derivative_well += well_index * rate_factor_derivative(well_block, phase, variable) * phase_potential;
        else
          derivative_reservoir += well_index * rate_factor_derivative(reservoir_block, phase, variable) * phase_potential;

        add_derivative(well_block, variable, derivative_well);
        add_derivative(reservoir_block, variable, derivative_reservoir);
      }
    }
  }

  return 0;
}

template <uint8_t NC, uint8_t NP, bool THERMAL>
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

    value_t* Jac = jacobian->get_values();
    index_t* diag_ind = jacobian->get_diag_ind();
    index_t* rows = jacobian->get_rows_ptr();
    index_t* cols = jacobian->get_cols_ind();
    index_t* row_thread_starts = jacobian->get_row_thread_starts();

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
    value_t phase_presence_mult;
    index_t cell_conn_idx = 0, cell_conn_num = 0;
    std::array<value_t, NP> phase_fluxes;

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

        // index of first entry for block i in CSR cols array
        index_t csr_idx_start = rows[i];
        // index of last entry for block i in CSR cols array
        index_t csr_idx_end = rows[i + 1];
        // Physical connections are CSR entries with row diagonals omitted.
        // Keep the established iterator exactly for legacy structures.
        index_t conn_idx = csr_idx_start - i;

        jac_idx = N_VARS_SQ * csr_idx_start;

        // for velocity reconstruction
        if (!velocity_offset.empty() && i < n_res_blocks)
            cell_conn_num = velocity_offset[i + 1] - velocity_offset[i];

        cell_conn_idx = 0;
        for (index_t csr_idx = csr_idx_start; csr_idx < csr_idx_end; csr_idx++, jac_idx += N_VARS_SQ)
        { // fill offdiagonal part + contribute to diagonal

            j = cols[csr_idx];
            // skip diagonal
            if (i == j)
                continue;

            if (!jacobian_connection_idx.empty())
            {
                conn_idx = jacobian_connection_idx[csr_idx];
                if (conn_idx < 0)
                    continue;  // control-only column in an augmented wellhead row
            }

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

            value_t trans_mult = 1;
            value_t trans_mult_der_i[N_VARS];
            value_t trans_mult_der_j[N_VARS];
            if (params->enable_permporo && i < n_res_blocks && j < n_res_blocks)
            {
                // Calculate transmissibility multiplier:
                mult_i = op_vals_arr[i * N_OPS + MULT_OP];
                mult_j = op_vals_arr[j * N_OPS + MULT_OP];

                // Take average interface porosity:
                trans_mult = 2 * mult_i * mult_j / (mult_i + mult_j);
                for (uint8_t v = 0; v < N_VARS; v++)
                {
                    trans_mult_der_i[v] = mult_j * trans_mult / (mult_i + mult_j) * op_ders_arr[(i * N_OPS + MULT_OP) * N_VARS + v];
                    trans_mult_der_j[v] = mult_i * trans_mult / (mult_i + mult_j) * op_ders_arr[(j * N_OPS + MULT_OP) * N_VARS + v];
                }
            }
            else
            {
                for (uint8_t v = 0; v < N_VARS; v++)
                {
                    trans_mult_der_i[v] = 0;
                    trans_mult_der_j[v] = 0;
                }
            }

            p_diff = X[j * N_VARS + P_VAR] - X[i * N_VARS + P_VAR];

            if (j >= n_res_blocks)
                connected_with_well = 1;

            // [2] fill offdiagonal part + contribute to diagonal, only fluid part is considered in energy equation
            for (uint8_t p = 0; p < NP; p++)
            { // loop over number of phases for convective operator

                value_t phase_p_diff;
                value_t grav_pc_der_i[N_VARS];
                value_t grav_pc_der_j[N_VARS];
                if (!DFM_conn)
                {
                    // calculate gravity term for phase p
                    value_t avg_density = (op_vals_arr[i * N_OPS + GRAV_OP + p] + op_vals_arr[j * N_OPS + GRAV_OP + p]) / 2;

                    // p = 1 means oil phase, it's reference phase. pw=po-pcow, pg=po-(-pcog).
                    phase_p_diff = p_diff + avg_density * grav_coef[conn_idx] - op_vals_arr[j * N_OPS + PC_OP + p] + op_vals_arr[i * N_OPS + PC_OP + p];

                    // calculate partial derivatives for gravity and capillary terms
                    for (uint8_t v = 0; v < N_VARS; v++)
                    {
                        grav_pc_der_i[v] = (op_ders_arr[(i * N_OPS + GRAV_OP + p) * N_VARS + v]) * grav_coef[conn_idx] / 2 + op_ders_arr[(i * N_OPS + PC_OP + p) * N_VARS + v];
                        grav_pc_der_j[v] = (op_ders_arr[(j * N_OPS + GRAV_OP + p) * N_VARS + v]) * grav_coef[conn_idx] / 2 - op_ders_arr[(j * N_OPS + PC_OP + p) * N_VARS + v];
                    }
                }
                else if (DFM_conn)
                {
                    phase_p_diff = phases_vels[p * n_conns + conn_idx];   // value of phase_p_diff is not important, only its sign is used for DFM connections
                }

                phase_fluxes[p] = 0.0;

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

                        phase_volumetric_rate = wells[0]->well_transmissibility * op_vals_arr[i * N_OPS + SAT_OP + p] * phase_velocity;

                        // get partial derivatives of phase volumetric rate at DFM well connection
                        for (uint8_t v = 0; v < N_VARS; v++)
                        {
                            value_t phase_velocity_der_i;
                            value_t phase_velocity_der_j;

                            index_t a = (i < j) ? 0 : N_VARS;
                            index_t b = (i < j) ? N_VARS : 0;
                            phase_velocity_der_i = phases_vels_ders[p * n_conns * vel_der_size + conn_idx * vel_der_size + a + v];
                            phase_velocity_der_j = phases_vels_ders[p * n_conns * vel_der_size + conn_idx * vel_der_size + b + v];

                            phase_vol_rate_der_i[v] = wells[0]->well_transmissibility * (op_ders_arr[(i * N_OPS + SAT_OP + p) * N_VARS + v] * phase_velocity + op_vals_arr[i * N_OPS + SAT_OP + p] * phase_velocity_der_i);
                            phase_vol_rate_der_j[v] = wells[0]->well_transmissibility * op_vals_arr[i * N_OPS + SAT_OP + p] * phase_velocity_der_j;
                        }
                    }
                    // mass and energy outflow with effect of gravity and capillarity
                    for (uint8_t c = 0; c < NE; c++)
                    {
                        value_t c_flux_coef = trans_mult * op_vals_arr[i * N_OPS + FLUX_OP + p * NE + c] * dt;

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
                            Jac[diag_idx + c * N_VARS + v] -= (phase_volumetric_rate * trans_mult * op_ders_arr[(i * N_OPS + FLUX_OP + p * NE + c) * N_VARS + v] * dt +
                                phase_volumetric_rate * trans_mult_der_i[v] * op_vals_arr[i * N_OPS + FLUX_OP + p * NE + c] * dt);
                            Jac[diag_idx + c * N_VARS + v] -= phase_vol_rate_der_i[v] * trans_mult * op_vals_arr[i * N_OPS + FLUX_OP + p * NE + c] * dt;
                            Jac[jac_idx + c * N_VARS + v] -= phase_vol_rate_der_j[v] * trans_mult * op_vals_arr[i * N_OPS + FLUX_OP + p * NE + c] * dt;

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
                        phase_fluxes[p] *= -trans_mult * tran[conn_idx] * phase_p_diff / op_vals_arr[i * N_OPS + GRAV_OP + p];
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

                        phase_volumetric_rate = wells[0]->well_transmissibility * op_vals_arr[j * N_OPS + SAT_OP + p] * phase_velocity;

                        // get partial derivatives of phase volumetric rate at DFM well connection
                        for (uint8_t v = 0; v < N_VARS; v++)
                        {
                            value_t phase_velocity_der_i;
                            value_t phase_velocity_der_j;

                            index_t a = (i < j) ? 0 : N_VARS;
                            index_t b = (i < j) ? N_VARS : 0;
                            phase_velocity_der_i = phases_vels_ders[p * n_conns * vel_der_size + conn_idx * vel_der_size + a + v];
                            phase_velocity_der_j = phases_vels_ders[p * n_conns * vel_der_size + conn_idx * vel_der_size + b + v];

                            phase_vol_rate_der_i[v] = wells[0]->well_transmissibility * op_vals_arr[j * N_OPS + SAT_OP + p] * phase_velocity_der_i;
                            phase_vol_rate_der_j[v] = wells[0]->well_transmissibility * (op_ders_arr[(j * N_OPS + SAT_OP + p) * N_VARS + v] * phase_velocity + op_vals_arr[j * N_OPS + SAT_OP + p] * phase_velocity_der_j);
                        }
                    }
                    // mass and energy inflow with effect of gravity and capillarity
                    for (uint8_t c = 0; c < NE; c++)
                    {
                        value_t c_flux_coef = trans_mult * op_vals_arr[j * N_OPS + FLUX_OP + p * NE + c] * dt;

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
                            Jac[jac_idx + c * N_VARS + v] -= (phase_volumetric_rate * trans_mult * op_ders_arr[(j * N_OPS + FLUX_OP + p * NE + c) * N_VARS + v] * dt +
                                phase_volumetric_rate * trans_mult_der_j[v] * op_vals_arr[j * N_OPS + FLUX_OP + p * NE + c] * dt);
                            Jac[diag_idx + c * N_VARS + v] -= phase_vol_rate_der_i[v] * trans_mult * op_vals_arr[j * N_OPS + FLUX_OP + p * NE + c] * dt;
                            Jac[jac_idx + c * N_VARS + v] -= phase_vol_rate_der_j[v] * trans_mult * op_vals_arr[j * N_OPS + FLUX_OP + p * NE + c] * dt;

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
                        phase_fluxes[p] *= -trans_mult * tran[conn_idx] * phase_p_diff / op_vals_arr[j * N_OPS + GRAV_OP + p];
                }
            } // end of loop over number of phases for convective operator with gravity and capillarity

            // [3] Additional diffusion code here:   (phi_p * S_p) * (rho_p * D_cp * Delta_x_cp)  or (phi_p * S_p) * (kappa_p * Delta_T)
            // Only if block connection is between reservoir and reservoir cells!
            if (i < n_res_blocks && j < n_res_blocks)
            {
                // Add diffusion term to the residual:
                for (uint8_t c = 0; c < NE; c++)
                {
                    for (uint8_t p = 0; p < NP; p++)
                    {
                        value_t grad_con = op_vals_arr[j * N_OPS + GRAD_OP + p * NE + c] - op_vals_arr[i * N_OPS + GRAD_OP + p * NE + c];

                        if (op_vals_arr[i * N_OPS + UPSAT_OP + p] * op_vals_arr[j * N_OPS + UPSAT_OP + p] > params->phase_existence_tolerance)
                          phase_presence_mult = 1.0;
                        else
                          phase_presence_mult = 0.0;

						value_t diff_mob_ups_m;
                        if (c < NC)
                            diff_mob_ups_m = dt * phase_presence_mult * mesh->tranD[conn_idx] * (mesh->poro[i] * op_vals_arr[i * N_OPS + DENS_OP + p] * op_vals_arr[i * N_OPS + UPSAT_OP + p] +
                                                                                                    mesh->poro[j] * op_vals_arr[j * N_OPS + DENS_OP + p] * op_vals_arr[j * N_OPS + UPSAT_OP + p]) / 2;
                        else
                            // energy
                            diff_mob_ups_m = dt * phase_presence_mult * mesh->tranD[conn_idx] * (mesh->poro[i] * op_vals_arr[i * N_OPS + UPSAT_OP + p] +
                                                                                                    mesh->poro[j] * op_vals_arr[j * N_OPS + UPSAT_OP + p]) / 2;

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
                                Jac[diag_idx + c * N_VARS + v] -= grad_con * dt * phase_presence_mult * mesh->tranD[conn_idx] *
                                    mesh->poro[i] * op_vals_arr[i * N_OPS + DENS_OP + p] * op_ders_arr[(i * N_OPS + UPSAT_OP + p) * N_VARS + v] / 2;
                                Jac[jac_idx + c * N_VARS + v] -= grad_con * dt * phase_presence_mult * mesh->tranD[conn_idx] *
                                    mesh->poro[j] * op_vals_arr[j * N_OPS + DENS_OP + p] * op_ders_arr[(j * N_OPS + UPSAT_OP + p) * N_VARS + v] / 2;

                                // wrt density
                                Jac[diag_idx + c * N_VARS + v] -= grad_con * dt * phase_presence_mult * mesh->tranD[conn_idx] *
                                    mesh->poro[i] * op_ders_arr[(i * N_OPS + DENS_OP + p) * N_VARS + v] * op_vals_arr[i * N_OPS + UPSAT_OP + p] / 2;
                                Jac[jac_idx + c * N_VARS + v] -= grad_con * dt * phase_presence_mult * mesh->tranD[conn_idx] *
                                    mesh->poro[j] * op_ders_arr[(j * N_OPS + DENS_OP + p) * N_VARS + v] * op_vals_arr[j * N_OPS + UPSAT_OP + p] / 2;
							}
                            else
                            // energy equation
                            {
                                // wrt saturation
                                Jac[diag_idx + c * N_VARS + v] -= grad_con * dt * phase_presence_mult * mesh->tranD[conn_idx] *
                                        mesh->poro[i] * op_ders_arr[(i * N_OPS + UPSAT_OP + p) * N_VARS + v] / 2;
                                Jac[jac_idx + c * N_VARS + v] -= grad_con * dt * phase_presence_mult * mesh->tranD[conn_idx] *
                                        mesh->poro[j] * op_ders_arr[(j * N_OPS + UPSAT_OP + p) * N_VARS + v] / 2;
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
                                        Jac[diag_idx + NC * N_VARS + v] -= avg_enthalpy * grad_con * dt * phase_presence_mult * mesh->tranD[conn_idx] * mesh->poro[i] *
                                            op_vals_arr[i * N_OPS + DENS_OP + p] * op_ders_arr[(i * N_OPS + UPSAT_OP + p) * N_VARS + v] / 2;
                                        Jac[jac_idx + NC * N_VARS + v] -= avg_enthalpy * grad_con * dt * phase_presence_mult * mesh->tranD[conn_idx] * mesh->poro[j] *
                                            op_vals_arr[j * N_OPS + DENS_OP + p] * op_ders_arr[(j * N_OPS + UPSAT_OP + p) * N_VARS + v] / 2;

                                        // density
                                        Jac[diag_idx + NC * N_VARS + v] -= avg_enthalpy * grad_con * dt * phase_presence_mult * mesh->tranD[conn_idx] * mesh->poro[i] *
                                            op_ders_arr[(i * N_OPS + DENS_OP + p) * N_VARS + v] * op_vals_arr[i * N_OPS + UPSAT_OP + p]/ 2;
                                        Jac[jac_idx + NC * N_VARS + v] -= avg_enthalpy * grad_con * dt * phase_presence_mult * mesh->tranD[conn_idx] * mesh->poro[j] *
                                            op_ders_arr[(j * N_OPS + DENS_OP + p) * N_VARS + v] * op_vals_arr[j * N_OPS + UPSAT_OP + p]/ 2;

                                        // enthalpy
                                        Jac[diag_idx + NC * N_VARS + v] -= op_ders_arr[(i * N_OPS + ENTH_OP + p) * N_VARS + v] * diff_mob_ups_m * grad_con / 2;
                                        Jac[jac_idx + NC * N_VARS + v] -= op_ders_arr[(j * N_OPS + ENTH_OP + p) * N_VARS + v] * diff_mob_ups_m * grad_con / 2;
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
            if (jacobian_connection_idx.empty())
                conn_idx++;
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
    }
  } // end of omp parallel
#else
    CFL_max = CFL_max_local;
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
            // index of first entry for block i in CSR cols array
            index_t csr_idx_start = rows[i];
            // index of last entry for block i in CSR cols array
            index_t csr_idx_end = rows[i + 1];
            index_t conn_idx = csr_idx_start - i;

            index_t jac_idx = N_VARS_SQ * csr_idx_start;

            for (index_t csr_idx = csr_idx_start; csr_idx < csr_idx_end; csr_idx++, jac_idx += N_VARS_SQ)
            {
                index_t j = cols[csr_idx];

                if (i == j)
                  continue;

                if (!jacobian_connection_idx.empty())
                {
                    conn_idx = jacobian_connection_idx[csr_idx];
                    if (conn_idx < 0)
                        continue;
                }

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
                if (jacobian_connection_idx.empty())
                    conn_idx++;
            }
        }
    }

  for (ms_well *w : wells)
  {
      if (w->control.get_well_control_type() > well_control_iface::WellControlType::NONE)
      {
          assemble_well_control(dt, w, X, jacobian, RHS);
      }
  }

  return 0;
};

template <uint8_t NC, uint8_t NP, bool THERMAL>
int engine_super_cpu<NC, NP, THERMAL>::adjoint_gradient_assembly(value_t dt, std::vector<value_t>& X, csr_matrix_base* jacobian, std::vector<value_t>& RHS)
{
  if (!jacobian_connection_idx.empty())
    throw std::runtime_error("Adjoint assembly is not supported with a perforation-rate control stencil yet.");

  index_t n_blocks = mesh->n_blocks;
  index_t n_conns = mesh->n_conns;
  std::vector<value_t> &tran = mesh->tran;
  std::vector<value_t> &tranD = mesh->tranD;
  std::vector<value_t> &hcap = mesh->heat_capacity;
  std::vector<value_t> &kin_fac = mesh->kin_factor; // default value of 1
  std::vector<value_t> &grav_coef = mesh->grav_coef;
  std::vector <index_t>& conn_index_to_one_way = mesh->conn_index_to_one_way;


  value_t* Jac = Jacobian->get_values();
  index_t* diag_ind = Jacobian->get_diag_ind();
  index_t* rows = Jacobian->get_rows_ptr();
  index_t* cols = Jacobian->get_cols_ind();
  index_t* row_thread_starts = Jacobian->get_row_thread_starts();

  value_t* ad_values = dg_dx_T->get_values();
  index_t* ad_rows = dg_dx_T->get_rows_ptr();
  index_t* ad_cols = dg_dx_T->get_cols_ind();
  index_t* ad_diag = dg_dx_T->get_diag_ind();
  index_t* row_T_thread_starts = dg_dx_T->get_row_thread_starts();

  value_t* Jac_n = dg_dx_n_temp->get_values();
  //value_t* v_g_T = dg_dT->get_values();
  value_t* value_dg_dT = dg_dT_general->get_values();
  well_head_tran_idx_collection.clear();

  CFL_max = 0;

  //#ifdef _OPENMP
  //  //#pragma omp parallel reduction (max: CFL_max)
  //#pragma omp parallel
  //  {
  //    int id = omp_get_thread_num();
  //
  //    //index_t start = row_thread_starts[id];
  //    //index_t end = row_thread_starts[id + 1];
  //
  //    //index_t start = row_T_thread_starts[id];
  //    //index_t end = row_T_thread_starts[id + 1];
  //#else
  //  index_t start = 0;
  //  index_t end = n_blocks;
  //
  //#endif //_OPENMP

  index_t start = 0;
  index_t end = n_blocks;

  index_t j, diag_idx, jac_idx;
  value_t p_diff, gamma_p_diff, t_diff, gamma_t_diff, mult_i, mult_j;
  value_t phase_presence_mult = 0.0;

  memset(Jac_n, 0, (n_conns + n_blocks) * N_VARS_SQ * sizeof(value_t));
  memset(value_dg_dT, 0, n_conns * N_VARS * sizeof(value_t));


  double value_g_u = 0.0;
  index_t N_element = 0;
  index_t count = 0;

  index_t k_count = 0;
  index_t idx;
  std::vector<index_t> temp_conn_one_way;
  std::vector<index_t> temp_num;


  for (index_t i = start; i < end; ++i)
  { // loop over grid blocks

    // index of diagonal block entry for block i in CSR values array
    diag_idx = N_VARS_SQ * diag_ind[i];

    // [1] fill diagonal part for both mass (and energy equations if needed, only fluid energy is involved here)
    for (uint8_t c = 0; c < NE; c++)
    {
      for (uint8_t v = 0; v < N_VARS; v++)
      {
        Jac_n[diag_idx + c * N_VARS + v] = -(PV[i] * op_ders_arr[(i * N_OPS + ACC_OP + c) * N_VARS + v]); // der of accumulation term

        // Include derivatives for reaction term if part of reservoir cells:
        if (i < mesh->n_res_blocks)
        {
          Jac_n[diag_idx + c * N_VARS + v] -= ((PV[i] + RV[i]) * dt * op_ders_arr[(i * N_OPS + KIN_OP + c) * N_VARS + v] * kin_fac[i]); // derivative kinetics
        }
      }
    }

    // index of first entry for block i in CSR cols array
    index_t csr_idx_start = rows[i];
    // index of last entry for block i in CSR cols array
    index_t csr_idx_end = rows[i + 1];
    // index of first entry for block i in connection array (has all entries of CSR except diagonals)
    index_t conn_idx = csr_idx_start - i;

    jac_idx = N_VARS_SQ * csr_idx_start;

    // number of blocks between the last diagonal block and the current diagonal block in CSR array
    N_element = rows[i + 1] - rows[i] - 1;
    temp_conn_one_way.clear();
    temp_num.clear();
    for (index_t m = 0; m < N_element; m++)
    {
      temp_conn_one_way.push_back(conn_index_to_one_way[conn_idx + m]);
      temp_num.push_back(0);
    }

    for (index_t m = 0; m < N_element; m++)
    {
      for (index_t com : temp_conn_one_way)
      {
        if (com < temp_conn_one_way[m])
          temp_num[m] += 1;
      }
    }

    k_count = 0;

    for (index_t csr_idx = csr_idx_start; csr_idx < csr_idx_end; csr_idx++, jac_idx += N_VARS_SQ)
    { // fill offdiagonal part + contribute to diagonal

      j = cols[csr_idx];
      // skip diagonal
      if (i == j)
        continue;

      value_t trans_mult = 1;
      value_t trans_mult_der_i[N_VARS];
      value_t trans_mult_der_j[N_VARS];
      if (params->enable_permporo && i < mesh->n_res_blocks && j < mesh->n_res_blocks)
      {
        // Calculate transmissibility multiplier:
        mult_i = op_vals_arr[i * N_OPS + MULT_OP];
        mult_j = op_vals_arr[j * N_OPS + MULT_OP];

        // Take average interface porosity:
        trans_mult = 2 * mult_i * mult_j / (mult_i + mult_j);
        for (uint8_t v = 0; v < N_VARS; v++)
        {
          trans_mult_der_i[v] = mult_j * trans_mult / (mult_i + mult_j) * op_ders_arr[(i * N_OPS + MULT_OP) * N_VARS + v];
          trans_mult_der_j[v] = mult_i * trans_mult / (mult_i + mult_j) * op_ders_arr[(j * N_OPS + MULT_OP) * N_VARS + v];
        }
      }
      else
      {
        for (uint8_t v = 0; v < N_VARS; v++)
        {
          trans_mult_der_i[v] = 0;
          trans_mult_der_j[v] = 0;
        }
      }

      p_diff = X[j * N_VARS + P_VAR] - X[i * N_VARS + P_VAR];




      for (index_t wh : well_head_idx_collection)
      {
        if (i == wh)
        {
          well_head_tran_idx_collection.push_back(conn_index_to_one_way[conn_idx]);
        }
      }


      // [2] fill offdiagonal part + contribute to diagonal, only fluid part is considered in energy equation
      for (uint8_t p = 0; p < NP; p++)
      { // loop over number of phases for convective operator

        // calculate gravity term for phase p
        value_t avg_density = (op_vals_arr[i * N_OPS + GRAV_OP + p] + op_vals_arr[j * N_OPS + GRAV_OP + p]) / 2;

        // p = 1 means oil phase, it's reference phase. pw=po-pcow, pg=po-(-pcog).
        value_t phase_p_diff = p_diff + avg_density * grav_coef[conn_idx] - op_vals_arr[j * N_OPS + PC_OP + p] + op_vals_arr[i * N_OPS + PC_OP + p];

        // calculate partial derivatives for gravity and capillary terms
        value_t grav_pc_der_i[N_VARS];
        value_t grav_pc_der_j[N_VARS];
        for (uint8_t v = 0; v < N_VARS; v++)
        {
          grav_pc_der_i[v] = -(op_ders_arr[(i * N_OPS + GRAV_OP + p) * N_VARS + v]) * grav_coef[conn_idx] / 2 - op_ders_arr[(i * N_OPS + PC_OP + p) * N_VARS + v];
          grav_pc_der_j[v] = -(op_ders_arr[(j * N_OPS + GRAV_OP + p) * N_VARS + v]) * grav_coef[conn_idx] / 2 + op_ders_arr[(j * N_OPS + PC_OP + p) * N_VARS + v];
        }

        double phase_gamma_p_diff = trans_mult * tran[conn_idx] * dt * phase_p_diff;

        if (phase_p_diff < 0)
        {
          // mass and energy outflow with effect of gravity and capillarity
          for (uint8_t c = 0; c < NE; c++)
          {
            //value_t c_flux = trans_mult * tran[conn_idx] * dt * op_vals_arr[i * N_OPS + LAMBDA_OP + p] * op_vals_arr[i * N_OPS + FLUX_OP + p * NE + c];

            //RHS[i * N_VARS + c] -= phase_p_diff * c_flux;

            value_g_u = phase_p_diff * trans_mult * dt * op_vals_arr[i * N_OPS + LAMBDA_OP + p] * op_vals_arr[i * N_OPS + FLUX_OP + p * NE + c];
            idx = count + c * N_element + temp_num[k_count];
            value_dg_dT[idx] -= value_g_u;
          }
        }
        else
        {
          // mass and energy inflow with effect of gravity and capillarity
          for (uint8_t c = 0; c < NE; c++)
          {
            //value_t c_flux = trans_mult * tran[conn_idx] * dt * op_vals_arr[j * N_OPS + LAMBDA_OP + p] * op_vals_arr[j * N_OPS + FLUX_OP + p * NE + c];

            //RHS[i * N_VARS + c] -= phase_p_diff * c_flux;

            value_g_u = phase_p_diff * trans_mult * dt * op_vals_arr[j * N_OPS + LAMBDA_OP + p] * op_vals_arr[j * N_OPS + FLUX_OP + p * NE + c];
            idx = count + c * N_element + temp_num[k_count];
            value_dg_dT[idx] -= value_g_u;
          }
        }

      } // end of loop over number of phases for convective operator with gravity and capillarity

      // [3] Additional diffusion code here:   (phi_p * S_p) * (rho_p * D_cp * Delta_x_cp)  or (phi_p * S_p) * (kappa_p * Delta_T)
      // Only if block connection is between reservoir and reservoir cells!
      if (i < mesh->n_res_blocks && j < mesh->n_res_blocks)
      {
        // Add diffusion term to the residual:
        for (uint8_t c = 0; c < NE; c++)
        {
          for (uint8_t p = 0; p < NP; p++)
          {
            value_t grad_con = op_vals_arr[j * N_OPS + GRAD_OP + c * NP + p] - op_vals_arr[i * N_OPS + GRAD_OP + c * NP + p];

            // Diffusion flows, use arithmetic mean for compressibility and saturation (mass or energy):
            // value_t diff_mob_ups_m = dt * phase_presence_mult * mesh->tranD[conn_idx] * (mesh->poro[i] * op_vals_arr[i * N_OPS + UPSAT_OP + p] +
            // mesh->poro[j] * op_vals_arr[j * N_OPS + UPSAT_OP + p]) / 2;
            // RHS[i * N_VARS + c] -= diff_mob_ups_m * grad_con; // diffusion term

            // Determine phase presence multiplier as in the forward assembly
            if (op_vals_arr[i * N_OPS + UPSAT_OP + p] * op_vals_arr[j * N_OPS + UPSAT_OP + p] > params->phase_existence_tolerance)
              phase_presence_mult = 1.0;
            else
              phase_presence_mult = 0.0;


            if (c < NC) // mass
              value_g_u = grad_con * dt * phase_presence_mult * (mesh->poro[i] * op_vals_arr[i * N_OPS + DENS_OP + p] * op_vals_arr[i * N_OPS + UPSAT_OP + p] +
                                                                 mesh->poro[j] * op_vals_arr[j * N_OPS + DENS_OP + p] * op_vals_arr[j * N_OPS + UPSAT_OP + p]) / 2;
            else // energy
              value_g_u = grad_con * dt * phase_presence_mult * (mesh->poro[i] * op_vals_arr[i * N_OPS + UPSAT_OP + p] +
                                                                 mesh->poro[j] * op_vals_arr[j * N_OPS + UPSAT_OP + p]) / 2;

            idx = count + c * N_element + temp_num[k_count];
            value_dg_dT[idx] -= value_g_u;
          }
        }
      }

      // [4] add rock conduction
      if (THERMAL)
      {
        t_diff = op_vals_arr[j * N_OPS + TEMP_OP] - op_vals_arr[i * N_OPS + TEMP_OP];
        gamma_t_diff = tranD[conn_idx] * dt * t_diff;

          // rock heat transfers flows from cell i to j
          //RHS[i * N_VARS + NC] -= gamma_t_diff * ((1 - mesh->poro[i]) * mesh->rock_cond[i] +
          //                                        (1 - mesh->poro[j]) * mesh->rock_cond[j]) / 2;

        value_g_u = dt * t_diff * ((1 - mesh->poro[i]) * mesh->rock_cond[i] +
                                   (1 - mesh->poro[j]) * mesh->rock_cond[j]) / 2;
        idx = count + NC * N_element + temp_num[k_count];
        value_dg_dT[idx] -= value_g_u;
      }

      k_count++;

      conn_idx++;

      //set the values of non-diagonal elements to zero
      /*for (uint8_t c = 0; c < N_VARS; c++)
      {
        for (uint8_t v = 0; v < N_VARS; v++)
        {
          Jac_n[jac_idx + c * N_VARS + v] = 0;
        }
      }*/
      memset(&Jac_n[jac_idx], 0, N_VARS * N_VARS);
    }


    //// [5] finally add rock energy
    //// + rock energy (no rock compressibility included in these computations)
    //if (THERMAL)
    //{
    //  RHS[i * N_VARS + NC] += RV[i] * (op_vals_arr[i * N_OPS + TEMP_OP] - op_vals_arr_n[i * N_OPS + TEMP_OP]) * hcap[i];

    //  for (uint8_t v = 0; v < N_VARS; v++)
    //  {
    //    Jac[diag_idx + NC * N_VARS + v] += RV[i] * op_ders_arr[(i * N_OPS + TEMP_OP) * N_VARS + v] * hcap[i];
    //  } // end of fill offdiagonal part + contribute to diagonal
    //}


    if (jac_idx == diag_idx)
      jac_idx += N_VARS_SQ;

    count += N_VARS * N_element;


  } // end of loop over grid blocks



//  value_t CFL_max_local = 0;
//#ifdef _OPENMP
//#pragma omp critical
//  {
//    if (CFL_max < CFL_max_local)
//      CFL_max = CFL_max_local;
//  }
//  }
//#else
//  CFL_max = CFL_max_local;
//#endif

  for (ms_well* w : wells)
  {
    //w->add_to_jacobian(dt, X, dg_dx, RHS);

    value_t *jac_n_well_head = &(dg_dx_n_temp->get_values()[dg_dx_n_temp->get_rows_ptr()[w->well_head_idx] * n_vars * n_vars]);
    memset(jac_n_well_head, 0, 2 * N_VARS_SQ * sizeof(value_t));
    for (uint8_t idx = 0; idx < N_VARS; idx++)
    {
      jac_n_well_head[idx + idx * N_VARS] = 0;
    }
  }

  // we have to convert the csr matrix to the csr matrix with block size of 1
  // because the function "build_transpose" is only applicable for the csr matrix with the block size of 1
  // this is also required by the linear solver "linsolv_superlu<1>", as the preconditioner is not applicable to adjoint so far
  // so this might be improved in the future
  csr_matrix<1> Temp, T1, T2;
  Temp.to_nb_1(static_cast<csr_matrix<N_VARS>*>(Jacobian));
  T1.build_transpose(&Temp);

  value_t* T1_values = T1.get_values();
  index_t* T1_rows = T1.get_rows_ptr();
  index_t* T1_cols = T1.get_cols_ind();
  index_t* T1_diag = T1.get_diag_ind();


  for (index_t i = 0; i <= n_blocks * N_VARS; i++)
  {
    //ad_diag[i] = i;  //so far using superlu, it may need to be fixed if using other linear solver
    ad_rows[i] = T1_rows[i];
  }
  //ad_rows[n_blocks * N_VARS] = T1_rows[n_blocks * N_VARS];

  index_t n_value = (mesh->n_conns + mesh->n_blocks) * N_VARS * N_VARS;
  for (index_t i = 0; i < n_value; i++)
  {
    ad_values[i] = T1_values[i];
    ad_cols[i] = T1_cols[i];
  }


  T2.to_nb_1(static_cast<csr_matrix<N_VARS>*>(dg_dx_n_temp));
  //T2.build_transpose(&Temp);

  value_t* T2_values = T2.get_values();
  index_t* T2_rows = T2.get_rows_ptr();
  index_t* T2_cols = T2.get_cols_ind();
  index_t* T2_diag = T2.get_diag_ind();

  value_t* ad_values_n = dg_dx_n->get_values();
  index_t* ad_rows_n = dg_dx_n->get_rows_ptr();
  index_t* ad_cols_n = dg_dx_n->get_cols_ind();
  index_t* ad_diag_n = dg_dx_n->get_diag_ind();



  for (index_t i = 0; i <= n_blocks * N_VARS; i++)
  {
    //ad_diag_n[i] = i;  //so far using superlu, it may need to be fixed if using other linear solver
    ad_rows_n[i] = T2_rows[i];
  }
  //ad_rows_n[n_blocks * N_VARS] = T2_rows[n_blocks * N_VARS];

  n_value = (mesh->n_conns + mesh->n_blocks) * N_VARS * N_VARS;
  for (index_t i = 0; i < n_value; i++)
  {
    ad_values_n[i] = T2_values[i];
    ad_cols_n[i] = T2_cols[i];
  }


    return 0;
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
