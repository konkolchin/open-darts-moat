#include <algorithm>
#include <cmath>
#include <cstring>
#include <time.h>
#include <functional>
#include <string>
#include <iomanip>
#include <iostream>
#include <iomanip>
#include <assert.h>

#include "engine_super_gpu.hpp"
#include "engine_super_adjoint.hpp"


/**
 * @brief Reconstruct phase velocities based on input data and operators.
 *
 * This kernel (thread per cell) reconstructs the velocities of phases in a computational grid,
 * accounting for various physical parameters such as pressure differences, density,
 * gravity, and phase flux. The result is stored in `darcy_velocities`.
 *
 * @tparam NC Number of components in the fluid.
 * @tparam NP Number of phases.
 * @tparam NE Number of equations.
 * @tparam N_VARS Number of variables per block.
 * @tparam P_VAR Index of pressure variable.
 * @tparam N_OPS Number of operators.
 * @tparam FLUX_OP Index for flux operators.
 * @tparam GRAV_OP Index for gravity operators.
 * @tparam PC_OP Index for capillary pressure operators.
 * @tparam MULT_OP Index for permeability multiplier due to permeability-porosity relationship.
 * @tparam LAMBDA_OP Index for phase mobility operators.
 * @tparam WENO_FPP WENO2 fields per cell and phase.
 *
 * @param[in] n_res_blocks Number of reservoir blocks.
 * @param[in] enable_permporo Flag to activate permeability multiplier due to permeability-porosity relationship.
 * @param[in] X Array of unknowns (pressure, temperature, etc.).
 * @param[in] op_vals_arr Array of operator values.
 * @param[in] op_num Array of operator numbers per block.
 * @param[in] conn_row_offset First physical connection of every block (conn_mesh::physical_row_offset).
 * @param[in] block_p Neighbour block of every connection.
 * @param[in] tran Array of transmissibilities.
 * @param[in] grav_coef Array of gravity coefficients.
 * @param[in] velocity_appr Array of velocity approximations.
 * @param[in] velocity_offset Velocity offset per block.
 * @param[out] darcy_velocities Output array for the reconstructed Darcy velocities.
 * @param[in] molar_weights Array of molar weights for fluid components.
 * @param[in] dt Time step size.
 * @param[in] weno Device WENO2 data.
 * @param[in] weno_active Use the reconstructed phase mobility on WENO2 faces.
 */
template <uint8_t NC, uint8_t NP, uint8_t NE, uint8_t N_VARS, uint8_t P_VAR, uint16_t N_OPS, uint16_t FLUX_OP,
          uint16_t GRAV_OP, uint16_t PC_OP, uint16_t MULT_OP, uint16_t LAMBDA_OP, uint8_t WENO_FPP>
__global__ void
reconstruct_velocities(const unsigned int n_res_blocks, const bool enable_permporo,
                      value_t *X, value_t *op_vals_arr, index_t *op_num, const index_t *conn_row_offset,
                      const index_t *block_p, value_t *tran,  value_t *grav_coef, value_t *velocity_appr,
                      index_t *velocity_offset, value_t *darcy_velocities, value_t *molar_weights,
                      value_t dt, const weno_device_view weno, const bool weno_active)
{
  // mesh grid block number
  const int i = blockIdx.x * blockDim.x + threadIdx.x;

  if (i > n_res_blocks - 1)
    return;

  // space dimension
  const uint8_t ND = 3;

  index_t j, cell_conn_idx, vel_idx;
  value_t p_diff, trans_mult, avg_density, phase_p_diff;
  value_t phase_flux;
  index_t cell_conn_num = velocity_offset[i + 1] - velocity_offset[i];

  for (uint8_t p = 0; p < NP; p++)
    for (uint8_t d = 0; d < ND; d++)
      darcy_velocities[NP * ND * i + p * ND + d] = 0.0;

  cell_conn_idx = 0;
  // physical connections of block i; a self-connection and the well neighbours have no velocity coefficient
  const index_t conn_end = conn_row_offset[i + 1];
  for (index_t conn_idx = conn_row_offset[i]; conn_idx < conn_end; conn_idx++)
  {
    j = block_p[conn_idx];
    if (i == j || j >= n_res_blocks)
      continue;

    p_diff = X[j * N_VARS + P_VAR] - X[i * N_VARS + P_VAR];

    for (uint8_t p = 0; p < NP; p++)
    {
      // per-phase transmissibility multiplier: harmonic interface average of MULT_OP + p
      trans_mult = 1.;
      if (enable_permporo)
      {
        const value_t mult_i = op_vals_arr[i * N_OPS + MULT_OP + p];
        const value_t mult_j = op_vals_arr[j * N_OPS + MULT_OP + p];
        trans_mult = (mult_i + mult_j == 0) ? 0. : 2 * mult_i * mult_j / (mult_i + mult_j);
      }

      avg_density = (op_vals_arr[i * N_OPS + GRAV_OP + p] + op_vals_arr[j * N_OPS + GRAV_OP + p]) * 0.5;
      phase_p_diff = p_diff + avg_density * grav_coef[conn_idx] - op_vals_arr[j * N_OPS + PC_OP + p] + op_vals_arr[i * N_OPS + PC_OP + p];

      phase_flux = 0.0;
      const int side = phase_p_diff < 0 ? 0 : 1;
      if (weno_active && weno.face_status[side][conn_idx])
      {
        // WENO2: the reconstructed phase mobility at the face, as in the CPU engine
        value_t lambda, target_scale;
        bool bound;
        const value_t *face = weno.face_reference[side] + 3 * conn_idx;
        const value_t reference[3] = {face[0], face[1], face[2]};
        weno_face_value<NP, WENO_FPP>(weno, side == 0 ? i : j, p, WENO_GPU_LAMBDA_FIELD, reference, true, lambda,
                                      target_scale, bound);
        phase_flux = -trans_mult * tran[conn_idx] * phase_p_diff * lambda;
      }
      else if (phase_p_diff < 0)
      {
        for (uint8_t c = 0; c < NC; c++)
          phase_flux += op_vals_arr[i * N_OPS + LAMBDA_OP + p] * op_vals_arr[i * N_OPS + FLUX_OP + p * NE + c] * molar_weights[NC * op_num[i] + c];

        if (phase_flux != 0.0)
            phase_flux *= -trans_mult * tran[conn_idx] * phase_p_diff / op_vals_arr[i * N_OPS + GRAV_OP + p];
      }
      else
      {
        for (uint8_t c = 0; c < NC; c++)
          phase_flux += op_vals_arr[j * N_OPS + LAMBDA_OP + p] * op_vals_arr[j * N_OPS + FLUX_OP + p * NE + c] * molar_weights[NC * op_num[j] + c];

        if (phase_flux != 0.0)
          phase_flux *= -trans_mult * tran[conn_idx] * phase_p_diff / op_vals_arr[j * N_OPS + GRAV_OP + p];
      }

      vel_idx = ND * velocity_offset[i];
      for (uint8_t d = 0; d < ND; d++)
        darcy_velocities[NP * ND * i + p * ND + d] += velocity_appr[vel_idx + d * cell_conn_num + cell_conn_idx] * phase_flux;
    }
    cell_conn_idx++;
  }
}

/**
 * @brief Assemble the dispersion term for a phase in a computational grid.
 *
 * This kernel (thread per component*varible) computes the contribution of dispersion and diffusion terms to the
 * residual and Jacobian matrix, which is used in solving flow and transport equations.
 *
 * @tparam NC Number of components in the fluid.
 * @tparam NP Number of phases.
 * @tparam NE Number of equations.
 * @tparam N_VARS Number of variables per block.
 * @tparam N_OPS Number of operators.
 * @tparam FLUX_OP Index for flux operators.
 * @tparam GRAD_OP Index for gradient operators.
 * @tparam ENTH_OP Index for enthalpy operators.
 * @tparam THERMAL Enable or disable thermal effects.
 *
 * @param[in] n_res_blocks Number of reservoir blocks.
 * @param[in] X Array of unknowns (pressure, temperature, etc.).
 * @param[out] RHS Right-hand side array for the residual.
 * @param[in] op_vals_arr Array of operator values.
 * @param[in] op_ders_arr Array of operator derivatives.
 * @param[in] conn_row_offset First physical connection of every block (conn_mesh::physical_row_offset).
 * @param[in] block_p Neighbour block of every connection.
 * @param[in] conn_slot Block of every connection's neighbour in its row (conn_mesh::connection_jacobian_slot).
 * @param[out] Jac Output Jacobian matrix.
 * @param[in] diag_ind Array of diagonal indices in the sparse matrix.
 * @param[in] tranD Array of dispersion transmissibilities.
 * @param[in] darcy_velocities Array of Darcy velocities.
 * @param[in] dispersivity Array of phase dispersivities.
 * @param[in] op_num Array of region per block.
 * @param[in] dt Time step size.
 */
template <uint8_t NC, uint8_t NP, uint8_t NE, uint8_t N_VARS, uint16_t N_OPS, uint16_t FLUX_OP, uint16_t GRAD_OP,
          uint16_t ENTH_OP, bool THERMAL>
__global__ void
assemble_dispersion(const unsigned int n_res_blocks, value_t *X, value_t *RHS, value_t *op_vals_arr,
                    value_t *op_ders_arr, const index_t *conn_row_offset, const index_t *block_p,
                    const index_t *conn_slot, value_t *Jac, index_t *diag_ind,
                    value_t *tranD, value_t *darcy_velocities, value_t *dispersivity, index_t *op_num, value_t dt)
{
  const int i = (blockIdx.x * blockDim.x + threadIdx.x) / (NC * N_VARS);
  if (i > n_res_blocks - 1)
    return;

  const int block_pos = (blockIdx.x * blockDim.x + threadIdx.x) % (NC * N_VARS);
  const int v = block_pos % N_VARS;
  const int c = block_pos / N_VARS;

  const int N_VARS_SQ = N_VARS * N_VARS;
  const int ND = 3;
  value_t jac_diag = 0, jac_offd, rhs = 0, avg_dispersivity, avg_enthalpy, grad_con,
          vel_norm, arith_mean_dispersivity, disp, molar_density;
  value_t avg_velocity[ND];

  // index of diagonal block entry for block i in CSR values array
  index_t diag_idx = N_VARS_SQ * diag_ind[i];
  index_t vel_idx_i, vel_idx_j, j;

  // physical connections of block i between reservoir blocks
  const index_t conn_end = conn_row_offset[i + 1];
  for (index_t conn_idx = conn_row_offset[i]; conn_idx < conn_end; conn_idx++)
  {
    j = block_p[conn_idx];
    if (i == j || j >= n_res_blocks)
      continue;
    // the neighbour's block in row i
    const index_t jac_idx = N_VARS_SQ * conn_slot[conn_idx];

    // initialize offdiagonal value for current connection
    jac_offd = 0;
    for (uint8_t p = 0; p < NP; p++)
    {
      avg_enthalpy = 0.5 * (op_vals_arr[i * N_OPS + ENTH_OP + p] + op_vals_arr[j * N_OPS + ENTH_OP + p]);

      // approximate facial velocity
      vel_idx_i = ND * NP * i;
      vel_idx_j = ND * NP * j;
      for (uint8_t d = 0; d < ND; d++)
          avg_velocity[d] = 0.5 * (darcy_velocities[vel_idx_i + p * ND + d] + darcy_velocities[vel_idx_j + p * ND + d]);

      // phase molar density
      molar_density = 0.0;
      for (uint8_t k = 0; k < NC; k++)
          molar_density += (op_vals_arr[i * N_OPS + FLUX_OP + p * NE + k] + op_vals_arr[j * N_OPS + FLUX_OP + p * NE + k]) / 2;

      grad_con = op_vals_arr[j * N_OPS + GRAD_OP + p * NE + c] - op_vals_arr[i * N_OPS + GRAD_OP + p * NE + c];

      // Diffusion flows from cell i to j (high to low), use upstream quantity from cell i for compressibility and saturation (mass or energy):
      vel_norm = sqrt(avg_velocity[0] * avg_velocity[0] + avg_velocity[1] * avg_velocity[1] + avg_velocity[2] * avg_velocity[2]);

      arith_mean_dispersivity = 0.5 * (dispersivity[NP * NC * op_num[i] + p * NC + c] + dispersivity[NP * NC * op_num[j] + p * NC + c]);
      if (arith_mean_dispersivity > 0.)
          avg_dispersivity = dispersivity[NP * NC * op_num[i] + p * NC + c] * dispersivity[NP * NC * op_num[j] + p * NC + c] / arith_mean_dispersivity;
      else
          avg_dispersivity = 0.0;

      disp = dt * avg_dispersivity * tranD[conn_idx] * vel_norm * molar_density;

      if (v == 0)
      {
        rhs -= disp * grad_con;
      }

      // fraction gradient derivatives
      jac_diag += disp * op_ders_arr[(i * N_OPS + GRAD_OP + p * NE + c) * N_VARS + v];
      jac_offd -= disp * op_ders_arr[(j * N_OPS + GRAD_OP + p * NE + c) * N_VARS + v];

      // molar density derivatives
      for (uint8_t k = 0; k < NC; k++)
      {
          jac_diag += -dt * avg_dispersivity * tranD[conn_idx] * vel_norm * grad_con * op_ders_arr[(i * N_OPS + FLUX_OP + p * NE + k) * N_VARS + v] / 2;
          jac_offd += -dt * avg_dispersivity * tranD[conn_idx] * vel_norm * grad_con * op_ders_arr[(j * N_OPS + FLUX_OP + p * NE + k) * N_VARS + v] / 2;
      }

      // respective heat fluxes
      if constexpr (THERMAL)
      {
        // use atomics below because threads for all components are writing into energy balance equation
        if (v == 0)
        {
          atomicAdd(&RHS[i * N_VARS + NC], -avg_enthalpy * disp * grad_con);
        }

          // fraction gradient derivatives
          atomicAdd(&Jac[diag_idx + NC * N_VARS + v], avg_enthalpy * disp * op_ders_arr[(i * N_OPS + GRAD_OP + p * NE + c) * N_VARS + v]);
          atomicAdd(&Jac[jac_idx + NC * N_VARS + v], -avg_enthalpy * disp * op_ders_arr[(j * N_OPS + GRAD_OP + p * NE + c) * N_VARS + v]);

          // molar density derivatives
          for (uint8_t k = 0; k < NC; k++)
          {
            atomicAdd(&Jac[diag_idx + NC * N_VARS + v], -avg_enthalpy * dt * avg_dispersivity * tranD[conn_idx] * vel_norm * grad_con * op_ders_arr[(i * N_OPS + FLUX_OP + p * NE + k) * N_VARS + v] / 2);
            atomicAdd(&Jac[jac_idx + NC * N_VARS + v], -avg_enthalpy * dt * avg_dispersivity * tranD[conn_idx] * vel_norm * grad_con * op_ders_arr[(j * N_OPS + FLUX_OP + p * NE + k) * N_VARS + v] / 2);
          }

          // enhtalpy derivatives
          atomicAdd(&Jac[diag_idx + NC * N_VARS + v], -op_ders_arr[(i * N_OPS + ENTH_OP + p) * N_VARS + v] * disp * grad_con / 2);
          atomicAdd(&Jac[jac_idx + NC * N_VARS + v], -op_ders_arr[(j * N_OPS + ENTH_OP + p) * N_VARS + v] * disp * grad_con / 2);
      }
    }

    Jac[jac_idx + block_pos] += jac_offd;
  }

  Jac[diag_idx + block_pos] += jac_diag;

  if (v == 0)
  {
    RHS[i * N_VARS + c] += rhs;
  }
}

/**
 * @brief Assemble the Jacobian matrix for a set of equations with thermal effects.
 *
 * This kernel assembles the Jacobian matrix for a system of flow and transport equations
 * with potential thermal effects. It accounts for accumulation, convection, diffusion, and
 * reaction terms.
 *
 * @tparam NC Number of components in the fluid.
 * @tparam NP Number of phases.
 * @tparam NE Number of equations.
 * @tparam N_VARS Number of variables per block.
 * @tparam P_VAR Index of pressure variable.
 * @tparam T_VAR Index of temperature variable.
 * @tparam N_OPS Number of operators.
 * @tparam ACC_OP Index for accumulation operators.
 * @tparam FLUX_OP Index for flux operators.
 * @tparam DENS_OP Index for molar density operators.
 * @tparam UPSAT_OP Index for upstream saturation operators.
 * @tparam GRAD_OP Index for gradient operators.
 * @tparam KIN_OP Index for kinetic operators.
 * @tparam GRAV_OP Index for gravity operators.
 * @tparam PC_OP Index for capillary pressure operators.
 * @tparam MULT_OP Index for permeability multiplier due to permeability-porosity relationship.
 * @tparam LAMBDA_OP Index for phase mobility operators.
 * @tparam SAT_OP Index for phase saturation operator.
 * @tparam ENTH_OP Index for enthalpy operators.
 * @tparam TEMP_OP Index for temperature operators.
 * @tparam PRES_OP Index for pressure operators.
 * @tparam THERMAL Enable or disable thermal effects.
 * @tparam WENO WENO2 transport: the values are then accumulated into a cleared matrix. The SPU instantiation
 *         contains no reconstruction code and needs fewer registers.
 *
 * @param[in] n_blocks Total number of blocks.
 * @param[in] n_res_blocks Number of reservoir blocks.
 * @param[in] enable_permporo Flag to activate permeability multiplier due to permeability-porosity relationship.
 * @param[in] phase_existence_tolerance Tolerance value for phase existence.
 * @param[in] dt Time step size.
 * @param[in] X Array of unknowns.
 * @param[out] RHS Right-hand side residual array.
 * @param[out] Jac Output Jacobian matrix.
 * @param[in] diag_ind Diagonal indices in the sparse matrix.
 * @param[in] op_vals_arr Operator values at the current timestep.
 * @param[in] op_vals_arr_n Operator values at the previous timestep.
 * @param[in] op_ders_arr Operator derivatives array.
 * @param[in] tran Transmissibility array.
 * @param[in] tranD Diffusion transmissibility array.
 * @param[in] hcap Array of heat capacities.
 * @param[in] rock_cond Array of rock conductivities.
 * @param[in] poro Array of porosity values.
 * @param[in] PV Pore volume array.
 * @param[in] RV Rock volume array.
 * @param[in] grav_coef Array of gravity coefficients.
 * @param[in] kin_fac Kinetic factor array.
 * @param[in] cell_spe Specific potential energy of every block.
 * @param[in] grad_active Two flags (grad_operators_active_kernel): a gradient operator or its derivative is non-zero
 *            in a mass row [0] or in the energy row [1] of some reservoir block.
 * @param[in] conn_row_offset First physical connection of every block (conn_mesh::physical_row_offset).
 * @param[in] block_p Neighbour block of every connection.
 * @param[in] conn_slot Block of every connection's neighbour in its row (conn_mesh::connection_jacobian_slot).
 * @param[in] weno Device WENO2 data and fallback counters.
 * @param[out] cfl_max_bits Largest CFL number of the assembly, as the bits of a non-negative double.
 */
/**
 * @brief Sets flags[0] (flags[1]) when any reservoir block has a non-zero gradient (chi) operator or chi derivative
 *        in a mass row (in the energy row). The diffusion/conduction block of the assembly is an exact zero for the
 *        rows whose flag stays clear, because chi or its derivative multiplies every term of it.
 *        One thread per block, one atomic per warp; flags must be zeroed by the caller.
 */
template <uint8_t NC, uint8_t NP, uint8_t NE, uint8_t N_VARS, uint16_t N_OPS, uint16_t GRAD_OP>
__global__ void
grad_operators_active_kernel(const unsigned int n_res_blocks, const value_t *op_vals_arr, const value_t *op_ders_arr,
                             int *flags)
{
  const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
  // sticky flags: a row found active once keeps the full assembly path and is not scanned again
  const bool scan_mass = flags[0] == 0, scan_energy = (NE > NC) && flags[1] == 0;
  if (!scan_mass && !scan_energy)
    return;
  int mass = 0, energy = 0;
  if (i < n_res_blocks)
  {
    for (uint8_t p = 0; p < NP; p++)
    {
      for (uint8_t c = 0; c < NE; c++)
      {
        if (c < NC ? !scan_mass : !scan_energy)
          continue;
        const index_t op = i * N_OPS + GRAD_OP + p * NE + c;
        int nz = op_vals_arr[op] != 0.0;
        for (uint8_t v = 0; v < N_VARS; v++)
          nz |= op_ders_arr[op * N_VARS + v] != 0.0;
        if (c < NC)
          mass |= nz;
        else
          energy |= nz;
      }
    }
  }
  mass = __any_sync(0xffffffffu, mass);
  energy = __any_sync(0xffffffffu, energy);
  if ((threadIdx.x & 31) == 0)
  {
    if (mass)
      atomicOr(&flags[0], 1);
    if (energy)
      atomicOr(&flags[1], 1);
  }
}

template <uint8_t NC, uint8_t NP, uint8_t NE, uint8_t N_VARS, uint8_t P_VAR, uint8_t T_VAR, uint16_t N_OPS,
          uint16_t ACC_OP, uint16_t FLUX_OP, uint16_t DENS_OP, uint16_t UPSAT_OP, uint16_t GRAD_OP, uint16_t KIN_OP, uint16_t GRAV_OP,
          uint16_t PC_OP, uint16_t MULT_OP, uint16_t LAMBDA_OP, uint16_t SAT_OP, uint16_t ENTH_OP, uint16_t TEMP_OP, uint16_t PRES_OP,
          bool THERMAL, bool WENO>
__global__ void
assemble_jacobian_array_kernel(const unsigned int n_blocks, const unsigned int n_res_blocks, const bool enable_permporo,
                               value_t phase_existence_tolerance,
                               value_t dt, value_t *X, value_t *RHS,
                               value_t *Jac, index_t *diag_ind,
                               value_t *op_vals_arr, value_t *op_vals_arr_n, value_t *op_ders_arr,
                               value_t *tran, value_t *tranD, value_t *hcap, value_t *rock_cond, value_t *poro,
                               value_t *PV, value_t *RV, value_t *grav_coef, value_t *kin_fac, value_t *cell_spe,
                               const int *grad_active, const index_t *conn_row_offset, const index_t *block_p,
                               const index_t *conn_slot, const weno_device_view weno,
                               unsigned long long *cfl_max_bits)
{
  // Each matrix block row is processed by N_VARS * N_VARS threads
  // Memory access is coalesced for most data, while communications minimized

  const int N_VARS_SQ = N_VARS * N_VARS;

  // mesh grid block number
  const int i = (blockIdx.x * blockDim.x + threadIdx.x) / N_VARS_SQ;
  // Each thread is pinned to specific position in matrix block
  // and evaluates diagonal and all offdiagonal Jacobian entries at that position for the block row i
  // if the block position corresponds to the first column of the block (v==0, see below),
  // that thread also evaluates RHS value for equation c of the the block row i.
  const int block_pos = (blockIdx.x * blockDim.x + threadIdx.x) % N_VARS_SQ;
  // v (variable) is the column of that position
  const int v = block_pos % N_VARS;
  // c (component, but it is outdated notation- better to use e, equation) is the row of that position
  const int c = block_pos / N_VARS;

  if (i > n_blocks - 1)
    return;

  // local value of jacobian diagonal block value at block_pos
  // gets contributions in the loop over connections and is written to global memory at the end
  value_t jac_diag = 0;
  // local value of RHS according to c
  // gets contributions in the loop over connections and is written to global memory at the end
  value_t rhs = 0;
  // local value of jacobian offdiagonal block value at block_pos
  // is evaluated and written to global memory during each iteration of the loop over connections
  value_t jac_offd;

  index_t j;
  value_t p_diff, t_diff, gamma_t_i, gamma_t_j, mult_i, mult_j;

  // the diffusion/conduction block [3] of this row is an exact zero unless a gradient operator is present in the
  // mass rows (mass rows, and the energy row through the fickian energy advection) or in the energy row
  const bool grad_mass_active = grad_active[0] != 0;
  const bool row_grad_active = (c < NC) ? grad_mass_active : (grad_mass_active || grad_active[1] != 0);

  // [1] fill diagonal part for both mass (and energy equations if needed, only fluid energy is involved here)
  if (v == 0)
  {
    rhs = PV[i] * (op_vals_arr[i * N_OPS + ACC_OP + c] - op_vals_arr_n[i * N_OPS + ACC_OP + c]); // acc operators only

    // Add reaction term to diagonal of reservoir cells (here the volume is pore volume or block volume):
    if (i < n_res_blocks)
      rhs += (PV[i] + RV[i]) * dt * op_vals_arr[i * N_OPS + KIN_OP + c] * kin_fac[i]; // kinetics

    // Add potential energy accumulation
    if (THERMAL && c == (NE - 1))
    {
        value_t sat_dens_sum = 0.;
        for (uint8_t p = 0; p < NP; p++)
        {
            sat_dens_sum += op_vals_arr[i * N_OPS + SAT_OP + p] * op_vals_arr[i * N_OPS + GRAV_OP + p]
                            - op_vals_arr_n[i * N_OPS + SAT_OP + p] * op_vals_arr_n[i * N_OPS + GRAV_OP + p];
        }
        rhs += PV[i] * cell_spe[i] * sat_dens_sum;
    }
  }

  jac_diag = PV[i] * op_ders_arr[(i * N_OPS + ACC_OP + c) * N_VARS + v]; // der of accumulation term

  // Include derivatives for reaction term if part of reservoir cells:
  if (i < n_res_blocks)
  {
    jac_diag += (PV[i] + RV[i]) * dt * op_ders_arr[(i * N_OPS + KIN_OP + c) * N_VARS + v] * kin_fac[i]; // derivative kinetics
  }

  // Include derivatives for potential energy term
  if (THERMAL && c == (NE - 1))
  {
      value_t sat_dens_der_sum = 0.;
      for (uint8_t p = 0; p < NP; p++)
      {
          sat_dens_der_sum += op_ders_arr[(i * N_OPS + SAT_OP + p) * N_VARS + v] * op_vals_arr[i * N_OPS + GRAV_OP + p]
                              + op_vals_arr[i * N_OPS + SAT_OP + p] * op_ders_arr[(i * N_OPS + GRAV_OP + p) * N_VARS + v];
      }
      jac_diag += PV[i] * cell_spe[i] * sat_dens_der_sum; // der of potential energy accumulation term
  }

  // if thermal is enabled, full up the last equation
  if (THERMAL && c == (NE - 1))
  {
    if (v == 0)
    {
      rhs += RV[i] * (op_vals_arr[i * N_OPS + TEMP_OP] - op_vals_arr_n[i * N_OPS + TEMP_OP]) * hcap[i];
    }

    jac_diag += RV[i] * op_ders_arr[(i * N_OPS + TEMP_OP) * N_VARS + v] * hcap[i];
  }

  // CFL of the flow equations (owners: v == 0, c < NC), over the rows without a well neighbour
  bool connected_with_well = false;
  value_t cfl_in = 0, cfl_out = 0;

  // fill offdiagonal part + contribute to diagonal: the physical connections of block i; conn_idx indexes
  // the connection data and conn_slot[conn_idx] is the neighbour's block in row i. The bound is read once: the
  // compiler cannot tell that the stores to Jac leave it unchanged.
  const index_t conn_end = conn_row_offset[i + 1];
  for (index_t conn_idx = conn_row_offset[i]; conn_idx < conn_end; conn_idx++)
  {
    j = block_p[conn_idx];
    // a self-connection has no off-diagonal block
    if (i == j)
      continue;
    if (j >= n_res_blocks)
      connected_with_well = true;

    // initialize offdiagonal value for current connection
    jac_offd = 0;

    p_diff = X[j * N_VARS + P_VAR] - X[i * N_VARS + P_VAR];

    // [2] fill offdiagonal part + contribute to diagonal, only fluid part is considered in energy equation
    for (uint8_t p = 0; p < NP; p++)
    { // loop over number of phases for convective operator

      // per-phase transmissibility multiplier: harmonic interface average of MULT_OP + p
      value_t trans_mult = 1;
      value_t trans_mult_der_i = 0;
      value_t trans_mult_der_j = 0;
      if (enable_permporo && (i < n_res_blocks && j < n_res_blocks))
      {
        mult_i = op_vals_arr[i * N_OPS + MULT_OP + p];
        mult_j = op_vals_arr[j * N_OPS + MULT_OP + p];
        // a phase blocked on both sides carries no flux; 0/0 would give NaN
        if (mult_i + mult_j == 0)
          trans_mult = 0;
        else
        {
          trans_mult = 2 * mult_i * mult_j / (mult_i + mult_j);
          value_t mult_sum_sq = (mult_i + mult_j) * (mult_i + mult_j);
          trans_mult_der_i = 2 * mult_j * mult_j / mult_sum_sq * op_ders_arr[(i * N_OPS + MULT_OP + p) * N_VARS + v];
          trans_mult_der_j = 2 * mult_i * mult_i / mult_sum_sq * op_ders_arr[(j * N_OPS + MULT_OP + p) * N_VARS + v];
        }
      }

      // calculate gravity term for phase p
      value_t avg_density = (op_vals_arr[i * N_OPS + GRAV_OP + p] + op_vals_arr[j * N_OPS + GRAV_OP + p]) / 2;

      // p = 1 means oil phase, it's reference phase. pw=po-pcow, pg=po-(-pcog).
      value_t phase_p_diff = p_diff + avg_density * grav_coef[conn_idx] - op_vals_arr[j * N_OPS + PC_OP + p] + op_vals_arr[i * N_OPS + PC_OP + p];

      // calculate partial derivatives for gravity and capillary terms
      value_t grav_pc_der_i;
      value_t grav_pc_der_j;

      grav_pc_der_i = (op_ders_arr[(i * N_OPS + GRAV_OP + p) * N_VARS + v]) * grav_coef[conn_idx] / 2 + op_ders_arr[(i * N_OPS + PC_OP + p) * N_VARS + v];
      grav_pc_der_j = (op_ders_arr[(j * N_OPS + GRAV_OP + p) * N_VARS + v]) * grav_coef[conn_idx] / 2 - op_ders_arr[(j * N_OPS + PC_OP + p) * N_VARS + v];

      // WENO2 replaces the upstream transport coefficients of this phase on eligible reservoir faces. The
      // two-point phase potential still selects the upstream (target) side and multiplies the face value.
      if (WENO && i < n_res_blocks && j < n_res_blocks)
      {
        const int side = phase_p_diff < 0 ? 0 : 1;
        const index_t target = side == 0 ? i : j;
        if (weno.face_status[side][conn_idx])
        {
          constexpr uint8_t FPP = 1 + NE + (THERMAL ? 1 : 0);
          const value_t *face = weno.face_reference[side] + 3 * conn_idx;
          const value_t reference[3] = {face[0], face[1], face[2]};
          const index_t *slots = weno.dependency_slot[side] + weno.dependency_offset[side][conn_idx];
          value_t q, target_scale;
          bool bound;
          // the mobility is reconstructed here only to count its fallbacks, as on the CPU; reconstruct_velocities
          // reconstructs it again for the velocities
          if (c == 0 && v == 0)
          {
            weno_face_value<NP, FPP>(weno, target, p, WENO_GPU_LAMBDA_FIELD, reference, true, q, target_scale, bound);
            if (bound)
              atomicAdd(&weno.counters[0], 1ull);
          }
          int kind = weno_face_value<NP, FPP>(weno, target, p, WENO_GPU_FLUX_FIELD + c, reference, c < NC, q,
                                              target_scale, bound);
          if (bound && v == 0)
            atomicAdd(&weno.counters[0], 1ull);
          const value_t multiplier = dt * tran[conn_idx] * trans_mult * phase_p_diff;
          if (v == 0)
          {
            rhs -= multiplier * q;
            if (c < NC)
            {
              if (side == 0)
                cfl_out = __fma_rn(-multiplier, q, cfl_out);
              else
                cfl_in = __fma_rn(multiplier, q, cfl_in);
            }
          }
          weno_scatter<NP, FPP, N_VARS>(weno, target, p, WENO_GPU_FLUX_FIELD + c, reference, slots, kind,
                                        target_scale, -multiplier, c, v, Jac);
          // derivatives of the multiplier: phase potential and permeability multiplier of both blocks
          const value_t phase_p_diff_der_i = grav_pc_der_i - (v == P_VAR ? 1.0 : 0.0);
          const value_t phase_p_diff_der_j = grav_pc_der_j + (v == P_VAR ? 1.0 : 0.0);
          jac_diag -= dt * tran[conn_idx] * (trans_mult_der_i * phase_p_diff + trans_mult * phase_p_diff_der_i) * q;
          jac_offd -= dt * tran[conn_idx] * (trans_mult_der_j * phase_p_diff + trans_mult * phase_p_diff_der_j) * q;
          if (THERMAL && c == NE - 1)
          {
            // potential energy carried with the phase: the reconstructed lambda * rho
            kind = weno_face_value<NP, FPP>(weno, target, p, WENO_GPU_FLUX_FIELD + NE, reference, true, q,
                                            target_scale, bound);
            if (bound && v == 0)
              atomicAdd(&weno.counters[0], 1ull);
            const value_t potential_multiplier = dt * tran[conn_idx] * phase_p_diff * cell_spe[target];
            if (v == 0)
              rhs -= potential_multiplier * q;
            weno_scatter<NP, FPP, N_VARS>(weno, target, p, WENO_GPU_FLUX_FIELD + NE, reference, slots, kind,
                                          target_scale, -potential_multiplier, c, v, Jac);
            jac_diag -= dt * tran[conn_idx] * cell_spe[target] * phase_p_diff_der_i * q;
            jac_offd -= dt * tran[conn_idx] * cell_spe[target] * phase_p_diff_der_j * q;
          }
          continue;
        }
        if (c == 0 && v == 0)
          atomicAdd(&weno.counters[1], 1ull);
      }

      if (phase_p_diff < 0)
      {
        // calculate phase volumetric rate
        value_t phase_volumetric_rate = tran[conn_idx] * op_vals_arr[i * N_OPS + LAMBDA_OP + p] * phase_p_diff;

        // calculate partial derivatives for phase volumetric rates
        value_t phase_vol_rate_der_i = tran[conn_idx] * (op_ders_arr[(i * N_OPS + LAMBDA_OP + p) * N_VARS + v] * phase_p_diff + op_vals_arr[i * N_OPS + LAMBDA_OP + p] * grav_pc_der_i);
        value_t phase_vol_rate_der_j = tran[conn_idx] * op_vals_arr[i * N_OPS + LAMBDA_OP + p] * grav_pc_der_j;

        // mass and energy outflow with effect of gravity and capillarity
        value_t c_flux_coef = trans_mult * op_vals_arr[i * N_OPS + FLUX_OP + p * NE + c] * dt;
        if (v == 0)
        {
          rhs -= phase_volumetric_rate * c_flux_coef;
          // fused: a plain product here would be shared with the residual update above and unfuse it
          if (c < NC)
            cfl_out = __fma_rn(-phase_volumetric_rate, c_flux_coef, cfl_out);

          // Add potential energy flux
          if (THERMAL && c == (NE - 1))
          {
              rhs -= dt * phase_volumetric_rate * op_vals_arr[i * N_OPS + GRAV_OP + p] * cell_spe[i];
          }

          jac_offd -= c_flux_coef * tran[conn_idx] * op_vals_arr[i * N_OPS + LAMBDA_OP + p];
          jac_diag += c_flux_coef * tran[conn_idx] * op_vals_arr[i * N_OPS + LAMBDA_OP + p];
        }
        jac_diag -= (phase_volumetric_rate * trans_mult * op_ders_arr[(i * N_OPS + FLUX_OP + p * NE + c) * N_VARS + v] * dt +
                     phase_volumetric_rate * trans_mult_der_i * op_vals_arr[i * N_OPS + FLUX_OP + p * NE + c] * dt);
        // the harmonic trans_mult depends on the downstream cell j as well
        jac_offd -= phase_volumetric_rate * trans_mult_der_j * op_vals_arr[i * N_OPS + FLUX_OP + p * NE + c] * dt;
        jac_diag -= phase_vol_rate_der_i * trans_mult * op_vals_arr[i * N_OPS + FLUX_OP + p * NE + c] * dt;
        jac_offd -= phase_vol_rate_der_j * trans_mult * op_vals_arr[i * N_OPS + FLUX_OP + p * NE + c] * dt;

        if (THERMAL && c == (NE - 1))
        {
            jac_diag -= dt * (phase_vol_rate_der_i * op_vals_arr[i * N_OPS + GRAV_OP + p] + phase_volumetric_rate * op_ders_arr[(i * N_OPS + GRAV_OP + p) * N_VARS + v]) * cell_spe[i];
            jac_offd -= dt * phase_vol_rate_der_j * op_vals_arr[i * N_OPS + GRAV_OP + p] * cell_spe[i];

            if (v == 0)
            {
                jac_diag += dt * tran[conn_idx] * op_vals_arr[i * N_OPS + LAMBDA_OP + p] * op_vals_arr[i * N_OPS + GRAV_OP + p] * cell_spe[i];
                jac_offd -= dt * tran[conn_idx] * op_vals_arr[i * N_OPS + LAMBDA_OP + p] * op_vals_arr[i * N_OPS + GRAV_OP + p] * cell_spe[i];
            }
        }
      }
      else
      {
        // calculate phase volumetric rate
        value_t phase_volumetric_rate = tran[conn_idx] * op_vals_arr[j * N_OPS + LAMBDA_OP + p] * phase_p_diff;

        // calculate partial derivatives for phase volumetric rates
        value_t phase_vol_rate_der_i = tran[conn_idx] * op_vals_arr[j * N_OPS + LAMBDA_OP + p] * grav_pc_der_i;
        value_t phase_vol_rate_der_j = tran[conn_idx] * (op_ders_arr[(j * N_OPS + LAMBDA_OP + p) * N_VARS + v] * phase_p_diff + op_vals_arr[j * N_OPS + LAMBDA_OP + p] * grav_pc_der_j);

        // mass and energy inflow with effect of gravity and capillarity
        value_t c_flux_coef = trans_mult * op_vals_arr[j * N_OPS + FLUX_OP + p * NE + c] * dt;
        if (v == 0)
        {
          rhs -= phase_volumetric_rate * c_flux_coef;
          if (c < NC)
            cfl_in = __fma_rn(phase_volumetric_rate, c_flux_coef, cfl_in);

          // Add potential energy flux
          if (THERMAL && c == (NE - 1))
          {
              rhs -= dt * phase_volumetric_rate * op_vals_arr[j * N_OPS + GRAV_OP + p] * cell_spe[j];
          }

          jac_diag += c_flux_coef * tran[conn_idx] * op_vals_arr[j * N_OPS + LAMBDA_OP + p];
          jac_offd -= c_flux_coef * tran[conn_idx] * op_vals_arr[j * N_OPS + LAMBDA_OP + p];
        }
        jac_offd -= (phase_volumetric_rate * trans_mult * op_ders_arr[(j * N_OPS + FLUX_OP + p * NE + c) * N_VARS + v] * dt +
                     phase_volumetric_rate * trans_mult_der_j * op_vals_arr[j * N_OPS + FLUX_OP + p * NE + c] * dt);
        // the harmonic trans_mult depends on the downstream cell i as well
        jac_diag -= phase_volumetric_rate * trans_mult_der_i * op_vals_arr[j * N_OPS + FLUX_OP + p * NE + c] * dt;
        jac_diag -= phase_vol_rate_der_i * trans_mult * op_vals_arr[j * N_OPS + FLUX_OP + p * NE + c] * dt;
        jac_offd -= phase_vol_rate_der_j * trans_mult * op_vals_arr[j * N_OPS + FLUX_OP + p * NE + c] * dt;

        if (THERMAL && c == (NE - 1))
        {
            jac_diag -= dt * phase_vol_rate_der_i * op_vals_arr[j * N_OPS + GRAV_OP + p] * cell_spe[j];
            jac_offd -= dt * (phase_vol_rate_der_j * op_vals_arr[j * N_OPS + GRAV_OP + p] + phase_volumetric_rate * op_ders_arr[(j * N_OPS + GRAV_OP + p) * N_VARS + v]) * cell_spe[j];

            if (v == 0)
            {
                jac_diag += dt * tran[conn_idx] * op_vals_arr[j * N_OPS + LAMBDA_OP + p] * op_vals_arr[j * N_OPS + GRAV_OP + p] * cell_spe[j];
                jac_offd -= dt * tran[conn_idx] * op_vals_arr[j * N_OPS + LAMBDA_OP + p] * op_vals_arr[j * N_OPS + GRAV_OP + p] * cell_spe[j];
            }
        }
      }
    } // end of loop over number of phases for convective operator with gravity and capillarity

    // [3] Additional diffusion code here:   (phi_p * S_p) * (rho_p * D_cp * Delta_x_cp)  or (phi_p * S_p) * (kappa_p * Delta_T)
    // Only if block connection is between reservoir and reservoir cells!
    // Every term below multiplies tranD[conn_idx], so a zero diffusive
    // transmissibility contributes exact zeros -- skip the ~40% of loop load
    // requests this block otherwise costs on diffusion-free models.
    if (i < n_res_blocks && j < n_res_blocks && tranD[conn_idx] != 0 && row_grad_active)
    {
      // Add diffusion term to the residual:
      for (uint8_t p = 0; p < NP; p++)
      {
        value_t grad_con = op_vals_arr[j * N_OPS + GRAD_OP + p * NE + c] - op_vals_arr[i * N_OPS + GRAD_OP + p * NE + c];

        // nothing diffuses through a phase that is absent on either side of the connection
        if (!(op_vals_arr[i * N_OPS + UPSAT_OP + p] * op_vals_arr[j * N_OPS + UPSAT_OP + p] > phase_existence_tolerance))
          continue;

        value_t diff_mob_ups_m = 0.0;
        if (c < NC)
        {
          //// molecular diffusion
          diff_mob_ups_m = dt * tranD[conn_idx] * (poro[i] * op_vals_arr[i * N_OPS + DENS_OP + p] * op_vals_arr[i * N_OPS + UPSAT_OP + p] +
                                                   poro[j] * op_vals_arr[j * N_OPS + DENS_OP + p] * op_vals_arr[j * N_OPS + UPSAT_OP + p]) / 2;
          // w.r.t. mole fraction's gradient
          jac_diag += diff_mob_ups_m * op_ders_arr[(i * N_OPS + GRAD_OP + p * NE + c) * N_VARS + v];
          jac_offd -= diff_mob_ups_m * op_ders_arr[(j * N_OPS + GRAD_OP + p * NE + c) * N_VARS + v];
          // w.r.t. saturation & rock compressibility
          jac_diag -= grad_con * dt * tranD[conn_idx] * poro[i] * op_vals_arr[i * N_OPS + DENS_OP + p] * op_ders_arr[(i * N_OPS + UPSAT_OP + p) * N_VARS + v] / 2;
          jac_offd -= grad_con * dt * tranD[conn_idx] * poro[j] * op_vals_arr[j * N_OPS + DENS_OP + p] * op_ders_arr[(j * N_OPS + UPSAT_OP + p) * N_VARS + v] / 2;
          // w.r.t. density
          jac_diag -= grad_con * dt * tranD[conn_idx] * poro[i] * op_ders_arr[(i * N_OPS + DENS_OP + p) * N_VARS + v] * op_vals_arr[i * N_OPS + UPSAT_OP + p] / 2;
          jac_offd -= grad_con * dt * tranD[conn_idx] * poro[j] * op_ders_arr[(j * N_OPS + DENS_OP + p) * N_VARS + v] * op_vals_arr[j * N_OPS + UPSAT_OP + p] / 2;
        }
        else
        {
          //// heat conduction in fluid
          diff_mob_ups_m = dt * tranD[conn_idx] * (poro[i] * op_vals_arr[i * N_OPS + UPSAT_OP + p] +
                                                   poro[j] * op_vals_arr[j * N_OPS + UPSAT_OP + p]) / 2;
          // w.r.t. mole fraction's gradient
          jac_diag += diff_mob_ups_m * op_ders_arr[(i * N_OPS + GRAD_OP + p * NE + c) * N_VARS + v];
          jac_offd -= diff_mob_ups_m * op_ders_arr[(j * N_OPS + GRAD_OP + p * NE + c) * N_VARS + v];
          // w.r.t. saturation & rock compressibility
          jac_diag -= grad_con * dt * tranD[conn_idx] * poro[i] * op_ders_arr[(i * N_OPS + UPSAT_OP + p) * N_VARS + v] * 0.5;
          jac_offd -= grad_con * dt * tranD[conn_idx] * poro[j] * op_ders_arr[(j * N_OPS + UPSAT_OP + p) * N_VARS + v] * 0.5;
        }

        if (v == 0)
        {
          rhs -= diff_mob_ups_m * grad_con; // diffusion term
        }

        // advection of energy together with fickian transport
        if constexpr (THERMAL)
        {
          if (c == NE - 1 && grad_mass_active)
          {
            // only the gradient operator depends on the component: sum it (and its derivatives) over the components
            value_t grad_con_sum = 0, grad_der_i = 0, grad_der_j = 0;
            for (uint8_t k = 0; k < NC; k++)
            {
              grad_con_sum += op_vals_arr[j * N_OPS + GRAD_OP + p * NE + k] - op_vals_arr[i * N_OPS + GRAD_OP + p * NE + k];
              grad_der_i += op_ders_arr[(i * N_OPS + GRAD_OP + p * NE + k) * N_VARS + v];
              grad_der_j += op_ders_arr[(j * N_OPS + GRAD_OP + p * NE + k) * N_VARS + v];
            }
            value_t avg_enthalpy = (op_vals_arr[i * N_OPS + ENTH_OP + p] + op_vals_arr[j * N_OPS + ENTH_OP + p]) * 0.5;
            // mobility of molecular diffusion (the one of the component rows) and its derivatives w.r.t. saturation,
            // rock compressibility and density
            value_t diff_coef = dt * tranD[conn_idx] * 0.5;
            value_t diff_mob_c = diff_coef * (poro[i] * op_vals_arr[i * N_OPS + DENS_OP + p] * op_vals_arr[i * N_OPS + UPSAT_OP + p] +
                                              poro[j] * op_vals_arr[j * N_OPS + DENS_OP + p] * op_vals_arr[j * N_OPS + UPSAT_OP + p]);
            value_t diff_mob_der_i = diff_coef * poro[i] * (op_vals_arr[i * N_OPS + DENS_OP + p] * op_ders_arr[(i * N_OPS + UPSAT_OP + p) * N_VARS + v] +
                                                            op_ders_arr[(i * N_OPS + DENS_OP + p) * N_VARS + v] * op_vals_arr[i * N_OPS + UPSAT_OP + p]);
            value_t diff_mob_der_j = diff_coef * poro[j] * (op_vals_arr[j * N_OPS + DENS_OP + p] * op_ders_arr[(j * N_OPS + UPSAT_OP + p) * N_VARS + v] +
                                                            op_ders_arr[(j * N_OPS + DENS_OP + p) * N_VARS + v] * op_vals_arr[j * N_OPS + UPSAT_OP + p]);
            if (v == 0)
            {
              rhs -= avg_enthalpy * diff_mob_c * grad_con_sum;
            }
            // w.r.t. mole fraction's gradient, the mobility and enthalpy
            jac_diag += avg_enthalpy * (diff_mob_c * grad_der_i - diff_mob_der_i * grad_con_sum) -
                        op_ders_arr[(i * N_OPS + ENTH_OP + p) * N_VARS + v] * diff_mob_c * grad_con_sum * 0.5;
            jac_offd -= avg_enthalpy * (diff_mob_c * grad_der_j + diff_mob_der_j * grad_con_sum) +
                        op_ders_arr[(j * N_OPS + ENTH_OP + p) * N_VARS + v] * diff_mob_c * grad_con_sum * 0.5;
          }
        }
      }
    }

    // [4] add rock conduction
    // if thermal is enabled, full up the last equation
    if (THERMAL && (c == NE - 1))
    {
      t_diff = op_vals_arr[j * N_OPS + TEMP_OP] - op_vals_arr[i * N_OPS + TEMP_OP];
      gamma_t_i = tranD[conn_idx] * dt * (1 - poro[i]) * rock_cond[i];
      gamma_t_j = tranD[conn_idx] * dt * (1 - poro[j]) * rock_cond[j];

      // rock heat transfers flows from cell i to j
      rhs -= t_diff * (gamma_t_i + gamma_t_j) / 2;
      // rock heat transfers derivative w.r.t. thread-own column v of the block
      jac_offd -= op_ders_arr[(j * N_OPS + TEMP_OP) * N_VARS + v] * (gamma_t_i + gamma_t_j) / 2;
      jac_diag += op_ders_arr[(i * N_OPS + TEMP_OP) * N_VARS + v] * (gamma_t_i + gamma_t_j) / 2;
    }
    // write down offdiag value; with WENO2 the block may already hold reconstruction derivatives
    if (WENO)
      Jac[conn_slot[conn_idx] * N_VARS_SQ + block_pos] += jac_offd;
    else
      Jac[conn_slot[conn_idx] * N_VARS_SQ + block_pos] = jac_offd;
  }
  // index of diagonal block entry for block i
  index_t diag_idx = N_VARS_SQ * diag_ind[i];
  // write down diag value and RHS
  if (WENO)
    Jac[diag_idx + block_pos] += jac_diag;
  else
    Jac[diag_idx + block_pos] = jac_diag;

  if (v == 0)
  {
    RHS[i * N_VARS + c] = rhs;
    // CFL of this flow equation; the step length is part of the fluxes
    if (c < NC && i < n_res_blocks && !connected_with_well)
    {
      const value_t denominator = PV[i] * op_vals_arr[i * N_OPS + ACC_OP + c];
      if (denominator != 0.0)
        atomic_max_positive(cfl_max_bits, fmax(cfl_in / denominator, cfl_out / denominator));
    }
  }
};

/**
 * @brief Device port of the host adjoint assembly (super_engine_adjoint.hpp,
 *        super_engine_adjoint_assembly_host_loops).
 *
 * One thread per grid block row i. Each thread fills, for its block:
 *   - the DIAGONAL block of dg/dx^n (= dg_dx_n_temp) with the accumulation +
 *     kinetics derivatives (all off-diagonal blocks are left zero, so the
 *     caller must cudaMemset the whole dg_dx_n values buffer to 0 first);
 *   - the scalar values of dg/dT (= dg_dT_general) for its connections
 *     (the caller must cudaMemset that buffer to 0 first; the kernel
 *     accumulates with -=).
 *
 * The write layout, the connection ordering (temp_num = rank of a connection's
 * one-way / interface index among the block's connections), the upwinding, the
 * GRAD operator indexing (c*NP+p -- deliberately as in the host adjoint, NOT
 * the forward kernel's p*NE+c), and the term/accumulation ORDER (convective
 * p,c -> diffusion c,p -> rock conduction) are reproduced exactly so the
 * result matches the host reference. No atomics are needed: every thread
 * writes a disjoint region of both output buffers.
 *
 * THERMAL caveat (pre-existing, shared with the host reference): for THERMAL
 * models the energy-equation (c == NC) rows of BOTH dg/dx^n and dg/dT here
 * reproduce the host adjoint (super_engine_adjoint_assembly_host_loops)
 * verbatim, which omits several energy terms the forward Jacobian carries
 * (rock- and potential-energy accumulation derivatives on the dg/dx^n
 * diagonal; the potential-energy convective flux and the fickian-enthalpy
 * advection on dg/dT). This is a limitation of the host adjoint reference, not
 * of the port -- device and host agree bit-for-modulo-FMA. Completing the
 * thermal adjoint must be done in the host reference and this kernel together
 * (so device == host is preserved); see docs/GPU_ADJOINT_CPRA_PLAN.md.
 */
template <uint8_t NC, uint8_t NP, uint8_t NE, uint8_t N_VARS, uint8_t P_VAR, uint8_t N_OPS,
          uint8_t ACC_OP, uint8_t FLUX_OP, uint8_t DENS_OP, uint8_t UPSAT_OP, uint8_t GRAD_OP, uint8_t KIN_OP,
          uint8_t GRAV_OP, uint8_t PC_OP, uint8_t MULT_OP, uint8_t LAMBDA_OP, uint8_t TEMP_OP, bool THERMAL>
__global__ void
adjoint_gradient_assembly_kernel(const unsigned int n_blocks, const unsigned int n_res_blocks,
                                 const bool enable_permporo, value_t phase_existence_tolerance, value_t dt,
                                 value_t *X, index_t *rows, index_t *cols, index_t *diag_ind,
                                 index_t *conn_index_to_one_way,
                                 value_t *op_vals_arr, value_t *op_ders_arr,
                                 value_t *tran, value_t *tranD, value_t *poro, value_t *rock_cond,
                                 value_t *PV, value_t *RV, value_t *grav_coef, value_t *kin_fac,
                                 value_t *Jac_n, value_t *value_dg_dT)
{
  const int N_VARS_SQ = N_VARS * N_VARS;
  const index_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i > n_blocks - 1)
    return;

  // [1] diagonal block of dg/dx^n (accumulation + kinetics derivatives).
  // Off-diagonal blocks are left at their memset-0 value by the caller.
  index_t diag_idx = N_VARS_SQ * diag_ind[i];
  for (uint8_t c = 0; c < NE; c++)
  {
    for (uint8_t v = 0; v < N_VARS; v++)
    {
      value_t val = -(PV[i] * op_ders_arr[(i * N_OPS + ACC_OP + c) * N_VARS + v]); // der of accumulation term
      if (i < n_res_blocks)
        val -= (PV[i] + RV[i]) * dt * op_ders_arr[(i * N_OPS + KIN_OP + c) * N_VARS + v] * kin_fac[i]; // derivative kinetics
      Jac_n[diag_idx + c * N_VARS + v] = val;
    }
  }

  index_t csr_idx_start = rows[i];
  index_t csr_idx_end = rows[i + 1];
  // Number of off-diagonal (connection) entries of block i, and the running
  // per-block base offsets. conn_idx_base = number of off-diagonal entries in
  // blocks 0..i-1 = rows[i] - i; count is the same measured in dg/dT rows.
  index_t conn_idx_base = csr_idx_start - i;
  index_t N_element = csr_idx_end - csr_idx_start - 1;
  index_t count = N_VARS * conn_idx_base;

  index_t conn_idx = conn_idx_base;
  for (index_t csr_idx = csr_idx_start; csr_idx < csr_idx_end; csr_idx++)
  {
    index_t j = cols[csr_idx];
    if (i == j)
      continue; // diagonal: no connection; conn_idx not advanced

    // temp_num: rank of this connection's one-way index among block i's
    // connections (how many have a smaller one-way index) -- reproduces the
    // host's temp_num sort without storing the per-block index list.
    index_t my_ow = conn_index_to_one_way[conn_idx];
    index_t temp_num = 0;
    for (index_t m = 0; m < N_element; m++)
      if (conn_index_to_one_way[conn_idx_base + m] < my_ow)
        temp_num++;

    value_t p_diff = X[j * N_VARS + P_VAR] - X[i * N_VARS + P_VAR];

    // [2] convective dg/dT (upwinding on phase_p_diff sign; p outer, c inner)
    for (uint8_t p = 0; p < NP; p++)
    {
      // per-phase transmissibility multiplier: harmonic interface average of MULT_OP + p
      value_t trans_mult = 1;
      if (enable_permporo && i < n_res_blocks && j < n_res_blocks)
      {
        value_t mult_i = op_vals_arr[i * N_OPS + MULT_OP + p];
        value_t mult_j = op_vals_arr[j * N_OPS + MULT_OP + p];
        trans_mult = (mult_i + mult_j == 0) ? 0 : 2 * mult_i * mult_j / (mult_i + mult_j);
      }

      value_t avg_density = (op_vals_arr[i * N_OPS + GRAV_OP + p] + op_vals_arr[j * N_OPS + GRAV_OP + p]) / 2;
      value_t phase_p_diff = p_diff + avg_density * grav_coef[conn_idx] - op_vals_arr[j * N_OPS + PC_OP + p] + op_vals_arr[i * N_OPS + PC_OP + p];

      if (phase_p_diff < 0)
      {
        for (uint8_t c = 0; c < NE; c++)
        {
          value_t value_g_u = phase_p_diff * trans_mult * dt * op_vals_arr[i * N_OPS + LAMBDA_OP + p] * op_vals_arr[i * N_OPS + FLUX_OP + p * NE + c];
          value_dg_dT[count + c * N_element + temp_num] -= value_g_u;
        }
      }
      else
      {
        for (uint8_t c = 0; c < NE; c++)
        {
          value_t value_g_u = phase_p_diff * trans_mult * dt * op_vals_arr[j * N_OPS + LAMBDA_OP + p] * op_vals_arr[j * N_OPS + FLUX_OP + p * NE + c];
          value_dg_dT[count + c * N_element + temp_num] -= value_g_u;
        }
      }
    }

    // [3] diffusion dg/dT (reservoir-reservoir only; c outer, p inner; c*NP+p)
    if (i < n_res_blocks && j < n_res_blocks)
    {
      for (uint8_t c = 0; c < NE; c++)
      {
        for (uint8_t p = 0; p < NP; p++)
        {
          value_t grad_con = op_vals_arr[j * N_OPS + GRAD_OP + c * NP + p] - op_vals_arr[i * N_OPS + GRAD_OP + c * NP + p];

          value_t ppm = (op_vals_arr[i * N_OPS + UPSAT_OP + p] * op_vals_arr[j * N_OPS + UPSAT_OP + p] > phase_existence_tolerance) ? 1.0 : 0.0;

          value_t value_g_u;
          if (c < NC) // mass
            value_g_u = grad_con * dt * ppm * (poro[i] * op_vals_arr[i * N_OPS + DENS_OP + p] * op_vals_arr[i * N_OPS + UPSAT_OP + p] +
                                               poro[j] * op_vals_arr[j * N_OPS + DENS_OP + p] * op_vals_arr[j * N_OPS + UPSAT_OP + p]) / 2;
          else // energy
            value_g_u = grad_con * dt * ppm * (poro[i] * op_vals_arr[i * N_OPS + UPSAT_OP + p] +
                                               poro[j] * op_vals_arr[j * N_OPS + UPSAT_OP + p]) / 2;

          value_dg_dT[count + c * N_element + temp_num] -= value_g_u;
        }
      }
    }

    // [4] rock conduction dg/dT (energy equation c = NC)
    if (THERMAL)
    {
      value_t t_diff = op_vals_arr[j * N_OPS + TEMP_OP] - op_vals_arr[i * N_OPS + TEMP_OP];
      value_t value_g_u = dt * t_diff * ((1 - poro[i]) * rock_cond[i] + (1 - poro[j]) * rock_cond[j]) / 2;
      value_dg_dT[count + NC * N_element + temp_num] -= value_g_u;
    }

    conn_idx++;
  }
  (void)tran;   // parity with the host signature; dg/dT drops the tran factor
  (void)tranD;  // (derivative w.r.t. the connection transmissibility)
}

template <uint8_t NC, uint8_t NP, bool THERMAL>
int engine_super_gpu<NC, NP, THERMAL>::init(conn_mesh *mesh_, std::vector<ms_well *> &well_list_,
                                            std::vector<operator_set_gradient_evaluator_iface *> &acc_flux_op_set_list_,
                                            operator_set_gradient_evaluator_iface* thermal_var_etor_,
                                            sim_params *params_, timer_node *timer_)
{
  // the WENO2 setup checks of the CPU engines; the GPU kernels have no branch for DFM connections
  weno_check_setup(mesh_, params_, opt_history_matching);
  const bool use_weno = params_->transport_scheme == sim_params::WENO2;
  if (use_weno && std::find(mesh_->is_dfm_conn.begin(), mesh_->is_dfm_conn.end(), true) != mesh_->is_dfm_conn.end())
    throw std::invalid_argument("WENO2 with DFM connections is not available on the GPU engine");

  // prepare dg_dx_n_temp for the adjoint method (mirrors engine_super_cpu::init;
  // must exist before init_base runs init_adjoint_base under opt_history_matching)
  if (opt_history_matching)
  {
    if (!dg_dx_n_temp)
    {
      dg_dx_n_temp = new csr_matrix<N_VARS>;
      dg_dx_n_temp->type = MATRIX_TYPE_CSR_FIXED_STRUCTURE;
    }

    (static_cast<csr_matrix<N_VARS> *>(dg_dx_n_temp))->init(mesh_->n_blocks, mesh_->n_blocks, N_VARS, mesh_->n_conns + mesh_->n_blocks);
  }

  engine_base_gpu::init_base<N_VARS>(mesh_, well_list_, acc_flux_op_set_list_, thermal_var_etor_, params_, timer_);

  allocate_device_data(RV, &RV_d);
  allocate_device_data(mesh->heat_capacity, &mesh_hcap_d);
  allocate_device_data(mesh->tranD, &mesh_tranD_d);
  allocate_device_data(mesh->rock_cond, &mesh_rcond_d);
  allocate_device_data(mesh->poro, &mesh_poro_d);
  allocate_device_data(mesh->kin_factor, &mesh_kin_factor_d);
  allocate_device_data(mesh->grav_coef, &mesh_grav_coef_d);
  allocate_device_data(mesh->cell_spe, &mesh_cell_spe_d);
  allocate_device_data(&grad_active_d, 2);
  cudaMemset(grad_active_d, 0, 2 * sizeof(int));

  copy_data_to_device(RV, RV_d);
  copy_data_to_device(mesh->heat_capacity, mesh_hcap_d);
  copy_data_to_device(mesh->tranD, mesh_tranD_d);
  copy_data_to_device(mesh->rock_cond, mesh_rcond_d);
  copy_data_to_device(mesh->poro, mesh_poro_d);
  copy_data_to_device(mesh->kin_factor, mesh_kin_factor_d);
  copy_data_to_device(mesh->grav_coef, mesh_grav_coef_d);
  copy_data_to_device(mesh->cell_spe, mesh_cell_spe_d);

  // physical connections of every row and the neighbour's block in the row: the maps of conn_mesh that the CPU
  // engine walks. Without WENO2 every connection, also a second one of a block pair, owns its block, which the plain
  // stores of the kernel need; the WENO2 structure merges such pairs, and that path accumulates into a cleared matrix
  {
    std::vector<index_t> &row_offset = mesh->physical_row_offset;
    std::vector<index_t> &slot = mesh->connection_jacobian_slot;
    const index_t *rows = Jacobian->get_rows_ptr();
    const index_t *cols = Jacobian->get_cols_ind();
    bool valid = row_offset.size() == static_cast<size_t>(mesh->n_blocks) + 1 &&
                 slot.size() == static_cast<size_t>(mesh->n_conns) && row_offset.back() == mesh->n_conns;
    for (index_t i = 0; valid && i < mesh->n_blocks; i++)
      for (index_t conn = row_offset[i]; valid && conn < row_offset[i + 1]; conn++)
        valid = mesh->block_m[conn] == i &&
                (mesh->block_p[conn] == i ||
                 (slot[conn] >= rows[i] && slot[conn] < rows[i + 1] && cols[slot[conn]] == mesh->block_p[conn]));
    if (!valid)
      throw std::runtime_error("the GPU engine needs the connection maps of conn_mesh::reverse_and_sort");
    allocate_device_data(row_offset, &conn_row_offset_d);
    copy_data_to_device(row_offset, conn_row_offset_d);
    allocate_device_data(mesh->block_p, &mesh_block_p_d);
    copy_data_to_device(mesh->block_p, mesh_block_p_d);
    allocate_device_data(slot, &conn_slot_d);
    copy_data_to_device(slot, conn_slot_d);
  }
  allocate_device_data(&cfl_max_bits_d, 1);

  if (use_weno)
    weno.upload<NP, 1 + NE + (THERMAL ? 1 : 0), N_VARS>(mesh, params);

  // Device-side adjoint assembly buffers + the connection->one-way index map
  // (the only extra structure the adjoint kernel needs beyond the forward
  // kernel's inputs). Allocated only for history-matching / gradient runs.
  if (opt_history_matching)
  {
    const index_t n_blk = mesh->n_blocks;
    const index_t n_cns = mesh->n_conns;
    allocate_device_data(&dg_dx_n_temp_values_d, (n_cns + n_blk) * N_VARS * N_VARS);
    allocate_device_data(&dg_dT_general_values_d, n_cns * N_VARS);
    allocate_device_data(mesh->conn_index_to_one_way, &conn_index_to_one_way_d);
    copy_data_to_device(mesh->conn_index_to_one_way, conn_index_to_one_way_d);
  }

  return 0;
}

template <uint8_t NC, uint8_t NP, bool THERMAL>
int engine_super_gpu<NC, NP, THERMAL>::assemble_jacobian_array(value_t dt, std::vector<value_t> &X, csr_matrix_base *jacobian, std::vector<value_t> &RHS)
{
  timer->node["jacobian assembly"].node["kernel"].start_gpu();

  // which rows have a gradient (diffusion / conduction) operator at all: lets the assembly skip the exact zeros
  grad_operators_active_kernel<NC, NP, NE, N_VARS, N_OPS, GRAD_OP>
      KERNEL_1D(mesh->n_res_blocks, 1, 256)(mesh->n_res_blocks, op_vals_arr_d, op_ders_arr_d, grad_active_d);

  // WENO2: the transported fields of every cell and their limited gradients; the kernels accumulate into a
  // cleared matrix because the reconstruction derivatives of a face reach blocks of other connections. The
  // scheme is read at every assembly: SPU on the WENO2 Jacobian graph leaves the blocks outside its stencil
  // cleared.
  const bool weno_active = params->transport_scheme == sim_params::WENO2;
  if (weno_active)
  {
    timer->node["jacobian assembly"].node["kernel"].node["weno2 gradients"].start_gpu();
    weno.set_parameters(params);
    weno_prepare_fields_kernel<NP, NE, N_VARS, N_OPS, FLUX_OP, LAMBDA_OP, GRAV_OP, THERMAL>
        KERNEL_1D(mesh->n_res_blocks * NP, 1, 256)(mesh->n_res_blocks, op_vals_arr_d, op_ders_arr_d,
                                                   weno.field_values(), weno.field_derivatives());
    weno.reconstruct_gradients<NP, 1 + NE + (THERMAL ? 1 : 0)>();
    timer->node["jacobian assembly"].node["kernel"].node["weno2 gradients"].stop_gpu();
  }
  if (mesh->weno_enabled)
    cudaMemsetAsync(jac_values_d(), 0, sizeof(value_t) * N_VARS_SQ * jac_rows_ptr()[mesh->n_blocks]);
  cudaMemsetAsync(cfl_max_bits_d, 0, sizeof(unsigned long long));

  const auto assemble_kernel =
      weno_active ? assemble_jacobian_array_kernel<NC, NP, NE, N_VARS, P_VAR, T_VAR, N_OPS, ACC_OP, FLUX_OP, DENS_OP, UPSAT_OP,
                                                   GRAD_OP, KIN_OP, GRAV_OP, PC_OP, MULT_OP, LAMBDA_OP, SAT_OP, ENTH_OP,
                                                   TEMP_OP, PRES_OP, THERMAL, true>
                  : assemble_jacobian_array_kernel<NC, NP, NE, N_VARS, P_VAR, T_VAR, N_OPS, ACC_OP, FLUX_OP, DENS_OP, UPSAT_OP,
                                                   GRAD_OP, KIN_OP, GRAV_OP, PC_OP, MULT_OP, LAMBDA_OP, SAT_OP, ENTH_OP,
                                                   TEMP_OP, PRES_OP, THERMAL, false>;
  assemble_kernel
      KERNEL_1D(mesh->n_blocks, N_VARS * N_VARS, 64)(mesh->n_blocks, mesh->n_res_blocks, params->enable_permporo,
                                                     params->phase_existence_tolerance,
                                                     dt, X_d, RHS_d,
                                                     jac_values_d(), jac_diag_ind_d(),
                                                     op_vals_arr_d, op_vals_arr_n_d, op_ders_arr_d,
                                                     mesh_tran_d, mesh_tranD_d, mesh_hcap_d, mesh_rcond_d, mesh_poro_d,
                                                     PV_d, RV_d, mesh_grav_coef_d, mesh_kin_factor_d, mesh_cell_spe_d,
                                                     grad_active_d, conn_row_offset_d, mesh_block_p_d, conn_slot_d,
                                                     weno.view, cfl_max_bits_d);

  if (!mesh->velocity_appr.empty()) // reconstruction of phase velocities
  {
    if (molar_weights.empty())
    {
      printf("Velocity reconstruction is enabled. Provide molar weights!");
      exit(-1);
    }

    reconstruct_velocities<NC, NP, NE, N_VARS, P_VAR, N_OPS, FLUX_OP, GRAV_OP, PC_OP, MULT_OP, LAMBDA_OP,
                           1 + NE + (THERMAL ? 1 : 0)>
        KERNEL_1D(mesh->n_res_blocks, 1, 64)(mesh->n_res_blocks, params->enable_permporo,
                                        X_d, op_vals_arr_d, mesh_op_num_d, conn_row_offset_d,
                                        mesh_block_p_d, mesh_tran_d, mesh_grav_coef_d,
                                        mesh_velocity_appr_d, mesh_velocity_offset_d, darcy_velocities_d, molar_weights_d,
                                        dt, weno.view, weno_active);
    copy_data_to_host(darcy_velocities, darcy_velocities_d);

    if (!dispersivity.empty())
    {
      assemble_dispersion<NC, NP, NE, N_VARS, N_OPS, FLUX_OP, GRAD_OP, ENTH_OP, THERMAL>
        KERNEL_1D(mesh->n_res_blocks, NC * N_VARS, 64)(mesh->n_res_blocks, X_d, RHS_d, op_vals_arr_d,
                                                    op_ders_arr_d, conn_row_offset_d, mesh_block_p_d, conn_slot_d,
                                                    jac_values_d(), jac_diag_ind_d(),
                                                    mesh_tranD_d, darcy_velocities_d, dispersivity_d, mesh_op_num_d, dt);
    }
  }

  // CFL and WENO2 fallback counts of this assembly
  unsigned long long cfl_bits = 0;
  cudaMemcpy(&cfl_bits, cfl_max_bits_d, sizeof(cfl_bits), cudaMemcpyDeviceToHost);
  std::memcpy(&CFL_max, &cfl_bits, sizeof(CFL_max));
  if (weno_active)
    weno.drain_counters(weno_bound_fallback_count, weno_geometry_fallback_count);

  timer->node["jacobian assembly"].node["kernel"].stop_gpu();
  timer->node["jacobian assembly"].node["wells"].start_gpu();
  int i_w = 0;
  for (ms_well *w : wells)
  {
    value_t *jac_well_head = &(jac_wells[2 * N_VARS * N_VARS * i_w]);
    w->add_to_jacobian(dt, X, jac_well_head, RHS);
    i_w++;
  }
  copy_data_to_device(jac_wells, jac_wells_d);

  i_w = 0;
  for (ms_well *w : wells)
  {
    copy_data_to_device(&RHS[N_VARS * w->well_head_idx], RHS_d + N_VARS * w->well_head_idx, N_VARS);
    copy_data_within_device(jac_values_d() + jac_rows_ptr()[w->well_head_idx] * N_VARS * N_VARS, jac_wells_d + 2 * N_VARS * N_VARS * i_w, 2 * N_VARS * N_VARS);
    i_w++;
  }
  timer->node["jacobian assembly"].node["wells"].stop_gpu();

  // copy_data_to_host(jac_values(), jac_values_d(), N_VARS * N_VARS * jac_rows_ptr()[mesh->n_blocks]);
  // jacobian->write_matrix_to_file("jac_nc_dar_gpu.csr");
  //exit(0);

  return 0;
}


template <uint8_t NC, uint8_t NP, bool THERMAL>
int engine_super_gpu<NC, NP, THERMAL>::adjoint_gradient_assembly(value_t dt, std::vector<value_t>& X, csr_matrix_base* jacobian, std::vector<value_t>& RHS)
{
  // The backward driver (engine_base::calc_adjoint_gradient_dirac_all) runs on
  // the host: it re-evaluates the operators on the HOST for the historical
  // state X (op_vals_arr / op_ders_arr) and then calls the virtual
  // assemble_jacobian_array, which on this engine launches the device kernel
  // against the DEVICE buffers -- still holding the final forward-run state.
  // Re-anchor the device state to X, redo the device assembly, and mirror the
  // Jacobian values back to the host, where the adjoint matrices and the
  // adjoint linear solver operate.
  copy_data_to_device(X, X_d);
  copy_data_to_device(op_vals_arr, op_vals_arr_d);
  copy_data_to_device(op_ders_arr, op_ders_arr_d);

  assemble_jacobian_array(dt, X, jacobian, RHS);

  copy_data_to_host(jac_values(), jac_values_d(), N_VARS_SQ * jac_rows_ptr()[mesh->n_blocks]);

  if (!adjoint_assembly_on_gpu)
  {
    // Host path (reference): dg_dx_n / dg_dT / (optionally dg_dx_T) are
    // assembled on the host from the host operator arrays -- shared verbatim
    // with engine_super_cpu. Kept for comparison / fallback; selectable from
    // Python via engine.adjoint_assembly_on_gpu. Timed under the same node as
    // the device path so the two can be compared directly.
    timer->node["adjoint jacobian assembly host loops"].start();
    super_engine_adjoint_assembly_host_loops(*this, dt, X);
    timer->node["adjoint jacobian assembly host loops"].stop();
    return super_engine_adjoint_finalize(*this);
  }

  // Device path: assemble the block dg/dx^n and the scalar dg/dT on the GPU
  // (adjoint_gradient_assembly_kernel), mirror the value arrays back to their
  // host csr_matrix counterparts, and run the shared host finalize (well-head
  // handling + scalar expansion) -- the driver's downstream reductions and the
  // adjoint solver are unchanged.
  const index_t n_blk = mesh->n_blocks;
  const index_t n_cns = mesh->n_conns;

  timer->node["adjoint jacobian assembly"].start_gpu();
  cudaMemset(dg_dx_n_temp_values_d, 0, (n_cns + n_blk) * N_VARS_SQ * sizeof(value_t));
  cudaMemset(dg_dT_general_values_d, 0, n_cns * N_VARS * sizeof(value_t));

  adjoint_gradient_assembly_kernel<NC, NP, NE, N_VARS, P_VAR, N_OPS, ACC_OP, FLUX_OP, DENS_OP, UPSAT_OP, GRAD_OP,
                                   KIN_OP, GRAV_OP, PC_OP, MULT_OP, LAMBDA_OP, TEMP_OP, THERMAL>
      KERNEL_1D(n_blk, 1, 64)(n_blk, mesh->n_res_blocks, params->enable_permporo,
                              params->phase_existence_tolerance, dt,
                              X_d, jac_rows_ptr_d(), jac_cols_ind_d(), jac_diag_ind_d(),
                              conn_index_to_one_way_d,
                              op_vals_arr_d, op_ders_arr_d,
                              mesh_tran_d, mesh_tranD_d, mesh_poro_d, mesh_rcond_d,
                              PV_d, RV_d, mesh_grav_coef_d, mesh_kin_factor_d,
                              dg_dx_n_temp_values_d, dg_dT_general_values_d);
  timer->node["adjoint jacobian assembly"].stop_gpu();

  copy_data_to_host(dg_dx_n_temp->get_values(), dg_dx_n_temp_values_d, (n_cns + n_blk) * N_VARS_SQ);
  copy_data_to_host(dg_dT_general->get_values(), dg_dT_general_values_d, n_cns * N_VARS);

  return super_engine_adjoint_finalize(*this);
};

template <uint8_t NC, uint8_t NP, bool THERMAL>
int engine_super_gpu<NC, NP, THERMAL>::set_adjoint_solver_cpra_gpu(int restart)
{
#if defined(OPENDARTS_LINEAR_SOLVERS) && defined(OPENDARTS_GPU_HAS_AMGX)
  if constexpr (N_VARS > 1)
  {
    // Mirrors the forward GPU AMGX-CPR wiring (engine_base_gpu::init_base),
    // plus the transposed entry points: a SECOND AMGX instance for the
    // transposed pressure system (AMGX has no transpose-solve API) and the
    // transposed cuSPARSE ILU(0) application on the shared factors.
    auto *cpr = new linsolv_cpr_gpu<N_VARS>;
    cpr->p_solver_setup_gpu = 1;
    cpr->p_solver_solve_gpu = 1;
    cpr->p_solver_requires_diag_first = 0;
    cpr->set_p_system_prec(new linsolv_amgx<1>(0));
    cpr->set_p_system_prec_t(new linsolv_amgx<1>(0));
    cpr->set_prec(new linsolv_cusparse_ilu<N_VARS>());

    auto gmres = std::make_shared<linsolv_gmres_gpu<N_VARS>>();
    gmres->set_restart(restart);
    gmres->set_prec(cpr); // owned by the GMRES

    set_adjoint_linear_solver(gmres, /*use_jacobian_transpose=*/true);
    return 0;
  }
  else
  {
    (void)restart;
    return -1; // CPR needs a pressure/secondary split
  }
#else
  (void)restart;
  return -1; // AMGX not built into this configuration
#endif
};
