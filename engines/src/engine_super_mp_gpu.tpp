#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <numeric>

#include "engine_super_mp_gpu.hpp"

/**
 * @brief Residual and Jacobian of the multi-point flux engine, as engine_super_mp_cpu::assemble_jacobian_array.
 *
 * N_VARS * N_VARS threads per block row: thread (i, c, v) owns position (c, v) of every block of row i and
 * adds all contributions that fall there to a cleared matrix, so the result does not depend on the order
 * of the threads. The thread with v == 0 also owns RHS[i, c]. WENO selects WENO2 transport at compile time; the SPU
 * instantiation contains no reconstruction code and needs fewer registers.
 */
template <uint8_t NC, uint8_t NP, bool THERMAL, bool WENO>
__global__ void assemble_mpfa_kernel(const mpfa_device_view mp, const value_t dt, const value_t phase_existence_tolerance,
                                     const value_t *op_vals, const value_t *op_vals_n, const value_t *op_ders,
                                     value_t *Jac, const index_t *diag_ind, value_t *RHS, const weno_device_view weno,
                                     unsigned long long *cfl_max_bits)
{
  using E = engine_super_mp_gpu<NC, NP, THERMAL>;
  constexpr uint8_t N_VARS = E::N_VARS, NE = E::NE, N_STATE = E::N_STATE, P_VAR = E::P_VAR, T_VAR = E::T_VAR;
  constexpr uint16_t N_OPS = E::N_OPS, ACC_OP = E::ACC_OP, FLUX_OP = E::FLUX_OP, DENS_OP = E::DENS_OP,
                     UPSAT_OP = E::UPSAT_OP, GRAD_OP = E::GRAD_OP, GRAV_OP = E::GRAV_OP, PC_OP = E::PC_OP,
                     LAMBDA_OP = E::LAMBDA_OP, TEMP_OP = E::TEMP_OP, PRES_OP = E::PRES_OP;
  constexpr uint8_t FPP = E::WENO_FIELDS_PER_PHASE;
  constexpr int N_VARS_SQ = N_VARS * N_VARS;

  const index_t thread = blockIdx.x * blockDim.x + threadIdx.x;
  const index_t i = thread / N_VARS_SQ;
  if (i >= mp.n_blocks)
    return;
  const int block_pos = thread % N_VARS_SQ;
  const uint8_t v = block_pos % N_VARS;
  const uint8_t c = block_pos / N_VARS;
  const index_t diag_slot = diag_ind[i];
  const bool res_i = i < mp.n_res_blocks;

  value_t rhs = 0, jac_diag = 0, cfl_in = 0, cfl_out = 0;
  bool connected_with_well = false;

  // the bounds are read once: the compiler cannot tell that the stores to Jac leave them unchanged
  const index_t conn_end = mp.row_offset[i + 1];
  for (index_t conn = mp.row_offset[i]; conn < conn_end; conn++)
  {
    const index_t j = mp.block_p[conn];
    if (j >= mp.n_res_blocks && j < mp.n_blocks)
      connected_with_well = true;
    const bool res_res = res_i && j < mp.n_res_blocks;
    const index_t nebr_slot = mp.neighbour_slot[conn];
    const index_t k_begin = mp.offset[conn], k_end = mp.offset[conn + 1];

    // [1] stencil sums of the flux: pressure, temperature, capillary and (equation c) diffusion potentials;
    // a boundary value carries pressure and temperature only
    value_t p_diff = 0, t_diff = 0, pc_diff[NP], diff_diff[NP];
#pragma unroll
    for (uint8_t p = 0; p < NP; p++)
      pc_diff[p] = diff_diff[p] = 0;
    for (index_t k = k_begin; k < k_end; k++)
    {
      const index_t cell = mp.stencil[k];
      value_t p_cur, t_cur = 0;
      if (cell < mp.n_blocks)
      {
        p_cur = op_vals[cell * N_OPS + PRES_OP];
        if (THERMAL)
          t_cur = op_vals[cell * N_OPS + TEMP_OP];
#pragma unroll
        for (uint8_t p = 0; p < NP; p++)
        {
          pc_diff[p] += mp.tran[k] * op_vals[cell * N_OPS + PC_OP + p];
          diff_diff[p] += mp.tranD[k] * op_vals[cell * N_OPS + GRAD_OP + p * NE + c];
        }
      }
      else
      {
        p_cur = mp.bc[N_VARS * (cell - mp.n_blocks) + P_VAR];
        if (THERMAL)
          t_cur = mp.bc[N_VARS * (cell - mp.n_blocks) + T_VAR];
      }
      p_diff += mp.tran[k] * p_cur;
      if (THERMAL)
        t_diff += mp.tran_heat_cond[k] * t_cur;
    }

    // [2] phase fluxes and upstream direction; WENO2 reconstructs the product of the flux operator and the
    // mobility at the face, so upw_lambda is 1 there
    value_t phase_p_diff[NP], upw_flux[NP], upw_lambda[NP], flux = 0;
    index_t upwd[NP], upwd_slot[NP];
    bool weno_face[NP];
#pragma unroll
    for (uint8_t p = 0; p < NP; p++)
    {
      if (fabs(op_vals[i * N_OPS + PC_OP + p] - op_vals[j * N_OPS + PC_OP + p]) < 1.e-8)
        pc_diff[p] = 0.0;
      const value_t avg_density = (op_vals[i * N_OPS + GRAV_OP + p] + op_vals[j * N_OPS + GRAV_OP + p]) / 2;
      phase_p_diff[p] = p_diff - pc_diff[p] + avg_density * mp.rhs[conn];
      const bool upwind_is_m = phase_p_diff[p] >= 0;
      const int side = upwind_is_m ? 0 : 1;
      upwd[p] = upwind_is_m ? i : j;
      upwd_slot[p] = upwind_is_m ? diag_slot : nebr_slot;
      const bool weno_conn = WENO && res_res;
      weno_face[p] = weno_conn && weno.face_status[side][conn];
      if (weno_conn && !weno_face[p] && c == 0 && v == 0)
        atomicAdd(&weno.counters[1], 1ull);
      upw_lambda[p] = weno_face[p] ? 1.0 : op_vals[upwd[p] * N_OPS + LAMBDA_OP + p];
      if (weno_face[p])
      {
        const value_t *face = weno.face_reference[side] + 3 * conn;
        const value_t reference[3] = {face[0], face[1], face[2]};
        const index_t *slots = weno.dependency_slot[side] + weno.dependency_offset[side][conn];
        value_t target_scale;
        bool bound;
        const int kind = weno_face_value<NP, FPP>(weno, upwd[p], p, WENO_GPU_FLUX_FIELD + c, reference, c < NC,
                                                  upw_flux[p], target_scale, bound);
        if (bound && v == 0)
          atomicAdd(&weno.counters[0], 1ull);
        // upstream derivative: every cell of the reconstruction stencil
        weno_scatter<NP, FPP, N_VARS>(weno, upwd[p], p, WENO_GPU_FLUX_FIELD + c, reference, slots, kind,
                                      target_scale, dt * phase_p_diff[p], c, v, Jac);
      }
      else
        upw_flux[p] = op_vals[upwd[p] * N_OPS + FLUX_OP + p * NE + c];

      if (c < NC)
      {
        // fused: a plain product here would be shared with the flux below and unfuse it
        if (upwind_is_m)
          cfl_out = __fma_rn(phase_p_diff[p] * upw_flux[p], upw_lambda[p], cfl_out);
        else if (j < mp.n_res_blocks)
          cfl_in = __fma_rn(-phase_p_diff[p] * upw_flux[p], upw_lambda[p], cfl_in);
      }
      flux += phase_p_diff[p] * upw_flux[p] * upw_lambda[p];
    }

    // rock heat conduction; a well or boundary neighbour contributes no porosity
    const value_t avg_heat_cond_multiplier =
      j < mp.n_res_blocks ? ((1 - mp.poro[i]) + (1 - mp.poro[j])) * 0.5 : 1 - mp.poro[i];
    if (THERMAL && c == T_VAR)
      flux += avg_heat_cond_multiplier * t_diff;

    // [3] derivatives wrt the unknowns of the stencil: pressure, capillarity, diffusion, heat conduction
    for (index_t k = k_begin; k < k_end; k++)
    {
      const index_t slot = mp.stencil_slot[k];
      if (slot < 0)
        continue; // a boundary value
      const index_t cell = mp.stencil[k];
      value_t sum = 0;
#pragma unroll
      for (uint8_t p = 0; p < NP; p++)
      {
        const value_t phase_presence_mult =
          op_vals[i * N_OPS + UPSAT_OP + p] * op_vals[j * N_OPS + UPSAT_OP + p] > phase_existence_tolerance ? 1.0 : 0.0;
        const value_t transport = dt * upw_flux[p] * upw_lambda[p] * mp.tran[k];
        if (v == P_VAR)
          sum += transport;
        sum -= transport * op_ders[(cell * N_OPS + PC_OP + p) * N_VARS + v];
        if (res_res)
        {
          const value_t mobility = c < NC ?
            mp.poro[i] * op_vals[i * N_OPS + DENS_OP + p] * op_vals[i * N_OPS + UPSAT_OP + p] +
              mp.poro[j] * op_vals[j * N_OPS + DENS_OP + p] * op_vals[j * N_OPS + UPSAT_OP + p] :
            mp.poro[i] * op_vals[i * N_OPS + UPSAT_OP + p] + mp.poro[j] * op_vals[j * N_OPS + UPSAT_OP + p];
          sum += dt * mobility * 0.5 * phase_presence_mult * mp.tranD[k] *
                 op_ders[(cell * N_OPS + GRAD_OP + p * NE + c) * N_VARS + v];
        }
      }
      if (THERMAL && c == T_VAR && v == T_VAR)
        sum += dt * avg_heat_cond_multiplier * mp.tran_heat_cond[k];
      Jac[slot * N_VARS_SQ + c * N_VARS + v] += sum;
    }

    // [4] upstream (SPU) derivative and the gravity derivatives of both blocks
#pragma unroll
    for (uint8_t p = 0; p < NP; p++)
    {
      if (!weno_face[p] && upwd_slot[p] >= 0)
      {
        const index_t u = upwd[p];
        Jac[upwd_slot[p] * N_VARS_SQ + c * N_VARS + v] +=
          dt * phase_p_diff[p] * (op_vals[u * N_OPS + LAMBDA_OP + p] * op_ders[(u * N_OPS + FLUX_OP + p * NE + c) * N_STATE + v] +
                                  op_ders[(u * N_OPS + LAMBDA_OP + p) * N_STATE + v] * op_vals[u * N_OPS + FLUX_OP + p * NE + c]);
      }
      const value_t gravity = dt * mp.rhs[conn] * upw_flux[p] * upw_lambda[p];
      jac_diag += gravity * op_ders[(i * N_OPS + GRAV_OP + p) * N_STATE + v] / 2.0;
      if (nebr_slot >= 0)
        Jac[nebr_slot * N_VARS_SQ + c * N_VARS + v] += gravity * op_ders[(j * N_OPS + GRAV_OP + p) * N_STATE + v] / 2.0;
    }

    // [5] diffusion between reservoir blocks: residual and the derivatives of the mobility
    if (res_res)
    {
      value_t jac_nebr = 0;
#pragma unroll
      for (uint8_t p = 0; p < NP; p++)
      {
        const value_t phase_presence_mult =
          op_vals[i * N_OPS + UPSAT_OP + p] * op_vals[j * N_OPS + UPSAT_OP + p] > phase_existence_tolerance ? 1.0 : 0.0;
        const value_t coef = diff_diff[p] * phase_presence_mult * dt;
        const value_t upsat_i = op_vals[i * N_OPS + UPSAT_OP + p], upsat_j = op_vals[j * N_OPS + UPSAT_OP + p];
        if (c < NC) // mass: diffusion
        {
          const value_t dens_i = op_vals[i * N_OPS + DENS_OP + p], dens_j = op_vals[j * N_OPS + DENS_OP + p];
          if (v == 0)
            rhs += dt * phase_presence_mult * diff_diff[p] * (mp.poro[i] * dens_i * upsat_i + mp.poro[j] * dens_j * upsat_j) * 0.5;
          jac_diag += coef * mp.poro[i] * dens_i * op_ders[(i * N_OPS + UPSAT_OP + p) * N_VARS + v] * 0.5;
          jac_nebr += coef * mp.poro[j] * dens_j * op_ders[(j * N_OPS + UPSAT_OP + p) * N_VARS + v] * 0.5;
          jac_diag += coef * mp.poro[i] * op_ders[(i * N_OPS + DENS_OP + p) * N_VARS + v] * upsat_i * 0.5;
          jac_nebr += coef * mp.poro[j] * op_ders[(j * N_OPS + DENS_OP + p) * N_VARS + v] * upsat_j * 0.5;
        }
        else // energy: fluid heat conduction
        {
          if (v == 0)
            rhs += dt * phase_presence_mult * diff_diff[p] * (mp.poro[i] * upsat_i + mp.poro[j] * upsat_j) * 0.5;
          jac_diag += coef * mp.poro[i] * op_ders[(i * N_OPS + UPSAT_OP + p) * N_VARS + v] * 0.5;
          jac_nebr += coef * mp.poro[j] * op_ders[(j * N_OPS + UPSAT_OP + p) * N_VARS + v] * 0.5;
        }
      }
      if (nebr_slot >= 0)
        Jac[nebr_slot * N_VARS_SQ + c * N_VARS + v] += jac_nebr;
    }

    // [6] residual: the flux of equation c through the connection
    if (v == 0)
      rhs += dt * flux;
  }

  // [7] accumulation (and rock energy)
  if (v == 0)
    rhs += mp.PV[i] * (op_vals[i * N_OPS + ACC_OP + c] - op_vals_n[i * N_OPS + ACC_OP + c]);
  jac_diag += mp.PV[i] * op_ders[(i * N_OPS + ACC_OP + c) * N_STATE + v];
  if (THERMAL && c == T_VAR)
  {
    if (v == 0)
      rhs += mp.RV[i] * (op_vals[i * N_OPS + TEMP_OP] - op_vals_n[i * N_OPS + TEMP_OP]) * mp.hcap[i];
    jac_diag += mp.RV[i] * op_ders[(i * N_OPS + TEMP_OP) * N_STATE + v] * mp.hcap[i];
  }

  if (v == 0)
  {
    // CFL of the flow equations of reservoir blocks without a well neighbour, per unit time
    if (c < NC && res_i && !connected_with_well)
    {
      const value_t accumulation = mp.PV[i] * op_vals[i * N_OPS + ACC_OP + c];
      if (accumulation > 1e-4)
        atomic_max_positive(cfl_max_bits, fmax(cfl_in / accumulation, cfl_out / accumulation));
    }
    if (res_i && mp.f)
      rhs += mp.volume[i] * dt * mp.f[i * N_VARS + P_VAR + c];
    RHS[i * N_VARS + c] = rhs;
  }
  Jac[diag_slot * N_VARS_SQ + block_pos] += jac_diag;
}

template <uint8_t NC, uint8_t NP, bool THERMAL>
template <typename T>
T *engine_super_mp_gpu<NC, NP, THERMAL>::upload(const std::vector<T> &host)
{
  if (host.empty())
    return nullptr;
  T *device = nullptr;
  allocate_device_data(&device, static_cast<int>(host.size()));
  copy_data_to_device(host.data(), device, static_cast<int>(host.size()));
  device_arrays.push_back(device);
  return device;
}

template <uint8_t NC, uint8_t NP, bool THERMAL>
index_t engine_super_mp_gpu<NC, NP, THERMAL>::jacobian_capacity() const
{
  index_t nnz = 0;
  for (const auto &columns : mesh->cell_stencil)
    nnz += static_cast<index_t>(columns.size());
  return nnz;
}

template <uint8_t NC, uint8_t NP, bool THERMAL>
int engine_super_mp_gpu<NC, NP, THERMAL>::init_jacobian_structure(csr_matrix_base *jacobian)
{
  // the rows of cell_stencil, as engine_super_mp_cpu::init_jacobian_structure_mpfa
  index_t *rows = jacobian->get_rows_ptr();
  index_t *diag_ind = jacobian->get_diag_ind();
  index_t *cols = jacobian->get_cols_ind();
  rows[0] = 0;
  for (index_t i = 0; i < mesh->n_blocks; i++)
  {
    const auto &cur = mesh->cell_stencil[i];
    rows[i + 1] = rows[i] + static_cast<index_t>(cur.size());
    std::copy_n(cur.data(), cur.size(), cols + rows[i]);
    if (!std::is_sorted(cur.begin(), cur.end()))
      throw std::runtime_error("the GPU MPFA engine needs sorted stencils (cell_stencil)");
    const auto it = std::find(cur.begin(), cur.end(), i);
    if (it == cur.end())
      throw std::runtime_error("cell_stencil has no diagonal entry");
    diag_ind[i] = rows[i] + static_cast<index_t>(it - cur.begin());
  }
  return 0;
}

template <uint8_t NC, uint8_t NP, bool THERMAL>
void engine_super_mp_gpu<NC, NP, THERMAL>::refresh_extra_op_states_d()
{
  // the states of the boundary blocks, as engine_super_mp_cpu::extract_Xop
  const size_t n = std::min(mesh->pz_bounds.size(), static_cast<size_t>(N_VARS) * mesh->n_bounds);
  if (n)
    copy_data_to_device(mesh->pz_bounds.data(), X_d + static_cast<size_t>(N_VARS) * mesh->n_blocks, static_cast<int>(n));
}

template <uint8_t NC, uint8_t NP, bool THERMAL>
int engine_super_mp_gpu<NC, NP, THERMAL>::init(conn_mesh *mesh_, std::vector<ms_well *> &well_list_,
                                               std::vector<operator_set_gradient_evaluator_iface *> &acc_flux_op_set_list_,
                                               operator_set_gradient_evaluator_iface *thermal_var_etor_,
                                               sim_params *params_, timer_node *timer_)
{
  if (opt_history_matching)
    throw std::invalid_argument("adjoint gradients are not available on the GPU MPFA engine");
  if (get_n_history() > 0)
    throw std::invalid_argument("history fields are not available on the GPU MPFA engine");
  if (!mesh_->velocity_appr.empty())
    throw std::invalid_argument("velocity reconstruction is not available on the GPU MPFA engine");
  if (mesh_->offset.size() != static_cast<size_t>(mesh_->n_conns) + 1 || mesh_->cell_stencil.size() != static_cast<size_t>(mesh_->n_blocks))
    throw std::invalid_argument("the GPU MPFA engine needs the multi-point connection list (offset, stencil, cell_stencil)");
  weno_check_setup(mesh_, params_, false);

  engine_base_gpu::init_base<N_VARS>(mesh_, well_list_, acc_flux_op_set_list_, thermal_var_etor_, params_, timer_);

  // a well head row holds the head and its first body block, which the well equation replaces
  const index_t *rows = Jacobian->get_rows_ptr();
  const index_t *cols = Jacobian->get_cols_ind();
  for (ms_well *w : wells)
  {
    const index_t h = w->well_head_idx;
    if (rows[h + 1] - rows[h] != 2 || cols[rows[h]] != h || cols[rows[h] + 1] != h + 1)
      throw std::runtime_error("the GPU MPFA engine needs a well head row of [head, head + 1]");
  }

  // engine.init() runs again on the same engine (DartsModel.reset): release the arrays of the last init
  for (void *ptr : device_arrays)
    cudaFree(ptr);
  device_arrays.clear();
  bc_d = f_d = nullptr;
  mpfa = mpfa_device_view();

  // the connections of every row, the block of every stencil cell in the row of its connection, and the
  // neighbour's block when the neighbour is in the connection's stencil
  std::vector<index_t> row_offset(mesh->n_blocks + 1, 0), stencil_slot(mesh->stencil.size(), -1),
      neighbour_slot(mesh->n_conns, -1);
  for (index_t conn = 0; conn < mesh->n_conns; conn++)
  {
    const index_t row = mesh->block_m[conn];
    if (row < 0 || row >= mesh->n_blocks || (conn > 0 && row < mesh->block_m[conn - 1]))
      throw std::runtime_error("the GPU MPFA engine needs the connections sorted by block_m");
    row_offset[row + 1]++;
    const index_t *begin = cols + rows[row], *end = cols + rows[row + 1];
    for (index_t k = mesh->offset[conn]; k < mesh->offset[conn + 1]; k++)
    {
      const index_t cell = mesh->stencil[k];
      if (cell >= mesh->n_blocks)
        continue; // a boundary value
      const index_t *it = std::lower_bound(begin, end, cell);
      if (it == end || *it != cell)
        throw std::runtime_error("a stencil block is missing in its row of the Jacobian");
      stencil_slot[k] = rows[row] + static_cast<index_t>(it - begin);
      if (cell == mesh->block_p[conn])
        neighbour_slot[conn] = stencil_slot[k];
    }
  }
  std::partial_sum(row_offset.begin(), row_offset.end(), row_offset.begin());

  mpfa.n_blocks = mesh->n_blocks;
  mpfa.n_res_blocks = mesh->n_res_blocks;
  mpfa.row_offset = upload(row_offset);
  mpfa.block_p = upload(mesh->block_p);
  mpfa.neighbour_slot = upload(neighbour_slot);
  mpfa.offset = upload(mesh->offset);
  mpfa.stencil = upload(mesh->stencil);
  mpfa.stencil_slot = upload(stencil_slot);
  mpfa.tran = mesh_tran_d;
  if (mesh->tranD.size() < mesh->stencil.size() || (THERMAL && mesh->tran_heat_cond.size() < mesh->stencil.size()))
    throw std::invalid_argument("the multi-point coefficients (tranD, tran_heat_cond) do not cover the stencils");
  mpfa.tranD = upload(mesh->tranD);
  mpfa.tran_heat_cond = THERMAL ? upload(mesh->tran_heat_cond) : nullptr;
  if (mesh->rhs.size() < static_cast<size_t>(mesh->n_conns))
    throw std::invalid_argument("the multi-point gravity coefficients (rhs) do not cover the connections");
  mpfa.rhs = upload(mesh->rhs);
  if (mesh->f.size() >= static_cast<size_t>(N_VARS) * mesh->n_res_blocks)
  {
    f_d = upload(mesh->f);
    mpfa.f = f_d;
  }
  if (mesh->n_bounds > 0)
  {
    if (mesh->bc.size() < static_cast<size_t>(N_VARS) * mesh->n_bounds)
      throw std::invalid_argument("the boundary values (bc) do not cover the boundary blocks");
    bc_d = upload(mesh->bc);
    mpfa.bc = bc_d;
  }
  mpfa.poro = upload(mesh->poro);
  mpfa.hcap = upload(mesh->heat_capacity);
  mpfa.volume = upload(mesh->volume);
  mpfa.PV = PV_d;
  mpfa.RV = upload(RV);
  allocate_device_data(&cfl_max_bits_d, 1);

  if (params->transport_scheme == sim_params::WENO2)
    weno.upload<NP, WENO_FIELDS_PER_PHASE, N_VARS>(mesh, params);
  return 0;
}

template <uint8_t NC, uint8_t NP, bool THERMAL>
int engine_super_mp_gpu<NC, NP, THERMAL>::assemble_jacobian_array(value_t dt, std::vector<value_t> &X,
                                                                  csr_matrix_base *jacobian, std::vector<value_t> &RHS)
{
  if (params->phase_existence_ramp > 0)
    throw std::invalid_argument("sim_params.phase_existence_ramp is implemented for the TPFA super engines only");
  if (params->gravity_face_density != sim_params::GRAV_DENSITY_MEAN)
    throw std::invalid_argument("sim_params.gravity_face_density is implemented for the TPFA super engines only");
  timer->node["jacobian assembly"].node["kernel"].start_gpu();

  // the boundary values and the sources can change between assemblies
  if (bc_d)
    copy_data_to_device(mesh->bc.data(), bc_d, static_cast<int>(N_VARS * mesh->n_bounds));
  if (f_d)
    copy_data_to_device(mesh->f.data(), f_d, static_cast<int>(N_VARS * mesh->n_res_blocks));

  const bool weno_active = params->transport_scheme == sim_params::WENO2;
  if (weno_active)
  {
    timer->node["jacobian assembly"].node["kernel"].node["weno2 gradients"].start_gpu();
    weno.set_parameters(params);
    weno_prepare_fields_kernel<NP, NE, N_VARS, N_OPS, FLUX_OP, LAMBDA_OP, GRAV_OP, false>
        KERNEL_1D(mesh->n_res_blocks * NP, 1, 256)(mesh->n_res_blocks, op_vals_arr_d, op_ders_arr_d,
                                                   weno.field_values(), weno.field_derivatives());
    weno.reconstruct_gradients<NP, WENO_FIELDS_PER_PHASE>();
    timer->node["jacobian assembly"].node["kernel"].node["weno2 gradients"].stop_gpu();
  }
  cudaMemsetAsync(jac_values_d(), 0, sizeof(value_t) * N_VARS_SQ * jac_rows_ptr()[mesh->n_blocks]);
  cudaMemsetAsync(cfl_max_bits_d, 0, sizeof(unsigned long long));

  const auto assemble_kernel = weno_active ? assemble_mpfa_kernel<NC, NP, THERMAL, true> : assemble_mpfa_kernel<NC, NP, THERMAL, false>;
  assemble_kernel
      KERNEL_1D(mesh->n_blocks, N_VARS_SQ, 64)(mpfa, dt, params->phase_existence_tolerance, op_vals_arr_d,
                                               op_vals_arr_n_d, op_ders_arr_d, jac_values_d(), jac_diag_ind_d(),
                                               RHS_d, weno.view, cfl_max_bits_d);

  // CFL of the step and the WENO2 fallback counts of this assembly
  unsigned long long cfl_bits = 0;
  cudaMemcpy(&cfl_bits, cfl_max_bits_d, sizeof(cfl_bits), cudaMemcpyDeviceToHost);
  std::memcpy(&CFL_max, &cfl_bits, sizeof(CFL_max));
  CFL_max *= dt;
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
    copy_data_within_device(jac_values_d() + jac_rows_ptr()[w->well_head_idx] * N_VARS * N_VARS,
                            jac_wells_d + 2 * N_VARS * N_VARS * i_w, 2 * N_VARS * N_VARS);
    i_w++;
  }
  timer->node["jacobian assembly"].node["wells"].stop_gpu();
  return 0;
}
