#ifndef GPU_SIMULATOR_SUPER_MP_HPP
#define GPU_SIMULATOR_SUPER_MP_HPP

#include <vector>
#include <string>
#include <stdexcept>

#include "globals.h"
#include "ms_well.h"
#include "engine_base_gpu.h"
#ifdef OPENDARTS_LINEAR_SOLVERS
#include "csr_matrix.hpp"
#include "linsolv_iface.hpp"
#else
#include "csr_matrix.h"
#include "linsolv_iface.h"
#endif
#include "evaluator_iface.h"
#include "gpu_assembly_tools.cuh"
#include "weno_reconstruction.hpp"
#include "weno_reconstruction_gpu.cuh"

// Device arrays of the multi-point flux approximation read by the assembly kernel.
struct mpfa_device_view
{
  index_t n_blocks = 0;
  index_t n_res_blocks = 0;
  const index_t *row_offset = nullptr;     // [n_blocks + 1] connections of every row (sorted by block_m)
  const index_t *block_p = nullptr;        // [n_conns] the other block of the connection
  const index_t *neighbour_slot = nullptr; // [n_conns] block of block_p in the row, -1 when it is not in the stencil
  const index_t *offset = nullptr;         // [n_conns + 1] stencil of every connection
  const index_t *stencil = nullptr;        // [n_stencil] blocks and boundary values (>= n_blocks) of the stencils
  const index_t *stencil_slot = nullptr;   // [n_stencil] block of the stencil entry in the row, -1 for a boundary value
  const value_t *tran = nullptr;           // [n_stencil] Darcy flux coefficients
  const value_t *tranD = nullptr;          // [n_stencil] diffusion coefficients
  const value_t *tran_heat_cond = nullptr; // [n_stencil] heat conduction coefficients
  const value_t *rhs = nullptr;            // [n_conns] gravity coefficient of the Darcy flux
  const value_t *f = nullptr;              // [n_res_blocks * N_VARS] volumetric sources, nullptr if none
  const value_t *bc = nullptr;             // [n_bounds * N_VARS] boundary values
  const value_t *poro = nullptr;
  const value_t *hcap = nullptr;
  const value_t *volume = nullptr;
  const value_t *PV = nullptr;
  const value_t *RV = nullptr;
};

// Multi-point flux engine assembled on the GPU: the device counterpart of engine_super_mp_cpu, with SPU
// or WENO2 transport. Adjoint gradients, flux output, velocity reconstruction and history fields are
// not available.
template <uint8_t NC, uint8_t NP, bool THERMAL>
class engine_super_mp_gpu : public engine_base_gpu
{
public:
  // number of components
  const static uint8_t NC_ = NC;
  // number of phases
  const static uint8_t NP_ = NP;
  // number of primary variables : [P, Z_1, ... Z_(NC-1), T]
  const static uint8_t N_VARS = NC + THERMAL;
  // number of equations
  const static uint8_t NE = N_VARS;
  // order of primary variables:
  const static uint8_t P_VAR = 0;
  const static uint8_t Z_VAR = 1;
  const static uint8_t T_VAR = NC;

  const static uint8_t N_STATE = NC_ + THERMAL;

  // the operators of engine_super_mp_cpu, in the same order
  const static uint16_t N_OPS = NE /*acc*/ + NE * NP /*flux*/ + NP /*density*/ + NP /*UPSAT*/ + NE * NP /*gradient*/ +
                                NE /*kinetic*/ + 2 * NP /*gravpc*/ + NP /*permeability multiplier per phase*/ + NP /*phase mobility*/ +
                                NP /*saturation*/ + NP /* enthalpy */ + 2 /*temperature and pressure*/;
  const static uint16_t ACC_OP = 0;
  const static uint16_t FLUX_OP = NE;
  const static uint16_t DENS_OP = NE + NE * NP;
  const static uint16_t UPSAT_OP = NE + NE * NP + NP;
  const static uint16_t GRAD_OP = NE + NE * NP + NP + NP;
  const static uint16_t KIN_OP = NE + NE * NP + NP + NP + NE * NP;
  const static uint16_t GRAV_OP = NE + NE * NP + NP + NP + NE * NP + NE;
  const static uint16_t PC_OP = NE + NE * NP + NP + NP + NE * NP + NE + NP;
  const static uint16_t MULT_OP = NE + NE * NP + NP + NP + NE * NP + NE + 2 * NP;
  const static uint16_t LAMBDA_OP = NE + NE * NP + NP + NP + NE * NP + NE + 2 * NP + NP;
  const static uint16_t SAT_OP = NE + NE * NP + NP + NP + NE * NP + NE + 2 * NP + NP + NP;
  const static uint16_t ENTH_OP = NE + NE * NP + NP + NP + NE * NP + NE + 2 * NP + NP + NP + NP;
  const static uint16_t TEMP_OP = NE + NE * NP + NP + NP + NE * NP + NE + 2 * NP + NP + NP + NP + NP;
  const static uint16_t PRES_OP = NE + NE * NP + NP + NP + NE * NP + NE + 2 * NP + NP + NP + NP + NP + 1;

  // number of variables per jacobian matrix block
  const static uint16_t N_VARS_SQ = N_VARS * N_VARS;

  // WENO2 cell fields per phase: lambda and lambda * beta[NE]; this engine has no potential energy term
  const static uint8_t WENO_FIELDS_PER_PHASE = 1 + NE;

  uint8_t get_n_vars() const override { return N_VARS; };
  uint16_t get_n_ops() const override { return N_OPS; };
  uint8_t get_n_comps() const override { return NC; };
  uint8_t get_z_var_idx() const override { return Z_VAR; };

  engine_super_mp_gpu()
  {
    engine_name = std::to_string(NP) + "-phase " + std::to_string(NC) + "-component " +
                  (THERMAL ? "non-isothermal" : "isothermal") +
                  " flow with diffusion GPU engine with multi-point approximation";
  };

  ~engine_super_mp_gpu()
  {
    for (void *ptr : device_arrays)
      cudaFree(ptr);
    free_device_data(cfl_max_bits_d);
  }

  int init(conn_mesh *mesh_, std::vector<ms_well *> &well_list_,
           std::vector<operator_set_gradient_evaluator_iface *> &acc_flux_op_set_list_,
           operator_set_gradient_evaluator_iface *thermal_var_etor_, sim_params *params_, timer_node *timer_) override;

  int assemble_jacobian_array(value_t dt, std::vector<value_t> &X, csr_matrix_base *jacobian,
                              std::vector<value_t> &RHS) override;
  int adjoint_gradient_assembly(value_t, std::vector<value_t> &, csr_matrix_base *, std::vector<value_t> &) override
  {
    throw std::runtime_error("adjoint gradients are not available on the GPU MPFA engine");
  }
  void enable_flux_output() override
  {
    throw std::invalid_argument("flux output is not available on the GPU MPFA engine");
  }

  // the Jacobian has the rows of mesh->cell_stencil
  index_t jacobian_capacity() const override;
  int init_jacobian_structure(csr_matrix_base *jacobian) override;
  // boundary states: their operators are evaluated after the n_blocks unknowns
  index_t n_extra_op_blocks() const override { return mesh->n_bounds; }
  void refresh_extra_op_states_d() override;

  uint64_t weno_geometry_fallback_count = 0;
  uint64_t weno_bound_fallback_count = 0;

private:
  mpfa_device_view mpfa;
  value_t *bc_d = nullptr;
  value_t *f_d = nullptr;
  unsigned long long *cfl_max_bits_d = nullptr;
  weno_device_data weno;
  std::vector<void *> device_arrays; // freed by the destructor

  template <typename T>
  T *upload(const std::vector<T> &host);
};

#include "engine_super_mp_gpu.tpp"

#endif /* GPU_SIMULATOR_SUPER_MP_HPP */
