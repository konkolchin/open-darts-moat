#ifndef D240CA8D_F200_4D4A_9312_42994D1DFBC7
#define D240CA8D_F200_4D4A_9312_42994D1DFBC7

#include <string>
#include <vector>
#include <array>
#include <fstream>
#include <iostream>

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

template <uint8_t NC, uint8_t NP, bool THERMAL>
class engine_super_gpu : public engine_base_gpu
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

  // number of operators: NE accumulation operators, NE*NP flux operators, NP density, NP up_constant, NE*NP gradient,
  //                      NE kinetic rate operators, 2*NP gravity and capillarity, NP permeability multipliers, NP phase mobility,
  //                      NP saturation, NP enthalpy, 2 temperature and pressure
  const static uint16_t N_OPS = NE /*acc*/ + NE * NP /*flux*/ + NP /*density*/ + NP /*UPSAT*/ + NE * NP /*gradient*/ +
                                NE /*kinetic*/ + 2 * NP /*gravpc*/ + NP /*permeability multiplier per phase*/ + NP /*phase mobility*/ +
                                NP /*saturation*/ + NP /* enthalpy */ + 2 /*temperature and pressure*/;


  // order of operators:
  const static uint16_t ACC_OP = 0;
  const static uint16_t FLUX_OP = NE;
  // diffusion
  const static uint16_t DENS_OP = NE + NE * NP;
  const static uint16_t UPSAT_OP = NE + NE * NP + NP;
  const static uint16_t GRAD_OP = NE + NE * NP + NP + NP;
  // kinetic reaction
  const static uint16_t KIN_OP = NE + NE * NP + NP + NP + NE * NP;
  // extra operators
  const static uint16_t GRAV_OP = NE + NE * NP + NP + NP + NE * NP + NE;
  const static uint16_t PC_OP = NE + NE * NP + NP + NP + NE * NP + NE + NP;
  const static uint16_t MULT_OP = NE + NE * NP + NP + NP + NE * NP + NE + 2 * NP;  // NP: one per phase
  const static uint16_t LAMBDA_OP = NE + NE * NP + NP + NP + NE * NP + NE + 2 * NP + NP;
  const static uint16_t SAT_OP = NE + NE * NP + NP + NP + NE * NP + NE + 2 * NP + NP + NP;
  const static uint16_t ENTH_OP = NE + NE * NP + NP + NP + NE * NP + NE + 2 * NP + NP + NP + NP;
  const static uint16_t TEMP_OP = NE + NE * NP + NP + NP + NE * NP + NE + 2 * NP + NP + NP + NP + NP;
  const static uint16_t PRES_OP = NE + NE * NP + NP + NP + NE * NP + NE + 2 * NP + NP + NP + NP + NP + 1;

  // IMPORTANT: all constants above have to be in agreement with acc_flux_op_set

  // number of variables per jacobian matrix block
  const static uint16_t N_VARS_SQ = N_VARS * N_VARS;

  // for some reason destructor is not picked up by recursive instantiator when defined in cu file, so put it here
  ~engine_super_gpu()
  {
    // Device arrays allocated in engine_super_gpu::init (always) ...
    free_device_data(RV_d);
    free_device_data(mesh_tranD_d);
    free_device_data(mesh_hcap_d);
    free_device_data(mesh_rcond_d);
    free_device_data(mesh_poro_d);
    free_device_data(mesh_kin_factor_d);
    free_device_data(mesh_grav_coef_d);
    free_device_data(mesh_cell_spe_d);
    free_device_data(grad_active_d);
    // ... and the adjoint-assembly buffers (only under opt_history_matching;
    // nullptr-initialised, so freeing when unused is a safe no-op).
    free_device_data(dg_dx_n_temp_values_d);
    free_device_data(dg_dT_general_values_d);
    free_device_data(conn_index_to_one_way_d);
    free_device_data(conn_row_offset_d);
    free_device_data(mesh_block_p_d);
    free_device_data(conn_slot_d);
    free_device_data(cfl_max_bits_d);
    // ... and the IHU face data (flux_scheme "ihu" only)
    free_device_data(ihu_conn_face_d);
    free_device_data(ihu_faces_d);
    free_device_data(ihu_face_values_d);
  }

  uint8_t get_n_vars() const override { return N_VARS; };
  uint16_t get_n_ops() const override { return N_OPS; };
  uint8_t get_n_comps() const override { return NC; };
  uint8_t get_z_var_idx() const override { return Z_VAR; };

  // IHU (ihu_flux.hpp) affects connections between reservoir cells of one property region; connections between
  // regions and well connections retain PPU.
  std::string flux_scheme = "ppu";
  value_t ihu_smoothing = 2.0;
  value_t ihu_reference_density = 1000.0; // kg/m3; fixed normalization, not a gravity density

  engine_super_gpu()
  {
    if (THERMAL)
    {
      engine_name = std::to_string(NP) + "-phase " + std::to_string(NC) + "-component non-isothermal flow with kinetic reaction and diffusion GPU engine";
    }
    else
    {
      engine_name = std::to_string(NP) + "-phase " + std::to_string(NC) + "-component isothermal flow with kinetic reaction and diffusion GPU engine";
    }
  };

  //inline index_t get_z_idx(char c, index_t block_idx) { return block_idx * N_VARS + c + 1; };

  int init(conn_mesh *mesh_, std::vector<ms_well *> &well_list_,
           std::vector<operator_set_gradient_evaluator_iface *> &acc_flux_op_set_list_,
           operator_set_gradient_evaluator_iface* thermal_var_etor_,
           sim_params *params_, timer_node *timer_) override;

  int assemble_jacobian_array(value_t dt, std::vector<value_t> &X, csr_matrix_base *jacobian, std::vector<value_t> &RHS) override;
  int adjoint_gradient_assembly(value_t dt, std::vector<value_t>& X, csr_matrix_base* jacobian, std::vector<value_t>& RHS) override;

  // Native GPU CPRA adjoint stack (device GMRES + CPR with a second AMGX
  // instance on P^T + transposed cuSPARSE block-ILU(0)); available when AMGX
  // is built, otherwise returns -1 like the base.
  int set_adjoint_solver_cpra_gpu(int restart = 150) override;

public:
  // Default-initialized so the destructor can free_device_data() safely even
  // when init() did not run. cudaFree(nullptr) is a documented no-op.
  value_t *RV_d = nullptr;              // [n_blocks] rock volumes for each block
  value_t *mesh_tranD_d = nullptr;      // [n_conns] transmissibility and diffusive transmissibility for each (duplicated) connection
  value_t *mesh_hcap_d = nullptr;       // [n_blocks] rock heat capacity for each block
  value_t *mesh_rcond_d = nullptr;      // [n_blocks] rock heat conduction for each block
  value_t *mesh_poro_d = nullptr;       // [n_blocks] porosity for each block
  value_t *mesh_kin_factor_d = nullptr; // [n_blocks] kin factor for each block
  value_t *mesh_grav_coef_d = nullptr;  // [n_conns] porosity for each block
  value_t *mesh_cell_spe_d = nullptr;   // [n_blocks] specific potential energy for each block
  int *grad_active_d = nullptr;         // [2] any reservoir block has a non-zero gradient (chi) operator or
                                        //     derivative in the mass rows / in the energy row (sticky, set once)

  // Device-side adjoint assembly buffers (allocated under opt_history_matching,
  // used by adjoint_gradient_assembly_kernel; see engine_super_gpu.tpp).
  value_t *dg_dx_n_temp_values_d = nullptr; // [(n_conns+n_blocks)*N_VARS^2] block values of dg/dx^n
  value_t *dg_dT_general_values_d = nullptr; // [n_conns*N_VARS] scalar values of dg/dT
  index_t *conn_index_to_one_way_d = nullptr; // [n_conns] connection -> one-way (interface) index

  // Physical connections of every row and the BCSR block of each connection's neighbour: copies of
  // conn_mesh::physical_row_offset, block_p and connection_jacobian_slot, checked in init against the Jacobian
  // structure, which may hold more columns than neighbours (WENO2 stencils).
  index_t *conn_row_offset_d = nullptr;       // [n_blocks + 1]
  index_t *mesh_block_p_d = nullptr;          // [n_conns]
  index_t *conn_slot_d = nullptr;             // [n_conns]
  unsigned long long *cfl_max_bits_d = nullptr; // CFL of the last assembly, as the bits of a non-negative double

  // WENO2 data on the device, uploaded by init when the transport scheme is WENO2
  weno_device_data weno;
  uint64_t weno_geometry_fallback_count = 0;
  uint64_t weno_bound_fallback_count = 0;

  // IHU faces (ihu_faces in ihu_flux.hpp), set up at the first IHU assembly
  bool ihu_faces_ready = false;
  index_t ihu_n_faces = 0;
  index_t *ihu_conn_face_d = nullptr;   // [n_conns] face of every connection, -1: PPU
  index_t *ihu_faces_d = nullptr;       // [3 * n_faces] connection, smaller and larger block of every face
  value_t *ihu_face_values_d = nullptr; // [n_faces * ihu_face_values_size()] ihu_face_kernel results
};

#include "engine_super_gpu.tpp"
#endif /* D240CA8D_F200_4D4A_9312_42994D1DFBC7 */
