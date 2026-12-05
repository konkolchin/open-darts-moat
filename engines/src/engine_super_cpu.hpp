#ifndef CPU_SIMULATOR_SUPER_HPP
#define CPU_SIMULATOR_SUPER_HPP

#include <vector>
#include <array>
#include <cstdint>
#include <unordered_map>
#include <fstream>
#include <iostream>

#include "globals.h"
#include "ms_well.h"
#include "engine_base.h"
#include "weno_reconstruction.hpp"
#include "evaluator_iface.h"

#ifdef OPENDARTS_LINEAR_SOLVERS
#include "csr_matrix.hpp"
#include "linsolv_iface.hpp"
#else
#include "csr_matrix.h"
#include "linsolv_iface.h"
#endif // OPENDARTS_LINEAR_SOLVERS

#ifdef OPENDARTS_LINEAR_SOLVERS
using namespace opendarts::linear_solvers;
#endif // OPENDARTS_LINEAR_SOLVERS


template <uint8_t NC, uint8_t NP, bool THERMAL>
class engine_super_cpu : public engine_base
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
  const static uint8_t P_VAR = 0;    // Index for pressure
  const static uint8_t Z_VAR = 1;    // Index for first component in composition
  const static uint8_t T_VAR = NC;   // Index for thermal variable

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

  // Define extra class property stoichiometric coefficient of the reaction (now hard coded, but has to become input?, maybe required to be placed somewhere else?):
  std::vector<index_t> stoich_coef;

  // Phase velocities at all connections including DFM wells
  std::vector<value_t> one_way_phase_vels;
  std::vector<value_t> phase_vels;
  std::vector<value_t> phases_vels;

  // Derivatives of phase velocities at all connections including DFM wells
  const static uint8_t vel_der_size = N_VARS * 2;   // multiplied by 2 because velocity at connection is differentiated with respect to primary vars of two adjacent blocks
  std::vector<value_t> one_way_phase_vels_ders;
  std::vector<value_t> two_way_phase_vels_ders;
  std::vector<value_t> phase_vels_ders;
  std::vector<value_t> phases_vels_ders;

  // number of variables per jacobian matrix block
  const static uint16_t N_VARS_SQ = N_VARS * N_VARS;

  const static uint8_t WENO_FIELDS_PER_PHASE = 1 + NE + (THERMAL ? 1 : 0);
  const static uint8_t WENO_LAMBDA_FIELD = 0;
  const static uint8_t WENO_FLUX_FIELD = 1;
  const static uint8_t WENO_POTENTIAL_FIELD = 1 + NE;

  // Cell-centred, state-dependent products formed from OBL values once per
  // nonlinear assembly.  Geometry and scatter indices remain in conn_mesh.
  std::vector<value_t> weno_field_values;
  std::vector<value_t> weno_field_derivatives;

  // Cumulative diagnostics.  Geometry fallback counts phase-face uses that
  // intentionally retain SPU; bound fallback counts rejected reconstructions.
  uint64_t weno_geometry_fallback_count = 0;
  uint64_t weno_bound_fallback_count = 0;

  uint8_t get_n_vars() const override { return N_VARS; };
  uint16_t get_n_ops() const override { return N_OPS; };
  uint8_t get_n_comps() const override { return NC; };
  uint8_t get_z_var_idx() const override { return Z_VAR; };

  // IHU (ihu_flux.hpp) affects connections between reservoir cells of one property region; connections between
  // regions and well connections retain PPU.
  std::string flux_scheme = "ppu";
  value_t ihu_smoothing = 2.0;
  value_t ihu_reference_density = 1000.0; // kg/m3; fixed normalization, not a gravity density

  // A gradient (chi) operator has been seen in a mass row / in the energy row of some reservoir block: the
  // diffusion / conduction block of the assembly is only skipped for rows that never had one (exact zeros).
  // Sticky: once seen, the row keeps the full assembly path and is not scanned again.
  bool grad_mass_seen = false;
  bool grad_energy_seen = false;

  // If enthalpy is the primary var, the following axis bounds are also used
  value_t min_axis_temp;  // OBL axis min for temperature
  value_t max_axis_temp;  // OBL axis max for temperature

  engine_super_cpu()
  {
    if (THERMAL)
    {
      engine_name = std::to_string(NP) + "-phase " + std::to_string(NC) + "-component non-isothermal flow with kinetic reaction and diffusion CPU engine";
    }
    else
    {
      engine_name = std::to_string(NP) + "-phase " + std::to_string(NC) + "-component isothermal flow with kinetic reaction and diffusion CPU engine";
    }
  };

  int init(conn_mesh *mesh_, std::vector<ms_well *> &well_list_,
           std::vector<operator_set_gradient_evaluator_iface *> &acc_flux_op_set_list_,
           operator_set_gradient_evaluator_iface* thermal_var_etor_,
           sim_params *params_, timer_node *timer_);

  int assemble_jacobian_array(value_t dt, std::vector<value_t> &X, csr_matrix_base *jacobian, std::vector<value_t> &RHS);
  template <uint8_t GRAV_DENS, bool IHU> // sim_params::gravity_face_density, flux_scheme == "ihu"
  int assemble_jacobian_array(value_t dt, std::vector<value_t> &X, csr_matrix_base *jacobian, std::vector<value_t> &RHS);

  bool reconstruct_weno_scalar(index_t target_cell, uint8_t phase, uint8_t field,
                               const value_t *candidate_face_coefficient,
                               bool require_nonnegative, bool need_derivatives,
                               WenoReconstruction &result) const
  {
    return weno_reconstruct_scalar<NP, WENO_FIELDS_PER_PHASE>(
      mesh, params, weno_field_values, target_cell, phase, field,
      candidate_face_coefficient, require_nonnegative, need_derivatives, result);
  }

  //double calc_newton_residual();

  int adjoint_gradient_assembly(value_t dt, std::vector<value_t>& X, csr_matrix_base* jacobian, std::vector<value_t>& RHS);

  void update_two_way_phase_vels_and_ders();

  void apply_thermal_var_correction(std::vector<value_t>& X, std::vector<value_t>& dX) override;

  void enable_flux_output();

private:
  // IHU faces (ihu_faces) and their fluxes and derivatives, evaluated once per face in an assembly
  struct ihu_face_t
  {
    value_t flux[2][NE], der_i[NE][N_VARS], der_j[NE][N_VARS], volume_flux[2];
  };
  std::vector<index_t> ihu_conn_face, ihu_face_conn;
  std::vector<ihu_face_t> ihu_face_results;
  bool ihu_faces_ready = false;
};

#include "engine_super_cpu.tpp"

#endif
