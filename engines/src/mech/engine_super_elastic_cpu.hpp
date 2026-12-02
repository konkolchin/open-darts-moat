#ifndef ENGINE_SUPER_ELASTIC_CPU_HPP
#define ENGINE_SUPER_ELASTIC_CPU_HPP

#include <vector>
#include <array>
#include <unordered_map>
#include <fstream>
#include <iostream>
#include <type_traits>

#include "globals.h"
#include "ms_well.h"
#include "engine_base.h"
#include "evaluator_iface.h"
#include "mech/contact.h"
#include "../../discretizer/src/mech_discretizer.h"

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
class engine_super_elastic_cpu : public engine_base
{
public:
  /// @brief Compile-time evaluation of discretizer type.
  using DiscretizerType = typename std::conditional<THERMAL,
    dis::MechDiscretizer<dis::MechDiscretizerMode::THERMOPOROELASTIC>,
    dis::MechDiscretizer<dis::MechDiscretizerMode::POROELASTIC>>::type;
protected:
  /// @brief Pointer to discretizer required for the evaluation of stresses and velocities.
  DiscretizerType* discr;
public:
  // number of components
  const static uint8_t NC_ = NC;
  // number of phases
  const static uint8_t NP_ = NP;
  // number of primary variables : [P, Z_1, ... Z_(NC-1), T]
  const static uint8_t N_VARS = NC_ + THERMAL + ND;
  // number of equations
  const static uint8_t NE = NC_ + THERMAL;
  // order of primary variables:
  const static uint8_t P_VAR = 0;
  const static uint8_t Z_VAR = 1;
  const static uint8_t T_VAR = NC;
  const static uint8_t U_VAR = NE;
  // size of transmissibility block
  const static uint8_t NT = ND + 1 + THERMAL;
  // order of variables in transmissibility block
  const static uint8_t U_VAR_T = 0;
  const static uint8_t P_VAR_T = 3;
  // number of boundary conditions
  const static uint8_t N_BC_VARS = 1 + THERMAL + ND;
  // order of boundary conditions
  const static uint8_t P_BC_VAR = 0;
  const static uint8_t T_BC_VAR = THERMAL;
  const static uint8_t U_BC_VAR = 1 + THERMAL;

  // dimension of state space
  const static uint8_t N_STATE = NC_ + THERMAL;

  // number of operators: NE accumulation operators, NE*NP flux operators, NP density, NP up_constant, NE*NP gradient,
  //                      NE kinetic rate operators, 2*NP gravity and capillarity, NP permeability multipliers, NP phase mobility,
  //                      NP saturation, NP enthalpy, 2 temperature and pressure
  const static uint16_t N_OPS = NE /*acc*/ + NE * NP /*flux*/ + NP /*density*/ + NP /*UPSAT*/ + NE * NP /*gradient*/ +
                                NE /*kinetic*/ + 2 * NP /*gravpc*/ + NP /*permeability multiplier per phase*/ + NP /*phase mobility*/ +
                                NP /*saturation*/ + NP /* enthalpy */ + 2 /*temperature and pressure*/ + 1 /*rock density*/;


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
  const static uint16_t ROCK_DENS = NE + NE * NP + NP + NP + NE * NP + NE + 2 * NP + NP + NP + NP + NP + 2;

  // mapping
  // from transmissibility order of unknowns
  // to the order of unknowns in simulation
  const static uint8_t T2U[5];
  const static uint8_t BC2U[5];

  // IMPORTANT: all constants above have to be in agreement with acc_flux_op_set

  // Define extra class property stoichiometric coefficient of the reaction (now hard coded, but has to become input?, maybe required to be placed somewhere else?):
  std::vector<index_t> stoich_coef;

  // number of variables per jacobian matrix block
  const static uint16_t N_VARS_SQ = N_VARS * N_VARS;

  uint8_t get_n_vars() const { return N_VARS; };
  uint16_t get_n_ops() const  { return N_OPS; };
  uint8_t get_n_comps() const  { return NC; };
  uint8_t get_z_var_idx() const  { return Z_VAR; };
  uint8_t get_n_state() const { return N_STATE; };

  engine_super_elastic_cpu()
  {
    if (THERMAL)
    {
      engine_name = std::to_string(NP) + "-phase " + std::to_string(NC) + "-component non-isothermal poroelasticity with kinetic reaction and diffusion CPU engine";
    }
    else
    {
      engine_name = std::to_string(NP) + "-phase " + std::to_string(NC) + "-component isothermal poroelasticity with kinetic reaction and diffusion CPU engine";
    }
  };

  int init(conn_mesh *mesh_, std::vector<ms_well *> &well_list_,
           std::vector<operator_set_gradient_evaluator_iface *> &acc_flux_op_set_list_,
           operator_set_gradient_evaluator_iface* thermal_var_etor_,
           sim_params *params_, timer_node *timer_);

  int init_base(conn_mesh *mesh_, std::vector<ms_well *> &well_list_,
	  std::vector<operator_set_gradient_evaluator_iface *> &acc_flux_op_set_list_,
      operator_set_gradient_evaluator_iface* thermal_var_etor_,
	  sim_params *params_, timer_node *timer_);

  int init_jacobian_structure_pme(csr_matrix_base *jacobian);
  int assemble_jacobian_array(value_t dt, std::vector<value_t> &X, csr_matrix_base *jacobian, std::vector<value_t> &RHS);
  int eval_stresses_and_velocities();

  int solve_linear_equation();
  //void apply_obl_axis_local_correction(std::vector<value_t> &X, std::vector<value_t> &dX);
  int assemble_linear_system(value_t deltat);
  using engine_base::post_newtonloop;
  int post_newtonloop(value_t deltat, value_t time, index_t converged);

  /// @brief vector of variables in the current timestep provided for operator evaluation
  std::vector<value_t> Xop;
  void extract_Xop();

  std::vector<value_t> calc_newton_dev_L2();
  std::vector<value_t> calc_newton_dev();
  double calc_well_residual_L2();
  int apply_newton_update(value_t dt);

  value_t dev_u,		dev_p,		dev_e,		dev_z[NC], dev_g;
  value_t dev_u_prev,	dev_p_prev, dev_e_prev, dev_z_prev[NC], dev_g_prev, well_residual_prev_dt;
  // well residual of the current timestep (engine-internal convergence tracking)
  value_t well_residual_last_dt;

  int adjoint_gradient_assembly(value_t dt, std::vector<value_t>& X, csr_matrix_base* jacobian, std::vector<value_t>& RHS);

  void set_discretizer(DiscretizerType* _discr);

public:

  std::vector<value_t> eps_vol;

  /// @brief Vector storing Darcy fluxes.
  std::vector<value_t> darcy_fluxes;

  /// @brief Vector storing fluid fluxes caused by matrix movement.
  std::vector<value_t> structural_movement_fluxes;

  /// @brief Vector storing heat conduction fluxes.
  std::vector<value_t> fourier_fluxes;

  /// @brief Vector storing molecular diffusion fluxes.
  std::vector<value_t> fick_fluxes;

  /// @brief Vectors storing pure elastic forces at this and previous time steps.
  std::vector<value_t> hooke_forces, hooke_forces_n;

  /// @brief Vectors storing pore pressure-induced forces at this and previous time steps.
  std::vector<value_t> biot_forces, biot_forces_n;

  /// @brief Vectors storing thermally-induced forces at this and previous time steps.
  std::vector<value_t> thermal_forces, thermal_forces_n;

  /// @brief Vector storing cell-centered total stresses in Voigt notation.
  std::vector<value_t> total_stresses;

  /// @brief Vector storing cell-centered effective Biot stresses in Voigt notation.
  std::vector<value_t> effective_stresses;

  /// @brief Vector storing cell-centered Darcy velocities.
  std::vector<value_t> darcy_velocities;

  std::vector<value_t> Xref, Xn_ref;
  bool FIND_EQUILIBRIUM;
  std::vector<pm::contact> contacts;
  pm::ContactSolver contact_solver;
  // empty reference arrays passed to the (pm-shared) contact return-mapping; unused in the mech scheme
  std::vector<value_t> contact_empty_ref;
  std::vector<index_t> geomechanics_mode;
  std::array<value_t, ND> gravity;

  // row equilibration of the Jacobian/RHS (essential for contact: the fault penalty rows ~1e13 dwarf
  // the matrix stiffness rows ~1e5, so without scaling the linear solve produces garbage updates)
  bool SCALE_ROWS;
  // with SCALE_ROWS, equilibrate only the displacement rows of the fault cells (the gap equations).
  // Those are the rows that need it, and a block preconditioner that eliminates the gap unknowns
  // through their diagonal blocks (FS-CPR with n_fracs > 0) is invariant to their row scaling. The
  // flow and momentum rows keep their physical scale: a cell-varying left scaling of them weakens
  // the Galerkin coarse grids of the AMG stages.
  bool SCALE_ROWS_FAULT_ONLY;
  std::vector<value_t> max_row_values;
  void scale_rows(csr_matrix_base* jacobian);

  // damped Newton for contact: when the residual stops decreasing (stick/slip chatter on a
  // bi-material fault produces a limit cycle), under-relax the update by this factor to break it.
  // <= 0 disables. Applied only when contacts are present.
  value_t contact_newton_damping;

  void apply_global_chop_correction_new(std::vector<value_t> &X, std::vector<value_t> &dX);
  void apply_global_chop_correction(std::vector<value_t> &X, std::vector<value_t> &dX);

  void apply_obl_axis_local_correction(std::vector<value_t> &X, std::vector<value_t> &dX);
};

#include "engine_super_elastic_cpu.tpp"

#endif /* ENGINE_SUPER_ELASTIC_CPU_HPP */
