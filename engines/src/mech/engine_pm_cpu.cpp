#include <stdexcept>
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

#include "mech/engine_pm_cpu.hpp"

const value_t engine_pm_cpu::BAR_DAY2_TO_PA_S2 = 86400.0 * 86400.0 * 1.E+5;

engine_pm_cpu::engine_pm_cpu()
{
  engine_name = "Single phase " + std::to_string(NC_) + "-component isothermal poromechanics CPU engine";
  t_dim = m_dim = x_dim = p_dim = 1.0;
}

engine_pm_cpu::~engine_pm_cpu()
{
  for (auto& ls : linear_solvers)
	delete ls;
  linear_solver = nullptr;
}

int engine_pm_cpu::init(conn_mesh *mesh_, std::vector<ms_well *> &well_list_,
						std::vector<operator_set_gradient_evaluator_iface *> &acc_flux_op_set_list_,
	                    operator_set_gradient_evaluator_iface* thermal_var_etor_,
						sim_params *params_, timer_node *timer_)
{
	newton_update_coefficient = 1.0;
	dev_u = dev_p = well_residual_last_dt = std::numeric_limits<value_t>::infinity();
	output_counter = 0;
	FIND_EQUILIBRIUM = false;
	contact_solver = pm::RETURN_MAPPING;
	TIME_DEPENDENT_DISCRETIZATION = false;
	SCALE_ROWS = false;
	SCALE_DIMLESS = false;
	geomechanics_mode.resize(mesh_->n_blocks, 0);
	dt1 = 0.0;
	momentum_inertia = 0.0;
	EXPLICIT_SCHEME = false;
	active_linear_solver_id = 0;
	// time integration of the inertia term: legacy backward Euler by default
	time_integration = BACKWARD_EULER;
	newmark_gamma = 0.5;
	newmark_beta = 0.25;
	alpha_f = alpha_m = 0.0;
	kv_damping = 0.0;
	bathe_gamma = 0.5;
	bathe_substep = 1;

	init_base(mesh_, well_list_, acc_flux_op_set_list_, thermal_var_etor_, params_, timer_);
	// publish the assembled Jacobian to Python (as engine_super_elastic_cpu does),
	// so the Python-resident solvers (PETSc / Pardiso) can read the block-CSR arrays
	this->expose_jacobian();
	return 0;
}

int engine_pm_cpu::init_base(conn_mesh* mesh_, std::vector<ms_well*>& well_list_,
  std::vector<operator_set_gradient_evaluator_iface*>& acc_flux_op_set_list_,
  operator_set_gradient_evaluator_iface* thermal_var_etor_,
  sim_params* params_, timer_node* timer_)
{
  time_t rawtime;
  struct tm* timeinfo;
  char buffer[1024];

  mesh = mesh_;
  wells = well_list_;
  acc_flux_op_set_list = acc_flux_op_set_list_;
  thermal_var_etor = thermal_var_etor_;
  params = params_;
  timer = timer_;

  // Instantiate Jacobian
  if (!Jacobian)
  {
#ifdef OPENDARTS_LINEAR_SOLVERS
	Jacobian = new block_csr_matrix; // unified block-CSR matrix (section 12)
#else
	Jacobian = new csr_matrix<N_VARS>;
	Jacobian->type = MATRIX_TYPE_CSR_FIXED_STRUCTURE;
#endif
  }

  // figure out if this is GPU engine from its name.
  int is_gpu_engine = engine_name.find(" GPU ") != std::string::npos;

  // allocate Jacobian
  // if (!is_gpu_engine)
  {
	// for CPU engines we need full init
#ifdef OPENDARTS_LINEAR_SOLVERS
	(static_cast<block_csr_matrix *>(Jacobian))->init(mesh_->n_blocks, mesh_->n_blocks, N_VARS, mesh_->n_links);
	Jacobian->type = MATRIX_TYPE_CSR_FIXED_STRUCTURE; // set after init() (init resets type)
#else
	(static_cast<csr_matrix<N_VARS> *>(Jacobian))->init(mesh_->n_blocks, mesh_->n_blocks, N_VARS, mesh_->n_links);
#endif
  }
  // else
  // {
  //   // for GPU engines we need only structure - rows_ptr and cols_ind
  //   // they are filled on CPU and later copied to GPU
  //   (static_cast<csr_matrix<N_VARS> *>(Jacobian))->init_struct(mesh_->n_blocks, mesh_->n_blocks, mesh_->n_conns + mesh_->n_blocks);
  // }
#ifdef WITH_GPU
  if (params->linear_type >= params->GPU_GMRES_CPR_AMGX_ILU)
  {
#ifndef OPENDARTS_LINEAR_SOLVERS
	(static_cast<csr_matrix<N_VARS> *>(Jacobian))->init_device(mesh_->n_blocks, mesh_->n_links);
#endif
	// block_csr_matrix allocates device storage lazily via dual_array; no
	// explicit init_device call.
  }
#endif

  // create linear solvers
  for (const auto& param : ls_params)
  {
	switch (param.linear_type)
	{
#ifndef OPENDARTS_LINEAR_SOLVERS
	  case sim_params::CPU_GMRES_CPR_AMG:
	  {
		linear_solvers.push_back(new linsolv_bos_gmres<N_VARS>);
		linsolv_iface* cpr = new linsolv_bos_cpr<N_VARS>;
		cpr->set_prec(new linsolv_bos_amg<1>);
		linear_solvers.back()->set_prec(cpr);
		break;
	  }
	  case sim_params::CPU_GMRES_ILU0:
	  {
		linear_solvers.push_back(new linsolv_bos_gmres<N_VARS>);
		linear_solvers.back()->set_prec(new linsolv_bos_bilu0<N_VARS>);
		break;
	  }
	  case sim_params::CPU_GMRES_FS_CPR:
	  {
		linear_solvers.push_back(new linsolv_bos_gmres<N_VARS>);
		linsolv_iface* fs_cpr = new linsolv_bos_fs_cpr<N_VARS>(P_VAR, Z_VAR, U_VAR);
		static_cast<linsolv_bos_fs_cpr<N_VARS>*>(fs_cpr)->set_prec(new linsolv_bos_amg<1>, new linsolv_hypre_amg<1>(params->finalize_mpi));
		//static_cast<linsolv_bos_fs_cpr<N_VARS>*>(fs_cpr)->set_block_sizes(mesh->n_matrix, mesh->n_fracs, mesh->n_blocks - mesh->n_res_blocks);
		static_cast<linsolv_bos_fs_cpr<N_VARS>*>(fs_cpr)->set_block_sizes(mesh->n_matrix + mesh->n_fracs, 0, mesh->n_blocks - mesh->n_res_blocks);
		//static_cast<linsolv_bos_fs_cpr<N_VARS>*>(fs_cpr)->set_prec_type(FS_UPG);
		linear_solvers.back()->set_prec(fs_cpr);
		break;
	  }
#endif
#ifdef WITH_SAMG
	  case sim_params::CPU_SAMG:
	  {
		linear_solvers.push_back(new linsolv_samg<N_VARS>);
		static_cast<linsolv_samg<N_VARS>*>(linear_solvers.back())->set_block_sizes(mesh->n_matrix, mesh->n_fracs, mesh->n_blocks - mesh->n_res_blocks);
		break;
	  }
#endif
	  case sim_params::CPU_SUPERLU:
	  {
		linear_solvers.push_back(new linsolv_superlu<N_VARS>);
		break;
	  }

// The GPU BOS-enum cases use the proprietary linsolv_bos_* solvers; the open-source
// GPU build injects its solver through the registry, not this factory.
#if defined(WITH_GPU) && !defined(OPENDARTS_LINEAR_SOLVERS)
	  case sim_params::GPU_GMRES_CPR_AMG:
	  {
		linear_solvers.push_back(new linsolv_bos_gmres<N_VARS>(1));
		linsolv_iface* cpr = new linsolv_cpr_gpu<N_VARS>;
		((linsolv_cpr_gpu<N_VARS> *)cpr)->p_solver_setup_gpu = 0;
		((linsolv_cpr_gpu<N_VARS> *)cpr)->p_solver_solve_gpu = 0;
		((linsolv_cpr_gpu<N_VARS> *)cpr)->p_solver_requires_diag_first = 1;
		cpr->set_prec(new linsolv_bos_amg<1>);
		linear_solvers.back()->set_prec(cpr);
		break;
	  }
#ifdef OPENDARTS_GPU_HAS_AMGX
	  case sim_params::GPU_GMRES_CPR_AMGX_ILU:
	  {
		linear_solvers.push_back(new linsolv_bos_gmres<N_VARS>(1));
		linsolv_iface* cpr = new linsolv_cpr_gpu<N_VARS>;
		((linsolv_cpr_gpu<N_VARS> *)cpr)->p_solver_setup_gpu = 1;
		((linsolv_cpr_gpu<N_VARS> *)cpr)->p_solver_solve_gpu = 1;
		((linsolv_cpr_gpu<N_VARS> *)cpr)->p_solver_requires_diag_first = 0;

		int n_json = 0;

		if (params->linear_params.size() > 0)
		{
		  n_json = params->linear_params[0];
		}
		cpr->set_prec(new linsolv_amgx<1>(n_json));
		linear_solvers.back()->set_prec(cpr);
		break;
	  }
#endif // OPENDARTS_GPU_HAS_AMGX
	  case sim_params::GPU_GMRES_ILU0:
	  {
		linear_solvers.push_back(new linsolv_bos_gmres<N_VARS>(1));
		break;
	  }
#endif
	  default:
		// Do not fall through silently: an unserviceable entry would leave
		// linear_solvers shorter than ls_params, and the init loop below indexes
		// the bank by the ls_params position -- an out-of-bounds read, or worse a
		// silent mis-pairing of solver and settings.
		throw std::runtime_error(
			"engine_pm_cpu: linear solver type " +
			std::to_string(static_cast<int>(param.linear_type)) +
			" is not available in this build; use sim_params::CPU_SUPERLU or inject "
			"a solver from Python via set_linear_solver().");
	}
  }
  if (linear_solvers.size() != ls_params.size())
	throw std::runtime_error(
		"engine_pm_cpu: built " + std::to_string(linear_solvers.size()) +
		" linear solvers for " + std::to_string(ls_params.size()) + " ls_params entries");

  n_vars = get_n_vars();
  n_ops = get_n_ops();
  nc = get_n_comps();
  z_var_idx = get_z_var_idx();
  /*if (log_transform == 0)
	{
		min_axis_z = acc_flux_op_set_list[0]->get_axis_min(z_var_idx);
		max_axis_z = acc_flux_op_set_list[0]->get_axis_max(z_var_idx);
	}
	else if (log_transform == 1)
	{
		min_axis_z = std::exp(acc_flux_op_set_list[0]->get_axis_min(z_var_idx));
		max_axis_z = std::exp(acc_flux_op_set_list[0]->get_axis_max(z_var_idx));
	}
	min_sim_z = min_axis_z + params->sim_eps;
	max_sim_z = max_axis_z - params->sim_eps;*/


  X_init.resize(n_vars * mesh->n_res_blocks);
  PV.resize(mesh->n_blocks);
  RV.resize(mesh->n_blocks);
  old_z.resize(nc);
  new_z.resize(nc);
  FIPS.resize(nc);
  fluxes.resize(n_vars * mesh->n_conns);
  fluxes_n.resize(n_vars * mesh->n_conns);
  fluxes_biot.resize(n_vars * mesh->n_conns);
  fluxes_biot_n.resize(n_vars * mesh->n_conns);
  fluxes_ref.resize(n_vars * mesh->n_conns, 0.0);
  fluxes_biot_ref.resize(n_vars * mesh->n_conns, 0.0);
  fluxes_ref_n.resize(n_vars * mesh->n_conns, 0.0);
  fluxes_biot_ref_n.resize(n_vars * mesh->n_conns, 0.0);
  eps_vol.resize(mesh->n_matrix);
  max_row_values.resize(n_vars * mesh->n_blocks);
  jacobian_explicit_scheme.resize(n_vars * mesh->n_blocks);
  reset_dynamic_state();

  for (index_t i = 0; i < mesh->n_res_blocks; i++)
  {
	for (uint8_t d = 0; d < ND_; d++)
	{
	  X_init[n_vars * i + U_VAR + d] = mesh->displacement[ND_ * i + d];
	}
	X_init[n_vars * i + P_VAR] = mesh->initial_state[i];
  }
  X_init.resize(n_vars * mesh->n_blocks);

  for (index_t i = 0; i < mesh->n_blocks; i++)
  {
	PV[i] = mesh->volume[i] * mesh->poro[i];
	RV[i] = mesh->volume[i] * (1 - mesh->poro[i]);
  }

  op_vals_arr.resize(n_ops * (mesh->n_blocks + mesh->n_bounds));
  op_ders_arr.resize(n_ops * nc * (mesh->n_blocks + mesh->n_bounds));

  t = 0;

  time(&rawtime);
  timeinfo = localtime(&rawtime);


  print_header();

  //acc_flux_op_set->init_timer_node(&timer->node["jacobian assembly"].node["interpolation"]);

  // initialize jacobian structure
  init_jacobian_structure_pm(Jacobian);

#ifdef WITH_GPU
  for (const auto& param : ls_params)
  {
	if (param.linear_type >= sim_params::GPU_GMRES_CPR_AMG)
	{
	  timer->node["jacobian assembly"].node["send_to_device"].start();
	  Jacobian->copy_struct_to_device();
	  timer->node["jacobian assembly"].node["send_to_device"].stop();
	}
  }
#endif

  for (index_t i = 0; i < ls_params.size(); i++)
  {
	const auto& param = ls_params[i];
	auto& ls = linear_solvers[i];
	ls->init_timer_nodes(&timer->node["linear solver setup"], &timer->node["linear solver solve"]);
	// initialize linear solver
	ls->init(Jacobian, param.max_i_linear, param.tolerance_linear);
  }

  // An externally injected solver (a LinearSolverSpec built through the
  // darts.solvers registry and set via set_linear_solver before engine.init)
  // must be initialised against the Jacobian too. Previously it was stored
  // but never initialised nor selected here, so the open-source spec path
  // silently ran the ls_params placeholder instead of the requested solver.
  if (linear_solver_external)
  {
	linear_solver_external->init_timer_nodes(&timer->node["linear solver setup"],
	                                         &timer->node["linear solver solve"]);
	linear_solver_external->init(Jacobian, params->max_i_linear, params->tolerance_linear);
  }

  RHS.resize(n_vars * mesh->n_blocks);
  dX.resize(n_vars * mesh->n_blocks);

  sprintf(buffer, "\nSTART SIMULATION\n-------------------------------------------------------------------------------------------------------------\n");
  std::cout << buffer << std::flush;

  // let wells initialize their state
  for (ms_well *w : wells)
  {
	w->initialize_control_epm(X_init);
  }

  Xn_ref = Xref = Xn = Xn1 = X = X_init;
  for (index_t i = 0; i < mesh->ref_pressure.size(); i++)
	Xref[N_VARS * i + P_VAR] = Xn_ref[N_VARS * i + P_VAR] = mesh->ref_pressure[i];

  dt = 0.0; // timestep sizing is owned by the Python driver
  prev_usual_dt = dt;

  // initialize arrays for every operator set
  block_idxs.resize(acc_flux_op_set_list.size());
  op_axis_min.resize(acc_flux_op_set_list.size());
  op_axis_max.resize(acc_flux_op_set_list.size());
  for (int r = 0; r < acc_flux_op_set_list.size(); r++)
  {
	// op_axis_min/op_axis_max left empty — disables apply_obl_axis_local_correction
	block_idxs[r].clear();
  }

  // create a block list for every operator set
  index_t idx = 0;
  for (auto op_region : mesh->op_num)
  {
    block_idxs[op_region].emplace_back(idx++);
  }
  for (index_t i = 0; i < mesh->n_bounds; i++)
  {
	block_idxs[mesh->op_num[0]].emplace_back(idx++);
  }

  extract_Xop();
  for (int r = 0; r < acc_flux_op_set_list.size(); r++)
	acc_flux_op_set_list[r]->evaluate_with_derivatives(Xop, block_idxs[r], op_vals_arr, op_ders_arr);
  op_vals_arr_n = op_vals_arr;

  time_data.clear();
  time_data_report.clear();

  return 0;
}

int engine_pm_cpu::init_jacobian_structure_pm(csr_matrix_base *jacobian)
{
	const char n_vars = get_n_vars();

	// init Jacobian structure
	index_t *rows_ptr = jacobian->get_rows_ptr();
	index_t *diag_ind = jacobian->get_diag_ind();
	index_t *cols_ind = jacobian->get_cols_ind();
	index_t *row_thread_starts = jacobian->get_row_thread_starts();

	const index_t n_blocks = mesh->n_blocks;
	std::vector<index_t> &block_m = mesh->block_m;
	std::vector<index_t> &block_p = mesh->block_p;

	rows_ptr[0] = 0;
	memset(diag_ind, -1, n_blocks * sizeof(index_t)); // t_long <-----> index_t
	for (index_t i = 0; i < n_blocks; i++)
	{
		const auto &cur = mesh->cell_stencil[i];
		rows_ptr[i + 1] = rows_ptr[i] + cur.size();
		std::copy_n(cur.data(), cur.size(), cols_ind + rows_ptr[i]);
		diag_ind[i] = rows_ptr[i] + index_t(find(cur.begin(), cur.end(), i) - cur.begin());
	}

	return 0;
}


// ---------------------------------------------------------------------------------------------------------------------
// Time integration of the momentum inertia term
// ---------------------------------------------------------------------------------------------------------------------
void engine_pm_cpu::set_newmark(value_t gamma, value_t beta)
{
  time_integration = NEWMARK;
  newmark_gamma = gamma;
  newmark_beta = beta;
  alpha_f = alpha_m = 0.0;
}

void engine_pm_cpu::set_generalized_alpha(value_t rho_inf)
{
  // Chung & Hulbert (1993): optimal high-frequency dissipation for a given rho_inf in [0, 1]
  // rho_inf = 1 -> no dissipation (alpha_m = alpha_f = 1/2, trapezoidal-like), rho_inf = 0 -> asymptotic annihilation
  time_integration = GENERALIZED_ALPHA;
  alpha_m = (2.0 * rho_inf - 1.0) / (rho_inf + 1.0);
  alpha_f = rho_inf / (rho_inf + 1.0);
  newmark_gamma = 0.5 - alpha_m + alpha_f;
  newmark_beta = 0.25 * (1.0 - alpha_m + alpha_f) * (1.0 - alpha_m + alpha_f);
}

void engine_pm_cpu::set_hht_alpha(value_t alpha)
{
  // Hilber, Hughes & Taylor (1977): alpha in [-1/3, 0]; alpha = 0 -> trapezoidal rule
  time_integration = GENERALIZED_ALPHA;
  alpha_m = 0.0;
  alpha_f = -alpha;
  newmark_gamma = 0.5 - alpha;
  newmark_beta = 0.25 * (1.0 - alpha) * (1.0 - alpha);
}

void engine_pm_cpu::reset_dynamic_state()
{
  const size_t n = static_cast<size_t>(ND_) * mesh->n_blocks;
  vel.assign(n, 0.0);
  acc.assign(n, 0.0);
  vel_n1.assign(n, 0.0);
  bathe_substep = 1;
}

void engine_pm_cpu::update_time_integration_coefs(value_t dt_)
{
  ti.active = (!FIND_EQUILIBRIUM && momentum_inertia != 0.0 && dt_ > 0.0);
  ti.w_f = ti.w_m = 1.0;
  ti.q_kv = 0.0;
  ti.gamma = 0.5; ti.beta = 0.25;
  ti.ca_u = ti.ca_v = ti.ca_a = 0.0;
  ti.c1 = ti.c2 = ti.c3 = 0.0;
  ti.da_du = 0.0;
  if (!ti.active)
	return;

  ti.q_kv = kv_damping;
  bool newmark_like = false;
  switch (time_integration)
  {
  case BACKWARD_EULER:
	ti.da_du = 1.0 / dt_ / dt_;
	break;
  case NEWMARK:
	ti.gamma = newmark_gamma; ti.beta = newmark_beta;
	newmark_like = true;
	break;
  case GENERALIZED_ALPHA:
	ti.gamma = newmark_gamma; ti.beta = newmark_beta;
	ti.w_f = 1.0 - alpha_f;
	ti.w_m = 1.0 - alpha_m;
	newmark_like = true;
	break;
  case BATHE:
	if (bathe_substep != 2)
	{
	  // first sub-step: trapezoidal rule over gamma_b * dt (dt_ is the sub-step length)
	  ti.gamma = 0.5; ti.beta = 0.25;
	  newmark_like = true;
	}
	else
	{
	  // second sub-step: 3-point backward formula over the full step, dt_ = (1 - gamma_b) * Dt
	  const value_t g = bathe_gamma;
	  const value_t Dt = dt_ / (1.0 - g);
	  ti.c1 = (1.0 - g) / (g * Dt);
	  ti.c2 = -1.0 / ((1.0 - g) * g * Dt);
	  ti.c3 = (2.0 - g) / ((1.0 - g) * Dt);
	  ti.da_du = ti.c3 * ti.c3;
	}
	break;
  }
  if (newmark_like)
  {
	ti.ca_u = 1.0 / (ti.beta * dt_ * dt_);
	ti.ca_v = 1.0 / (ti.beta * dt_);
	ti.ca_a = (1.0 - 2.0 * ti.beta) / (2.0 * ti.beta);
	ti.da_du = ti.ca_u;
  }
}

value_t engine_pm_cpu::scheme_acceleration(index_t i, uint8_t d) const
{
  const index_t k = ND_ * i + d;
  const index_t iu = N_VARS * i + U_VAR + d;
  if (time_integration == BACKWARD_EULER)
  {
	value_t a = (X[iu] - Xn[iu]) / dt / dt;
	if (dt1 > 0.0)
	  a -= (Xn[iu] - Xn1[iu]) / dt / dt1;
	return a;
  }
  else if (time_integration == BATHE && bathe_substep == 2)
  {
	const value_t v_new = ti.c1 * Xn1[iu] + ti.c2 * Xn[iu] + ti.c3 * X[iu];
	return ti.c1 * vel_n1[k] + ti.c2 * vel[k] + ti.c3 * v_new;
  }
  // Newmark in displacement form (also generalized-alpha and the first Bathe sub-step)
  return ti.ca_u * (X[iu] - Xn[iu]) - ti.ca_v * vel[k] - ti.ca_a * acc[k];
}

value_t engine_pm_cpu::scheme_velocity(index_t i, uint8_t d, value_t a_new) const
{
  const index_t k = ND_ * i + d;
  const index_t iu = N_VARS * i + U_VAR + d;
  if (time_integration == BACKWARD_EULER)
	return (X[iu] - Xn[iu]) / dt;
  else if (time_integration == BATHE && bathe_substep == 2)
	return ti.c1 * Xn1[iu] + ti.c2 * Xn[iu] + ti.c3 * X[iu];
  return vel[k] + dt * ((1.0 - ti.gamma) * acc[k] + ti.gamma * a_new);
}

void engine_pm_cpu::commit_dynamic_state(value_t deltat)
{
  // called from post_newtonloop on convergence BEFORE Xn/Xn1 are rotated: X = u^{n+1}, Xn = u^n
  if (vel.size() < static_cast<size_t>(ND_) * mesh->n_blocks)
	reset_dynamic_state();
  dt = deltat;
  update_time_integration_coefs(deltat);
  if (!ti.active)
	return;
  for (index_t i = 0; i < mesh->n_matrix; i++)
  {
	for (uint8_t d = 0; d < ND_; d++)
	{
	  const index_t k = ND_ * i + d;
	  const value_t a_new = scheme_acceleration(i, d);
	  const value_t v_new = scheme_velocity(i, d, a_new);
	  vel_n1[k] = vel[k];
	  vel[k] = v_new;
	  acc[k] = a_new;
	}
  }
}

int engine_pm_cpu::assemble_jacobian_array_time_dependent_discr(value_t _dt, std::vector<value_t> &X, csr_matrix_base *jacobian, std::vector<value_t> &RHS)
{
	dt = _dt;
	update_time_integration_coefs(dt);
	// We need extended connection list for that with all connections for each block

	index_t n_blocks = mesh->n_blocks;
	index_t n_matrix = mesh->n_matrix;
	index_t n_res_blocks = mesh->n_res_blocks;
	index_t n_bounds = mesh->n_bounds;
	index_t n_conns = mesh->n_conns;
	value_t *Jac = jacobian->get_values();
	index_t *diag_ind = jacobian->get_diag_ind();
	index_t *rows = jacobian->get_rows_ptr();
	index_t *cols = jacobian->get_cols_ind();
	index_t *row_thread_starts = jacobian->get_row_thread_starts();

	const index_t *block_m = mesh->block_m.data();
	const index_t *block_p = mesh->block_p.data();
	const index_t *stencil = mesh->stencil.data();
	const index_t *offset = mesh->offset.data();

	// current
	const value_t *tran = mesh->tran.data();
	const value_t *rhs = mesh->rhs.data();
	const value_t *tran_biot = mesh->tran_biot.data();
	const value_t *rhs_biot = mesh->rhs_biot.data();
	const value_t *bc = mesh->bc.data();
	// previous
	const value_t *tran_biot_n = mesh->tran_biot_n.data();
	const value_t *rhs_biot_n = mesh->rhs_biot_n.data();
	const value_t *bc_n = mesh->bc_n.data();
	// reference
	const value_t *tran_ref = mesh->tran_ref.data();
	const value_t *rhs_ref = mesh->rhs_ref.data();
	const value_t *tran_biot_ref = mesh->tran_biot_ref.data();
	const value_t *rhs_biot_ref = mesh->rhs_biot_ref.data();
	const value_t *bc_ref = mesh->bc_ref.data();

	const value_t *f = mesh->f.data();
	const value_t *V = mesh->volume.data();
	const value_t *cs = mesh->rock_compressibility.data();
	const value_t *poro = mesh->poro.data();
	value_t *pz_bounds = mesh->pz_bounds.data();
	//const value_t *p_ref = mesh->ref_pressure.data();
	const value_t *eps_vol_ref = mesh->ref_eps_vol.data();

	// Zero the assembly targets ONCE, outside the parallel region: inside it every thread
	// re-zeroed the shared arrays while the others were already accumulating (data race).
	std::fill_n(Jac, N_VARS * N_VARS * mesh->n_links, 0.0);
	std::fill(RHS.begin(), RHS.end(), 0.0);
	std::fill(fluxes.begin(), fluxes.end(), 0.0);
	std::fill(fluxes_biot.begin(), fluxes_biot.end(), 0.0);
	CFL_max = 0.0; // maximum over the cells of this assembly

#ifdef _OPENMP
	//#pragma omp parallel reduction (max: CFL_max)
#pragma omp parallel
	{
		int id = omp_get_thread_num();
		index_t start = row_thread_starts[id];
		index_t end = row_thread_starts[id + 1];
#else
	index_t start = 0;
	index_t end = n_blocks;
#endif //_OPENMP


	int connected_with_well;
	index_t i, j, upwd_jac_idx, upwd_idx, diag_idx, jac_idx = 0, st_id = 0, conn_st_id = 0, idx, csr_idx_start, csr_idx_end;
	// first connection of this thread's first block (connections are grouped by block_m in
	// increasing order): a cursor starting at 0 skipped every connection of the blocks of
	// the threads with start > 0
	index_t conn_id = static_cast<index_t>(std::lower_bound(block_m, block_m + n_conns, start) - block_m);
	value_t CFL_mech[ND_];
	value_t CFL_max_global = 0, CFL_max_local;
	const value_t *cur_bc, *cur_bc_n, *ref_bc, *buf, *buf_n;
	value_t p_diff, gamma, biot_mult, comp_mult, phi, phi_n, p_ref_cur, *n;
	uint8_t d, v;
	value_t tmp;

	for (i = start; i < end; ++i)
	{
		// index of diagonal block entry for block i in CSR values array
		diag_idx = N_VARS_SQ * diag_ind[i];
		// index of first entry for block i in CSR cols array
		csr_idx_start = rows[i];
		// index of last entry for block i in CSR cols array
		csr_idx_end = rows[i + 1];
		// index of first entry for block i in connection array (has all entries of CSR except diagonals, ordering is identical)
		//index_t conn_idx = csr_idx_start - i;
		connected_with_well = 0;

		//jac_idx = N_VARS_SQ * csr_idx_start;
		CFL_mech[0] = CFL_mech[1] = CFL_mech[2] = biot_mult = 0.0;
		// time integration weights of this row: only matrix cells carry inertia / alpha-weighted internal forces;
		// fault (contact) rows are constraints at t^{n+1} and well rows are untouched
		const bool dyn_i = ti.active && (i < n_matrix);
		const value_t wf_i = dyn_i ? ti.w_f : 1.0;
		const value_t wkv_i = dyn_i ? ti.q_kv : 0.0;
		const bool weighted_i = dyn_i && (wf_i != 1.0 || wkv_i != 0.0);
		value_t kv_conn[ND_], acc_cur[ND_];
		for (; block_m[conn_id] == i && conn_id < n_conns; conn_id++)
		{
			j = block_p[conn_id];
			if (j >= n_res_blocks && j < n_blocks)
				connected_with_well = 1;
			kv_conn[0] = kv_conn[1] = kv_conn[2] = 0.0;

			// Fluid flux evaluation & biot flux
			gamma = 0.0;
			for (conn_st_id = offset[conn_id]; conn_st_id < offset[conn_id + 1]; conn_st_id++)
			{
				if (stencil[conn_st_id] < n_blocks)
				{
					buf = &X[N_VARS * stencil[conn_st_id]];
					buf_n = &Xn[N_VARS * stencil[conn_st_id]];
				}
				else
				{
					buf = &bc[N_VARS * (stencil[conn_st_id] - n_blocks)];
					buf_n = &bc_n[N_VARS * (stencil[conn_st_id] - n_blocks)];
				}
				for (v = 0; v < N_VARS; v++)
				{
					gamma += tran[conn_st_id * N_VARS_SQ + P_VAR * N_VARS + v] * buf[v];
					biot_mult += tran_biot[conn_st_id * N_VARS_SQ + P_VAR * N_VARS + v] * buf[v];
					fluxes_biot[N_VARS * conn_id + P_VAR] += (tran_biot[conn_st_id * N_VARS_SQ + P_VAR * N_VARS + v] * buf[v] -
																tran_biot_n[conn_st_id * N_VARS_SQ + P_VAR * N_VARS + v] * buf_n[v]) / dt;
				}
			}

			gamma += op_vals_arr[i * N_OPS + GRAV_OP] * rhs[N_VARS * conn_id + P_VAR];
			biot_mult += op_vals_arr[i * N_OPS + GRAV_OP] * rhs_biot[N_VARS * conn_id + P_VAR];

			// Identify upwind direction
			if (gamma >= 0)
			{
				upwd_idx = i;
				upwd_jac_idx = diag_ind[i];
				fluxes[N_VARS * conn_id + P_VAR] = gamma * op_vals_arr[i * N_OPS + FLUX_OP] / op_vals_arr[i * N_OPS + ACC_OP];
			}
			else
			{
				upwd_idx = j;
				if (j > n_blocks)
					upwd_jac_idx = csr_idx_end;
				fluxes[N_VARS * conn_id + P_VAR] = gamma * op_vals_arr[j * N_OPS + FLUX_OP] / op_vals_arr[j * N_OPS + ACC_OP];
			}

			// Inner contribution
			conn_st_id = offset[conn_id];
			for (st_id = csr_idx_start; st_id < csr_idx_end && conn_st_id < offset[conn_id + 1]; st_id++)
			{
				if (stencil[conn_st_id] == cols[st_id])
				{
					if (gamma < 0 && stencil[conn_st_id] == j)
						upwd_jac_idx = st_id;

					p_ref_cur = Xref[N_VARS * stencil[conn_st_id] + P_VAR];
					// momentum balance
					for (d = 0; d < ND_; d++)
					{
						for (v = 0; v < ND_; v++)
						{
							fluxes[N_VARS * conn_id + U_VAR + d] += tran[conn_st_id * N_VARS_SQ + d * N_VARS + U_VAR + v] * X[stencil[conn_st_id] * N_VARS + U_VAR + v] -
																	tran_ref[conn_st_id * N_VARS_SQ + d * N_VARS + U_VAR + v] * Xref[stencil[conn_st_id] * N_VARS + U_VAR + v];
							fluxes_biot[N_VARS * conn_id + U_VAR + d] += tran_biot[conn_st_id * N_VARS_SQ + d * N_VARS + U_VAR + v] * X[stencil[conn_st_id] * N_VARS + U_VAR + v] -
																			tran_biot_ref[conn_st_id * N_VARS_SQ + d * N_VARS + U_VAR + v] * Xref[stencil[conn_st_id] * N_VARS + U_VAR + v];
							Jac[st_id * N_VARS_SQ + d * N_VARS + U_VAR + v] += (wf_i + wkv_i) * tran[conn_st_id * N_VARS_SQ + d * N_VARS + U_VAR + v];
							Jac[st_id * N_VARS_SQ + d * N_VARS + U_VAR + v] += wf_i * tran_biot[conn_st_id * N_VARS_SQ + d * N_VARS + U_VAR + v];
							if (wkv_i != 0.0)
								kv_conn[d] += wkv_i * tran[conn_st_id * N_VARS_SQ + d * N_VARS + U_VAR + v] * (X[stencil[conn_st_id] * N_VARS + U_VAR + v] - Xn[stencil[conn_st_id] * N_VARS + U_VAR + v]);
						}
						fluxes[N_VARS * conn_id + U_VAR + d] += tran[conn_st_id * N_VARS_SQ + d * N_VARS + P_VAR] * X[stencil[conn_st_id] * N_VARS + P_VAR] -
																tran_ref[conn_st_id * N_VARS_SQ + d * N_VARS + P_VAR] * p_ref_cur;
						fluxes_biot[N_VARS * conn_id + U_VAR + d] += tran_biot[conn_st_id * N_VARS_SQ + d * N_VARS + P_VAR] * X[stencil[conn_st_id] * N_VARS + P_VAR] -
																		tran_biot_ref[conn_st_id * N_VARS_SQ + d * N_VARS + P_VAR] * p_ref_cur;
						Jac[st_id * N_VARS_SQ + d * N_VARS + P_VAR] += wf_i * tran[conn_st_id * N_VARS_SQ + d * N_VARS + P_VAR];
						Jac[st_id * N_VARS_SQ + d * N_VARS + P_VAR] += wf_i * tran_biot[conn_st_id * N_VARS_SQ + d * N_VARS + P_VAR];
					}
					// mass balance
					for (v = 0; v < N_VARS; v++)
					{
						Jac[st_id * N_VARS_SQ + P_VAR * N_VARS + v] += dt * op_vals_arr[upwd_idx * N_OPS + FLUX_OP] * tran[conn_st_id * N_VARS_SQ + P_VAR * N_VARS + v];
						// biot
						fluxes_biot[N_VARS * conn_id + P_VAR] += tran_biot[conn_st_id * N_VARS_SQ + N_VARS * P_VAR + v] * X[stencil[conn_st_id] * N_VARS + v] -
																	tran_biot_ref[conn_st_id * N_VARS_SQ + N_VARS * P_VAR + v] * Xref[stencil[conn_st_id] * N_VARS + v];
						RHS[i * N_VARS + P_VAR] += tran_biot[conn_st_id * N_VARS_SQ + N_VARS * P_VAR + v] * op_vals_arr[i * N_OPS + ACC_OP] * X[stencil[conn_st_id] * N_VARS + v] -
													tran_biot_n[conn_st_id * N_VARS_SQ + N_VARS * P_VAR + v] * op_vals_arr_n[i * N_OPS + ACC_OP] * Xn[stencil[conn_st_id] * N_VARS + v];
						Jac[st_id * N_VARS_SQ + P_VAR * N_VARS + v] += op_vals_arr[i * N_OPS + ACC_OP] * tran_biot[conn_st_id * N_VARS_SQ + N_VARS * P_VAR + v];
					}
					conn_st_id++;
				}
			}
			// Boundary contribution
			for (; conn_st_id < offset[conn_id + 1]; conn_st_id++)
			{
				if (stencil[conn_st_id] >= n_blocks)
				{
					idx = N_VARS * (stencil[conn_st_id] - n_blocks);
					cur_bc = &bc[idx];
					cur_bc_n = &bc_n[idx];
					ref_bc = &bc_ref[idx];
					// momentum balance
					for (d = 0; d < ND_; d++)
					{
						for (v = 0; v < N_VARS; v++)
						{
							fluxes[N_VARS * conn_id + U_VAR + d] += tran[conn_st_id * N_VARS_SQ + d * N_VARS + v] * cur_bc[v] -
																	tran_ref[conn_st_id * N_VARS_SQ + d * N_VARS + v] * ref_bc[v];
							fluxes_biot[N_VARS * conn_id + U_VAR + d] += tran_biot[conn_st_id * N_VARS_SQ + d * N_VARS + v] * cur_bc[v] -
																			tran_biot_ref[conn_st_id * N_VARS_SQ + d * N_VARS + v] * ref_bc[v];
						}
						if (wkv_i != 0.0)
							for (v = 0; v < ND_; v++)
								kv_conn[d] += wkv_i * tran[conn_st_id * N_VARS_SQ + d * N_VARS + v] * (cur_bc[v] - cur_bc_n[v]);
					}
					// mass balance
					for (v = 0; v < N_VARS; v++)
					{
						// biot
						fluxes_biot[N_VARS * conn_id + P_VAR] += tran_biot[conn_st_id * N_VARS_SQ + N_VARS * P_VAR + v] * cur_bc[v] -
																	tran_biot_ref[conn_st_id * N_VARS_SQ + N_VARS * P_VAR + v] * ref_bc[v];
						RHS[i * N_VARS + P_VAR] += tran_biot[conn_st_id * N_VARS_SQ + N_VARS * P_VAR + v] * op_vals_arr[i * N_OPS + ACC_OP] * cur_bc[v] -
													tran_biot_n[conn_st_id * N_VARS_SQ + N_VARS * P_VAR + v] * op_vals_arr_n[i * N_OPS + ACC_OP] * cur_bc_n[v];
					}
				}
			}

			for (d = 0; d < ND_; d++)
			{
				fluxes[N_VARS * conn_id + U_VAR + d] += op_vals_arr[i * N_OPS + GRAV_OP] * rhs[N_VARS * conn_id + U_VAR + d];
				fluxes_biot[N_VARS * conn_id + U_VAR + d] += op_vals_arr[i * N_OPS + GRAV_OP] * rhs_biot[N_VARS * conn_id + U_VAR + d];
			}
			fluxes_biot[N_VARS * conn_id + P_VAR] += rhs_biot[N_VARS * conn_id + P_VAR] * op_vals_arr[i * N_OPS + GRAV_OP];

			// gravity

			for (d = 0; d < ND_; d++)
			{
				RHS[i * N_VARS + U_VAR + d] += fluxes_ref[N_VARS * conn_id + U_VAR + d] + fluxes[N_VARS * conn_id + U_VAR + d];
				RHS[i * N_VARS + U_VAR + d] += fluxes_biot_ref[N_VARS * conn_id + U_VAR + d] + fluxes_biot[N_VARS * conn_id + U_VAR + d];
				if (weighted_i)
				{
					// generalized-alpha: (1 - alpha_f) F(u^{n+1}) + alpha_f F(u^n); Kelvin-Voigt: q K (u^{n+1} - u^n)
					RHS[i * N_VARS + U_VAR + d] += (1.0 - wf_i) * (fluxes_n[N_VARS * conn_id + U_VAR + d] + fluxes_biot_n[N_VARS * conn_id + U_VAR + d] -
						fluxes[N_VARS * conn_id + U_VAR + d] - fluxes_biot[N_VARS * conn_id + U_VAR + d]) + kv_conn[d];
				}
				CFL_mech[d] += fluxes_ref[N_VARS * conn_id + U_VAR + d] + fluxes[N_VARS * conn_id + U_VAR + d] +
					fluxes_biot_ref[N_VARS * conn_id + U_VAR + d] + fluxes_biot[N_VARS * conn_id + U_VAR + d];
				Jac[diag_idx + (U_VAR + d) * N_VARS + P_VAR] += wf_i * (rhs[NT_ * conn_id + U_VAR + d] + rhs_biot[NT_ * conn_id + U_VAR + d]) * op_ders_arr[(i * N_OPS + GRAV_OP) * NC_];
			}
			RHS[i * N_VARS + P_VAR] += dt * op_vals_arr[upwd_idx * N_OPS + FLUX_OP] * gamma;
			//RHS[i * N_VARS + P_VAR] += op_vals_arr[i * N_OPS + ACC_OP] * (fluxes_biot_ref[N_VARS * conn_id + P_VAR] + fluxes_biot[N_VARS * conn_id + P_VAR]) -
			//							op_vals_arr_n[i * N_OPS + ACC_OP] * (fluxes_biot_ref_n[N_VARS * conn_id + P_VAR] + fluxes_biot_n[N_VARS * conn_id + P_VAR]);

			RHS[i * N_VARS + P_VAR] += rhs_biot[N_VARS * conn_id + P_VAR] * op_vals_arr[i * N_OPS + ACC_OP] * op_vals_arr[i * N_OPS + GRAV_OP] -
										rhs_biot_n[N_VARS * conn_id + P_VAR] * op_vals_arr_n[i * N_OPS + ACC_OP] * op_vals_arr_n[i * N_OPS + GRAV_OP];

			if (upwd_jac_idx < csr_idx_end)
			{
				Jac[upwd_jac_idx * N_VARS_SQ + P_VAR * N_VARS + P_VAR] += dt * gamma * op_ders_arr[(upwd_idx * N_OPS + FLUX_OP) * NC_];
			}
			Jac[diag_idx + P_VAR * N_VARS + P_VAR] += (dt * op_vals_arr[upwd_idx * N_OPS + FLUX_OP] * rhs[NT_ * conn_id + P_VAR] + rhs_biot[N_VARS * conn_id + P_VAR] * op_vals_arr[i * N_OPS + ACC_OP]) *
														op_ders_arr[(i * N_OPS + GRAV_OP) * NC_];
		}

		// porosity
		if (i >= n_matrix)
		{
			biot_mult = comp_mult = 0.0;
			phi = poro[i];
			phi_n = poro[i];
		}
		else
		{
			eps_vol[i] = biot_mult / V[i];
			biot_mult -= V[i] * eps_vol_ref[i];
			RHS[i * N_VARS + P_VAR] += -V[i] * eps_vol_ref[i] * (op_vals_arr[i * N_OPS + ACC_OP] - op_vals_arr_n[i * N_OPS + ACC_OP]);
			comp_mult = cs[i];
			phi = poro[i] + cs[i] * (X[i * N_VARS + P_VAR] - Xref[N_VARS * i + P_VAR]);
			phi_n = poro[i] + cs[i] * (Xn[i * N_VARS + P_VAR] - Xn_ref[N_VARS * i + P_VAR]);
		}

		if (FIND_EQUILIBRIUM || geomechanics_mode[i])
		{
			Jac[diag_idx + P_VAR * N_VARS + P_VAR] = V[i];
		}
		else
		{
			RHS[i * N_VARS + P_VAR] += V[i] * (phi * op_vals_arr[i * N_OPS + ACC_OP] - phi_n * op_vals_arr_n[i * N_OPS + ACC_OP]);
			Jac[diag_idx + P_VAR * N_VARS + P_VAR] += (V[i] * phi + biot_mult) * op_ders_arr[(i * N_OPS + ACC_OP) * NC_];
			Jac[diag_idx + P_VAR * N_VARS + P_VAR] += V[i] * comp_mult * op_vals_arr[i * N_OPS + ACC_OP];
		}

		if (dyn_i)
		{
			// momentum inertia: rho * V * [(1 - alpha_m) a^{n+1} + alpha_m a^n], with a^{n+1}(u^{n+1}) given by time_integration
			for (d = 0; d < ND_; d++)
			{
				acc_cur[d] = scheme_acceleration(i, d);
				RHS[i * N_VARS + U_VAR + d] += momentum_inertia * mesh->volume[i] * (ti.w_m * acc_cur[d] + (1.0 - ti.w_m) * acc[ND_ * i + d]) / engine_pm_cpu::BAR_DAY2_TO_PA_S2;
				Jac[diag_idx + (U_VAR + d) * N_VARS + U_VAR + d] += momentum_inertia * mesh->volume[i] * ti.w_m * ti.da_du / engine_pm_cpu::BAR_DAY2_TO_PA_S2;
			}
		}

		// calc CFL for dynamic reservoir cells: |F| dt^2 / (rho V |du|) ~ omega dt (relative velocity change per step)
		// for every scheme; F / (rho V a^{n+1}) would be ~1 by the momentum balance itself
		if (i < n_res_blocks)
		{
			if (dyn_i)
			{
				CFL_max_local = 0.0;
				for (uint8_t dd = 0; dd < ND_; dd++)
				{
					const value_t du = X[i * N_VARS + U_VAR + dd] - Xn[i * N_VARS + U_VAR + dd];
					if (fabs(du) > EQUALITY_TOLERANCE) // resting component: 0 / 0
					{
						tmp = engine_pm_cpu::BAR_DAY2_TO_PA_S2 * CFL_mech[dd] / momentum_inertia / mesh->volume[i] / (du / dt / dt);
						CFL_max_local += tmp * tmp;
					}
				}
				CFL_max_global = std::max(CFL_max_global, sqrt(CFL_max_local));
			}

			// volumetric forces and source/sink
			for (d = 0; d < ND_; d++)
			{
				RHS[i * N_VARS + U_VAR + d] += V[i] * f[i * N_VARS + d];
			}
			RHS[i * N_VARS + P_VAR] += V[i] * dt * f[i * N_VARS + P_VAR];
		}
	}

#ifdef _OPENMP
#pragma omp critical
		CFL_max = std::max(CFL_max, CFL_max_global); // thread maximum (CFL_max_local is per-cell scratch)
	}
#else
	CFL_max = CFL_max_global;
#endif
	for (auto &contact : contacts)
	{
		contact.implicit_scheme_multiplier = 1.0;

		if (FIND_EQUILIBRIUM)
			contact.set_state(pm::TRUE_STUCK);

		if (contact_solver == pm::FLUX_FROM_PREVIOUS_ITERATION)
			contact.add_to_jacobian_linear(dt, jacobian, RHS, X, fluxes, fluxes_biot, Xn, fluxes_n, fluxes_biot_n, Xref, fluxes_ref, fluxes_biot_ref, Xn_ref, fluxes_ref_n, fluxes_biot_ref_n);
		else if (contact_solver == pm::RETURN_MAPPING)
			contact.add_to_jacobian_return_mapping(dt, jacobian, RHS, X, fluxes, fluxes_biot, Xn, fluxes_n, fluxes_biot_n, Xref, fluxes_ref, fluxes_biot_ref, Xn_ref, fluxes_ref_n, fluxes_biot_ref_n);
		else if (contact_solver == pm::LOCAL_ITERATIONS)
			contact.add_to_jacobian_local_iters(dt, jacobian, RHS, X, fluxes, fluxes_biot, Xn, fluxes_n, fluxes_biot_n, Xref, fluxes_ref, fluxes_biot_ref, Xn_ref, fluxes_ref_n, fluxes_biot_ref_n);
	}
	for (ms_well *w : wells)
	{
		value_t *jac_well_head = &(jacobian->get_values()[jacobian->get_rows_ptr()[w->well_head_idx] * N_VARS_SQ]);
		w->add_to_jacobian(dt, X, jac_well_head, RHS);
		for (uint8_t d = 0; d < ND_; d++)
		{
			Jac[N_VARS_SQ * diag_ind[w->well_head_idx] + (U_VAR + d) * N_VARS + U_VAR + d] = 1.0;
			Jac[N_VARS_SQ * diag_ind[w->well_body_idx] + (U_VAR + d) * N_VARS + U_VAR + d] = 1.0;
		}
	}
	return 0;
};

int engine_pm_cpu::assemble_jacobian_array(value_t _dt, std::vector<value_t> &X, csr_matrix_base *jacobian, std::vector<value_t> &RHS)
{
	dt = _dt;
	update_time_integration_coefs(dt);
	// We need extended connection list for that with all connections for each block

	index_t n_blocks = mesh->n_blocks;
	index_t n_matrix = mesh->n_matrix;
	index_t n_res_blocks = mesh->n_res_blocks;
	index_t n_bounds = mesh->n_bounds;
	index_t n_conns = mesh->n_conns;
	value_t *Jac = jacobian->get_values();
	index_t *diag_ind = jacobian->get_diag_ind();
	index_t *rows = jacobian->get_rows_ptr();
	index_t *cols = jacobian->get_cols_ind();
	index_t *row_thread_starts = jacobian->get_row_thread_starts();

	const index_t *block_m = mesh->block_m.data();
	const index_t *block_p = mesh->block_p.data();
	const index_t *stencil = mesh->stencil.data();
	const index_t *offset = mesh->offset.data();
	const value_t *tran = mesh->tran.data();
	const value_t *tran_biot = mesh->tran_biot.data();
	value_t *bc = mesh->bc.data();
	value_t *bc_prev = mesh->bc_n.data();
	value_t *bc_ref = mesh->bc_ref.data();
	const value_t *rhs = mesh->rhs.data();
	const value_t *rhs_biot = mesh->rhs_biot.data();
	const value_t *f = mesh->f.data();
	const value_t *V = mesh->volume.data();
	const value_t *cs = mesh->rock_compressibility.data();
	const value_t *poro = mesh->poro.data();
	value_t *pz_bounds = mesh->pz_bounds.data();
	//const value_t *p_ref = mesh->ref_pressure.data();
	const value_t *eps_vol_ref = mesh->ref_eps_vol.data();

	// Zero the assembly targets ONCE, outside the parallel region: inside it every thread
	// re-zeroed the shared arrays while the others were already accumulating (data race).
	std::fill_n(Jac, N_VARS * N_VARS * mesh->n_links, 0.0);
	std::fill(RHS.begin(), RHS.end(), 0.0);
	std::fill(fluxes.begin(), fluxes.end(), 0.0);
	std::fill(fluxes_biot.begin(), fluxes_biot.end(), 0.0);
	CFL_max = 0.0; // maximum over the cells of this assembly

#ifdef _OPENMP
	//#pragma omp parallel reduction (max: CFL_max)
#pragma omp parallel
	{
		int id = omp_get_thread_num();
		index_t start = row_thread_starts[id];
		index_t end = row_thread_starts[id + 1];
#else
	index_t start = 0;
	index_t end = n_blocks;
#endif //_OPENMP


	int connected_with_well;
	index_t i, j, upwd_jac_idx, upwd_idx, diag_idx, jac_idx = 0, st_id = 0, conn_st_id = 0, idx, csr_idx_start, csr_idx_end, cur_conn_id;
	index_t conn_id = static_cast<index_t>(std::lower_bound(block_m, block_m + n_conns, start) - block_m);
	value_t CFL_mech[ND_];
	value_t CFL_max_global = 0, CFL_max_local = 0;
	value_t p_diff, gamma, *cur_bc, *cur_bc_prev, *ref_bc, biot_mult, comp_mult, phi, phi_n, *buf, *buf_prev, p_ref_cur, *n;
	uint8_t d, v;
	value_t tmp;

	for (i = start; i < end; ++i)
	{
		// index of diagonal block entry for block i in CSR values array
		diag_idx = N_VARS_SQ * diag_ind[i];
		// index of first entry for block i in CSR cols array
		csr_idx_start = rows[i];
		// index of last entry for block i in CSR cols array
		csr_idx_end = rows[i + 1];
		// index of first entry for block i in connection array (has all entries of CSR except diagonals, ordering is identical)
		//index_t conn_idx = csr_idx_start - i;
		connected_with_well = 0;

		//jac_idx = N_VARS_SQ * csr_idx_start;
		CFL_mech[0] = CFL_mech[1] = CFL_mech[2] = biot_mult = 0.0;
		// time integration weights of this row: only matrix cells carry inertia / alpha-weighted internal forces;
		// fault (contact) rows are constraints at t^{n+1} and well rows are untouched
		const bool dyn_i = ti.active && (i < n_matrix);
		const value_t wf_i = dyn_i ? ti.w_f : 1.0;
		const value_t wkv_i = dyn_i ? ti.q_kv : 0.0;
		const bool weighted_i = dyn_i && (wf_i != 1.0 || wkv_i != 0.0);
		value_t kv_conn[ND_], acc_cur[ND_];
		for (; block_m[conn_id] == i && conn_id < n_conns; conn_id++)
		{
			j = block_p[conn_id];
			if (j >= n_res_blocks && j < n_blocks)
				connected_with_well = 1;
			kv_conn[0] = kv_conn[1] = kv_conn[2] = 0.0;

			// Fluid flux evaluation & biot flux
			gamma = 0.0;
			for (conn_st_id = offset[conn_id]; conn_st_id < offset[conn_id + 1]; conn_st_id++)
			{
				if (stencil[conn_st_id] < n_blocks)
				{
					buf = &X[N_VARS * stencil[conn_st_id]];
					buf_prev = &Xn[N_VARS * stencil[conn_st_id]];
				}
				else
				{
					buf = &bc[N_VARS * (stencil[conn_st_id] - n_blocks)];
					buf_prev = &bc_prev[N_VARS * (stencil[conn_st_id] - n_blocks)];
				}
				for (v = 0; v < N_VARS; v++)
				{
					gamma += tran[conn_st_id * N_VARS_SQ + P_VAR * N_VARS + v] * buf[v];
					biot_mult += tran_biot[conn_st_id * N_VARS_SQ + P_VAR * N_VARS + v] * buf[v];
					fluxes_biot[N_VARS * conn_id + P_VAR] += tran_biot[conn_st_id * N_VARS_SQ + P_VAR * N_VARS + v] * (buf[v] - buf_prev[v]) / dt;
				}
			}

			gamma += op_vals_arr[i * N_OPS + GRAV_OP] * rhs[N_VARS * conn_id + P_VAR];
			biot_mult += op_vals_arr[i * N_OPS + GRAV_OP] * rhs_biot[N_VARS * conn_id + P_VAR];

			// Identify upwind direction
			if (gamma >= 0)
			{
				upwd_idx = i;
				upwd_jac_idx = diag_ind[i];
				fluxes[N_VARS * conn_id + P_VAR] = gamma * op_vals_arr[i * N_OPS + FLUX_OP] / op_vals_arr[i * N_OPS + ACC_OP];
			}
			else
			{
				upwd_idx = j;
				if (j > n_blocks)
					upwd_jac_idx = csr_idx_end;
				fluxes[N_VARS * conn_id + P_VAR] = gamma * op_vals_arr[j * N_OPS + FLUX_OP] / op_vals_arr[j * N_OPS + ACC_OP];
			}

			// Inner contribution
			conn_st_id = offset[conn_id];
			for (st_id = csr_idx_start; st_id < csr_idx_end && conn_st_id < offset[conn_id + 1]; st_id++)
			{
				if (stencil[conn_st_id] == cols[st_id])
				{
					if (gamma < 0 && stencil[conn_st_id] == j)
						upwd_jac_idx = st_id;

					p_ref_cur = Xref[N_VARS * stencil[conn_st_id] + P_VAR];
					// momentum balance
					for (d = 0; d < ND_; d++)
					{
						for (v = 0; v < ND_; v++)
						{
							fluxes[N_VARS * conn_id + U_VAR + d] += tran[conn_st_id * N_VARS_SQ + d * N_VARS + U_VAR + v] * (X[stencil[conn_st_id] * N_VARS + U_VAR + v] - Xref[stencil[conn_st_id] * N_VARS + U_VAR + v]);
							fluxes_biot[N_VARS * conn_id + U_VAR + d] += tran_biot[conn_st_id * N_VARS_SQ + d * N_VARS + U_VAR + v] * (X[stencil[conn_st_id] * N_VARS + U_VAR + v] - Xref[stencil[conn_st_id] * N_VARS + U_VAR + v]);
							Jac[st_id * N_VARS_SQ + d * N_VARS + U_VAR + v] += (wf_i + wkv_i) * tran[conn_st_id * N_VARS_SQ + d * N_VARS + U_VAR + v];
							Jac[st_id * N_VARS_SQ + d * N_VARS + U_VAR + v] += wf_i * tran_biot[conn_st_id * N_VARS_SQ + d * N_VARS + U_VAR + v];
							if (wkv_i != 0.0)
								kv_conn[d] += wkv_i * tran[conn_st_id * N_VARS_SQ + d * N_VARS + U_VAR + v] * (X[stencil[conn_st_id] * N_VARS + U_VAR + v] - Xn[stencil[conn_st_id] * N_VARS + U_VAR + v]);
						}
						fluxes[N_VARS * conn_id + U_VAR + d] += tran[conn_st_id * N_VARS_SQ + d * N_VARS + P_VAR] * (X[stencil[conn_st_id] * N_VARS + P_VAR] - p_ref_cur);
						fluxes_biot[N_VARS * conn_id + U_VAR + d] += tran_biot[conn_st_id * N_VARS_SQ + d * N_VARS + P_VAR] * (X[stencil[conn_st_id] * N_VARS + P_VAR] - p_ref_cur);
						Jac[st_id * N_VARS_SQ + d * N_VARS + P_VAR] += wf_i * tran[conn_st_id * N_VARS_SQ + d * N_VARS + P_VAR];
						Jac[st_id * N_VARS_SQ + d * N_VARS + P_VAR] += wf_i * tran_biot[conn_st_id * N_VARS_SQ + d * N_VARS + P_VAR];
					}
					// mass balance
					for (v = 0; v < N_VARS; v++)
					{
						Jac[st_id * N_VARS_SQ + P_VAR * N_VARS + v] += dt * op_vals_arr[upwd_idx * N_OPS + FLUX_OP] * tran[conn_st_id * N_VARS_SQ + P_VAR * N_VARS + v];
						// biot
						fluxes_biot[N_VARS * conn_id + P_VAR] += tran_biot[conn_st_id * N_VARS_SQ + N_VARS * P_VAR + v] * (X[stencil[conn_st_id] * N_VARS + v] - Xref[stencil[conn_st_id] * N_VARS + v]);
						RHS[i * N_VARS + P_VAR] += tran_biot[conn_st_id * N_VARS_SQ + N_VARS * P_VAR + v] *
							(op_vals_arr[i * N_OPS + ACC_OP] * X[stencil[conn_st_id] * N_VARS + v] -
								op_vals_arr_n[i * N_OPS + ACC_OP] * Xn[stencil[conn_st_id] * N_VARS + v]);
						Jac[st_id * N_VARS_SQ + P_VAR * N_VARS + v] += op_vals_arr[i * N_OPS + ACC_OP] * tran_biot[conn_st_id * N_VARS_SQ + N_VARS * P_VAR + v];
					}
					conn_st_id++;
				}
			}
			// Boundary contribution
			for (; conn_st_id < offset[conn_id + 1]; conn_st_id++)
			{
				if (stencil[conn_st_id] >= n_blocks)
				{
					idx = N_VARS * (stencil[conn_st_id] - n_blocks);
					cur_bc = &bc[idx];
					cur_bc_prev = &bc_prev[idx];
					ref_bc = &bc_ref[idx];
					// momentum balance
					for (d = 0; d < ND_; d++)
					{
						for (v = 0; v < N_VARS; v++)
						{
							fluxes[N_VARS * conn_id + U_VAR + d] += tran[conn_st_id * N_VARS_SQ + d * N_VARS + v] * (cur_bc[v] - ref_bc[v]);
							fluxes_biot[N_VARS * conn_id + U_VAR + d] += tran_biot[conn_st_id * N_VARS_SQ + d * N_VARS + v] * (cur_bc[v] - ref_bc[v]);
						}
						if (wkv_i != 0.0)
							for (v = 0; v < ND_; v++)
								kv_conn[d] += wkv_i * tran[conn_st_id * N_VARS_SQ + d * N_VARS + v] * (cur_bc[v] - cur_bc_prev[v]);
					}
					// mass balance
					for (v = 0; v < N_VARS; v++)
					{
						// biot
						fluxes_biot[N_VARS * conn_id + P_VAR] += tran_biot[conn_st_id * N_VARS_SQ + N_VARS * P_VAR + v] * (cur_bc[v] - ref_bc[v]);
						RHS[i * N_VARS + P_VAR] += tran_biot[conn_st_id * N_VARS_SQ + N_VARS * P_VAR + v] *
							(op_vals_arr[i * N_OPS + ACC_OP] * cur_bc[v] - op_vals_arr_n[i * N_OPS + ACC_OP] * cur_bc_prev[v]);
					}
				}
			}

			for (d = 0; d < ND_; d++)
			{
				fluxes[N_VARS * conn_id + U_VAR + d] += op_vals_arr[i * N_OPS + GRAV_OP] * rhs[N_VARS * conn_id + U_VAR + d];
				fluxes_biot[N_VARS * conn_id + U_VAR + d] += op_vals_arr[i * N_OPS + GRAV_OP] * rhs_biot[N_VARS * conn_id + U_VAR + d];
			}
			fluxes_biot[N_VARS * conn_id + P_VAR] += rhs_biot[N_VARS * conn_id + P_VAR] * op_vals_arr[i * N_OPS + GRAV_OP];

			// gravity

			for (d = 0; d < ND_; d++)
			{
				RHS[i * N_VARS + U_VAR + d] += fluxes_ref[N_VARS * conn_id + U_VAR + d] + fluxes[N_VARS * conn_id + U_VAR + d];
				RHS[i * N_VARS + U_VAR + d] += fluxes_biot_ref[N_VARS * conn_id + U_VAR + d] + fluxes_biot[N_VARS * conn_id + U_VAR + d];
				if (weighted_i)
				{
					// generalized-alpha: (1 - alpha_f) F(u^{n+1}) + alpha_f F(u^n); Kelvin-Voigt: q K (u^{n+1} - u^n)
					RHS[i * N_VARS + U_VAR + d] += (1.0 - wf_i) * (fluxes_n[N_VARS * conn_id + U_VAR + d] + fluxes_biot_n[N_VARS * conn_id + U_VAR + d] -
						fluxes[N_VARS * conn_id + U_VAR + d] - fluxes_biot[N_VARS * conn_id + U_VAR + d]) + kv_conn[d];
				}
				CFL_mech[d] += fluxes_ref[N_VARS * conn_id + U_VAR + d] + fluxes[N_VARS * conn_id + U_VAR + d] +
					fluxes_biot_ref[N_VARS * conn_id + U_VAR + d] + fluxes_biot[N_VARS * conn_id + U_VAR + d];
				Jac[diag_idx + (U_VAR + d) * N_VARS + P_VAR] += wf_i * (rhs[NT_ * conn_id + U_VAR + d] + rhs_biot[NT_ * conn_id + U_VAR + d]) * op_ders_arr[(i * N_OPS + GRAV_OP) * NC_];
			}
			RHS[i * N_VARS + P_VAR] += dt * op_vals_arr[upwd_idx * N_OPS + FLUX_OP] * gamma;
			//RHS[i * N_VARS + P_VAR] += op_vals_arr[i * N_OPS + ACC_OP] * (fluxes_biot_ref[N_VARS * conn_id + P_VAR] + fluxes_biot[N_VARS * conn_id + P_VAR]) -
			//							op_vals_arr_n[i * N_OPS + ACC_OP] * (fluxes_biot_ref_n[N_VARS * conn_id + P_VAR] + fluxes_biot_n[N_VARS * conn_id + P_VAR]);

			RHS[i * N_VARS + P_VAR] += rhs_biot[N_VARS * conn_id + P_VAR] *
				(op_vals_arr[i * N_OPS + ACC_OP] * op_vals_arr[i * N_OPS + GRAV_OP] - op_vals_arr_n[i * N_OPS + ACC_OP] * op_vals_arr_n[i * N_OPS + GRAV_OP]);

			if (upwd_jac_idx < csr_idx_end)
			{
				Jac[upwd_jac_idx * N_VARS_SQ + P_VAR * N_VARS + P_VAR] += dt * gamma * op_ders_arr[(upwd_idx * N_OPS + FLUX_OP) * NC_];
			}
			Jac[diag_idx + P_VAR * N_VARS + P_VAR] += (dt * op_vals_arr[upwd_idx * N_OPS + FLUX_OP] * rhs[NT_ * conn_id + P_VAR] + rhs_biot[N_VARS * conn_id + P_VAR] * op_vals_arr[i * N_OPS + ACC_OP]) *
				op_ders_arr[(i * N_OPS + GRAV_OP) * NC_];
		}

		// porosity
		if (i >= n_matrix)
		{
			biot_mult = comp_mult = 0.0;
			phi = poro[i];
			phi_n = poro[i];
		}
		else
		{
			eps_vol[i] = biot_mult / V[i];
			biot_mult -= V[i] * eps_vol_ref[i];
			RHS[i * N_VARS + P_VAR] += -V[i] * eps_vol_ref[i] * (op_vals_arr[i * N_OPS + ACC_OP] - op_vals_arr_n[i * N_OPS + ACC_OP]);
			comp_mult = cs[i];
			phi = poro[i] + comp_mult * (X[i * N_VARS + P_VAR] - Xref[N_VARS * i + P_VAR]);
			phi_n = poro[i] + comp_mult * (Xn[i * N_VARS + P_VAR] - Xn_ref[N_VARS * i + P_VAR]);
		}

		if (FIND_EQUILIBRIUM || geomechanics_mode[i])
		{
			Jac[diag_idx + P_VAR * N_VARS + P_VAR] = V[i];
		}
		else
		{
			RHS[i * N_VARS + P_VAR] += V[i] * (phi * op_vals_arr[i * N_OPS + ACC_OP] - phi_n * op_vals_arr_n[i * N_OPS + ACC_OP]);
			Jac[diag_idx + P_VAR * N_VARS + P_VAR] += (V[i] * phi + biot_mult) * op_ders_arr[(i * N_OPS + ACC_OP) * NC_];
			Jac[diag_idx + P_VAR * N_VARS + P_VAR] += V[i] * comp_mult * op_vals_arr[i * N_OPS + ACC_OP];
		}

		if (dyn_i)
		{
			// momentum inertia: rho * V * [(1 - alpha_m) a^{n+1} + alpha_m a^n], with a^{n+1}(u^{n+1}) given by time_integration
			for (d = 0; d < ND_; d++)
			{
				acc_cur[d] = scheme_acceleration(i, d);
				RHS[i * N_VARS + U_VAR + d] += momentum_inertia * mesh->volume[i] * (ti.w_m * acc_cur[d] + (1.0 - ti.w_m) * acc[ND_ * i + d]) / engine_pm_cpu::BAR_DAY2_TO_PA_S2;
				Jac[diag_idx + (U_VAR + d) * N_VARS + U_VAR + d] += momentum_inertia * mesh->volume[i] * ti.w_m * ti.da_du / engine_pm_cpu::BAR_DAY2_TO_PA_S2;
			}
		}

		// calc CFL for dynamic reservoir cells: |F| dt^2 / (rho V |du|) ~ omega dt (relative velocity change per step)
		// for every scheme; F / (rho V a^{n+1}) would be ~1 by the momentum balance itself
		if (i < n_res_blocks)
		{
			if (dyn_i)
			{
				CFL_max_local = 0.0;
				for (uint8_t dd = 0; dd < ND_; dd++)
				{
					const value_t du = X[i * N_VARS + U_VAR + dd] - Xn[i * N_VARS + U_VAR + dd];
					if (fabs(du) > EQUALITY_TOLERANCE) // resting component: 0 / 0
					{
						tmp = engine_pm_cpu::BAR_DAY2_TO_PA_S2 * CFL_mech[dd] / momentum_inertia / mesh->volume[i] / (du / dt / dt);
						CFL_max_local += tmp * tmp;
					}
				}
				CFL_max_global = std::max(CFL_max_global, sqrt(CFL_max_local));
			}

			// volumetric forces and source/sink
			for (d = 0; d < ND_; d++)
			{
				RHS[i * N_VARS + U_VAR + d] += V[i] * f[i * N_VARS + d];
			}
			RHS[i * N_VARS + P_VAR] += V[i] * dt * f[i * N_VARS + P_VAR];
		}
	}

#ifdef _OPENMP
#pragma omp critical
	CFL_max = std::max(CFL_max, CFL_max_global); // thread maximum (CFL_max_local is per-cell scratch)
	}
#else
	CFL_max = CFL_max_global;
#endif
	for (auto &contact : contacts)
	{
		contact.implicit_scheme_multiplier = 1.0;

		if (FIND_EQUILIBRIUM)
			contact.set_state(pm::TRUE_STUCK);

		if (contact_solver == pm::FLUX_FROM_PREVIOUS_ITERATION)
			contact.add_to_jacobian_linear(dt, jacobian, RHS, X, fluxes, fluxes_biot, Xn, fluxes_n, fluxes_biot_n, Xref, fluxes_ref, fluxes_biot_ref, Xn_ref, fluxes_ref_n, fluxes_biot_ref_n);
		else if (contact_solver == pm::RETURN_MAPPING)
			contact.add_to_jacobian_return_mapping(dt, jacobian, RHS, X, fluxes, fluxes_biot, Xn, fluxes_n, fluxes_biot_n, Xref, fluxes_ref, fluxes_biot_ref, Xn_ref, fluxes_ref_n, fluxes_biot_ref_n);
		else if (contact_solver == pm::LOCAL_ITERATIONS)
			contact.add_to_jacobian_local_iters(dt, jacobian, RHS, X, fluxes, fluxes_biot, Xn, fluxes_n, fluxes_biot_n, Xref, fluxes_ref, fluxes_biot_ref, Xn_ref, fluxes_ref_n, fluxes_biot_ref_n);
	}
	for (ms_well *w : wells)
	{
		value_t *jac_well_head = &(jacobian->get_values()[jacobian->get_rows_ptr()[w->well_head_idx] * N_VARS_SQ]);
		w->add_to_jacobian(dt, X, jac_well_head, RHS);
		for (uint8_t d = 0; d < ND_; d++)
		{
			Jac[N_VARS_SQ * diag_ind[w->well_head_idx] + (U_VAR + d) * N_VARS + U_VAR + d] = 1.0;
			Jac[N_VARS_SQ * diag_ind[w->well_body_idx] + (U_VAR + d) * N_VARS + U_VAR + d] = 1.0;
		}
	}
	return 0;
};

int engine_pm_cpu::solve_explicit_scheme(value_t _dt)
{
	dt = _dt;
	// We need extended connection list for that with all connections for each block

	index_t n_blocks = mesh->n_blocks;
	index_t n_matrix = mesh->n_matrix;
	index_t n_res_blocks = mesh->n_res_blocks;
	index_t n_bounds = mesh->n_bounds;
	index_t n_conns = mesh->n_conns;
	index_t* diag_ind = Jacobian->get_diag_ind();
	index_t* rows = Jacobian->get_rows_ptr();
	index_t* cols = Jacobian->get_cols_ind();
	index_t* row_thread_starts = Jacobian->get_row_thread_starts();

	const index_t* block_m = mesh->block_m.data();
	const index_t* block_p = mesh->block_p.data();
	const index_t* stencil = mesh->stencil.data();
	const index_t* offset = mesh->offset.data();
	const value_t* tran = mesh->tran.data();
	const value_t* tran_biot = mesh->tran_biot.data();
	value_t* bc = mesh->bc.data();
	value_t* bc_prev = mesh->bc_n.data();
	value_t* bc_ref = mesh->bc_ref.data();
	const value_t* rhs = mesh->rhs.data();
	const value_t* rhs_biot = mesh->rhs_biot.data();
	const value_t* f = mesh->f.data();
	const value_t* V = mesh->volume.data();
	const value_t* cs = mesh->rock_compressibility.data();
	const value_t* poro = mesh->poro.data();
	value_t* pz_bounds = mesh->pz_bounds.data();
	//const value_t *p_ref = mesh->ref_pressure.data();
	const value_t* eps_vol_ref = mesh->ref_eps_vol.data();

	// Zero the assembly targets ONCE, outside the parallel region: inside it every thread
	// re-zeroed the shared arrays while the others were already accumulating (data race).
	std::fill(RHS.begin(), RHS.end(), 0.0);
	std::fill(fluxes.begin(), fluxes.end(), 0.0);
	std::fill(fluxes_biot.begin(), fluxes_biot.end(), 0.0);
	CFL_max = 0.0; // maximum over the cells of this assembly

#ifdef _OPENMP
	//#pragma omp parallel reduction (max: CFL_max)
#pragma omp parallel
	{
		int id = omp_get_thread_num();
		index_t start = row_thread_starts[id];
		index_t end = row_thread_starts[id + 1];
#else
	index_t start = 0;
	index_t end = n_blocks;
#endif //_OPENMP


	int connected_with_well;
	index_t i, j, upwd_jac_idx, upwd_idx, diag_idx, jac_idx = 0, st_id = 0, conn_st_id = 0, idx, csr_idx_start, csr_idx_end, cur_conn_id;
	index_t conn_id = static_cast<index_t>(std::lower_bound(block_m, block_m + n_conns, start) - block_m);
	value_t CFL_mech[ND_];
	value_t CFL_max_global = 0, CFL_max_local;
	value_t p_diff, gamma, * cur_bc, * cur_bc_prev, * ref_bc, biot_mult, comp_mult, phi, phi_n, * buf, * buf_prev, p_ref_cur, * n;
	uint8_t d, v;
	value_t tmp;

	for (i = start; i < end; ++i)
	{
		// index of diagonal block entry for block i in CSR values array
		diag_idx = N_VARS_SQ * diag_ind[i];
		// index of first entry for block i in CSR cols array
		csr_idx_start = rows[i];
		// index of last entry for block i in CSR cols array
		csr_idx_end = rows[i + 1];
		// index of first entry for block i in connection array (has all entries of CSR except diagonals, ordering is identical)
		//index_t conn_idx = csr_idx_start - i;
		connected_with_well = 0;

		//jac_idx = N_VARS_SQ * csr_idx_start;
		CFL_mech[0] = CFL_mech[1] = CFL_mech[2] = biot_mult = 0.0;
		for (; block_m[conn_id] == i && conn_id < n_conns; conn_id++)
		{
			j = block_p[conn_id];
			if (j >= n_res_blocks && j < n_blocks)
				connected_with_well = 1;

			// Fluid flux evaluation & biot flux
			gamma = 0.0;
			for (conn_st_id = offset[conn_id]; conn_st_id < offset[conn_id + 1]; conn_st_id++)
			{
				if (stencil[conn_st_id] < n_blocks)
				{
					buf = &X[N_VARS * stencil[conn_st_id]];
					buf_prev = &Xn[N_VARS * stencil[conn_st_id]];
				}
				else
				{
					buf = &bc[N_VARS * (stencil[conn_st_id] - n_blocks)];
					buf_prev = &bc_prev[N_VARS * (stencil[conn_st_id] - n_blocks)];
				}
				for (v = 0; v < N_VARS; v++)
				{
					gamma += tran[conn_st_id * N_VARS_SQ + P_VAR * N_VARS + v] * buf[v];
					biot_mult += tran_biot[conn_st_id * N_VARS_SQ + P_VAR * N_VARS + v] * buf[v];
					fluxes_biot[N_VARS * conn_id + P_VAR] += tran_biot[conn_st_id * N_VARS_SQ + P_VAR * N_VARS + v] * (buf[v] - buf_prev[v]) / dt;
				}
			}

			gamma += op_vals_arr[i * N_OPS + GRAV_OP] * rhs[N_VARS * conn_id + P_VAR];
			biot_mult += op_vals_arr[i * N_OPS + GRAV_OP] * rhs_biot[N_VARS * conn_id + P_VAR];

			// Identify upwind direction
			if (gamma >= 0)
			{
				upwd_idx = i;
				upwd_jac_idx = diag_ind[i];
				fluxes[N_VARS * conn_id + P_VAR] = gamma * op_vals_arr[i * N_OPS + FLUX_OP] / op_vals_arr[i * N_OPS + ACC_OP];
			}
			else
			{
				upwd_idx = j;
				if (j > n_blocks)
					upwd_jac_idx = csr_idx_end;
				fluxes[N_VARS * conn_id + P_VAR] = gamma * op_vals_arr[j * N_OPS + FLUX_OP] / op_vals_arr[j * N_OPS + ACC_OP];
			}

			// Inner contribution
			conn_st_id = offset[conn_id];
			for (st_id = csr_idx_start; st_id < csr_idx_end && conn_st_id < offset[conn_id + 1]; st_id++)
			{
				if (stencil[conn_st_id] == cols[st_id])
				{
					if (gamma < 0 && stencil[conn_st_id] == j)
						upwd_jac_idx = st_id;

					p_ref_cur = Xref[N_VARS * stencil[conn_st_id] + P_VAR];
					// momentum balance
					for (d = 0; d < ND_; d++)
					{
						for (v = 0; v < ND_; v++)
						{
							fluxes[N_VARS * conn_id + U_VAR + d] += tran[conn_st_id * N_VARS_SQ + d * N_VARS + U_VAR + v] * (X[stencil[conn_st_id] * N_VARS + U_VAR + v] - Xref[stencil[conn_st_id] * N_VARS + U_VAR + v]);
							fluxes_biot[N_VARS * conn_id + U_VAR + d] += tran_biot[conn_st_id * N_VARS_SQ + d * N_VARS + U_VAR + v] * (X[stencil[conn_st_id] * N_VARS + U_VAR + v] - Xref[stencil[conn_st_id] * N_VARS + U_VAR + v]);
						}
						fluxes[N_VARS * conn_id + U_VAR + d] += tran[conn_st_id * N_VARS_SQ + d * N_VARS + P_VAR] * (X[stencil[conn_st_id] * N_VARS + P_VAR] - p_ref_cur);
						fluxes_biot[N_VARS * conn_id + U_VAR + d] += tran_biot[conn_st_id * N_VARS_SQ + d * N_VARS + P_VAR] * (X[stencil[conn_st_id] * N_VARS + P_VAR] - p_ref_cur);
					}
					// mass balance
					for (v = 0; v < N_VARS; v++)
					{
						// biot
						fluxes_biot[N_VARS * conn_id + P_VAR] += tran_biot[conn_st_id * N_VARS_SQ + N_VARS * P_VAR + v] * (X[stencil[conn_st_id] * N_VARS + v] - Xref[stencil[conn_st_id] * N_VARS + v]);
						RHS[i * N_VARS + P_VAR] += tran_biot[conn_st_id * N_VARS_SQ + N_VARS * P_VAR + v] *
							(op_vals_arr[i * N_OPS + ACC_OP] * X[stencil[conn_st_id] * N_VARS + v] -
								op_vals_arr_n[i * N_OPS + ACC_OP] * Xn[stencil[conn_st_id] * N_VARS + v]);
					}
					conn_st_id++;
				}
			}
			// Boundary contribution
			for (; conn_st_id < offset[conn_id + 1]; conn_st_id++)
			{
				if (stencil[conn_st_id] >= n_blocks)
				{
					idx = N_VARS * (stencil[conn_st_id] - n_blocks);
					cur_bc = &bc[idx];
					cur_bc_prev = &bc_prev[idx];
					ref_bc = &bc_ref[idx];
					// momentum balance
					for (d = 0; d < ND_; d++)
					{
						for (v = 0; v < N_VARS; v++)
						{
							fluxes[N_VARS * conn_id + U_VAR + d] += tran[conn_st_id * N_VARS_SQ + d * N_VARS + v] * (cur_bc[v] - ref_bc[v]);
							fluxes_biot[N_VARS * conn_id + U_VAR + d] += tran_biot[conn_st_id * N_VARS_SQ + d * N_VARS + v] * (cur_bc[v] - ref_bc[v]);
						}
					}
					// mass balance
					for (v = 0; v < N_VARS; v++)
					{
						// biot
						fluxes_biot[N_VARS * conn_id + P_VAR] += tran_biot[conn_st_id * N_VARS_SQ + N_VARS * P_VAR + v] * (cur_bc[v] - ref_bc[v]);
						RHS[i * N_VARS + P_VAR] += tran_biot[conn_st_id * N_VARS_SQ + N_VARS * P_VAR + v] *
							(op_vals_arr[i * N_OPS + ACC_OP] * cur_bc[v] - op_vals_arr_n[i * N_OPS + ACC_OP] * cur_bc_prev[v]);
					}
				}
			}

			for (d = 0; d < ND_; d++)
			{
				fluxes[N_VARS * conn_id + U_VAR + d] += op_vals_arr[i * N_OPS + GRAV_OP] * rhs[N_VARS * conn_id + U_VAR + d];
				fluxes_biot[N_VARS * conn_id + U_VAR + d] += op_vals_arr[i * N_OPS + GRAV_OP] * rhs_biot[N_VARS * conn_id + U_VAR + d];
			}
			fluxes_biot[N_VARS * conn_id + P_VAR] += rhs_biot[N_VARS * conn_id + P_VAR] * op_vals_arr[i * N_OPS + GRAV_OP];

			// gravity

			for (d = 0; d < ND_; d++)
			{
				RHS[i * N_VARS + U_VAR + d] += fluxes_ref[N_VARS * conn_id + U_VAR + d] + fluxes[N_VARS * conn_id + U_VAR + d];
				RHS[i * N_VARS + U_VAR + d] += fluxes_biot_ref[N_VARS * conn_id + U_VAR + d] + fluxes_biot[N_VARS * conn_id + U_VAR + d];
				CFL_mech[d] += fluxes_ref_n[N_VARS * conn_id + U_VAR + d] + fluxes_n[N_VARS * conn_id + U_VAR + d] +
					fluxes_biot_ref_n[N_VARS * conn_id + U_VAR + d] + fluxes_biot_n[N_VARS * conn_id + U_VAR + d];
			}
			RHS[i * N_VARS + P_VAR] += dt * op_vals_arr[upwd_idx * N_OPS + FLUX_OP] * gamma;
			//RHS[i * N_VARS + P_VAR] += op_vals_arr[i * N_OPS + ACC_OP] * (fluxes_biot_ref[N_VARS * conn_id + P_VAR] + fluxes_biot[N_VARS * conn_id + P_VAR]) -
			//							op_vals_arr_n[i * N_OPS + ACC_OP] * (fluxes_biot_ref_n[N_VARS * conn_id + P_VAR] + fluxes_biot_n[N_VARS * conn_id + P_VAR]);

			RHS[i * N_VARS + P_VAR] += rhs_biot[N_VARS * conn_id + P_VAR] *
				(op_vals_arr[i * N_OPS + ACC_OP] * op_vals_arr[i * N_OPS + GRAV_OP] - op_vals_arr_n[i * N_OPS + ACC_OP] * op_vals_arr_n[i * N_OPS + GRAV_OP]);
		}

		// porosity
		if (i >= n_matrix)
		{
			biot_mult = comp_mult = 0.0;
			phi = poro[i];
			phi_n = poro[i];
		}
		else
		{
			eps_vol[i] = biot_mult / V[i];
			biot_mult -= V[i] * eps_vol_ref[i];
			RHS[i * N_VARS + P_VAR] += -V[i] * eps_vol_ref[i] * (op_vals_arr[i * N_OPS + ACC_OP] - op_vals_arr_n[i * N_OPS + ACC_OP]);
			comp_mult = cs[i];
			phi = poro[i] + comp_mult * (X[i * N_VARS + P_VAR] - Xref[N_VARS * i + P_VAR]);
			phi_n = poro[i] + comp_mult * (Xn[i * N_VARS + P_VAR] - Xn_ref[N_VARS * i + P_VAR]);
		}

		if (FIND_EQUILIBRIUM || geomechanics_mode[i])
		{
			jacobian_explicit_scheme[i * N_VARS + P_VAR] = V[i];
		}
		else
		{
			RHS[i * N_VARS + P_VAR] += V[i] * (phi * op_vals_arr[i * N_OPS + ACC_OP] - phi_n * op_vals_arr_n[i * N_OPS + ACC_OP]);
			jacobian_explicit_scheme[i * N_VARS + P_VAR] = (V[i] * phi + biot_mult) * op_ders_arr[(i * N_OPS + ACC_OP) * NC_];
			jacobian_explicit_scheme[i * N_VARS + P_VAR] += V[i] * comp_mult * op_vals_arr[i * N_OPS + ACC_OP];
		}

		if (!FIND_EQUILIBRIUM)
		{
			// momentum inertia
			if (dt > 0.0)
			{
				for (d = 0; d < ND_; d++)
				{
					RHS[i * N_VARS + U_VAR + d] += momentum_inertia * mesh->volume[i] * (X[i * N_VARS + U_VAR + d] - Xn[i * N_VARS + U_VAR + d]) / dt / dt / engine_pm_cpu::BAR_DAY2_TO_PA_S2;
					jacobian_explicit_scheme[i * N_VARS + U_VAR + d] += momentum_inertia * mesh->volume[i] / dt / dt / engine_pm_cpu::BAR_DAY2_TO_PA_S2;
				}

				if (dt1 > 0.0)
				{
					for (d = 0; d < ND_; d++)
					{
						RHS[i * N_VARS + U_VAR + d] += -momentum_inertia * mesh->volume[i] * (Xn[i * N_VARS + U_VAR + d] - Xn1[i * N_VARS + U_VAR + d]) / dt / dt1 / engine_pm_cpu::BAR_DAY2_TO_PA_S2;
					}
				}
			}
		}

		// calc CFL for reservoir cells, not connected with wells
		if (i < n_res_blocks)
		{
			// volumetric forces and source/sink
			for (d = 0; d < ND_; d++)
			{
				RHS[i * N_VARS + U_VAR + d] += V[i] * f[i * N_VARS + d];
			}
			RHS[i * N_VARS + P_VAR] += V[i] * dt * f[i * N_VARS + P_VAR];

			if (fabs(momentum_inertia) > 0.0 && dt1 > 0.0)
			{
				CFL_max_local = 0.0;
				for (uint8_t d = 0; d < ND_; d++)
				{
					tmp = engine_pm_cpu::BAR_DAY2_TO_PA_S2 * CFL_mech[d] / momentum_inertia / mesh->volume[i] /
						((Xn[i * N_VARS + U_VAR + d] - Xn1[i * N_VARS + U_VAR + d]) / dt1 / dt1);
					if (fabs(Xn[i * N_VARS + U_VAR + d] - Xn1[i * N_VARS + U_VAR + d]) > 0.0)
					  CFL_max_local += tmp * tmp;
				}
			  	CFL_max_global = std::max(CFL_max_global, sqrt(CFL_max_local));
			}
		}

		// solve the equation
		if (i < n_matrix)
		{
			for (d = 0; d < N_VARS; d++)
				dX[i * N_VARS + d] = RHS[i * N_VARS + d] / jacobian_explicit_scheme[i * N_VARS + d];
		}
		else if (i < n_res_blocks)
		{
			dX[i * N_VARS + P_VAR] = RHS[i * N_VARS + P_VAR] / jacobian_explicit_scheme[i * N_VARS + P_VAR];
		}
	}

#ifdef _OPENMP
#pragma omp critical
	CFL_max = std::max(CFL_max, CFL_max_global); // thread maximum (CFL_max_local is per-cell scratch)
	}
#else
	CFL_max = CFL_max_global;
#endif
	for (auto& contact : contacts)
	{
		contact.implicit_scheme_multiplier = 0.0;

		if (FIND_EQUILIBRIUM)
			contact.set_state(pm::TRUE_STUCK);

		if (contact_solver == pm::FLUX_FROM_PREVIOUS_ITERATION)
			contact.add_to_jacobian_linear(dt, Jacobian, RHS, X, fluxes, fluxes_biot, Xn, fluxes_n, fluxes_biot_n, Xref, fluxes_ref, fluxes_biot_ref, Xn_ref, fluxes_ref_n, fluxes_biot_ref_n);
		else if (contact_solver == pm::RETURN_MAPPING)
			contact.add_to_jacobian_return_mapping(dt, Jacobian, RHS, X, fluxes, fluxes_biot, Xn, fluxes_n, fluxes_biot_n, Xref, fluxes_ref, fluxes_biot_ref, Xn_ref, fluxes_ref_n, fluxes_biot_ref_n);
		else if (contact_solver == pm::LOCAL_ITERATIONS)
			contact.add_to_jacobian_local_iters(dt, Jacobian, RHS, X, fluxes, fluxes_biot, Xn, fluxes_n, fluxes_biot_n, Xref, fluxes_ref, fluxes_biot_ref, Xn_ref, fluxes_ref_n, fluxes_biot_ref_n);

		contact.solve_explicit_scheme(RHS, dX);
	}
	for (ms_well* w : wells)
	{
		value_t* jac_well_head = explicit_scheme_dummy_well_jacobian.data();
		w->add_to_jacobian(dt, X, jac_well_head, RHS);
	}
	return 0;
}

void engine_pm_cpu::apply_obl_axis_local_correction(std::vector<value_t> &X, std::vector<value_t> &dX)
{
	double max_ratio = 0;
	index_t n_vars_total = X.size();
	index_t n_obl_fixes = 0;

	for (index_t i = 0; i < mesh->n_blocks; i++)
	{
		value_t *axis_min = &op_axis_min[mesh->op_num[i]][0];
		value_t *axis_max = &op_axis_max[mesh->op_num[i]][0];
		for (index_t v = 0; v < nc; v++)
		{
			value_t new_x = X[i * n_vars + P_VAR + v] - dX[i * n_vars + P_VAR + v];
			if (new_x > axis_max[v])
			{
				dX[i * n_vars + P_VAR + v] = X[i * n_vars + P_VAR + v] - axis_max[v];
				// output only for the first time
				if (n_obl_fixes == 0)
				{
					std::cout << "OBL axis correction: block " << i << " variable " << v << " shoots over axis limit of " << axis_max[v] << " to " << new_x << std::endl;
				}
				n_obl_fixes++;
			}
			else if (new_x < axis_min[v])
			{
				dX[i * n_vars + P_VAR + v] = X[i * n_vars + P_VAR + v] - axis_min[v];
				// output only for the first time
				if (n_obl_fixes == 0)
				{
					std::cout << "OBL axis correction: block " << i << " variable " << v << " shoots under axis limit of " << axis_min[v] << " to " << new_x << std::endl;
				}
				n_obl_fixes++;
			}
		}
	}

	if (n_obl_fixes > 0)
	{
		std::cout << "OBL axis correction applied " << n_obl_fixes << " time(s) \n";
	}
}

void engine_pm_cpu::extract_Xop()
{
	if (Xop.size() < (mesh->n_blocks + mesh->n_bounds) * NC_)
	{
		Xop.resize((mesh->n_blocks + mesh->n_bounds) * NC_);
	}
	for (index_t i = 0; i < mesh->n_blocks; i++)
	{
		Xop[i * NC_] = X[i * N_VARS + P_VAR];
	}
	for (index_t i = 0; i < mesh->n_bounds; i++)
	{
		Xop[(mesh->n_blocks + i) * NC_] = mesh->pz_bounds[i * NC_];
	}
}

std::vector<value_t>
engine_pm_cpu::calc_newton_dev()
{
	/*switch (residual_norm_type)
	{
	case sim_params::L1:
	{
		return calc_newton_residual_L1();
	}
	case sim_params::L2:
	{
		return calc_newton_residual_L2();
	}
	case sim_params::LINF:
	{
		return calc_newton_residual_Linf();
	}
	default:
	{*/
	return calc_newton_dev_L2();
	//}
	//}
}

std::vector<value_t>
engine_pm_cpu::calc_newton_dev_L2()
{
	std::vector<value_t> two_dev(3, 0);
	std::vector<value_t> dev(n_vars, 0);
	std::vector<value_t> norm(n_vars, 0);
	value_t gap_dev = 0.0, norm_gap = 0.0;

	// accumulation of residual
	for (int i = 0; i < mesh->n_matrix; i++)
	{
		for (int c = U_VAR; c < ND_; c++)
		{
			dev[c] += RHS[i * n_vars + c] * RHS[i * n_vars + c];
			norm[c] += mesh->volume[i] * mesh->volume[i];
		}
		dev[P_VAR] += RHS[i * n_vars + P_VAR] * RHS[i * n_vars + P_VAR];
		norm[P_VAR] +=	mesh->volume[i] * mesh->poro[i] * op_vals_arr[i * N_OPS + ACC_OP] *
						mesh->volume[i] * mesh->poro[i] * op_vals_arr[i * N_OPS + ACC_OP];
	}
	// in faults
	for (int i = mesh->n_matrix; i < mesh->n_res_blocks; i++)
	{
		for (int c = U_VAR; c < ND_; c++)
		{
			//dev[c] += RHS[i * n_vars + c] * RHS[i * n_vars + c];
			//norm[c] += mesh->volume[i] * mesh->volume[i];
			gap_dev += RHS[i * n_vars + c] * RHS[i * n_vars + c];
		}
		dev[P_VAR] += RHS[i * n_vars + P_VAR] * RHS[i * n_vars + P_VAR];
		norm[P_VAR] +=	mesh->volume[i] * mesh->poro[i] * op_vals_arr[i * N_OPS + ACC_OP] *
						mesh->volume[i] * mesh->poro[i] * op_vals_arr[i * N_OPS + ACC_OP];
		norm_gap += 1.0;// mesh->volume[i] * mesh->volume[i];
	}
	// flow norm
	two_dev[0] = 0.0;
	for (int c = 0; c < NC_; c++)
	{
		two_dev[0] = std::max(two_dev[0], sqrt(dev[P_VAR + c] / norm[P_VAR + c]));
	}
	dev_p_prev = dev_p;
	dev_p = two_dev[0];
	//mech norm
	two_dev[1] = 0.0;
	for (int c = 0; c < ND_; c++)
	{
		two_dev[1] = std::max(two_dev[1], sqrt(dev[U_VAR + c] / norm[U_VAR + c]));
	}
	dev_u_prev = dev_u;
	dev_u = two_dev[1];
	// gap norm
	if (mesh->n_res_blocks > mesh->n_matrix)
		two_dev[2] = sqrt(gap_dev / norm_gap);

	return two_dev;
}

double
engine_pm_cpu::calc_well_residual_L2()
{
	double residual = 0;
	std::vector<value_t> res(n_vars, 0);
	std::vector<value_t> norm(n_vars, 0);

	std::vector<value_t> av_op(n_vars, 0);
	average_operator(av_op);

	for (ms_well *w : wells)
	{
		// first sum up RHS for well segments which have perforations
		int nperf = w->perforations.size();
		for (int ip = 0; ip < nperf; ip++)
		{
			for (int v = 0; v < n_vars; v++)
			{
				index_t i_w, i_r;
				value_t wi, wid;
				std::tie(i_w, i_r, wi, wid) = w->perforations[ip];

				res[v] += RHS[(w->well_body_idx + i_w) * n_vars + v] * RHS[(w->well_body_idx + i_w) * n_vars + v];
				norm[v] += PV[w->well_body_idx + i_w] * av_op[v] * PV[w->well_body_idx + i_w] * av_op[v];
			}
		}
		// and then add RHS for well control equations
		for (int v = 0; v < n_vars; v++)
		{
			// well constraints should not be normalized, so pre-multiply by norm
			res[v] += RHS[w->well_head_idx * n_vars + v] * RHS[w->well_head_idx * n_vars + v] *
				PV[w->well_body_idx] * av_op[v] * PV[w->well_body_idx] * av_op[v];
		}
	}

	for (int v = 0; v < n_vars; v++)
	{
		residual = std::max(residual, sqrt(res[v] / norm[v]));
	}

	well_residual_prev_dt = well_residual_last_dt;
	well_residual_last_dt = residual;

	return residual;
}

int engine_pm_cpu::assemble_linear_system(value_t deltat)
{
	newton_update_coefficient = 1.0;
	// switch constraints if needed
	timer->node["jacobian assembly"].start();
	for (ms_well *w : wells)
	{
		w->check_constraints(deltat, X);
	}

	// evaluate all operators and their derivatives
	timer->node["jacobian assembly"].node["interpolation"].start();

	extract_Xop();
	for (int r = 0; r < acc_flux_op_set_list.size(); r++)
	{
		int result = acc_flux_op_set_list[r]->evaluate_with_derivatives(Xop, block_idxs[r], op_vals_arr, op_ders_arr);
		if (result < 0)
			return 0;
	}

	timer->node["jacobian assembly"].node["interpolation"].stop();

	// assemble jacobian
	if (TIME_DEPENDENT_DISCRETIZATION)
		assemble_jacobian_array_time_dependent_discr(deltat, X, Jacobian, RHS);
	else if (EXPLICIT_SCHEME)
		solve_explicit_scheme(deltat);
	else
		assemble_jacobian_array(deltat, X, Jacobian, RHS);

#ifdef WITH_GPU
	if (params->linear_type >= sim_params::GPU_GMRES_CPR_AMG)
	{
		timer->node["jacobian assembly"].node["send_to_device"].start();
		Jacobian->copy_values_to_device();
		timer->node["jacobian assembly"].node["send_to_device"].stop();
	}
#endif

	timer->node["jacobian assembly"].stop();
	return 0;
}

int engine_pm_cpu::apply_newton_update(value_t dt)
{
	/*if (newton_chop_mode == sim_params::NEWTON_GLOBAL_CHOP)
	{
		// max gap
		/*for (index_t i = mesh->n_matrix; i < mesh->n_res_blocks; i++)
		{
			for (uint8_t d = 0; d < ND_; d++)
				max_gap_change = std::max(max_gap_change, fabs(dX[N_VARS * i + U_VAR + d]));
		}
		if (contacts[0].max_allowed_gap_change > 0 && max_gap_change > contacts[0].max_allowed_gap_change)
		{
			mult = 0.5;
			printf("Global chop activated!\n");
		}

		value_t cur_norm, prev_norm;
		prev_norm = sqrt(dev_p_prev * dev_p_prev + dev_u_prev * dev_u_prev + well_residual_prev_dt * well_residual_prev_dt);
		cur_norm = sqrt(dev_p * dev_p + dev_u * dev_u + well_residual_last_dt * well_residual_last_dt);
		if (cur_norm > 0.9 * prev_norm)
		{
			newton_update_coefficient = 0.1;
			printf("Global chop activated!\n");
		}
	}*/

	//for (auto& contact : contacts)
	//	contact.apply_direction_chop(X, Xn, dX);


	for (index_t i = 0; i < mesh->n_blocks; i++)
	{
		for (uint8_t d = 0; d < ND_; d++)
			X[N_VARS * i + U_VAR + d] -= newton_update_coefficient * dX[N_VARS * i + U_VAR + d];
		X[N_VARS * i + P_VAR] -= newton_update_coefficient * dX[N_VARS * i + P_VAR];
	}

	return 0;
}

int engine_pm_cpu::solve_linear_equation()
{
	int r_code;
	char buffer[1024];
	last_linear_iters = 0;

	// Externally injected solver (spec path) takes precedence; the
	// ls_params-built bank remains reachable through the legacy
	// active_linear_solver_id switch (> 0), used by the proprietary
	// dynamic-mode flow. On the spec path, mid-run changes go through
	// DartsModel.update_solver (live reconfigure / re-injection).
	if (linear_solver_external && active_linear_solver_id == 0)
	  linear_solver = linear_solver_external.get();
	else if (active_linear_solver_id >= 0 &&
	         static_cast<size_t>(active_linear_solver_id) < linear_solvers.size())
	  linear_solver = linear_solvers[active_linear_solver_id];
	else
	  throw std::runtime_error(
		  "engine_pm_cpu: active_linear_solver_id=" + std::to_string(active_linear_solver_id) +
		  " is out of range (" + std::to_string(linear_solvers.size()) + " solvers built)");

	/*if (1) //changed this to write jacobian to file!
	{
		static_cast<csr_matrix<N_VARS>*>(Jacobian)->write_matrix_to_file_mm(("jac_nc_dar_" + std::to_string(output_counter++) + ".csr").c_str());
		write_vector_to_file("jac_nc_dar.rhs", RHS);
		write_vector_to_file("jac_nc_dar.sol", dX);
	//apply_newton_update(deltat);
	//write_vector_to_file("X_nc_dar", X);
	//write_vector_to_file("Xn_nc_dar", Xn);
	//std::vector<value_t> buf(RHS.size(), 0.0);
	//Jacobian->matrix_vector_product(dX.data(), buf.data());
	//std::transform(buf.begin(), buf.end(), RHS.begin(), buf.begin(), std::minus<double>());
	//write_vector_to_file("diff", buf);
	//exit(0);
	//return 0;
	}*/

	// scaling according to dimensions
	if (SCALE_DIMLESS)
	  make_dimensionless();

	// row-wise scaling
	if (SCALE_ROWS)
	  scale_rows();

	timer->node["linear solver setup"].start();
	//static_cast<linsolv_bos_fs_cpr<N_VARS>*>(static_cast<linsolv_bos_gmres<N_VARS>*>(linear_solver)->prec)->set_block_sizes(mesh->n_matrix, mesh->n_fracs, mesh->n_blocks - mesh->n_res_blocks);
	r_code = linear_solver->setup(Jacobian);
	timer->node["linear solver setup"].stop();

	if (r_code)
	{
		sprintf(buffer, "ERROR: Linear solver setup returned %d \n", r_code);
		std::cout << buffer << std::flush;
		return 1;
	}

	timer->node["linear solver solve"].start();
	r_code = linear_solver->solve(&RHS[0], &dX[0]);
	timer->node["linear solver solve"].stop();

	if (print_linear_system) // changed this to write jacobian to file!
	{
            #ifndef OPENDARTS_LINEAR_SOLVERS
	    static_cast<csr_matrix<N_VARS>*>(Jacobian)->write_matrix_to_file_mm(("jac_nc_dar_" + std::to_string(output_counter) + ".csr").c_str());
            #endif  // OPENDARTS_LINEAR_SOLVERS
		Jacobian->write_matrix_to_file(("jac_dar_" + std::to_string(output_counter) + ".csr").c_str());
		write_vector_to_file("jac_nc_dar_" + std::to_string(output_counter) + ".rhs", RHS);
		write_vector_to_file("jac_nc_dar_" + std::to_string(output_counter) + ".sol", dX);
		output_counter++;
		//apply_newton_update(deltat);
		//write_vector_to_file("X_nc_dar", X);
		//write_vector_to_file("Xn_nc_dar", Xn);
		//std::vector<value_t> buf(RHS.size(), 0.0);
		//Jacobian->matrix_vector_product(dX.data(), buf.data());
		//std::transform(buf.begin(), buf.end(), RHS.begin(), buf.begin(), std::minus<double>());
		//write_vector_to_file("diff", buf);
		//exit(0);
		//return 0;
	}

	if (SCALE_DIMLESS)
	  dimensionalize_unknowns();

	/*if (SCALE_DIMLESS)
	{
	  const value_t mom_dim = p_dim / x_dim;
	  const value_t mass_dim_base = p_dim * t_dim * t_dim * x_dim;
	  const value_t mass_dim_geom = p_dim * x_dim * x_dim * x_dim;
	  value_t mass_dim;
	  // matrix + frac
	  for (index_t i = 0; i < mesh->n_res_blocks; i++)
	  {
		if (geomechanics_mode[i])
		  mass_dim = mass_dim_geom;
		else
		  mass_dim = mass_dim_base;

		for (index_t c = U_VAR; c < U_VAR + ND_; c++)
		{
		  RHS[i * N_VARS + c] *= mom_dim;
		  dX[i * N_VARS + c] *= x_dim;
		}
		RHS[i * N_VARS + P_VAR] *= mass_dim;
		dX[i * N_VARS + P_VAR] *= p_dim;
	  }

	  // wells
	  /*for (ms_well* w : wells)
	  {
		if (geomechanics_mode[w->well_body_idx])
		  mass_dim = mass_dim_geom;
		else
		  mass_dim = mass_dim_base;

		RHS[w->well_body_idx * N_VARS + P_VAR] *= mass_dim;
		dX[w->well_body_idx * N_VARS + P_VAR] *= p_dim;
	  }
	}*/

	// Unified solve() convention: a POSITIVE code is "budget exhausted, iterate
	// usable" -- reported as engine status 3 for the nonlinear policy to act on.
	if (const int nc = classify_linear_solve_status(r_code); nc == 3)
		return 3;
	if (r_code)
	{
		sprintf(buffer, "ERROR: Linear solver solve returned %d \n", r_code);
		std::cout << buffer << std::flush;
		return 2;
	}
	else
	{
		sprintf(buffer, "\t (%.4e, %.4e, %.4e, %.4e): lin %d (%.1e)\n",
				dev_p, dev_u, dev_g, well_residual_last_dt,
				linear_solver->get_n_iters(), linear_solver->get_residual());
		std::cout << buffer << std::flush;
		last_linear_iters = linear_solver->get_n_iters();
		last_linear_residual = linear_solver->get_residual();
	}
	return 0;
}

int engine_pm_cpu::post_newtonloop(value_t deltat, value_t time, index_t converged)
{
	dev_u = dev_p = well_residual_last_dt = std::numeric_limits<value_t>::infinity();

	if (!converged)
	{
		for (auto& contact : contacts)
		{
		  std::copy(contact.states_n.begin(), contact.states_n.end(), contact.states.begin());
		}

		X = Xn;
		Xref = Xn_ref;
		std::copy(fluxes_n.begin(), fluxes_n.end(), fluxes.begin());
		std::copy(fluxes_biot_n.begin(), fluxes_biot_n.end(), fluxes_biot.begin());
		std::copy(fluxes_ref_n.begin(), fluxes_ref_n.end(), fluxes_ref.begin());
		std::copy(fluxes_biot_ref_n.begin(), fluxes_biot_ref_n.end(), fluxes_biot_ref.begin());
	}
	else //convergence reached
	{
		time_data["time"].push_back(time + deltat);

		for (ms_well *w : wells)
		{
			w->calc_rates(X, op_vals_arr, time_data);
		}

		// calculate FIPS
		FIPS.assign(nc, 0);
		for (index_t i = 0; i < mesh->n_res_blocks; i++)
		{
			for (uint8_t c = 0; c < nc; c++)
			{
				// assuming ACC_OP is 0
				FIPS[c] += PV[i] * op_vals_arr[i * n_ops + 0 + c];
			}
		}

		for (uint8_t c = 0; c < nc; c++)
		{
			time_data["FIPS c " + std::to_string(c) + " (kmol)"].push_back(FIPS[c]);
		}

		// fault contacts
		for (auto& contact : contacts)
			contact.states_n = contact.states;

		// velocity / acceleration of the dynamic scheme (uses X = u^{n+1}, Xn = u^n: must precede the rotation below)
		commit_dynamic_state(deltat);

		Xn1 = Xn;
		Xn = X;
		Xn_ref = Xref;
		std::copy(fluxes.begin(), fluxes.end(), fluxes_n.begin());
		std::copy(fluxes_biot.begin(), fluxes_biot.end(), fluxes_biot_n.begin());
		std::copy(fluxes_ref.begin(), fluxes_ref.end(), fluxes_ref_n.begin());
		std::copy(fluxes_biot_ref.begin(), fluxes_biot_ref.end(), fluxes_biot_ref_n.begin());
		//std::copy(fluxes.begin(), fluxes.end(), fluxes_iter.begin());
		op_vals_arr_n = op_vals_arr;

		if (TIME_DEPENDENT_DISCRETIZATION)
		{
			if (FIND_EQUILIBRIUM)
			{
				mesh->tran_ref = mesh->tran;
				mesh->rhs_ref = mesh->rhs;
				mesh->tran_biot_ref = mesh->tran_biot;
				mesh->rhs_biot_ref = mesh->rhs_biot;
			}

			std::copy(mesh->tran_biot.begin(), mesh->tran_biot.end(), mesh->tran_biot_n.begin());
			std::copy(mesh->rhs_biot.begin(), mesh->rhs_biot.end(), mesh->rhs_biot_n.begin());
		}

		for (auto& contact : contacts)
		{
			assert(contact.rsf.theta.size() == contact.rsf.theta_n.size());
			std::copy(contact.rsf.theta.begin(), contact.rsf.theta.end(), contact.rsf.theta_n.begin());
		}

		dt1 = deltat;
		t += deltat;
	}
	return converged;
}

int engine_pm_cpu::post_explicit(value_t deltat, value_t time)
{
  int converged = 0;
  char buffer[1024];
  double well_tolerance_coefficient = 1e2;

  converged = 1;

  print_timestep(time + deltat, deltat, 0, 0, 0.0, 0.0);

  time_data["time"].push_back(time + deltat);

  for (ms_well* w : wells)
  {
	w->calc_rates(X, op_vals_arr, time_data);
  }

  // calculate FIPS
  FIPS.assign(nc, 0);
  for (index_t i = 0; i < mesh->n_res_blocks; i++)
  {
	for (uint8_t c = 0; c < nc; c++)
	{
	  // assuming ACC_OP is 0
	  FIPS[c] += PV[i] * op_vals_arr[i * n_ops + 0 + c];
	}
  }

  for (uint8_t c = 0; c < nc; c++)
  {
	time_data["FIPS c " + std::to_string(c) + " (kmol)"].push_back(FIPS[c]);
  }

  // fault contacts
  for (auto& contact : contacts)
	contact.states_n = contact.states;

  Xn1 = Xn;
  Xn = X;
  Xn_ref = Xref;
  std::copy(fluxes.begin(), fluxes.end(), fluxes_n.begin());
  std::copy(fluxes_biot.begin(), fluxes_biot.end(), fluxes_biot_n.begin());
  std::copy(fluxes_ref.begin(), fluxes_ref.end(), fluxes_ref_n.begin());
  std::copy(fluxes_biot_ref.begin(), fluxes_biot_ref.end(), fluxes_biot_ref_n.begin());
  //std::copy(fluxes.begin(), fluxes.end(), fluxes_iter.begin());
  op_vals_arr_n = op_vals_arr;

  if (TIME_DEPENDENT_DISCRETIZATION)
  {
	if (FIND_EQUILIBRIUM)
	{
	  mesh->tran_ref = mesh->tran;
	  mesh->rhs_ref = mesh->rhs;
	  mesh->tran_biot_ref = mesh->tran_biot;
	  mesh->rhs_biot_ref = mesh->rhs_biot;
	}

	std::copy(mesh->tran_biot.begin(), mesh->tran_biot.end(), mesh->tran_biot_n.begin());
	std::copy(mesh->rhs_biot.begin(), mesh->rhs_biot.end(), mesh->rhs_biot_n.begin());
  }

  for (auto& contact : contacts)
  {
	assert(contact.rsf.theta.size() == contact.rsf.theta_n.size());
	std::copy(contact.rsf.theta.begin(), contact.rsf.theta.end(), contact.rsf.theta_n.begin());
  }

  dt1 = deltat;
  t += deltat;

  return converged;
}

void engine_pm_cpu::update_uu_jacobian()
{
#ifndef OPENDARTS_LINEAR_SOLVERS
	// The uu-block refresh lives on the proprietary FS-CPR preconditioner; in the
	// open-source build the FS-CPR solver is not available and this is a no-op.
	static_cast<linsolv_bos_fs_cpr<N_VARS>*>(static_cast<linsolv_bos_gmres<N_VARS>*>(linear_solver)->prec)->do_update_uu();
#endif // OPENDARTS_LINEAR_SOLVERS
}

void engine_pm_cpu::scale_rows()
{
  const index_t n_blocks = mesh->n_blocks;
  value_t* Jac = Jacobian->get_values();
  const index_t* rows = Jacobian->get_rows_ptr();
  index_t csr_idx_start, csr_idx_end;
  value_t tmp;

  // maximum values
  std::fill_n(max_row_values.data(), n_blocks * N_VARS, 0.0);
  for (index_t i = 0; i < n_blocks; i++)
  {
	csr_idx_start = rows[i];
	csr_idx_end = rows[i + 1];
	for (index_t j = csr_idx_start; j < csr_idx_end; j++)
	{
	  for (uint8_t c = 0; c < N_VARS; c++)
	  {
		for (uint8_t v = 0; v < N_VARS; v++)
		{
		  tmp = fabs(Jac[j * N_VARS_SQ + c * N_VARS + v]);
		  if (max_row_values[i * N_VARS + c] < tmp)
			max_row_values[i * N_VARS + c] = tmp;
		}
	  }
	}
  }

  // scaling
  for (index_t i = 0; i < n_blocks; i++)
  {
	csr_idx_start = rows[i];
	csr_idx_end = rows[i + 1];
	for (index_t j = csr_idx_start; j < csr_idx_end; j++)
	{
	  for (uint8_t c = 0; c < N_VARS; c++)
	  {
		for (uint8_t v = 0; v < N_VARS; v++)
		{
		  Jac[j * N_VARS_SQ + c * N_VARS + v] /= max_row_values[i * N_VARS + c];
		}
	  }
	}
	for (uint8_t c = 0; c < N_VARS; c++)
	{
	  RHS[i * N_VARS + c] /= max_row_values[i * N_VARS + c];
	}
  }
}

void engine_pm_cpu::make_dimensionless()
{
  const index_t n_blocks = mesh->n_blocks;
  const index_t n_res_blocks = mesh->n_res_blocks;
  value_t* Jac = Jacobian->get_values();
  const index_t* rows = Jacobian->get_rows_ptr();
  const value_t* V = mesh->volume.data();
  index_t csr_idx_start, csr_idx_end;

  const value_t mom_dim = p_dim / x_dim;
  value_t mass_dim = m_dim;

  value_t max_jacobian = 0.0, max_residual = 0.0;
  // value_t min_ratio = std::numeric_limits<value_t>::infinity();
  value_t row_max_jacobian[N_VARS];

  // matrix + fractures
  for (index_t i = 0; i < n_res_blocks; i++)
  {
	// std::fill_n(row_max_jacobian, N_VARS, 0.0);

	csr_idx_start = rows[i];
	csr_idx_end = rows[i + 1];
	for (index_t j = csr_idx_start; j < csr_idx_end; j++)
	{
	  // jacobian (momentum)
	  for (uint8_t c = U_VAR; c < U_VAR + ND_; c++)
	  {
		for (uint8_t v = U_VAR; v < U_VAR + ND_; v++)
		{
		  Jac[j * N_VARS_SQ + c * N_VARS + v] /= (mom_dim / x_dim);
		  row_max_jacobian[c] = std::max(row_max_jacobian[c], fabs(Jac[j * N_VARS_SQ + c * N_VARS + v]));
		}
		Jac[j * N_VARS_SQ + c * N_VARS + P_VAR] /= (mom_dim / p_dim);
		row_max_jacobian[c] = std::max(row_max_jacobian[c], fabs(Jac[j * N_VARS_SQ + c * N_VARS + P_VAR]));
	  }
	  // jacobian (fluid mass)
	  for (uint8_t v = U_VAR; v < U_VAR + ND_; v++)
	  {
		Jac[j * N_VARS_SQ + P_VAR * N_VARS + v] /= (mass_dim / x_dim);
		row_max_jacobian[P_VAR] = std::max(row_max_jacobian[P_VAR], fabs(Jac[j * N_VARS_SQ + P_VAR * N_VARS + v]));
	  }
	  Jac[j * N_VARS_SQ + P_VAR * N_VARS + P_VAR] /= (mass_dim / p_dim);
	  row_max_jacobian[P_VAR] = std::max(row_max_jacobian[P_VAR], fabs(Jac[j * N_VARS_SQ + P_VAR * N_VARS + P_VAR]));
	}
	// residual
	for (uint8_t c = U_VAR; c < U_VAR + ND_; c++)
	{
	  RHS[i * N_VARS + c] /= (mom_dim);
	  max_jacobian = std::max(max_jacobian, row_max_jacobian[c]);
	  max_residual = std::max(max_residual, fabs(RHS[i * N_VARS + c]));
	  //if (fabs(RHS[i * N_VARS + c]) > EQUALITY_TOLERANCE)
		//min_ratio = std::min(min_ratio, fabs(RHS[i * N_VARS + c] / row_max_jacobian[c]));

	}
	RHS[i * N_VARS + P_VAR] /= (mass_dim);
	max_jacobian = std::max(max_jacobian, row_max_jacobian[P_VAR]);
	max_residual = std::max(max_residual, fabs(RHS[i * N_VARS + P_VAR]));
	//if (fabs(RHS[i * N_VARS + P_VAR]) > EQUALITY_TOLERANCE)
	//  min_ratio = std::min(min_ratio, fabs(RHS[i * N_VARS + P_VAR] / row_max_jacobian[P_VAR]));
  }

  // wells: TODO: add the scaling of well equations
  /*for (ms_well* w : wells)
  {
	if (geomechanics_mode[w->well_body_idx])
	  mass_dim = mass_dim_geom;
	else
	  mass_dim = mass_dim_base;

	// well body
	csr_idx_start = rows[w->well_body_idx];
	csr_idx_end = rows[w->well_body_idx + 1];

	for (index_t j = csr_idx_start; j < csr_idx_end; j++)
	{
	  // jacobian (fluid mass)
	  for (uint8_t v = U_VAR; v < U_VAR + ND_; v++)
	  {
		Jac[j * N_VARS_SQ + P_VAR * N_VARS + v] /= (mass_dim / x_dim);
	  }
	  Jac[j * N_VARS_SQ + P_VAR * N_VARS + P_VAR] /= (mass_dim / p_dim);
	}
	// residual
	RHS[w->well_body_idx * N_VARS + P_VAR] /= (mass_dim);
  }*/

  printf("max(residual)/max(jacobian) = %e\n", max_residual / max_jacobian);
  //printf("row-wise residual/max(jacobian) = %e\n", min_ratio);
  fflush(stdout);
}


void engine_pm_cpu::dimensionalize_unknowns()
{
  const index_t n_blocks = mesh->n_blocks;
  const index_t n_res_blocks = mesh->n_res_blocks;

  // matrix + fractures
  for (index_t i = 0; i < n_res_blocks; i++)
  {
	for (uint8_t c = 0; c < ND_; c++)
	{
	  dX[i * N_VARS + c] *= x_dim;
	}
	dX[i * N_VARS + P_VAR] *= p_dim;
  }

  // TODO: add well equations
}


int engine_pm_cpu::adjoint_gradient_assembly(value_t dt, std::vector<value_t>& X, csr_matrix_base* jacobian, std::vector<value_t>& RHS)
{
	return 0;
};
