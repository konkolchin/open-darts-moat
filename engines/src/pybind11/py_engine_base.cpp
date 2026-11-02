#ifdef PYBIND11_ENABLED
#include <pybind11/pybind11.h>
#include "py_globals.h"
#include <pybind11/stl.h>

namespace py = pybind11;
#include "engine_base.h"

#include "conn_mesh.h"

// Copy of an index array. The shape constructor takes the strides from sizeof(index_t); the count constructor takes
// them from the dtype, whose itemsize this pybind11 reads as 0 under numpy 2.
static py::array_t<index_t> index_copy(const std::vector<index_t>& v)
{
	return py::array_t<index_t>(std::vector<py::ssize_t>{ (py::ssize_t)v.size() }, v.data());
}

// [K, 3] interface m and the blocks of its segments m and m + 1 of every DFM interface
static py::array_t<index_t> dfm_if_array(const engine_base& e)
{
	py::array_t<index_t> out({ (py::ssize_t)e.dfm_if.size(), (py::ssize_t)3 });
	auto r = out.mutable_unchecked<2>();
	for (py::ssize_t k = 0; k < r.shape(0); k++)
		r(k, 0) = e.dfm_if[k].m, r(k, 1) = e.dfm_if[k].a, r(k, 2) = e.dfm_if[k].b;
	return out;
}

void pybind_engine_base (py::module &m)
{
	auto cls = py::class_<engine_base>(m, "engine_base", "Base simulator engine class");

	cls.def("report", &engine_base::report)  \
	   .def("print_stat", &engine_base::print_stat)  \
	   .def("test_assembly", &engine_base::test_assembly)  \
	   .def("test_spmv", &engine_base::test_spmv)  \
	   .def("assemble_linear_system", &engine_base::assemble_linear_system, py::call_guard<py::gil_scoped_release>())  \
	   .def("prepare_assembly", &engine_base::prepare_assembly, py::arg("deltat"), py::call_guard<py::gil_scoped_release>(), \
			"Check well constraints, update injector wellheads and evaluate all operators; returns -1 if an interpolation failed")  \
	   .def("finish_assembly", &engine_base::finish_assembly, py::arg("deltat"), py::call_guard<py::gil_scoped_release>(), \
			"Assemble the Jacobian and residual from the operators of the last prepare_assembly call")  \
	   .def("calc_newton_residual", &engine_base::calc_newton_residual, py::call_guard<py::gil_scoped_release>())  \
	   .def("calc_well_residual", &engine_base::calc_well_residual, py::call_guard<py::gil_scoped_release>())  \
	   .def("calc_coupled_well_reservoir_residual", &engine_base::calc_coupled_well_reservoir_residual, py::arg("method"), py::call_guard<py::gil_scoped_release>())  \
	   .def("apply_newton_update", &engine_base::apply_newton_update, py::call_guard<py::gil_scoped_release>())  \
	   .def("correct_composition", &engine_base::correct_composition, py::call_guard<py::gil_scoped_release>())  \
	   .def("correct_chop_global", &engine_base::correct_chop_global, py::call_guard<py::gil_scoped_release>())  \
	   .def("correct_chop_local", &engine_base::correct_chop_local, py::call_guard<py::gil_scoped_release>())  \
	   .def("correct_obl_axes", py::overload_cast<>(&engine_base::correct_obl_axes), py::call_guard<py::gil_scoped_release>())  \
	   .def("correct_obl_axes", py::overload_cast<const std::vector<value_t> &, const std::vector<value_t> &>(&engine_base::correct_obl_axes), \
			py::arg("axis_min"), py::arg("axis_max"), py::call_guard<py::gil_scoped_release>(), \
			"Install persistent per-variable OBL axis bounds (size n_vars each) and clamp the current solution; " \
			"subsequent Newton updates keep clamping against them (CPU and GPU)")  \
	   .def("correct_thermal", &engine_base::correct_thermal, py::call_guard<py::gil_scoped_release>())  \
	   .def("apply_update", &engine_base::apply_update, py::call_guard<py::gil_scoped_release>())  \
	   .def("post_newtonloop", &engine_base::post_newtonloop, py::call_guard<py::gil_scoped_release>())  \
	   .def("print_timestep", &engine_base::print_timestep, py::call_guard<py::gil_scoped_release>())  \
	   .def("get_last_linear_iters", &engine_base::get_last_linear_iters)  \
	   .def("get_last_linear_residual", &engine_base::get_last_linear_residual)  \
	   .def("solve_linear_equation", &engine_base::solve_linear_equation, py::call_guard<py::gil_scoped_release>())  \
	   .def("set_linear_solver", &engine_base::set_linear_solver, "Set external linear solver (from Python)", py::arg("solver"), py::arg("name") = "")  \
	   .def("set_adjoint_linear_solver", &engine_base::set_adjoint_linear_solver, "Set external adjoint linear solver (from Python)", py::arg("solver"), py::arg("use_jacobian_transpose") = false)  \
	   .def("set_adjoint_solver_cpra_gpu", &engine_base::set_adjoint_solver_cpra_gpu, "Attach the native GPU CPRA adjoint stack (GPU engines with AMGX; returns -1 when unsupported)", py::arg("restart") = 150)  \
	   .def_readwrite("X", &engine_base::X) \
	   .def_readwrite("dX", &engine_base::dX) \
	   .def_readwrite("Xn", &engine_base::Xn) \
	   .def_readwrite("RHS", &engine_base::RHS) \
	   .def_readwrite("t", &engine_base::t) \
	   .def_readonly("n_accepted_steps", &engine_base::n_accepted_steps, "Number of timesteps the engine has accepted (post_newtonloop)") \
	   .def_property_readonly("dfm_if", &dfm_if_array, "Copy of the [K, 3] interface m, upper and lower block of the DFM interfaces, in the order of wells") \
	   .def_property_readonly("dfm_well_if_start", [](const engine_base& e) { return index_copy(e.dfm_well_if_start); }, \
			"Copy of the start of each DFM well in dfm_if") \
	   .def_property_readonly("dfm_slot", [](const engine_base& e) { return index_copy(e.dfm_slot); }, \
			"Copy of the interface in dfm_if of each connection from dfm_slot_base on, -2 for a coupling-only connection " \
			"of a dense DFM well, or -1") \
	   .def_readonly("dfm_slot_base", &engine_base::dfm_slot_base, "Connection index of the first well row") \
	   .def("set_dfm_source_blocks", &engine_base::set_dfm_source_blocks, py::arg("blocks"), \
			"Fix the blocks (index_vector) with per-attempt sources until the next init, at zero rates") \
	   .def_property_readonly("dfm_src", [](py::object self) { \
				engine_base& e = self.cast<engine_base&>(); \
				return py::array_t<value_t>({ (py::ssize_t)e.dfm_src_blocks.size(), (py::ssize_t)e.n_vars }, e.dfm_src.data(), self); \
			}, "(n_src, n_vars) writable view of the source rates, with the sign of set_rhs_flux; finish_assembly adds them times dt to the residual") \
	   .def("clear_dfm_iprs", &engine_base::clear_dfm_iprs, "Forget the registered linear IPR connections") \
	   .def("register_dfm_ipr", &engine_base::register_dfm_ipr, py::arg("well_block"), py::arg("res_block"), py::arg("pi"), \
			py::arg("basis"), py::arg("offset"), py::arg("intercept"), py::arg("Mw"), \
			"Register a linear IPR connection before init, which resolves its Jacobian positions; basis: 0 kmol/day, " \
			"1 kg/day, 2 m3/day at upstream conditions; Mw: value_vector of the molar weights of the components") \
	   .def("commit_dfm_iterate", &engine_base::commit_dfm_iterate, \
			"Commit the flow signs of the last DFM evaluation, the reference of the implicit momentum presets' safeguard") \
	   .def_readwrite("n_solid", &engine_base::n_solid) \
	   .def_readwrite("state_spec", &engine_base::state_spec) \
	   .def_readwrite("op_vals_arr", &engine_base::op_vals_arr) \
	   .def_readwrite("op_ders_arr", &engine_base::op_ders_arr) \
	   .def_readwrite("timer", &engine_base::timer) \
	   .def_readwrite("CFL_max", &engine_base::CFL_max) \
	   .def_readwrite("op_vals_arr_n", &engine_base::op_vals_arr_n) \
	   .def_readwrite("region_cell_idx", &engine_base::block_idxs) \
	   .def_readwrite("time_data", &engine_base::time_data) \
	   .def_readwrite("time_data_report", &engine_base::time_data_report) \
	   .def_readwrite("engine_name", &engine_base::engine_name) \
	   .def_readwrite("params", &engine_base::params) \
	   .def_readwrite("print_linear_system", &engine_base::print_linear_system) \
	   .def_readwrite("darcy_velocities", &engine_base::darcy_velocities) \
	   .def_readwrite("molar_weights", &engine_base::molar_weights) \
	   .def_readwrite("dispersivity", &engine_base::dispersivity) \
	   .def_readwrite("Xhistory", &engine_base::Xhistory) \
	   .def_readwrite("Xop", &engine_base::Xop) \
	   .def_readwrite("op_ders_arr_ext", &engine_base::op_ders_arr_ext) \
	   .def_readwrite("n_history_runtime", &engine_base::n_history_runtime) \
	   .def_readwrite("newton_update_coefficient", &engine_base::newton_update_coefficient) \
	   .def_readwrite("newton_chop_mode", &engine_base::newton_chop_mode) \
	   .def_readwrite("newton_chop_factor", &engine_base::newton_chop_factor) \
	   .def_readwrite("log_transform", &engine_base::log_transform) \
	   .def_readwrite("residual_norm_type", &engine_base::residual_norm_type) \
	   .def_readwrite("e_dim", &engine_base::e_dim) \
	   .def_readwrite("p_dim", &engine_base::p_dim) \
	   .def_readwrite("m_dim", &engine_base::m_dim) \
	   .def_readwrite("scale_rows", &engine_base::scale_rows) \
	   .def_readwrite("scale_dimless", &engine_base::scale_dimless) \
	   .def_readwrite("is_fickian_energy_transport_on", &engine_base::is_fickian_energy_transport_on) \
	   .def_readwrite("darcy_fluxes", &engine_base::darcy_fluxes) \
	   .def_readwrite("diffusion_fluxes", &engine_base::diffusion_fluxes) \
	   .def_readwrite("dispersion_fluxes", &engine_base::dispersion_fluxes) \
	   .def_readwrite("heat_darcy_advection_fluxes", &engine_base::heat_darcy_advection_fluxes) \
	   .def_readwrite("heat_diffusion_advection_fluxes", &engine_base::heat_diffusion_advection_fluxes) \
	   .def_readwrite("heat_dispersion_advection_fluxes", &engine_base::heat_dispersion_advection_fluxes) \
	   .def_readwrite("fourier_fluxes", &engine_base::fourier_fluxes) \
	   .def_readwrite("jac_vals", &engine_base::jac_vals) \
	   .def_readwrite("jac_rows", &engine_base::jac_rows) \
	   .def_readwrite("jac_cols", &engine_base::jac_cols) \
	   .def_readwrite("jac_diags", &engine_base::jac_diags) \
	   .def("enable_flux_output", &engine_base::enable_flux_output) \
   	   .def("add_value_to_Q", &engine_base::add_value_to_Q)  \
	   .def("clear_Q", &engine_base::clear_Q)  \
	   .def("calc_adjoint_gradient_dirac_all", &engine_base::calc_adjoint_gradient_dirac_all, py::call_guard<py::gil_scoped_release>())  \

	   .def("clear_Q_p", &engine_base::clear_Q_p)  \
	   .def("add_value_to_Q_p", &engine_base::add_value_to_Q_p)  \
	   .def("push_back_to_Q_all", &engine_base::push_back_to_Q_all)  \
	   .def("clear_cov_prod_p", &engine_base::clear_cov_prod_p)  \
	   .def("add_value_to_cov_prod_p", &engine_base::add_value_to_cov_prod_p)  \
	   .def("push_back_to_cov_prod_all", &engine_base::push_back_to_cov_prod_all)  \
	   .def("clear_prod_wei_p", &engine_base::clear_prod_wei_p)  \
	   .def("add_value_to_prod_wei_p", &engine_base::add_value_to_prod_wei_p)  \
	   .def("push_back_to_prod_wei_all", &engine_base::push_back_to_prod_wei_all)  \

	   .def("clear_Q_inj_p", &engine_base::clear_Q_inj_p)  \
	   .def("add_value_to_Q_inj_p", &engine_base::add_value_to_Q_inj_p)  \
	   .def("push_back_to_Q_inj_all", &engine_base::push_back_to_Q_inj_all)  \
	   .def("clear_cov_inj_p", &engine_base::clear_cov_inj_p)  \
	   .def("add_value_to_cov_inj_p", &engine_base::add_value_to_cov_inj_p)  \
	   .def("push_back_to_cov_inj_all", &engine_base::push_back_to_cov_inj_all)  \
	   .def("clear_inj_wei_p", &engine_base::clear_inj_wei_p)  \
	   .def("add_value_to_inj_wei_p", &engine_base::add_value_to_inj_wei_p)  \
	   .def("push_back_to_inj_wei_all", &engine_base::push_back_to_inj_wei_all)  \

	   .def("push_back_to_BHP_all", &engine_base::push_back_to_BHP_all)  \
	   .def("push_back_to_cov_BHP_all", &engine_base::push_back_to_cov_BHP_all)  \
	   .def("push_back_to_BHP_wei_all", &engine_base::push_back_to_BHP_wei_all)  \

	   .def("push_back_to_well_tempr_all", &engine_base::push_back_to_well_tempr_all)  \
	   .def("push_back_to_cov_well_tempr_all", &engine_base::push_back_to_cov_well_tempr_all)  \
	   .def("push_back_to_well_tempr_wei_all", &engine_base::push_back_to_well_tempr_wei_all)  \

	   .def("push_back_to_temperature_all", &engine_base::push_back_to_temperature_all)  \
	   .def("push_back_to_cov_temperature_all", &engine_base::push_back_to_cov_temperature_all)  \
	   .def("push_back_to_temperature_wei_all", &engine_base::push_back_to_temperature_wei_all)  \

	   .def("push_back_to_customized_op_all", &engine_base::push_back_to_customized_op_all)  \
	   .def("push_back_to_cov_customized_op_all", &engine_base::push_back_to_cov_customized_op_all)  \
	   .def("push_back_to_customized_op_wei_all", &engine_base::push_back_to_customized_op_wei_all)  \
	   .def_readwrite("threshold", &engine_base::threshold) \
	   .def("push_back_to_binary_all", &engine_base::push_back_to_binary_all)  \

	   .def("clear_previous_adjoint_assembly", &engine_base::clear_previous_adjoint_assembly)  \
	   .def_readwrite("prod_well_name", &engine_base::prod_well_name) \
	   .def_readwrite("inj_well_name", &engine_base::inj_well_name) \
	   .def_readwrite("BHP_well_name", &engine_base::BHP_well_name) \
	   .def_readwrite("well_tempr_name", &engine_base::well_tempr_name) \
	   .def_readwrite("component_index", &engine_base::component_index) \
	   .def_readwrite("phase_index", &engine_base::phase_index) \
	   .def_readwrite("prod_phase_name", &engine_base::prod_phase_name) \
	   .def_readwrite("prev_usual_dt", &engine_base::prev_usual_dt)\
	   .def_readwrite("inj_phase_name", &engine_base::inj_phase_name) \
	   .def_readwrite("unit", &engine_base::unit) \
	   .def_readwrite("Temp_dj_dx", &engine_base::Temp_dj_dx) \
	   .def_readwrite("Temp_dj_du", &engine_base::Temp_dj_du) \
	   .def_readwrite("col_dT_du", &engine_base::col_dT_du) \
	   .def_readwrite("n_control_vars", &engine_base::n_control_vars) \
	   .def_readwrite("derivatives", &engine_base::derivatives) \
	   .def_readwrite("scale_function_value", &engine_base::scale_function_value) \
	   .def_readwrite("X_t", &engine_base::X_t) \
	   .def_readwrite("dt", &engine_base::dt) \
	   .def_readwrite("dt_t", &engine_base::dt_t) \
   	   .def_readwrite("t_t", &engine_base::t_t) \
	   .def_readwrite("dt_t_report", &engine_base::dt_t_report) \
	   .def_readwrite("t_t_report", &engine_base::t_t_report) \
	   .def_readwrite("dirac_vec", &engine_base::dirac_vec) \
	   .def_readwrite("Q", &engine_base::Q) \
	   .def_readwrite("customize_operator", &engine_base::customize_operator) \
	   .def_readwrite("customize_op_num", &engine_base::customize_op_num) \
	   .def_readwrite("idx_customized_operator", &engine_base::idx_customized_operator) \
	   .def_readwrite("op_vals_arr_customized", &engine_base::op_vals_arr_customized) \
	   .def_readwrite("time_data_report_customized", &engine_base::time_data_report_customized) \
	   .def_readwrite("time_data_customized", &engine_base::time_data_customized) \
	   .def_readwrite("cov_mat_inv", &engine_base::cov_mat_inv) \
	   .def_readwrite("phase_relative_density", &engine_base::phase_relative_density) \
	   .def_readwrite("opt_history_matching", &engine_base::opt_history_matching) \
	   .def_readwrite("adjoint_assembly_on_gpu", &engine_base::adjoint_assembly_on_gpu) \
	   .def_readwrite("optimize_component_rate", &engine_base::optimize_component_rate) \
	   .def_readwrite("objfun_prod_phase_rate", &engine_base::objfun_prod_phase_rate) \
	   .def_readwrite("objfun_inj_phase_rate", &engine_base::objfun_inj_phase_rate) \
	   .def_readwrite("objfun_BHP", &engine_base::objfun_BHP) \
	   .def_readwrite("objfun_well_tempr", &engine_base::objfun_well_tempr) \
	   .def_readwrite("objfun_temperature", &engine_base::objfun_temperature) \
	   .def_readwrite("objfun_customized_op", &engine_base::objfun_customized_op) \
	   .def_readwrite("objfun_saturation", &engine_base::objfun_saturation) \

	   .def_readwrite("is_mp", &engine_base::is_mp) \
	   .def_readwrite("flux_multiplier", &engine_base::flux_multiplier) \

	   .def_readwrite("observation_rate_type", &engine_base::observation_rate_type) \
	   .def("get_n_vars", &engine_base::get_n_vars) \
	   .def("get_n_ops", &engine_base::get_n_ops) \
	   .def("get_n_state", &engine_base::get_n_state) \
	   .def("get_n_history", &engine_base::get_n_history);

	   py::enum_<engine_base::StateSpecification>(cls, "StateSpecification")
		   .value("P", engine_base::StateSpecification::P)
		   .value("PT", engine_base::StateSpecification::PT)
		   .value("PH", engine_base::StateSpecification::PH)
		   .value("PS", engine_base::StateSpecification::PS);
}

#endif //PYBIND11_ENABLED
