#ifndef CONTACT_H_
#define CONTACT_H_

#include <vector>
#include "mech/pm_discretizer.hpp"
#include "conn_mesh.h"

#ifdef OPENDARTS_LINEAR_SOLVERS
#include "linsolv_iface.hpp"
#else
#include "linsolv_iface.h"
#endif // OPENDARTS_LINEAR_SOLVERS

#ifdef OPENDARTS_LINEAR_SOLVERS
using namespace opendarts::linear_solvers;
#endif // OPENDARTS_LINEAR_SOLVERS

namespace pm
{
	enum ContactState { TRUE_STUCK, PEN_STUCK, SLIP, FREE };
	enum FrictionModel { FRICTIONLESS, STATIC, SLIP_DEPENDENT, RSF, RSF_STAB, CNS };
	enum StateLaw { AGEING_LAW, SLIP_LAW, MIXED };
	enum ContactSolver { FLUX_FROM_PREVIOUS_ITERATION, RETURN_MAPPING, LOCAL_ITERATIONS };
	enum CriticalStress { TERZAGHI, BIOT };
	enum NormalCondition { PENALIZED, ZERO_GAP_CHANGE };
	// which discretizer produced the transmissibilities this contact object works with
	enum ContactDiscrScheme { PM_DISCR, MECH_DISCR };

	struct RSF_props
	{
		value_t a, b, vel0, Dc;
		std::vector<value_t> theta, theta_n;
		std::vector<value_t> mu_rate, mu_state;
		value_t min_vel;
		StateLaw law;
	};
	struct SlipDependentFriction_props
	{
		value_t mu_d, Dc;
	};

	/*
	* Class that defines the contact condition for mechanics
	* Serves the set of contact segments that belong to single fault
	*/
	class contact
	{
	protected:
		static const uint8_t ND = 3;
		static const uint8_t MAX_LOCAL_ITER_NUM = 10;
		value_t dgt_norm, dgt_iter_norm, Ft_trial_norm;
		Matrix Fcoef, Fpres_coef, Fther_coef, Frhs, flux, flux_n, dg, dg_iter, I3, F_trial;
		std::vector<index_t> st, ind;
		std::map<uint8_t, Matrix> pre_F, pre_Fpres, pre_Fn, pre_Fn_pres, pre_Fther, pre_Fn_ther;

		index_t file_id;

		pm_discretizer* discr;
		conn_mesh* mesh;

		// which discretizer scheme this contact serves (set by init_fault / init_fault_mech)
		ContactDiscrScheme scheme;
		// per-segment fault unit normal (cached at init; discretizer-independent)
		std::vector<Matrix> seg_normals;
		// reference fault normal (segment 0) that fixes the sign convention along the fault
		Matrix ref_normal;
		// mech-scheme transmissibility arrays (conn_mesh two-way arrays)
		value_t *hooke_tran_p, *biot_tran_p;
		uint8_t N_HOOKE, N_BIOT; // mech block sizes: N_HOOKE = ND*NT, N_BIOT = ND

		// self-contained element search (replaces pm_discretizer::findInVector)
		inline std::pair<bool, size_t> findInVector(const std::vector<index_t>& vec, const index_t& element) const
		{
			for (size_t k = 0; k < vec.size(); ++k)
				if (vec[k] == element) return { true, k };
			return { false, static_cast<size_t>(-1) };
		}
		// sign that makes the gap convention uniform along the fault (replaces discr->get_fault_sign)
		inline value_t get_fault_sign_self(const Matrix& n) const
		{
			return (n.transpose() * ref_normal).values[0] > 0.0 ? 1.0 : -1.0;
		}

		// data necessary for merging tractions
		index_t n_blocks, n_matrix, n_res_blocks;
		uint8_t permut[ND];
		index_t *block_m, *block_p, *stencil, *offset;
		value_t *tran, *tran_biot, *rhs, *rhs_biot;
		// jacobian arrays
		value_t *Jac;
		index_t *diag_ind, *rows, *cols, diag_idx;

		void merge_tractions_biot(const index_t i,
			const std::vector<value_t>& fluxes, const std::vector<value_t>& fluxes_biot, const std::vector<value_t>& X,
			const std::vector<value_t>& fluxes_n, const std::vector<value_t>& fluxes_biot_n, const std::vector<value_t>& Xn,
			const std::vector<value_t>& fluxes_ref, const std::vector<value_t>& fluxes_biot_ref, const std::vector<value_t>& Xref,
			const std::vector<value_t>& fluxes_ref_n, const std::vector<value_t>& fluxes_biot_ref_n, const std::vector<value_t>& Xn_ref);
		void merge_tractions_terzaghi(const index_t i,
			const std::vector<value_t>& fluxes, const std::vector<value_t>& fluxes_biot, const std::vector<value_t>& X,
			const std::vector<value_t>& fluxes_n, const std::vector<value_t>& fluxes_biot_n, const std::vector<value_t>& Xn,
			const std::vector<value_t>& fluxes_ref, const std::vector<value_t>& fluxes_biot_ref, const std::vector<value_t>& Xref,
			const std::vector<value_t>& fluxes_ref_n, const std::vector<value_t>& fluxes_biot_ref_n, const std::vector<value_t>& Xn_ref);
		// mech_discretizer traction merge: reconstruct the fault traction from the conn_mesh
		// hooke_tran/biot_tran arrays and the engine hooke_forces/biot_forces (indexed ND*conn_id+d).
		// hooke_forces are passed via the 'fluxes' args, biot_forces via 'fluxes_biot'.
		void merge_tractions_mech(const index_t i,
			const std::vector<value_t>& hooke_forces, const std::vector<value_t>& biot_forces, const std::vector<value_t>& X,
			const std::vector<value_t>& hooke_forces_n, const std::vector<value_t>& biot_forces_n, const std::vector<value_t>& Xn);
		// mech_discretizer local frame -> pm_discretizer convention for the return mapping: negates the
		// normal traction row (F, Fpres, Fther, flux, flux_n, Frhs) and the tangential gap (g, dg, dg_iter
		// and the gap-cell columns of F); see add_to_jacobian_return_mapping
		void flip_to_pm_convention(Matrix& F, Matrix& Fpres, Matrix& Fther, Matrix& g, const size_t id);
		int add_to_jacobian_slip(index_t id, value_t dt, std::vector<value_t>& RHS);
		int add_to_jacobian_stuck(index_t id, value_t dt, std::vector<value_t>& RHS);

		// for local iterations
		value_t calc_gap_L2_residual(const std::vector<value_t>& RHS) const;
		int init_local_jacobian_structure();
		//value_t update_fluxes();
		std::vector<value_t> dg_local, rhs_local;
		linsolv_iface* local_solver;
		csr_matrix_base *local_jacobian;
		timer_node* timer;
		index_t output_counter;

		std::vector<value_t> getFrictionCoef(const index_t i, const value_t dt, Matrix slip_vel, const Matrix& slip);
		std::vector<value_t> getStabilizedFrictionCoef(const index_t i, const value_t dt, Matrix slip_vel, const Matrix& slip);
	public:
		// N_VARS_SQ / NT_SQ widened to uint16_t: at NC=30 thermal + ND=3, N_VARS=34
		// so N_VARS² = 1156 truncates mod 256 if stored in uint8_t.
		uint8_t N_VARS, U_VAR, P_VAR;
		uint16_t N_VARS_SQ;
		uint8_t NT, U_VAR_T, P_VAR_T;
		uint16_t NT_SQ;
		// thermal coupling (mech scheme, THERMOPOROELASTIC): T_VAR = engine-order temperature unknown,
		// T_VAR_T = temperature column in the U-first trans blocks (= P_VAR_T + 1). has_thermal gates the
		// fault thermal-traction Jacobian so the poroelastic path (no T column) is untouched.
		uint8_t T_VAR = 0, T_VAR_T = 0;
		bool has_thermal = false;
		// 2.5D geometries (lab sawcut): constrain the strike-parallel gap component to zero by replacing
		// the strike-tangential slip equation with a stick penalty. Removes the degenerate tangential
		// direction of the 3D Coulomb return mapping: when the trial shear is ~0 (proportional load paths
		// crossing sigma1==sigma3) the slip direction is otherwise picked from noise and the strike gap
		// runs away, hijacking the friction direction (in-plane slip becomes frictionless).
		bool zero_strike_gap = false;
		std::vector<index_t> cell_ids;
		std::vector<ContactState> states, states_n;
		// tangential gap increment of the previous Newton iteration of the timestep (local frame,
		// two components per cell) and the cells whose increment reversed within the timestep
		// (see add_to_jacobian_return_mapping); both are cleared by reset_direction_memory()
		std::vector<value_t> dgt_prev;
		std::vector<char> dir_reversed;
		void reset_direction_memory() { dgt_prev.assign(2 * cell_ids.size(), 0.0); dir_reversed.assign(cell_ids.size(), 0); }
		std::vector<Matrix> S, Sinv, S_fault;

		//// friction properties
		// friction model
		FrictionModel friction_model;
		// static friction coefficients for every fault segment
		std::vector<value_t> mu0;
		// total friction coefficients for every fault segment
		std::vector<value_t> mu;
		// sliding potentials for every fault segment
		std::vector<value_t> phi;
		// tangential & normal penalty parameters for every fault segment
		std::vector<value_t> eps_t, eps_n;
		// radiation damping coefficient
		std::vector<value_t> eta;
		// flattened vector of stresses over the fault
		std::vector<value_t> fault_stress;
		// RSF props
		RSF_props rsf;
		SlipDependentFriction_props sd_props;
		// effective stresses used for friction criterion and beyond
		CriticalStress friction_criterion;
		// the type of normal condition used
		NormalCondition normal_condition;
		// fault tag to identify one particular fault in multi-fault system
		index_t fault_tag;

		// per-segment rock moduli for the penalties (mech scheme, python-provided)
		std::vector<value_t> mu_rock, young_rock;

		// penalty parameter ~ f_scale
		value_t f_scale;
		// maximum gap change allowed per iteration
		value_t max_allowed_gap_change;
		// number of segments that with different gap direction
		index_t num_of_change_sign;
		// multiplier to switch to fully-explicit scheme
		value_t implicit_scheme_multiplier;
		// diagonal values of jacobian in the case of fully-explicit scheme
		std::vector<Matrix33> jacobian_explicit_scheme;

		contact();
		~contact();
		int init_friction(pm_discretizer* _discr, conn_mesh* _mesh);
		int init_fault();
		// mech_discretizer variant: no pm_discretizer needed, uses conn_mesh fault data + python moduli
		int init_fault_mech(conn_mesh* _mesh);
		int init_local_iterations();

		// returm-mapping algorithm for penalized contact constraints
		int add_to_jacobian_return_mapping(value_t dt, csr_matrix_base* jacobian, std::vector<value_t>& RHS, const std::vector<value_t>& X, const std::vector<value_t>& fluxes, const std::vector<value_t>& fluxes_biot,
																								const std::vector<value_t>& Xn, const std::vector<value_t>& fluxes_n, const std::vector<value_t>& fluxes_biot_n,
																									std::vector<value_t>& Xref, std::vector<value_t>& fluxes_ref, std::vector<value_t>& fluxes_biot_ref,
																										const std::vector<value_t>& Xn_ref, const std::vector<value_t>& fluxes_ref_n, const std::vector<value_t>& fluxes_biot_ref_n);
		// semi-explicit scheme
		int add_to_jacobian_linear(value_t dt, csr_matrix_base* jacobian, std::vector<value_t>& RHS, const std::vector<value_t>& X, const std::vector<value_t>& fluxes, const std::vector<value_t>& fluxes_biot,
																								const std::vector<value_t>& Xn, const std::vector<value_t>& fluxes_n, const std::vector<value_t>& fluxes_biot_n,
																									std::vector<value_t>& Xref, std::vector<value_t>& fluxes_ref, std::vector<value_t>& fluxes_biot_ref,
																										const std::vector<value_t>& Xn_ref, const std::vector<value_t>& fluxes_ref_n, const std::vector<value_t>& fluxes_biot_ref_n);
		// return-mapping with local iterations for gap vector
		int add_to_jacobian_local_iters(value_t dt, csr_matrix_base* jacobian, std::vector<value_t>& RHS, std::vector<value_t>& X, std::vector<value_t>& fluxes, std::vector<value_t>& fluxes_biot,
																											const std::vector<value_t>& Xn, const std::vector<value_t>& fluxes_n, const std::vector<value_t>& fluxes_biot_n,
																												std::vector<value_t>& Xref, std::vector<value_t>& fluxes_ref, std::vector<value_t>& fluxes_biot_ref,
																													const std::vector<value_t>& Xn_ref, const std::vector<value_t>& fluxes_ref_n, const std::vector<value_t>& fluxes_biot_ref_n);
		int solve_explicit_scheme(std::vector<value_t>& RHS, std::vector<value_t>& dX);


		void set_state(const ContactState& state);

		int apply_direction_chop(const std::vector<value_t>& X, const std::vector<value_t>& Xn, std::vector<value_t>& dX);
	};
};

#endif /* CONTACT_H_ */
