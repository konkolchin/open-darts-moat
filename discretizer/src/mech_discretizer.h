#ifndef MECH_DISCRETIZER_H_
#define MECH_DISCRETIZER_H_

#include "discretizer.h"

/**
 * @def SUM_N(N)
 * @brief Computes the sum of the first N natural numbers using the arithmetic series formula.
 *
 * @param N The last number in the series to sum up to.
 * @return The sum of the arithmetic series from 1 to N.
 */
#define SUM_N(N) ((N + 1) / 2 * N)

namespace dis
{
  /**
	* @brief Boundary condition structure for Thermo-Hydro-Mechanical (THM) coupled problems.
	*
	* This structure aggregates various types of boundary conditions relevant for THM analysis,
	* including flow, thermal, and mechanical (both normal and tangential).
	*/
  struct THMBoundaryCondition
	{
	BoundaryCondition flow;        ///< Flow boundary conditions.
	BoundaryCondition thermal;     ///< Thermal boundary conditions.
	BoundaryCondition mech_normal; ///< Mechanical normal boundary conditions.
	BoundaryCondition mech_tangen; ///< Mechanical tangential boundary conditions.
	};

  /**
	* @brief Represents a 6x6 stiffness matrix, typically used in mechanical simulations.
	*/
	class Stiffness : public Matrix
	{
	public:
	static const index_t N = 6; ///< Dimension of the stiffness matrix.
	typedef Matrix Base; ///< Base class alias.

	/**
	  * @brief Default constructor for Stiffness, initializes a 6x6 matrix.
	  */
	  Stiffness() : Base(6, 6) {};

	/**
	  * @brief Constructs a stiffness matrix from Lame coefficients.
	  *
	  * @param lambda First Lame coefficient.
	  * @param mu Second Lame coefficient.
	  */
	  Stiffness(value_t lambda, value_t mu) : Base(6, 6)
	  {
		(*this)(0, 0) = (*this)(1, 1) = (*this)(2, 2) = lambda + 2 * mu;
		(*this)(3, 3) = (*this)(4, 4) = (*this)(5, 5) = mu;
		(*this)(0, 1) = (*this)(0, 2) = (*this)(1, 2) = lambda;
		(*this)(1, 0) = (*this)(2, 0) = (*this)(2, 1) = lambda;
	  };

	/**
	  * @brief Constructs a stiffness matrix from a given array of values.
	  *
	  * @param _c Array of values to initialize the matrix.
	  */
	  Stiffness(std::valarray<value_t> _c) : Base(_c, 6, 6) {}
	};

  /**
	* @brief Enumeration of modes for the mechanical discretizer.
	*/
  enum MechDiscretizerMode {
	POROELASTIC,         ///< Represents the poroelastic discretization mode.
	THERMOPOROELASTIC    ///< Represents the thermoporoelastic discretization mode.
  };

  /**
	* @brief Maps discretizer modes to the number of unknowns in each mode.
	*
	* This map associates each MechDiscretizerMode with the count of unknowns
	* needed for that particular mode. ND represents the spatial dimensions.
	*/
  const std::unordered_map<MechDiscretizerMode, uint8_t> N_UNKNOWNS = {
	  { POROELASTIC, ND + 1 },         ///< ND + 1 unknowns for poroelastic mode.
	  { THERMOPOROELASTIC, ND + 2 }    ///< ND + 2 unknowns for thermoporoelastic mode.
  };

  /**
	* @brief Template alias for defining approximation types based on the discretizer mode.
	*
	* For THERMOPOROELASTIC mode, it resolves to LinearApproximation with Uvar, Pvar, and Tvar variables.
	* For POROELASTIC mode, it resolves to LinearApproximation with Uvar and Pvar variables.
	*
	* @tparam MODE The discretizer mode to determine the approximation type.
	*/
	template <MechDiscretizerMode MODE>
	using ApproximationType = typename std::conditional<MODE == THERMOPOROELASTIC,
	LinearApproximation<Uvar, Pvar, Tvar>, // Approximation for thermoporoelastic mode.
	LinearApproximation<Uvar, Pvar>>::type; // Approximation for poroelastic mode.

  /**
	* @brief Represents a structure for the approximation of fluxes in THM modeling.
	*
	* @tparam MODE The discretization mode.
	*/
	template <MechDiscretizerMode MODE>
	struct MechApproximation
	{
	/**
	  * @brief Default constructor for MechApproximation.
	  */
	  MechApproximation() {};

	/**
	  * @brief Constructs a MechApproximation with a specified stencil size.
	  *
	  * @param stencil_size The size of the stencil to be used in approximations.
	  */
	  MechApproximation(index_t stencil_size)
	  {
		hooke = ApproximationType<MODE>(ND, stencil_size);
		biot_traction = LinearApproximation<Pvar>(ND, stencil_size);
		vol_strain = ApproximationType<MODE>(1, stencil_size);
		flow = FlowHeatApproximation(stencil_size);
		thermal_traction = LinearApproximation<Tvar>(ND, stencil_size);
	  };

	ApproximationType<MODE> hooke; ///< Approximation for Hooke's law.
	LinearApproximation<Pvar> biot_traction; ///< Approximation for Biot's traction.
	ApproximationType<MODE> vol_strain; ///< Approximation for Biot's * volumetric strain.
	FlowHeatApproximation flow; ///< Approximation for combined fluid flow and heat condution fluxes.
	  LinearApproximation<Tvar> thermal_traction;

	bool is_same_stencil = true; ///< Flag indicating if the same stencil is used for all approximations.
	};

  /**
	* @brief A mechanical discretizer.
	*
	* @tparam MODE The discretization mode.
	*/
	template <MechDiscretizerMode MODE>
	class MechDiscretizer : public Discretizer
	{
	protected:

	static const uint8_t n_unknowns; ///< The number of variables per cell.

	/**
	  * @brief Cached matrices structure holding terms for co-normal decomposition
	  */
	  struct InnerMatrices
	  {
	  Matrix T1, T2;  ///< 3x3 matrices, conormal stiffness.
	  Matrix G1, G2;  ///< 3x9 matrices, transversal stiffness.
	  Matrix R1, R2;  ///< 3x1 vectors, free terms in traction balance.
	  Matrix y1, y2;  ///< 3x1 vectors, tangential components of vectors between cell and interface centers.
	  value_t r1, r2; ///< Distances from cell centers to the interface.
	  };

	std::vector<std::map<index_t, InnerMatrices>> inner; ///< Cached matrices for matrix-matrix connections.

	/**
	  * @brief Info about a matrix-fracture (fault) connection, cached at init().
	  */
	  struct FaultConnInfo
	  {
	  index_t frac_id;   ///< global id of the fracture cell
	  index_t m2;        ///< global id of the matrix cell on the opposite side of the fault
	  index_t conn_id2;  ///< local connection index (within m2's adjacency row) of m2's MAT_FRAC connection to frac_id
	  };
	  std::vector<std::map<index_t, FaultConnInfo>> fault_info; ///< Cached fault connection info per matrix cell, keyed by local connection index.

	std::unordered_map<index_t, Matrix> pre_grad_A_u; ///< Pre-allocated matrices for gradient reconstruction.
	std::unordered_map<index_t, Matrix> pre_grad_R_u; ///< Pre-allocated matrices for gradient reconstruction.
	std::unordered_map<index_t, Matrix> pre_grad_rhs_u; ///< Pre-allocated matrices for gradient reconstruction.
	std::map<index_t, std::map<index_t, Matrix>> pre_cur_rhs; ///< Pre-allocated matrices for gradient reconstruction.
	std::unordered_map<index_t, Matrix> pre_N, pre_R, pre_Nflux; ///< Pre-allocated matrices for reconstruction of cell-centered stresses / velocities.
	std::unordered_map<index_t, Matrix> pre_stress_approx, pre_vel_approx; ///< Pre-allocated matrices for reconstruction of cell-centered stresses / velocities.

	std::vector<MechApproximation<MODE>> mech_fluxes; ///< Vector of mechanical flux approximations.

	Matrix W; ///< W matrix.

	std::pair<bool, size_t> res1, res2; ///< Result containers for internal use.

	/**
	  * @brief Finds an element in a given vector and returns its position.
	  *
	  * @param vec The vector to search in.
	  * @param element The element to find.
	  * @return std::pair<bool, size_t> A pair where the first element is true if found,
	  *         false otherwise, and the second element is the position in the vector.
	  */
	  inline std::pair<bool, size_t> findInVector(const std::vector<index_t>& vec,
												  const index_t& element)
	  {
	  for (size_t i = 0; i < vec.size(); ++i)
		{
		if (vec[i] == element)
		{
		  return { true, i };
		}
	  }
	  return { false, static_cast<size_t>(-1) };
	  };

	/**
	  * @brief Calculates approximation of tractions for matrix-matrix connections.
	  *
	  * @param conn The mesh connection to consider.
	  * @param flux The flux to store approximation.
	  * @param cell_id The ID of the cell.
	  * @param conn_id The ID of the connection.
	  */
	  void calc_matrix_matrix_mech(const mesh::Connection& conn,
									MechApproximation<MODE>& flux,
									index_t cell_id,
									index_t conn_id);

	/**
	  * @brief Calculates approximation of tractions for matrix-boundary connections.
	  *
	  * @param conn The mesh connection to consider.
	  * @param flux The flux to store approximation.
	  * @param conn_id The ID of the connection.
	  */
	  void calc_matrix_boundary_mech(const mesh::Connection& conn,
									  MechApproximation<MODE>& flux,
									  index_t conn_id);

	/**
	  * @brief One-sided approximation of the traction at a fault face (contact mechanics).
	  *
	  * Mech analog of pm_discretizer::calc_contact_flux_new with piecewise-constant gap:
	  * traction from the side of cell_id expressed via its displacement gradient, cell values of
	  * both matrix neighbours, the gap (displacement of the fracture cell) and the fault pressure.
	  * Stencils of the outputs are sorted (ready for merge()).
	  *
	  * @param cell_id The matrix cell on this side of the fault.
	  * @param conn_id Local connection index (within cell_id's adjacency row) of its MAT_FRAC connection.
	  * @param hooke_approx Output: traction approximation (displacement + fault pressure columns).
	  * @param biot_approx Output: Biot term in traction (fracture-cell pressure column).
	  */
	  void calc_contact_traction_mech(index_t cell_id, index_t conn_id,
									  ApproximationType<MODE>& hooke_approx,
									  LinearApproximation<Pvar>& biot_approx);

	/**
	  * @brief One-sided approximation of the Biot u*n term (volumetric strain) at a fault face.
	  *
	  * Mech analog of the flow-Biot part of pm_discretizer::calc_contact_flux_new: the normal
	  * displacement of the fault wall entering the mass balance of the fracture and matrix cells,
	  * including the gap contribution. Stencil of the output is sorted.
	  *
	  * @param cell_id The matrix cell on this side of the fault.
	  * @param conn_id Local connection index (within cell_id's adjacency row) of its MAT_FRAC connection.
	  * @param vs_approx Output: volumetric strain approximation (1 row).
	  */
	  void calc_fault_vol_strain_mech(index_t cell_id, index_t conn_id,
									  ApproximationType<MODE>& vs_approx);

	/**
	  * @brief Two-point (TPFA) heat-conduction flux for a fault flow connection, written directly on
	  *        the supplied (superset) stencil. Mirrors Discretizer::calc_fault_fault (darcy) but uses
	  *        heat_conductions and no DARCY_CONSTANT. Constrains the fault-cell temperature so its
	  *        energy row is not singular. Result is per unit area (caller scales by sign*conn.area).
	  */
	  void calc_fault_fourier_twopoint(const mesh::Connection& conn,
									   const std::vector<index_t>& stencil,
									   LinearApproximation<Tvar>& fourier);

	/**
	  * @brief Expands an approximation to a wider (sorted, superset) stencil, zero-filling new entries.
	  */
	  template <VarName... Vs>
	  inline void expand_to_stencil(LinearApproximation<Vs...>& ap, const std::vector<index_t>& st_union)
	  {
		if (ap.stencil == st_union) return;
		LinearApproximation<Vs...> zero(static_cast<index_t>(ap.a.M), static_cast<index_t>(st_union.size()));
		zero.stencil = st_union;
		zero.a.values = 0.0;
		zero.rhs.values = 0.0;
		ap = merge(zero, ap, 1.0);
	  };

	/**
	  * @brief Writes mechanical transmissibilities in plain arrays
	  *
	  * @param flux The approximation of the fluxes to be written in plain arrays.
	  */
	  inline void write_trans_mech(const MechApproximation<MODE>& flux)
	  {
		assert(flux.is_same_stencil);
		value_t coef_darcy, coef_fick, coef_fourier;
		assert(flux.hooke.stencil == flux.flow.darcy.stencil);

		// stencil & transmissibilities
		for (index_t st_id = 0; st_id < flux.hooke.stencil.size(); st_id++)
		{
		  auto block_hooke = flux.hooke.a(flux.hooke.n_block * st_id, { (size_t)flux.hooke.a.M, (size_t)flux.hooke.n_block }, { (size_t)flux.hooke.a.N, 1 });
		  auto block_biot = flux.biot_traction.a(flux.biot_traction.n_block * st_id, { (size_t)flux.biot_traction.a.M, (size_t)flux.biot_traction.n_block }, { (size_t)flux.biot_traction.a.N, 1 });
		  auto block_vol_strain = flux.vol_strain.a(flux.vol_strain.n_block * st_id, { (size_t)flux.vol_strain.n_block }, { 1 });
		  coef_darcy = flux.flow.darcy.a.values[st_id];
		  coef_fick = flux.flow.fick.a.values[st_id];
		  std::valarray<value_t> block_thermal;
		  if constexpr (MODE == THERMOPOROELASTIC) {
			  block_thermal = flux.thermal_traction.a(flux.thermal_traction.n_block * st_id, { (size_t)flux.thermal_traction.a.M, (size_t)flux.thermal_traction.n_block }, { (size_t)flux.thermal_traction.a.N, 1 });
			  coef_fourier = flux.flow.fourier.a.values[st_id];
		  }
		  // eliminate numerical noise: TODO: formalize
		  // block_hooke[abs(block_hooke) < EQUALITY_TOLERANCE] = 0.0;
		  // block_biot[abs(block_biot) < EQUALITY_TOLERANCE] = 0.0;
		  // block_vol_strain[abs(block_vol_strain) < EQUALITY_TOLERANCE] = 0.0;
		  // add transmissibilities
		  if (abs(block_hooke).max() > EQUALITY_TOLERANCE ||
			  abs(block_biot).max() > EQUALITY_TOLERANCE ||
			  abs(block_vol_strain).max() > EQUALITY_TOLERANCE ||
			  abs(coef_darcy) > EQUALITY_TOLERANCE)
		  {
			// stencil
			flux_stencil.push_back(flux.hooke.stencil[st_id]);
			// Hooke's law
			hooke.insert(std::end(hooke), std::begin(block_hooke), std::end(block_hooke));
			// Biot's term in traction
			biot_traction.insert(std::end(biot_traction), std::begin(block_biot), std::end(block_biot));
			// Biot's term in fluid flow
			biot_vol_strain.insert(std::end(biot_vol_strain), std::begin(block_vol_strain), std::end(block_vol_strain));
			// Darcy's flow
			darcy.push_back(coef_darcy);
			fick.push_back(coef_fick);
			if constexpr (MODE == THERMOPOROELASTIC) {
				// Fourier's law
				fourier.push_back(coef_fourier);
				// Thermal term in traction
				thermal_traction.insert(std::end(thermal_traction), std::begin(block_thermal), std::end(block_thermal));
			}
		  }
		}
		// free terms
		hooke_rhs.insert(std::end(hooke_rhs), std::begin(flux.hooke.rhs.values), std::end(flux.hooke.rhs.values));
		biot_traction_rhs.insert(std::end(biot_traction_rhs), std::begin(flux.biot_traction.rhs.values), std::end(flux.biot_traction.rhs.values));
		biot_vol_strain_rhs.push_back(flux.vol_strain.rhs.values[0]);
		darcy_rhs.push_back(flux.flow.darcy.rhs.values[0]);
		fick_rhs.push_back(flux.flow.fick.rhs.values[0]);
	  };

	/**
	  * @brief Maintains the same stencil between pressure/temperature and displacement gradients.
	  */
	  void keep_same_stencil_gradients();
	public:

	/**
	  * @brief Constructor for MechDiscretizer.
	  */
	  MechDiscretizer();

	/**
	  * @brief Destructor for MechDiscretizer.
	  */
	  ~MechDiscretizer();

	/**
	  * @brief Initializes the discretizer.
	  */
	void init() override;

	std::vector<Matrix33> biots; ///< 3x3 matrices of Biot coefficients for each cell.
	std::vector<Stiffness> stfs; ///< 6x6 stiffness matrices for each cell.
	std::vector<Matrix33> th_exps; ///< 3x3 matrices of thermal expansion coefficients for each cell.

	std::vector<index_t> ref_contact_ids; ///< Per fracture cell (local index): global id of the reference fracture cell of its fault (defines the gap sign convention).
	std::vector<value_t> fault_normals;   ///< Per fracture cell (local index): ND components of the fault normal, computed at init(); single source of truth for the gap sign.
	std::vector<std::vector<index_t>> fault_boundary_elems; ///< Per fracture cell (local index): global ids of the boundary elements it connects to via FRAC_BOUND (fault edges/tips). Python maps these to tags -> BC to pin STUCK fault edges.

	/**
	  * @brief Sign that makes the gap sign convention uniform along a fault.
	  *
	  * @param n Normal at the current fault face (oriented from the current matrix cell towards the fault).
	  * @param ref_frac_id Global id of the reference fracture cell (from ref_contact_ids).
	  * @return +1.0 if n is aligned with the reference fault normal, -1.0 otherwise.
	  */
	  inline value_t get_fault_sign(const Matrix& n, index_t ref_frac_id) const
	  {
		const index_t local = ref_frac_id - mesh->region_ranges.at(mesh::FRACTURE).first;
		value_t d = 0.0;
		for (uint8_t k = 0; k < ND; k++)
		  d += n.values[k] * fault_normals[ND * local + k];
		return (d >= 0.0) ? 1.0 : -1.0;
	  };

	std::vector<ApproximationType<MODE>> u_grads; ///< The approximation of cell-wise displacement gradients.

	std::vector<value_t> hooke, hooke_rhs; ///< Hooke's law approximations and their RHS
	std::vector<value_t> biot_traction, biot_traction_rhs; ///< Biot's term in traction and its RHS
	std::vector<value_t> darcy, darcy_rhs; ///< Darcy's flow approximations and their RHS
	std::vector<value_t> biot_vol_strain, biot_vol_strain_rhs; ///< Biot's term in fluid flow and its RHS
	std::vector<value_t> fick, fick_rhs; ///< Fick's law approximations and their RHS
	std::vector<value_t> fourier; ///< Fourier's law approximations
	std::vector<value_t> thermal_traction; ///< Thermal term in traction

	std::vector<value_t> stress_approx; ///< Approximation of cell-centered stress tensor over tractions
	std::vector<value_t> velocity_approx; ///< Approximation of cell-centered velocity over fluid fluxed

	bool USE_CONNECTION_BASED_GRADIENTS; ///< Flag for using connection-based gradients
	bool NEUMANN_BOUNDARIES_GRAD_RECONSTRUCTION; ///< Flag for using Neumann boundaries in gradient reconstruction
	bool GRADIENTS_EXTENDED_STENCIL; ///< Flag for using extended stencil in gradient reconstruction
	bool FRACTURE_GAP_GRADIENTS; ///< Reconstruct in-fault gap gradients so the fault traction carries a gap-gradient term (spatially-varying slip). Off = phase-1 piecewise-constant gap.
	bool FAULT_FACES_GRAD_RECONSTRUCTION; ///< Use the fault faces in the displacement gradient reconstruction (continuity to the opposite matrix cell up to the gap). Off = fault faces skipped, which leaves the fault-normal gradient undetermined in tetrahedra whose other neighbours all lie along the fault.

	THMBoundaryCondition bc_thm; ///< THM boundary condition

	/**
	  * @brief Reconstructs displacement gradients for each cell based on boundary conditions.
	  *
	  * @param bc_mech The array of THM boundary conditions.
	  */
	  void reconstruct_displacement_gradients_per_cell(const THMBoundaryCondition& bc_mech);

	/**
	  * @brief Reconstructs the in-fault displacement (gap) gradient within each fracture cell from its
	  *   FRAC_FRAC neighbours (least squares, regularised in the fault-normal direction). Populates
	  *   u_grads for the fracture cells so calc_contact_traction_mech can add a gap-gradient term.
	  *   Only meaningful when FRACTURE_GAP_GRADIENTS is set.
	  */
	  void reconstruct_fracture_gap_gradients();

	/**
	  * @brief Calculates the approximations of fluxes at all interfaces in computational grid
	  */
	void calc_interface_approximations();

	/**
	  * @brief Calculates the approximations of stress tensor and Darcy velocities at cells' centers
	*/
	void calc_cell_centered_stress_velocity_approximations();

	/**
	  * @brief Checks the displacement-displacement (U-U) diagonal blocks of the momentum balance, i.e. per matrix cell
	  * the sum of the ND x ND hooke blocks of its own displacement over its fluxes, as they enter the engine Jacobian.
	  * AMG-based preconditioners (e.g. FS-CPR) can diverge where such a block is not positive definite. A block with a
	  * non-finite entry is flagged in both lists. Called at the end of calc_interface_approximations().
	  *
	  * @param verbose Print a summary line and a warning if any cell is flagged.
	  * @return The number of cells with an indefinite block (stored in u_diag_indefinite_cells), or -1 if there is no
	  * consistent discretization to check (e.g. before calc_interface_approximations()); both lists are then empty.
	  */
	index_t check_displacement_diagonal(bool verbose = true);

	// Results of check_displacement_diagonal(). They are empty until the check has run (a fresh object, or a discretization
	// restored from a cache that skips calc_interface_approximations()), and every call refills them. From numpy, copy them
	// (np.array(...)) rather than keeping a view (np.asarray(...)): a later call can reallocate the storage under the view.
	std::vector<index_t> u_diag_nonpositive_cells; ///< Matrix cells with a non-positive diagonal entry of the U-U block
	std::vector<index_t> u_diag_indefinite_cells; ///< Matrix cells whose U-U block has a symmetric part that is not positive definite
	};
}

#endif /* MECH_DISCRETIZER_H_ */
