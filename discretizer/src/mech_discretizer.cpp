#include "mech_discretizer.h"
#include "utils.h"
#include <algorithm>
#include <chrono>
#include <cmath>

using namespace dis;
using std::vector;
using std::cout;
using std::endl;
using std::begin;
using std::end;
using std::chrono::steady_clock;
using std::chrono::duration_cast;
using std::fill_n;
using std::copy_n;
using utils::get_valarray_from_array;

namespace
{
  // Frobenius norm of 'n_rows' consecutive rows of a (row-major) matrix, starting from row 'row'
  value_t rows_norm(const Matrix& m, const index_t row, const index_t n_rows)
  {
	value_t sum = 0.0;
	for (index_t k = row * m.N; k < (row + n_rows) * m.N; k++)
	  sum += m.values[k] * m.values[k];
	return std::sqrt(sum);
  }

  // Multiplies 'n_rows' consecutive rows of a (row-major) matrix, starting from row 'row', by 'factor'
  void scale_rows(Matrix& m, const index_t row, const index_t n_rows, const value_t factor)
  {
	for (index_t k = row * m.N; k < (row + n_rows) * m.N; k++)
	  m.values[k] *= factor;
  }
}

template <MechDiscretizerMode MODE>
const uint8_t MechDiscretizer<MODE>::n_unknowns = (MODE == THERMOPOROELASTIC) ? (ND + 2) : (ND + 1);

// this matrix W helps to translate elasticity operator to simpler form
template <MechDiscretizerMode MODE>
MechDiscretizer<MODE>::MechDiscretizer() : W(9, 6)
{
  W(0, 0) = 1.0;
  W(1, 5) = 1.0;
  W(2, 4) = 1.0;
  W(3, 5) = 1.0;
  W(4, 1) = 1.0;
  W(5, 3) = 1.0;
  W(6, 4) = 1.0;
  W(7, 3) = 1.0;
  W(8, 2) = 1.0;

  NEUMANN_BOUNDARIES_GRAD_RECONSTRUCTION = true;
  GRADIENTS_EXTENDED_STENCIL = false;
  FRACTURE_GAP_GRADIENTS = false;
  FAULT_FACES_GRAD_RECONSTRUCTION = true;
}

template <MechDiscretizerMode MODE>
MechDiscretizer<MODE>::~MechDiscretizer()
{
}

template <MechDiscretizerMode MODE>
void MechDiscretizer<MODE>::init()
{
  Discretizer::init();
  index_t face_id;

  inner.resize(mesh->region_ranges.at(mesh::MATRIX).second);

  for (index_t i = 0; i < mesh->region_ranges.at(mesh::MATRIX).second; i++)
  {
	face_id = 0;
	for (index_t j = mesh->adj_matrix_offset[i]; j < mesh->adj_matrix_offset[i + 1]; j++, face_id++)
	{
	  const auto& conn = mesh->conns[mesh->adj_matrix[j]];
	  if (conn.type == mesh::MAT_MAT)
	  {
		inner[i][face_id] = InnerMatrices();
		auto& cur = inner[i][face_id];

		cur.R1 = Matrix(ND, 1);			  cur.R2 = Matrix(ND, 1);
		cur.y1 = Matrix(ND, 1);			  cur.y2 = Matrix(ND, 1);
		cur.T1 = Matrix(ND, ND);		  cur.T2 = Matrix(ND, ND);
		cur.G1 = Matrix(ND, ND * ND);	  cur.G2 = Matrix(ND, ND * ND);
	  }
	}
  }

  for (index_t i = mesh::MIN_CONNS_PER_ELEM; i <= mesh::MAX_CONNS_PER_ELEM; i++)
  {
	pre_grad_A_u[i] = Matrix(ND * i, ND * ND);
	pre_grad_R_u[i] = Matrix(ND * i, n_unknowns * MAX_STENCIL);
	pre_grad_rhs_u[i] = Matrix(ND * i, 1);

	for (index_t st_size = 1; st_size <= MAX_STENCIL; st_size++)
	{
	  pre_cur_rhs[i][st_size] = Matrix(ND * i, n_unknowns * st_size);
	}

	pre_N[i] = Matrix(i * ND, SUM_N(ND));
	pre_Nflux[i] = Matrix(i, ND);
	pre_R[i] = Matrix(i * ND, SUM_N(ND));
	pre_stress_approx[i] = Matrix(SUM_N(ND), ND * i);
	pre_vel_approx[i] = Matrix(ND, i);
  }

  mech_fluxes.resize(MAX_FLUXES_NUM, MechApproximation<MODE>(MAX_STENCIL));

  // fault (fracture) connections: cache the opposite matrix cell for every MAT_FRAC connection
  // and compute per-fracture fault normals (single source of truth for the gap sign convention)
  const auto& frac_range = mesh->region_ranges.at(mesh::FRACTURE);
  const index_t n_fracs = frac_range.second - frac_range.first;
  fault_info.clear();
  fault_info.resize(mesh->region_ranges.at(mesh::MATRIX).second);
  fault_normals.assign(ND * n_fracs, 0.0);
  fault_boundary_elems.assign(n_fracs, std::vector<index_t>());
  if (n_fracs > 0)
  {
	// THERMOPOROELASTIC contact: the fault carries the mechanical + Biot(pressure) traction and
	// conducts heat across it (Fourier on the flow connection). The fault's own thermal-stress
	// contribution (thermal-expansion mismatch) is not yet added - the matrix thermal stress still
	// loads the fault - so thermal-traction fault terms are zero for now. See calc_interface_approximations.

	for (index_t f = frac_range.first; f < frac_range.second; f++)
	{
	  // find the two matrix neighbours of the fracture cell
	  std::vector<index_t> m_cells;
	  std::vector<index_t> m_conn_ids; // local connection index of the matrix cell towards f
	  bool normal_set = false;
	  for (index_t j = mesh->adj_matrix_offset[f]; j < mesh->adj_matrix_offset[f + 1]; j++)
	  {
		const auto& conn = mesh->conns[mesh->adj_matrix[j]];
		// fault-edge / tip: record the boundary element so python can apply its BC (STUCK/ROLLER)
		if (conn.type == mesh::FRAC_BOUND)
		{
		  fault_boundary_elems[f - frac_range.first].push_back(mesh->adj_matrix_cols[j]);
		  continue;
		}
		if (conn.type != mesh::FRAC_MAT && conn.type != mesh::MAT_FRAC) continue;
		const index_t m = mesh->adj_matrix_cols[j];

		// fault normal: oriented from the fracture cell towards its first matrix neighbour
		if (!normal_set)
		{
		  Vector3 n_vec = conn.n;
		  if (dot(conn.c - mesh->centroids[f], n_vec) < 0.0) n_vec = -n_vec;
		  fault_normals[ND * (f - frac_range.first) + 0] = n_vec.x;
		  fault_normals[ND * (f - frac_range.first) + 1] = n_vec.y;
		  fault_normals[ND * (f - frac_range.first) + 2] = n_vec.z;
		  normal_set = true;
		}

		// local connection index of m towards f
		index_t local_id = -1, cnt = 0;
		for (index_t k = mesh->adj_matrix_offset[m]; k < mesh->adj_matrix_offset[m + 1]; k++, cnt++)
		{
		  if (mesh->adj_matrix_cols[k] == f) { local_id = cnt; break; }
		}
		assert(local_id >= 0);
		m_cells.push_back(m);
		m_conn_ids.push_back(local_id);
	  }

	  if (m_cells.size() != 2)
	  {
		cout << "Fracture cell " << f << " has " << m_cells.size() << " matrix neighbours, exactly 2 are required for contact discretization (no fault intersections supported)!\n";
		exit(-1);
	  }

	  fault_info[m_cells[0]][m_conn_ids[0]] = { f, m_cells[1], m_conn_ids[1] };
	  fault_info[m_cells[1]][m_conn_ids[1]] = { f, m_cells[0], m_conn_ids[0] };
	}

	// default reference cells: the first fracture cell (python can override ref_contact_ids)
	if (ref_contact_ids.size() != static_cast<size_t>(n_fracs))
	  ref_contact_ids.assign(n_fracs, frac_range.first);

	index_t n_edge = 0, n_be = 0;
	for (const auto& v : fault_boundary_elems) { if (!v.empty()) n_edge++; n_be += static_cast<index_t>(v.size()); }
	cout << "[fault-boundary] " << n_edge << "/" << n_fracs << " fracture cells touch a FRAC_BOUND edge ("
		 << n_be << " boundary connections)" << endl;
  }
}

template <MechDiscretizerMode MODE>
void MechDiscretizer<MODE>::reconstruct_displacement_gradients_per_cell(const THMBoundaryCondition& bc_thm_new)
{
  // allocate memory for arrays
  u_grads.resize(mesh->n_cells, ApproximationType<MODE>(ND * ND, MAX_STENCIL));

  bc_thm = bc_thm_new;

  steady_clock::time_point t1, t2;
  t1 = steady_clock::now();

  const index_t n_matrix_cells = mesh->region_ranges.at(mesh::MATRIX).second;

  // Cells are independent: iteration i writes only u_grads[i] and inner[i] (entries pre-created in init()),
  // so the loop runs in parallel with thread-private scratch matrices.
  ParallelError par_err;
#pragma omp parallel
  {
  // thread-private copies of the pre-allocated working matrices
  auto grad_A_u = pre_grad_A_u;
  auto grad_R_u = pre_grad_R_u;
  auto grad_rhs_u = pre_grad_rhs_u;
  auto cur_rhs_work = pre_cur_rhs;
  std::pair<bool, size_t> res1, res2;

  // Variables
  std::vector<index_t> st;		st.reserve(MAX_STENCIL);
  std::vector<index_t> admissible_connections(4, 0);
  Matrix n(ND, 1);
  Matrix conn_c(ND, 1);
  Matrix P(ND, ND);
  Matrix B1n(ND, 1), B2n(ND, 1); // projection of Biot tensor to the normal vector
  Matrix A1n(ND, 1), A2n(ND, 1); // projection of thermal expansion coefficients tensor to the normal vector
  Matrix K1n(ND, 1), K2n(ND, 1); // projection of permeability tensor to the normal vector
  Matrix C1n(ND, 1), C2n(ND, 1); // projection of thermal conductivity tensor to the normal vector
  Matrix gam1(ND, 1), gam2(ND, 1);
  Matrix gam1_thermal(ND, 1), gam2_thermal(ND, 1);
  Matrix tmp(ND, 1);
  Vector3 n_vec, diff1, diff2;
  Matrix C1(ND * ND, ND * ND), C2(ND * ND, ND * ND), T1(ND, ND), G1(ND, ND * ND), mat_diff1(1, ND), mat_diff2(1, ND);
  Matrix nblock(ND * ND, ND), nblock_t(ND, ND * ND), tblock(ND * ND, ND * ND);
  Matrix mult_p(ND, 1), gamma_nnt(ND, ND), gamma_nnt_mult(ND, ND), An(ND, ND), At(ND, ND), L(ND, ND), y1(ND, 1), c1_mat(ND, 1);
  Matrix mult_thermal(ND, 1);
  value_t A_thermal;
  Matrix tmp_thermal(ND, 1);
  Matrix to_invert(ND * ND, ND * ND);
  value_t buf1, buf2, Ap, gamma, r1, lam1, lam2;
  value_t lam1_thermal, lam2_thermal;
  index_t n_cur_faces, loop_face_id, face_id, conn_id, id1, id2, cur_cell_id;
  LinearApproximation<Tvar>* g1_thermal;
  value_t a_thermal, b_thermal;
  bool res;
  value_t inner_norm, bound_norm;
  index_t n_inner_faces;
  std::vector<bool> is_bound_face;	is_bound_face.reserve(mesh::MAX_CONNS_PER_ELEM);

  // loop through the adjacency matrix (matrix cells)
#pragma omp for schedule(dynamic, 32)
  for (index_t i = 0; i < n_matrix_cells; i++)
  {
	if (par_err.failed()) continue;

	st.clear();

	// Build the system from the continuity at the interfaces
	n_cur_faces = 0;
	for (index_t j = mesh->adj_matrix_offset[i]; j < mesh->adj_matrix_offset[i + 1]; j++)
	{
	  const auto& conn = mesh->conns[mesh->adj_matrix[j]];
	  if (conn.type == mesh::MAT_BOUND)
	  {
		// Coefficients that define boundary condition
		const auto& an = bc_thm.mech_normal.a[conn.elem_id2 - mesh->n_cells];
		const auto& bn = bc_thm.mech_normal.b[conn.elem_id2 - mesh->n_cells];
		const auto& at = bc_thm.mech_tangen.a[conn.elem_id2 - mesh->n_cells];
		const auto& bt = bc_thm.mech_tangen.b[conn.elem_id2 - mesh->n_cells];

		if (NEUMANN_BOUNDARIES_GRAD_RECONSTRUCTION || an != 0.0 || at != 0.0)	n_cur_faces++;
	  }
	  else if (conn.type != mesh::MAT_FRAC || FAULT_FACES_GRAD_RECONSTRUCTION) n_cur_faces++;
	}

	auto& A = grad_A_u[n_cur_faces];
	auto& rhs_mult = grad_R_u[n_cur_faces];
	auto& rest = grad_rhs_u[n_cur_faces];
	A.values = 0.;
	rest.values = 0.;
	rhs_mult.values = 0.;
	is_bound_face.assign(n_cur_faces, false);

	face_id = conn_id = 0;
	for (loop_face_id = mesh->adj_matrix_offset[i]; loop_face_id < mesh->adj_matrix_offset[i + 1]; loop_face_id++, conn_id++)
	{
	  const auto& conn = mesh->conns[mesh->adj_matrix[loop_face_id]];

	  if (conn.type == mesh::MAT_MAT)
	  {
		auto& cur = inner[i][conn_id];

		const index_t cell_id1 = i;
		const index_t cell_id2 = mesh->adj_matrix_cols[loop_face_id];
		const auto& c1 = mesh->centroids[cell_id1];
		const auto& c2 = mesh->centroids[cell_id2];

		if (dot((conn.c - c1), conn.n) < 0)
		{
		  n.values = -get_valarray_from_array(conn.n.values);
		  n_vec = -conn.n;
		}
		else
		{
		  n.values = get_valarray_from_array(conn.n.values);
		  n_vec = conn.n;
		}
		P = I3 - linalg::outer_product(n, n.transpose());

		// Stiffness decomposition
		// Stiffness : (div(u) + div(u)^T)/2 = [I*n^T]S[div*u], where '*' is tensor multiplication and ':' is tensor reduction, where S = WCW^T
		C1 = W * stfs[cell_id1] * W.transpose();
		C2 = W * stfs[cell_id2] * W.transpose();
		nblock = make_block_diagonal(n, ND);
		nblock_t = make_block_diagonal(n.transpose(), ND);
		tblock = make_block_diagonal(P, ND);
		auto& T1 = cur.T1;	  		auto& G1 = cur.G1;
		auto& T2 = cur.T2;			auto& G2 = cur.G2;
		T1.values = (nblock_t * C1 * nblock).values;
		T2.values = (nblock_t * C2 * nblock).values;
		G1.values = (nblock_t * C1 * tblock).values;
		G2.values = (nblock_t * C2 * tblock).values;

		// Process geometry
		conn_c.values = std::valarray<value_t>(conn.c.values.data(), ND);
		auto& r1 = cur.r1;			auto& y1 = cur.y1;
		auto& r2 = cur.r2;			auto& y2 = cur.y2;
		r1 = dot(n_vec, conn.c - c1);
		r2 = dot(n_vec, c2 - conn.c);
		assert(r1 > 0.0);		assert(r2 > 0.0);
		y1.values = std::valarray<value_t>((c1 + r1 * n_vec).values.data(), ND);
		y2.values = std::valarray<value_t>((c2 - r2 * n_vec).values.data(), ND);

		// projection to normal
		B1n = biots[cell_id1] * n;				B2n = biots[cell_id2] * n;
		if constexpr  (MODE == THERMOPOROELASTIC)
		{
		  A1n = th_exps[cell_id1] * n;			A2n = th_exps[cell_id2] * n;
		}

		// main matrix
		A(ND * face_id * A.N, { ND, (uint8_t)A.N }, { (uint8_t)A.N, 1 }) = (T2 * make_block_diagonal((y2 - y1).transpose(), ND) + r2 * (G1 - G2) +
					(r2 * T1 + r1 * T2) * make_block_diagonal(n.transpose(), ND)).values;

		// RHS
		res1 = findInVector(st, cell_id1);
		if (res1.first) { id1 = res1.second; }
		else { id1 = st.size(); st.push_back(cell_id1); }
		rhs_mult(ND * face_id * rhs_mult.N + n_unknowns * id1, { ND, ND }, { (size_t)rhs_mult.N, 1 }) -= T2.values;

		res2 = findInVector(st, cell_id2);
		if (res2.first) { id2 = res2.second; }
		else { id2 = st.size(); st.push_back(cell_id2); }
		rhs_mult(ND * face_id * rhs_mult.N + n_unknowns * id2, { ND, ND }, { (size_t)rhs_mult.N, 1 }) += T2.values;

		if (GRADIENTS_EXTENDED_STENCIL) // use of \nabla p_2
		{
		  // left Biot term: B_1 * n * (p_1 + (x_c - x_1)^T * \nabla p_1)
		  rhs_mult(ND * face_id * rhs_mult.N + n_unknowns * id1 + ND, { ND, 1 }, { (size_t)rhs_mult.N, 1 }) += r2 * B1n.values;

		  diff1 = conn.c - c1;
		  const auto& g1 = p_grads[cell_id1];
		  for (index_t k = 0; k < g1.stencil.size(); k++)
		  {
			cur_cell_id = g1.stencil[k];
			res1 = findInVector(st, cur_cell_id);
			if (res1.first) { id1 = res1.second; }
			else { id1 = st.size(); st.push_back(cur_cell_id); }
			buf1 = diff1.x * g1.a(0, k) +
			  diff1.y * g1.a(1, k) +
			  diff1.z * g1.a(2, k);
			rhs_mult(ND * face_id * rhs_mult.N + n_unknowns * id1 + ND, { ND, 1 }, { (size_t)rhs_mult.N, 1 }) += r2 * buf1 * B1n.values;
		  }

		  buf1 = diff1.x * g1.rhs(0, 0) +
			diff1.y * g1.rhs(1, 0) +
			diff1.z * g1.rhs(2, 0);
		  rest(ND * face_id, { ND }, { 1 }) += r2 * buf1 * B1n.values;

		  // right Biot term: B_2 * n * (p_2 + (x_c - x_2)^T * \nabla p_2)
		  rhs_mult(ND * face_id * rhs_mult.N + n_unknowns * id2 + ND, { ND, 1 }, { (size_t)rhs_mult.N, 1 }) -= r2 * B2n.values;

		  diff2 = conn.c - c2;
		  const auto& g2 = p_grads[cell_id2];
		  for (index_t k = 0; k < g2.stencil.size(); k++)
		  {
			cur_cell_id = g2.stencil[k];
			res2 = findInVector(st, cur_cell_id);
			if (res2.first) { id2 = res2.second; }
			else { id2 = st.size(); st.push_back(cur_cell_id); }
			buf2 = diff2.x * g2.a(0, k) +
			  diff2.y * g2.a(1, k) +
			  diff2.z * g2.a(2, k);
			rhs_mult(ND * face_id * rhs_mult.N + n_unknowns * id2 + ND, { ND, 1 }, { (size_t)rhs_mult.N, 1 }) -= r2 * buf2 * B2n.values;
		  }

		  buf2 = diff2.x * g2.rhs(0, 0) +
			diff2.y * g2.rhs(1, 0) +
			diff2.z * g2.rhs(2, 0);
		  rest(ND * face_id, { ND }, { 1 }) -= r2 * buf2 * B2n.values;
		}
		else // no use of \nabla p_2 (default)
		{
			// r_2 * (p_{\beta1} * B_1 * n - p_{\beta2} * B_2 * n )
			// p_{\beta1} remains the same, p_{\beta2} uses the following approximation
			// p_{\beta 2} = p_2 + (x_\beta - y_2 - r_2 / \lambda_2 * (K_1 * n - \gamma_2) )^T * \nabla p_1 +
			// + r_2 / \lambda_2 * \rho * g * \nabla z * (K_1 - K_2) * n
			rhs_mult(ND * face_id * rhs_mult.N + n_unknowns * id1 + ND, { ND, 1 }, { (size_t)rhs_mult.N, 1 }) += r2 * B1n.values;
			if constexpr (MODE == THERMOPOROELASTIC)
			{
				rhs_mult(ND * face_id * rhs_mult.N + n_unknowns * id1 + ND + 1, { ND, 1 }, { (size_t)rhs_mult.N, 1 }) += r2 * A1n.values;
			}
			K1n = DARCY_CONSTANT * perms[cell_id1] * n;
			K2n = DARCY_CONSTANT * perms[cell_id2] * n;
			lam2 = (n.transpose() * K2n).values[0]; // scalar kappa
			gam2 = K2n - lam2 * n; // bold kappa

			if constexpr (MODE == THERMOPOROELASTIC) {
				C1n = heat_conductions[cell_id1] * n; //TODO check units
				C2n = heat_conductions[cell_id2] * n;
				lam2_thermal = (n.transpose() * C2n).values[0]; // scalar lambda
				gam2_thermal = C2n - lam2_thermal * n; // bold lambda
			}

			mat_diff1.values = std::valarray<value_t>((conn.c - c1).values.data(), ND);      // x_beta - x_1
			mat_diff2.values = std::valarray<value_t>(conn.c.values.data(), ND) - y2.values; // x_beta - y_2 (this vector lies on the interface plane)

			const auto& g1 = p_grads[cell_id1];
			Matrix grad_mult_p(ND, ND);
			Matrix grad_term_p(ND, g1.stencil.size());// grad_term for all neighbours, pressure part
			// B1n <*> (x_beta - x_1)^T - B2n <*> ( x_beta - y_2 - d2*(K1n-kappa2)^T/kappa2 )
			grad_mult_p = outer_product(B1n, mat_diff1) - outer_product(B2n, mat_diff2 + r2 / lam2 * (gam2 - K1n).transpose());
			grad_term_p = grad_mult_p * g1.a; // g1.a is grad(p)

			// pressure and thermal have the same stencil
			Matrix grad_mult_t(ND, ND);
			Matrix grad_term_t(ND, g1.stencil.size());// grad_term for all neighbours, thermal part
			if constexpr (MODE == THERMOPOROELASTIC) {
				const auto& g1_thermal = t_grads[cell_id1];
				grad_mult_t = outer_product(A1n, mat_diff1) - outer_product(A2n, mat_diff2 + r2 / lam2_thermal * (gam2_thermal - C1n).transpose());
				grad_term_t = grad_mult_t * g1_thermal.a;
			}

			for (index_t k = 0; k < g1.stencil.size(); k++) // grad(p) = sum_i(a_i * p_i) + b
			{
				// add grad_term matrix to rhs_mult matrix. These matrices have different stencils.
				// Find a column index in rhs_mult where to add. If there is no such index, add
				cur_cell_id = g1.stencil[k];
				res1 = findInVector(st, cur_cell_id);
				if (res1.first) { id1 = res1.second; }
				else { id1 = st.size(); st.push_back(cur_cell_id); }

				// extract a column from grad_term
				Matrix grad_term_p_block(grad_term_p(k, { ND, 1 }, { (size_t)grad_term_p.N, 1 }), ND, 1);
				Matrix grad_term_t_block(grad_term_t(k, { ND, 1 }, { (size_t)grad_term_t.N, 1 }), ND, 1);

				rhs_mult(ND * face_id * rhs_mult.N + n_unknowns * id1 + ND, { ND, 1 }, { (size_t)rhs_mult.N, 1 }) += r2 * grad_term_p_block.values;

				if constexpr (MODE == THERMOPOROELASTIC)
				{
					// each 'column' actually contains n_unknowns columns (ux, uy, uz, p, ..)
					//TODO: define T_VAR = ND + 1;
					rhs_mult(ND * face_id * rhs_mult.N + n_unknowns * id1 + ND + 1, { ND, 1 }, { (size_t)rhs_mult.N, 1 }) += r2 * grad_term_t_block.values;
				}
			}
			rest(ND * face_id, { ND }, { 1 }) += r2 * (grad_mult_p * g1.rhs + r2 / lam2 * (grav_vec * (K2n - K1n)).values[0] * B2n).values;

			rhs_mult(ND * face_id * rhs_mult.N + n_unknowns * id2 + ND, { ND, 1 }, { (size_t)rhs_mult.N, 1 }) -= r2 * B2n.values;

			if constexpr (MODE == THERMOPOROELASTIC)
			{
				rhs_mult(ND * face_id * rhs_mult.N + n_unknowns * id2 + ND + 1, { ND, 1 }, { (size_t)rhs_mult.N, 1 }) -= r2 * A2n.values;
			}
		}

		face_id++;
	  }
	  else if (conn.type == mesh::MAT_FRAC && FAULT_FACES_GRAD_RECONSTRUCTION)
	  {
		// Fault face: the same continuity row as a matrix-matrix face, written to the opposite matrix
		// cell m2 with its displacement shifted by the gap (u2 -> u2 - sign * g_f, the jump convention
		// of calc_contact_traction_mech). Without this row a tetrahedron next to the fault keeps only
		// three faces, and if their neighbours also lie along the fault all centroid offsets are
		// in-plane, so the fault-normal gradient is undetermined and the U-U block turns indefinite.
		const auto& info = fault_info[i].at(conn_id);
		const index_t f = info.frac_id;
		const index_t cell_id1 = i;
		const index_t m2 = info.m2;
		const auto& c1 = mesh->centroids[cell_id1];
		const auto& c2 = mesh->centroids[m2];

		// normal oriented from cell_id1 towards the fault (and m2)
		n_vec = conn.n;
		if (dot(conn.c - c1, n_vec) < 0.0) n_vec = -n_vec;
		n.values = get_valarray_from_array(n_vec.values);
		P = I3 - linalg::outer_product(n, n.transpose());

		C1 = W * stfs[cell_id1] * W.transpose();
		C2 = W * stfs[m2] * W.transpose();
		nblock = make_block_diagonal(n, ND);
		nblock_t = make_block_diagonal(n.transpose(), ND);
		tblock = make_block_diagonal(P, ND);
		Matrix T1f(ND, ND), T2f(ND, ND), G1f(ND, ND * ND), G2f(ND, ND * ND), y1f(ND, 1), y2f(ND, 1);
		T1f.values = (nblock_t * C1 * nblock).values;
		T2f.values = (nblock_t * C2 * nblock).values;
		G1f.values = (nblock_t * C1 * tblock).values;
		G2f.values = (nblock_t * C2 * tblock).values;

		const value_t r1f = dot(n_vec, conn.c - c1);
		const value_t r2f = dot(n_vec, c2 - conn.c);
		assert(r1f > 0.0 && r2f > 0.0);
		y1f.values = std::valarray<value_t>((c1 + r1f * n_vec).values.data(), ND);
		y2f.values = std::valarray<value_t>((c2 - r2f * n_vec).values.data(), ND);

		A(ND * face_id * A.N, { ND, (uint8_t)A.N }, { (uint8_t)A.N, 1 }) = (T2f * make_block_diagonal((y2f - y1f).transpose(), ND) + r2f * (G1f - G2f) +
					(r2f * T1f + r1f * T2f) * make_block_diagonal(n.transpose(), ND)).values;

		res1 = findInVector(st, cell_id1);
		if (res1.first) { id1 = res1.second; }
		else { id1 = st.size(); st.push_back(cell_id1); }
		rhs_mult(ND * face_id * rhs_mult.N + n_unknowns * id1, { ND, ND }, { (size_t)rhs_mult.N, 1 }) -= T2f.values;

		res2 = findInVector(st, m2);
		if (res2.first) { id2 = res2.second; }
		else { id2 = st.size(); st.push_back(m2); }
		rhs_mult(ND * face_id * rhs_mult.N + n_unknowns * id2, { ND, ND }, { (size_t)rhs_mult.N, 1 }) += T2f.values;

		// gap and fault pressure (both sides of the fault see the fracture cell pressure)
		const value_t sign = get_fault_sign(n, ref_contact_ids[f - mesh->region_ranges.at(mesh::FRACTURE).first]);
		const auto resf = findInVector(st, f);
		index_t idf;
		if (resf.first) { idf = resf.second; }
		else { idf = st.size(); st.push_back(f); }
		rhs_mult(ND * face_id * rhs_mult.N + n_unknowns * idf, { ND, ND }, { (size_t)rhs_mult.N, 1 }) -= (sign * T2f).values;
		B1n = biots[cell_id1] * n;
		B2n = biots[m2] * n;
		rhs_mult(ND * face_id * rhs_mult.N + n_unknowns * idf + ND, { ND, 1 }, { (size_t)rhs_mult.N, 1 }) += (r2f * (B1n - B2n)).values;

		face_id++;
	  }
	  else if (conn.type == mesh::MAT_BOUND)
	  {
		const auto& an = bc_thm.mech_normal.a[conn.elem_id2 - mesh->n_cells];
		const auto& bn = bc_thm.mech_normal.b[conn.elem_id2 - mesh->n_cells];
		const auto& at = bc_thm.mech_tangen.a[conn.elem_id2 - mesh->n_cells];
		const auto& bt = bc_thm.mech_tangen.b[conn.elem_id2 - mesh->n_cells];
		const auto& ap = bc_thm.flow.a[conn.elem_id2 - mesh->n_cells];
		const auto& bp = bc_thm.flow.b[conn.elem_id2 - mesh->n_cells];
		if constexpr (MODE == THERMOPOROELASTIC)
		{
		  a_thermal = bc_thm.thermal.a[conn.elem_id2 - mesh->n_cells];
		  b_thermal = bc_thm.thermal.b[conn.elem_id2 - mesh->n_cells];
		}

		// Skip if pure neumann
		if (!NEUMANN_BOUNDARIES_GRAD_RECONSTRUCTION && an == 0.0 && at == 0.0)	continue;
		is_bound_face[face_id] = true;

		const index_t& cell_id1 = conn.elem_id1;
		const index_t& cell_id2 = conn.elem_id2;
		const auto& c1 = mesh->centroids[cell_id1];
		c1_mat.values = std::valarray<value_t>(c1.values.data(), c1.values.size());

		if (dot((conn.c - c1), conn.n) < 0)
		{
		  n.values = -std::valarray<value_t>(conn.n.values.data(), conn.n.values.size());
		  n_vec = -conn.n;
		}
		else
		{
		  n.values = std::valarray<value_t>(conn.n.values.data(), conn.n.values.size());
		  n_vec = conn.n;
		}
		P = I3 - linalg::outer_product(n, n.transpose());
		conn_c.values = std::valarray<value_t>(conn.c.values.data(), ND);
		r1 = dot(n_vec, conn.c - c1);		assert(r1 > 0.0);
		y1.values = std::valarray<value_t>((c1 + r1 * n_vec).values.data(), ND);

		B1n = biots[cell_id1] * n;
		K1n = DARCY_CONSTANT * perms[cell_id1] * n;
		lam1 = (n.transpose() * K1n).values[0];
		gam1 = K1n - lam1 * n;

		if constexpr (MODE == THERMOPOROELASTIC)
		{
			A1n = th_exps[cell_id1] * n;
			C1n = heat_conductions[cell_id1] * n; //TODO check units
			lam1_thermal = (n.transpose() * C1n).values[0]; // scalar lambda
			gam1_thermal = C1n - lam1_thermal * n; // bold lambda
		}

		// Stiffness decomposition
		C1 = W * stfs[cell_id1] * W.transpose();
		nblock = make_block_diagonal(n, ND);
		nblock_t = make_block_diagonal(n.transpose(), ND);
		tblock = make_block_diagonal(P, ND);
		T1 = nblock_t * C1 * nblock;
		G1 = nblock_t * C1 * tblock;

		// Extra 'boundary' stuff
		An = (an * I3 + bn / r1 * T1);
		At = (at * I3 + bt / r1 * T1);
		Ap = 1.0 / (ap + bp / r1 * lam1);
		res = At.inv();
		if (!res)
		{
		  cout << "Inversion failed!\n";	exit(-1);
		}
		L = An * At;
		gamma = 1.0 / (n.transpose() * L * n).values[0];
		gamma_nnt = gamma * outer_product(n, n.transpose());
		gamma_nnt_mult = gamma_nnt * (bn * I3 - bt * L);
		mult_p = (bt * I3 + gamma_nnt_mult) * B1n;

		if constexpr (MODE == THERMOPOROELASTIC)
		{
			mult_thermal = (bt * I3 + gamma_nnt_mult) * A1n;
			A_thermal = 1.0 / (a_thermal + b_thermal / r1 * lam1_thermal);
		}

		// filling matrix
		A(ND * face_id * A.N, { ND, (uint8_t)A.N }, { (uint8_t)A.N, 1 }) = (at * make_block_diagonal((conn_c - c1_mat).transpose(), ND) +
			bt * nblock_t * C1 + gamma_nnt_mult * (G1 + T1 / r1 * make_block_diagonal((y1 - conn_c).transpose(), ND))).values;

		// filling right-hand side
		res1 = findInVector(st, cell_id1);
		if (res1.first) { id1 = res1.second; }
		else { id1 = st.size(); st.push_back(cell_id1); }

		rhs_mult(ND * face_id * rhs_mult.N + n_unknowns * id1, { ND, ND }, { (size_t)rhs_mult.N, 1 }) = (gamma_nnt_mult * T1 / r1 - at * I3).values;
		rhs_mult(ND * face_id * rhs_mult.N + n_unknowns * id1 + ND, { ND, 1 }, { (size_t)rhs_mult.N, 1 }) = (Ap * bp * lam1 / r1 * mult_p).values;
		if constexpr (MODE == THERMOPOROELASTIC)
			rhs_mult(ND * face_id * rhs_mult.N + n_unknowns * id1 + ND + 1, { ND, 1 }, { (size_t)rhs_mult.N, 1 }) = (A_thermal * b_thermal * lam1_thermal / r1 * mult_thermal).values;

		res2 = findInVector(st, cell_id2);
		if (res2.first) { id2 = res2.second; }
		else { id2 = st.size(); st.push_back(cell_id2); }

		rhs_mult(ND * face_id * rhs_mult.N + n_unknowns * id2, { ND, ND }, { (size_t)rhs_mult.N, 1 }) = (gamma_nnt + (I3 - gamma_nnt * L) * P).values;
		rhs_mult(ND * face_id * rhs_mult.N + n_unknowns * id2 + ND, { ND, 1 }, { (size_t)rhs_mult.N, 1 }) = (mult_p * Ap).values;
		if constexpr (MODE == THERMOPOROELASTIC)
		  rhs_mult(ND* face_id* rhs_mult.N + n_unknowns * id2 + ND + 1, { ND, 1 }, { (size_t)rhs_mult.N, 1 }) = (mult_thermal * A_thermal).values;
		// pressure gradient
		tmp.values = ((-Ap * bp) * (lam1 / r1 * (y1 - conn_c) + gam1).transpose() * P).values;
		const auto& g1 = p_grads[cell_id1];

		if constexpr (MODE == THERMOPOROELASTIC) {
			tmp_thermal.values = ((-A_thermal * b_thermal) * (lam1_thermal / r1 * (y1 - conn_c) + gam1_thermal).transpose() * P).values;
			g1_thermal = &t_grads[cell_id1];
		}
		for (index_t k = 0; k < g1.stencil.size(); k++)
		{
		  cur_cell_id = g1.stencil[k];
		  res1 = findInVector(st, cur_cell_id);
		  if (res1.first) { id1 = res1.second; }
		  else { id1 = st.size(); st.push_back(cur_cell_id); }
		  buf1 = tmp.values[0] * g1.a(0, k) +
				  tmp.values[1] * g1.a(1, k) +
					tmp.values[2] * g1.a(2, k);
		  rhs_mult(ND * face_id * rhs_mult.N + n_unknowns * id1 + ND, { ND, 1 }, { (size_t)rhs_mult.N, 1 }) += (buf1 * mult_p).values;
		  if constexpr (MODE == THERMOPOROELASTIC) {
			  buf2 = tmp_thermal.values[0] * g1_thermal->a(0, k) +
				  tmp_thermal.values[1] * g1_thermal->a(1, k) +
				  tmp_thermal.values[2] * g1_thermal->a(2, k);
			  rhs_mult(ND * face_id * rhs_mult.N + n_unknowns * id1 + ND + 1, { ND, 1 }, { (size_t)rhs_mult.N, 1 }) += (buf2 * mult_thermal).values;
		  }
		}
		buf1 = tmp.values[0] * g1.rhs(0, 0) +
				tmp.values[1] * g1.rhs(1, 0) +
				  tmp.values[2] * g1.rhs(2, 0);
		rest(ND * face_id, { ND }, { 1 }) += (buf1 * mult_p).values;

		if constexpr (MODE == THERMOPOROELASTIC) {
			buf2 = tmp_thermal.values[0] * g1_thermal->rhs(0, 0) +
				tmp_thermal.values[1] * g1_thermal->rhs(1, 0) +
				tmp_thermal.values[2] * g1_thermal->rhs(2, 0);
			rest(ND * face_id, { ND }, { 1 }) += (buf2 * mult_thermal).values;
		}

		rest(ND * face_id, { ND }, { 1 }) += (mult_p * Ap * bp * (grav_vec * K1n).values[0]).values;

		face_id++;
	  }
	}

	auto& cur_rhs = cur_rhs_work[n_cur_faces][st.size()]; // take a slice from the pre-allocated matrix with actual size we have
	cur_rhs.values = rhs_mult(0, { (size_t)cur_rhs.M, (size_t)cur_rhs.N }, { (size_t)rhs_mult.N, 1 });

	// Equilibrate the rows of boundary faces. Rows of interior faces (continuity of displacements and
	// tractions) scale as stiffness x length, rows of boundary faces as stiffness (traction conditions)
	// or as length (displacement conditions). Unweighted, the boundary conditions hardly constrain the
	// gradients of boundary cells, which then become non-physical next to stiffness contrasts and turn
	// the diagonal U-U blocks indefinite. Each boundary block (its rows of A, cur_rhs and rest) is
	// scaled to the mean Frobenius norm of the interior blocks of the cell, or to unit norm if the cell
	// has no interior faces. Scaling rows keeps the system consistent, so linear fields stay exact.
	inner_norm = 0.0;
	n_inner_faces = 0;
	for (index_t f = 0; f < face_id; f++)
	{
	  if (!is_bound_face[f])
	  {
		inner_norm += rows_norm(A, ND * f, ND);
		n_inner_faces++;
	  }
	}
	inner_norm = n_inner_faces > 0 ? inner_norm / n_inner_faces : 1.0;
	for (index_t f = 0; f < face_id; f++)
	{
	  if (!is_bound_face[f]) continue;
	  bound_norm = rows_norm(A, ND * f, ND);
	  if (bound_norm > 0.0)
	  {
		scale_rows(A, ND * f, ND, inner_norm / bound_norm);
		scale_rows(cur_rhs, ND * f, ND, inner_norm / bound_norm);
		scale_rows(rest, ND * f, ND, inner_norm / bound_norm);
	  }
	}

	to_invert = A.transpose() * A;
	try
	{
	  to_invert.inv();

	  // check inversion
	  for (const auto& val : to_invert.values)
		assert(val == val && std::isfinite(val));

	  auto& cur_grad = u_grads[i];
      // 9 x n_unknowns * stencil matrix for the each cell
	  cur_grad.a = to_invert * A.transpose() * cur_rhs;
      // 5 x 1
	  cur_grad.rhs = to_invert * A.transpose() * rest;
	  cur_grad.stencil = st;
      // sorted array needed for the fast merge of two arrays
	  cur_grad.sort();
	}
	catch (const std::exception&)
	{
	  par_err.set("Matrix is not invertible");
	  continue;
	}
  }
  } // end of omp parallel
  par_err.rethrow();

  keep_same_stencil_gradients();

  if (FRACTURE_GAP_GRADIENTS)
    reconstruct_fracture_gap_gradients();

  t2 = steady_clock::now();
  cout << "Reconstruction of displacements gradients:\t" << duration_cast<std::chrono::milliseconds>(t2 - t1).count() << "\t[ms]" << endl;
}

template <MechDiscretizerMode MODE>
void MechDiscretizer<MODE>::reconstruct_fracture_gap_gradients()
{
  // In-fault (tangential) gap gradient per fracture cell, from its FRAC_FRAC neighbours.
  // Least squares: minimise sum_k |grad*d_k - (u_k - u_f)|^2, d_k = c_k - c_f (in the fault plane).
  // The normal matrix M = sum_k d_k d_k^T is rank-deficient on a planar fault (null space = fault
  // normal); regularise with reg*n*n^T so it inverts - the ill-defined normal-direction gradient is
  // then ~0 (d_k . n = 0 for in-plane neighbours, so the normal component of the coefficients stays 0).
  const auto& frac_range = mesh->region_ranges.at(mesh::FRACTURE);
  const uint8_t NU = n_unknowns;

  for (index_t f = frac_range.first; f < frac_range.second; f++)
  {
    const index_t local = f - frac_range.first;
    Matrix nrm(ND, 1);
    for (uint8_t k = 0; k < ND; k++) nrm.values[k] = fault_normals[ND * local + k];

    // in-fault (FRAC_FRAC) neighbours
    std::vector<index_t> nbrs;
    for (index_t j = mesh->adj_matrix_offset[f]; j < mesh->adj_matrix_offset[f + 1]; j++)
    {
      const auto& conn = mesh->conns[mesh->adj_matrix[j]];
      if (conn.type == mesh::FRAC_FRAC)
      {
        const index_t kc = mesh->adj_matrix_cols[j];
        if (kc != f && kc >= frac_range.first && kc < frac_range.second) nbrs.push_back(kc);
      }
    }

    auto& g = u_grads[f];
    // no in-fault neighbours (isolated fault cell): fall back to piecewise-constant (zero gradient)
    if (nbrs.empty())
    {
      g = ApproximationType<MODE>(ND * ND, 1);
      g.stencil.assign(1, f);
      g.a.values = 0.0; g.rhs.values = 0.0;
      continue;
    }

    const auto& cf = mesh->centroids[f];
    Matrix M(ND, ND); M.values = 0.0;
    std::vector<Matrix> d(nbrs.size(), Matrix(ND, 1));
    value_t scale = 0.0;
    for (size_t kk = 0; kk < nbrs.size(); kk++)
    {
      const auto& ck = mesh->centroids[nbrs[kk]];
      for (uint8_t r = 0; r < ND; r++) d[kk].values[r] = (ck - cf).values[r];
      M = M + d[kk] * d[kk].transpose();
      scale += (d[kk].transpose() * d[kk]).values[0];
    }
    M = M + (scale / nbrs.size()) * (nrm * nrm.transpose());  // fill the fault-normal null space
    if (!M.inv())
    {
      g = ApproximationType<MODE>(ND * ND, 1);
      g.stencil.assign(1, f); g.a.values = 0.0; g.rhs.values = 0.0;
      continue;
    }

    std::vector<index_t> st; st.reserve(nbrs.size() + 1);
    st.push_back(f);
    for (auto kc : nbrs) st.push_back(kc);

    g = ApproximationType<MODE>(ND * ND, static_cast<index_t>(st.size()));
    g.a.values = 0.0; g.rhs.values = 0.0;
    g.stencil = st;

    // grad[a][b] = sum_k (M^{-1} d_k)[b] * (u_k[a] - u_f[a])  -> row a*ND+b, columns u_a of k and f
    for (size_t kk = 0; kk < nbrs.size(); kk++)
    {
      Matrix coef = M * d[kk];  // ND x 1
      const index_t idk = static_cast<index_t>(kk + 1);  // f is stencil index 0
      for (uint8_t a = 0; a < ND; a++)
        for (uint8_t b = 0; b < ND; b++)
        {
          const index_t row = a * ND + b;
          g.a(row, NU * idk + a) += coef.values[b];
          g.a(row, NU * 0   + a) -= coef.values[b];
        }
    }
    g.sort();  // sorted stencil required for merging
  }
}

template <MechDiscretizerMode MODE>
void MechDiscretizer<MODE>::keep_same_stencil_gradients()
{
  const index_t n_cells_to_process = mesh->region_ranges.at(mesh::FRACTURE).second;

  // every iteration touches only p_grads[cell_id] / u_grads[cell_id]
#pragma omp parallel
  {
  index_t i, j;
  std::vector<index_t> new_stencil;
  new_stencil.reserve(MAX_STENCIL);

  // express a pressure or temperature gradient over the union of its stencil and that of the
  // displacement gradient: the flux assembly indexes all of them with the same stencil positions
  auto align_stencil = [&](auto& grad, const ApproximationType<MODE>& u_grad)
  {
	if (grad.stencil == u_grad.stencil) return;

	new_stencil.clear();
	merge_stencils(u_grad.stencil, grad.stencil, new_stencil);
	Matrix new_a(ND, new_stencil.size());

	for (i = 0, j = 0; i < grad.stencil.size(); i++)
	{
	  while (new_stencil[j] != grad.stencil[i]) { j++; }

	  for (uint8_t row = 0; row < ND; row++)
		new_a(row, j) = grad.a(row, i);
	}

	grad.a = new_a;
	grad.stencil = new_stencil;
  };

#pragma omp for schedule(dynamic, 64)
  for (index_t cell_id = 0; cell_id < n_cells_to_process; cell_id++)
  {
	// fracture cells have no displacement gradients (gap is piecewise-constant, contact
	// mechanics provides their momentum equations) - nothing to align
	if (cell_id >= mesh->region_ranges.at(mesh::MATRIX).second) continue;

	auto& u_grad = u_grads[cell_id];
	auto& p_grad = p_grads[cell_id];

	// fault-adjacent matrix cells: pressure and temperature gradients may involve fracture cells
	// which displacement gradients do not - expand the others with zero columns to the union
	align_stencil(p_grad, u_grad);
	expand_to_stencil(u_grad, p_grad.stencil);

	if constexpr (MODE == THERMOPOROELASTIC)
	{
	  auto& t_grad = t_grads[cell_id];
	  align_stencil(t_grad, u_grad);
	  expand_to_stencil(u_grad, t_grad.stencil);
	  expand_to_stencil(p_grad, t_grad.stencil);
	  assert(t_grad.stencil == u_grad.stencil);
	}

	assert(p_grad.stencil == u_grad.stencil);
  }
  } // end of omp parallel
}

template <MechDiscretizerMode MODE>
void MechDiscretizer<MODE>::calc_interface_approximations()
{
  bool with_thermal = false;
  if constexpr (MODE == THERMOPOROELASTIC)
	with_thermal = true;

  // clear previous approximations
  cell_m.clear();				cell_p.clear();
  flux_stencil.clear();			flux_offset.clear();
  hooke.clear();				hooke_rhs.clear();
  biot_traction.clear();		biot_traction_rhs.clear();
  biot_vol_strain.clear();		biot_vol_strain_rhs.clear();
  darcy.clear();				darcy_rhs.clear();
  fick.clear();					fick_rhs.clear();
  fourier.clear();
  thermal_traction.clear();

  // compute maximal stencil from the mesh for memory allocation below
  index_t max_grad_stencil = 0;
  for (index_t i = 0; i < static_cast<index_t>(u_grads.size()); i++)
	max_grad_stencil = std::max<index_t>(max_grad_stencil, static_cast<index_t>(u_grads[i].stencil.size()));
  const index_t est_stencil = std::min<index_t>(std::max<index_t>(2 * max_grad_stencil, 1), MAX_STENCIL);
  cout << "Stencil reserve: cells " << u_grads.size()
	   << " (matrix " << mesh->region_ranges.at(mesh::MATRIX).second << ")"
	   << ", max gradient stencil " << static_cast<int>(max_grad_stencil)
	   << ", reserving for " << static_cast<int>(est_stencil)
	   << " of MAX_STENCIL " << static_cast<int>(MAX_STENCIL) << endl;

  // reserve memory
  cell_m.reserve(mesh->adj_matrix.size());
  cell_p.reserve(mesh->adj_matrix.size());
  flux_stencil.reserve(mesh->adj_matrix.size() * est_stencil);
  flux_offset.reserve(mesh->adj_matrix.size() + 1);

  hooke.reserve(mesh->adj_matrix.size() * ND * n_unknowns * est_stencil);
  hooke_rhs.reserve(mesh->adj_matrix.size() * ND);

  biot_traction.reserve(mesh->adj_matrix.size() * ND * est_stencil);
  biot_traction_rhs.reserve(mesh->adj_matrix.size() * ND);

  biot_vol_strain.reserve(mesh->adj_matrix.size() * n_unknowns * est_stencil);
  biot_vol_strain.reserve(mesh->adj_matrix.size());

  darcy.reserve(mesh->adj_matrix.size() * est_stencil);
  darcy_rhs.reserve(mesh->adj_matrix.size());

  fick.reserve(mesh->adj_matrix.size() * est_stencil);
  fick_rhs.reserve(mesh->adj_matrix.size());

  fourier.reserve(mesh->adj_matrix.size() * est_stencil);

  thermal_traction.reserve(mesh->adj_matrix.size() * ND * est_stencil);

  steady_clock::time_point t1, t2;
  t1 = steady_clock::now();

  // enumerate connections to be processed, in output order
  struct ConnTask { index_t cell_id1, cell_id2, conn_idx, face_id; };
  std::vector<ConnTask> conn_tasks;
  conn_tasks.reserve(mesh->adj_matrix.size());
  const index_t n_matrix_cells = mesh->region_ranges.at(mesh::MATRIX).second;
  for (index_t i = 0; i < n_matrix_cells; i++)
  {
	// loop through connections of particular element
	for (index_t j = mesh->adj_matrix_offset[i], conn_id = 0; j < mesh->adj_matrix_offset[i + 1]; j++, conn_id++)
	{
	  const auto& conn = mesh->conns[mesh->adj_matrix[j]];
	  if (conn.type == mesh::MAT_MAT || conn.type == mesh::MAT_BOUND || conn.type == mesh::MAT_FRAC || conn.type == mesh::FRAC_MAT)
		conn_tasks.push_back({ i, mesh->adj_matrix_cols[j], mesh->adj_matrix[j], conn_id });
	}
  }

  // approximations of different connections are independent: compute them in parallel
  // (chunked to bound memory), then write them out serially in the original connection order
  const index_t n_tasks = static_cast<index_t>(conn_tasks.size());
  const index_t chunk_size = 4096;
  std::vector<MechApproximation<MODE>> chunk_fluxes(static_cast<size_t>(std::min(chunk_size, std::max(n_tasks, index_t(1)))),
													MechApproximation<MODE>(MAX_STENCIL));

  // fault crossing (MAT_FRAC / FRAC_MAT seen from matrix cell cell_id1) emits two connections:
  // (a) the across-fault traction connection with the gap (fracture cell) in its stencil and
  // (b) the matrix->fault fluid flow connection with the Biot u*n term. It writes into the shared
  // mech_fluxes scratch, so it is called only from the serial write-out loop.
  auto emit_fault_crossing = [&](const mesh::Connection& conn, const index_t cell_id1, const index_t conn_id)
  {
	const value_t sign = (conn.elem_id1 == cell_id1) ? 1.0 : -1.0;

	const auto& info = fault_info[cell_id1].at(conn_id);
	const index_t f = info.frac_id;
	const index_t m2 = info.m2;

	// 1) across-fault traction connection (cell_id1 -> m2), both-sided average
	ApproximationType<MODE> h1(ND, MAX_STENCIL), h2(ND, MAX_STENCIL);
	LinearApproximation<Pvar> b1(ND, 1), b2(ND, 1);
	calc_contact_traction_mech(cell_id1, conn_id, h1, b1);
	calc_contact_traction_mech(m2, info.conn_id2, h2, b2);

	auto& flux = mech_fluxes[0];
	flux.hooke = merge(h1 * 0.5, h2, -0.5);
	flux.biot_traction = b1;

	std::vector<index_t> st_union;
	merge_stencils(flux.hooke.stencil, flux.biot_traction.stencil, st_union);
	expand_to_stencil(flux.hooke, st_union);
	expand_to_stencil(flux.biot_traction, st_union);
	// zero flow parts on the same stencil (flow goes through the matrix->fault connection)
	flux.vol_strain = ApproximationType<MODE>(1, static_cast<index_t>(st_union.size()));
	flux.vol_strain.stencil = st_union;
	flux.flow.darcy = LinearApproximation<Pvar>(1, static_cast<index_t>(st_union.size()));
	flux.flow.darcy.stencil = st_union;
	flux.flow.fick = LinearApproximation<Pvar>(1, static_cast<index_t>(st_union.size()));
	flux.flow.fick.stencil = st_union;

	if constexpr (MODE == THERMOPOROELASTIC) {
		// no heat flux / thermal traction on the traction connection (heat crosses via the
		// matrix->fault flow connection); zeroed but sized on the same stencil
		flux.flow.fourier = LinearApproximation<Tvar>(1, static_cast<index_t>(st_union.size()));
		flux.flow.fourier.stencil = st_union;
		flux.thermal_traction = LinearApproximation<Tvar>(ND, static_cast<index_t>(st_union.size()));
		flux.thermal_traction.stencil = st_union;
	}
	flux.hooke.a.values *= conn.area;
	flux.hooke.rhs.values *= conn.area;
	flux.biot_traction.a.values *= conn.area;
	flux.biot_traction.rhs.values *= conn.area;

	cell_m.push_back(cell_id1);
	cell_p.push_back(m2);
	write_trans_mech(flux);
	flux_offset.push_back(static_cast<index_t>(flux_stencil.size()));

	// 2) matrix -> fault fluid flow connection (continuous pressure) with Biot u*n term
	auto& flux2 = mech_fluxes[1];
	flux2.flow = FlowHeatApproximation(MAX_STENCIL);
	calc_matrix_matrix(conn, flux2.flow);
	ApproximationType<MODE> vs(1, MAX_STENCIL);
	calc_fault_vol_strain_mech(cell_id1, conn_id, vs);
	flux2.vol_strain = vs;

	std::vector<index_t> st_union2;
	merge_stencils(flux2.flow.darcy.stencil, flux2.vol_strain.stencil, st_union2);
	expand_to_stencil(flux2.flow.darcy, st_union2);
	expand_to_stencil(flux2.flow.fick, st_union2);
	expand_to_stencil(flux2.vol_strain, st_union2);
	flux2.hooke = ApproximationType<MODE>(ND, static_cast<index_t>(st_union2.size()));
	flux2.hooke.stencil = st_union2;
	flux2.biot_traction = LinearApproximation<Pvar>(ND, static_cast<index_t>(st_union2.size()));
	flux2.biot_traction.stencil = st_union2;
	if constexpr (MODE == THERMOPOROELASTIC) {
		// two-point conductive heat flux across the fault (matrix<->fault); constrains the fault
		// temperature so its energy row is non-singular. Thermal traction (thermal stress) is zero.
		flux2.flow.fourier = LinearApproximation<Tvar>(1, static_cast<index_t>(st_union2.size()));
		flux2.flow.fourier.stencil = st_union2;
		calc_fault_fourier_twopoint(conn, st_union2, flux2.flow.fourier);
		flux2.flow.fourier.a.values *= sign * conn.area;
		flux2.thermal_traction = LinearApproximation<Tvar>(ND, static_cast<index_t>(st_union2.size()));
		flux2.thermal_traction.stencil = st_union2;
	}

	flux2.flow.darcy.a.values *= sign * conn.area;
	flux2.flow.darcy.rhs.values *= sign * conn.area;
	flux2.flow.fick.a.values *= sign * conn.area;
	flux2.flow.fick.rhs.values *= sign * conn.area;
	flux2.vol_strain.a.values *= conn.area;
	flux2.vol_strain.rhs.values *= conn.area;

	cell_m.push_back(cell_id1);
	cell_p.push_back(f);
	write_trans_mech(flux2);
	flux_offset.push_back(static_cast<index_t>(flux_stencil.size()));
  };

  flux_offset.push_back(0);
  for (index_t chunk_start = 0; chunk_start < n_tasks; chunk_start += chunk_size)
  {
	const index_t chunk_end = std::min(chunk_start + chunk_size, n_tasks);

#pragma omp parallel for schedule(dynamic, 8)
	for (index_t k = chunk_start; k < chunk_end; k++)
	{
	  const auto& task = conn_tasks[k];
	  const auto& conn = mesh->conns[task.conn_idx];
	  // fault crossings are assembled in the serial write-out below
	  if (conn.type == mesh::MAT_FRAC || conn.type == mesh::FRAC_MAT) continue;

	  auto& flux = chunk_fluxes[k - chunk_start];
	  // the connection stores only one-side normal, so need to use a sign
	  // the normal for the elem_id1 points outside the cell
	  const value_t sign = (conn.elem_id1 == task.cell_id1) ? 1.0 : -1.0;

	  if (conn.type == mesh::MAT_MAT)
	  {
		// assemble approximations
		calc_matrix_matrix_mech(conn, flux, task.cell_id1, task.face_id); //!
		calc_matrix_matrix(conn, flux.flow, with_thermal);

		// multiply matrix by area
		flux.hooke.a.values *= conn.area;
		flux.biot_traction.a.values *= conn.area;
		flux.vol_strain.a.values *= conn.area;
		flux.flow.darcy.a.values *= sign * conn.area;
		flux.flow.fick.a.values *= sign * conn.area;
		flux.flow.fourier.a.values *= sign * conn.area;
		flux.thermal_traction.a.values *= conn.area;
		// multiply rhs by area
		flux.hooke.rhs.values *= conn.area;
		flux.biot_traction.rhs.values *= conn.area;
		flux.vol_strain.rhs.values *= conn.area;
		flux.flow.darcy.rhs.values *= sign * conn.area;
		flux.flow.fick.rhs.values *= sign * conn.area;
		flux.flow.fourier.rhs.values *= sign * conn.area;
		flux.thermal_traction.rhs.values *= conn.area;
	  }
	  else // mesh::MAT_BOUND
	  {
		// assemble approximations
		calc_matrix_boundary_mech(conn, flux, task.face_id);
		calc_matrix_boundary(conn, flux.flow, with_thermal);

		// multiply matrix by area
		flux.hooke.a.values *= conn.area;
		flux.biot_traction.a.values *= conn.area;
		flux.vol_strain.a.values *= conn.area;
		flux.flow.darcy.a.values *= conn.area;
		flux.flow.fick.a.values *= conn.area;
		flux.flow.fourier.a.values *= conn.area;
		flux.thermal_traction.a.values *= conn.area;
		// multiply rhs by area
		flux.hooke.rhs.values *= conn.area;
		flux.biot_traction.rhs.values *= conn.area;
		flux.vol_strain.rhs.values *= conn.area;
		flux.flow.darcy.rhs.values *= conn.area;
		flux.flow.fick.rhs.values *= conn.area;
		flux.flow.fourier.rhs.values *= conn.area;
		flux.thermal_traction.rhs.values *= conn.area;
	  }
	}

	// serial write-out keeps the output arrays identical to the sequential version
	for (index_t k = chunk_start; k < chunk_end; k++)
	{
	  const auto& task = conn_tasks[k];
	  const auto& conn = mesh->conns[task.conn_idx];
	  if (conn.type == mesh::MAT_FRAC || conn.type == mesh::FRAC_MAT)
	  {
		emit_fault_crossing(conn, task.cell_id1, task.face_id);
		continue;
	  }

	  cell_m.push_back(conn_tasks[k].cell_id1);
	  cell_p.push_back(conn_tasks[k].cell_id2);
	  write_trans_mech(chunk_fluxes[k - chunk_start]);

	  // offset
	  flux_offset.push_back(static_cast<index_t>(flux_stencil.size()));
	}
  }

  // loop through fracture elements (contact mechanics): FRAC_FRAC flow along the fault first,
  // then the two fracture->matrix connections LAST - conn_mesh derives contact_cell_ids
  // from the last two connections of each fracture cell
  {
	const auto& frac_range = mesh->region_ranges.at(mesh::FRACTURE);
	value_t sign;
	index_t cell_id1, cell_id2;
	for (index_t i = frac_range.first; i < frac_range.second; i++)
	{
	  cell_id1 = i;

	  // pass 1: fracture-fracture flow
	  for (index_t j = mesh->adj_matrix_offset[i]; j < mesh->adj_matrix_offset[i + 1]; j++)
	  {
		const auto& conn = mesh->conns[mesh->adj_matrix[j]];
		if (conn.type != mesh::FRAC_FRAC) continue;
		cell_id2 = mesh->adj_matrix_cols[j];
		sign = (conn.elem_id1 == cell_id1) ? 1.0 : -1.0;

		auto& flux = mech_fluxes[0];
		flux.flow = FlowHeatApproximation(2);
		calc_fault_fault(conn, flux.flow);

		const std::vector<index_t> st = flux.flow.darcy.stencil;
		flux.flow.fick = LinearApproximation<Pvar>(1, static_cast<index_t>(st.size()));
		flux.flow.fick.stencil = st;
		if constexpr (MODE == THERMOPOROELASTIC) {
			flux.flow.fourier = LinearApproximation<Tvar>(1, static_cast<index_t>(st.size()));
			flux.flow.fourier.stencil = st;
			calc_fault_fourier_twopoint(conn, st, flux.flow.fourier);
			flux.flow.fourier.a.values *= sign * conn.area;
			flux.thermal_traction = LinearApproximation<Tvar>(ND, static_cast<index_t>(st.size()));
			flux.thermal_traction.stencil = st;
		}
		flux.hooke = ApproximationType<MODE>(ND, static_cast<index_t>(st.size()));
		flux.hooke.stencil = st;
		flux.biot_traction = LinearApproximation<Pvar>(ND, static_cast<index_t>(st.size()));
		flux.biot_traction.stencil = st;
		flux.vol_strain = ApproximationType<MODE>(1, static_cast<index_t>(st.size()));
		flux.vol_strain.stencil = st;

		flux.flow.darcy.a.values *= sign * conn.area;
		flux.flow.darcy.rhs.values *= sign * conn.area;

		cell_m.push_back(cell_id1);
		cell_p.push_back(cell_id2);
		write_trans_mech(flux);
		flux_offset.push_back(static_cast<index_t>(flux_stencil.size()));
	  }

	  // pass 2: fracture-matrix connections (must be the last two of this cell's row)
	  for (index_t j = mesh->adj_matrix_offset[i]; j < mesh->adj_matrix_offset[i + 1]; j++)
	  {
		const auto& conn = mesh->conns[mesh->adj_matrix[j]];
		if (conn.type != mesh::FRAC_MAT && conn.type != mesh::MAT_FRAC) continue;
		cell_id2 = mesh->adj_matrix_cols[j]; // the matrix cell
		sign = (conn.elem_id1 == cell_id1) ? 1.0 : -1.0;

		// local connection index of the matrix cell towards this fracture cell
		index_t m_conn_id = -1, cnt = 0;
		for (index_t k = mesh->adj_matrix_offset[cell_id2]; k < mesh->adj_matrix_offset[cell_id2 + 1]; k++, cnt++)
		{
		  if (mesh->adj_matrix_cols[k] == cell_id1) { m_conn_id = cnt; break; }
		}
		assert(m_conn_id >= 0);

		auto& flux = mech_fluxes[0];
		flux.flow = FlowHeatApproximation(MAX_STENCIL);
		calc_matrix_matrix(conn, flux.flow); // insulating fault: fourier zeroed below (not from calc_matrix_matrix)
		ApproximationType<MODE> vs(1, MAX_STENCIL);
		calc_fault_vol_strain_mech(cell_id2, m_conn_id, vs);
		flux.vol_strain = vs * (-1.0); // reverse of the matrix->fault Biot u*n term

		std::vector<index_t> st_union;
		merge_stencils(flux.flow.darcy.stencil, flux.vol_strain.stencil, st_union);
		expand_to_stencil(flux.flow.darcy, st_union);
		expand_to_stencil(flux.flow.fick, st_union);
		expand_to_stencil(flux.vol_strain, st_union);
		flux.hooke = ApproximationType<MODE>(ND, static_cast<index_t>(st_union.size()));
		flux.hooke.stencil = st_union;
		flux.biot_traction = LinearApproximation<Pvar>(ND, static_cast<index_t>(st_union.size()));
		flux.biot_traction.stencil = st_union;
		if constexpr (MODE == THERMOPOROELASTIC) {
			// two-point conductive heat flux across the fault (fault<->matrix)
			flux.flow.fourier = LinearApproximation<Tvar>(1, static_cast<index_t>(st_union.size()));
			flux.flow.fourier.stencil = st_union;
			calc_fault_fourier_twopoint(conn, st_union, flux.flow.fourier);
			flux.flow.fourier.a.values *= sign * conn.area;
			flux.thermal_traction = LinearApproximation<Tvar>(ND, static_cast<index_t>(st_union.size()));
			flux.thermal_traction.stencil = st_union;
		}

		flux.flow.darcy.a.values *= sign * conn.area;
		flux.flow.darcy.rhs.values *= sign * conn.area;
		flux.flow.fick.a.values *= sign * conn.area;
		flux.flow.fick.rhs.values *= sign * conn.area;
		flux.vol_strain.a.values *= conn.area;
		flux.vol_strain.rhs.values *= conn.area;

		cell_m.push_back(cell_id1);
		cell_p.push_back(cell_id2);
		write_trans_mech(flux);
		flux_offset.push_back(static_cast<index_t>(flux_stencil.size()));
	  }
	}
  }

  t2 = steady_clock::now();
  cout << "Find MPFA-MPSA trans: \t" << duration_cast<std::chrono::milliseconds>(t2 - t1).count() << "\t[ms]" << endl;

  check_displacement_diagonal();
}

template <MechDiscretizerMode MODE>
index_t MechDiscretizer<MODE>::check_displacement_diagonal(bool verbose)
{
  // The U-U diagonal block of matrix cell i in the engine Jacobian is the sum of the hooke blocks of the displacement
  // of i over the fluxes of i (engine_super_elastic_cpu: Jac += hooke). AMG-based preconditioners such as FS-CPR
  // can diverge where it is not positive definite, so flag such cells.
  u_diag_nonpositive_cells.clear();
  u_diag_indefinite_cells.clear();
  // nothing to check without a mesh and a consistent displacement discretization (e.g. before calc_interface_approximations())
  if (!mesh || cell_m.empty() || flux_offset.size() != cell_m.size() + 1 || hooke.size() != (size_t)ND * n_unknowns * flux_stencil.size())
  {
	if (verbose) cout << "Displacement diagonal check skipped: no consistent displacement discretization available" << endl;
	return -1;
  }

  steady_clock::time_point t1, t2;
  t1 = steady_clock::now();

  const index_t n_matrix = mesh->region_ranges.at(mesh::MATRIX).second;
  const size_t block_size = ND * n_unknowns; // row-major ND x n_unknowns hooke block per stencil entry, displacements first
  vector<value_t> diag(ND * ND * n_matrix, 0.0);
  for (size_t f = 0; f < cell_m.size(); f++)
  {
	const index_t i = cell_m[f];
	if (i >= n_matrix) continue;
	// stencils are sorted (merged sorted gradient stencils); an all-zero block of the own cell is not stored
	const auto first = flux_stencil.begin() + flux_offset[f], last = flux_stencil.begin() + flux_offset[f + 1];
	const auto it = std::lower_bound(first, last, i);
	if (it == last || *it != i) continue;
	const value_t* h = &hooke[block_size * (it - flux_stencil.begin())];
	for (uint8_t r = 0; r < ND; r++)
	  for (uint8_t c = 0; c < ND; c++)
		diag[ND * ND * i + ND * r + c] += h[n_unknowns * r + c];
  }

  for (index_t i = 0; i < n_matrix; i++)
  {
	// symmetric part S = (D + D^T) / 2 is positive definite iff its leading principal minors are positive (Sylvester);
	// a block with a non-finite entry is flagged in both lists (the negated comparisons alone would pass +Inf)
	const value_t* d = &diag[ND * ND * i];
	const bool finite = std::all_of(d, d + ND * ND, [](const value_t v) { return std::isfinite(v); });
	const value_t s00 = d[0], s11 = d[4], s22 = d[8];
	const value_t s01 = 0.5 * (d[1] + d[3]), s02 = 0.5 * (d[2] + d[6]), s12 = 0.5 * (d[5] + d[7]);
	const value_t m2 = s00 * s11 - s01 * s01;
	const value_t m3 = s00 * (s11 * s22 - s12 * s12) - s01 * (s01 * s22 - s12 * s02) + s02 * (s01 * s12 - s11 * s02);
	if (!(finite && s00 > 0.0 && s11 > 0.0 && s22 > 0.0)) u_diag_nonpositive_cells.push_back(i);
	if (!(finite && s00 > 0.0 && m2 > 0.0 && m3 > 0.0)) u_diag_indefinite_cells.push_back(i);
  }

  t2 = steady_clock::now();
  if (verbose)
  {
	cout << "Displacement diagonal check: " << u_diag_nonpositive_cells.size() << " of " << n_matrix << " cells with a non-positive diagonal, "
	  << u_diag_indefinite_cells.size() << " with an indefinite 3x3 block:\t" << duration_cast<std::chrono::milliseconds>(t2 - t1).count() << "\t[ms]" << endl;
	const auto& bad = u_diag_indefinite_cells.empty() ? u_diag_nonpositive_cells : u_diag_indefinite_cells;
	if (!bad.empty())
	{
	  cout << "WARNING: the displacement block is not positive definite in cells";
	  for (size_t k = 0; k < std::min(bad.size(), size_t(10)); k++) cout << " " << bad[k];
	  cout << (bad.size() > 10 ? " ..." : "") << "; AMG-based preconditioners such as FS-CPR can diverge on it" << endl;
	}
  }
  return static_cast<index_t>(u_diag_indefinite_cells.size());
}

template <MechDiscretizerMode MODE>
void MechDiscretizer<MODE>::calc_matrix_matrix_mech(const mesh::Connection& conn,
	MechApproximation<MODE>& flux,
	index_t cell_id,
	index_t conn_id)
{
	Matrix n(ND, 1), det(ND, ND), coef1(ND, ND), coef2(ND, ND), bcoef1(ND, 1), bcoef2(ND, 1), B1n(ND, 1), B2n(ND, 1), T(ND, ND);
	Matrix grad_coef(ND, ND * ND), u_beta_grad_coef(ND, ND * ND), K1n(ND, 1), K2n(ND, 1), gam1(ND, 1), gam2(ND, 1);
	Matrix conn_c(ND, 1), face_unknown_coef(1, ND), biot_grad_coef(ND, ND), mat_diff1(1, ND), mat_diff2(1, ND);
	Vector3 diff1, diff2;
	size_t id1, id2;
	value_t lam1, lam2, det_lam;
	index_t cur_cell_id;
	std::pair<bool, size_t> res1, res2;
	Matrix A1n(ND, 1), A2n(ND, 1), C1n(ND, 1), C2n(ND, 1), gam1_thermal(ND, 1), gam2_thermal(ND, 1), face_unknown_coef_thermal(1, ND);
	value_t lam1_thermal, lam2_thermal, det_lam_thermal;

	const index_t cell_id1 = cell_id;
	const index_t cell_id2 = cell_id1 == conn.elem_id1 ? conn.elem_id2 : conn.elem_id1;

	const auto& x1 = mesh->centroids[cell_id1]; // cell center of cell_id1
	const auto& x2 = mesh->centroids[cell_id2]; // cell center of cell_id2
	conn_c.values = std::valarray<value_t>(conn.c.values.data(), ND);
	bool res;

	// normal vector
	copy_n(std::begin(conn.n.values), ND, std::begin(n.values));
	if (dot(conn.c - x1, conn.n) < 0.0) n.values *= -1.0;

	// gradient in the elastic traction term
	const auto& cur = inner[cell_id1][conn_id];
	det = cur.r1 * cur.T2 + cur.r2 * cur.T1;
	res = det.inv();
	if (!res)
	{
		cout << "Inversion failed!\n";	exit(-1);
	}
	T = cur.T1 * det * cur.T2;
	coef1 = cur.r1 * cur.T2 * det;
	coef2 = cur.r2 * cur.T1 * det;
	const auto& u_grad1 = u_grads[cell_id1];
	const auto& u_grad2 = u_grads[cell_id2];
	flux.hooke = (T * make_block_diagonal((cur.y2 - cur.y1).transpose(), ND) -
		coef1 * cur.G1 - coef2 * cur.G2) * (u_grad1 + u_grad2) / 2.0;

	// gradient for the biot contribution to traction
	B1n = biots[cell_id1] * n;
	B2n = biots[cell_id2] * n;
	K1n = DARCY_CONSTANT * perms[cell_id1] * n;
	K2n = DARCY_CONSTANT * perms[cell_id2] * n;
	lam1 = (n.transpose() * K1n).values[0];
	lam2 = (n.transpose() * K2n).values[0];
	gam1 = K1n - lam1 * n;
	gam2 = K2n - lam2 * n;
	det_lam = 1.0 / (cur.r1 * lam2 + cur.r2 * lam1);
	face_unknown_coef = det_lam * (cur.r2 * lam1 * (conn_c - cur.y1).transpose() +
		cur.r1 * lam2 * (conn_c - cur.y2).transpose() +
		cur.r1 * cur.r2 * (gam2 - gam1).transpose());
	const auto& p_grad1 = p_grads[cell_id1];
	const auto& p_grad2 = p_grads[cell_id2];
	LinearApproximation<Pvar> p_beta = face_unknown_coef * (p_grad1 + p_grad2) / 2.0;

	// gradient for the biot contribution to fluid flow
	mat_diff1.values = (conn_c - cur.y1).values;
	mat_diff2.values = (conn_c - cur.y2).values;
	u_beta_grad_coef = det * (cur.r1 * cur.r2 * (cur.G2 - cur.G1) +
		cur.r2 * cur.T1 * make_block_diagonal(mat_diff1, ND) +
		cur.r1 * cur.T2 * make_block_diagonal(mat_diff2, ND));
	ApproximationType<MODE> u_beta = u_beta_grad_coef * (u_grad1 + u_grad2) / 2.0;

	res1 = findInVector(flux.hooke.stencil, cell_id1);
	if (res1.first) { id1 = res1.second; }
	else { printf("Gradient within %d cell does not depend on its value!\n", cell_id1);	exit(-1); }
	flux.hooke.a(n_unknowns * id1, { (size_t)flux.hooke.a.M, ND }, { (size_t)flux.hooke.a.N, 1 }) += T.values;
	p_beta.a(0, id1) += det_lam * cur.r2 * lam1; // need same stencil for pressure and displacement gradients
	u_beta.a(id1 * n_unknowns, { ND, ND }, { (size_t)u_beta.a.N, 1 }) += cur.r2 * (det * cur.T1).values;

	res2 = findInVector(flux.hooke.stencil, cell_id2);
	if (res2.first) { id2 = res2.second; }
	else { printf("Gradient within %d cell does not depend on its value!\n", cell_id2);	exit(-1); }
	flux.hooke.a(n_unknowns * id2, { (size_t)flux.hooke.a.M, ND }, { (size_t)flux.hooke.a.N, 1 }) -= T.values;
	p_beta.a(0, id2) += det_lam * cur.r1 * lam2; // need same stencil for pressure and displacement gradients
	u_beta.a(id2 * n_unknowns, { ND, ND }, { (size_t)u_beta.a.N, 1 }) += cur.r1 * (det * cur.T2).values;

	p_beta.rhs += det_lam * cur.r1 * cur.r2 * grav_vec * (K1n - K2n); // p_beta assembled

	flux.hooke += coef2 * (B2n - B1n) * p_beta; // Hooke's term assembled

	flux.biot_traction = B1n * p_beta; // Biot's term in traction assembled

	// traction continuity with different Biot coefficients on the two sides adds a pressure
	// term to the face displacement: u_beta = det * (r2 T1 u1 + r1 T2 u2 + r1 r2 (B1n - B2n) p_beta);
	// it vanishes for equal coefficients and is the counterpart of the coef2 term in Hooke's flux.
	// The single interface pressure p_beta (Eq. 38 in Novikov et al., JCP 2025) is used on both sides, as in the
	// coupled local problem (thesis Eq. 3.36, pm_discretizer), so u_beta does not depend on the side it is built
	// from and matches the traction above; Eq. (49) of the paper writes single-sided p_beta1, p_beta2 instead
	u_beta += cur.r1 * cur.r2 * det * (B1n - B2n) * p_beta;

	if constexpr (MODE == THERMOPOROELASTIC) {
		//compute t_beta see (A.11)
		A1n = th_exps[cell_id1] * n;
		A2n = th_exps[cell_id2] * n;
		C1n = heat_conductions[cell_id1] * n;// TODO units
		C2n = heat_conductions[cell_id2] * n;
		lam1_thermal = (n.transpose() * C1n).values[0];
		lam2_thermal = (n.transpose() * C2n).values[0];
		gam1_thermal = C1n - lam1_thermal * n;
		gam2_thermal = C2n - lam2_thermal * n;
		det_lam_thermal = 1.0 / (cur.r1 * lam2_thermal + cur.r2 * lam1_thermal);
		face_unknown_coef_thermal = det_lam_thermal * (cur.r2 * lam1_thermal * (conn_c - cur.y1).transpose() +
			cur.r1 * lam2_thermal * (conn_c - cur.y2).transpose() +
			cur.r1 * cur.r2 * (gam2_thermal - gam1_thermal).transpose());
		const auto& t_grad1 = t_grads[cell_id1];
		const auto& t_grad2 = t_grads[cell_id2];
		LinearApproximation<Tvar> t_beta = face_unknown_coef_thermal * (t_grad1 + t_grad2) / 2.0;
		t_beta.a(0, id1) += det_lam_thermal * cur.r2 * lam1_thermal; // need same stencil for thermal and displacement gradients
		t_beta.a(0, id2) += det_lam_thermal * cur.r1 * lam2_thermal; // need same stencil for thermal and displacement gradients

		flux.thermal_traction = A1n * t_beta; // thermal term in traction assembled

		// thermal traction enters the traction continuity like the Biot term, so a jump in
		// thermal expansion adds the same kind of corrections to Hooke's flux and to u_beta
		flux.hooke += coef2 * (A2n - A1n) * t_beta;
		u_beta += cur.r1 * cur.r2 * det * (A1n - A2n) * t_beta;
	}

	// u_beta assembled
	flux.vol_strain = B1n.transpose() * u_beta;
	// flux.vol_strain.a(id1 * n_unknowns, { ND }, { 1 }) -= B1n.transpose().values; // Biot's term for fluid flow assembled
}

template <MechDiscretizerMode MODE>
void MechDiscretizer<MODE>::calc_contact_traction_mech(index_t cell_id, index_t conn_id,
	ApproximationType<MODE>& hooke_approx, LinearApproximation<Pvar>& biot_approx)
{
	// One-sided traction approximation at a fault face (mech analog of
	// pm_discretizer::calc_contact_flux_new with piecewise-constant gap)
	Matrix n(ND, 1), P(ND, ND), T1(ND, ND), T2(ND, ND), G1(ND, ND * ND), G2(ND, ND * ND);
	Matrix C1(ND * ND, ND * ND), C2(ND * ND, ND * ND), nblock(ND * ND, ND), nblock_t(ND, ND * ND), tblock(ND * ND, ND * ND);
	Matrix det(ND, ND), T(ND, ND), coef1(ND, ND), coef2(ND, ND), grad_coef(ND, ND * ND);
	Matrix y1(ND, 1), y2(ND, 1), B1n(ND, 1), B2n(ND, 1), Bfn(ND, 1);
	std::pair<bool, size_t> res1, res2;
	size_t id1, id2, idf;
	bool res;

	const index_t j = mesh->adj_matrix_offset[cell_id] + conn_id;
	const auto& conn = mesh->conns[mesh->adj_matrix[j]];
	const auto& info = fault_info[cell_id].at(conn_id);
	const index_t f = info.frac_id;
	const index_t m2 = info.m2;
	const auto& frac_range = mesh->region_ranges.at(mesh::FRACTURE);

	const auto& c1 = mesh->centroids[cell_id];
	const auto& c2 = mesh->centroids[m2];
	const auto& xf = mesh->centroids[f];

	// normal oriented from cell_id towards the fault (and m2)
	Vector3 n_vec = conn.n;
	if (dot(conn.c - c1, n_vec) < 0.0) n_vec = -n_vec;
	n.values = get_valarray_from_array(n_vec.values);
	P = I3 - linalg::outer_product(n, n.transpose());

	// stiffness decomposition wrt the fault normal
	C1 = W * stfs[cell_id] * W.transpose();
	C2 = W * stfs[m2] * W.transpose();
	nblock = make_block_diagonal(n, ND);
	nblock_t = make_block_diagonal(n.transpose(), ND);
	tblock = make_block_diagonal(P, ND);
	T1.values = (nblock_t * C1 * nblock).values;
	T2.values = (nblock_t * C2 * nblock).values;
	G1.values = (nblock_t * C1 * tblock).values;
	G2.values = (nblock_t * C2 * tblock).values;

	// geometry wrt the fault mid-plane
	const value_t r1 = dot(n_vec, xf - c1);
	const value_t r2 = dot(n_vec, c2 - xf);
	assert(r1 > 0.0 && r2 > 0.0);
	y1.values = std::valarray<value_t>((c1 + r1 * n_vec).values.data(), ND);
	y2.values = std::valarray<value_t>((c2 - r2 * n_vec).values.data(), ND);

	det = r1 * T2 + r2 * T1;
	res = det.inv();
	if (!res)
	{
		cout << "Inversion failed!\n";	exit(-1);
	}
	T = T1 * det * T2;
	coef1 = r1 * T2 * det;
	coef2 = r2 * T1 * det;

	// one-sided gradient part of the traction
	grad_coef = T * make_block_diagonal((y2 - y1).transpose(), ND) - coef1 * G1 - coef2 * G2;
	hooke_approx = grad_coef * u_grads[cell_id];

	// cell values of both matrix neighbours
	res1 = findInVector(hooke_approx.stencil, cell_id);
	if (res1.first) { id1 = res1.second; }
	else { printf("Gradient within %d cell does not depend on its value!\n", cell_id);	exit(-1); }
	hooke_approx.a(n_unknowns * id1, { (size_t)hooke_approx.a.M, ND }, { (size_t)hooke_approx.a.N, 1 }) += T.values;

	res2 = findInVector(hooke_approx.stencil, m2);
	if (res2.first) { id2 = res2.second; }
	else
	{
		id2 = hooke_approx.stencil.size();
		hooke_approx.stencil.push_back(m2);
		Matrix a_new(static_cast<index_t>(hooke_approx.a.M), static_cast<index_t>(hooke_approx.a.N) + n_unknowns);
		for (index_t row = 0; row < hooke_approx.a.M; row++)
			copy_n(std::begin(hooke_approx.a.values) + row * hooke_approx.a.N, hooke_approx.a.N, std::begin(a_new.values) + row * a_new.N);
		hooke_approx.a = a_new;
	}
	hooke_approx.a(n_unknowns * id2, { (size_t)hooke_approx.a.M, ND }, { (size_t)hooke_approx.a.N, 1 }) -= T.values;

	// gap (fracture cell displacement) + fault pressure entries
	const value_t sign = get_fault_sign(n, ref_contact_ids[f - frac_range.first]);
	res1 = findInVector(hooke_approx.stencil, f);
	if (res1.first) { idf = res1.second; }
	else
	{
		idf = hooke_approx.stencil.size();
		hooke_approx.stencil.push_back(f);
		Matrix a_new(static_cast<index_t>(hooke_approx.a.M), static_cast<index_t>(hooke_approx.a.N) + n_unknowns);
		for (index_t row = 0; row < hooke_approx.a.M; row++)
			copy_n(std::begin(hooke_approx.a.values) + row * hooke_approx.a.N, hooke_approx.a.N, std::begin(a_new.values) + row * a_new.N);
		hooke_approx.a = a_new;
	}
	B1n = biots[cell_id] * n;
	B2n = biots[m2] * n;
	hooke_approx.a(n_unknowns * idf, { (size_t)hooke_approx.a.M, ND }, { (size_t)hooke_approx.a.N, 1 }) += sign * T.values;
	hooke_approx.a(n_unknowns * idf + ND, { (size_t)hooke_approx.a.M, 1 }, { (size_t)hooke_approx.a.N, 1 }) += (coef2 * (B1n - B2n)).values;

	// Thermal term in the one-sided fault traction (fills the T column of the hooke block, offset ND+1).
	// The matrix carries thermal stress in a separate thermal_traction slot, but fracture cells never get
	// t_grads reconstructed, so here we use a two-point (flux-continuous) face temperature between the two
	// matrix neighbours (cell_id, m2) - the same harmonic weighting as calc_fault_fourier_twopoint - instead
	// of a full MPFA t_beta. This keeps the fault traction consistent with the matrix (flux += A1n*T_face)
	// and is read by the engine's hooke_forces loop (all NT columns) and by contact::merge_tractions_mech.
	if constexpr (MODE == THERMOPOROELASTIC)
	{
		const Matrix A1n = th_exps[cell_id] * n;         // ND x 1 : co-normal thermal expansion of this side
		const Matrix C1n = heat_conductions[cell_id] * n;
		const Matrix C2n = heat_conductions[m2] * n;
		const value_t lam1_t = (n.transpose() * C1n).values[0];
		const value_t lam2_t = (n.transpose() * C2n).values[0];
		const value_t d1_t = fabs(dot(n_vec, conn.c - c1));
		const value_t d2_t = fabs(dot(n_vec, c2 - conn.c));
		const value_t denom_t = lam1_t * d2_t + lam2_t * d1_t;
		if (denom_t > EQUALITY_TOLERANCE)
		{
			const value_t w1 = lam1_t * d2_t / denom_t;  // dT_face / dT[cell_id]
			const value_t w2 = lam2_t * d1_t / denom_t;  // dT_face / dT[m2]
			for (uint8_t d = 0; d < ND; d++)
			{
				hooke_approx.a.values[d * hooke_approx.a.N + n_unknowns * id1 + ND + 1] += A1n.values[d] * w1;
				hooke_approx.a.values[d * hooke_approx.a.N + n_unknowns * id2 + ND + 1] += A1n.values[d] * w2;
			}
		}
	}

	// Gap-gradient term (spatially-varying slip): the gap at the fault face is gap_f + grad_g*(c - x_f),
	// so the traction gains grad_coef*(reconstructed fault-cell gradient), coupling the fault cell to its
	// in-fault neighbours (mech analog of pm_discretizer::calc_contact_flux_new gap-gradient block).
	if (FRACTURE_GAP_GRADIENTS)
	{
	  Matrix cy2(ND, 1);
	  for (uint8_t k = 0; k < ND; k++) cy2.values[k] = conn.c.values[k] - y2.values[k];
	  Matrix frac_grad_coef(ND, ND * ND);
	  frac_grad_coef = (T * make_block_diagonal(cy2.transpose(), ND) + coef2 * G2) * (-sign);

	  const auto& fg = u_grads[f];
	  Matrix contrib = frac_grad_coef * fg.a;  // (ND x n_unknowns * fg.stencil)
	  for (size_t s = 0; s < fg.stencil.size(); s++)
	  {
		const index_t cellk = fg.stencil[s];
		std::pair<bool, size_t> rk = findInVector(hooke_approx.stencil, cellk);
		size_t idk;
		if (rk.first) { idk = rk.second; }
		else
		{
		  idk = hooke_approx.stencil.size();
		  hooke_approx.stencil.push_back(cellk);
		  Matrix a_new(static_cast<index_t>(hooke_approx.a.M), static_cast<index_t>(hooke_approx.a.N) + n_unknowns);
		  for (index_t row = 0; row < hooke_approx.a.M; row++)
			copy_n(std::begin(hooke_approx.a.values) + row * hooke_approx.a.N, hooke_approx.a.N, std::begin(a_new.values) + row * a_new.N);
		  hooke_approx.a = a_new;
		}
		for (uint8_t d = 0; d < ND; d++)
		  for (uint8_t v = 0; v < n_unknowns; v++)
			hooke_approx.a(d, n_unknowns * idk + v) += contrib(d, n_unknowns * s + v);
	  }
	}

	hooke_approx.sort(); // sorted stencil is required for merging with the opposite side

	// Biot term in traction: b_f * n * p_f (effective stress on the fault, fault pressure = fracture cell pressure)
	biot_approx = LinearApproximation<Pvar>(ND, 1);
	biot_approx.stencil.assign(1, f);
	Bfn = biots[f] * n;
	for (uint8_t d = 0; d < ND; d++)
		biot_approx.a(d, 0) = Bfn.values[d];
}

template <MechDiscretizerMode MODE>
void MechDiscretizer<MODE>::calc_fault_vol_strain_mech(index_t cell_id, index_t conn_id,
	ApproximationType<MODE>& vs_approx)
{
	// One-sided approximation of the Biot u*n term at a fault face for the mass balance
	// (mech analog of the flow-biot part of pm_discretizer::calc_contact_flux_new)
	Matrix n(ND, 1), P(ND, ND), T1(ND, ND), T2(ND, ND), G1(ND, ND * ND), G2(ND, ND * ND);
	Matrix C1(ND * ND, ND * ND), C2(ND * ND, ND * ND), nblock(ND * ND, ND), nblock_t(ND, ND * ND), tblock(ND * ND, ND * ND);
	Matrix det(ND, ND), coef_biot(1, ND), bgc(1, ND * ND), row_coef(1, ND);
	Matrix y1(ND, 1), y2(ND, 1), B1n(ND, 1), B2n(ND, 1), face_c(ND, 1);
	std::pair<bool, size_t> res1;
	size_t id1, id2, idf;
	bool res;

	const index_t j = mesh->adj_matrix_offset[cell_id] + conn_id;
	const auto& conn = mesh->conns[mesh->adj_matrix[j]];
	const auto& info = fault_info[cell_id].at(conn_id);
	const index_t f = info.frac_id;
	const index_t m2 = info.m2;
	const auto& frac_range = mesh->region_ranges.at(mesh::FRACTURE);

	const auto& c1 = mesh->centroids[cell_id];
	const auto& c2 = mesh->centroids[m2];
	const auto& xf = mesh->centroids[f];

	// normal oriented from cell_id towards the fault (and m2)
	Vector3 n_vec = conn.n;
	if (dot(conn.c - c1, n_vec) < 0.0) n_vec = -n_vec;
	n.values = get_valarray_from_array(n_vec.values);
	P = I3 - linalg::outer_product(n, n.transpose());

	// stiffness decomposition wrt the fault normal
	C1 = W * stfs[cell_id] * W.transpose();
	C2 = W * stfs[m2] * W.transpose();
	nblock = make_block_diagonal(n, ND);
	nblock_t = make_block_diagonal(n.transpose(), ND);
	tblock = make_block_diagonal(P, ND);
	T1.values = (nblock_t * C1 * nblock).values;
	T2.values = (nblock_t * C2 * nblock).values;
	G1.values = (nblock_t * C1 * tblock).values;
	G2.values = (nblock_t * C2 * tblock).values;

	// geometry wrt the fault mid-plane
	const value_t r1 = dot(n_vec, xf - c1);
	const value_t r2 = dot(n_vec, c2 - xf);
	y1.values = std::valarray<value_t>((c1 + r1 * n_vec).values.data(), ND);
	y2.values = std::valarray<value_t>((c2 - r2 * n_vec).values.data(), ND);
	const value_t aper = mesh->init_apertures[f - frac_range.first];
	const value_t r11 = r1 - aper / 2.0;
	face_c.values = std::valarray<value_t>(conn.c.values.data(), ND);

	det = r1 * T2 + r2 * T1;
	res = det.inv();
	if (!res)
	{
		cout << "Inversion failed!\n";	exit(-1);
	}
	coef_biot = (biots[cell_id] * n).transpose() * det;

	// gradient part
	bgc = coef_biot * (r11 * (T2 * make_block_diagonal((y1 - y2).transpose(), ND) + r2 * G2) +
		(r1 * T2 + r2 * T1) * make_block_diagonal((face_c - y1).transpose(), ND));
	vs_approx = bgc * u_grads[cell_id];

	// cell values of both matrix neighbours and the fracture (gap) cell
	row_coef = r11 * (coef_biot * T2);
	B1n = biots[cell_id] * n;

	// The face displacement on this side is u_cell + r11 * det * T2 * (u_m2 - u_cell - jump) + gradient
	// terms. The Biot term takes the full face displacement, as calc_matrix_matrix_mech does on the
	// other faces of the cell, so the cell's own displacement enters with B1n^T. With only the
	// correction part (u_face - u_cell, the pm_discretizer contact form) a rigid translation along the
	// fault normal would change the cell's volumetric strain, and the fault-adjacent mass rows would no
	// longer match the Biot pressure terms of the momentum rows: the coupled system then grows.
	res1 = findInVector(vs_approx.stencil, cell_id);
	if (res1.first) { id1 = res1.second; }
	else { printf("Gradient within %d cell does not depend on its value!\n", cell_id);	exit(-1); }
	vs_approx.a(n_unknowns * id1, { ND }, { 1 }) += B1n.values - row_coef.values;

	res1 = findInVector(vs_approx.stencil, m2);
	if (res1.first) { id2 = res1.second; }
	else
	{
		id2 = vs_approx.stencil.size();
		vs_approx.stencil.push_back(m2);
		Matrix a_new(static_cast<index_t>(vs_approx.a.M), static_cast<index_t>(vs_approx.a.N) + n_unknowns);
		copy_n(std::begin(vs_approx.a.values), vs_approx.a.N, std::begin(a_new.values));
		vs_approx.a = a_new;
	}
	vs_approx.a(n_unknowns * id2, { ND }, { 1 }) += row_coef.values;

	const value_t sign = get_fault_sign(n, ref_contact_ids[f - frac_range.first]);
	res1 = findInVector(vs_approx.stencil, f);
	if (res1.first) { idf = res1.second; }
	else
	{
		idf = vs_approx.stencil.size();
		vs_approx.stencil.push_back(f);
		Matrix a_new(static_cast<index_t>(vs_approx.a.M), static_cast<index_t>(vs_approx.a.N) + n_unknowns);
		copy_n(std::begin(vs_approx.a.values), vs_approx.a.N, std::begin(a_new.values));
		vs_approx.a = a_new;
	}
	B2n = biots[m2] * n;
	vs_approx.a(n_unknowns * idf, { ND }, { 1 }) -= sign * row_coef.values;
	vs_approx.a.values[n_unknowns * idf + ND] += r11 * r2 * (coef_biot * (B1n - B2n)).values[0];

	vs_approx.sort();
}

template <MechDiscretizerMode MODE>
void MechDiscretizer<MODE>::calc_fault_fourier_twopoint(const mesh::Connection& conn,
	const std::vector<index_t>& stencil, LinearApproximation<Tvar>& fourier)
{
	// Two-point conductive heat flux across a fault flow connection (matrix<->fault or fault<->fault):
	//   q = Fh * (T_1 - T_2),  Fh = -lam1*lam2 / (lam1*d2 + lam2*d1)   (harmonic co-normal conductance)
	// written on the supplied superset stencil (fourier must already be sized/zeroed on it). This is
	// the heat analog of Discretizer::calc_fault_fault (which does the same for darcy). Without it the
	// fault-cell temperature is unconstrained and the thermal-contact energy row is singular.
	Matrix n(ND, 1), C1n(ND, 1), C2n(ND, 1);
	const auto& x1 = mesh->centroids[conn.elem_id1];
	const auto& x2 = mesh->centroids[conn.elem_id2];
	copy_n(std::begin(conn.n.values), ND, std::begin(n.values));
	if (dot(conn.c - x1, conn.n) < 0.0) n.values *= -1.0;

	C1n = heat_conductions[conn.elem_id1] * n;
	C2n = heat_conductions[conn.elem_id2] * n;
	const value_t lam1 = (n.transpose() * C1n).values[0];
	const value_t lam2 = (n.transpose() * C2n).values[0];
	const value_t d1 = fabs(dot(conn.c - x1, n));
	const value_t d2 = fabs(dot(x2 - conn.c, n));
	const value_t denom = lam1 * d2 + lam2 * d1;
	if (denom <= EQUALITY_TOLERANCE) return; // one side non-conductive -> no heat flux
	const value_t Fh = -lam1 * lam2 / denom;

	const auto it1 = std::find(stencil.begin(), stencil.end(), conn.elem_id1);
	const auto it2 = std::find(stencil.begin(), stencil.end(), conn.elem_id2);
	if (it1 == stencil.end() || it2 == stencil.end()) return; // both cells must be in the stencil
	const size_t id1 = std::distance(stencil.begin(), it1);
	const size_t id2 = std::distance(stencil.begin(), it2);
	fourier.a(0, static_cast<index_t>(id1)) -= Fh;
	fourier.a(0, static_cast<index_t>(id2)) += Fh;
}

template <MechDiscretizerMode MODE>
void MechDiscretizer<MODE>::calc_matrix_boundary_mech(const mesh::Connection& conn,
													  MechApproximation<MODE>& flux,
													  index_t conn_id)
{
  Matrix c1_mat(ND, 1), conn_mat(ND, 1), n(ND, 1), P(ND, ND), y1(ND, 1);
  Matrix C1(ND * ND, ND * ND), T1(ND, ND), G1(ND, ND * ND), T1inv(ND, ND);
  Matrix K1n(ND, 1), gam1(ND, 1);
  Matrix An(ND, ND), At(ND, ND), L(ND, ND), gamma_nnt(ND, ND), gamma_nnt_mult(ND, ND);
  Matrix coef(ND, ND), coef_u(ND, ND), mult_p(ND, 1), mult_u(ND, ND), gu_coef(ND, ND * ND);
  Matrix nblock(ND * ND, ND), nblock_t(ND, ND * ND), tblock(ND * ND, ND * ND);
  Matrix grad_coef(ND, ND * ND), biot_grad_coef(ND, ND), hooke_p_grad_coef(ND, ND), hooke_t_grad_coef(ND, ND);
  Matrix vol_strain_u_grad_coef(1, ND * ND), vol_strain_p_grad_coef(1, ND), vol_strain_t_grad_coef(1, ND);
  Matrix A1n(ND, 1), C1n(ND, 1), gam1_thermal(ND, 1), mult_thermal(ND, 1), thermal_grad_coef(ND, ND);
  value_t lam1_thermal, A_thermal, vol_strain_t_mult;
  value_t r1, lam1, Ap, gamma;
  value_t a_thermal, b_thermal;
  index_t id1, id2;
  bool res;
  std::pair<bool, size_t> res1, res2;
  const auto& an = bc_thm.mech_normal.a[conn.elem_id2 - mesh->n_cells];
  const auto& bn = bc_thm.mech_normal.b[conn.elem_id2 - mesh->n_cells];
  const auto& at = bc_thm.mech_tangen.a[conn.elem_id2 - mesh->n_cells];
  const auto& bt = bc_thm.mech_tangen.b[conn.elem_id2 - mesh->n_cells];
  const auto& ap = bc_thm.flow.a[conn.elem_id2 - mesh->n_cells];
  const auto& bp = bc_thm.flow.b[conn.elem_id2 - mesh->n_cells];
  if constexpr (MODE == THERMOPOROELASTIC)
  {
	a_thermal = bc_thm.thermal.a[conn.elem_id2 - mesh->n_cells];
	b_thermal = bc_thm.thermal.b[conn.elem_id2 - mesh->n_cells];
  }

  const index_t& cell_id1 = conn.elem_id1;
  const index_t& cell_id2 = conn.elem_id2;
  const auto& c1 = mesh->centroids[cell_id1];
  std::copy_n(c1.values.begin(), ND, std::begin(c1_mat.values));
  std::copy_n(conn.c.values.begin(), ND, std::begin(conn_mat.values));
  std::copy_n(conn.n.values.begin(), ND, std::begin(n.values));

  // Geometry
  if (dot((conn.c - c1), conn.n) < 0)
  {
	n.values *= -1.0;
  }
  P = I3 - outer_product(n, n.transpose());
  r1 = (n.transpose() * (conn_mat - c1_mat))(0, 0);		assert(r1 > 0.0);
  y1 = c1_mat + r1 * n;
  // Stiffness decomposition
  C1 = W * stfs[cell_id1] * W.transpose();
  nblock = make_block_diagonal(n, ND);
  nblock_t = make_block_diagonal(n.transpose(), ND);
  tblock = make_block_diagonal(P, ND);
  T1 = nblock_t * C1 * nblock;
  G1 = nblock_t * C1 * tblock;
  T1inv = T1;
  res = T1inv.inv();
  if (!res)
  {
	cout << "Inversion failed!\n";	exit(-1);
  }
  // Permeability decomposition
  K1n = DARCY_CONSTANT * perms[cell_id1] * n;
  lam1 = (n.transpose() * K1n)(0, 0);
  gam1 = K1n - lam1 * n;
  // Extra 'boundary' stuff
  An = (an * I3 + bn / r1 * T1);
  At = (at * I3 + bt / r1 * T1);
  Ap = 1.0 / (ap + bp / r1 * lam1);
  res = At.inv();
  if (!res)
  {
	cout << "Inversion failed!\n";	exit(-1);
  }
  L = An * At;
  gamma = 1.0 / (n.transpose() * L * n).values[0];
  gamma_nnt = gamma * outer_product(n, n.transpose());
  gamma_nnt_mult = gamma_nnt * (bn * I3 - bt * L);
  mult_u = At * (bt * I3 + gamma_nnt_mult);
  coef = -T1 / r1 * At * (gamma_nnt_mult - r1 * at * T1inv);
  coef_u = -T1 / r1 * mult_u;
  mult_p = biots[cell_id1] * n;
  gu_coef = T1 / r1 * make_block_diagonal((y1 - conn_mat).transpose(), ND) + G1;

  //// Filling mechanics equations
  grad_coef.values = -(coef * gu_coef).values;
  biot_grad_coef.values = outer_product(mult_p, -Ap * bp * (lam1 / r1 * (y1 - conn_mat) + gam1).transpose()).values;
  hooke_p_grad_coef.values = (coef_u * biot_grad_coef).values;

  //// Filling flow equation
  vol_strain_u_grad_coef.values = -(mult_p.transpose() * mult_u * gu_coef).values;
  vol_strain_p_grad_coef.values = -((mult_p.transpose() * (mult_u * mult_p)).values[0] * Ap * bp *
			(lam1 / r1 * (y1 - conn_mat) + gam1)).values;

  //// Assembling fluxes
  flux.hooke = grad_coef * u_grads[cell_id1];
  flux.hooke += hooke_p_grad_coef * p_grads[cell_id1];
  flux.hooke.rhs.values += (coef_u * Ap * bp * (grav_vec * K1n).values[0] * mult_p).values;
  flux.biot_traction = biot_grad_coef * p_grads[cell_id1];
  flux.biot_traction.rhs.values += (Ap * bp * (grav_vec * K1n).values[0] * mult_p).values;
  flux.vol_strain = vol_strain_u_grad_coef * u_grads[cell_id1];
  flux.vol_strain += vol_strain_p_grad_coef * p_grads[cell_id1];
  flux.vol_strain.rhs.values += Ap * (bp * (grav_vec * K1n).values[0]) * (mult_p.transpose() * (mult_u * mult_p)).values[0];

  //thermal_traction and fourier
  if constexpr (MODE == THERMOPOROELASTIC)
  {
	  // Heat conduction decomposition
	  C1n = heat_conductions[cell_id1] * n;
	  lam1_thermal = (n.transpose() * C1n)(0, 0);
	  gam1_thermal = C1n - lam1_thermal * n;
	  // Extra 'boundary' stuff
	  A_thermal = 1.0 / (a_thermal + b_thermal / r1 * lam1_thermal);
	  mult_thermal = th_exps[cell_id1] * n;
	  thermal_grad_coef.values = outer_product(mult_thermal, -A_thermal * b_thermal * (lam1_thermal / r1 * (y1 - conn_mat) + gam1_thermal).transpose()).values;
	  hooke_t_grad_coef.values = (coef_u * thermal_grad_coef).values;
	  flux.hooke += hooke_t_grad_coef * t_grads[cell_id1];
      flux.thermal_traction = thermal_grad_coef * t_grads[cell_id1];

	  // the boundary displacement u_b contains mult_u * Theta_b * A1n like it contains mult_u * p_b * B1n
	  // (Eq. 54 in Novikov et al., JCP 2025), so Biot's term of the fluid flow gets the thermal counterpart
	  // of the pressure terms: B1n^T mult_u A1n * Theta_b
	  vol_strain_t_mult = (mult_p.transpose() * (mult_u * mult_thermal)).values[0];
	  vol_strain_t_grad_coef.values = (-vol_strain_t_mult * A_thermal * b_thermal *
		(lam1_thermal / r1 * (y1 - conn_mat) + gam1_thermal)).values;
	  flux.vol_strain += vol_strain_t_grad_coef * t_grads[cell_id1];
  }

  // matrix cell contribution
  res1 = findInVector(flux.hooke.stencil, cell_id1);
  if (res1.first) { id1 = res1.second; }
  else { printf("Gradient within %d cell does not depend on its value!\n", cell_id1);	exit(-1); }
  flux.hooke.a(n_unknowns * id1, { ND, ND }, { (size_t)flux.hooke.a.N, 1 }) += (coef * T1 / r1).values;
  flux.hooke.a(n_unknowns * id1 + ND, { ND, 1 }, { (size_t)flux.hooke.a.N, 1 }) += (coef_u * mult_p * Ap * bp * lam1 / r1).values;
  flux.biot_traction.a(id1, { ND, 1 }, { (size_t)flux.biot_traction.a.N, 1 }) += (mult_p * Ap * bp * lam1 / r1).values;
  flux.vol_strain.a(n_unknowns * id1, { ND }, { 1 }) += (mult_p.transpose() * mult_u * T1 / r1).values; // B1n^T d(u_b)/d(u_1)
  flux.vol_strain.a(0, n_unknowns * id1 + ND) += (mult_p.transpose() * (mult_u * mult_p)).values[0] * Ap * bp * lam1 / r1;
  if constexpr (MODE == THERMOPOROELASTIC)
  {
	  flux.hooke.a(n_unknowns * id1 + ND + 1, { ND, 1 }, { (size_t)flux.hooke.a.N, 1 }) += (coef_u * mult_thermal * A_thermal * b_thermal * lam1_thermal / r1).values;
	  flux.thermal_traction.a(id1, { ND, 1 }, { (size_t)flux.thermal_traction.a.N, 1 }) += (mult_thermal * A_thermal * b_thermal * lam1_thermal / r1).values;
	  flux.vol_strain.a(0, n_unknowns * id1 + ND + 1) += vol_strain_t_mult * A_thermal * b_thermal * lam1_thermal / r1;
  }

  // boundary condition contribution
  res2 = findInVector(flux.hooke.stencil, cell_id2);
  if (res2.first) { id2 = res2.second; }
  else { printf("Gradient within %d cell does not depend on its value!\n", cell_id2);	exit(-1); }
  flux.hooke.a(n_unknowns * id2, { ND, ND }, { (size_t)flux.hooke.a.N, 1 }) += (-T1 / r1 * At * (gamma_nnt + (I3 - gamma_nnt * L) * P)).values;
  flux.hooke.a(n_unknowns * id2 + ND, { ND, 1 }, { (size_t)flux.hooke.a.N, 1 }) += (coef_u * Ap * mult_p).values;
  flux.biot_traction.a(id2, { ND, 1 }, { (size_t)flux.biot_traction.a.N, 1 }) += (Ap * mult_p).values;
  flux.vol_strain.a(n_unknowns * id2, { ND }, { 1 }) += (mult_p.transpose() * At * (gamma_nnt + (I3 - gamma_nnt * L) * P)).values;
  flux.vol_strain.a(0, n_unknowns * id2 + ND) += Ap * (mult_p.transpose() * (mult_u * mult_p)).values[0];
  if constexpr (MODE == THERMOPOROELASTIC)
  {
	  flux.hooke.a(n_unknowns * id2 + ND + 1, { ND, 1 }, { (size_t)flux.hooke.a.N, 1 }) += (coef_u * A_thermal * mult_thermal).values;
	  flux.thermal_traction.a(id2, { ND, 1 }, { (size_t)flux.thermal_traction.a.N, 1 }) += (A_thermal * mult_thermal).values;
	  flux.vol_strain.a(0, n_unknowns * id2 + ND + 1) += vol_strain_t_mult * A_thermal;
  }
}

template <MechDiscretizerMode MODE>
void MechDiscretizer<MODE>::calc_cell_centered_stress_velocity_approximations()
{
  const index_t n_matrix_cells = mesh->region_ranges.at(mesh::MATRIX).second;

  // count contributing connections per cell and compute per-cell output offsets
  std::vector<index_t> face_counts(n_matrix_cells);
  std::vector<size_t> stress_offsets(n_matrix_cells + 1, 0), vel_offsets(n_matrix_cells + 1, 0);
  for (index_t i = 0; i < n_matrix_cells; i++)
  {
	index_t n_faces = 0;
	for (index_t loop_face_id = mesh->adj_matrix_offset[i]; loop_face_id < mesh->adj_matrix_offset[i + 1]; loop_face_id++)
	{
	  const auto& conn = mesh->conns[mesh->adj_matrix[loop_face_id]];
	  if (conn.type != mesh::MAT_FRAC) { n_faces++; }
	}
	face_counts[i] = n_faces;
	stress_offsets[i + 1] = stress_offsets[i] + static_cast<size_t>(SUM_N(ND)) * ND * n_faces;
	vel_offsets[i + 1] = vel_offsets[i] + static_cast<size_t>(ND) * n_faces;
  }
  const size_t stress_base = stress_approx.size();
  const size_t vel_base = velocity_approx.size();
  stress_approx.resize(stress_base + stress_offsets[n_matrix_cells]);
  velocity_approx.resize(vel_base + vel_offsets[n_matrix_cells]);

  // cells are independent: each iteration writes its own slice of stress_approx / velocity_approx
#pragma omp parallel
  {
  // thread-private copies of the pre-allocated working matrices
  auto N_work = pre_N;
  auto Nflux_work = pre_Nflux;
  auto R_work = pre_R;
  auto stress_approx_work = pre_stress_approx;
  auto vel_approx_work = pre_vel_approx;

  index_t loop_face_id, face_id, n_faces;
  Matrix Ndelta(ND, SUM_N(ND)), Rdelta(ND, SUM_N(ND));
  Matrix sq_mat_flux(ND, ND), sq_mat_stress(SUM_N(ND), SUM_N(ND));
  Vector3 t_face, n;
  bool res;

  // loop through the adjacency matrix (matrix cells)
#pragma omp for schedule(dynamic, 32)
  for (index_t i = 0; i < n_matrix_cells; i++)
  {
	n_faces = face_counts[i];

	// choose suitable working matrices
	auto& N = N_work[n_faces];
	auto& Nflux = Nflux_work[n_faces];
	auto& R = R_work[n_faces];
	auto& st_approx = stress_approx_work[n_faces];
	auto& vel_approx = vel_approx_work[n_faces];

	// assemble matrices for approximation
	for (loop_face_id = mesh->adj_matrix_offset[i], face_id = 0; loop_face_id < mesh->adj_matrix_offset[i + 1]; loop_face_id++)
	{
	  const auto& conn = mesh->conns[mesh->adj_matrix[loop_face_id]];
	  if (conn.type == mesh::MAT_FRAC) { continue; }

	  // vector connecting cell center to the center of interface
	  t_face = conn.c - mesh->centroids[i];
	  n = (dot(conn.n, t_face) > 0 ? conn.n : -conn.n);

	  // N-matrix
	  Ndelta(0, 0) = n.x;					Ndelta(1, 1) = n.y;					  Ndelta(2, 2) = n.z;
	  Ndelta(1, ND + 2) = n.x;				Ndelta(2, ND + 1) = n.x;
	  Ndelta(0, ND + 2) = n.y;				Ndelta(2, ND) = n.y;
	  Ndelta(1, ND) = n.z;					Ndelta(0, ND + 1) = n.z;
	  N(face_id * Ndelta.values.size(), { ND, SUM_N(ND) }, { SUM_N(ND), 1 }) = (conn.area * Ndelta).values;
	  // N-matrix for fluxes
	  Nflux(face_id, 0) = conn.area * n.x;	Nflux(face_id, 1) = conn.area * n.y;  Nflux(face_id, 2) = conn.area * n.z;
	  // R-matrix
	  Rdelta(0, 0) = t_face.x;			  Rdelta(1, 1) = t_face.y;			  Rdelta(2, 2) = t_face.z;
	  Rdelta(1, ND + 2) = t_face.x / 2;	  Rdelta(2, ND + 1) = t_face.x / 2;
	  Rdelta(0, ND + 2) = t_face.y / 2;	  Rdelta(2, ND) = t_face.y / 2;
	  Rdelta(1, ND) = t_face.z / 2;		  Rdelta(0, ND + 1) = t_face.z / 2;
	  R(face_id * Rdelta.values.size(), { ND, SUM_N(ND) }, { SUM_N(ND), 1 }) = Rdelta.values;

	  face_id++;
	}

	// stress reconstruction
	sq_mat_stress = R.transpose() * N;
	res = sq_mat_stress.inv();
	if (!res) { std::cout << "Inversion failed!\n";	exit(-1); };
	st_approx.values = (sq_mat_stress * R.transpose()).values;
	std::copy(std::begin(st_approx.values), std::end(st_approx.values),
			  stress_approx.begin() + stress_base + stress_offsets[i]);
	// fluid flux reconstruction
	sq_mat_flux = Nflux.transpose() * Nflux;
	res = sq_mat_flux.inv();
	if (!res) { std::cout << "Inversion failed!\n";	exit(-1); };
	vel_approx.values = (sq_mat_flux * Nflux.transpose()).values;
	std::copy(std::begin(vel_approx.values), std::end(vel_approx.values),
			  velocity_approx.begin() + vel_base + vel_offsets[i]);
  }
  } // end of omp parallel
}


namespace dis
{
template class MechDiscretizer<POROELASTIC>;
template class MechDiscretizer<THERMOPOROELASTIC>;
}
