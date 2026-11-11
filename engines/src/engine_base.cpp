#include <cmath>
#include <cstdarg>
#include <cstring>
#include <cinttypes>
#include <vector>
#include <algorithm>
#include <iostream>
#include <functional>  // adjoint method -- function 'bind1st'
#include <limits>
#include <map>     // adjoint method -- grouping injected streams by (well, region, perforation)
#include <tuple>
#include <utility>
#ifdef __GNUC__
#include <cxxabi.h>
#endif

#include "engine_base.h"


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

int engine_base::print_header()
{
	std::cout << "Engine: \t" << engine_name << "\n";
#ifdef _OPENMP
	// Every CPU engine calls print_header() at init, before assembling. The
	// Jacobian's row_thread_starts partition is sized for omp_get_max_threads()
	// (see solvers/include/omp_partition.hpp); disable dynamic teams so every
	// assembly / NUMA first-touch parallel region runs with exactly that many
	// threads -- a smaller team would leave the tail block rows unassembled.
	omp_set_dynamic(0);
	std::cout << "OpenMP threads: \t" << omp_get_max_threads() << std::endl;
#endif
	//  std::cout << "\tResolution: \t" << acc_flux_op_set->axis_points[0] << std::endl;

	return 0;
}

int engine_base::init_jacobian_structure(csr_matrix_base *jacobian)
{
	const char n_vars = get_n_vars();

	// init Jacobian structure
	index_t *rows_ptr = jacobian->get_rows_ptr();
	index_t *diag_ind = jacobian->get_diag_ind();
	index_t *cols_ind = jacobian->get_cols_ind();
	index_t *row_thread_starts = jacobian->get_row_thread_starts();

	index_t n_blocks = mesh->n_blocks;
	index_t n_conns = mesh->n_conns;
	std::vector<index_t> &block_m = mesh->block_m;
	std::vector<index_t> &block_p = mesh->block_p;

#ifdef _OPENMP
#pragma omp parallel
	{
		int id, nt;
		index_t local, start, end;

		id = omp_get_thread_num();
		nt = omp_get_num_threads();
		start = row_thread_starts[id];
		end = row_thread_starts[id + 1];
		// 'first touch' rows_ptr, cols_ind, diag_ind

		numa_set(rows_ptr, 0, start, end);
		// since the length of rows_ptr is n_blocks+1, take care of the last entry (using last thread)
		if (id == nt - 1)
		{
			rows_ptr[n_blocks] = 0;
		}
		numa_set(diag_ind, -1, start, end);
	}
#else
	rows_ptr[0] = 0;
	memset(diag_ind, -1, n_blocks * sizeof(index_t)); // t_long <-----> index_t
#endif
	// now we have to split the work into two loops
	// 1. Find out rows_ptr
	index_t j = 0, k = 0;
	for (index_t i = 0; i < n_blocks; i++)
	{
		rows_ptr[i + 1] = rows_ptr[i];
		for (; j < n_conns && block_m[j] == i; j++)
		{
			rows_ptr[i + 1]++;
			if (diag_ind[i] < 0 && block_p[j] > i)
			{
				diag_ind[i] = k++;
				rows_ptr[i + 1]++;
			}
			k++;
		}
		if (diag_ind[i] < 0)
		{
			diag_ind[i] = k++;
			rows_ptr[i + 1]++;
		}
	}

	// Now we know rows_ptr and can 'first touch' cols_ind
#ifdef _OPENMP
#pragma omp parallel
	{
		int id, nt;
		index_t local, start, end;

		id = omp_get_thread_num();
		start = row_thread_starts[id];
		end = row_thread_starts[id + 1];

		start = rows_ptr[start];
		end = rows_ptr[end];
		numa_set(cols_ind, 0, start, end);
	}
#endif

	// 2. Write cols_ind
	j = 0, k = 0;
	for (index_t i = 0; i < n_blocks; i++)
	{
		for (; j < n_conns && block_m[j] == i; j++)
		{
			if (diag_ind[i] == k)
			{
				cols_ind[k++] = i;
			}
			cols_ind[k++] = block_p[j];
		}

		if (diag_ind[i] == k)
		{
			cols_ind[k++] = i;
		}
	}

	//Jacobian.write_matrix_to_file ("jac_struct.csr");

	//cpr_prec.init (&Jacobian, 0, 0);
	return 0;
}

// Extracted from engine_base::init_base<N_VARS> (the block ran under
// opt_history_matching) so engine_base_gpu::init_base can reuse it: the
// adjoint backward driver and all its matrices are host-resident on both
// engine families. Uses only runtime members (n_vars, mesh, wells).
void engine_base::init_adjoint_base()
{
	n_interfaces = mesh->n_conns / 2;

	// prepare dg_dx_n_temp
	init_adjoint_structure(dg_dx_n_temp);

	// here we remove wells.size() transmissibility between well head and well body (i.e. well_transmissibility)
	// because there is no need to optimize well_transmissibility, which is usually a large value of 100000
	std::vector<int> Temp_1(n_interfaces - wells.size(), 0);
	col_dT_du = Temp_1;


	// initialization of linear solver
	if (!linear_solver_ad)
	{
#if !defined(OPENDARTS_LINEAR_SOLVERS) && 0
		// so far these preconditioner and the linear solver can't be applied to adjoint for some reason
		// (kept disabled; the proprietary BOS solvers are unavailable in the open-source build)
		linear_solver_ad = new linsolv_bos_gmres<1>;
		linear_solver_ad->set_prec(new linsolv_bos_bilu0<1>);
#else
		linear_solver_ad = new linsolv_superlu<1>;
#endif
		linear_solver_ad_owned = true;
		linear_solver_ad_uses_jacobian_transpose = false;
	}
	linear_solver_ad->init_timer_nodes(&timer->node["linear solver for adjoint method - setup"], &timer->node["linear solver for adjoint method - solve"]);

	well_head_idx_collection.clear();
	for (ms_well* w : wells)
	{
		well_head_idx_collection.push_back(w->well_head_idx);
	}

	// Guard the object allocation (create once) but re-init() unconditionally
	// below, mirroring the dg_dx_n_temp / linear_solver_ad idiom: a repeated
	// engine init() (now reachable on the GPU engine too) must not leak the
	// previous matrices, while ->init() still resizes correctly if the mesh
	// changed.
	if (!dg_dx_T)
	{
		dg_dx_T = new csr_matrix<1>;
		dg_dx_T->type = MATRIX_TYPE_CSR_FIXED_STRUCTURE;
	}

	if (!dg_dx_n)
	{
		dg_dx_n = new csr_matrix<1>;
		dg_dx_n->type = MATRIX_TYPE_CSR_FIXED_STRUCTURE;
	}

	//dg_dT = new csr_matrix<1>;
	//dg_dT->type = MATRIX_TYPE_CSR_FIXED_STRUCTURE;

	if (!dg_dT_general)
	{
		dg_dT_general = new csr_matrix<1>;
		dg_dT_general->type = MATRIX_TYPE_CSR_FIXED_STRUCTURE;
	}

	(static_cast<csr_matrix<1>*>(dg_dx_T))->init(mesh->n_blocks * n_vars, mesh->n_blocks * n_vars, 1, (mesh->n_conns + mesh->n_blocks) * n_vars * n_vars);
	(static_cast<csr_matrix<1>*>(dg_dx_n))->init(mesh->n_blocks * n_vars, mesh->n_blocks * n_vars, 1, (mesh->n_conns + mesh->n_blocks) * n_vars * n_vars);
	//(static_cast<csr_matrix<1>*>(dg_dT))->init(mesh->n_blocks * n_vars, n_interfaces - wells.size(), 1, ((mesh->n_blocks) * 2 - 2 * wells.size()) * n_vars);
	(static_cast<csr_matrix<1>*>(dg_dT_general))->init(mesh->n_blocks * n_vars, n_interfaces, 1, (mesh->n_conns) * n_vars);
	//init_adjoint_structure(dg_dT);
	init_adjoint_structure(dg_dT_general);


	if (!dT_du)
	{
		dT_du = new csr_matrix<1>;
		dT_du->type = MATRIX_TYPE_CSR_FIXED_STRUCTURE;
	}

	//(static_cast<csr_matrix<1>*>(dT_du))->init(n_interfaces - wells.size(), n_control_vars, 1, n_interfaces - wells.size());
	(static_cast<csr_matrix<1>*>(dT_du))->init(n_interfaces - wells.size(), n_interfaces - wells.size(), 1, n_interfaces - wells.size());

}

// Extracted from engine_base::init_base<N_VARS> for the same reason as
// init_adjoint_base(): the customized-operator arrays are consumed by host
// code (post_newtonloop, the adjoint driver) on the GPU engines too.
void engine_base::init_customized_operator_base()
{
	time_data_report_customized.clear();
	time_data_customized.clear();

	// WARNING: this variable shadows a member variable of a different type
	index_t n_ops = 1;  // here '1' is to distinguish the size of the customized operator with the ordinary operator

	op_vals_arr_customized.resize(n_ops * mesh->n_blocks);   // [1 * n_blocks] array of values of operators
	op_ders_arr_customized.resize(n_ops * n_vars * mesh->n_blocks);   // [1 * N_VARS * n_blocks] array of dedrivatives of operators

	// create a block list for the customized operator
	customize_block_idxs.resize(acc_flux_op_set_list.size());
	for (auto op_region : customize_op_num)
	{
		customize_block_idxs[op_region].clear();
	}

	index_t idx = 0;
	for (auto op_region : customize_op_num)
	{
		customize_block_idxs[op_region].emplace_back(idx++);
	}
}


int
engine_base::init_adjoint_structure(csr_matrix_base* init_adjoint)
{
	const char n_vars = get_n_vars();

	index_t n_blocks = mesh->n_blocks;
	index_t n_conns = mesh->n_conns;
	std::vector <index_t>& block_m = mesh->block_m;
	std::vector <index_t>& block_p = mesh->block_p;

	//csr_matrix_base* ad_temp = 0;
	//ad_temp = new csr_matrix<1>;
	//ad_temp->type = MATRIX_TYPE_CSR_FIXED_STRUCTURE;
	//index_t* rows = ad_temp->get_rows_ptr();
	//index_t* diag_ind = ad_temp->get_diag_ind();
	//index_t* cols = ad_temp->get_cols_ind();
	//index_t* row_thread_starts = ad_temp->get_row_thread_starts();

	//index_t temp = n_blocks * 1000;
	//index_t* rows = new index_t[temp];
	//index_t* diag_ind = new index_t[temp];
	//index_t* cols = new index_t[temp];
	//index_t* row_thread_starts = 0;

	//index_t* rows = new index_t[n_blocks];
	//index_t* diag_ind = new index_t[n_blocks];
	//index_t* cols = new index_t[n_conns + n_blocks];
	//index_t* row_thread_starts = 0;

	std::vector <index_t> rows(n_blocks + 1, 0); // plus 1 because CSR requires row pointer start from 0 to n_blocks
	//index_t* diag_ind = new index_t[n_blocks];
	std::vector <index_t> diag_ind(n_blocks, -1);
	std::vector <index_t> cols(n_conns + n_blocks, 0);
	std::vector <index_t> row_thread_starts(1, 0);


//#ifdef _OPENMP
//#pragma omp parallel
//	{
//		int id, nt;
//		index_t local, start, end;
//
//		id = omp_get_thread_num();
//		nt = omp_get_num_threads();
//		start = row_thread_starts[id];
//		end = row_thread_starts[id + 1];
//		// 'first touch' rows_ptr, cols_ind, diag_ind
//
//
//
//		//numa_set(rows_ptr, 0, start, end);
//		//// since the length of rows_ptr is n_blocks+1, take care of the last entry (using last thread)
//		//if (id == nt - 1)
//		//{
//		//	rows_ptr[n_blocks] = rows_ptr[n_blocks];
//		//}
//		//numa_set(diag_ind, -1, start, end);
//
//
//
//		numa_set(&rows, 0, start, end);
//		// since the length of rows_ptr is n_blocks+1, take care of the last entry (using last thread)
//		if (id == nt - 1)
//		{
//			rows[n_blocks] = rows[n_blocks];
//		}
//		numa_set(&diag_ind, -1, start, end);
//	}
//#else
//	rows[0] = 0;
//	//memset(diag_ind, -1, n_blocks * sizeof(index_t)); // t_long <-----> index_t
//#endif


	// now we have to split the work into two loops
	// 1. Find out rows_ptr
	index_t j = 0, k = 0;
	for (index_t i = 0; i < n_blocks; i++)
	{
		rows[i + 1] = rows[i];
		for (; j < n_conns && block_m[j] == i; j++)
		{
			rows[i + 1]++;
			if (diag_ind[i] < 0 && block_p[j] > i)
			{
				diag_ind[i] = k++;
				rows[i + 1]++;
			}
			k++;
		}
		if (diag_ind[i] < 0)
		{
			diag_ind[i] = k++;
			rows[i + 1]++;
		}
	}

//	// Now we know rows_ptr and can 'first touch' cols_ind
//#ifdef _OPENMP
//#pragma omp parallel
//	{
//		int id, nt;
//		index_t local, start, end;
//
//		id = omp_get_thread_num();
//		start = row_thread_starts[id];
//		end = row_thread_starts[id + 1];
//
//
//		//start = rows_ptr[start];
//		//end = rows_ptr[end];
//		//numa_set(cols_ind, 0, start, end);
//
//
//		start = rows[start];
//		end = rows[end];
//		numa_set(&cols, 0, start, end);
//	}
//#endif

	// 2. Write cols_ind
	j = 0, k = 0;
	for (index_t i = 0; i < n_blocks; i++)
	{
		for (; j < n_conns && block_m[j] == i; j++)
		{
			if (diag_ind[i] == k)
			{
				cols[k++] = i;
			}
			cols[k++] = block_p[j];
		}

		if (diag_ind[i] == k)
		{
			cols[k++] = i;
		}
	}


	if (init_adjoint->is_square) // dg_dx_n
	{
		index_t* ad_rows = init_adjoint->get_rows_ptr();
		index_t* ad_diag_ind = init_adjoint->get_diag_ind();
		index_t* ad_cols = init_adjoint->get_cols_ind();
		index_t* ad_row_thread_starts = init_adjoint->get_row_thread_starts();


		//index_t n_value = mesh->n_conns + mesh->n_blocks;
		//std::memcpy(ad_rows, rows, (n_blocks + 1) * sizeof(ad_rows));
		//std::memcpy(ad_diag_ind, diag_ind, n_blocks * sizeof(ad_diag_ind));
		//std::memcpy(ad_cols, cols, n_value * sizeof(ad_cols));


		index_t n_value = mesh->n_conns + mesh->n_blocks;
        //memcpy(ad_cols, &cols[0], n_value * sizeof(ad_cols)); // still have some problems when using memcpy
        memcpy(ad_cols, &cols[0], n_value * sizeof(index_t));
		//for (index_t i = 0; i < n_value; i++)
		//{
		//	ad_cols[i] = cols[i];
		//}


        memcpy(ad_rows, &rows[0], (n_blocks + 1) * sizeof(index_t));
        memcpy(ad_diag_ind, &diag_ind[0], n_blocks * sizeof(index_t));
		//for (index_t i = 0; i < n_blocks; i++)
		//{
		//	ad_rows[i] = rows[i];
		//	ad_diag_ind[i] = diag_ind[i];
		//}
		//ad_rows[n_blocks] = rows[n_blocks];


	}
	else // dg_dT_general
	{

		index_t n_element;
		index_t NC = n_vars;
		std::vector <index_t>& conn_index_to_one_way = mesh->conn_index_to_one_way;
		index_t tran_idx = 0;
		// init adjoint structure
		index_t* rows_ptr_general = init_adjoint->get_rows_ptr();
		//index_t* diag_ind_general = init_adjoint->get_diag_ind();
		index_t* cols_ind_general = init_adjoint->get_cols_ind();
		//index_t* row_thread_starts_general = init_adjoint->get_row_thread_starts();

		rows_ptr_general[0] = 0;

		// now we have to split the work into two loops
		// 1. Find out rows_ptr_general
		index_t count = 0;
		j = 0; k = 0; n_element = 0;
		for (index_t i = 0; i < n_blocks; i++)
		{
			n_element = rows[i + 1] - rows[i] - 1;

			for (index_t m = 0; m < n_vars; m++)
			{
				rows_ptr_general[k + 1] = rows_ptr_general[k];
				rows_ptr_general[k + 1] += n_element;
				k++;
			}
		}

		// 2. Write cols_ind
		k = 0;
		index_t N_element = 0;
		index_t k_count = 0;
		index_t cc;
		std::vector<index_t> temp_conn_one_way;
		std::vector<index_t> temp_num;
		for (index_t i = 0; i < n_blocks; ++i)
		{
			n_element = rows[i + 1] - rows[i] - 1;

			// index of first entry for block i in CSR cols array
			index_t csr_idx_start = rows[i];
			// index of last entry for block i in CSR cols array
			index_t csr_idx_end = rows[i + 1];
			// index of first entry for block i in connection array (has all entries of CSR except diagonals, ordering is identical)
			index_t conn_idx = csr_idx_start - i;


			N_element = rows[i + 1] - rows[i] - 1;
			temp_conn_one_way.clear();
			temp_num.clear();
			for (index_t m = 0; m < N_element; m++)
			{
				temp_conn_one_way.push_back(conn_index_to_one_way[conn_idx + m]);
				temp_num.push_back(0);
			}

			for (index_t m = 0; m < N_element; m++)
			{
				for (index_t com : temp_conn_one_way)
				{
					if (com < temp_conn_one_way[m])
						temp_num[m] += 1;
				}
			}

			k_count = 0;

			for (index_t csr_idx = csr_idx_start; csr_idx < csr_idx_end; csr_idx++)
			{
				j = cols[csr_idx];
				// skip diagonal
				if (i == j)
				{
					continue;
				}

				tran_idx = conn_index_to_one_way[conn_idx];

				for (uint8_t c = 0; c < NC; c++)
				{
					cc = count + c * N_element + temp_num[k_count];
					cols_ind_general[cc] = tran_idx;
				}
				k_count++;


				conn_idx++;
			}


			count += NC * N_element;
		}
	}


	//delete[]rows;
	//delete[]diag_ind;
	//delete[]cols;
	//delete[]row_thread_starts;

	//_ASSERT(_CrtCheckMemory());
	return 0;
}





void
engine_base::add_source_well(const std::string &name, const std::vector<index_t> &blocks,
                             const std::vector<value_t> &well_indices, bool is_injector,
                             const std::vector<value_t> &inj_state)
{
	if (blocks.size() != well_indices.size())
		throw std::runtime_error("source well '" + name + "': " + std::to_string(blocks.size())
		                         + " perforated blocks against " + std::to_string(well_indices.size())
		                         + " well indices");

	source_well sw;
	sw.name = name;
	sw.blocks = blocks;
	sw.well_indices = well_indices;
	sw.is_injector = is_injector;
	sw.inj_state = inj_state;
	source_wells.push_back(sw);
}

void
engine_base::set_source_well_bhp(const std::vector<value_t> &bhp)
{
	if (bhp.size() != source_wells.size())
		throw std::runtime_error("expected " + std::to_string(source_wells.size())
		                         + " bottom-hole pressures, got " + std::to_string(bhp.size()));

	for (size_t w = 0; w < source_wells.size(); w++)
		source_wells[w].bhp = bhp[w];
}

void
engine_base::set_source_well_bhp_offsets(index_t w, const std::vector<value_t> &offsets)
{
	if (w < 0 || w >= (index_t)source_wells.size())
		throw std::runtime_error("source well index " + std::to_string(w) + " out of range");
	if (!offsets.empty() && offsets.size() != source_wells[w].blocks.size())
		throw std::runtime_error("source well '" + source_wells[w].name + "': " + std::to_string(offsets.size())
		                         + " offsets against " + std::to_string(source_wells[w].blocks.size())
		                         + " perforations");
	source_wells[w].bhp_offset = offsets;
}

void
engine_base::set_source_well_injecting(const std::vector<index_t> &is_injector)
{
	if (is_injector.size() != source_wells.size())
		throw std::runtime_error("expected " + std::to_string(source_wells.size())
		                         + " roles, got " + std::to_string(is_injector.size()));

	for (size_t w = 0; w < source_wells.size(); w++)
		source_wells[w].is_injector = (is_injector[w] != 0);
}

void
engine_base::set_source_well_index(const std::vector<value_t> &well_indices)
{
	size_t n = 0;
	for (const source_well &sw : source_wells)
		n += sw.blocks.size();

	if (well_indices.size() != n)
		throw std::runtime_error("expected " + std::to_string(n) + " well indices, got "
		                         + std::to_string(well_indices.size()));

	size_t k = 0;
	for (source_well &sw : source_wells)
		for (size_t p = 0; p < sw.well_indices.size(); p++)
			sw.well_indices[p] = well_indices[k++];
}

std::vector<value_t>
engine_base::get_source_well_index() const
{
	std::vector<value_t> out;
	for (const source_well &sw : source_wells)
		out.insert(out.end(), sw.well_indices.begin(), sw.well_indices.end());
	return out;
}

bool
engine_base::add_source_well_dj_dx(const std::string &name,
                                   const std::vector<std::string> &opt_phase_names,
                                   const std::vector<value_t> &dj_dq, value_t sign)
{
	// which source well, if any, this objective entry refers to
	int idx = -1;
	for (size_t w = 0; w < source_wells.size(); w++)
		if (source_wells[w].name == name)
		{
			idx = (int)w;
			break;
		}

	if (idx < 0)
		return false;

	if ((size_t)idx >= source_well_rate_ders.size())
		return true;   // defined but never assembled: nothing to contribute

	const source_well &sw = source_wells[idx];
	const std::vector<value_t> &ders = source_well_rate_ders[idx];
	const size_t n_phases = source_well_phase_names.size();

	// where this well's perforations start in the flattened well-index control vector
	size_t control_base = 0;
	for (int prev = 0; prev < idx; prev++)
		control_base += source_wells[prev].blocks.size();

	const bool wi_is_control = !source_well_control_idx.empty();
	const std::vector<value_t> &wi_ders = (idx < (int)source_well_rate_wi_ders.size())
	                                      ? source_well_rate_wi_ders[idx]
	                                      : std::vector<value_t>();

	// `Temp_dj_dx` holds -dj/dx, the right-hand side of eq. (18)-(19) in Tian et al.
	// (2022). A source well has no well block, so the whole contribution lands on the
	// reservoir blocks it perforates.
	for (size_t k = 0; k < sw.blocks.size(); k++)
	{
		const index_t i = sw.blocks[k];
		for (size_t p = 0; p < n_phases; p++)
		{
			// match the engine's phase to its slot in the observation data
			size_t obs = 0;
			bool observed = false;
			for (size_t o = 0; o < opt_phase_names.size(); o++)
				if (opt_phase_names[o] == source_well_phase_names[p])
				{
					obs = o;
					observed = true;
					break;
				}

			if (!observed || obs >= dj_dq.size())
				continue;

			for (uint8_t v = 0; v < n_vars; v++)
			{
				const size_t at = (k * n_phases + p) * n_vars + v;
				if (at < ders.size())
					Temp_dj_dx[i * n_vars + v] += sign * ders[at] * dj_dq[obs];
			}

			// the dj/du half of eq. (20): unlike transmissibility, which reaches the
			// objective only through the state, the well index scales the rate directly
			if (wi_is_control && control_base + k < source_well_control_idx.size())
			{
				const int ctrl = source_well_control_idx[control_base + k];
				if (ctrl >= 0 && ctrl < (int)source_wi_dj_du.size()
				    && k * n_phases + p < wi_ders.size())
				{
					source_wi_dj_du[ctrl] -= sign * wi_ders[k * n_phases + p] * dj_dq[obs];
				}
			}

			// The same half for the mobility operator. The rate is bilinear in WI and
			// lambda, so this term is as large as the one above and omitting it leaves a
			// gradient that is not merely inaccurate but uncorrelated with the truth.
			if (record_op_gradient && lambda_op_index >= 0
			    && idx < (int)source_well_rate_lambda_ders.size())
			{
				const std::vector<value_t> &lam_ders = source_well_rate_lambda_ders[idx];
				if (k * n_phases + p < lam_ders.size())
				{
					const value_t coef = -sign * lam_ders[k * n_phases + p] * dj_dq[obs];
					const index_t op = lambda_op_index + (index_t)p;
					if (sw.is_injector)
						inj_op_dj_entries.emplace_back(idx, mesh->op_num[i], op, coef, (index_t)k);
					else
						op_dj_entries.emplace_back(i, op, coef);
				}
			}
		}
	}

	return true;
}

void
engine_base::accumulate_operator_gradient(const std::vector<value_t> &lambda,
                                          const std::vector<value_t> &states)
{
	// dJ/d(operator value at a supporting point), in two steps.
	//
	// [1] lambda^T dg/d(op) per block. `op_grad_entries` holds one term of that product per
	//     (residual row, block, operator) the assembly touched, so this is a scatter-add.
	//
	// [2] push each block's gradient back through the interpolation that produced its
	//     operator values. That is the interpolator's job -- it owns the weights -- and it
	//     accumulates into buckets keyed by supporting point, which persist across the whole
	//     backward sweep because a point is generally visited at many timesteps.
	//
	// The split matters: [1] is physics and lives here, [2] is the OBL parameterisation and
	// lives with the table. Neither needs to know the control variables, which is why this
	// costs the same whether one Corey parameter is being fitted or fifty.
	if (!op_grad_entries.empty() || !op_dj_entries.empty())
	{
		op_grad_arr.assign((size_t)mesh->n_blocks * n_ops, 0);
		for (const op_grad_entry &e : op_grad_entries)
			op_grad_arr[(size_t)e.cell * n_ops + e.op] += lambda[e.row] * e.coef;
		// the direct half carries no lambda -- see `op_dj_entry`
		for (const op_dj_entry &e : op_dj_entries)
			op_grad_arr[(size_t)e.cell * n_ops + e.op] += e.coef;

		for (index_t r = 0; r < (index_t)acc_flux_op_set_list.size(); r++)
			acc_flux_op_set_list[r]->accumulate_operator_gradient(states, block_idxs[r], op_grad_arr);
	}

	// Injected streams sit at their own point of the table, one per (well, region, perforation):
	// a perforation's stream is at bhp + bhp_offset[perforation] (its wellbore head), so each is
	// scattered as a one-state batch at the state the assembly evaluated it at. `bhp` is the
	// value `restore_source_well_bhp` put back for this timestep, so rebuilding the state here
	// reproduces the one the residual was assembled with.
	if (!inj_op_grad_entries.empty() || !inj_op_dj_entries.empty())
	{
		std::map<std::tuple<index_t, index_t, index_t>, std::vector<value_t>> streams;
		auto bucket = [&](index_t well, index_t region, index_t perf) -> std::vector<value_t> & {
			// without offsets every perforation of a well shares one state: keep one bucket
			if (source_wells[well].bhp_offset.empty())
				perf = 0;
			auto key = std::make_tuple(well, region, perf);
			auto item = streams.find(key);
			if (item == streams.end())
				item = streams.emplace(key, std::vector<value_t>(n_ops, 0)).first;
			return item->second;
		};
		for (const inj_op_grad_entry &e : inj_op_grad_entries)
			bucket(e.well, e.region, e.perf)[e.op] += lambda[e.row] * e.coef;
		for (const inj_op_dj_entry &e : inj_op_dj_entries)
			bucket(e.well, e.region, e.perf)[e.op] += e.coef;

		std::vector<int> one_state_idx(1, 0);
		for (const auto &kv : streams)
		{
			const source_well &sw = source_wells[std::get<0>(kv.first)];
			std::vector<value_t> state = sw.inj_state;
			if (state.empty())
				continue;
			const index_t perf = std::get<2>(kv.first);
			// pressure is the first entry of the state vector
			state[0] = sw.bhp + (sw.bhp_offset.empty() ? 0.0 : sw.bhp_offset[perf]);
			acc_flux_op_set_list[std::get<1>(kv.first)]->accumulate_operator_gradient(
				state, one_state_idx, kv.second);
		}
	}
}

void
engine_base::clear_operator_gradient()
{
	for (index_t r = 0; r < (index_t)acc_flux_op_set_list.size(); r++)
		acc_flux_op_set_list[r]->clear_operator_gradient();
}

void
engine_base::accumulate_source_well_wi_gradient(const std::vector<value_t> &lambda)
{
	// The lambda^T dg/du half of eq. (20). The source term is linear in the well index, so
	// dg/dWI is `source_well_unit_residual`, which the assembly stored for this timestep.
	if (source_wells.empty() || source_well_control_idx.empty())
		return;

	size_t control_base = 0;
	for (size_t w = 0; w < source_wells.size(); w++)
	{
		const source_well &sw = source_wells[w];
		if (w < source_well_unit_residual.size())
		{
			const std::vector<value_t> &unit = source_well_unit_residual[w];
			for (size_t k = 0; k < sw.blocks.size(); k++)
			{
				if (control_base + k >= source_well_control_idx.size())
					break;

				const int ctrl = source_well_control_idx[control_base + k];
				if (ctrl < 0 || ctrl >= (int)source_wi_gradient.size())
					continue;

				const index_t i = sw.blocks[k];
				value_t contribution = 0;
				for (uint8_t c = 0; c < n_vars; c++)
				{
					const size_t at = k * n_vars + c;
					if (at < unit.size())
						contribution += lambda[i * n_vars + c] * unit[at];
				}
				source_wi_gradient[ctrl] += contribution;
			}
		}
		control_base += sw.blocks.size();
	}
}

void
engine_base::restore_source_well_bhp(int idx_sim_ts)
{
	// The counterpart of restoring `well_control_arr` for ms_well: the source wells'
	// bottom-hole pressures follow the schedule, so re-assembling a past timestep with the
	// current ones would linearise about the wrong control.
	if (source_wells.empty() || idx_sim_ts < 0 || idx_sim_ts >= (int)source_well_bhp_t.size())
		return;

	const std::vector<value_t> &bhp = source_well_bhp_t[idx_sim_ts];
	for (size_t w = 0; w < source_wells.size() && w < bhp.size(); w++)
		source_wells[w].bhp = bhp[w];

	if (idx_sim_ts < (int)source_well_injecting_t.size())
	{
		const std::vector<char> &injecting = source_well_injecting_t[idx_sim_ts];
		for (size_t w = 0; w < source_wells.size() && w < injecting.size(); w++)
			source_wells[w].is_injector = (injecting[w] != 0);
	}
}

void
engine_base::report_source_well_rates()
{
	if (source_wells.empty())
		return;

	// `source_well_phase_rates` is per perforation while the objective is per well, so the
	// perforations are summed here.
	//
	// Sign: reported **negative for production**, which is ms_well's own orientation --
	// `calc_rates` uses `p_diff = p_head - p_body`, the reverse of the assembly's
	// `dp = p_block - bhp`. It matters because `OptModuleSettings` negates the simulated
	// rates and does not negate the observations, so a source well reporting production
	// positive would be compared against the truth with the sign flipped.
	const size_t n_phases = source_well_phase_names.size();
	for (size_t w = 0; w < source_wells.size(); w++)
	{
		const source_well &sw = source_wells[w];
		static const std::vector<value_t> no_rates;
		const std::vector<value_t> &rates = (w < source_well_phase_rates.size())
		                                    ? source_well_phase_rates[w]
		                                    : no_rates;

		for (size_t p = 0; p < n_phases; p++)
		{
			value_t total = 0;
			for (size_t k = 0; k * n_phases + p < rates.size(); k++)
				total += rates[k * n_phases + p];

			time_data[sw.name + " : " + source_well_phase_names[p] + " rate (m3/day)"].push_back(-total);
		}
		time_data[sw.name + " : BHP (bar)"].push_back(sw.bhp);
	}
}

int
engine_base::calc_adjoint_gradient_dirac_all()
{
	derivatives.resize(n_control_vars);
	std::vector<value_t> deriv_old(n_control_vars, 0);

	std::vector<value_t> lambda_n(mesh->n_blocks * n_vars, 0);
	std::vector<value_t> lambda_temp(mesh->n_blocks * n_vars, 0);

	std::vector<value_t> zeros_1(n_interfaces - wells.size(), 0);
	std::vector<value_t> Temp_1(n_interfaces - wells.size(), 0);

	std::vector<value_t> zeros_2_3(n_control_vars, 0);
	std::vector<value_t> Temp_2(n_control_vars, 0);
	std::vector<value_t> Temp_3(n_control_vars, 0);

	std::vector<value_t> zeros_4(mesh->n_blocks * n_vars, 0);
	std::vector<value_t> Temp_4(mesh->n_blocks * n_vars, 0);

	//std::vector<value_t> gradient(n_interfaces, 0);
	std::vector<value_t> gradient_u;
	std::vector<value_t> Zeros_1(n_interfaces, 0);
	std::vector<value_t> temp_1(n_interfaces, 0);

	std::vector<value_t> Zeros_2_3(n_control_vars, 0);
	std::vector<value_t> temp_2(n_control_vars, 0);
	std::vector<value_t> temp_3(n_control_vars, 0);

	std::vector<value_t>* X_state;

    // idx_sim_ts is the index of the simulation timestep. It corresponds to time_data
    // idx_obs_ts is the index of the observation timestep. It corresponds to time_data_report
    // the conflict between idx_sim_ts and idx_obs_ts is solved by Dirac function
    // See eq.(17), Tian et al. 2015  https://doi.org/10.1016/j.petrol.2021.109911
	index_t idx_sim_ts = 0, idx_obs_ts = 0, idx_well = 0;
	index_t TotStep = dt_t.size();

	index_t size_obs = 0;
	std::vector<value_t> miu = dt_t;
	if (objfun_prod_phase_rate)
	{
		size_obs = Q_all[0][0].size();
	}
	if (objfun_inj_phase_rate)
	{
		size_obs = Q_inj_all[0][0].size();
	}
	if (objfun_BHP)
	{
		size_obs = BHP_all[0].size();
	}
	if (objfun_well_tempr)
	{
		size_obs = well_tempr_all[0].size();
	}
	if (objfun_temperature)
	{
		size_obs = temperature_all.size();
	}
	if (objfun_customized_op)
	{
		size_obs = customized_op_all.size();
	}


    vec_3d q;
    std::vector<std::vector<value_t>> q_p;
    if (objfun_prod_phase_rate)
    {

        for (std::string well_ : prod_well_name)
        {
            std::vector<value_t> q_temp(TotStep, 0);
            std::vector<value_t> rate;
            q_p.clear();

            for (std::string opt_phase : prod_phase_name)
            {
                rate = time_data.at(well_ + " : " + opt_phase + " rate (m3/day)");

                //std::transform(rate.begin(), rate.end(), rate.begin(), std::bind1st(std::multiplies<double>(), -1));
                std::transform(rate.begin(), rate.end(), rate.begin(), [](double val) { return -1 * val; });  // adding minus sign here to make sure the production rate is positive
                q_p.push_back(rate);
            }

            q.push_back(q_p);
        }

    }

	vec_3d q_inj;
	std::vector<std::vector<value_t>> q_inj_p;
	if (objfun_inj_phase_rate)
	{

		for (std::string well_ : inj_well_name)
		{
			std::vector<value_t> rate_inj;
			q_inj_p.clear();

            for (std::string opt_phase : inj_phase_name)
            {
                rate_inj = time_data.at(well_ + " : " + opt_phase + " rate (m3/day)");

                //std::transform(rate.begin(), rate.end(), rate.begin(), std::bind1st(std::multiplies<double>(), -1));
                q_inj_p.push_back(rate_inj);
            }

			q_inj.push_back(q_inj_p);
		}
	}

	std::vector<std::vector<value_t>> bhp;
	if (objfun_BHP)
	{
		for (std::string well_ : BHP_well_name)
		{
			bhp.push_back(time_data.at(well_ + " : BHP (bar)"));
		}
	}

	std::vector<std::vector<value_t>> well_tempr;
	if (objfun_well_tempr)
	{
		for (std::string well_ : well_tempr_name)
		{
			well_tempr.push_back(time_data.at(well_ + " : temperature (K)"));
		}
	}

	std::vector<std::vector<value_t>> temperature;
	if (objfun_temperature)
	{
		/*index_t size_temp_vec = time_data_customized.size();
		for (index_t t = 0; t < size_temp_vec; t++)
		{
			temperature.push_back(time_data_customized[t]);
		}*/
        temperature = time_data_customized;
	}

	std::vector<std::vector<value_t>> customized_op;
	if (objfun_customized_op)
	{
		/*index_t size_vec = time_data_customized.size();
		for (index_t t = 0; t < size_vec; t++)
		{
			customized_op.push_back(time_data_customized[t]);
		}*/
        customized_op = time_data_customized;
	}


    // dT_du is a transformation matrix that converts dJ_dT to dJ_du, that is dJ_du = dJ_dT * dT_du
    // therefore the elements in dT_du is either 1 or 0
    // this means that in CSR matrix of dT_du, all values is 1. What really matters is the column index `cols`
	value_t* values = dT_du->get_values();
	index_t* rows = dT_du->get_rows_ptr();
	index_t* cols = dT_du->get_cols_ind();

	index_t n_row = n_interfaces - wells.size();
	for (index_t i = 0; i < n_row; i++)
	{
		rows[i] = i;
		cols[i] = col_dT_du[i];  // col_dT_du is initialized from `opt_module_settings.py`
		values[i] = 1;
	}
	rows[n_row] = n_row;


	derivatives = Temp_2;
	//gradient = Temp_2;

	// the two halves of eq. (20) for the source well indices, summed over the sweep
	source_wi_gradient.assign(n_control_vars, 0);
	source_wi_dj_du.assign(n_control_vars, 0);

	// supporting-point operator gradients accumulate over the whole sweep, so they start
	// from empty here and are read once it has finished
	clear_operator_gradient();
	record_op_gradient = true;


	std::vector<value_t> gradient(n_interfaces - well_head_idx_collection.size(), 0);
	// the last timestep--------------------------------------------------------------------------------------------------------
	// See eq.(19), Tian et al. 2015  https://doi.org/10.1016/j.petrol.2021.109911
	// note that the the notation x and X in this code means the omega in the above paper

	idx_sim_ts = TotStep - 1;
	X = X_t[idx_sim_ts];
	dt = dt_t[idx_sim_ts];

	// recover the well definition from forward simulation, e.g. control and constraints
	idx_well = 0;
	for (ms_well* w : wells)
	{
		w = &(well_control_arr[idx_sim_ts][idx_well]);
		idx_well++;
	}
	restore_source_well_bhp(idx_sim_ts);


	// evaluate all operators and their derivatives
	if (is_mp)
	{
		Xop_mp = Xop_t[idx_sim_ts];
		X_state = &Xop_mp;
	}
	else
	{
		X_state = &X;
	}
	for (index_t r = 0; r < acc_flux_op_set_list.size(); r++)
	{
		index_t result = acc_flux_op_set_list[r]->evaluate_with_derivatives(*X_state, block_idxs[r], op_vals_arr, op_ders_arr);
		if (result < 0)
			return 0;
	}


	idx_obs_ts = size_obs - 1;


	// assemble dg_dx (jacobian), RHS is a dummy vector here. See eq.(19), Tian et al. 2015  https://doi.org/10.1016/j.petrol.2021.109911
	assemble_jacobian_array(dt, X, Jacobian, RHS);

	// prepare dj_dx
	prepare_dj_dx(q, q_inj, bhp, well_tempr, temperature, customized_op, idx_sim_ts, idx_obs_ts);

	// assemble dg_dx_n, dg_dT, dj_dx, while dg_dx_n is a dummy matrix here. Because there is no dg_dx_n in eq.(19), Tian et al. 2015  https://doi.org/10.1016/j.petrol.2021.109911
	adjoint_gradient_assembly(dt, X, dg_dx_n, RHS);

#ifdef OPENDARTS_LINEAR_SOLVERS
	csr_matrix_base *adjoint_matrix = linear_solver_ad_uses_jacobian_transpose ? Jacobian : dg_dx_T;
	const bool setup_adjoint_solver =
		!linear_solver_ad_uses_jacobian_transpose ||
		linear_solver_ad->requires_setup_for_transposed_solve();
#else
	// Proprietary linsolv_iface (engines/lib/darts_linear_solvers) predates
	// the transposed-solve API -- no requires_setup_for_transposed_solve(),
	// no solve_transposed(). Always run the classic path: build dg_dx_T,
	// re-setup every step, dispatch through plain solve().
	csr_matrix_base *adjoint_matrix = dg_dx_T;
	const bool setup_adjoint_solver = true;
#endif
	linear_solver_ad->init(adjoint_matrix, params->max_i_linear, params->tolerance_linear);

	// solve lambda and adjoint gradient at the last time step
	if (setup_adjoint_solver)
	{
	    timer->node["linear solver for adjoint method - setup"].start();
		linear_solver_ad->setup(adjoint_matrix);
	    timer->node["linear solver for adjoint method - setup"].stop();
	}

    timer->node["linear solver for adjoint method - solve"].start();
#ifdef OPENDARTS_LINEAR_SOLVERS
	if (linear_solver_ad_uses_jacobian_transpose)
		linear_solver_ad->solve_transposed(&Temp_dj_dx[0], &lambda_temp[0]);
	else
#endif
		linear_solver_ad->solve(&Temp_dj_dx[0], &lambda_temp[0]);
    timer->node["linear solver for adjoint method - solve"].stop();

	lambda_n = lambda_temp;
	accumulate_source_well_wi_gradient(lambda_temp);
	accumulate_operator_gradient(lambda_temp, *X_state);

	(static_cast<csr_matrix<1>*>(dg_dT_general))->matrix_vector_product_t(&lambda_temp[0], &temp_1[0]);
	index_t well_numeration = 0;
	for (index_t wh : well_head_tran_idx_collection)
	{
		temp_1.erase(temp_1.begin() + (wh - well_numeration));
		well_numeration++;
	}

	std::transform(gradient.begin(), gradient.end(), temp_1.begin(), gradient.begin(), std::plus<double>());
	std::transform(gradient.begin(), gradient.end(), Temp_dj_du.begin(), gradient.begin(), std::plus<double>());
	temp_1.resize(n_interfaces);


	// the rest of timesteps-----------------------------------------------------------------------------------------------------------
	// See eq.(18), Tian et al. 2015  https://doi.org/10.1016/j.petrol.2021.109911
	// note that the the notation x and X in this code means the omega in the above paper
	for (idx_sim_ts = TotStep - 2; idx_sim_ts >= 0; idx_sim_ts--)
	{
		X = X_t[idx_sim_ts];
		dt = dt_t[idx_sim_ts];

		// recover the well definition from forward simulation, e.g. control and constraints
		idx_well = 0;
		for (ms_well* w : wells)
		{
			w = &(well_control_arr[idx_sim_ts][idx_well]);
			idx_well++;
		}
		restore_source_well_bhp(idx_sim_ts);


		// evaluate all operators and their derivatives
		if (is_mp)
		{
			Xop_mp = Xop_t[idx_sim_ts];
			X_state = &Xop_mp;
		}
		else
		{
			X_state = &X;
		}
		for (index_t r = 0; r < acc_flux_op_set_list.size(); r++)
		{
			index_t result = acc_flux_op_set_list[r]->evaluate_with_derivatives(*X_state, block_idxs[r], op_vals_arr, op_ders_arr);
			if (result < 0)
				return 0;
		}


		if (dirac_vec[idx_sim_ts] == 1)
		{
			idx_obs_ts -= 1;
		}


		// assemble dg_dx (jacobian)
		assemble_jacobian_array(dt, X, Jacobian, RHS);

		// prepare dj_dx
		prepare_dj_dx(q, q_inj, bhp, well_tempr, temperature, customized_op, idx_sim_ts, idx_obs_ts);

		// assemble dg_dx_n, dg_dT, dj_dx
		adjoint_gradient_assembly(dt, X, dg_dx_n, RHS);

		Temp_4 = zeros_4;
		(static_cast<csr_matrix<1>*>(dg_dx_n))->matrix_vector_product_t(&lambda_n[0], &Temp_4[0]);

        // Temp_dj_dx is already moved to right hand side by adding a minus sign in the function "prepare_dj_dx". That is why here it is "std::minus"
		std::transform(Temp_dj_dx.begin(), Temp_dj_dx.end(), Temp_4.begin(), Temp_dj_dx.begin(), std::minus<double>());

        timer->node["linear solver for adjoint method - setup"].start();
#ifdef OPENDARTS_LINEAR_SOLVERS
		adjoint_matrix = linear_solver_ad_uses_jacobian_transpose ? Jacobian : dg_dx_T;
#else
		adjoint_matrix = dg_dx_T;
#endif
		if (setup_adjoint_solver)
		{
			linear_solver_ad->setup(adjoint_matrix);
		}
        timer->node["linear solver for adjoint method - setup"].stop();

        timer->node["linear solver for adjoint method - solve"].start();
#ifdef OPENDARTS_LINEAR_SOLVERS
		if (linear_solver_ad_uses_jacobian_transpose)
			linear_solver_ad->solve_transposed(&Temp_dj_dx[0], &lambda_temp[0]);
		else
#endif
			linear_solver_ad->solve(&Temp_dj_dx[0], &lambda_temp[0]);
        timer->node["linear solver for adjoint method - solve"].stop();

		lambda_n = lambda_temp;
		accumulate_source_well_wi_gradient(lambda_temp);
		accumulate_operator_gradient(lambda_temp, *X_state);

		temp_1 = Zeros_1;
		(static_cast<csr_matrix<1>*>(dg_dT_general))->matrix_vector_product_t(&lambda_temp[0], &temp_1[0]);
		well_numeration = 0;
		for (index_t wh : well_head_tran_idx_collection)
		{
			temp_1.erase(temp_1.begin() + (wh - well_numeration));
			well_numeration++;
		}

		std::transform(gradient.begin(), gradient.end(), temp_1.begin(), gradient.begin(), std::plus<double>());
		std::transform(gradient.begin(), gradient.end(), Temp_dj_du.begin(), gradient.begin(), std::plus<double>());

		temp_1.resize(n_interfaces);

	}

	gradient_u = Zeros_2_3;
	(static_cast<csr_matrix<1>*>(dT_du))->matrix_vector_product_t(&gradient[0], &gradient_u[0]);

	std::transform(derivatives.begin(), derivatives.end(), gradient_u.begin(), derivatives.begin(), std::plus<double>());

	// the source well indices are not interfaces, so they bypass dT_du and are added here
	std::transform(derivatives.begin(), derivatives.end(), source_wi_gradient.begin(), derivatives.begin(), std::plus<double>());
	std::transform(derivatives.begin(), derivatives.end(), source_wi_dj_du.begin(), derivatives.begin(), std::plus<double>());



	deriv_old = derivatives;

	// the forward Newton loop assembles through the same call, and must not pay for entries
	// only the sweep consumes
	record_op_gradient = false;

	return 0;

};


int
engine_base::prepare_dj_dx(vec_3d q, vec_3d q_inj,
	std::vector<std::vector<value_t>> bhp, std::vector<std::vector<value_t>> well_tempr,
	std::vector<std::vector<value_t>> temperature, std::vector<std::vector<value_t>> customized_op,
	index_t idx_sim_ts, index_t idx_obs_ts)
{

	std::vector<std::vector<value_t>>  q_Q;
	std::vector<value_t> rate_diff;
	q_Q.clear();
	index_t ww = 0, idx_well = 0;


    if (objfun_prod_phase_rate)
    {
        ww = 0;
        for (std::string well_ : prod_well_name)
        {
            rate_diff.clear();

            index_t p = 0;      // the index of the phase in observation data set
            for (std::string opt_phase : prod_phase_name)
            {
                //rate_diff.push_back(2 * (q[ww][p][idx_sim_ts] - Q_all[ww][p][idx_obs_ts]) * dirac_vec[idx_sim_ts] * scale_function_value * cov_mat_inv[idx_obs_ts]);
                rate_diff.push_back(2 * (q[ww][p][idx_sim_ts] - Q_all[ww][p][idx_obs_ts])
                    * dirac_vec[idx_sim_ts] * scale_function_value
                    * cov_mat_inv_prod_all[ww][p][idx_obs_ts] * cov_mat_inv_prod_all[ww][p][idx_obs_ts]
                    * prod_weights_all[ww][p][idx_obs_ts]);

                p++;
            }
            q_Q.push_back(rate_diff);
            ww++;
        }
    }


	std::vector<std::vector<value_t>>  q_inj_Q;
	std::vector<value_t> rate_inj_diff;
	q_inj_Q.clear();

	if (objfun_inj_phase_rate)
	{
        ww = 0;
		for (std::string well_ : inj_well_name)
		{
			rate_inj_diff.clear();

            index_t p = 0;      // the index of the phase in observation data set
            for (std::string opt_phase : inj_phase_name)
            {
                //rate_inj_diff.push_back(2 * (q_inj[ww][p][idx_sim_ts] - Q_inj_all[ww][p][idx_obs_ts]) * dirac_vec[idx_sim_ts] * scale_function_value * cov_mat_inv[idx_obs_ts]);
                rate_inj_diff.push_back(2 * (q_inj[ww][p][idx_sim_ts] - Q_inj_all[ww][p][idx_obs_ts])
                    * dirac_vec[idx_sim_ts] * scale_function_value
                    * cov_mat_inv_inj_all[ww][p][idx_obs_ts] * cov_mat_inv_inj_all[ww][p][idx_obs_ts]
                    * inj_weights_all[ww][p][idx_obs_ts]);

                p++;
            }

			q_inj_Q.push_back(rate_inj_diff);
			ww++;
		}
	}

	std::vector<value_t> bhp_BHP;

	if (objfun_BHP)
	{
        ww = 0;
		for (std::string well_ : BHP_well_name)
		{
			bhp_BHP.push_back(2 * (bhp[ww][idx_sim_ts] - BHP_all[ww][idx_obs_ts])
				* dirac_vec[idx_sim_ts] * scale_function_value
				* cov_mat_inv_BHP_all[ww][idx_obs_ts] * cov_mat_inv_BHP_all[ww][idx_obs_ts]
				* BHP_weights_all[ww][idx_obs_ts]);
			ww++;
		}
	}

	std::vector<value_t> wt_WT;

	if (objfun_well_tempr)
	{
        ww = 0;
		for (std::string well_ : well_tempr_name)
		{
			wt_WT.push_back(2 * (well_tempr[ww][idx_sim_ts] - well_tempr_all[ww][idx_obs_ts])
				* dirac_vec[idx_sim_ts] * scale_function_value
				* cov_mat_inv_well_tempr_all[ww][idx_obs_ts] * cov_mat_inv_well_tempr_all[ww][idx_obs_ts]
				* well_tempr_weights_all[ww][idx_obs_ts]);
			ww++;
		}
	}

	std::vector<value_t> tempr_TEMPR;
	if (objfun_temperature)
	{
		for (index_t b = 0; b < mesh->n_res_blocks; b++)
		{
			tempr_TEMPR.push_back(2 * (temperature[idx_sim_ts][b] - temperature_all[idx_obs_ts][b])
				* dirac_vec[idx_sim_ts] * scale_function_value
				* cov_mat_inv_temperature_all[idx_obs_ts][b] * cov_mat_inv_temperature_all[idx_obs_ts][b]
				* temperature_weights_all[idx_obs_ts][b]);
		}
	}


	std::vector<value_t> op_OP;
	if (objfun_customized_op)
	{
		double hinge_coeff = 1;

		for (index_t b = 0; b < mesh->n_res_blocks; b++)
		{
			if ((binary_all.size() > 0) && (dirac_vec[idx_sim_ts] > 0))  // i.e. dirac_vec[idx_sim_ts] == 1 when we are at reporting time (i.e. observation time)
			{
				if (binary_all[idx_obs_ts][b] > 0)  // binary_all[idx_obs_ts][b] == 1
				{
					if (customized_op[idx_sim_ts][b] > threshold)
					{
						hinge_coeff = 0;
					}
					else
					{
						hinge_coeff = 1;
					}
				}
				else
				{
					if (customized_op[idx_sim_ts][b] < threshold)
					{
						hinge_coeff = 0;
					}
					else
					{
						hinge_coeff = 1;
					}
				}
			}
			else
			{
				hinge_coeff = 1;  // we don't do anything to op_OP in this case
			}


			op_OP.push_back(2 * (customized_op[idx_sim_ts][b] - customized_op_all[idx_obs_ts][b])
				* dirac_vec[idx_sim_ts] * scale_function_value
				* cov_mat_inv_customized_op_all[idx_obs_ts][b] * cov_mat_inv_customized_op_all[idx_obs_ts][b]
				* customized_op_weights_all[idx_obs_ts][b]
				* hinge_coeff);
		}
	}


	std::vector<value_t> sub1(n_vars * mesh->n_blocks, 0);
	std::vector<value_t> sub2(n_interfaces, 0);

	Temp_dj_dx.clear();
	Temp_dj_du.clear();

	Temp_dj_dx = sub1;
	Temp_dj_du = sub2;

    if (objfun_prod_phase_rate)
    {
        index_t upstream_idx;
        ww = 0;
        ms_well* w;
        for (std::string well_ : prod_well_name)
        {
            //for (ms_well* well : wells)
            //{
            //    if (well->name == well_)
            //    {
            //        w = well;
            //    }
            //}

			// a well carried as a source term has no well block: its rate is a function of
			// the perforated reservoir blocks alone, and the assembly has already stored the
			// derivatives, so it is handled here and skipped below
			if (add_source_well_dj_dx(well_, prod_phase_name, q_Q[ww], 1.0))
			{
				ww++;
				continue;
			}

			// recover the well definition from forward simulation, e.g. control and constraints
			w = nullptr;
			idx_well = 0;
			for (ms_well* well : wells)
			{
				if (well->name == well_)
				{
					w = &(well_control_arr[idx_sim_ts][idx_well]);
				}
				idx_well++;
			}
			if (!w)
				throw std::runtime_error("objective references well '" + well_
				                         + "', which is neither an ms_well nor a source well");

            // find upstream state
            value_t p_diff = X[w->well_head_idx * w->n_block_size + w->P_VAR] - X[w->well_body_idx * w->n_block_size + w->P_VAR];
            if (p_diff > 0)
                upstream_idx = w->well_head_idx; // injector
            else
                upstream_idx = w->well_body_idx; // producer

            std::vector<value_t> state;
            std::vector<index_t> block_idx = { 0 };
            std::vector<value_t> well_ctrl_ops;
            std::vector<value_t> well_ctrl_ops_derivs;

			index_t n_well_ctrl_ops = w->control.get_n_well_ctrl_ops();

			well_ctrl_ops.resize(n_well_ctrl_ops);
			well_ctrl_ops_derivs.resize(n_well_ctrl_ops * n_vars);

            state.assign(X.begin() + upstream_idx * w->n_block_size + w->P_VAR, X.begin() + upstream_idx * w->n_block_size + w->P_VAR + n_vars);
            w->well_ctrl_etor_ad->evaluate_with_derivatives(state, block_idx, well_ctrl_ops, well_ctrl_ops_derivs);


            //uint8_t c = component_index[0];
            double ders_term, vals_term;
            for (uint8_t v = 0; v < n_vars; v++)
            {
                ders_term = 0.0;
                vals_term = 0.0;

                index_t p_idx = observation_rate_type * w->n_phases;  // by default it is volumetric rate
                for (std::string phase : w->phase_names)
                {
                    index_t p = 0;  // the index of the phase in observation data set
                    for (std::string opt_phase : prod_phase_name)
                    {
                        if (opt_phase == phase)
                        {
                            // adding minus sign on "q_Q" to move Temp_dj_dx to the right hand side of eq.(18) and eq.(19), Tian et al. 2015  https://doi.org/10.1016/j.petrol.2021.109911
                            ders_term += well_ctrl_ops_derivs[p_idx * n_vars + v] * p_diff * w->well_transmissibility * (-q_Q[ww][p]);
                            vals_term += well_ctrl_ops[p_idx] * w->well_transmissibility * (-q_Q[ww][p]);
                        }
                        p++;
                    }
                    p_idx++;
                }

                // corresponding to ms_well::check_constraints
				if (w->control.get_well_control_type() == well_control_iface::BHP)  // BHP control
                {
                    Temp_dj_dx[upstream_idx * n_vars + v] += -ders_term;
                    if (v == 0)  // derivatives w.r.t. pressure
                    {
                        Temp_dj_dx[w->well_body_idx * n_vars + v] += vals_term;
                    }
                }
                else  // rate control
                {
                    //;  // all zero

                    Temp_dj_dx[upstream_idx * n_vars + v] += -ders_term;
                    if (v == 0)  // derivatives w.r.t. pressure
                    {
                        Temp_dj_dx[w->well_body_idx * n_vars + v] += vals_term;
                        Temp_dj_dx[w->well_head_idx * n_vars + v] += -vals_term; // add extra term on well head
                    }
                }


            }
            ww++;
        }
    }




	if (objfun_inj_phase_rate)
	{
		index_t upstream_idx;
        ww = 0;
        ms_well* w;
        for (std::string well_ : inj_well_name)
        {
            //for (ms_well* well : wells)
            //{
            //    if (well->name == well_)
            //    {
            //        w = well;
            //    }
            //}

			// source-term wells, as in the production branch above. The sign is the
			// opposite one because the objective negates the simulated *production* rates
			// and leaves the injection rates alone.
			if (add_source_well_dj_dx(well_, inj_phase_name, q_inj_Q[ww], -1.0))
			{
				ww++;
				continue;
			}

			// recover the well definition from forward simulation, e.g. control and constraints
			w = nullptr;
			idx_well = 0;
			for (ms_well* well : wells)
			{
				if (well->name == well_)
				{
					w = &(well_control_arr[idx_sim_ts][idx_well]);
				}
				idx_well++;
			}
			if (!w)
				throw std::runtime_error("objective references injector '" + well_
				                         + "', which is neither an ms_well nor a source well");

			// find upstream state
			value_t p_diff = X[w->well_head_idx * w->n_block_size + w->P_VAR] - X[w->well_body_idx * w->n_block_size + w->P_VAR];
			if (p_diff > 0)
				upstream_idx = w->well_head_idx; // injector
			else
				upstream_idx = w->well_body_idx; // producer

			std::vector<value_t> state;
			std::vector<index_t> block_idx = { 0 };
			std::vector<value_t> well_ctrl_ops;
			std::vector<value_t> well_ctrl_ops_derivs;

			index_t n_well_ctrl_ops = w->control.get_n_well_ctrl_ops();

			well_ctrl_ops.resize(n_well_ctrl_ops);
			well_ctrl_ops_derivs.resize(n_well_ctrl_ops * n_vars);

			state.assign(X.begin() + upstream_idx * w->n_block_size + w->P_VAR, X.begin() + upstream_idx * w->n_block_size + w->P_VAR + n_vars);
			w->well_ctrl_etor_ad->evaluate_with_derivatives(state, block_idx, well_ctrl_ops, well_ctrl_ops_derivs);


			//uint8_t c = component_index[0];
			double ders_term, vals_term;
			for (uint8_t v = 0; v < n_vars; v++)
			{
				ders_term = 0.0;
				vals_term = 0.0;

				index_t p_idx = observation_rate_type * w->n_phases;  // by default it is volumetric rate
				for (std::string phase : w->phase_names)
				{
                    index_t p = 0;  // the index of the phase in observation data set
					for (std::string opt_phase : inj_phase_name)
					{
						if (opt_phase == phase)
						{
                            // adding minus sign on "q_inj_Q" to move Temp_dj_dx to the right hand side of eq.(18) and eq.(19), Tian et al. 2015  https://doi.org/10.1016/j.petrol.2021.109911
							ders_term += well_ctrl_ops_derivs[p_idx * n_vars + v] * p_diff * w->well_transmissibility * (-q_inj_Q[ww][p]);
							vals_term += well_ctrl_ops[p_idx] * w->well_transmissibility * (-q_inj_Q[ww][p]);
						}
                        p++;
					}
                    p_idx++;
				}

				if (w->control.get_well_control_type() == well_control_iface::BHP)  // BHP control
				{
					Temp_dj_dx[upstream_idx * n_vars + v] += ders_term;
					if (v == 0)  // derivatives w.r.t. pressure
					{
						Temp_dj_dx[w->well_body_idx * n_vars + v] += -vals_term;
					}
				}
				else  // rate control
				{
					//;  // all zero

					Temp_dj_dx[upstream_idx * n_vars + v] += ders_term;
					if (v == 0)  // derivatives w.r.t. pressure
					{
						Temp_dj_dx[w->well_body_idx * n_vars + v] += -vals_term;
						Temp_dj_dx[w->well_head_idx * n_vars + v] += vals_term;
					}
				}
			}
            ww++;
        }
	}

	if (objfun_BHP)
	{
        index_t upstream_idx;
        ww = 0;
        ms_well* w;
		for (std::string well_ : BHP_well_name)
		{
            //for (ms_well* well : wells)
            //{
            //    if (well->name == well_)
            //    {
            //        w = well;
            //    }
            //}

			// recover the well definition from forward simulation, e.g. control and constraints
			idx_well = 0;
			for (ms_well* well : wells)
			{
				if (well->name == well_)
				{
					w = &(well_control_arr[idx_sim_ts][idx_well]);
				}
				idx_well++;
			}

            // adding minus sign on "bhp_BHP" to move Temp_dj_dx to the right hand side of eq.(18) and eq.(19), Tian et al. 2015  https://doi.org/10.1016/j.petrol.2021.109911
			// corresponding to ms_well::check_constraints
			if (w->control.get_well_control_type() == well_control_iface::BHP)  // BHP control
			{
				index_t v = 0;  // derivatives w.r.t. pressure
				Temp_dj_dx[w->well_head_idx * n_vars + v] += 0 * (-bhp_BHP[ww]);
				//Temp_dj_dx[w->well_head_idx * n_vars + v] += 1 * (-bhp_BHP[ww]);
			}
			else  // rate control
			{
				index_t v = 0;  // derivatives w.r.t. pressure
				Temp_dj_dx[w->well_head_idx * n_vars + v] += 1 * (-bhp_BHP[ww]);

			}
			ww++;
		}
	}


	if (objfun_well_tempr)
	{
        index_t upstream_idx;
        ww = 0;
        ms_well* w;
		for (std::string well_ : well_tempr_name)
		{
            for (ms_well* well : wells)
            {
                if (well->name == well_)
                {
                    w = well;
                }
            }

			// find upstream state
			value_t p_diff = X[w->well_head_idx * w->n_block_size + w->P_VAR] - X[w->well_body_idx * w->n_block_size + w->P_VAR];
			if (p_diff > 0)
				upstream_idx = w->well_head_idx; // injector
			else
				upstream_idx = w->well_body_idx; // producer


			if (w->thermal)  // for thermal super_engine_cpu and super_engine_mp_cpu
			{
				index_t v = n_vars - 1;  // derivatives w.r.t. temperature
				Temp_dj_dx[upstream_idx * n_vars + v] += 1 * (-wt_WT[ww]);
			}
			else
			{
				std::vector<value_t> state;
				std::vector<index_t> block_idx = { 0 };
				std::vector<value_t> well_ctrl_ops;
				std::vector<value_t> well_ctrl_ops_derivs;

				index_t n_well_ctrl_ops = w->control.get_n_well_ctrl_ops();

				well_ctrl_ops.resize(n_well_ctrl_ops);
				well_ctrl_ops_derivs.resize(n_well_ctrl_ops * n_vars);

				state.assign(X.begin() + upstream_idx * w->n_block_size + w->P_VAR, X.begin() + upstream_idx * w->n_block_size + w->P_VAR + n_vars);
				w->well_ctrl_etor_ad->evaluate_with_derivatives(state, block_idx, well_ctrl_ops, well_ctrl_ops_derivs);

				double ders_term, vals_term;
				for (uint8_t v = 0; v < n_vars; v++)
				{
					ders_term = 0.0;
					vals_term = 0.0;

					index_t p_idx = 0;  // the index of the phase in DARTS model definition
					for (std::string phase : w->phase_names)
					{
						if (phase == "temperature")
						{
							// adding minus sign on "wt_WT" to move Temp_dj_dx to the right hand side of eq.(18) and eq.(19), Tian et al. 2015  https://doi.org/10.1016/j.petrol.2021.109911
							ders_term += well_ctrl_ops_derivs[p_idx * n_vars + v] * (-wt_WT[ww]);
							//vals_term += rates[p] * (-wt_WT[ww]);
						}
						p_idx++;
					}

					Temp_dj_dx[upstream_idx * n_vars + v] += ders_term;
				}
			}

			ww++;
		}
	}


	if (objfun_temperature)
	{
		// evaluate the customized operators and their derivatives
		if (customize_operator)
		{
			index_t r = idx_customized_operator;
			index_t result = acc_flux_op_set_list[r]->evaluate_with_derivatives(X, customize_block_idxs[r], op_vals_arr_customized, op_ders_arr_customized);
			if (result < 0)
				return 0;
		}


		for (index_t b = 0; b < mesh->n_res_blocks; b++)
		{
			for (index_t v = 0; v < n_vars; v++)
			{
                // adding minus sign on "tempr_TEMPR" to move Temp_dj_dx to the right hand side of eq.(18) and eq.(19), Tian et al. 2015  https://doi.org/10.1016/j.petrol.2021.109911
				Temp_dj_dx[b * n_vars + v] += op_ders_arr_customized[b * n_vars + v] * (-tempr_TEMPR[b]);
			}
		}
	}

	if (objfun_customized_op)
	{
		// evaluate the customized operators and their derivatives
		if (customize_operator)
		{
			index_t r = idx_customized_operator;
			index_t result = acc_flux_op_set_list[r]->evaluate_with_derivatives(X, customize_block_idxs[r], op_vals_arr_customized, op_ders_arr_customized);
			if (result < 0)
				return 0;
		}


		for (index_t b = 0; b < mesh->n_res_blocks; b++)
		{
			for (index_t v = 0; v < n_vars; v++)
			{
                // adding minus sign on "op_OP" to move Temp_dj_dx to the right hand side of eq.(18) and eq.(19), Tian et al. 2015  https://doi.org/10.1016/j.petrol.2021.109911
				Temp_dj_dx[b * n_vars + v] += op_ders_arr_customized[b * n_vars + v] * (-op_OP[b]);
			}
		}
	}


	return 0;
};

int engine_base::print_timestep(value_t time, value_t deltat, index_t n_newton, index_t n_linear,
								value_t newton_residual, value_t well_residual)
{
	double estimate;
	int hour, min, sec;
	const std::string line = "-------------------------------------------------------------------------------------------------------------\n";

	estimate = timer->get_timer();
	hour = estimate / 3600;
	estimate -= hour * 3600;
	min = estimate / 60;
	estimate -= min * 60;
	sec = estimate;

	auto fmt = [](const char *format, ...) -> std::string {
		va_list args;
		va_start(args, format);
		int n = vsnprintf(nullptr, 0, format, args);
		va_end(args);
		std::string s(n, '\0');
		va_start(args, format);
		vsnprintf(&s[0], n + 1, format, args);
		va_end(args);
		return s;
	};

	std::string msg = fmt("T = %g, DT = %g, NI = %d, LI = %d, RES = %.1e (%.1e), CFL=%.3lf (ELAPSED %02d:%02d:%02d",
			time, deltat, n_newton, n_linear, newton_residual, well_residual, CFL_max, hour, min, sec);
	if (full_step_timer.timer && t < stop_time)
	{
		if (!full_step_timer.timer)
		{
			full_step_timer.start();
			t_full_step = t;
		}
		else
		{
			estimate = full_step_timer.get_timer() / (t - t_full_step) * (stop_time - t);
			hour = estimate / 3600;
			estimate -= hour * 3600;
			min = estimate / 60;
			estimate -= min * 60;
			sec = estimate;
			msg += fmt(", REMAINING %02d:%02d:%02d", hour, min, sec);
		}
	}
	std::cout << line << " " << msg << " )\n" << line << std::flush;

	return 0;
}

/*!
 @details

	This procedure prints all statistics of simultion run

 @note The statistics includes the following items:
  - total timesteps n_timesteps_total,
  - wasted timesteps n_timesteps_wasted,
  - total number of Neton iterations n_newton_total,
  - number of wated Newton iterations n_newton_wasted,
  - number of linear iterations n_linear_total,
  - number of waterd linear iterations n_linear_wasted
  - extended OBL statistics
  */

int engine_base::print_stat()
{
	index_t r_code = 0;
	char buffer[10240];

	// Widened to uint16_t: at NC=30 / NP=3 thermal get_n_ops() returns up to 273,
	// which overflows char (also printed via %d below).
	const uint16_t n_ops = get_n_ops();

	r_code += sprintf(buffer, "\n");
	// cumulative timestep/newton/linear statistics are tracked and printed by the
	// Python nonlinear solver (darts.nonlinear_solvers.NonlinearSolver.stats)

	r_code += sprintf(buffer + r_code, "---OBL Statistics---\n");
	r_code += sprintf(buffer + r_code, "Number of operators: %d\n", n_ops);

	// Unbounded (adaptive) grids report axis_n_points == 0 and n_points_total == 0
	// (there is no finite supporting-point count). Guard the "% generated" division and
	// print the absolute generated count instead.
	{
		const int n_pts_axis0 = acc_flux_op_set_list[0]->get_axis_n_points(0);
		const uint64_t n_total = acc_flux_op_set_list[0]->get_n_points_total();
		const uint64_t n_used = acc_flux_op_set_list[0]->get_n_points_used();
		if (n_pts_axis0 > 0)
			r_code += sprintf(buffer + r_code, "Number of points: %d\n", n_pts_axis0);
		else
			r_code += sprintf(buffer + r_code, "Number of points: unbounded (adaptive grid)\n");
		r_code += sprintf(buffer + r_code, "Number of interpolations: %" PRIu64 " \n", acc_flux_op_set_list[0]->get_n_interpolations());
		if (n_total > 0)
			r_code += sprintf(buffer + r_code, "Number of points generated: %" PRIu64 " (%.3f%%)\n", n_used, (n_used * 100.0 / n_total));
		else
			r_code += sprintf(buffer + r_code, "Number of points generated: %" PRIu64 "\n", n_used);
	}
	//r_code += sprintf(buffer + r_code, "Number of hypercubes used: %lu (%.3f%%)\n", acc_flux_op_set_list[0]->get_n_hypercubes_used(), (acc_flux_op_set_list[0]->get_n_hypercubes_used() * 100.0 / acc_flux_op_set_list[0]->get_n_hypercubes_total()));
	/*
	r_code += sprintf (buffer + r_code, "OMIPS: %.4lf \n", acc_flux_op_set->get_n_interpolations() / interpolation_timer / 1000000);
	r_code += sprintf (buffer + r_code, "Parse me: %d %d %d %.4lf %.4lf %.4lf %.4lf  %d %d %d %d %d %d %.4lf\n", n_timesteps_total, n_newton_total, n_linear_total, total_timer, assemble_timer, \
	linear_setup_timer, linear_solve_timer, (2 * nc), acc_flux_op_set->get_resolution(), acc_flux_op_set->get_n_interpolations(),  \
	acc_flux_op_set->get_n_points_used(), acc_flux_op_set->get_n_hypercubes_used(), acc_flux_op_set->get_n_hypercubes_total(), \
	acc_flux_op_set->get_n_interpolations() / interpolation_timer / 1000000);
	*/
	std::cout << buffer << std::flush;

	std::string timer_stat;
	timer->print("", timer_stat);
	std::cout << timer_stat << std::flush;

	return 0;
}

/*!
 @details

	This method adds averaged and accumulated phase rates over the period since the last report call till current moment
	(possibly spannin over several timesteps) to time_data_report array.

  */

int engine_base::report()
{
	double t_prev_report = 0;
	int average_start_ts = 0;

	// if that`s true then there is nothing to average
	if (time_data.empty())
		return -1;

	// get the time of previous report if any
	if (!time_data_report.empty())
	{
		t_prev_report = time_data_report["time"].back();
	}

	// find the ts correspondent to the first date after the previous report (go backwards)
	for (int ts = time_data["time"].size() - 1; ts >= 0; ts--)
	{
		if (time_data["time"][ts] <= t_prev_report)
		{
			average_start_ts = ts + 1;
			break;
		}
	}

	// still nothing to average
	if (average_start_ts == time_data["time"].size())
		return -1;

	//adjoint method
	if (opt_history_matching)
	{
		X_t_report.push_back(X);
		dt_t_report.push_back(t - t_prev_report);
		t_t_report.push_back(t);
		//Jacobian->write_matrix_to_file("jac_forward_simulation.csr");
		//write_vector_to_file("rhs_forward_simulation.rhs", RHS);
	}

	// evaluate the customized operators and their derivatives -- adjoint method
	if (customize_operator)
	{
		index_t r = idx_customized_operator;
		index_t result = acc_flux_op_set_list[r]->evaluate_with_derivatives(X, customize_block_idxs[r], op_vals_arr_customized, op_ders_arr_customized);
		if (result < 0)
			return 0;

		time_data_report_customized.push_back(op_vals_arr_customized);
	}

	for (auto c : time_data)
	{
		std::string name;
		std::vector<value_t> data;
		value_t total_volume = 0;
		std::tie(name, data) = c;
		std::string search_str = "rate (m3/day)";

		// look only for phase volumetric rates
		if (name.find(search_str) != std::string::npos)
		{
			std::string acc_vol = name.substr(0, name.size() - search_str.size()) + " acc volume (m3)";
			std::string vol = name.substr(0, name.size() - search_str.size()) + " volume (m3)";

			// sum over the computational timesteps
			for (int ts = average_start_ts; ts < time_data["time"].size(); ts++)
			{
				if (ts == 0)
					total_volume += data[ts] * time_data["time"][ts];
				else
					total_volume += data[ts] * (time_data["time"][ts] - time_data["time"][ts - 1]);
			}
			// only positive values
			total_volume = fabs(total_volume);
			time_data_report[name].push_back(total_volume / (t - t_prev_report));
			time_data_report[vol].push_back(total_volume);
			if (time_data_report[acc_vol].size() > 0)
			{
				time_data_report[acc_vol].push_back(total_volume + time_data_report[acc_vol].back());
			}
			else
			{
				time_data_report[acc_vol].push_back(total_volume);
			}
		}
		else
		{
			for (int ts = time_data["time"].size()-1; ts < time_data["time"].size(); ts++)
			{
				time_data_report[name].push_back(data[ts]);
			}
		}
	}

	return 0;
}

void engine_base::average_operator(std::vector<value_t> &av_op)
{
	for (int c = 0; c < n_vars; c++)
	{
		av_op[c] = 0;
	}
	for (int i = 0; i < mesh->n_res_blocks; i++)
	{
		for (int c = 0; c < n_vars; c++)
		{
			av_op[c] += op_vals_arr[i * n_ops + c];
		}
	}
	for (int c = 0; c < n_vars; c++)
	{
		av_op[c] /= mesh->n_res_blocks;
	}
}

double
engine_base::calc_newton_residual_L1()
{
	double residual = 0;
	std::vector<value_t> res(n_vars, 0);
	std::vector<value_t> norm(n_vars, 0);

	for (int i = 0; i < mesh->n_res_blocks; i++)
	{
		for (int c = 0; c < n_vars; c++)
		{
			res[c] += RHS[i * n_vars + c];
			norm[c] += PV[i] * op_vals_arr[i * n_ops + c];
		}
	}
	for (int c = 0; c < n_vars; c++)
	{
		residual = max_keep_nan(residual, fabs(res[c]) / safe_denominator(norm[c]));
	}

	return residual;
}

double
engine_base::calc_newton_residual_L2()
{
	double residual = 0;
	std::vector<value_t> res(n_vars, 0);
	std::vector<value_t> norm(n_vars, 0);

	for (int i = 0; i < mesh->n_res_blocks; i++)
	{
		for (int c = 0; c < n_vars; c++)
		{
			res[c] += RHS[i * n_vars + c] * RHS[i * n_vars + c];
			norm[c] += (PV[i] * op_vals_arr[i * n_ops + c]) * (PV[i] * op_vals_arr[i * n_ops + c]);
		}
	}
	for (int c = 0; c < n_vars; c++)
	{
		residual = max_keep_nan(residual, sqrt(res[c] / safe_denominator(norm[c])));
	}

	return residual;
}

double
engine_base::calc_newton_residual_Linf()
{
	double residual = 0, norm;
	// Linf norm

	for (int i = 0; i < mesh->n_res_blocks; i++)
	{
		for (int c = 0; c < n_vars; c++)
		{
			norm = PV[i] * op_vals_arr[i * n_ops + c];
			residual = max_keep_nan(residual, fabs(RHS[i * n_vars + c]) / safe_denominator(norm));
		}
	}

	return residual;
}

double
engine_base::calc_well_residual_L1()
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

				res[v] += fabs(RHS[(w->well_body_idx + i_w) * n_vars + v]);
				norm[v] += (PV[w->well_body_idx + i_w] * av_op[v]);
			}
		}
		// and then add RHS for well control equations
		for (int v = 0; v < n_vars; v++)
		{
			// well constraints should not be normalized, so pre-multiply it by norm
			res[v] += fabs(RHS[w->well_head_idx * n_vars + v]) * PV[w->well_body_idx] * av_op[v];
		}
	}

	for (int v = 0; v < n_vars; v++)
	{
		residual = max_keep_nan(residual, fabs(res[v]) / safe_denominator(norm[v]));
	}

	return residual;
}

double
engine_base::calc_well_residual_L2()
{
	double residual_epm_well = 0;
	std::vector<value_t> res(n_vars, 0);
	std::vector<value_t> norm(n_vars, 0);

	std::vector<value_t> av_op(n_vars, 0);
	average_operator(av_op);

	for (ms_well *w : wells)
	{
		if (w->ms_type == ms_well::MS_Type::EPM)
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
				res[v] += RHS[w->well_head_idx * n_vars + v] * RHS[w->well_head_idx * n_vars + v] * PV[w->well_body_idx] * av_op[v] * PV[w->well_body_idx] * av_op[v];
			}
		}
	}

	for (int v = 0; v < n_vars; v++)
	{
		residual_epm_well = max_keep_nan(residual_epm_well, sqrt(res[v] / safe_denominator(norm[v])));
	}

	return residual_epm_well;
}

double
engine_base::calc_well_residual_Linf()
{
	double residual = 0, res;

	std::vector<value_t> av_op(n_vars, 0);
	average_operator(av_op);

	for (ms_well *w : wells)
	{
		int nperf = w->perforations.size();
		for (int ip = 0; ip < nperf; ip++)
			for (int v = 0; v < n_vars; v++)
			{
				index_t i_w, i_r;
				value_t wi, wid;
				std::tie(i_w, i_r, wi, wid) = w->perforations[ip];

				value_t denom = PV[w->well_body_idx + i_w] * av_op[v];
				res = fabs(RHS[(w->well_body_idx + i_w) * n_vars + v]) / safe_denominator(denom);
				residual = max_keep_nan(residual, res);
			}

		for (int v = 0; v < n_vars; v++)
		{
			res = fabs(RHS[w->well_head_idx * n_vars + v]);
			residual = max_keep_nan(residual, res);
		}
	}

	return residual;
}

double
engine_base::calc_newton_residual()
{

	switch (residual_norm_type)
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
	{
		return calc_newton_residual_L2();
	}
	}
}

/**
 * @brief Compute a single scalar residual for the coupled well-reservoir system having only DFM wells.
 *
 * This function turns the full RHS (all reservoir and well blocks and variables) into one
 * nonnegative number that can be used as a convergence indicator.
 *
 * Behavior depends on the selected method:
 *
 * Method 1 (method == 1):
 *   - L2 norm
 *
 * Method 2 (method == 2):
 *   - Infinity norm
 *   - Ignores reservoir cells/well segments with extremely large volume (volume >= 1e10), since
 *     their residual is not meaningful and can cause misleading convergence behavior
 *     (e.g., when a very large reservoir block is used to model a standalone well).
 *
 * @param method Selects the residual aggregation method (1 or 2).
 * @return scalar residual.
 */
double
engine_base::calc_coupled_well_reservoir_residual(int method)
{
	double residual = 0;

	if (method == 1)   // Method 1 (L2 norm)
	{
		std::vector<value_t> res(n_vars, 0);
		std::vector<value_t> norm(n_vars, 0);

		for (int i = 0; i < mesh->n_blocks; i++)
		{
			for (int c = 0; c < n_vars; c++)
			{
				res[c] += RHS[i * n_vars + c] * RHS[i * n_vars + c];
				norm[c] += (PV[i] * op_vals_arr[i * n_ops + c]) * (PV[i] * op_vals_arr[i * n_ops + c]);
			}
		}
		for (int c = 0; c < n_vars; c++)
		{
			residual = max_keep_nan(residual, sqrt(res[c] / safe_denominator(norm[c])));
		}
	}
	else if (method == 2)   // Method 2 (Infinity norm)
	{
		value_t max_res = 0;

		for (int i = 0; i < mesh->n_res_blocks; i++)
		{
			if (mesh->volume[i] < 1e10)   // The residual of an extremely large block is not important. I did this because when I used a very large reservoir block for having a standalone well
				// model, the residual of the reservoir block changed and it created convergence problems.
			{
				for (int c = 0; c < n_vars; c++)
				{
					max_res = max_keep_nan(max_res, std::abs(RHS[i * n_vars + c]));
				}
			}
		}
		for (ms_well* w : wells)
		{
			if (w->ms_type == ms_well::MS_Type::DFM)
			{
				for (int i = w->well_head_idx; i < (w->well_head_idx + w->num_segments); i++)
				{
					if (mesh->volume[i] < 1e10)
					{
						for (int c = 0; c < n_vars; c++)
						{
							max_res = max_keep_nan(max_res, std::abs(RHS[i * n_vars + c]));
						}
					}
				}
			}
		}

		residual = max_res;
	}

	return residual;
}

double
engine_base::calc_well_residual()
{

	switch (residual_norm_type)
	{
	case sim_params::L1:
	{
		return calc_well_residual_L1();
	}
	case sim_params::L2:
	{
		return calc_well_residual_L2();
	}
	case sim_params::LINF:
	{
		return calc_well_residual_Linf();
	}
	default:
	{
		return calc_well_residual_L2();
	}
	}
}

//#define NORMAL_ZC //If you want to use logtransform of zc, i.e. X = [P, log(z1), ..., log(znc-1)] instead of [P, z1, ..., znc-1], comment this line!

// Staged nonlinear-update kernels. Each guards its own applicability so the
// Python nonlinear solver can compose them into a pre-update pipeline driven
// by the solver spec (darts.nonlinear_solvers); apply_newton_update() below
// remains the legacy composite with identical behavior.

void engine_base::correct_composition()
{
	timer->node["newton update"].node["composition correction"].start();
	if (nc > 1)
	{
	  if (log_transform == 1)
	  {
		apply_composition_correction_new(X, dX);
	  }
	  else
	  {
		apply_composition_correction(X, dX);
	  }
	}
	timer->node["newton update"].node["composition correction"].stop();
}

void engine_base::correct_chop_global()
{
	if (n_solid > 0)
	{
	  apply_local_chop_correction_with_solid(X, dX);
	}
	else
	{
	  if (log_transform == 1)
	  {
		apply_global_chop_correction_new(X, dX);
	  }
	  else
	  {
		apply_global_chop_correction(X, dX);
	  }
	}
}

void engine_base::correct_chop_local()
{
	// apply local chop only if number of components is 2 and more
	if (nc <= 1)
	  return;
	if (n_solid > 0)
	{
	  apply_local_chop_correction_with_solid(X, dX);
	}
	else
	{
	  if (log_transform == 1)
	  {
		apply_local_chop_correction_new(X, dX);
	  }
	  else
	  {
		apply_local_chop_correction(X, dX);
	  }
	}
}

void engine_base::correct_obl_axes()
{
	// apply only if interpolation is used for derivatives
	// make decision based on only the first region
	if (op_axis_min[0].size() > 0)
		apply_obl_axis_local_correction(X, dX);
}


void engine_base::correct_thermal()
{
	// Apply thermal variable correction when the PH formulation with a multi-component fluid is used.
	if (state_spec >= StateSpecification::PH && n_vars > 2)
	{
		apply_thermal_var_correction(X, dX);
	}
}

int engine_base::apply_update(value_t dt)
{
	// make newton update
	auto newton_update_coefficient_copy = this->newton_update_coefficient;
	std::transform(X.begin(), X.end(), dX.begin(), X.begin(),
	  [newton_update_coefficient_copy](double x, double dx) {
		return x - newton_update_coefficient_copy * dx;
	  });
	this->newton_update_coefficient = 1.0;

	return 0;
}

int engine_base::apply_newton_update(value_t dt)
{
	correct_composition();

	if (newton_chop_mode == sim_params::NEWTON_GLOBAL_CHOP)
	{
	  correct_chop_global();
	}
	else if (newton_chop_mode == sim_params::NEWTON_LOCAL_CHOP)
	{
	  correct_chop_local();
	}

	correct_obl_axes();
	correct_thermal();

	return apply_update(dt);
}

/**
 * @brief Apply correction of thermal variable when the engine is used with enthalpy/entropy as the primary variable
 *
 * Correction procedure follows the following logic:
 *  Step 0:
 *      Apply Newton-Raphson increments to the solution
 *  Step 1:
		Check if the thermal variable of the cell is out of OBL bounds.
 *      If it is below the H_min/S_min bound, replace it with H_min/S_min
 *      If it is above the H_max/S_max bound, replace it with H_max/S_max
 *  Step 2:
 *      Use the cell pressure and T_min/T_max specified by the user to calculate H_min/S_min/H_max/S_max
 *      If the state of the cell corresponds to a T < T_min, project thermal variable to T_min using ThermalVarOperator: H(P, T_min, z)/S(P, T_min, z)
 *      If the state of the cell corresponds to a T > T_max, project thermal variable to T_max using ThermalVarOperator: H(P, T_max, z)/S(P, T_max, z)
 *  Step 3:
 * 		(Needs further investigation) Chop Newton update if temperature increment by the Newton step is larger than a certain dT_max
 *
 * This function is applicable if the engine is used with enthalpy/entropy as the primary variable.
 *
 * @return void.
 */
void engine_base::apply_thermal_var_correction(std::vector<value_t>& X, std::vector<value_t>& dX)
{
	// Hook method: The classes that need this method will override it (e.g., engine_super_cpu)
}

void engine_base::build_Xop()
{
	// Compose the extended OBL state Xop = [X | Xhistory] for every reservoir cell and every boundary cell.
	// Reservoir entries take their Newton unknowns from X and their history values from Xhistory;
	// boundary entries take unknowns from mesh->pz_bounds and history values from mesh->Xhistory_bounds.
	// No-op when the engine reports n_history == 0.
	const uint8_t n_history = get_n_history();
	if (n_history == 0)
		return;

	const uint8_t n_vars_ = get_n_vars();
	const uint8_t n_state = n_vars_ + n_history;
	const index_t n_blocks = mesh->n_blocks;
	const index_t n_bounds = mesh->n_bounds;

	// Reservoir cells: copy the primary Newton variables in their native order, then append
	// history slots from Xhistory.
	for (index_t i = 0; i < n_blocks; i++)
	{
		for (uint8_t v = 0; v < n_vars_; v++)
			Xop[i * n_state + v] = X[i * n_vars_ + v];
		for (uint8_t h = 0; h < n_history; h++)
			Xop[i * n_state + n_vars_ + h] = Xhistory[i * n_history + h];
	}

	// Boundary cells: the Python/physics side is responsible for filling mesh->pz_bounds with
	// the n_vars boundary primary values (P, Z_1..Z_{NC-1}, [T]) and mesh->Xhistory_bounds with the
	// n_history history values. If Xhistory_bounds is empty, fall back to zero history at the boundary.
	if (n_bounds > 0)
	{
		const bool have_bound_his = mesh->Xhistory_bounds.size() >= (size_t)n_bounds * n_history;
		for (index_t i = 0; i < n_bounds; i++)
		{
			const index_t dst = (n_blocks + i) * n_state;
			for (uint8_t v = 0; v < n_vars_; v++)
				Xop[dst + v] = mesh->pz_bounds[i * n_vars_ + v];
			for (uint8_t h = 0; h < n_history; h++)
				Xop[dst + n_vars_ + h] = have_bound_his ? mesh->Xhistory_bounds[i * n_history + h] : 0.0;
		}
	}
}

void engine_base::project_xop_ders()
{
	// Drop derivatives w.r.t. history columns. History values are not Newton unknowns, so the
	// assembly kernels only need the n_vars-wide column block per operator per cell.
	// The destination op_ders_arr is sized by the derived engine (n_blocks for FVM engines,
	// n_blocks + n_bounds for MPFA/mech engines); derive the cell count from that size.
	const uint8_t n_history = get_n_history();
	if (n_history == 0)
		return;

	// n_ops_ widened to uint16_t: super-engine returns up to 273 at NC=30 / NP=3 thermal.
	const uint16_t n_ops_ = get_n_ops();
	const uint8_t n_vars_ = get_n_vars();
	const uint8_t n_state = n_vars_ + n_history;
	const index_t row_small = n_ops_ * n_vars_;
	const index_t row_full  = n_ops_ * n_state;
	const index_t n_cells = (index_t)(op_ders_arr.size() / row_small);

	for (index_t i = 0; i < n_cells; i++)
		for (index_t op = 0; op < n_ops_; op++)
			for (index_t v = 0; v < n_vars_; v++)
				op_ders_arr[i * row_small + op * n_vars_ + v] =
					op_ders_arr_ext[i * row_full + op * n_state + v];
}

void engine_base::apply_composition_correction(std::vector<value_t>& Xi)
{
	// Apply normalization of compositions X
	double sum_z, last_z;
	bool z_corrected;
	std::vector<int> var_corrections(n_vars, 0);
	index_t n_solid_corrected = 0, n_fluid_corrected = 0;

	// Check all compositions, apply projection to have last_z = min_sim_z if last_z < min_sim_z
	index_t n_compositions = Xi.size() / this->n_vars;
	for (index_t i = 0; i < n_compositions; i++)
	{
		index_t index0 = i * n_vars + z_var_idx;

		/* ---- check solid compositions ---- */
		sum_z = 0.;
		z_corrected = false;
		for (index_t c = 0; c < n_solid; c++)
		{
			if (Xi[index0 + c] < min_sim_z)
			{
				Xi[index0 + c] = min_sim_z;
				z_corrected = true;
				var_corrections[c]++;
			}
			else if (Xi[index0 + c] > max_sim_z)
			{
				Xi[index0 + c] = max_sim_z;
				z_corrected = true;
				var_corrections[c]++;
			}
			sum_z += Xi[index0 + c];
		}
		// check the "last composition" (minerals, 1 - sum(minerals))
		last_z = 1. - sum_z;
		if (last_z < min_sim_z)
		{
			last_z = (sum_z > max_sim_z) ? sum_z * min_sim_z : min_sim_z;
			z_corrected = true;
			var_corrections[nc - 1]++;
		}
		sum_z += last_z;
		// correction
		if (z_corrected)
		{
			// normalize compositions and set appropriate update
			for (index_t c = 0; c < n_solid; c++)
			{
				Xi[index0 + c] = Xi[index0 + c] / sum_z;
			}
			n_solid_corrected++;
		}
		/* ---- end check solid compositions ---- */

		/* ---- check fluid compositions ---- */
		sum_z = 0.;
		z_corrected = false;
		for (index_t c = n_solid; c < nc - 1; c++)
		{
			if (Xi[index0 + c] < min_sim_z)
			{
				Xi[index0 + c] = min_sim_z;
				z_corrected = true;
				var_corrections[c]++;
			}
			else if (Xi[index0 + c] > max_sim_z)
			{
				Xi[index0 + c] = max_sim_z;
				z_corrected = true;
				var_corrections[c]++;
			}
			sum_z += Xi[index0 + c];
		}
		// check the last composition
		last_z = 1. - sum_z;
		if (last_z < min_sim_z)
		{
			last_z = (sum_z > max_sim_z) ? sum_z * min_sim_z : min_sim_z;
			z_corrected = true;
			var_corrections[nc - 1]++;
		}
		sum_z += last_z;
		// correction
		if (z_corrected)
		{
			// normalize compositions and set appropriate update
			for (index_t c = n_solid; c < nc - 1; c++)
			{
				Xi[index0 + c] = Xi[index0 + c] / sum_z;
			}
			n_fluid_corrected++;
		}
		/* ---- end check fluid compositions ---- */
	}
	if (n_solid_corrected || n_fluid_corrected)
	{
		std::string var_corrections_str = "";
		for (int v = 0; v < n_vars; v++)
		{
			var_corrections_str += std::to_string(var_corrections[v]) + " ";
		}
		std::cout << "Composition correction applied to solid in " << n_solid_corrected <<
		  " block(s), to fluid in " << n_fluid_corrected << " block(s) with var corrections: "
		  << var_corrections_str << '\n';
	}
}

void engine_base::apply_composition_correction(std::vector<value_t>& X, std::vector<value_t>& dX)
{
	double sum_z, new_z;
	index_t nb = mesh->n_blocks;
	bool z_corrected;
	std::vector<int> var_corrections(n_vars, 0);
	index_t n_solid_corrected = 0, n_fluid_corrected = 0;

	for (index_t i = 0; i < nb; i++)
	{
		/* ---- check solid compositions ---- */
		sum_z = 0.;
		z_corrected = false;
		for (index_t c = 0; c < n_solid; c++)
		{
			new_z = X[i * n_vars + z_var_idx + c] - dX[i * n_vars + z_var_idx + c];

			if (new_z < min_sim_z)
			{
			  	new_z = min_sim_z;
			  	z_corrected = true;
				var_corrections[c]++;
			}
			else if (new_z > max_sim_z)
			{
			  	new_z = max_sim_z;
			  	z_corrected = true;
				var_corrections[c]++;
			}
			sum_z += new_z;
		}
		// check the "last composition" (minerals, 1 - sum(minerals))
		new_z = 1. - sum_z;
		if (new_z < min_sim_z)
		{
			new_z = (sum_z > max_sim_z) ? sum_z * min_sim_z : min_sim_z;
		  	z_corrected = true;
			var_corrections[nc - 1]++;
		}
		sum_z += new_z;
		// correction
		if (z_corrected)
		{
		  	// normalize compositions and set appropriate update
		  	for (index_t c = 0; c < n_solid; c++)
		  	{
				new_z = X[i * n_vars + z_var_idx + c] - dX[i * n_vars + z_var_idx + c];

				new_z = std::max(min_sim_z, new_z);
				new_z = std::min(max_sim_z, new_z);

				new_z = new_z / sum_z;
				dX[i * n_vars + z_var_idx + c] = X[i * n_vars + z_var_idx + c] - new_z;
		  	}
		  	n_solid_corrected++;
		}
		/* ---- end check solid compositions ---- */

		/* ---- check fluid compositions ---- */
		sum_z = 0.;
		z_corrected = false;
		for (index_t c = n_solid; c < nc - 1; c++)
		{
			new_z = X[i * n_vars + z_var_idx + c] - dX[i * n_vars + z_var_idx + c];
			if (new_z < min_sim_z)
			{
				new_z = min_sim_z;
				z_corrected = true;
				var_corrections[c]++;
			}
			else if (new_z > max_sim_z)
			{
				new_z = max_sim_z;
				z_corrected = true;
				var_corrections[c]++;
			}
			sum_z += new_z;
		}
		// check the last composition
		new_z = 1. - sum_z;
		if (new_z < min_sim_z)
		{
			new_z = (sum_z > max_sim_z) ? sum_z * min_sim_z : min_sim_z;
			z_corrected = true;
			var_corrections[nc - 1]++;
		}
		sum_z += new_z;
		// correction
		if (z_corrected)
		{
			// normalize compositions and set appropriate update
			for (index_t c = n_solid; c < nc - 1; c++)
			{
				new_z = X[i * n_vars + z_var_idx + c] - dX[i * n_vars + z_var_idx + c];

				new_z = std::max(min_sim_z, new_z);
				new_z = std::min(max_sim_z, new_z);

				new_z = new_z / sum_z;
				dX[i * n_vars + z_var_idx + c] = X[i * n_vars + z_var_idx + c] - new_z;
			}
			n_fluid_corrected++;
		}
		/* ---- end check fluid compositions ---- */
	}
	if (n_solid_corrected || n_fluid_corrected)
	{
		std::string var_corrections_str = "";
		for (int v = 0; v < n_vars; v++)
		{
			var_corrections_str += std::to_string(var_corrections[v]) + " ";
		}
		std::cout << "Composition correction applied to solid in " << n_solid_corrected <<
		  " block(s), to fluid in " << n_fluid_corrected << " block(s) with var corrections: "
		  << var_corrections_str << '\n';
	}
}

void engine_base::apply_composition_correction_(std::vector<value_t> &X, std::vector<value_t> &dX)
{
	double sum_z, new_z, old_last_z, new_last_z, neg_z, frac;
	index_t nb = mesh->n_blocks;
	std::vector<int> var_corrections(n_vars, 0);
	index_t n_solid_corrected = 0, n_fluid_corrected = 0, c_min;
	bool z_corrected = false;

	for (index_t i = 0; i < nb; i++)
	{
		/* ---- check solid compositions ---- */
		new_last_z = 1.;
		neg_z = min_sim_z;
		c_min = -1;
		for (index_t c = 0; c < n_solid; c++)
		{
			new_z = X[i * n_vars + z_var_idx + c] - dX[i * n_vars + z_var_idx + c];
			new_last_z -= new_z; // keep track of last component
			// find smallest component < min_z
			if (new_z < neg_z)
			{
				neg_z = new_z;
				c_min = c;
			}
		}

		if (new_last_z < neg_z) // check if last component is the smallest < min_z
		{
			old_last_z = 1.;
			double last_dz = 0.;
			for (index_t c = 0; c < n_solid; c++)
			{
				old_last_z -= X[i * n_vars + z_var_idx + c];
				last_dz += dX[i * n_vars + z_var_idx + c]; // find update for the last component
			}

			if (std::fabs(last_dz) > 1e-16)
			{
			  	// compute fraction of update to be at min_sim_z
			  	frac = (min_sim_z - old_last_z) / (last_dz);
				for (index_t c = 0; c < n_solid; c++)
				{
					dX[i * n_vars + z_var_idx + c] *= frac;
				}
				z_corrected = true;
				var_corrections[nc - 1]++;
			  	n_solid_corrected++;
			}
			else
			{
				// Fraction would blow up dX; Project composition to have last_z = min_sim_z
				std::vector<value_t> Xi(n_vars, 0.);
				for (index_t c = 0; c < nc-1; c++)
				{
					Xi[z_var_idx + c] = X[i * n_vars + z_var_idx + c] - dX[i * n_vars + z_var_idx + c];
				}
				this->apply_composition_correction(Xi);
				for (index_t c = 0; c < nc-1; c++)
				{
					dX[i * n_vars + z_var_idx + c] = X[i * n_vars + z_var_idx + c] - Xi[z_var_idx + c];
				}
			}
		}
		else if (c_min >= 0)
		{
			if (std::fabs(dX[i * n_vars + z_var_idx + c_min]) > 1e-16)
			{
				// compute fraction of update to be at min_sim_z
				frac = -(min_sim_z - X[i * n_vars + z_var_idx + c_min]) / (dX[i * n_vars + z_var_idx + c_min]);

				// correct update to be at min_sim_z for the smallest component
				for (index_t c = 0; c < n_solid; c++)
				{
					dX[i * n_vars + z_var_idx + c] *= frac;
				}
				z_corrected = true;
				var_corrections[c_min]++;
			  	n_solid_corrected++;
			}
		}
		/* ---- end check solid compositions ---- */

		/* ---- check fluid compositions ---- */
		new_last_z = 1.;
		neg_z = min_sim_z;
		c_min = -1;
		for (index_t c = n_solid; c < nc - 1; c++)
		{
			new_z = X[i * n_vars + z_var_idx + c] - dX[i * n_vars + z_var_idx + c];
			new_last_z -= new_z; // keep track of last component
			// find smallest component < min_z
			if (new_z < neg_z)
			{
				neg_z = new_z;
				c_min = c;
			}
		}

		if (new_last_z < neg_z) // check if last component is the smallest < min_z
		{
			old_last_z = 1.;
			double last_dz = 0.;
			for (index_t c = n_solid; c < nc - 1; c++)
			{
				old_last_z -= X[i * n_vars + z_var_idx + c];
				last_dz += dX[i * n_vars + z_var_idx + c]; // find update for the last component
			}

			if (std::fabs(last_dz) > 1e-16)
			{
			  	// compute fraction of update to be at min_sim_z
			  	frac = (min_sim_z - old_last_z) / (last_dz);
				for (index_t c = n_solid; c < nc - 1; c++)
				{
					dX[i * n_vars + z_var_idx + c] *= frac;
				}
				z_corrected = true;
				var_corrections[nc - 1]++;
			  	n_fluid_corrected++;
			}
			else
			{
				// Fraction would blow up dX; Project composition to have last_z = min_sim_z
				std::vector<value_t> Xi(n_vars, 0.);
				for (index_t c = 0; c < nc-1; c++)
				{
					Xi[z_var_idx + c] = X[i * n_vars + z_var_idx + c] - dX[i * n_vars + z_var_idx + c];
				}
				this->apply_composition_correction(Xi);
				for (index_t c = 0; c < nc-1; c++)
				{
					dX[i * n_vars + z_var_idx + c] = X[i * n_vars + z_var_idx + c] - Xi[z_var_idx + c];
				}
			}
		}
		else if (c_min >= 0)
		{
			if (std::fabs(dX[i * n_vars + z_var_idx + c_min]) > 1e-16)
			{
				// compute fraction of update to be at min_sim_z
				frac = -(min_sim_z - X[i * n_vars + z_var_idx + c_min]) / (dX[i * n_vars + z_var_idx + c_min]);

			  	// correct update to be at min_sim_z for the smallest component
			  	for (index_t c = n_solid; c < nc - 1; c++)
				{
					dX[i * n_vars + z_var_idx + c] *= frac;
				}
				z_corrected = true;
				var_corrections[c_min]++;
			  	n_fluid_corrected++;
			}
		}
		/* ---- end check fluid compositions ---- */
	}

	if (n_solid_corrected || n_fluid_corrected)
	{
		std::string var_corrections_str = "";
		for (int v = 0; v < n_vars; v++)
		{
			var_corrections_str += std::to_string(var_corrections[v]) + " ";
		}
		std::cout << "Composition correction applied to solid in " << n_solid_corrected <<
		  " block(s), to fluid in " << n_fluid_corrected << " block(s) with var corrections: "
		  << var_corrections_str << '\n';
	}
}

void engine_base::apply_composition_correction_new(std::vector<value_t> &X, std::vector<value_t> &dX)
{
	double sum_z, new_z, temp_sum, min_count;
	std::vector<value_t> check_vec;
	index_t nb = mesh->n_blocks;
	bool z_corrected;
	std::vector<int> var_corrections(n_vars, 0);
	index_t n_corrected = 0;

	// Check if solving for the log-transform or regular composition:
	if (log_transform == 0)
	{
		// No log-transform is applied to nonlinear unknowns (compositions only), proceed normally:
		for (index_t i = 0; i < nb; i++)
		{
			sum_z = 0;
			temp_sum = 0;		  // sum of any composition not set to z_min
			min_count = 0;		  // number of times a composition is set to z_min
			check_vec.resize(nc); // vector that holds 0 for z_c > z_min && 1 for z_c = z_min
			z_corrected = false;

			// check all but one composition in grid block
			for (index_t c = 0; c < nc - 1; c++)
			{
				new_z = X[i * n_vars + z_var_idx + c] - dX[i * n_vars + z_var_idx + c];

				if (new_z < min_sim_z)
				{
					//new_z = min_sim_z * (1 + min_sim_z);  //TODO: check if this update is consistent!
					new_z = min_sim_z; //TODO: check if this update is consistent!
					z_corrected = true;
					check_vec[c] = 1;
					min_count += 1;
					var_corrections[c]++;
				}
				else if (new_z > max_sim_z)
				{
					new_z = max_sim_z;
					z_corrected = true;
					temp_sum += new_z;
					var_corrections[c]++;
				}
				else
				{
					temp_sum += new_z;
				}
				sum_z += new_z;
			}

			// check the last composition
			new_z = 1 - sum_z;
			if (new_z < min_sim_z)
			{
				//new_z = min_sim_z * (1 + min_sim_z);  //TODO: check if this update is consistent!
				new_z = min_sim_z;
				z_corrected = true;
				check_vec[nc - 1] = 1;
				min_count += 1;
				var_corrections[nc - 1]++;
			}
			else
			{
				temp_sum += new_z;
			}
			sum_z += new_z;

			if (z_corrected)
			{
				// normalize compositions and set appropriate update
				for (index_t c = 0; c < nc - 1; c++)
				{
					new_z = X[i * n_vars + z_var_idx + c] - dX[i * n_vars + z_var_idx + c];

					//new_z = std::max(min_sim_z * (1 + min_sim_z), new_z);  //TODO: check if this update is consistent!
					new_z = std::max(min_sim_z, new_z);
					new_z = std::min(max_sim_z, new_z);

					if (check_vec[c] != 1)
					{
						//new_z = new_z / temp_sum * (1 - min_count * min_sim_z * (1 + min_sim_z));
						new_z = new_z / temp_sum * (1 - min_count * min_sim_z);
					}

					dX[i * n_vars + z_var_idx + c] = X[i * n_vars + z_var_idx + c] - new_z;
				}
				n_corrected++;
			}
			check_vec.clear();
		}
	}
	else if (log_transform == 1)
	{
		// Log-transform is applied to nonlinear unknowns (compositions only), transform back composition exp(log(zc)) to apply correction:
		for (index_t i = 0; i < nb; i++)
		{
			sum_z = 0;
			temp_sum = 0;		  // sum of any composition not set to z_min
			min_count = 0;		  // number of times a composition is set to z_min
			check_vec.resize(nc); // vector that holds 0 for z_c > z_min && 1 for z_c = z_min
			z_corrected = false;

			// check all but one composition in grid block
			for (char c = 0; c < nc - 1; c++)
			{
				new_z = exp(X[i * n_vars + z_var_idx + c] - dX[i * n_vars + z_var_idx + c]); //log based composition

				if (new_z < min_sim_z)
				{
					//new_z = min_sim_z * (1 + min_sim_z);  //TODO: check if this update is consistent!
					new_z = min_sim_z;
					z_corrected = true;
					check_vec[c] = 1;
					min_count += 1;
					var_corrections[c]++;
				}
				else if (new_z > max_sim_z)
				{
					new_z = max_sim_z;
					z_corrected = true;
					temp_sum += new_z;
					var_corrections[c]++;
				}
				else
				{
					temp_sum += new_z;
				}
				sum_z += new_z;
			}

			// check the last composition
			new_z = 1 - sum_z;
			if (new_z < min_sim_z)
			{
				//new_z = min_sim_z * (1 + min_sim_z);  //TODO: check if this update is consistent!
				new_z = min_sim_z;
				z_corrected = true;
				check_vec[nc - 1] = 1;
				min_count += 1;
				var_corrections[nc - 1]++;
			}
			else
			{
				temp_sum += new_z;
			}
			sum_z += new_z;

			if (z_corrected)
			{
				// normalize compositions and set appropriate update
				for (char c = 0; c < nc - 1; c++)
				{
					new_z = exp(X[i * n_vars + z_var_idx + c] - dX[i * n_vars + z_var_idx + c]); //log based composition

					//new_z = std::max(min_sim_z * (1 + min_sim_z), new_z);  //TODO: check if this update is consistent!
					new_z = std::max(min_sim_z, new_z);
					new_z = std::min(max_sim_z, new_z);

					if (check_vec[c] != 1)
					{
						//new_z = new_z / temp_sum * (1 - min_count * min_sim_z * (1 + min_sim_z));
						new_z = new_z / temp_sum * (1 - min_count * min_sim_z);
					}

					dX[i * n_vars + z_var_idx + c] = log(exp(X[i * n_vars + z_var_idx + c]) / new_z); //log based composition
				}
				n_corrected++;
			}
			check_vec.clear();
		}
	}

	if (n_corrected)
	{
		std::string var_corrections_str = "";
		for (int v = 0; v < n_vars; v++)
		{
			var_corrections_str += std::to_string(var_corrections[v]) + " ";
		}
		std::cout << "Composition correction applied in " << n_corrected
		  << " block(s) with var corrections: " << var_corrections_str << std::endl;
	}
}

void engine_base::apply_global_chop_correction(std::vector<value_t> &X, std::vector<value_t> &dX)
{
	double max_ratio = 0;
	index_t n_vars_total = X.size();

	for (index_t i = 0; i < n_vars_total; i++)
	{
		if (fabs(X[i]) > 1e-4)
		{
			double ratio = fabs(dX[i]) / fabs(X[i]);
			max_ratio = (max_ratio < ratio) ? ratio : max_ratio;
		}
	}

	if (max_ratio > newton_chop_factor)
	{
		std::cout << "Apply global chop with max changes = " << max_ratio << "\n";
		for (size_t i = 0; i < n_vars_total; i++)
			dX[i] *= newton_chop_factor / max_ratio;
	}
}

void engine_base::apply_global_chop_correction_new(std::vector<value_t> &X, std::vector<value_t> &dX)
{
	double max_ratio = 0;
	index_t n_vars_total = X.size();
	double temp_zc = 0;
	double temp_dz = 0;

	if (log_transform == 0)
	{
		for (index_t i = 0; i < n_vars_total; i++)
		{
			if (fabs(X[i]) > 1e-4)
			{
				double ratio;
				ratio = fabs(dX[i]) / fabs(X[i]);
				max_ratio = (max_ratio < ratio) ? ratio : max_ratio;
			}
		}

		if (max_ratio > newton_chop_factor)
		{
			std::cout << "Apply global chop with max changes = " << max_ratio << "\n";
			for (size_t i = 0; i < n_vars_total; i++)
			{
				dX[i] *= newton_chop_factor / max_ratio;
			}
		}
	}
	else if (log_transform == 1)
	{
		for (index_t i = 0; i < n_vars_total; i++)
		{
			if (fabs(X[i]) > 1e-4)
			{
				double ratio;
				if (i % nc == 0)
				{
					ratio = fabs(dX[i]) / fabs(X[i]);
				}
				else
				{
					temp_zc = exp(X[i] - dX[i]);
					temp_dz = exp(X[i]) - temp_zc;
					ratio = fabs(temp_dz) / fabs(exp(X[i]));
				}
				max_ratio = (max_ratio < ratio) ? ratio : max_ratio;
			}
		}

		if (max_ratio > newton_chop_factor)
		{
			std::cout << "Apply global chop with max changes = " << max_ratio << "\n";
			for (size_t i = 0; i < n_vars_total; i++)
			{
				dX[i] *= newton_chop_factor / max_ratio; //log based composition
			}
		}
	}
}

void engine_base::apply_local_chop_correction(std::vector<value_t> &X, std::vector<value_t> &dX)
{
	value_t max_dx = newton_chop_factor;
	value_t ratio, dx;
	index_t n_corrected = 0;

	for (int i = 0; i < mesh->n_blocks; i++)
	{
		ratio = 1.0;
		old_z[nc - 1] = 1.0;
		new_z[nc - 1] = 1.0;
		for (int j = 0; j < nc - 1; j++)
		{
			old_z[j] = X[i * n_vars + j + z_var_idx];
			old_z[nc - 1] -= old_z[j];
			new_z[j] = old_z[j] - dX[i * n_vars + j + z_var_idx];
			new_z[nc - 1] -= new_z[j];
		}

		for (int j = 0; j < nc; j++)
		{
			dx = fabs(new_z[j] - old_z[j]);
			if (dx > 0.0001) // if update is not too small
			{
				ratio = std::min<value_t>(ratio, max_dx / dx); // update the ratio
			}
		}

		if (ratio < 1.0) // perform chopping if ratio is below 1.0
		{
			n_corrected++;
			for (int j = z_var_idx; j < z_var_idx + nc - 1; j++)
			{
				dX[i * n_vars + j] *= ratio;
			}
		}
	}
	if (n_corrected)
		std::cout << "Local chop applied in " << n_corrected << " block(s)" << std::endl;
}

void engine_base::apply_local_chop_correction_with_solid(std::vector<value_t> &X, std::vector<value_t> &dX)
{
	value_t max_dx = newton_chop_factor;
	value_t ratio, dx;
	index_t n_corrected = 0;
	uint8_t nc_fl = nc - n_solid;

	for (int i = 0; i < mesh->n_blocks; i++)
	{
		ratio = 1.0;
		old_z_fl[nc_fl - 1] = 1.0;
		new_z_fl[nc_fl - 1] = 1.0;
		for (int j = 0; j < nc_fl - 1; j++)
		{
			old_z_fl[j] = X[i * n_vars + j + z_var_idx + n_solid];
			old_z_fl[nc_fl - 1] -= old_z_fl[j];
			new_z_fl[j] = old_z_fl[j] - dX[i * n_vars + j + z_var_idx + n_solid];
			new_z_fl[nc_fl - 1] -= new_z_fl[j];
		}

		for (int j = 0; j < nc_fl; j++)
		{
			dx = fabs(new_z_fl[j] - old_z_fl[j]);
			if (dx > 0.0001) // if update is not too small
			{
				ratio = std::min<value_t>(ratio, max_dx / dx); // update the ratio
			}
		}

		if (ratio < 1.0) // perform chopping if ratio is below 1.0
		{
			n_corrected++;
			for (int j = z_var_idx + n_solid; j < z_var_idx + nc - 1; j++)
			{
				dX[i * n_vars + j] *= ratio;
			}
		}
	}
	if (n_corrected)
		std::cout << "Local chop applied in " << n_corrected << " block(s)" << std::endl;
}

void engine_base::apply_local_chop_correction_new(std::vector<value_t> &X, std::vector<value_t> &dX)
{
	value_t max_dx = newton_chop_factor;
	value_t ratio, dx;
	index_t n_corrected = 0;

	if (log_transform == 0)
	{
		for (int i = 0; i < mesh->n_blocks; i++)
		{
			ratio = 1.0;
			old_z[nc - 1] = 1.0;
			new_z[nc - 1] = 1.0;
			for (int j = 0; j < nc - 1; j++)
			{
				old_z[j] = X[i * n_vars + j + z_var_idx];
				old_z[nc - 1] -= old_z[j];

				new_z[j] = old_z[j] - dX[i * n_vars + j + z_var_idx];
				new_z[nc - 1] -= new_z[j];
			}

			for (int j = 0; j < nc; j++)
			{
				dx = fabs(new_z[j] - old_z[j]);
				if (dx > 0.0001) // if update is not too small
				{
					ratio = std::min<value_t>(ratio, max_dx / dx); // update the ratio
				}
			}

			if (ratio < 1.0) // perform chopping if ratio is below 1.0
			{
				n_corrected++;
				for (int j = z_var_idx; j < z_var_idx + nc - 1; j++)
				{
					dX[i * n_vars + j] *= ratio;
				}
			}
		}
	}
	else if (log_transform == 1)
	{
		std::cout << "!!!Using local chop for log-transform of variables is not tested properly, proceed with caution!!!" << std::endl;
		for (int i = 0; i < mesh->n_blocks; i++)
		{
			ratio = 1.0;
			old_z[nc - 1] = 1.0;
			new_z[nc - 1] = 1.0;
			for (int j = 0; j < nc - 1; j++)
			{
				old_z[j] = exp(X[i * n_vars + j + z_var_idx]); //log based composition
				old_z[nc - 1] -= old_z[j];

				new_z[j] = exp(log(old_z[j]) - dX[i * n_vars + j + z_var_idx]); //log based composition
				new_z[nc - 1] -= new_z[j];
			}

			for (int j = 0; j < nc; j++)
			{
				dx = fabs(new_z[j] - old_z[j]);
				if (dx > 0.0001) // if update is not too small
				{
					ratio = std::min<value_t>(ratio, max_dx / dx); // update the ratio
				}
			}

			if (ratio < 1.0) // perform chopping if ratio is below 1.0
			{
				n_corrected++;
				for (int j = z_var_idx; j < z_var_idx + nc - 1; j++)
				{
					dX[i * n_vars + j] *= log(exp(dX[i * n_vars + j]) * ratio); //log based composition
				}
			}
		}
	}
	if (n_corrected)
		std::cout << "Local chop applied in " << n_corrected << " block(s)" << std::endl;
}

void engine_base::correct_obl_axes(const std::vector<value_t> &axis_min, const std::vector<value_t> &axis_max)
{
	if (axis_min.size() != (size_t)n_vars || axis_max.size() != (size_t)n_vars)
	{
		std::cout << "OBL axis correction skipped: axis bounds size mismatch (expected " << (int)n_vars
				  << " values per axis)" << std::endl;
		return;
	}
	for (auto &region_bounds : op_axis_min)
		region_bounds = axis_min;
	for (auto &region_bounds : op_axis_max)
		region_bounds = axis_max;
	apply_obl_axis_local_correction(X, dX);
}

void engine_base::apply_obl_axis_local_correction(std::vector<value_t> &X, std::vector<value_t> &dX)
{
	double max_ratio = 0;
	index_t n_vars_total = X.size();
	index_t n_obl_fixes = 0;
	double eps = 1e-15;

	for (index_t i = 0; i < mesh->n_blocks; i++)
	{
		for (index_t v = 0; v < n_vars; v++)
		{
			// make sure state values are strictly inside (min;max) interval by using eps
			// otherwise index issues with interpolation can be caused
			value_t axis_min = op_axis_min[mesh->op_num[i]][v] + eps;
			value_t axis_max = op_axis_max[mesh->op_num[i]][v] - eps;
			value_t new_x = X[i * n_vars + v] - dX[i * n_vars + v];
			if (new_x > axis_max)
			{
				dX[i * n_vars + v] = X[i * n_vars + v] - axis_max;
				// output only for the first time
				if (n_obl_fixes == 0)
				{
					std::cout << "OBL axis correction: block " << i << " variable " << v << " shoots over axis limit of " << axis_max << " to " << new_x << std::endl;
				}
				n_obl_fixes++;
			}
			else if (new_x < axis_min)
			{
				dX[i * n_vars + v] = X[i * n_vars + v] - axis_min;
				// output only for the first time
				if (n_obl_fixes == 0)
				{
					std::cout << "OBL axis correction: block " << i << " variable " << v << " shoots under axis limit of " << axis_min << " to " << new_x << std::endl;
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

int engine_base::test_assembly(int n_times, int kernel_number, int dump_jacobian_rhs)
{
	// timestep does not matter
	double deltat = 1;
	timer->node["jacobian assembly"].timer = 0;
	timer->node["jacobian assembly"].node["kernel"].timer = 0;
	timer->node["jacobian assembly"].node["interpolation"].timer = 0;

	// Check well constraints.
	// Update injector wellhead states when the prescribed injection compositions change.
	check_constraints_and_update_wellhead_states(deltat);

	timer->node["jacobian assembly"].start();
	// evaluate all operators and their derivatives
	timer->node["jacobian assembly"].node["interpolation"].start();

	for (int i = 0; i < n_times; i++)
	{
		for (auto r = 0; r < acc_flux_op_set_list.size(); r++)
		{
			int result = acc_flux_op_set_list[r]->evaluate_with_derivatives(X, block_idxs[r], op_vals_arr, op_ders_arr);
			if (result < 0)
				return 0;
		}
	}
	timer->node["jacobian assembly"].node["interpolation"].stop();
	timer->node["jacobian assembly"].node["kernel"].start();

	for (int i = 0; i < n_times; i++)
	{
		// assemble jacobian

		assemble_jacobian_array(deltat, X, Jacobian, RHS);
	}
	timer->node["jacobian assembly"].node["kernel"].stop();
	timer->node["jacobian assembly"].stop();

	if (dump_jacobian_rhs)
	{
		char filename[1024];
#ifdef __GNUC__
		int status = -4;
		char *res = abi::__cxa_demangle(typeid(*this).name(), NULL, NULL, &status);
#else
		const char *res = typeid(*this).name();
#endif
		sprintf(filename, "%s_%d_jac.csr", res, kernel_number);
		Jacobian->write_matrix_to_file(filename);
		sprintf(filename, "%s_%d_rhs.vec", res, kernel_number);
		write_vector_to_file(filename, RHS);
	}

	printf("Average assembly %d: %e sec, interpolation %e sec, kernel %e\n", kernel_number, timer->node["jacobian assembly"].get_timer() / n_times,
		   timer->node["jacobian assembly"].node["interpolation"].get_timer() / n_times,
		   timer->node["jacobian assembly"].node["kernel"].get_timer() / n_times);
	//printf ("Average assembly kernel: %e sec\n", timer->node["test_assembly"].get_timer_gpu() / n_times);
	return 0;
}

int engine_base::test_spmv(int n_times, int kernel_number, int dump_result)
{
	timer->node["test_spmv"].timer = 0;
	timer->node["test_spmv"].start();
	for (int i = 0; i < n_times; i++)
	{
		Jacobian->matrix_vector_product(&X[0], &RHS[0]);
	}
	timer->node["test_spmv"].stop();
	printf("Average SPMV kernel: %e sec\n", timer->node["test_spmv"].get_timer() / n_times);
	return 0;
}

void engine_base::check_constraints_and_update_wellhead_states(value_t deltat)
{
	for (ms_well *w : wells)
	{
		if (w->check_constraints_and_update_wellhead_state(deltat, X, Xn))
			copy_wellhead_state_to_device(*w);
	}
}

int engine_base::assemble_linear_system(value_t deltat)
{
	int rc = prepare_assembly(deltat);
	return rc < 0 ? rc : finish_assembly(deltat);
}

int engine_base::prepare_assembly(value_t deltat)
{
	// Check well constraints.
	// Update injector wellhead states only when the prescribed injection compositions change.
	timer_node &assembly_timer = timer->node["jacobian assembly"];
	timer_node &interpolation_timer = assembly_timer.node["interpolation"];
	assembly_timer.start();
	check_constraints_and_update_wellhead_states(deltat);

	// evaluate all operators and their derivatives
	interpolation_timer.start();
	int result = 0;
	if (get_n_history() > 0)
	{
		build_Xop();
		for (int r = 0; r < (int)acc_flux_op_set_list.size() && result >= 0; r++)
			result = acc_flux_op_set_list[r]->evaluate_with_derivatives(Xop, block_idxs[r], op_vals_arr, op_ders_arr_ext);
		if (result >= 0)
			project_xop_ders();
	}
	else
	{
		for (int r = 0; r < (int)acc_flux_op_set_list.size() && result >= 0; r++)
			result = acc_flux_op_set_list[r]->evaluate_with_derivatives(X, block_idxs[r], op_vals_arr, op_ders_arr);
	}
	interpolation_timer.stop();
	assembly_timer.stop();
	return result < 0 ? -1 : 0;
}

int engine_base::finish_assembly(value_t deltat)
{
	timer->node["jacobian assembly"].start();
	assemble_jacobian_array(deltat, X, Jacobian, RHS);

	//Jacobian->write_matrix_to_file("jac_tpfa.txt");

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

int engine_base::solve_linear_equation()
{
	int r_code;
	char buffer[1024];
	last_linear_iters = 0;
	timer->node["linear solver setup"].start();
	r_code = linear_solver->setup(Jacobian);
	timer->node["linear solver setup"].stop();

	if (r_code)
	{
		sprintf(buffer, "ERROR: Linear solver setup returned %d \n", r_code);
		std::cout << buffer << std::flush;
		//Jacobian->write_matrix_to_file("jac_linear_setup_fail.csr");
		return 1;
	}

	timer->node["linear solver solve"].start();
	r_code = linear_solver->solve(&RHS[0], &dX[0]);
	timer->node["linear solver solve"].stop();
	r_code = check_linear_solution(r_code);

	if (print_linear_system) //changed this to write jacobian to file!
	{
	  const std::string matrix_filename = "jac_nc_dar_" + std::to_string(output_counter) + ".csr";
#ifdef OPENDARTS_LINEAR_SOLVERS
	  Jacobian->export_matrix_to_file(matrix_filename, opendarts::linear_solvers::sparse_matrix_export_format::csr);
#else
	  Jacobian->write_matrix_to_file_mm(matrix_filename.c_str());
#endif
	  //Jacobian->write_matrix_to_file(("jac_nc_dar_" + std::to_string(output_counter) + ".csr").c_str());
	  write_vector_to_file("jac_nc_dar_" + std::to_string(output_counter) + ".rhs", RHS);
	  write_vector_to_file("jac_nc_dar_" + std::to_string(output_counter) + ".sol", dX);
	  output_counter++;
	}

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
		last_linear_iters = linear_solver->get_n_iters();
		last_linear_residual = linear_solver->get_residual();
	}
	return 0;
}

int engine_base::post_newtonloop(value_t deltat, value_t time, index_t converged)
{
	if (!converged)
	{
		X = Xn;
	}
	else //convergence reached
	{
		// GPU engines mirror the accepted device state back to the host here
		// (no-op on CPU). Statistics accounting, the convergence verdict and
		// print_timestep moved to the Python nonlinear solver (!327).
		sync_host_data_for_accepted_step();
		time_data["time"].push_back(time + deltat);

		for (ms_well *w : wells)
		{
			if (w->ms_type == ms_well::MS_Type::EPM)
			{
				w->calc_rates(X, op_vals_arr, time_data);
			}
		}

		report_source_well_rates();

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

		Xn = X;
		if (keep_host_op_vals_n_mirror)
			op_vals_arr_n = op_vals_arr;
		t = time + deltat;

		// adjoint method
		if (opt_history_matching)
		{
			X_t.push_back(X);
			//dt_t.push_back(dt);
			//t_t.push_back(t);
			dt_t.push_back(deltat);
			t_t.push_back(time + deltat);
			if (is_mp)
			{
				Xop_t.push_back(Xop_mp);
			}
			//Jacobian->write_matrix_to_file("jac_forward_simulation.csr");
			//write_vector_to_file("rhs_forward_simulation.rhs", RHS);

			//char buff[100];
			//snprintf(buff, sizeof(buff), "Jacobian_fw_%d.txt", X_t.size()-1);
			//Jacobian->write_matrix_to_file(buff);


			// save the well definition from forward simulation, e.g. control and constraints
			std::vector<ms_well> well_arr;
			for (ms_well* w : wells)
			{
				well_arr.push_back(*(w));
			}

			well_control_arr.push_back(well_arr);

			// the same for the source wells: their bottom-hole pressure is prescribed and
			// generally varies with the schedule, so the backward sweep has to restore the
			// value this timestep actually ran with before it re-assembles
			std::vector<value_t> source_bhp;
			std::vector<char> source_injecting;
			source_bhp.reserve(source_wells.size());
			source_injecting.reserve(source_wells.size());
			for (const source_well& sw : source_wells)
			{
				source_bhp.push_back(sw.bhp);
				source_injecting.push_back(sw.is_injector ? 1 : 0);
			}
			source_well_bhp_t.push_back(source_bhp);
			source_well_injecting_t.push_back(source_injecting);
		}

		// evaluate the customized operators and their derivatives
		if (customize_operator)
		{
			index_t r = idx_customized_operator;
			index_t result = acc_flux_op_set_list[r]->evaluate_with_derivatives(X, customize_block_idxs[r], op_vals_arr_customized, op_ders_arr_customized);
			if (result < 0)
				return 0;

			time_data_customized.push_back(op_vals_arr_customized);
		}

	}
	return converged;
}
