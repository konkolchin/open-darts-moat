#include "conn_mesh.h"
#include <cmath>
#include <fstream>
#include <sstream>
#include <string>
#include <iostream>
#include <cmath>
#include <algorithm>
#include <numeric>
#include <stdexcept>
#include <type_traits>
#include <stdexcept>
#include <stdlib.h>
#include <assert.h>

using namespace std;
int
conn_mesh::init(std::vector<index_t>& block_m, std::vector<index_t>& block_p, std::vector<value_t>& tran, std::vector<value_t>& tranD)
{
  int diff_trans;

  diff_trans = tranD.size();
  n_conns = tran.size();

  one_way_block_m = block_m;
  one_way_block_p = block_p;
  one_way_tran = tran;
  one_way_tranD = tranD;

  n_res_blocks = *(std::max_element(one_way_block_m.begin(), one_way_block_m.end())) + 1;
  n_res_blocks = std::max(n_res_blocks, *(std::max_element(one_way_block_p.begin(), one_way_block_p.end())) + 1);

  n_blocks = n_res_blocks;
  n_one_way_conns = n_conns;
  n_one_way_conns_res = n_conns;

  // All the connections in the connection list until now are reservoir connections, so
  // one_way_is_dfm_conn is set to false for all reservoir connections in the following line.
  // This list can be updated when using the method conn_mesh::add_conn.
  one_way_is_dfm_conn.insert(one_way_is_dfm_conn.end(), n_one_way_conns_res, false);

  poro.resize(n_res_blocks);
  volume.resize(n_res_blocks);
  initial_state.resize(n_res_blocks * n_vars);
  op_num.assign(n_res_blocks, 0);
  depth.assign(n_res_blocks, 0);
  heat_capacity.assign(n_res_blocks, 0);
  rock_cond.assign(n_res_blocks, 0);

  // kinetic property
  kin_factor.assign(n_res_blocks, 1);  // if I want backwards compatibility with older version of python files I assume it needs to be filled with a 1 here (in case people don't actually use this factor!)

  // mobility multiplier
  mob_multiplier.assign(n_res_blocks * 2, 1);   // assume two phases present and default multiplier 1

  return 0;
}

int conn_mesh::init_weno_static(
  std::vector<index_t>& cell_candidate_offset,
  std::vector<index_t>& candidate_support_cell,
  std::vector<index_t>& candidate_support_kind,
  std::vector<value_t>& candidate_inverse,
  std::vector<value_t>& candidate_gamma,
  std::vector<index_t>& cell_dependency_offset,
  std::vector<index_t>& cell_dependency_cell,
  std::vector<index_t>& cell_status,
  std::vector<value_t>& one_way_face_reference_m,
  std::vector<value_t>& one_way_face_reference_p,
  std::vector<index_t>& one_way_face_status_m,
  std::vector<index_t>& one_way_face_status_p)
{
  const size_t n_candidates = candidate_gamma.size();
  const size_t n_res_connections = one_way_face_status_m.size();
  if (cell_candidate_offset.size() != static_cast<size_t>(n_res_blocks) + 1 ||
      cell_dependency_offset.size() != static_cast<size_t>(n_res_blocks) + 1 ||
      cell_status.size() != static_cast<size_t>(n_res_blocks) ||
      cell_candidate_offset.empty() || cell_candidate_offset.front() != 0 ||
      cell_candidate_offset.back() != static_cast<index_t>(n_candidates) ||
      candidate_support_cell.size() != 3 * n_candidates ||
      candidate_support_kind.size() != 3 * n_candidates ||
      candidate_inverse.size() != 9 * n_candidates ||
      cell_dependency_offset.front() != 0 ||
      cell_dependency_offset.back() != static_cast<index_t>(cell_dependency_cell.size()) ||
      one_way_face_status_p.size() != n_res_connections ||
      one_way_face_reference_m.size() != 3 * n_res_connections ||
      one_way_face_reference_p.size() != 3 * n_res_connections ||
      n_res_connections != static_cast<size_t>(n_one_way_conns_res))
    throw std::invalid_argument("Inconsistent WENO static array sizes");

  // Offsets must be monotonic non-decreasing so per-cell candidate/dependency
  // ranges are well formed; a malformed offset would otherwise silently produce
  // an empty range and degrade the cell to SPU without any diagnostic.
  for (index_t cell = 0; cell < n_res_blocks; ++cell)
    if (cell_candidate_offset[cell + 1] < cell_candidate_offset[cell] ||
        cell_dependency_offset[cell + 1] < cell_dependency_offset[cell])
      throw std::invalid_argument("WENO cell offsets must be non-decreasing");

  for (size_t candidate = 0; candidate < n_candidates; ++candidate)
  {
    if (!(candidate_gamma[candidate] > 0.0) || !std::isfinite(candidate_gamma[candidate]))
      throw std::invalid_argument("WENO linear weights must be finite and positive");
    for (index_t entry = 0; entry < 9; ++entry)
      if (!std::isfinite(candidate_inverse[9 * candidate + entry]))
        throw std::invalid_argument("WENO candidate inverse matrix must be finite");
    for (index_t support = 0; support < 3; ++support)
    {
      const index_t cell = candidate_support_cell[3 * candidate + support];
      const index_t kind = candidate_support_kind[3 * candidate + support];
      if (cell < 0 || cell >= n_res_blocks || kind < 0 || kind > 1)
        throw std::invalid_argument("Invalid WENO candidate support");
    }
  }

  weno_cell_candidate_offset = cell_candidate_offset;
  weno_candidate_support_cell = candidate_support_cell;
  weno_candidate_support_kind = candidate_support_kind;
  weno_candidate_inverse = candidate_inverse;
  weno_candidate_gamma = candidate_gamma;
  weno_cell_dependency_offset = cell_dependency_offset;
  weno_cell_dependency_cell = cell_dependency_cell;
  weno_cell_status = cell_status;
  one_way_weno_face_reference_m = one_way_face_reference_m;
  one_way_weno_face_reference_p = one_way_face_reference_p;
  one_way_weno_face_status_m = one_way_face_status_m;
  one_way_weno_face_status_p = one_way_face_status_p;
  weno_enabled = true;
  weno_finalized = false;
  return 0;
}

/*int
conn_mesh::init_mpfa(std::vector<index_t>& block_m,
                    std::vector<index_t>& block_p,
                    std::vector<index_t>& _fstencil,
                    std::vector<index_t>& _fst_offset,
                    std::vector<value_t>& _ftran,
					std::vector<value_t>& _rhs,
					index_t _n_matrix, index_t _n_bounds)
{
	n_vars = 1;
	n_conns = block_m.size();

    one_way_block_m = block_m;
    one_way_block_p = block_p;
    one_way_stencil = _fstencil;
    one_way_offset = _fst_offset;
    one_way_tran = _ftran;
	one_way_rhs = _rhs;

	n_res_blocks = n_matrix = _n_matrix;
	n_bounds = _n_bounds;

    n_blocks = n_res_blocks;
    n_one_way_conns = n_conns;
    n_one_way_conns_res = n_conns;

    poro.resize(n_res_blocks);
    volume.resize(n_res_blocks);
	initial_state.resize(n_res_blocks * n_vars);
    op_num.assign(n_res_blocks, 0);
    depth.assign(n_res_blocks + n_bounds, 0);
    heat_capacity.assign(n_res_blocks, 0);
    rock_cond.assign(n_res_blocks, 0);
	bc.resize(3 * n_bounds);
	f.resize(2 * n_res_blocks);

    // kinetic property
    kin_factor.assign(n_res_blocks, 1);  // if I want backwards compatibility with older version of python files I assume it needs to be filled with a 1 here (in case people don't actually use this factor!)

    return 0;
}*/

int
conn_mesh::init_mpfa(std::vector<index_t>& block_m,
	std::vector<index_t>& block_p,
	std::vector<index_t>& _fstencil,
	std::vector<index_t>& _fst_offset,
	std::vector<value_t>& _ftran,
	std::vector<value_t>& _rhs,
	std::vector<value_t>& _dtran,
	std::vector<value_t>& _htran,
	index_t _n_matrix, index_t _n_bounds, index_t _n_fracs, index_t _n_vars)
{
	n_vars = 1;
	n_conns = block_m.size();

	one_way_block_m = block_m;
	one_way_block_p = block_p;
	one_way_stencil = _fstencil;
	one_way_offset = _fst_offset;
	one_way_tran = _ftran;
	one_way_tranD = _dtran;
	one_way_tran_heat_cond = _htran;
	one_way_rhs = _rhs;

	n_matrix = _n_matrix;
	n_res_blocks = _n_matrix + _n_fracs;
	n_bounds = _n_bounds;

	n_blocks = n_res_blocks;
	n_one_way_conns = n_conns;
	n_one_way_conns_res = n_conns;

	poro.resize(n_res_blocks);
	volume.resize(n_res_blocks);
	initial_state.resize(n_res_blocks * n_vars);
	op_num.assign(n_res_blocks, 0);
	depth.assign(n_res_blocks + n_bounds, 0);
	heat_capacity.assign(n_res_blocks, 0);
	rock_cond.assign(n_res_blocks, 0);
	bc.resize(_n_vars * n_bounds);
	f.resize(_n_vars * n_res_blocks);

	// kinetic property
	kin_factor.assign(n_res_blocks, 1);  // if I want backwards compatibility with older version of python files I assume it needs to be filled with a 1 here (in case people don't actually use this factor!)

	return 0;
}

/*int
conn_mesh::init_mpfa(std::vector<index_t>& block_m,
	std::vector<index_t>& block_p,
	std::vector<index_t>& _fstencil,
	std::vector<index_t>& _fst_offset,
	std::vector<value_t>& _ftran,
	std::vector<value_t>& _rhs,
	std::vector<value_t>& _flux,
	index_t _n_matrix, index_t _n_bounds, index_t _n_fracs)
{
	n_vars = 1;
	n_conns = block_m.size();

	one_way_block_m = block_m;
	one_way_block_p = block_p;
	one_way_stencil = _fstencil;
	one_way_offset = _fst_offset;
	one_way_tran = _ftran;
	one_way_rhs = _rhs;
	one_way_flux = _flux;

	n_res_blocks = _n_matrix + _n_fracs;
	n_res_blocks = _n_matrix + _n_fracs;
	n_fracs = _n_fracs;
	n_bounds = _n_bounds;

	n_blocks = n_res_blocks;
	n_one_way_conns = n_conns;
	n_one_way_conns_res = n_conns;

	poro.resize(n_res_blocks);
	volume.resize(n_res_blocks);
	initial_state.resize(n_res_blocks * n_vars);
	op_num.assign(n_res_blocks, 0);
	depth.assign(n_res_blocks + n_bounds, 0);
	heat_capacity.assign(n_res_blocks, 0);
	rock_cond.assign(n_res_blocks, 0);
	bc.resize(3 * n_bounds);
	f.resize(2 * n_res_blocks);

	// kinetic property
	kin_factor.assign(n_res_blocks, 1);  // if I want backwards compatibility with older version of python files I assume it needs to be filled with a 1 here (in case people don't actually use this factor!)

	return 0;
}*/

int
conn_mesh::init_mpsa(std::vector<index_t>& block_m,
	std::vector<index_t>& block_p,
	std::vector<index_t>& _sstencil,
	std::vector<index_t>& _sst_offset,
	std::vector<value_t>& _stran,
	uint8_t _n_dim,
	index_t _n_matrix, index_t _n_bounds, index_t _n_fracs)
{
	n_vars = _n_dim;
	n_conns = block_m.size();

	one_way_block_m = block_m;
	one_way_block_p = block_p;
	one_way_stencil = _sstencil;
	one_way_offset = _sst_offset;
	one_way_tran = _stran;

	n_matrix = _n_matrix;
	n_fracs = _n_fracs;
	n_bounds = _n_bounds;
	n_res_blocks = n_matrix + n_fracs;
	n_blocks = n_res_blocks;
	n_one_way_conns = n_conns;
	n_one_way_conns_res = n_conns;

	poro.resize(n_res_blocks);
	volume.resize(n_res_blocks);
	displacement.resize(n_vars * n_res_blocks);
	op_num.assign(n_res_blocks, 0);
	depth.assign(n_res_blocks + n_bounds, 0);
	bc.resize((3 + n_vars) * n_bounds);
	f.resize(n_vars * n_res_blocks);

	return 0;
}

int
conn_mesh::init_mpsa(std::vector<index_t>& block_m,
	std::vector<index_t>& block_p,
	std::vector<index_t>& _sstencil,
	std::vector<index_t>& _sst_offset,
	std::vector<value_t>& _stran,
	std::vector<value_t>& _flux,
	uint8_t _n_dim,
	index_t _n_matrix, index_t _n_bounds, index_t _n_fracs)
{
	n_vars = _n_dim;
	n_conns = block_m.size();

	one_way_block_m = block_m;
	one_way_block_p = block_p;
	one_way_stencil = _sstencil;
	one_way_offset = _sst_offset;
	one_way_tran = _stran;
	one_way_flux = _flux;

	n_matrix = _n_matrix;
	n_fracs = _n_fracs;
	n_bounds = _n_bounds;
	n_res_blocks = n_matrix + n_fracs;
	n_blocks = n_res_blocks;
	n_one_way_conns = n_conns;
	n_one_way_conns_res = n_conns;

	poro.resize(n_res_blocks);
	volume.resize(n_res_blocks);
	displacement.resize(n_vars * n_res_blocks);
	op_num.assign(n_res_blocks, 0);
	depth.assign(n_res_blocks + n_bounds, 0);
	bc.resize((3 + n_vars) * n_bounds);
	f.resize(n_vars * n_res_blocks);

	return 0;
}

int
conn_mesh::init_pm(std::vector<index_t>& block_m,
	std::vector<index_t>& block_p,
	std::vector<index_t>& _stencil,
	std::vector<index_t>& _st_offset,
	std::vector<value_t>& _tran,
	std::vector<value_t>& _rhs,
	index_t _n_matrix, index_t _n_bounds, index_t _n_fracs)
{
	n_vars = 4;
	n_conns = block_m.size();

	one_way_block_m = block_m;
	one_way_block_p = block_p;
	one_way_stencil = _stencil;
	one_way_offset = _st_offset;
	one_way_tran = _tran;
	one_way_rhs = _rhs;

	n_matrix = _n_matrix;
	n_bounds = _n_bounds;
	n_fracs = _n_fracs;
	n_res_blocks = n_matrix + n_fracs;
	n_blocks = n_res_blocks;
	n_one_way_conns = n_conns;
	n_one_way_conns_res = n_conns;

	poro.resize(n_res_blocks);
	volume.resize(n_res_blocks);
	initial_state.resize(n_res_blocks * n_vars);
	displacement.resize(3 * n_res_blocks);
	op_num.assign(n_res_blocks, 0);
	depth.assign(n_res_blocks, 0);
	heat_capacity.assign(n_res_blocks, 0);
	rock_cond.assign(n_res_blocks, 0);
	bc.resize(n_vars * n_bounds);
	bc_n.resize(n_vars * n_bounds);
	bc_ref.resize(n_vars * n_bounds);
	f.resize(n_vars * n_res_blocks);

	return 0;
}

int
conn_mesh::init_pm(std::vector<index_t>& block_m,
	std::vector<index_t>& block_p,
	std::vector<index_t>& _stencil,
	std::vector<index_t>& _st_offset,
	std::vector<value_t>& _tran,
	std::vector<value_t>& _rhs,
	std::vector<value_t>& _tran_biot,
	std::vector<value_t>& _rhs_biot,
	index_t _n_matrix, index_t _n_bounds, index_t _n_fracs)
{
	n_vars = 4;
	n_conns = block_m.size();

	one_way_block_m = block_m;
	one_way_block_p = block_p;
	one_way_stencil = _stencil;
	one_way_offset = _st_offset;
	one_way_tran = _tran;
	one_way_rhs = _rhs;
	one_way_tran_biot = _tran_biot;
	one_way_rhs_biot = _rhs_biot;

	n_matrix = _n_matrix;
	n_bounds = _n_bounds;
	n_fracs = _n_fracs;
	n_res_blocks = n_matrix + n_fracs;
	n_blocks = n_res_blocks;
	n_one_way_conns = n_conns;
	n_one_way_conns_res = n_conns;

	poro.resize(n_res_blocks);
	volume.resize(n_res_blocks);
	initial_state.resize(n_res_blocks * n_vars);
	ref_pressure.resize(n_res_blocks);
	ref_eps_vol.resize(n_matrix);
	displacement.resize(3 * n_res_blocks);
	op_num.assign(n_res_blocks, 0);
	depth.assign(n_res_blocks + n_bounds, 0);
	heat_capacity.assign(n_res_blocks, 0);
	rock_cond.assign(n_res_blocks, 0);
	rock_compressibility.resize(n_res_blocks);
	bc.resize(4 * n_bounds);
	bc_n.resize(4 * n_bounds);
	bc_ref.resize(4 * n_bounds);
	fault_conn_id.resize(n_fracs);

	return 0;
}

int
conn_mesh::init_pm(std::vector<index_t>& block_m,
	std::vector<index_t>& block_p,
	std::vector<index_t>& _stencil,
	std::vector<index_t>& _st_offset,
	std::vector<value_t>& _tran,
	std::vector<value_t>& _rhs,
	std::vector<value_t>& _tran_biot,
	std::vector<value_t>& _rhs_biot,
	std::vector<value_t>& _tran_face,
	std::vector<value_t>& _rhs_face,
	index_t _n_matrix, index_t _n_bounds, index_t _n_fracs)
{
	n_vars = 4;
	n_conns = block_m.size();

	one_way_block_m = block_m;
	one_way_block_p = block_p;
	one_way_stencil = _stencil;
	one_way_offset = _st_offset;
	one_way_tran = _tran;
	one_way_rhs = _rhs;
	one_way_tran_biot = _tran_biot;
	one_way_rhs_biot = _rhs_biot;
	one_way_tran_face = _tran_face;
	one_way_rhs_face = _rhs_face;

	n_matrix = _n_matrix;
	n_bounds = _n_bounds;
	n_fracs = _n_fracs;
	n_res_blocks = n_matrix + n_fracs;
	n_blocks = n_res_blocks;
	n_one_way_conns = n_conns;
	n_one_way_conns_res = n_conns;

	poro.resize(n_res_blocks);
	volume.resize(n_res_blocks);
	initial_state.resize(n_res_blocks * n_vars);
	ref_pressure.resize(n_res_blocks);
	ref_eps_vol.resize(n_matrix);
	displacement.resize(3 * n_res_blocks);
	op_num.assign(n_res_blocks, 0);
	depth.assign(n_res_blocks + n_bounds, 0);
	heat_capacity.assign(n_res_blocks, 0);
	rock_cond.assign(n_res_blocks, 0);
	rock_compressibility.resize(n_res_blocks);
	bc.resize(4 * n_bounds);
	bc_n.resize(4 * n_bounds);
	bc_ref.resize(4 * n_bounds);
	fault_conn_id.resize(n_fracs);

	return 0;
}

int
conn_mesh::init_pm_mech_discretizer(
  std::vector<index_t>& block_m,
  std::vector<index_t>& block_p,
  std::vector<index_t>& _stencil,
  std::vector<index_t>& _st_offset,
  std::vector<value_t>& _hooke, std::vector<value_t>& _hooke_rhs,
  std::vector<value_t>& _biot, std::vector<value_t>& _biot_rhs,
  std::vector<value_t>& _darcy, std::vector<value_t>& _darcy_rhs,
  std::vector<value_t>& _vol_strain, std::vector<value_t>& _vol_strain_rhs,
  index_t _n_matrix, index_t _n_bounds, index_t _n_fracs)
{
  n_vars = 4;
  n_dim = 3;
  n_conns = block_m.size();

  one_way_block_m = block_m;
  one_way_block_p = block_p;
  one_way_stencil = _stencil;
  one_way_offset = _st_offset;

  one_way_hooke = _hooke;
  one_way_hooke_rhs = _hooke_rhs;
  one_way_biot = _biot;
  one_way_biot_rhs = _biot_rhs;
  one_way_darcy = _darcy;
  one_way_darcy_rhs = _darcy_rhs;
  one_way_vol_strain = _vol_strain;
  one_way_vol_strain_rhs = _vol_strain_rhs;

  n_matrix = _n_matrix;
  n_bounds = _n_bounds;
  n_fracs = _n_fracs;
  n_res_blocks = n_matrix + n_fracs;
  n_blocks = n_res_blocks;
  n_one_way_conns = n_conns;
  n_one_way_conns_res = n_conns;

  poro.resize(n_res_blocks);
  volume.resize(n_res_blocks);
  initial_state.resize(n_res_blocks * n_vars);
  ref_pressure.resize(n_res_blocks, 0.0);
  ref_eps_vol.resize(n_matrix, 0.0);
  displacement.resize(3 * n_res_blocks);
  op_num.assign(n_res_blocks, 0);
  depth.assign(n_res_blocks + n_bounds, 0);
  heat_capacity.assign(n_res_blocks, 0);
  rock_cond.assign(n_res_blocks, 0);
  rock_compressibility.resize(n_res_blocks);
  bc.resize(n_vars * n_bounds);
  bc_n.resize(n_vars * n_bounds);
  bc_ref.resize(n_vars * n_bounds);
  fault_conn_id.resize(n_fracs);

  return 0;
}

int
conn_mesh::init_pme_mech_discretizer(
  std::vector<index_t>& block_m,
  std::vector<index_t>& block_p,
  std::vector<index_t>& _stencil,
  std::vector<index_t>& _st_offset,
  std::vector<value_t>& _hooke, std::vector<value_t>& _hooke_rhs,
  std::vector<value_t>& _biot, std::vector<value_t>& _biot_rhs,
  std::vector<value_t>& _darcy, std::vector<value_t>& _darcy_rhs,
  std::vector<value_t>& _vol_strain, std::vector<value_t>& _vol_strain_rhs,
  std::vector<value_t>& _thermal_traction,
  std::vector<value_t>& _fourier,
  index_t _n_matrix, index_t _n_bounds, index_t _n_fracs)
{
  n_vars = 5;
  n_dim = 3;
  n_conns = block_m.size();

  one_way_block_m = block_m;
  one_way_block_p = block_p;
  one_way_stencil = _stencil;
  one_way_offset = _st_offset;

  one_way_hooke = _hooke;
  one_way_hooke_rhs = _hooke_rhs;
  one_way_biot = _biot;
  one_way_biot_rhs = _biot_rhs;
  one_way_darcy = _darcy;
  one_way_darcy_rhs = _darcy_rhs;
  one_way_vol_strain = _vol_strain;
  one_way_vol_strain_rhs = _vol_strain_rhs;
  one_way_thermal_traction = _thermal_traction;
  one_way_fourier = _fourier;

  n_matrix = _n_matrix;
  n_bounds = _n_bounds;
  n_fracs = _n_fracs;
  n_res_blocks = n_matrix + n_fracs;
  n_blocks = n_res_blocks;
  n_one_way_conns = n_conns;
  n_one_way_conns_res = n_conns;

  poro.resize(n_res_blocks);
  volume.resize(n_res_blocks);
  initial_state.resize(n_res_blocks * n_vars);
  ref_pressure.resize(n_res_blocks, 0.0);
  ref_temperature.resize(n_res_blocks, 0.0);
  ref_eps_vol.resize(n_matrix, 0.0);
  displacement.resize(3 * n_res_blocks);
  op_num.assign(n_res_blocks, 0);
  depth.assign(n_res_blocks + n_bounds, 0);
  heat_capacity.assign(n_res_blocks, 0);
  rock_cond.assign(n_res_blocks, 0);
  th_poro.resize(n_res_blocks);
  rock_compressibility.resize(n_res_blocks);
  bc.resize(n_vars * n_bounds);
  bc_n.resize(n_vars * n_bounds);
  bc_ref.resize(n_vars * n_bounds);
  fault_conn_id.resize(n_fracs);

  return 0;
}

int
conn_mesh::add_conn(index_t block_m, index_t block_p, value_t trans, value_t transD, bool is_dfm_conn_)
{
  one_way_block_m.push_back (block_m);
  one_way_block_p.push_back (block_p);
  one_way_tran.push_back (trans);
  if (one_way_tranD.size())
    one_way_tranD.push_back (transD);
  one_way_is_dfm_conn.push_back(is_dfm_conn_);

  n_conns++;
  return 0;
}

int
conn_mesh::add_conn_block(index_t block_m, index_t block_p, value_t trans, value_t transD, const uint8_t P_VAR, value_t grav_rhs)
{
  // for pm_discretizer output
  vector<value_t> tblock_pos(n_vars * n_vars, 0.0), tblock_neg(n_vars * n_vars, 0.0),
				trhs(n_vars, 0.0), tblock_zero(n_vars * n_vars, 0.0);
  tblock_pos[P_VAR * n_vars + P_VAR] = trans;
  tblock_neg[P_VAR * n_vars + P_VAR] = -trans;
  // for mech_discretizer output
  vector<value_t> hooke_zeros(n_dim * n_vars, 0.0), vec_3d(n_dim, 0.0), vec_nvars(n_vars);

  // m -> p
  one_way_block_m.push_back(block_m);
  one_way_block_p.push_back(block_p);
  one_way_stencil.push_back(block_p);
  one_way_stencil.push_back(block_m);
  one_way_offset.push_back(one_way_stencil.size());

  if (one_way_tran.size())
  {
	one_way_tran.insert(one_way_tran.end(), tblock_neg.begin(), tblock_neg.end());
	one_way_tran.insert(one_way_tran.end(), tblock_pos.begin(), tblock_pos.end());
	one_way_rhs.insert(one_way_rhs.end(), trhs.begin(), trhs.end());
  }
  if (one_way_flux.size()) one_way_flux.insert(one_way_flux.end(), trhs.begin(), trhs.end());
  if (one_way_gravity_flux.size()) one_way_gravity_flux.insert(one_way_gravity_flux.end(), trhs.begin(), trhs.end());

  if (one_way_tranD.size())
  {
	one_way_tranD.push_back(transD);
	one_way_tranD.push_back(-transD);
  }
  if (one_way_tran_heat_cond.size())
  {
	one_way_tran_heat_cond.push_back(transD);
	one_way_tran_heat_cond.push_back(-transD);
  }
  if (one_way_tran_biot.size())
  {
	one_way_tran_biot.insert(one_way_tran_biot.end(), tblock_zero.begin(), tblock_zero.end());
	one_way_tran_biot.insert(one_way_tran_biot.end(), tblock_zero.begin(), tblock_zero.end());
	one_way_rhs_biot.insert(one_way_rhs_biot.end(), trhs.begin(), trhs.end());
  }
  if (one_way_tran_face.size())
  {
	one_way_tran_face.insert(one_way_tran_face.end(), tblock_zero.begin(), tblock_zero.end());
	one_way_tran_face.insert(one_way_tran_face.end(), tblock_zero.begin(), tblock_zero.end());
	one_way_rhs_face.insert(one_way_rhs_face.end(), trhs.begin(), trhs.end());
  }
  if (one_way_darcy.size())
  {
	// darcy — m->p direction; reverse direction gets negated gravity RHS
	one_way_darcy.push_back(-trans);
	one_way_darcy.push_back(trans);
	one_way_darcy_rhs.push_back(grav_rhs);
	// hooke
	one_way_hooke.insert(one_way_hooke.end(), hooke_zeros.begin(), hooke_zeros.end());
	one_way_hooke.insert(one_way_hooke.end(), hooke_zeros.begin(), hooke_zeros.end());
	one_way_hooke_rhs.insert(one_way_hooke_rhs.end(), vec_3d.begin(), vec_3d.end());
	// biot traction
	one_way_biot.insert(one_way_biot.end(), vec_3d.begin(), vec_3d.end());
	one_way_biot.insert(one_way_biot.end(), vec_3d.begin(), vec_3d.end());
	one_way_biot_rhs.insert(one_way_biot_rhs.end(), vec_3d.begin(), vec_3d.end());
	// biot volumetric strain
	one_way_vol_strain.insert(one_way_vol_strain.end(), vec_nvars.begin(), vec_nvars.end());
	one_way_vol_strain.insert(one_way_vol_strain.end(), vec_nvars.begin(), vec_nvars.end());
	one_way_vol_strain_rhs.push_back(0.0);
  }
  if (one_way_thermal_traction.size())
  {
	// thermal traction
	one_way_thermal_traction.insert(one_way_thermal_traction.end(), vec_3d.begin(), vec_3d.end());
	one_way_thermal_traction.insert(one_way_thermal_traction.end(), vec_3d.begin(), vec_3d.end());
	// Fourier (heat conduction)
	one_way_fourier.push_back(0.0);
	one_way_fourier.push_back(0.0);
  }
  n_conns++;
  n_links += 2;
  // p -> m
  one_way_block_m.push_back(block_p);
  one_way_block_p.push_back(block_m);
  one_way_stencil.push_back(block_m);
  one_way_stencil.push_back(block_p);
  one_way_offset.push_back(one_way_stencil.size());

  if (one_way_tran.size())
  {
	one_way_tran.insert(one_way_tran.end(), tblock_neg.begin(), tblock_neg.end());
	one_way_tran.insert(one_way_tran.end(), tblock_pos.begin(), tblock_pos.end());
	one_way_rhs.insert(one_way_rhs.end(), trhs.begin(), trhs.end());
  }
  if (one_way_flux.size()) one_way_flux.insert(one_way_flux.end(), trhs.begin(), trhs.end());
  if (one_way_gravity_flux.size()) one_way_gravity_flux.insert(one_way_gravity_flux.end(), trhs.begin(), trhs.end());

  if (one_way_tranD.size())
  {
	one_way_tranD.push_back(transD);
	one_way_tranD.push_back(-transD);
  }
  if (one_way_tran_heat_cond.size())
  {
	one_way_tran_heat_cond.push_back(transD);
	one_way_tran_heat_cond.push_back(-transD);
  }
  if (one_way_tran_biot.size())
  {
	one_way_tran_biot.insert(one_way_tran_biot.end(), tblock_zero.begin(), tblock_zero.end());
	one_way_tran_biot.insert(one_way_tran_biot.end(), tblock_zero.begin(), tblock_zero.end());
	one_way_rhs_biot.insert(one_way_rhs_biot.end(), trhs.begin(), trhs.end());
  }
  if (one_way_tran_face.size())
  {
	one_way_tran_face.insert(one_way_tran_face.end(), tblock_zero.begin(), tblock_zero.end());
	one_way_tran_face.insert(one_way_tran_face.end(), tblock_zero.begin(), tblock_zero.end());
	one_way_rhs_face.insert(one_way_rhs_face.end(), trhs.begin(), trhs.end());
  }
  if (one_way_darcy.size())
  {
	// darcy — p->m direction; negate the m->p gravity RHS
	one_way_darcy.push_back(-trans);
	one_way_darcy.push_back(trans);
	one_way_darcy_rhs.push_back(-grav_rhs);
	// hooke
	one_way_hooke.insert(one_way_hooke.end(), hooke_zeros.begin(), hooke_zeros.end());
	one_way_hooke.insert(one_way_hooke.end(), hooke_zeros.begin(), hooke_zeros.end());
	one_way_hooke_rhs.insert(one_way_hooke_rhs.end(), vec_3d.begin(), vec_3d.end());
	// biot traction
	one_way_biot.insert(one_way_biot.end(), vec_3d.begin(), vec_3d.end());
	one_way_biot.insert(one_way_biot.end(), vec_3d.begin(), vec_3d.end());
	one_way_biot_rhs.insert(one_way_biot_rhs.end(), vec_3d.begin(), vec_3d.end());
	// biot volumetric strain
	one_way_vol_strain.insert(one_way_vol_strain.end(), vec_nvars.begin(), vec_nvars.end());
	one_way_vol_strain.insert(one_way_vol_strain.end(), vec_nvars.begin(), vec_nvars.end());
	one_way_vol_strain_rhs.push_back(0.0);
  }
  if (one_way_thermal_traction.size())
  {
	// thermal traction
	one_way_thermal_traction.insert(one_way_thermal_traction.end(), vec_3d.begin(), vec_3d.end());
	one_way_thermal_traction.insert(one_way_thermal_traction.end(), vec_3d.begin(), vec_3d.end());
	// Fourier (heat conduction)
	one_way_fourier.push_back(0.0);
	one_way_fourier.push_back(0.0);
  }

  n_conns++;
  n_links += 2;

  return 0;
}

int
conn_mesh::reverse_and_sort()
{
  int diff_trans = one_way_tranD.size();

  block_m.resize(2 * n_conns);
  block_p.resize(2 * n_conns);
  tran.resize(2 * n_conns);
  if (diff_trans)
    tranD.resize(2 * n_conns);
  grav_coef.assign(2 * n_conns, 0);

  one_way_to_conn_index_forward.resize(n_conns);
  one_way_to_conn_index_reverse.resize(n_conns);
  conn_index_to_one_way.resize(2 * n_conns);

  // Sort connection list + add reversed connections
  n_blocks = *(std::max_element(one_way_block_m.begin(), one_way_block_m.end())) + 1;
  n_blocks = std::max(n_blocks, *(std::max_element(one_way_block_p.begin(), one_way_block_p.end())) + 1);

  tmp_index.assign(n_blocks + 1, 0);
  cout << "Processing mesh: " << n_res_blocks << " reservoir blocks, " << n_blocks - n_res_blocks << " well blocks, " << n_conns << " connections\n";

  // run 1 - calc indices
  for (index_t j = 0; j < n_conns; ++j)
  {
    tmp_index[one_way_block_m[j] + 1] ++;  // 1 for direct connection
    tmp_index[one_way_block_p[j] + 1] ++;  // and 1 for reverse connection
  }
  // run 2 - sum indices
  for (index_t i = 0; i < n_blocks; ++i)
  {
    tmp_index[i + 1] += tmp_index[i]; // 1 for direct and 1 for reverse connection
  }
  // run 2 - set values and check
  index_t idx;
  index_t need_sort = 0;
  for (index_t j = 0; j < n_conns; ++j)
  {
    idx = tmp_index[one_way_block_m[j]]++;
    block_m[idx] = one_way_block_m[j];
    block_p[idx] = one_way_block_p[j];
    one_way_to_conn_index_forward[j] = idx;
    conn_index_to_one_way[idx] = j;

    tran[idx] = one_way_tran[j];
    if (diff_trans)
      tranD[idx] = one_way_tranD[j];


    if (!need_sort && idx > 0 && block_m[idx] == block_m[idx - 1] && block_p[idx] < block_p[idx - 1])
    {
      // columns were not sorted in initial file
      //cout << "Warning: block " << block_m[idx] << " has unsorted connections to " << block_p[idx] << " and " << block_p[idx - 1] << endl;
      need_sort = 1;
    }

    // reverse

    idx = tmp_index[one_way_block_p[j]]++;
    block_m[idx] = one_way_block_p[j];
    block_p[idx] = one_way_block_m[j];
    tran[idx] = one_way_tran[j];
    one_way_to_conn_index_reverse[j] = idx;
    conn_index_to_one_way[idx] = j;
    if (diff_trans)
      tranD[idx] = one_way_tranD[j];


    if (!need_sort &&block_m[idx] == block_m[idx - 1] && block_p[idx] < block_p[idx - 1])
    {
      // columns were not sorted in initial file
      //cout << "Warning: block " << block_m[idx] << " has unsorted connections to " << block_p[idx] << " and " << block_p[idx - 1] << endl;
      need_sort = 1;
    }
  }

  // run 3 - bubble sort columns within each block
  if (need_sort)
  {
    index_t j = 0;
    index_t i_tmp;
    value_t v_tmp;
    for (index_t i = 0; i < n_blocks; ++i)
    {
      for (; j < tmp_index[i] - 1; j++)
        for (index_t k = j + 1; k < tmp_index[i]; k++)
        {
          if (block_p[k] < block_p[j])
          {
            i_tmp = block_p[k];
            block_p[k] = block_p[j];
            block_p[j] = i_tmp;

            if (one_way_to_conn_index_forward[conn_index_to_one_way[j]] == j)
              one_way_to_conn_index_forward[conn_index_to_one_way[j]] = k;
            else
              one_way_to_conn_index_reverse[conn_index_to_one_way[j]] = k;

            if (one_way_to_conn_index_forward[conn_index_to_one_way[k]] == k)
              one_way_to_conn_index_forward[conn_index_to_one_way[k]] = j;
            else
              one_way_to_conn_index_reverse[conn_index_to_one_way[k]] = j;

            i_tmp = conn_index_to_one_way[k];
            conn_index_to_one_way[k] = conn_index_to_one_way[j];
            conn_index_to_one_way[j] = i_tmp;

            v_tmp = tran[k];
            tran[k] = tran[j];
            tran[j] = v_tmp;

            if (diff_trans)
            {
              v_tmp = tranD[k];
              tranD[k] = tranD[j];
              tranD[j] = v_tmp;
            }
          }
        }
      j++;
    }
  }
  // including wells now
  n_one_way_conns = n_conns;

  // with reversed connections
  n_conns *= 2;
  n_res_conns *= 2;

  physical_row_offset.assign(static_cast<size_t>(n_blocks) + 1, 0);
  for (const index_t row : block_m)
    ++physical_row_offset[row + 1];
  std::partial_sum(physical_row_offset.begin(), physical_row_offset.end(), physical_row_offset.begin());
  connection_jacobian_slot.resize(n_conns);
  for (index_t connection = 0; connection < n_conns; ++connection)
  {
    const index_t row = block_m[connection];
    connection_jacobian_slot[connection] = connection + row + (block_p[connection] > row ? 1 : 0);
  }

  std::vector<value_t> test_t;
  std::vector<value_t> test_tD;

  get_res_tran(test_t, test_tD);
  set_res_tran(test_t, test_tD);

  reverse_and_sort_one_way(one_way_is_dfm_conn, is_dfm_conn);

  if (weno_enabled)
    finalize_weno_static();

  return 0;
}

int conn_mesh::finalize_weno_static()
{
  if (!weno_enabled)
    return 0;
  if (weno_cell_candidate_offset.size() != static_cast<size_t>(n_res_blocks) + 1)
    throw std::runtime_error("WENO static data was attached to a different reservoir mesh");

  // Remove candidates that cross OBL regions and renormalize the immutable
  // positive linear weights once.  This is done after wells are appended,
  // when the final op_num array and block numbering are available.
  std::vector<index_t> filtered_offset;
  std::vector<index_t> filtered_support_cell;
  std::vector<index_t> filtered_support_kind;
  std::vector<value_t> filtered_inverse;
  std::vector<value_t> filtered_gamma;
  std::vector<index_t> filtered_status(n_res_blocks, 0);
  filtered_offset.reserve(static_cast<size_t>(n_res_blocks) + 1);
  filtered_offset.push_back(0);

  for (index_t cell = 0; cell < n_res_blocks; ++cell)
  {
    const size_t gamma_begin = filtered_gamma.size();
    value_t gamma_sum = 0.0;
    if (weno_cell_status[cell])
    {
      for (index_t candidate = weno_cell_candidate_offset[cell];
           candidate < weno_cell_candidate_offset[cell + 1]; ++candidate)
      {
        bool valid = true;
        for (index_t support = 0; support < 3; ++support)
        {
          const index_t support_cell = weno_candidate_support_cell[3 * candidate + support];
          const index_t support_kind = weno_candidate_support_kind[3 * candidate + support];
          if (support_cell < 0 || support_cell >= n_res_blocks ||
              (support_kind == 0 && op_num[support_cell] != op_num[cell]))
          {
            valid = false;
            break;
          }
        }
        if (!valid)
          continue;

        filtered_support_cell.insert(filtered_support_cell.end(),
          weno_candidate_support_cell.begin() + 3 * candidate,
          weno_candidate_support_cell.begin() + 3 * candidate + 3);
        filtered_support_kind.insert(filtered_support_kind.end(),
          weno_candidate_support_kind.begin() + 3 * candidate,
          weno_candidate_support_kind.begin() + 3 * candidate + 3);
        filtered_inverse.insert(filtered_inverse.end(),
          weno_candidate_inverse.begin() + 9 * candidate,
          weno_candidate_inverse.begin() + 9 * candidate + 9);
        filtered_gamma.push_back(weno_candidate_gamma[candidate]);
        gamma_sum += weno_candidate_gamma[candidate];
      }
    }

    if (gamma_sum > 0.0 && std::isfinite(gamma_sum))
    {
      filtered_status[cell] = 1;
      for (size_t candidate = gamma_begin; candidate < filtered_gamma.size(); ++candidate)
        filtered_gamma[candidate] /= gamma_sum;
    }
    else
    {
      filtered_support_cell.resize(3 * gamma_begin);
      filtered_support_kind.resize(3 * gamma_begin);
      filtered_inverse.resize(9 * gamma_begin);
      filtered_gamma.resize(gamma_begin);
    }
    filtered_offset.push_back(static_cast<index_t>(filtered_gamma.size()));
  }

  weno_cell_candidate_offset.swap(filtered_offset);
  weno_candidate_support_cell.swap(filtered_support_cell);
  weno_candidate_support_kind.swap(filtered_support_kind);
  weno_candidate_inverse.swap(filtered_inverse);
  weno_candidate_gamma.swap(filtered_gamma);
  weno_cell_status.swap(filtered_status);

  // Rebuild sorted per-target dependencies after region filtering and map each
  // candidate support to its local dependency position.
  weno_cell_dependency_offset.clear();
  weno_cell_dependency_cell.clear();
  weno_cell_target_dependency.assign(n_res_blocks, -1);
  weno_candidate_support_dependency.assign(weno_candidate_support_cell.size(), -1);
  weno_cell_dependency_offset.reserve(static_cast<size_t>(n_res_blocks) + 1);
  weno_cell_dependency_offset.push_back(0);
  for (index_t cell = 0; cell < n_res_blocks; ++cell)
  {
    std::vector<index_t> dependencies;
    if (weno_cell_status[cell])
    {
      dependencies.push_back(cell);
      for (index_t candidate = weno_cell_candidate_offset[cell];
           candidate < weno_cell_candidate_offset[cell + 1]; ++candidate)
        for (index_t support = 0; support < 3; ++support)
          dependencies.push_back(weno_candidate_support_cell[3 * candidate + support]);
      std::sort(dependencies.begin(), dependencies.end());
      dependencies.erase(std::unique(dependencies.begin(), dependencies.end()), dependencies.end());

      const auto target_it = std::lower_bound(dependencies.begin(), dependencies.end(), cell);
      weno_cell_target_dependency[cell] = static_cast<index_t>(target_it - dependencies.begin());
      for (index_t candidate = weno_cell_candidate_offset[cell];
           candidate < weno_cell_candidate_offset[cell + 1]; ++candidate)
        for (index_t support = 0; support < 3; ++support)
        {
          const index_t support_cell = weno_candidate_support_cell[3 * candidate + support];
          const auto support_it = std::lower_bound(dependencies.begin(), dependencies.end(), support_cell);
          weno_candidate_support_dependency[3 * candidate + support] =
            static_cast<index_t>(support_it - dependencies.begin());
        }
    }
    weno_cell_dependency_cell.insert(weno_cell_dependency_cell.end(), dependencies.begin(), dependencies.end());
    weno_cell_dependency_offset.push_back(static_cast<index_t>(weno_cell_dependency_cell.size()));
  }

  // Duplicate target-side face query vectors into final directed connection
  // order.  Appended well/DFM connections have no entries and remain SPU.
  // MPFA connections are directed already and its boundary faces are SPU too.
  const bool mpfa = !offset.empty();
  weno_face_reference_m.assign(static_cast<size_t>(3) * n_conns, 0.0);
  weno_face_reference_p.assign(static_cast<size_t>(3) * n_conns, 0.0);
  weno_face_status_m.assign(n_conns, 0);
  weno_face_status_p.assign(n_conns, 0);
  const index_t one_way_weno_connections = static_cast<index_t>(one_way_weno_face_status_m.size());
  for (index_t one_way = 0; one_way < one_way_weno_connections; ++one_way)
  {
    const index_t forward = one_way_to_conn_index_forward[one_way];
    if (forward < 0)
      continue;
    for (index_t d = 0; d < 3; ++d)
    {
      weno_face_reference_m[3 * forward + d] = one_way_weno_face_reference_m[3 * one_way + d];
      weno_face_reference_p[3 * forward + d] = one_way_weno_face_reference_p[3 * one_way + d];
    }
    weno_face_status_m[forward] = one_way_weno_face_status_m[one_way];
    weno_face_status_p[forward] = one_way_weno_face_status_p[one_way];
    if (mpfa)
      continue;
    const index_t reverse = one_way_to_conn_index_reverse[one_way];
    for (index_t d = 0; d < 3; ++d)
    {
      weno_face_reference_m[3 * reverse + d] = one_way_weno_face_reference_p[3 * one_way + d];
      weno_face_reference_p[3 * reverse + d] = one_way_weno_face_reference_m[3 * one_way + d];
    }
    weno_face_status_m[reverse] = one_way_weno_face_status_p[one_way];
    weno_face_status_p[reverse] = one_way_weno_face_status_m[one_way];
  }
  for (index_t connection = 0; connection < n_conns; ++connection)
  {
    const index_t cell_m = block_m[connection];
    const index_t cell_p = block_p[connection];
    if (cell_m >= n_res_blocks || !weno_cell_status[cell_m])
      weno_face_status_m[connection] = 0;
    if (cell_p >= n_res_blocks || !weno_cell_status[cell_p])
      weno_face_status_p[connection] = 0;
  }

  // Physical connections stay in their existing sorted row order.  Build a
  // separate, expanded fixed BCSR graph containing every possible WENO
  // derivative column for either upwind direction, on top of the MPFA flux stencils.
  physical_row_offset.assign(static_cast<size_t>(n_blocks) + 1, 0);
  for (const index_t row : block_m)
    ++physical_row_offset[row + 1];
  std::partial_sum(physical_row_offset.begin(), physical_row_offset.end(), physical_row_offset.begin());

  if (!mpfa)
    cell_stencil.assign(n_blocks, {});
  for (index_t row = 0; row < n_blocks; ++row)
  {
    auto& columns = cell_stencil[row];
    columns.push_back(row);
    for (index_t connection = physical_row_offset[row]; connection < physical_row_offset[row + 1]; ++connection)
    {
      const index_t neighbour = block_p[connection];
      if (neighbour < n_blocks)
        columns.push_back(neighbour);
      if (weno_face_status_m[connection])
      {
        columns.insert(columns.end(),
          weno_cell_dependency_cell.begin() + weno_cell_dependency_offset[row],
          weno_cell_dependency_cell.begin() + weno_cell_dependency_offset[row + 1]);
      }
      if (weno_face_status_p[connection])
      {
        columns.insert(columns.end(),
          weno_cell_dependency_cell.begin() + weno_cell_dependency_offset[neighbour],
          weno_cell_dependency_cell.begin() + weno_cell_dependency_offset[neighbour + 1]);
      }
    }
    std::sort(columns.begin(), columns.end());
    columns.erase(std::unique(columns.begin(), columns.end()), columns.end());
  }

  weno_jacobian_row_offset.assign(static_cast<size_t>(n_blocks) + 1, 0);
  for (index_t row = 0; row < n_blocks; ++row)
    weno_jacobian_row_offset[row + 1] = weno_jacobian_row_offset[row] + static_cast<index_t>(cell_stencil[row].size());
  n_links = weno_jacobian_row_offset.back();

  auto jacobian_slot = [this](const index_t row, const index_t column)
  {
    const auto& columns = cell_stencil[row];
    const auto it = std::lower_bound(columns.begin(), columns.end(), column);
    if (it == columns.end() || *it != column)
      throw std::runtime_error("Missing WENO Jacobian dependency slot");
    return weno_jacobian_row_offset[row] + static_cast<index_t>(it - columns.begin());
  };

  connection_jacobian_slot.resize(n_conns);
  weno_connection_dependency_offset_m.assign(static_cast<size_t>(n_conns) + 1, 0);
  weno_connection_dependency_offset_p.assign(static_cast<size_t>(n_conns) + 1, 0);
  weno_connection_dependency_slot_m.clear();
  weno_connection_dependency_slot_p.clear();
  weno_connection_candidate_coefficient_offset_m.assign(static_cast<size_t>(n_conns) + 1, 0);
  weno_connection_candidate_coefficient_offset_p.assign(static_cast<size_t>(n_conns) + 1, 0);
  weno_connection_candidate_coefficient_m.clear();
  weno_connection_candidate_coefficient_p.clear();
  for (index_t connection = 0; connection < n_conns; ++connection)
  {
    const index_t row = block_m[connection];
    const index_t neighbour = block_p[connection];
    connection_jacobian_slot[connection] = neighbour < n_blocks ? jacobian_slot(row, neighbour) : -1;

    if (weno_face_status_m[connection])
      for (index_t dependency = weno_cell_dependency_offset[row];
           dependency < weno_cell_dependency_offset[row + 1]; ++dependency)
        weno_connection_dependency_slot_m.push_back(
          jacobian_slot(row, weno_cell_dependency_cell[dependency]));
    weno_connection_dependency_offset_m[connection + 1] =
      static_cast<index_t>(weno_connection_dependency_slot_m.size());

    if (weno_face_status_p[connection])
      for (index_t dependency = weno_cell_dependency_offset[neighbour];
           dependency < weno_cell_dependency_offset[neighbour + 1]; ++dependency)
        weno_connection_dependency_slot_p.push_back(
          jacobian_slot(row, weno_cell_dependency_cell[dependency]));
    weno_connection_dependency_offset_p[connection + 1] =
      static_cast<index_t>(weno_connection_dependency_slot_p.size());

    // y_face^T A_candidate is immutable.  Store its three support
    // coefficients in the exact target/candidate order consumed by assembly.
    auto append_candidate_coefficients = [this, connection](
      index_t target, const std::vector<value_t>& reference,
      std::vector<value_t>& coefficients)
    {
      for (index_t candidate = weno_cell_candidate_offset[target];
           candidate < weno_cell_candidate_offset[target + 1]; ++candidate)
        for (index_t support = 0; support < 3; ++support)
        {
          value_t coefficient = 0.0;
          for (index_t direction = 0; direction < 3; ++direction)
            coefficient += reference[3 * connection + direction] *
              weno_candidate_inverse[9 * candidate + 3 * direction + support];
          coefficients.push_back(coefficient);
        }
    };
    if (weno_face_status_m[connection])
      append_candidate_coefficients(row, weno_face_reference_m,
                                    weno_connection_candidate_coefficient_m);
    weno_connection_candidate_coefficient_offset_m[connection + 1] =
      static_cast<index_t>(weno_connection_candidate_coefficient_m.size());
    if (weno_face_status_p[connection])
      append_candidate_coefficients(neighbour, weno_face_reference_p,
                                    weno_connection_candidate_coefficient_p);
    weno_connection_candidate_coefficient_offset_p[connection + 1] =
      static_cast<index_t>(weno_connection_candidate_coefficient_p.size());
  }

  weno_finalized = true;
  return 0;
}

template <typename T, bool IS_DERS>
void
conn_mesh::reverse_and_sort_one_way(const std::vector<T>& one_way_values, std::vector<T>& two_way_values)
{
  if constexpr (IS_DERS) // if used to reverse and sort derivatives of phase velocities
  {
    const uint8_t vel_der_size = static_cast<uint8_t>(2 * n_vars);
    const size_t expected_size = static_cast<size_t>(n_conns) * vel_der_size;
    if (two_way_values.size() != expected_size)
      two_way_values.resize(expected_size);

    for (index_t j = 0; j < n_conns / 2; ++j)
    {
      const size_t src = static_cast<size_t>(j) * vel_der_size;
      const size_t fwd = static_cast<size_t>(one_way_to_conn_index_forward[j]) * vel_der_size;
      const size_t rev = static_cast<size_t>(one_way_to_conn_index_reverse[j]) * vel_der_size;

      for (uint8_t v = 0; v < vel_der_size; ++v)
      {
        two_way_values[fwd + v] = -one_way_values[src + v]; // m->p
        two_way_values[rev + v] = one_way_values[src + v];  // p->m
      }
    }
  }
  else // scalar/vector values
  {
    if (two_way_values.size() != static_cast<size_t>(n_conns))
      two_way_values.resize(n_conns);

    for (index_t j = 0; j < n_conns / 2; ++j)
    {
      if constexpr (std::is_same_v<T, bool>)
        two_way_values[one_way_to_conn_index_forward[j]] = one_way_values[j]; // m->p: bool flags are direction-independent
      else
        two_way_values[one_way_to_conn_index_forward[j]] = -one_way_values[j]; // m->p
      two_way_values[one_way_to_conn_index_reverse[j]] = one_way_values[j];  // p->m
    }
  }
}

// Explicit template instantiations to avoid code bloat in headers
template void conn_mesh::reverse_and_sort_one_way<bool, false>(const std::vector<bool>&, std::vector<bool>&);
template void conn_mesh::reverse_and_sort_one_way<value_t, false>(const std::vector<value_t>&, std::vector<value_t>&);
template void conn_mesh::reverse_and_sort_one_way<value_t, true>(const std::vector<value_t>&, std::vector<value_t>&);

int
conn_mesh::reverse_and_sort_dvel()
{
	int diff_trans = one_way_tranD.size();

	block_m.resize(2 * n_conns);
	block_p.resize(2 * n_conns);
	tran.resize(2 * n_conns);
	tran_const.resize(2 * n_conns);
	if (diff_trans)
		tranD.resize(2 * n_conns);
	grav_coef.assign(2 * n_conns, 0);

	one_way_to_conn_index_forward.resize(n_conns);
	one_way_to_conn_index_reverse.resize(n_conns);
	conn_index_to_one_way.resize(2 * n_conns);

	// Sort connection list + add reversed connections
	n_blocks = *(std::max_element(one_way_block_m.begin(), one_way_block_m.end())) + 1;
	n_blocks = std::max(n_blocks, *(std::max_element(one_way_block_p.begin(), one_way_block_p.end())) + 1);

	tmp_index.assign(n_blocks + 1, 0);
	cout << "Processing mesh: " << n_res_blocks << " reservoir blocks, " << n_blocks - n_res_blocks << " well blocks, " << n_conns << " connections\n";

	// run 1 - calc indices
	for (index_t j = 0; j < n_conns; ++j)
	{
		tmp_index[one_way_block_m[j] + 1] ++;  // 1 for direct connection
		tmp_index[one_way_block_p[j] + 1] ++;  // and 1 for reverse connection
	}
	// run 2 - sum indices
	for (index_t i = 0; i < n_blocks; ++i)
	{
		tmp_index[i + 1] += tmp_index[i]; // 1 for direct and 1 for reverse connection
	}
	// run 2 - set values and check
	index_t idx;
	index_t need_sort = 0;
	for (index_t j = 0; j < n_conns; ++j)
	{
		idx = tmp_index[one_way_block_m[j]]++;
		block_m[idx] = one_way_block_m[j];
		block_p[idx] = one_way_block_p[j];
		one_way_to_conn_index_forward[j] = idx;
		conn_index_to_one_way[idx] = j;

		tran[idx] = one_way_tran[j];
		if (diff_trans)
			tranD[idx] = one_way_tranD[j];


		if (!need_sort && idx > 0 && block_m[idx] == block_m[idx - 1] && block_p[idx] < block_p[idx - 1])
		{
			// columns were not sorted in initial file
			//cout << "Warning: block " << block_m[idx] << " has unsorted connections to " << block_p[idx] << " and " << block_p[idx - 1] << endl;
			need_sort = 1;
		}

		// reverse

		idx = tmp_index[one_way_block_p[j]]++;
		block_m[idx] = one_way_block_p[j];
		block_p[idx] = one_way_block_m[j];
		tran[idx] = one_way_tran[j];
		one_way_to_conn_index_reverse[j] = idx;
		conn_index_to_one_way[idx] = j;
		if (diff_trans)
			tranD[idx] = one_way_tranD[j];


		if (!need_sort &&block_m[idx] == block_m[idx - 1] && block_p[idx] < block_p[idx - 1])
		{
			// columns were not sorted in initial file
			//cout << "Warning: block " << block_m[idx] << " has unsorted connections to " << block_p[idx] << " and " << block_p[idx - 1] << endl;
			need_sort = 1;
		}
	}

	// run 3 - bubble sort columns within each block
	if (need_sort)
	{
		index_t j = 0;
		index_t i_tmp;
		value_t v_tmp;
		for (index_t i = 0; i < n_blocks; ++i)
		{
			for (; j < tmp_index[i] - 1; j++)
				for (index_t k = j + 1; k < tmp_index[i]; k++)
				{
					if (block_p[k] < block_p[j])
					{
						i_tmp = block_p[k];
						block_p[k] = block_p[j];
						block_p[j] = i_tmp;

						if (one_way_to_conn_index_forward[conn_index_to_one_way[j]] == j)
							one_way_to_conn_index_forward[conn_index_to_one_way[j]] = k;
						else
							one_way_to_conn_index_reverse[conn_index_to_one_way[j]] = k;

						if (one_way_to_conn_index_forward[conn_index_to_one_way[k]] == k)
							one_way_to_conn_index_forward[conn_index_to_one_way[k]] = j;
						else
							one_way_to_conn_index_reverse[conn_index_to_one_way[k]] = j;

						i_tmp = conn_index_to_one_way[k];
						conn_index_to_one_way[k] = conn_index_to_one_way[j];
						conn_index_to_one_way[j] = i_tmp;

						v_tmp = tran[k];
						tran[k] = tran[j];
						tran[j] = v_tmp;

						if (diff_trans)
						{
							v_tmp = tranD[k];
							tranD[k] = tranD[j];
							tranD[j] = v_tmp;
						}
					}
				}
			j++;
		}
	}
	// including wells now
	n_one_way_conns = n_conns;

	// with reversed connections
	n_conns *= 2;

	std::vector<value_t> test_t;
	std::vector<value_t> test_tD;

	get_res_tran(test_t, test_tD);
	set_res_tran(test_t, test_tD);


	// renumerate correct velocity mapper
	// sorting one_way_block_m and one_way_block_p
	int ctr = 0;
	for (index_t j = 0; j < n_conns; j++)
	{
		if (block_m[j] < block_p[j])
		{
			one_way_block_m[ctr] = block_m[j];
			one_way_block_p[ctr] = block_p[j];
			ctr += 1;
		}
	}
	// constructing again tmp_index
	tmp_index.assign(n_blocks + 1, 0);
	for (index_t j = 0; j < n_conns / 2; ++j)
	{
		tmp_index[one_way_block_m[j] + 1] ++;  // 1 for direct connection
		tmp_index[one_way_block_p[j] + 1] ++;  // and 1 for reverse connection
	}
	// run 2 - sum indices
	for (index_t i = 0; i < n_blocks; ++i)
	{
		tmp_index[i + 1] += tmp_index[i]; // 1 for direct and 1 for reverse connection
	}

	// fill velocity mapper
	index_t idx_velocity;
	for (index_t j = 0; j < n_conns / 2; ++j)
	{
		idx_velocity = tmp_index[one_way_block_m[j]]++;
		conn_index_to_one_way[idx_velocity] = j;
		//tran[idx_velocity] = 1;
		// reverse
		idx_velocity = tmp_index[one_way_block_p[j]]++;
		conn_index_to_one_way[idx_velocity] = j;
		// tran[idx_velocity] = 1;
	}

	return 0;
}

int
conn_mesh::reverse_and_sort_mpfa()
{
	const size_t diff_trans = one_way_tranD.size();
	const size_t thermal_trans = one_way_tran_heat_cond.size();

	cout << "Processing mesh: " << n_blocks << " reservoir blocks, " << n_blocks - n_res_blocks << " well blocks, " << n_bounds << " boundary segments, " << n_conns << " connections\n";
	n_matrix = n_blocks;
	cell_stencil.resize(n_blocks);
	struct ClosestCmp {
		index_t second;
		index_t conn_id;
		bool operator()(const ClosestCmp& a, const ClosestCmp& b)
		{
			return a.second < b.second;
		}
	};
	/// [n_blocks] map of connections [block_p, conn_idx] per block
	std::vector<std::vector<ClosestCmp>> t_idxs;
	t_idxs.resize(n_matrix + n_bounds);
	bool notBound;
	index_t n_two_way_stencil = 0;
	for (index_t i = 0; i < n_conns; i++)
	{
		notBound = (one_way_block_m[i] < n_blocks);

		if (notBound)
			n_two_way_stencil += one_way_offset[i + 1] - one_way_offset[i];

		for (index_t k = one_way_offset[i]; k < one_way_offset[i + 1]; k++)
		{
			if (one_way_stencil[k] < n_blocks)
			{
				if (notBound)
				{
					auto& cell1 = cell_stencil[one_way_block_m[i]];
					auto it1 = find(cell1.begin(), cell1.end(), one_way_stencil[k]);
					if (it1 == cell1.end())
						cell1.insert(lower_bound(cell1.begin(), cell1.end(), one_way_stencil[k]), one_way_stencil[k]);
				}
			}
		}
		// save connection's id per cell
		auto& t_m = t_idxs[one_way_block_m[i]];
		ClosestCmp s_m = { one_way_block_p[i], i };
		t_m.insert(lower_bound(t_m.begin(), t_m.end(), s_m, ClosestCmp()), s_m); // store in increasing order
	}

	// number of two-way connection (only from blocks)
	index_t n_two_way_conns = 0;
	// n_links is a number of non-zero elements in jacobian
	n_links = 0;
	for (index_t i = 0; i < n_blocks; ++i)
	{
		n_links += cell_stencil[i].size();
		n_two_way_conns += t_idxs[i].size();
	}

	// store two-way sorted connections
	grav_coef.assign(n_two_way_conns, 0);
	block_m.resize(n_two_way_conns);
	block_p.resize(n_two_way_conns);
	tran.resize(n_two_way_stencil);
	if (diff_trans)
		tranD.resize(n_two_way_stencil);
	if (thermal_trans)
		tran_heat_cond.resize(n_two_way_stencil);
	stencil.resize(n_two_way_stencil);
	offset.resize(n_two_way_conns + 1);
	rhs.resize(n_two_way_conns);
	if (one_way_flux.size()) flux.resize(n_two_way_conns);
	if (one_way_gravity_flux.size()) grav_flux.resize(n_two_way_conns);
	index_t f_acc = 0, conn_id, conn_counter = 0, size;
	vector<index_t> ind;
	one_way_to_conn_index_forward.assign(n_conns, -1);
	for (index_t i = 0; i < n_blocks; i++)
	{
		const auto& cur_cell = t_idxs[i];
		for (const auto& conn : cur_cell)
		{
			conn_id = conn.conn_id;
			one_way_to_conn_index_forward[conn_id] = conn_counter;
			block_m[conn_counter] = i;
			block_p[conn_counter] = conn.second;
			offset[conn_counter] = f_acc;
			rhs[conn_counter] = one_way_rhs[conn_id];
			if (one_way_flux.size()) flux[conn_counter] = one_way_flux[conn_id];
			if (one_way_gravity_flux.size()) grav_flux[conn_counter] = one_way_gravity_flux[conn_id];
			conn_counter++;

			size = one_way_offset[conn_id + 1] - one_way_offset[conn_id];
			ind.resize(size);
			iota(ind.begin(), ind.end(), one_way_offset[conn_id]);
			stable_sort(ind.begin(), ind.end(),
			    [this](index_t i1, index_t i2) {return one_way_stencil[i1] < one_way_stencil[i2]; });
			for (index_t j = 0; j < size; j++)
			{
			    stencil[j + f_acc] = one_way_stencil[ind[j]];
			    tran[j + f_acc] = one_way_tran[ind[j]];
				if (diff_trans)
					tranD[j + f_acc] = one_way_tranD[ind[j]];
				if (thermal_trans)
					tran_heat_cond[j + f_acc] = one_way_tran_heat_cond[ind[j]];
			}

			f_acc += size;
		}
	}
	offset.back() = f_acc;

	n_conns = n_two_way_conns;

	if (weno_enabled)
		finalize_weno_static();

	return 0;
}

int
conn_mesh::reverse_and_sort_mpsa()
{
    cout << "Processing mesh: " << n_blocks << " reservoir blocks including " << n_bounds << " boundary blocks, " << n_conns << " connections\n";

    cell_stencil.resize(n_blocks);
    struct ClosestCmp {
        index_t second;
        index_t conn_id;
        bool operator()(const ClosestCmp& a, const ClosestCmp& b)
        { return a.second < b.second; }
    };
    /// [n_blocks] map of connections [block_p, conn_idx] per block
    std::vector<std::vector<ClosestCmp>> t_idxs;
    t_idxs.resize(n_blocks + n_bounds);
    bool notBound;
    index_t n_two_way_stencil = 0;
	std::vector<index_t>::iterator it1;
	ClosestCmp s_m;
    for (index_t i = 0; i < n_conns; i++)
    {
        notBound = (one_way_block_m[i] < n_blocks);

        if (notBound)
            n_two_way_stencil += one_way_offset[i + 1] - one_way_offset[i];

        for (index_t k = one_way_offset[i]; k < one_way_offset[i + 1]; k++)
        {
            if (one_way_stencil[k] < n_blocks)
            {
                if (notBound)
                {
                    auto& cell1 = cell_stencil[one_way_block_m[i]];
                    it1 = find(cell1.begin(), cell1.end(), one_way_stencil[k]);
                    if (it1 == cell1.end())
                        cell1.insert(lower_bound(cell1.begin(), cell1.end(), one_way_stencil[k]), one_way_stencil[k]);
                }
            }
        }
        // save connection's id per cell
        auto& t_m = t_idxs[one_way_block_m[i]];
		s_m.second = one_way_block_p[i];
		s_m.conn_id = i;
        t_m.insert(lower_bound(t_m.begin(), t_m.end(), s_m, ClosestCmp()), s_m); // store in increasing order
    }

    // number of two-way connection (only from blocks)
    index_t n_two_way_conns = 0;
    // n_links is a number of non-zero elements in jacobian
    n_links = 0;
    for (index_t i = 0; i < n_blocks; ++i)
    {
        n_links += cell_stencil[i].size();
        n_two_way_conns += t_idxs[i].size();
    }

    // store two-way sorted connections
    grav_coef.assign(n_two_way_conns, 0);
    block_m.resize(n_two_way_conns);
    block_p.resize(n_two_way_conns);
    //tran.resize(2 * one_way_tran.size());       // fluid
    //fstencil.resize(2 * one_way_fstencil.size());
    //fst_offset.resize(2 * n_conns + 1);
    tran.resize(n_two_way_stencil * n_vars * n_vars);     // stress
    stencil.resize(n_two_way_stencil);
    offset.resize(n_two_way_conns + 1);
	if (one_way_flux.size()) flux.resize(n_vars * n_two_way_conns);
    index_t f_acc = 0, s_acc = 0, conn_id, conn_counter = 0, size;
    vector<index_t> ind;
    for (index_t i = 0; i < n_blocks; i++)
    {
        const auto& cur_cell = t_idxs[i];
        for (const auto& conn: cur_cell)
        {
			conn_id = conn.conn_id;
            block_m[conn_counter] = i;
            block_p[conn_counter] = conn.second;
            //fst_offset[conn_counter] = f_acc;
            offset[conn_counter] = s_acc;
			if (one_way_flux.size()) copy_n(one_way_flux.begin() + n_vars * conn_id, n_vars, flux.begin() + n_vars * conn_counter);
			conn_counter++;

            //size = one_way_fst_offset[conn_id + 1] - one_way_fst_offset[conn_id];
            //ind.resize(size);
            //iota(ind.begin(), ind.end(), one_way_fst_offset[conn_id]);
            //stable_sort(ind.begin(), ind.end(),
            //    [this](index_t i1, index_t i2) {return one_way_fstencil[i1] < one_way_fstencil[i2]; });
            //for (index_t j = 0; j < size; j++)
            //{
            //    fstencil[j + f_acc] = one_way_fstencil[ind[j]];
            //    tran[j + f_acc] = one_way_tran[ind[j]];
            //}
            //f_acc += size;

            size = one_way_offset[conn_id + 1] - one_way_offset[conn_id];
            ind.resize(size);
            iota(ind.begin(), ind.end(), one_way_offset[conn_id]);
            stable_sort(ind.begin(), ind.end(),
                [this](index_t i1, index_t i2) {return one_way_stencil[i1] < one_way_stencil[i2]; });
            for (index_t j = 0; j < size; j++)
            {
                stencil[j + s_acc] = one_way_stencil[ind[j]];
                copy_n(one_way_tran.begin() + n_vars * n_vars * ind[j], n_vars * n_vars, tran.begin() + (j + s_acc) * n_vars * n_vars);
            }
            s_acc += size;
        }
    }
    //fst_offset.back() = f_acc;
    offset.back() = s_acc;

    n_conns = n_two_way_conns;

    return 0;
}

int
conn_mesh::reverse_and_sort_pm()
{
	cout << "Processing mesh: " << n_blocks << " reservoir blocks including " << n_conns << " connections\n";

	cell_stencil.resize(n_blocks);
	struct ClosestCmp {
		index_t second;
		index_t conn_id;
		bool operator()(const ClosestCmp& a, const ClosestCmp& b)
		{
			return a.second < b.second;
		}
	};
	/// [n_blocks] map of connections [block_p, conn_idx] per block
	std::vector<std::vector<ClosestCmp>> t_idxs;
	t_idxs.resize(n_blocks + n_bounds);
	bool notBound;
	index_t n_two_way_stencil = 0, k;
	std::vector<index_t>::iterator it1;
	for (index_t i = 0; i < n_conns; i++)
	{
		notBound = (one_way_block_m[i] < n_blocks);
		if (notBound)
			n_two_way_stencil += one_way_offset[i + 1] - one_way_offset[i];

		for (k = one_way_offset[i]; k < one_way_offset[i + 1]; k++)
		{
			if (one_way_stencil[k] < n_blocks)
			{
				if (notBound)
				{
					auto& cell1 = cell_stencil[one_way_block_m[i]];
					it1 = find(cell1.begin(), cell1.end(), one_way_stencil[k]);
					if (it1 == cell1.end())
						cell1.insert(lower_bound(cell1.begin(), cell1.end(), one_way_stencil[k]), one_way_stencil[k]);
				}
			}
		}
		// save connection's id per cell
		auto& t_m = t_idxs[one_way_block_m[i]];
		ClosestCmp s_m = { one_way_block_p[i], i };
		t_m.push_back(s_m);
		//t_m.insert(lower_bound(t_m.begin(), t_m.end(), s_m, ClosestCmp()), s_m); // store in increasing order
	}

	// number of two-way connection (only from blocks)
	index_t n_two_way_conns = 0;
	// n_links is a number of non-zero elements in jacobian
	n_links = 0;
	for (index_t i = 0; i < n_blocks; ++i)
	{
		n_links += cell_stencil[i].size();
		n_two_way_conns += t_idxs[i].size();
	}

	// save current conn ids
	for (index_t i = n_matrix; i < n_res_blocks; i++)
	{
		const auto& face1 = t_idxs[i][t_idxs[i].size() - 1];
		const auto& face2 = t_idxs[i][t_idxs[i].size() - 2];
		contact_cell_ids.push_back({ face1.second, face2.second });
	}
	std::vector<std::pair<index_t, index_t>>::iterator it;

	// store two-way sorted connections
	n_vars = 4;
	grav_coef.assign(n_two_way_conns, 0);
	block_m.resize(n_two_way_conns);
	block_p.resize(n_two_way_conns);
	tran.resize(n_two_way_stencil * n_vars * n_vars);			// mechanics
	tran_biot.resize(n_two_way_stencil * n_vars * n_vars);		// poromechanics
	tran_face.resize(n_two_way_stencil * n_vars * n_vars);		// unknowns on interfaces
	stencil.resize(n_two_way_stencil);
	offset.resize(n_two_way_conns + 1);
	sorted_conn_ids.resize(n_two_way_conns);
	sorted_stencil_ids.reserve(n_two_way_stencil);
	index_t f_acc = 0, s_acc = 0, conn_id, conn_counter = 0, size;
	vector<index_t> ind;
	const bool is_face_unknowns_delivered = (one_way_tran_face.size() == one_way_tran_biot.size());
	rhs.resize(n_two_way_conns * n_vars);
	rhs_biot.resize(n_two_way_conns * n_vars);
	if (one_way_rhs_face.size())
	  rhs_face.resize(n_two_way_conns * n_vars);

	for (index_t i = 0; i < n_blocks; i++)
	{
		const auto& cur_cell = t_idxs[i];
		for (const auto& conn : cur_cell)
		{
			block_m[conn_counter] = i;
			block_p[conn_counter] = conn.second;
			offset[conn_counter] = s_acc;
			conn_id = conn.conn_id;
			// copy rhs
			copy_n(one_way_rhs.begin() + n_vars * conn_id, n_vars, rhs.begin() + conn_counter * n_vars);
			copy_n(one_way_rhs_biot.begin() + n_vars * conn_id, n_vars, rhs_biot.begin() + conn_counter * n_vars);
			if (one_way_rhs_face.size())
			  copy_n(one_way_rhs_face.begin() + n_vars * conn_id, n_vars, rhs_face.begin() + conn_counter * n_vars);

			size = one_way_offset[conn_id + 1] - one_way_offset[conn_id];
			ind.resize(size);
			iota(ind.begin(), ind.end(), one_way_offset[conn_id]);
			stable_sort(ind.begin(), ind.end(),
				[this](index_t i1, index_t i2) {return one_way_stencil[i1] < one_way_stencil[i2]; });

			for (index_t j = 0; j < size; j++)
			{
				stencil[j + s_acc] = one_way_stencil[ind[j]];
				copy_n(one_way_tran.begin() + n_vars * n_vars * ind[j], n_vars*n_vars, tran.begin() + (j + s_acc) * n_vars * n_vars);
				copy_n(one_way_tran_biot.begin() + n_vars * n_vars * ind[j], n_vars*n_vars, tran_biot.begin() + (j + s_acc) * n_vars * n_vars);
				if (is_face_unknowns_delivered)
					copy_n(one_way_tran_face.begin() + n_vars * n_vars * ind[j], n_vars*n_vars, tran_face.begin() + (j + s_acc) * n_vars * n_vars);
				sorted_stencil_ids.push_back(ind[j]);
			}
			s_acc += size;

			// store sorted conn ids
			it = std::find(contact_cell_ids.begin(), contact_cell_ids.end(), std::make_pair(i, conn.second));
			if ( it != contact_cell_ids.end() )
				fault_conn_id[std::distance(contact_cell_ids.begin(), it)].push_back(conn_counter);
			it = std::find(contact_cell_ids.begin(), contact_cell_ids.end(), std::make_pair(conn.second, i));
			if (it != contact_cell_ids.end())
				fault_conn_id[std::distance(contact_cell_ids.begin(), it)].push_back(conn_counter);

			sorted_conn_ids[conn_counter] = conn_id;
			conn_counter++;
		}
	}
	//fst_offset.back() = f_acc;
	offset.back() = s_acc;

	n_conns = n_two_way_conns;

	// take stencil for contact into account
	index_t prev_num;
	for (index_t i = 0; i < n_fracs; i++)
	{
		const index_t cell_ids[] = { i + n_matrix, contact_cell_ids[i].first, contact_cell_ids[i].second };
		for (const auto& cell_id : cell_ids)
		{
			auto& cell1 = cell_stencil[cell_id];
			prev_num = cell1.size();
			for (const index_t& conn_id : fault_conn_id[i])
			{
				for (k = offset[conn_id]; k < offset[conn_id + 1]; k++)
				{
					if (stencil[k] < n_blocks)
					{
						it1 = find(cell1.begin(), cell1.end(), stencil[k]);
						if (it1 == cell1.end())
							cell1.insert(lower_bound(cell1.begin(), cell1.end(), stencil[k]), stencil[k]);
					}
				}
			}
			n_links += cell1.size() - prev_num;
		}
	}

	return 0;
}

int
conn_mesh::reverse_and_sort_pm_mech_discretizer()
{
  cout << "Processing mesh: " << n_blocks << " reservoir blocks including " << n_conns << " connections\n";

  cell_stencil.resize(n_blocks);
  struct ClosestCmp {
	index_t second;
	index_t conn_id;
	bool operator()(const ClosestCmp& a, const ClosestCmp& b)
	{
	  return a.second < b.second;
	}
  };
  /// [n_blocks] map of connections [block_p, conn_idx] per block
  std::vector<std::vector<ClosestCmp>> t_idxs;
  t_idxs.resize(n_blocks + n_bounds);
  bool notBound;
  index_t n_two_way_stencil = 0, k;
  std::vector<index_t>::iterator it1;
  for (index_t i = 0; i < n_conns; i++)
  {
	notBound = (one_way_block_m[i] < n_blocks);
	if (notBound)
	  n_two_way_stencil += one_way_offset[i + 1] - one_way_offset[i];

	for (k = one_way_offset[i]; k < one_way_offset[i + 1]; k++)
	{
	  if (one_way_stencil[k] < n_blocks)
	  {
		if (notBound)
		{
		  auto& cell1 = cell_stencil[one_way_block_m[i]];
		  it1 = find(cell1.begin(), cell1.end(), one_way_stencil[k]);
		  if (it1 == cell1.end())
			cell1.insert(lower_bound(cell1.begin(), cell1.end(), one_way_stencil[k]), one_way_stencil[k]);
		}
	  }
	}
	// save connection's id per cell
	auto& t_m = t_idxs[one_way_block_m[i]];
	ClosestCmp s_m = { one_way_block_p[i], i };
	t_m.push_back(s_m);
	//t_m.insert(lower_bound(t_m.begin(), t_m.end(), s_m, ClosestCmp()), s_m); // store in increasing order
  }

  // number of two-way connection (only from blocks)
  index_t n_two_way_conns = 0;
  // n_links is a number of non-zero elements in jacobian
  n_links = 0;
  for (index_t i = 0; i < n_blocks; ++i)
  {
	n_links += cell_stencil[i].size();
	n_two_way_conns += t_idxs[i].size();
  }

  // save current conn ids
  for (index_t i = n_matrix; i < n_res_blocks; i++)
  {
	const auto& face1 = t_idxs[i][t_idxs[i].size() - 1];
	const auto& face2 = t_idxs[i][t_idxs[i].size() - 2];
	contact_cell_ids.push_back({ face1.second, face2.second });
  }
  std::vector<std::pair<index_t, index_t>>::iterator it;

  // store two-way sorted connections
  grav_coef.assign(n_two_way_conns, 0);
  block_m.resize(n_two_way_conns);
  block_p.resize(n_two_way_conns);
  size_t n_hooke = n_dim * n_vars, n_biot = n_dim, n_darcy = 1, n_vol_strain = n_vars;
  hooke_tran.resize(n_two_way_stencil * n_hooke);
  biot_tran.resize(n_two_way_stencil * n_biot);
  darcy_tran.resize(n_two_way_stencil * n_darcy);
  vol_strain_tran.resize(n_two_way_stencil * n_vol_strain);
  hooke_rhs.resize(n_two_way_conns * n_dim);
  biot_rhs.resize(n_two_way_conns * n_dim);
  darcy_rhs.resize(n_two_way_conns);
  vol_strain_rhs.resize(n_two_way_conns);
  stencil.resize(n_two_way_stencil);
  offset.resize(n_two_way_conns + 1);
  sorted_conn_ids.resize(n_two_way_conns);
  sorted_stencil_ids.reserve(n_two_way_stencil);

  index_t f_acc = 0, s_acc = 0, conn_id, conn_counter = 0, size;
  vector<index_t> ind;
  for (index_t i = 0; i < n_blocks; i++)
  {
	const auto& cur_cell = t_idxs[i];
	for (const auto& conn : cur_cell)
	{
	  block_m[conn_counter] = i;
	  block_p[conn_counter] = conn.second;
	  offset[conn_counter] = s_acc;
	  conn_id = conn.conn_id;

	  copy_n(one_way_hooke_rhs.begin() + conn_id * n_dim, n_dim, hooke_rhs.begin() + conn_counter * n_dim);
	  copy_n(one_way_biot_rhs.begin() + conn_id * n_dim, n_dim, biot_rhs.begin() + conn_counter * n_dim);
	  darcy_rhs[conn_counter] = one_way_darcy_rhs[conn_id];
	  vol_strain_rhs[conn_counter] = one_way_vol_strain_rhs[conn_id];

	  size = one_way_offset[conn_id + 1] - one_way_offset[conn_id];
	  ind.resize(size);
	  iota(ind.begin(), ind.end(), one_way_offset[conn_id]);
	  stable_sort(ind.begin(), ind.end(),
		[this](index_t i1, index_t i2) {return one_way_stencil[i1] < one_way_stencil[i2]; });

	  for (index_t j = 0; j < size; j++)
	  {
		stencil[j + s_acc] = one_way_stencil[ind[j]];
		copy_n(one_way_hooke.begin() + n_hooke * ind[j], n_hooke, hooke_tran.begin() + (j + s_acc) * n_hooke);
		copy_n(one_way_biot.begin() + n_biot * ind[j], n_biot, biot_tran.begin() + (j + s_acc) * n_biot);
		copy_n(one_way_darcy.begin() + n_darcy * ind[j], n_darcy, darcy_tran.begin() + (j + s_acc) * n_darcy);
		copy_n(one_way_vol_strain.begin() + n_vol_strain * ind[j], n_vol_strain, vol_strain_tran.begin() + (j + s_acc) * n_vol_strain);
		sorted_stencil_ids.push_back(ind[j]);
	  }
	  s_acc += size;

	  // store sorted conn ids
	  it = std::find(contact_cell_ids.begin(), contact_cell_ids.end(), std::make_pair(i, conn.second));
	  if (it != contact_cell_ids.end())
		fault_conn_id[std::distance(contact_cell_ids.begin(), it)].push_back(conn_counter);
	  it = std::find(contact_cell_ids.begin(), contact_cell_ids.end(), std::make_pair(conn.second, i));
	  if (it != contact_cell_ids.end())
		fault_conn_id[std::distance(contact_cell_ids.begin(), it)].push_back(conn_counter);

	  sorted_conn_ids[conn_counter] = conn_id;
	  conn_counter++;
	}
  }
  offset.back() = s_acc;

  n_conns = n_two_way_conns;

  // take stencil for contact into account
  index_t prev_num;
  for (index_t i = 0; i < n_fracs; i++)
  {
	const index_t cell_ids[] = { i + n_matrix, contact_cell_ids[i].first, contact_cell_ids[i].second };
	for (const auto& cell_id : cell_ids)
	{
	  auto& cell1 = cell_stencil[cell_id];
	  prev_num = cell1.size();
	  for (const index_t& conn_id : fault_conn_id[i])
	  {
		for (k = offset[conn_id]; k < offset[conn_id + 1]; k++)
		{
		  if (stencil[k] < n_blocks)
		  {
			it1 = find(cell1.begin(), cell1.end(), stencil[k]);
			if (it1 == cell1.end())
			  cell1.insert(lower_bound(cell1.begin(), cell1.end(), stencil[k]), stencil[k]);
		  }
		}
	  }
	  n_links += cell1.size() - prev_num;
	}
  }

  return 0;
}

int
conn_mesh::reverse_and_sort_pme_mech_discretizer()
{
  cout << "Processing mesh: " << n_blocks << " reservoir blocks including " << n_conns << " connections\n";

  cell_stencil.resize(n_blocks);
  struct ClosestCmp {
	index_t second;
	index_t conn_id;
	bool operator()(const ClosestCmp& a, const ClosestCmp& b)
	{
	  return a.second < b.second;
	}
  };
  /// [n_blocks] map of connections [block_p, conn_idx] per block
  std::vector<std::vector<ClosestCmp>> t_idxs;
  t_idxs.resize(n_blocks + n_bounds);
  bool notBound;
  index_t n_two_way_stencil = 0, k;
  std::vector<index_t>::iterator it1;
  for (index_t i = 0; i < n_conns; i++)
  {
	notBound = (one_way_block_m[i] < n_blocks);
	if (notBound)
	  n_two_way_stencil += one_way_offset[i + 1] - one_way_offset[i];

	for (k = one_way_offset[i]; k < one_way_offset[i + 1]; k++)
	{
	  if (one_way_stencil[k] < n_blocks)
	  {
		if (notBound)
		{
		  auto& cell1 = cell_stencil[one_way_block_m[i]];
		  it1 = find(cell1.begin(), cell1.end(), one_way_stencil[k]);
		  if (it1 == cell1.end())
			cell1.insert(lower_bound(cell1.begin(), cell1.end(), one_way_stencil[k]), one_way_stencil[k]);
		}
	  }
	}
	// save connection's id per cell
	auto& t_m = t_idxs[one_way_block_m[i]];
	ClosestCmp s_m = { one_way_block_p[i], i };
	t_m.push_back(s_m);
	//t_m.insert(lower_bound(t_m.begin(), t_m.end(), s_m, ClosestCmp()), s_m); // store in increasing order
  }

  // number of two-way connection (only from blocks)
  index_t n_two_way_conns = 0;
  // n_links is a number of non-zero elements in jacobian
  n_links = 0;
  for (index_t i = 0; i < n_blocks; ++i)
  {
	n_links += cell_stencil[i].size();
	n_two_way_conns += t_idxs[i].size();
  }

  // save current conn ids
  for (index_t i = n_matrix; i < n_res_blocks; i++)
  {
	const auto& face1 = t_idxs[i][t_idxs[i].size() - 1];
	const auto& face2 = t_idxs[i][t_idxs[i].size() - 2];
	contact_cell_ids.push_back({ face1.second, face2.second });
  }
  std::vector<std::pair<index_t, index_t>>::iterator it;

  // store two-way sorted connections
  grav_coef.assign(n_two_way_conns, 0);
  block_m.resize(n_two_way_conns);
  block_p.resize(n_two_way_conns);
  size_t n_hooke = n_dim * n_vars, n_biot = n_dim, n_darcy = 1, n_vol_strain = n_vars, n_thermal = n_dim, n_fourier = 1;
  hooke_tran.resize(n_two_way_stencil * n_hooke);
  biot_tran.resize(n_two_way_stencil * n_biot);
  darcy_tran.resize(n_two_way_stencil * n_darcy);
  vol_strain_tran.resize(n_two_way_stencil * n_vol_strain);
  thermal_traction_tran.resize(n_two_way_stencil * n_thermal);
  fourier_tran.resize(n_two_way_stencil * n_fourier);
  hooke_rhs.resize(n_two_way_conns * n_dim);
  biot_rhs.resize(n_two_way_conns * n_dim);
  darcy_rhs.resize(n_two_way_conns);
  vol_strain_rhs.resize(n_two_way_conns);
  stencil.resize(n_two_way_stencil);
  offset.resize(n_two_way_conns + 1);
  sorted_conn_ids.resize(n_two_way_conns);
  sorted_stencil_ids.reserve(n_two_way_stencil);

  index_t f_acc = 0, s_acc = 0, conn_id, conn_counter = 0, size;
  vector<index_t> ind;
  for (index_t i = 0; i < n_blocks; i++)
  {
	const auto& cur_cell = t_idxs[i];
	for (const auto& conn : cur_cell)
	{
	  block_m[conn_counter] = i;
	  block_p[conn_counter] = conn.second;
	  offset[conn_counter] = s_acc;
	  conn_id = conn.conn_id;

	  copy_n(one_way_hooke_rhs.begin() + conn_id * n_dim, n_dim, hooke_rhs.begin() + conn_counter * n_dim);
	  copy_n(one_way_biot_rhs.begin() + conn_id * n_dim, n_dim, biot_rhs.begin() + conn_counter * n_dim);
	  darcy_rhs[conn_counter] = one_way_darcy_rhs[conn_id];
	  vol_strain_rhs[conn_counter] = one_way_vol_strain_rhs[conn_id];

	  size = one_way_offset[conn_id + 1] - one_way_offset[conn_id];
	  ind.resize(size);
	  iota(ind.begin(), ind.end(), one_way_offset[conn_id]);
	  stable_sort(ind.begin(), ind.end(),
		[this](index_t i1, index_t i2) {return one_way_stencil[i1] < one_way_stencil[i2]; });

	  for (index_t j = 0; j < size; j++)
	  {
		stencil[j + s_acc] = one_way_stencil[ind[j]];
		copy_n(one_way_hooke.begin() + n_hooke * ind[j], n_hooke, hooke_tran.begin() + (j + s_acc) * n_hooke);
		copy_n(one_way_biot.begin() + n_biot * ind[j], n_biot, biot_tran.begin() + (j + s_acc) * n_biot);
		copy_n(one_way_darcy.begin() + n_darcy * ind[j], n_darcy, darcy_tran.begin() + (j + s_acc) * n_darcy);
		copy_n(one_way_vol_strain.begin() + n_vol_strain * ind[j], n_vol_strain, vol_strain_tran.begin() + (j + s_acc) * n_vol_strain);
		copy_n(one_way_thermal_traction.begin() + n_thermal * ind[j], n_thermal, thermal_traction_tran.begin() + (j + s_acc) * n_thermal);
		copy_n(one_way_fourier.begin() + n_fourier * ind[j], n_fourier, fourier_tran.begin() + (j + s_acc) * n_fourier);
		sorted_stencil_ids.push_back(ind[j]);
	  }
	  s_acc += size;

	  // store sorted conn ids
	  it = std::find(contact_cell_ids.begin(), contact_cell_ids.end(), std::make_pair(i, conn.second));
	  if (it != contact_cell_ids.end())
		fault_conn_id[std::distance(contact_cell_ids.begin(), it)].push_back(conn_counter);
	  it = std::find(contact_cell_ids.begin(), contact_cell_ids.end(), std::make_pair(conn.second, i));
	  if (it != contact_cell_ids.end())
		fault_conn_id[std::distance(contact_cell_ids.begin(), it)].push_back(conn_counter);

	  sorted_conn_ids[conn_counter] = conn_id;
	  conn_counter++;
	}
  }
  offset.back() = s_acc;

  n_conns = n_two_way_conns;

  // take stencil for contact into account
  index_t prev_num;
  for (index_t i = 0; i < n_fracs; i++)
  {
	const index_t cell_ids[] = { i + n_matrix, contact_cell_ids[i].first, contact_cell_ids[i].second };
	for (const auto& cell_id : cell_ids)
	{
	  auto& cell1 = cell_stencil[cell_id];
	  prev_num = cell1.size();
	  for (const index_t& conn_id : fault_conn_id[i])
	  {
		for (k = offset[conn_id]; k < offset[conn_id + 1]; k++)
		{
		  if (stencil[k] < n_blocks)
		  {
			it1 = find(cell1.begin(), cell1.end(), stencil[k]);
			if (it1 == cell1.end())
			  cell1.insert(lower_bound(cell1.begin(), cell1.end(), stencil[k]), stencil[k]);
		  }
		}
	  }
	  n_links += cell1.size() - prev_num;
	}
  }

  return 0;
}

int
conn_mesh::init_grav_coef(value_t grav_const)
{

  for (index_t j = 0; j < n_conns; ++j)
  {
    grav_coef[j] = (depth[block_m[j]] - depth[block_p[j]]) * grav_const;
  }

  return 0;
}

int conn_mesh::init_spe(value_t grav_acceleration_for_spe)
{
	// Calculate and store specific potential energy (spe) at cell centroids
	cell_spe.assign(n_blocks, 0);

	// depth can be LONGER than n_blocks: the boundary-aware (MPFA) init_* overloads
	// size it n_res_blocks + n_bounds, and add_wells_mpfa never shrinks it. Bound
	// the loop by the vector actually written -- iterating depth.size() overflowed
	// cell_spe on MPFA meshes (heap corruption -> malloc()/0xC0000005 aborts; see
	// 2ph_do_thermal_mpfa). Only cell_spe[block < n_blocks] is ever read by the
	// engines, so clamping is lossless.
	const size_t n_spe = std::min(static_cast<size_t>(n_blocks), depth.size());
	for (size_t i = 0; i < n_spe; i++)
	{
		// It is multiplied by -1 because for spe height needs to be used instead of depth
		// It is multiplied by 1e-3 to convert Joule to kilo Joule
		// Use depth[0] as the reference depth
		cell_spe[i] = - (depth[i] - depth[0]) * grav_acceleration_for_spe * 1e-3;
	}

	return 0;
}

int conn_mesh::get_res_tran(std::vector<value_t>& res_tran, std::vector<value_t>& res_tranD)
{
  res_tran.resize(n_one_way_conns_res);


  for (index_t j = 0; j < n_one_way_conns_res; ++j)
  {
    res_tran[j] = tran[one_way_to_conn_index_forward[j]];
  }

  if (tranD.size())
  {
    res_tranD.resize(n_one_way_conns_res);

    for (index_t j = 0; j < n_one_way_conns_res; ++j)
    {
      res_tranD[j] = tranD[one_way_to_conn_index_forward[j]];
    }
  }

  return 0;
}

int conn_mesh::set_res_tran(std::vector<value_t>& res_tran, std::vector<value_t>& res_tranD)
{

  for (index_t j = 0; j < n_one_way_conns_res; ++j)
  {
    tran[one_way_to_conn_index_forward[j]] = res_tran[j];
    tran[one_way_to_conn_index_reverse[j]] = res_tran[j];
  }

  if (tranD.size())
  {
    for (index_t j = 0; j < n_one_way_conns_res; ++j)
    {
      tranD[one_way_to_conn_index_forward[j]] = res_tranD[j];
      tranD[one_way_to_conn_index_reverse[j]] = res_tranD[j];
    }
  }

  return 0;
}

int conn_mesh::get_wells_tran(std::vector<value_t>& well_tran)
{
  well_tran.resize(n_perfs);
  index_t i = 0;

  for (index_t j = 0; j < n_conns; ++j)
  {
    if ((block_m[j] < n_res_blocks) && (block_p[j] > n_res_blocks))
    {
      // this is a well perforation in forward direction (reservoir->well)
      well_tran[i++] = tran[j];
    }
  }

  return 0;
}

int conn_mesh::set_wells_tran(std::vector<value_t>& well_tran)
{
  index_t i = 0;

  for (index_t j = 0; j < n_conns; ++j)
  {
    if ((block_m[j] < n_res_blocks) && (block_p[j] > n_res_blocks))
    {
      // update correspondent forward and reverse connections
      tran[one_way_to_conn_index_forward[conn_index_to_one_way[j]]] = well_tran[i];
      tran[one_way_to_conn_index_reverse[conn_index_to_one_way[j]]] = well_tran[i];

      i++;
    }
  }

  return 0;
}

int conn_mesh::add_wells(std::vector<ms_well *> &wells)
{
  // Wells are modeled as a 1D sequence of small grid blocks representing segments,
  // which are connected to the reservoir. For EPM wells, however, there is one more grid block
  // per well, which is at the top, connected to the first well segment,
  // served as a container for well control equations.

  index_t well_head_idx = n_res_blocks;
  n_perfs = 0;
  n_res_conns = n_conns;

  //  Add well connections
  for (index_t iw = 0; iw < wells.size(); iw++)
  {
	  wells[iw]->well_head_idx = well_head_idx; // wellhead (topmost well segment)
	  wells[iw]->well_body_idx = well_head_idx + 1; // well body (segment right below the wellhead)

	  index_t n_segments = 0;
	  // Add connections between well segments and reservoir
	  for (index_t p = 0; p < wells[iw]->perforations.size(); p++)
	  {
		  index_t i_w, i_r;
		  value_t wi, wid;
		  std::tie(i_w, i_r, wi, wid) = wells[iw]->perforations[p];
		  add_conn(i_w + well_head_idx + 1, i_r, wi, wid, false);
		  n_perfs++;
		  n_segments = max(n_segments, i_w + 1);
	  }
	  // This if-block can affect the number of segments if the well is of the DFM type and there is or are unperforated segments below the lowermost perforated segment of the well.
	  if (wells[iw]->ms_type == ms_well::MS_Type::DFM)
	  {
		  n_segments = max(n_segments, wells[iw]->num_segments - 1);
	  }

	  // Add connection between well segments
	  bool is_dfm_well;
	  index_t n_seg_conns;
	  if (wells[iw]->ms_type == ms_well::MS_Type::EPM)
	  {
		  is_dfm_well = false;
		  n_seg_conns = n_segments;
	  }
	  else if (wells[iw]->ms_type == ms_well::MS_Type::DFM)
	  {
		  is_dfm_well = true;
		  n_seg_conns = wells[iw]->num_segments - 1;
	  }
	  for (index_t seg = 0; seg < n_seg_conns; ++seg)
	  {
		  add_conn(well_head_idx + seg, well_head_idx + seg + 1, wells[iw]->well_transmissibility, 0, is_dfm_well);
	  }

	  // Add connection between DFM well segments and reservoir cells for lateral heat transfer (for heat conduction only)
	  if (wells[iw]->ms_type == ms_well::MS_Type::DFM && wells[iw]->with_lateral_heat_transfer)
	  {
		  add_connection_for_lateral_heat_exchange_for_dfm(wells[iw]);
	  }

	  well_head_idx += n_segments + 1;
	  wells[iw]->n_segments = n_segments;
	  wells[iw]->well_bottom_idx = wells[iw]->well_head_idx + wells[iw]->n_segments;
  }

  // Store index of connection between wellhead and the lower segment (i.e., wellhead connection)
  store_wellhead_conn_idx(n_res_conns, wells);

  // If the model has at least a DFM well, set has_dfm_well to true.
  has_dfm_well = false;
  for (ms_well* w : wells)
  {
	  if (w->ms_type == ms_well::MS_Type::DFM)
	  {
		  has_dfm_well = true;
		  break;
	  }
  }

  // connect_segments(wells[0], wells[1], wells[0]->n_segments, wells[1]->n_segments);

  index_t total_num_segments = 0;
  for (index_t iw = 0; iw < wells.size(); iw++)
  {
	  total_num_segments += wells[iw]->n_segments + 1;   // 1 is the wellhead segment
  }
  index_t total_num_cells = total_num_segments + n_blocks;

  // Add properties of well segments
  volume.resize(total_num_cells);
  poro.resize(total_num_cells);
  initial_state.resize(total_num_cells * n_vars);
  op_num.resize(total_num_cells);
  depth.resize(total_num_cells + n_bounds);

  heat_capacity.resize(total_num_cells);
  rock_cond.resize(total_num_cells + n_bounds);
  mob_multiplier.resize(2 * total_num_cells);

  for (index_t iw = 0; iw < wells.size(); iw++)
  {
	  const index_t well_head_idx = wells[iw]->well_head_idx;

	  if (wells[iw]->ms_type == ms_well::MS_Type::EPM)
	  {
		  // depth of the wellhead segment - well controls work at this depth
		  depth[well_head_idx] = wells[iw]->well_head_depth;
		  for (index_t p = 0; p < wells[iw]->n_segments + 1; p++)
		  {
			  volume[well_head_idx + p] = wells[iw]->segment_volume;
			  poro[well_head_idx + p] = 1;
			  op_num[well_head_idx + p] = 0;
			  heat_capacity[well_head_idx + p] = 0;
			  mob_multiplier[well_head_idx * 2 + p * 2] = 1;
			  mob_multiplier[well_head_idx * 2 + p * 2 + 1] = 1;
			  if (p > 0)// p==0 is a ghost cell for the well treatment
			  {
				  int r_i = std::get<1>(wells[iw]->perforations[p - 1]);
				  int w_i = well_head_idx + p;
				  // copy properties for the well blocks from the reservoir blocks
				  rock_cond[w_i] = rock_cond[r_i];
				  // Align depth of perforated well segment with reservoir block
				  depth[w_i] = depth[r_i];
			  }
		  }
	  }
	  else if (wells[iw]->ms_type == ms_well::MS_Type::DFM)
	  {
		  std::copy(wells[iw]->segment_depths.begin(), wells[iw]->segment_depths.end(), depth.begin() + well_head_idx);
		  // DFM perforations must connect a well segment and reservoir block at the same depth.
		  for (index_t p = 0; p < wells[iw]->perforations.size(); p++)
		  {
			  index_t i_w, r_i;
			  value_t wi, wid;
			  std::tie(i_w, r_i, wi, wid) = wells[iw]->perforations[p];
			  const index_t w_i = well_head_idx + i_w + 1;
			  if (std::fabs(depth[w_i] - depth[r_i]) > static_cast<value_t>(1.0e-3))
			  {
				  std::ostringstream msg;
				  msg << "DFM well '" << wells[iw]->name << "' perforation " << p
				      << " is not aligned with its reservoir cell: depth[" << w_i
				      << "] = " << depth[w_i] << " m, depth[" << r_i
				      << "] = " << depth[r_i] << " m.";
				  throw std::runtime_error(msg.str());
			  }
		  }
		  std::copy(wells[iw]->segment_volumes.begin(), wells[iw]->segment_volumes.end(), volume.begin() + well_head_idx);
		  std::fill(poro.begin() + well_head_idx, poro.begin() + well_head_idx + wells[iw]->num_segments, 1);
		  std::fill(op_num.begin() + well_head_idx, op_num.begin() + well_head_idx + wells[iw]->num_segments, 0);
		  std::fill(heat_capacity.begin() + well_head_idx, heat_capacity.begin() + well_head_idx + wells[iw]->num_segments, 0);
		  for (index_t p = 0; p < wells[iw]->num_segments; p++)
		  {
			  mob_multiplier[well_head_idx * 2 + p * 2] = 1;
			  mob_multiplier[well_head_idx * 2 + p * 2 + 1] = 1;
		  }
	  }
  }

  n_blocks = total_num_cells;

  return 0;
}

/**
* @brief Add connections for lateral heat exchange (solely heat conduction) between DFM wells and their surrounding reservoir
*/
void conn_mesh::add_connection_for_lateral_heat_exchange_for_dfm(ms_well* &well)
{
	for (index_t i = 0; i < well->connections_for_lateral_heat_transfer.size(); i++)
	{
		index_t i_w, i_r;
		value_t wid;
		std::tie(i_w, i_r, wid) = well->connections_for_lateral_heat_transfer[i];

		value_t wi = 0.0;
		add_conn(i_w + well->well_head_idx, i_r, wi, wid, false);
	}
}

/**
* Store wellhead connection index of wells
*/
void conn_mesh::store_wellhead_conn_idx(index_t n_res_conns, std::vector<ms_well*> &wells)
{
	index_t num_conns;
	// Reservoir connections
	num_conns = n_res_conns;
	for (ms_well* w : wells)
	{
		// Perforations of each well
		num_conns += w->perforations.size();

		// Store starting connection index (wellhead connection) of the well
		w->well_head_conn_idx = num_conns;

		if (w->ms_type == ms_well::MS_Type::EPM)
		{
			// Connections between EPM segments
			num_conns += w->n_segments;
		}
		else if (w->ms_type == ms_well::MS_Type::DFM)
		{
			// Connections between DFM segments
			num_conns += w->num_segments - 1;

			if (w->with_lateral_heat_transfer)
			{
				// Connections of lateral heat transfer
				num_conns += w->connections_for_lateral_heat_transfer.size();
			}
		}
	}
}

// well_transmissibility of the first well used
int conn_mesh::connect_segments(ms_well* well1, ms_well* well2, int iseg1, int iseg2, int verbose)
{
	if (verbose)
		cout << "Added connection between well " << well1->name << " head idx=" << well1->well_head_idx << " segment idx="  << iseg1 << " and well " <<
																								well2->name << " head idx=" << well2->well_head_idx << " segment idx="  << iseg2 << endl;
	add_conn(well1->well_head_idx + iseg1, well2->well_head_idx + iseg2, well1->well_transmissibility, 0, false);
	return 0;
}

int conn_mesh::add_wells_mpfa(std::vector<ms_well *> &wells, const uint8_t P_VAR, value_t g_constant)
{
	index_t well_head_idx = n_res_blocks;
	n_perfs = 0;

	index_t dofs_num = 0;  // number of degrees of freedom
	index_t n_segments, i_w, i_r;
	value_t wi, wid;
	for (index_t iw = 0; iw < wells.size(); iw++)
	{
		n_segments = 0;
		for (index_t p = 0; p < wells[iw]->perforations.size(); p++)
		{
			std::tie(i_w, i_r, wi, wid) = wells[iw]->perforations[p];
			n_segments = max(n_segments, i_w + 1);
		}
		dofs_num += n_segments + 1;
	}
	// shift boundary indices & arrays with boundary properties
	shift_boundary_ids_mpfa(dofs_num);

	// Resize mesh arrays by number of well blocks and head blocks (one per well)
	n_blocks += dofs_num;
	volume.resize(volume.size() + dofs_num);
	poro.resize(poro.size() + dofs_num);
	initial_state.resize(initial_state.size() + dofs_num * n_vars);
	op_num.resize(op_num.size() + dofs_num);
	//depth.resize(depth.size() + dofs_num);
	if (displacement.size())
		displacement.resize(displacement.size() + 3 * dofs_num);
	if (ref_pressure.size())
	  ref_pressure.resize(ref_pressure.size() + dofs_num);
	if (ref_temperature.size())
	  ref_temperature.resize(ref_temperature.size() + dofs_num);
	if (th_poro.size())
	  th_poro.resize(th_poro.size() + dofs_num);
	heat_capacity.resize(heat_capacity.size() + dofs_num);
	//rock_cond.resize(n_blocks + n_bounds);

	// Wells are modeled as a 1D sequence of small grid blocks (W-blocks) representing segments,
	// which are connected to the reservoir. In addition, there is one more grid block (H-block)
	// per well, which is at the top, connected to the first well segment,
	// served as a container for well control equations.

	//  Add well connections
	for (index_t iw = 0; iw < wells.size(); iw++)
	{
		wells[iw]->well_head_idx = well_head_idx; // well head
		wells[iw]->well_body_idx = well_head_idx + 1; // well body

		n_segments = 0;
		for (index_t p = 0; p < wells[iw]->perforations.size(); p++)
		{
			std::tie(i_w, i_r, wi, wid) = wells[iw]->perforations[p];
			n_segments = max(n_segments, i_w + 1);
		}
		wells[iw]->n_segments = n_segments;
		wells[iw]->well_bottom_idx = wells[iw]->well_head_idx + wells[iw]->n_segments;

		// Set depths of well nodes BEFORE creating chain connections so that
		// the hydrostatic gravity correction can be computed from depth differences.
		depth[well_head_idx] = wells[iw]->well_head_depth;
		// Segment p takes its depth from perforations[p], so the first n_segments perforations
		// must lie on segments 0, 1, ..., n_segments - 1 in this order. add_perforation produces
		// that (ms_epm=True: one perforation per segment; ms_epm=False: one segment); any other
		// layout would give wrong hydrostatic terms along the well, or read past the perforations.
		if (n_segments > (index_t)wells[iw]->perforations.size())
			throw std::runtime_error("add_wells_mpfa: well " + wells[iw]->name + " has " +
			                         std::to_string(n_segments) + " segments but only " +
			                         std::to_string(wells[iw]->perforations.size()) + " perforations");
		for (index_t p = 0; p < n_segments; p++)
		{
			if (std::get<0>(wells[iw]->perforations[p]) != p)
				throw std::runtime_error("add_wells_mpfa: well " + wells[iw]->name + ": perforation " +
				                         std::to_string(p) + " is on segment " +
				                         std::to_string(std::get<0>(wells[iw]->perforations[p])) +
				                         ", expected segment " + std::to_string(p));
			// Align depth of each body segment with its perforated reservoir block
			int r_i = std::get<1>(wells[iw]->perforations[p]);
			depth[well_head_idx + p + 1] = depth[r_i];
		}

		// connections between well segments and reservoir
		for (index_t p = 0; p < wells[iw]->perforations.size(); p++)
		{
			std::tie(i_w, i_r, wi, wid) = wells[iw]->perforations[p];
			add_conn_block(i_w + well_head_idx + 1, i_r, wi, wid, P_VAR);
			n_perfs++;
		}
		// connections between segments — include hydrostatic gravity correction so that
		// the equilibrium pressure gradient along the chain matches the reservoir.
		for (index_t p = 0; p < n_segments; p++)
		{
			// The Darcy stencil is T * (p_parent - p_child), so hydrostatic balance
			// requires the opposing child-to-parent coordinate difference here.
			value_t dz = depth[well_head_idx + p + 1] - depth[well_head_idx + p];
			value_t grav_rhs = wells[iw]->well_transmissibility * g_constant * dz;
			add_conn_block(well_head_idx + p, well_head_idx + p + 1,
			               wells[iw]->well_transmissibility, 0, P_VAR, grav_rhs);
		}
		well_head_idx += n_segments + 1;
	}

	for (index_t iw = 0; iw < wells.size(); iw++)
	{
		const index_t well_head_idx = wells[iw]->well_head_idx;

		for (index_t p = 0; p < wells[iw]->n_segments + 1; p++)
		{
			volume[well_head_idx + p] = wells[iw]->segment_volume;
			poro[well_head_idx + p] = 1;
			if (th_poro.size())
			  th_poro[well_head_idx + p] = 0;
			op_num[well_head_idx + p] = 0;
			heat_capacity[well_head_idx + p] = 0;
			rock_cond[well_head_idx + p] = 0;
		}
	}

	return 0;
}

void conn_mesh::shift_boundary_ids_mpfa(const int n)
{
	for (int conn_id = 0; conn_id < n_conns; conn_id++)
	{
		if (one_way_block_p[conn_id] >= n_blocks)
			one_way_block_p[conn_id] += n;

		for (int conn_st_id = one_way_offset[conn_id]; conn_st_id < one_way_offset[conn_id + 1]; conn_st_id++)
		{
			if (one_way_stencil[conn_st_id] >= n_blocks)
				one_way_stencil[conn_st_id] += n;
		}
	}

	// shift properties
	depth.insert(depth.begin() + n_blocks, n, 0.0);
	rock_cond.insert(rock_cond.begin() + n_blocks, n, 0.0);
}
