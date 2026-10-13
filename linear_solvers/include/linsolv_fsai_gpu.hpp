//*************************************************************************
//    Copyright (c) 2026
//    Delft University of Technology, the Netherlands
//    Netherlands eScience Center
//
//    This file is part of the open Delft Advanced Research Terra Simulator (opendarts)
//
//    opendarts is free software: you can redistribute it and/or modify
//    it under the terms of the Apache License.
//
//    DARTS is distributed in the hope that it will be useful,
//    but WITHOUT ANY WARRANTY; without even the implied warranty of
//    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
// *************************************************************************

//--------------------------------------------------------------------------
#ifndef OPENDARTS_LINEAR_SOLVERS_LINSOLV_FSAI_GPU_HPP
#define OPENDARTS_LINEAR_SOLVERS_LINSOLV_FSAI_GPU_HPP
//--------------------------------------------------------------------------

#ifdef WITH_GPU

#include <vector>

#include <cuda_runtime.h>

#include "data_types.hpp"
#include "csr_matrix.hpp"
#include "linear_solver_base.hpp"
#include "linsolv_iface_bos.hpp"

namespace opendarts
{
  namespace linear_solvers
  {
    /** @brief Block factorised sparse approximate inverse (FSAI) preconditioner on the GPU.

        Drop-in alternative for the exact block-ILU(0) second stage of the GPU
        CPR (linsolv_cpr_gpu::full_system_preconditioner). The cuSPARSE
        level-scheduled triangular solves are dependency-bound; the FSAI apply
        is two block SpMVs with no data dependence between block rows:

            M^-1 = F_U D^-1 F_L,      applied as  X = F_U (F~_L B),  F~_L = D^-1 F_L.

        Block FSAI on a static pattern: pattern power p of the structurally
        symmetric block pattern of A, with multi-hop paths not passing through
        hub rows (rows whose 1-hop degree exceeds the hub degree, such as well
        bodies with many perforations; the default threshold is derived from
        the degree distribution as max(2 p95, p95 + 4)). Rows with |S_i| above
        the cap (the largest |S_i| of a non-hub row) receive identity factor
        rows. With S_i = { j < i : (i,j) in the pattern },
        block row i of F_L and block column i of F_U solve the local dense systems

            [F_L]_{i,S_i} A[S_i,S_i] = -A[i,S_i],   A[S_i,S_i] [F_U]_{S_i,i} = -A[S_i,i],

        and D_i = A_ii - A[i,S_i] A[S_i,S_i]^-1 A[S_i,i] (the local Schur
        complement, exact for D = blockdiag(F_L A F_U) when nothing is
        post-filtered). Rows whose |S_i| exceeds the cap, whose local system
        does not fit the shared-memory budget (device opt-in limit), or whose
        local LU / D_i is numerically singular receive identity factor
        rows/columns (block Jacobi on that row; D_i = A_ii, or I if that is
        singular too). Singularity is detected with a round-off-relative,
        column-relative pivot test (pivot < 1e-13 times the maximum of the
        original column), a finiteness check of the factor entries and the
        max-norm condition estimate of D_i. A row with a singular D_i keeps
        the identity (x_i = r_i).

        The pattern, the two BSR structures and the gather maps are built once
        on the host in init(); setup() runs one thread block per block row
        (dense LU with partial pivoting in shared memory, N right-hand sides,
        Gauss-Jordan inverse of D_i, D_i^-1 folded into row i of F_L); solve()
        is two block SpMV kernels. The apply is a fixed linear operator (safe
        under standard, non-flexible GMRES).

        The filter is a static-pattern VALUE filter: a block with
        ||A_ij||_F < filter sqrt(||A_ii|| ||A_jj||) enters the local systems
        as zero, but the pattern (and the apply cost) is not shrunk.

        DARTS_FSAI_VERBOSE=1 also lists the fallback rows at init and reports
        the numerical fallbacks of every setup.
    */
    template <uint8_t N_BLOCK_SIZE>
    class linsolv_fsai_gpu : public opendarts::linear_solvers::linsolv_iface_bos<N_BLOCK_SIZE>,
                             public opendarts::linear_solvers::linear_solver_base
    {
    public:
      /** @param pattern_power - pattern power p of the factors: the block
              pattern of A (1) or of A^p (values below 1 are taken as 1).
          @param filter - value filter of the local systems, relative to the
              diagonal blocks (0 = off).
          @param hub_degree - rows whose 1-hop degree exceeds this are hubs,
              excluded as intermediate hops of the pattern power; 0 = derived
              from the degree distribution. */
      linsolv_fsai_gpu(int pattern_power = 1, double filter = 0.0, int hub_degree = 0);

      ~linsolv_fsai_gpu();

      using opendarts::linear_solvers::linsolv_iface_bos<N_BLOCK_SIZE>::init;
      using opendarts::linear_solvers::linsolv_iface_bos<N_BLOCK_SIZE>::setup;

      //////////////////////
      // linear_solver_base
      //////////////////////

      int solve(opendarts::linear_solvers::csr_matrix_base * /*matrix*/,
        opendarts::config::mat_float *v,
        opendarts::config::mat_float *r) override
      {
        return solve(v, r);
      }

      int init(opendarts::linear_solvers::csr_matrix_base *A,
        opendarts::config::index_t max_iters,
        opendarts::config::mat_float tolerance) override;

      int setup(opendarts::linear_solvers::csr_matrix_base *A) override;

      //////////////////////
      // linsolv_iface
      //////////////////////

      int set_prec(opendarts::linear_solvers::linsolv_iface * /*prec_input*/) override
      {
        return 0;
      }

      int init(opendarts::linear_solvers::csr_matrix<N_BLOCK_SIZE> *A_input,
        int max_iters,
        double tolerance) override
      {
        return this->init(static_cast<opendarts::linear_solvers::csr_matrix_base *>(A_input),
            static_cast<opendarts::config::index_t>(max_iters), static_cast<opendarts::config::mat_float>(tolerance));
      }

      int setup(opendarts::linear_solvers::csr_matrix<N_BLOCK_SIZE> *A_input) override
      {
        return this->setup(static_cast<opendarts::linear_solvers::csr_matrix_base *>(A_input));
      }

      int solve(opendarts::config::mat_float *B, opendarts::config::mat_float *X) override;

      /** Transposed apply (adjoint chain): not implemented, returns -1. */
      int solve_transposed(opendarts::config::mat_float *B,
        opendarts::config::mat_float *X) override;

      int get_n_iters() override
      {
        return 1;
      }

      opendarts::config::mat_float get_residual() override
      {
        return 0;
      }

      // --- diagnostics ---
      int n_fallback_structural() const { return n_fallback_cap + n_fallback_shmem; }
      /** Numerical fallbacks of the last setup (waits for its counters). */
      int n_fallback_numerical()
      {
        poll_counters(true);
        return n_fallback_num_lu + n_fallback_num_d;
      }
      const std::vector<opendarts::config::index_t> &fallback_rows() const { return fallback_rows_h; }

    private:
      void free_all();
      /** Reads the fallback counters of the previous setup once their copy has
          landed (block = wait for it); prints the first setup unconditionally
          and the first setup with fallbacks once. */
      int poll_counters(bool block);

      opendarts::linear_solvers::csr_matrix_base *A_saved = nullptr;
      opendarts::config::index_t n_rows = 0;
      opendarts::config::index_t n_nnz = 0;        // block nonzeros of A
      opendarts::config::index_t nnz_l = 0;        // block nonzeros of F_L (incl. diagonal)
      opendarts::config::index_t nnz_u = 0;        // block nonzeros of F_U (incl. diagonal)
      size_t nss = 0;                              // total size of the A[S_i,S_i] gather map

      // parameters
      int power = 1;             // pattern power
      int hub_degree_set = -1;   // constructor hub degree (-1: derive)
      int hub_degree = 16;       // effective threshold
      int hub_p95 = -1;          // 95th percentile of the 1-hop degree (derived policy)
      double filter_tol = 0.0;
      bool verbose = false;      // DARTS_FSAI_VERBOSE

      // pattern statistics
      int cap_used = 0;
      int s_max = 0;             // max |S_i| over the rows that keep their local system
      int n_hub = 0;
      int n_fallback_cap = 0;
      int n_fallback_shmem = 0;
      int n_fallback_num_lu = 0; // last polled setup: singular local LU
      int n_fallback_num_d = 0;  // last polled setup: singular D_i
      bool printed_num_fallback = false;
      int n_setups = 0;          // setups launched
      int n_setups_polled = 0;   // setups whose counters were read
      int n_setups_with_fallback = 0;
      bool counters_pending = false;
      std::vector<opendarts::config::index_t> fallback_rows_h;  // structural fallback rows (host)

      // launch configuration of the setup kernel (32 threads for local
      // systems of up to 16 unknowns, 64 above)
      int setup_threads = 64;
      size_t setup_shmem = 0;
      size_t shmem_limit = 0;      // device opt-in limit minus margin

      // host copies of the factor structures
      std::vector<opendarts::config::index_t> fl_rows_ptr, fl_cols_ind;   // [n_rows + 1], [nnz_l]
      std::vector<opendarts::config::index_t> fu_rows_ptr, fu_cols_ind;   // [n_rows + 1], [nnz_u]

      // device structures
      opendarts::config::index_t *fl_rows_ptr_d = nullptr;   // [n_rows + 1]
      opendarts::config::index_t *fl_cols_ind_d = nullptr;   // [nnz_l]  row i: S_i ascending, then i
      opendarts::config::index_t *fu_rows_ptr_d = nullptr;   // [n_rows + 1]
      opendarts::config::index_t *fu_cols_ind_d = nullptr;   // [nnz_u]  row j: j, then {i > j : j in S_i} ascending
      size_t *ss_ptr_d = nullptr;                            // [n_rows + 1] offsets into ss_map (|S_i|^2 per row)
      opendarts::config::index_t *ss_map_d = nullptr;        // block index of A[S_a, S_b] or -1
      opendarts::config::index_t *is_map_d = nullptr;        // [nnz_l] block index of A[i, S_a] or -1 (aligned with fl entries)
      opendarts::config::index_t *si_map_d = nullptr;        // [nnz_l] block index of A[S_a, i] or -1
      opendarts::config::index_t *fu_slot_d = nullptr;       // [nnz_l] slot of block (S_a, i) in fu_values
      opendarts::config::mat_float *fl_values_d = nullptr;   // [nnz_l * N^2]  D^-1 F_L
      opendarts::config::mat_float *fu_values_d = nullptr;   // [nnz_u * N^2]  F_U
      opendarts::config::mat_float *diag_norm_d = nullptr;   // [n_rows] ||A_ii||_F (filter only)
      opendarts::config::mat_float *tmp_d = nullptr;         // [n_rows * N] scratch: F~_L B
      int *counters_d = nullptr;                             // [2] numerical fallback counters
      int *counters_h = nullptr;                             // [2] pinned mirror (async copy-back)
      cudaEvent_t counters_ev = nullptr;                     // completion of that copy
    };
  } // namespace linear_solvers
} // namespace opendarts

#endif // WITH_GPU

//--------------------------------------------------------------------------
#endif // OPENDARTS_LINEAR_SOLVERS_LINSOLV_FSAI_GPU_HPP
//--------------------------------------------------------------------------
