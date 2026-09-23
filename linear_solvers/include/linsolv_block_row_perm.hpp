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
#ifndef OPENDARTS_LINEAR_SOLVERS_LINSOLV_BLOCK_ROW_PERM_HPP
#define OPENDARTS_LINEAR_SOLVERS_LINSOLV_BLOCK_ROW_PERM_HPP
//--------------------------------------------------------------------------

#include <vector>

#include "data_types.hpp"
#include "csr_matrix.hpp"
#include "linear_solver_base.hpp"
#include "linsolv_iface_bos.hpp"

namespace opendarts
{
  namespace linear_solvers
  {
    /** Block-local EQUATION (row) reordering wrapper: solves P A x = P b with the
        inner chain, where P permutes the N local equations inside every block row.
        A left permutation does not change x, so nothing is transformed back.

        WHY. DARTS orders the local equations as the component balances 0..nc-1
        and the local unknowns as [p, z_0, .., z_{nc-2}], so local equation k sits
        on the diagonal of unknown k-1 and equation 0 sits on PRESSURE. For flowing
        components that pairing is harmless: every balance depends strongly on p.
        With a NON-FLOWING first component (a mineral in a reactive-transport
        model) the (0,0) entry of every diagonal block is d(mineral balance)/dp,
        which goes to zero as the mineral is exhausted. cuSPARSE bsrilu02 (and any
        unpivoted block ILU) eliminates diagonal blocks WITHOUT pivoting, so it
        divides by that entry.

        MEASURED on a calcite dissolution model (237145 cells, N = 5, local
        equations [Solid, Ca, C, O, H], unknowns [p, zSolid, zCa, zC, zO]) with the
        production chain GMRES + CPR(AMGX | block-ILU(0)), on Jacobians captured
        from the run:
          - unpivoted LU pivots of the diagonal blocks span 4e-21 .. 7e+13;
          - the ILU stage stops being a LINEAR operator: for random u, v
            |M^-1(u+v) - M^-1 u - M^-1 v| / |..| = 1.2e-02 (0.92 measured through
            A M^-1), against 1e-15 for the AMG pressure stage -- pure rounding
            amplification; after the permutation below it is 2e-12;
          - non-flexible GMRES assumes a fixed linear preconditioner, so its
            recurrence residual decouples from the true one. Reported vs TRUE
            ||b - A x|| / ||b|| at 'convergence' (tol 1e-5): 8.3e-06 vs 4.6e-01,
            8.2e-06 vs 1.6e+00, 9.9e-06 vs 1.2e+05 on three consecutive Newton
            iterations; only the early, mineral-rich state is honest. The Newton
            updates built from those solves are wrong, and the nonlinear iteration
            diverges a few iterations later.
        With the equations re-paired as [H, Solid, Ca, C, O] -- perm = {4,0,1,2,3},
        i.e. the cyclic shift {nc-1, 0, .., nc-2}: every balance on the diagonal of
        the unknown it controls, the remaining (last) balance on pressure -- the
        same chain returns TRUE residual == reported residual (<= 1e-5) on all ten
        captured systems at unchanged iteration counts (39..197 healthy, ~312
        on already-diverged states). Exact per-cell Schur elimination of the
        mineral pair avoids the problem too (it never divides by that entry) but
        costs 1.4-2x the iterations on the same systems.

        The wrapper owns a device copy of the block values (same sparsity) and
        permutes the rows of every stored block at setup(); solve() permutes the
        right-hand side. Cost: one O(nnz N^2) copy kernel per setup.

        @tparam N_BLOCK_SIZE block size N.
    */
    template <uint8_t N_BLOCK_SIZE>
    class linsolv_block_row_perm : public opendarts::linear_solvers::linsolv_iface_bos<N_BLOCK_SIZE>,
                                   public opendarts::linear_solvers::linear_solver_base
    {
    public:
      /** @param on_device the matrix values / vectors handed to setup()/solve()
              are device pointers (GPU engine); otherwise host.
          @param perm size N; perm[r] = ORIGINAL local equation that becomes local
              row r. Must be a permutation of 0..N-1.
          @param n_perm_rows number of LEADING block rows to permute; block rows
              at or beyond it are copied unchanged. 0 = all block rows. The GPU
              engine passes n_res_blocks because well-HEAD rows hold control
              equations. Known limitation for models with wells: well-BODY blocks
              carry the same component balances and would want the permutation
              too, and the True-IMPES column sums of CPR mix the two numberings at
              perforated cells -- a preconditioner-quality issue only (P is block
              diagonal and orthogonal, x and the GMRES norm stay exact). */
      linsolv_block_row_perm(bool on_device, const std::vector<int> &perm,
                             opendarts::config::index_t n_perm_rows = 0);

      ~linsolv_block_row_perm();

      using opendarts::linear_solvers::linsolv_iface_bos<N_BLOCK_SIZE>::init;
      using opendarts::linear_solvers::linsolv_iface_bos<N_BLOCK_SIZE>::setup;

      //////////////////////
      // linear_solver_base
      //////////////////////

      int solve(opendarts::linear_solvers::csr_matrix_base * /*matrix*/,
        opendarts::config::mat_float *v, opendarts::config::mat_float *r) override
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

      /// Inner solver on the row-permuted system. Set BEFORE init(). Ownership
      /// follows linsolv_schur_elim: not owned unless set_inner_owned(true).
      int set_prec(opendarts::linear_solvers::linsolv_iface *prec_input) override
      {
        inner = prec_input;
        return 0;
      }

      void set_inner_owned(bool owned) { inner_owned = owned; }

      int init(opendarts::linear_solvers::csr_matrix<N_BLOCK_SIZE> *A_input, int max_iters, double tolerance) override
      {
        return this->init(static_cast<opendarts::linear_solvers::csr_matrix_base *>(A_input),
            static_cast<opendarts::config::index_t>(max_iters), static_cast<opendarts::config::mat_float>(tolerance));
      }
      int setup(opendarts::linear_solvers::csr_matrix<N_BLOCK_SIZE> *A_input) override
      {
        return this->setup(static_cast<opendarts::linear_solvers::csr_matrix_base *>(A_input));
      }

      int solve(opendarts::config::mat_float *B, opendarts::config::mat_float *X) override;

      int get_n_iters() override { return inner ? inner->get_n_iters() : 0; }
      opendarts::config::mat_float get_residual() override { return inner ? inner->get_residual() : 0; }
      void set_last_outer_iters(int n_iters) override { if (inner) inner->set_last_outer_iters(n_iters); }

    private:
      void free_device();

      opendarts::linear_solvers::linsolv_iface *inner = nullptr;
      bool inner_owned = false;
      opendarts::linear_solvers::csr_matrix<N_BLOCK_SIZE> *permuted = nullptr;
      opendarts::linear_solvers::csr_matrix_base *A_saved = nullptr;

      bool on_device = false;
      std::vector<uint8_t> perm;               // size N
      opendarts::config::index_t n_perm_rows_requested = 0;
      opendarts::config::index_t n_perm_rows = 0;
      opendarts::config::index_t n_rows = 0;
      opendarts::config::index_t n_nnz = 0;

      std::vector<opendarts::config::mat_float> b_perm;   // host path
      uint8_t *perm_d = nullptr;
      opendarts::config::mat_float *b_perm_d = nullptr;
    };

  } // namespace linear_solvers
} // namespace opendarts

//--------------------------------------------------------------------------
#endif /* OPENDARTS_LINEAR_SOLVERS_LINSOLV_BLOCK_ROW_PERM_HPP */
//--------------------------------------------------------------------------
