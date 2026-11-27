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
#ifndef OPENDARTS_LINEAR_SOLVERS_LINSOLV_PATTERN_REDUCE_HPP
#define OPENDARTS_LINEAR_SOLVERS_LINSOLV_PATTERN_REDUCE_HPP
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
    /** Reduced-pattern preconditioning: the inner preconditioner is set up on a
        copy of the matrix collapsed onto a given block pattern P and applied
        unchanged, while the Krylov solver around it keeps the full matrix. The
        solution of the linear system is that of the full matrix; the pattern
        only decides the cost and the quality of the preconditioner.

        Intended for a Jacobian whose stencil is wider than the connection graph
        of the mesh (a higher-order transport reconstruction, a multi-point
        flux) with P the connection graph: factorisations, triangular solves and
        the pressure hierarchy of the inner chain then have the size and depth
        of the two-point, first-order ones.

        Collapse (row path lumping): a block (i, k) outside P is shared equally
        among the blocks (i, j) of the common neighbours j of i and k in P, or
        added to (i, i) when there is none. Every block row keeps its sum, so
        the copy acts on a locally constant vector as the matrix does, and no
        diagonal block is reduced. Blocks of P absent from the matrix are
        structural zeros of the copy.

        The copy has the structure of P (built at init()); setup() fills its
        values through a block map (target block <- weighted source blocks).
        The inner chain is told the full matrix through set_reference_matrix().

        With a second chain (set_full_prec) the collapse is used only where it
        loses nothing: a matrix whose blocks outside P are all zero -- a
        first-order, two-point Jacobian assembled on the wider graph -- goes to
        the inner chain on the copy, any other matrix to the second chain as it
        is. setup() decides per matrix.

        @tparam N_BLOCK_SIZE block size N.
    */
    template <uint8_t N_BLOCK_SIZE>
    class linsolv_pattern_reduce : public opendarts::linear_solvers::linsolv_iface_bos<N_BLOCK_SIZE>,
                                   public opendarts::linear_solvers::linear_solver_base
    {
    public:
      /** @param on_device the matrix values and vectors of setup()/solve() are
              device pointers.
          @param pattern_rows, pattern_cols block CSR structure of P: columns
              ascending within a row, the diagonal block in every row. */
      linsolv_pattern_reduce(bool on_device, const std::vector<opendarts::config::index_t> &pattern_rows,
                             const std::vector<opendarts::config::index_t> &pattern_cols);

      ~linsolv_pattern_reduce();

      using opendarts::linear_solvers::linsolv_iface_bos<N_BLOCK_SIZE>::init;
      using opendarts::linear_solvers::linsolv_iface_bos<N_BLOCK_SIZE>::setup;

      int solve(opendarts::linear_solvers::csr_matrix_base * /*matrix*/,
        opendarts::config::mat_float *v, opendarts::config::mat_float *r) override
      {
        return solve(v, r);
      }

      int init(opendarts::linear_solvers::csr_matrix_base *A,
        opendarts::config::index_t max_iters,
        opendarts::config::mat_float tolerance) override;

      int setup(opendarts::linear_solvers::csr_matrix_base *A) override;

      /// Inner preconditioner, set before init(); not owned unless set_inner_owned(true).
      int set_prec(opendarts::linear_solvers::linsolv_iface *prec_input) override
      {
        inner = prec_input;
        return 0;
      }

      void set_inner_owned(bool owned) { inner_owned = owned; }

      /// Chain for the matrices with nonzero blocks outside P, set before init(); owned like the inner one.
      void set_full_prec(opendarts::linear_solvers::linsolv_iface *prec_input) { full = prec_input; }

      int init(opendarts::linear_solvers::csr_matrix<N_BLOCK_SIZE> *A_input, int max_iters, double tolerance) override
      {
        return this->init(static_cast<opendarts::linear_solvers::csr_matrix_base *>(A_input),
            static_cast<opendarts::config::index_t>(max_iters), static_cast<opendarts::config::mat_float>(tolerance));
      }
      int setup(opendarts::linear_solvers::csr_matrix<N_BLOCK_SIZE> *A_input) override
      {
        return this->setup(static_cast<opendarts::linear_solvers::csr_matrix_base *>(A_input));
      }

      int solve(opendarts::config::mat_float *B, opendarts::config::mat_float *X) override
      {
        return active->solve(B, X);
      }

      int solve_transposed(opendarts::config::mat_float *B, opendarts::config::mat_float *X) override
      {
        return active->solve_transposed(B, X);
      }

      bool requires_setup_for_transposed_solve() const override
      {
        return active->requires_setup_for_transposed_solve();
      }

      int get_n_iters() override { return active ? active->get_n_iters() : 0; }
      opendarts::config::mat_float get_residual() override { return active ? active->get_residual() : 0; }
      void set_last_outer_iters(int n_iters) override { if (active) active->set_last_outer_iters(n_iters); }

      /// Whether the last setup() went to the chain on the collapsed copy.
      bool reduced_active() const { return active == inner; }

      /// The collapsed copy the inner chain works on (null before init()).
      const opendarts::linear_solvers::csr_matrix<N_BLOCK_SIZE> *reduced_matrix() const { return reduced; }

      /// Blocks of the matrix outside P, and those among them without a common neighbour (after init()).
      opendarts::config::index_t n_outside() const { return n_out; }
      opendarts::config::index_t n_without_path() const { return n_nopath; }

    private:
      void free_device();
      int build_map(opendarts::linear_solvers::csr_matrix_base *A);

      opendarts::linear_solvers::linsolv_iface *inner = nullptr;   // chain on the collapsed copy
      opendarts::linear_solvers::linsolv_iface *full = nullptr;    // chain on the matrix itself (optional)
      opendarts::linear_solvers::linsolv_iface *active = nullptr;  // the one the last setup() chose
      bool inner_owned = false;
      opendarts::linear_solvers::csr_matrix<N_BLOCK_SIZE> *reduced = nullptr;

      bool on_device = false;
      std::vector<opendarts::config::index_t> p_rows, p_cols;   // structure of P
      opendarts::config::index_t n_rows = 0;
      opendarts::config::index_t n_nnz = 0;      // blocks of the matrix the map was built for
      opendarts::config::index_t n_out = 0, n_nopath = 0;

      // block map: block t of the copy = sum over q in [map_ptr[t], map_ptr[t + 1]) of
      // map_weight[q] * (block map_src[q] of the matrix)
      std::vector<opendarts::config::index_t> map_ptr, map_src;
      std::vector<opendarts::config::mat_float> map_weight;
      opendarts::config::index_t *map_ptr_d = nullptr, *map_src_d = nullptr;
      opendarts::config::mat_float *map_weight_d = nullptr;

      // blocks of the matrix outside P (for the choice between the two chains) and the device flag
      // "one of them is nonzero"
      std::vector<opendarts::config::index_t> outside;
      opendarts::config::index_t *outside_d = nullptr;
      int *outside_nonzero_d = nullptr;
    };

  } // namespace linear_solvers
} // namespace opendarts

//--------------------------------------------------------------------------
#endif /* OPENDARTS_LINEAR_SOLVERS_LINSOLV_PATTERN_REDUCE_HPP */
//--------------------------------------------------------------------------
