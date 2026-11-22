//*************************************************************************
//    Copyright (c) 2022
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
#ifndef OPENDARTS_LINEAR_SOLVERS_LINSOLV_CUSPARSE_ILU_HPP
#define OPENDARTS_LINEAR_SOLVERS_LINSOLV_CUSPARSE_ILU_HPP
//--------------------------------------------------------------------------

#ifdef WITH_GPU

#include <limits>

#include <cusparse.h>
#include <cublas_v2.h>

#include "data_types.hpp"
#include "csr_matrix.hpp"
#include "linear_solver_base.hpp"
#include "linsolv_iface_bos.hpp"

namespace opendarts
{
  namespace linear_solvers
  {
    /** @brief cuSPARSE block-ILU(0) preconditioner on the GPU.

        Wraps the cuSPARSE legacy block-CSR ILU(0) factorisation
        (cusparseDbsrilu02) and the two triangular solves
        (cusparseDbsrsv2_solve). Intended as the preconditioner for the GPU
        BiCGStab solver, but it also implements linear_solver_base so it can
        serve as a stage preconditioner inside the GPU CPR wrapper.

        Ported from the proprietary darts-linear-solvers linsolv_cusparse_ilu.

        Row decoupling (set_decouple_rows): block rows with more than
        `max_blocks` blocks -- well bodies with many perforations -- and the
        matching block columns keep only their diagonal block in the structure
        the ILU(0) factorises, so that such a row is no longer a serial level
        of the triangular solves (the preconditioner is block Jacobi on those
        rows). The filtered structure is its own device copy; every setup
        gathers the matrix values through a block map. Not available in
        matrix-free mode (factorize_in_place), which factorises into the
        matrix's own storage.
    */
    template <uint8_t N_BLOCK_SIZE>
    class linsolv_cusparse_ilu : public opendarts::linear_solvers::linsolv_iface_bos<N_BLOCK_SIZE>,
                                 public opendarts::linear_solvers::linear_solver_base
    {
    public:
      /** @param factorize_in_place - if set, factorise directly into the
              matrix values (matrix-free); otherwise factorise into a copy.
          @param single_precision - if set, run the ILU in single precision. */
      linsolv_cusparse_ilu(int factorize_in_place = 0, int single_precision = 0);

      ~linsolv_cusparse_ilu();

      // Keep the csr_matrix_base init()/setup() overloads visible: declaring
      // the csr_matrix<N>* overloads below otherwise hides them by name.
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

      // csr_matrix_base override -- bypasses the linsolv_iface_bos<N>
      // static_cast which is UB when A is a block_csr_matrix.
      // The linsolv_iface_bos<N> init/setup csr_matrix<N>* overrides below
      // remain for callers that still pass the typed pointer; they forward
      // here so all paths share the polymorphic implementation.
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

      /** Decouple block rows with more than `max_blocks` blocks (0 = off) in the
       *  factorised structure; see the class description. Call before init(). */
      void set_decouple_rows(int max_blocks)
      {
        decouple_max_blocks_ = max_blocks > 0 ? max_blocks : 0;
      }

      int get_decouple_rows() const
      {
        return decouple_max_blocks_;
      }

      // Structure the ILU(0) factorises: the matrix's own, or the filtered copy
      // when rows are decoupled (then get_decouple_map_d() gives, for every
      // block of the filtered structure, its block index in the matrix).
      int get_nnzb() const
      {
        return nnzb;
      }

      int get_n_decoupled_rows() const
      {
        return n_decoupled_rows_;
      }

      const int *get_rows_ptr_d() const
      {
        return d_bsrRowPtr;
      }

      const int *get_cols_ind_d() const
      {
        return d_bsrColInd;
      }

      const int *get_decouple_map_d() const
      {
        return decouple_map_d_;
      }

      /** Apply the transpose of the ILU(0) preconditioner: X = (LU)^{-T} B =
       *  L^{-T} U^{-T} B, on the SAME factors as the forward solve (transposed
       *  bsrsv2 pair, U^T first then L^T). Device pointers, double precision
       *  only (the adjoint stack runs in double); single_precision mode
       *  returns -1. The transposed triangular-solve analyses are created
       *  lazily on the first call (sparsity-fixed, reused across setups). */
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

    private:
      // Release all device buffers + cuSPARSE descriptor/info handles. Shared
      // by the destructor and by init() (free-before-realloc), so a solver
      // reused across repeated init() -- as the adjoint backward driver does,
      // once per gradient evaluation -- does not leak the previous allocation.
      void free_device_resources() noexcept;

      // Build the filtered block structure of the decoupled rows (host side,
      // from the matrix's device structure), upload it and rebind
      // d_bsrRowPtr / d_bsrColInd / nnzb to it. Returns 0 on success.
      int build_decoupled_structure();
      void free_decoupled_structure() noexcept;

      // Diagonal block positions in the factorised structure: the matrix's
      // own when the structure is unfiltered, the filtered copy otherwise.
      const int *diag_ind_d() const;

      // True once init() has allocated device state; gates the re-init guard.
      bool initialized_ = false;

      // Row decoupling (set_decouple_rows): threshold, count of decoupled
      // rows and the filtered structure on the device -- row pointers,
      // column indices, diagonal positions and the block map
      // (filtered block k = matrix block decouple_map_d_[k]).
      int decouple_max_blocks_ = 0;
      int n_decoupled_rows_ = 0;
      bool decouple_reported_ = false; // the structure line is printed by the first init() only
      int *decouple_rows_ptr_d_ = nullptr;
      int *decouple_cols_ind_d_ = nullptr;
      int *decouple_diag_ind_d_ = nullptr;
      int *decouple_map_d_ = nullptr;

      // Factorise into the matrix values themselves rather than a copy.
      int factorize_in_place;

      // Run the ILU factorisation and solves in single precision.
      int single_precision;

      // Polymorphic matrix pointer -- accepts both the legacy csr_matrix<N>
      // and the unified block_csr_matrix Jacobian. All access goes through
      // csr_matrix_base accessors (get_values_d, get_rows_ptr_d, ...).
      opendarts::linear_solvers::csr_matrix_base *A_matrix = nullptr;

      double *values_d_ilu;

      // Numeric pivot boosting (DARTS_ILU0_BOOST=0 disables, or set a relative
      // magnitude). An ILU(0) pivot of exactly zero makes the triangular
      // factors unusable and would abort the whole linear solve, which the
      // engine reports as a failed step: the timestep is cut, re-assembled at a
      // new state, and the adaptive OBL interpolator then asks PHREEQC for fresh
      // supporting points. The singular pivot is the cell-local mineral row,
      // which is exactly the row Schur elimination removes -- so runs without
      // it are the ones affected.
      //
      // cusparseXbsrilu02_numericBoost replaces any pivot below `tol` with
      // `boost_val`, keeping the factorisation finite and the solve alive. The
      // scale is taken from the matrix itself (max |a_ij|, one cublasIdamax per
      // setup) because the API takes absolute, not relative, thresholds. The
      // boost is deliberately large: for a preconditioner an
      // over-sized pivot merely under-corrects that unknown, while an
      // under-sized one amplifies it. Boosting the degenerate mineral row
      // therefore means "do not try to correct the mineral unknown where the
      // mineral is gone".
      //
      // The tolerance must be extremely conservative: the unpivoted LU pivots
      // of healthy diagonal blocks span tens of orders of magnitude without
      // being zero, so a threshold relative to max|a_ij| would catch legitimate
      // pivots and wreck the preconditioner. Only a genuine zero -- what
      // cusparse actually reports -- may be touched, so the tolerance is
      // ABSOLUTE (an exact zero or a denormal). A relative tolerance only looks
      // scale-invariant: its anchor is the largest entry of the WHOLE matrix,
      // not the local pivot scale.
      int numeric_boost_enabled = 1;
      double numeric_boost_abs_tol = std::numeric_limits<double>::min();
      double numeric_boost_rel_val = 1e-7;    // boost_val = this * max|a_ij|
      bool numeric_boost_reported_ = false;
      // Members, not locals: cusparseXbsrilu02_numericBoost takes HOST
      // POINTERS and they must stay alive until the factorisation runs.
      double numeric_boost_tol_ = 0.0;
      double numeric_boost_val_ = 0.0;
      cublasHandle_t cublas_handle_ = nullptr;

      // Jacobi-iterated triangular solves (DARTS_ILU0_JACOBI=k, 0 = exact):
      // apply the exact ILU0 factors approximately with k relaxation sweeps
      // per triangular solve. Trades a small, k-controlled preconditioner
      // perturbation for launch-bound applies instead of the
      // wavefront-latency-bound level-scheduled bsrsv2 (363 levels on an
      // SPE10-class grid). Double-precision copy-mode only.
      int jacobi_sweeps = 0;   // L-solve sweeps
      int jacobi_sweeps_u = 0; // U-solve sweeps (kL:kU env syntax)
      double *jac_y0 = nullptr, *jac_y1 = nullptr, *jac_z0 = nullptr;
      double *inv_udiag_d = nullptr; // [mb * N^2] inverted U diagonal blocks

      // Single-precision ILU storage.
      float *values_d_ilu_sfp, *ilu_rhs, *ilu_sol, *d_z_sfp;

      // cuSPARSE state. Owned by this solver so the lifetime is independent
      // of the matrix (csr_matrix<N> historically created its own per-matrix
      // handle; block_csr_matrix routes through gpu_bsr_spmv for SpMV but
      // does not expose a shareable handle for ILU/triangular solves).
      cusparseHandle_t handle = nullptr;
      bool owns_handle_ = false;
      cusparseMatDescr_t descr_M = 0;
      cusparseMatDescr_t descr_L = 0;
      cusparseMatDescr_t descr_U = 0;
      // CUDA 12+ deprecates the legacy block-CSR ILU/triangular-solve info
      // handles and solve-policy enum. They remain functional and have no
      // drop-in generic-API replacement, so the deprecation diagnostic is
      // silenced for these member declarations.
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
      bsrilu02Info_t info_M = 0;
      bsrsv2Info_t info_L = 0;
      bsrsv2Info_t info_U = 0;
      // Transposed triangular-solve state (adjoint path); created lazily on
      // the first solve_transposed() -- forward-only runs never pay for it.
      bsrsv2Info_t info_Lt = 0;
      bsrsv2Info_t info_Ut = 0;
      void *pBuffer_t = 0;      // work buffer for both transposed solves
      void *pBufferLt = 0, *pBufferUt = 0;
      bool transposed_analysis_done_ = false;
      int mb;
      int nnzb;
      int *d_bsrRowPtr;
      int *d_bsrColInd;

      int pBufferSize_M;
      int pBufferSize_L;
      int pBufferSize_U;
      int pBufferSize;
      void *pBuffer = 0;
      void *pBufferM, *pBufferL, *pBufferU = 0;
      double *d_x, *d_y, *d_z;
      int structural_zero;
      int numerical_zero;
      const double alpha = 1.;
      const float alpha_sfp = 1.;
      const cusparseSolvePolicy_t policy_M = CUSPARSE_SOLVE_POLICY_USE_LEVEL;
      const cusparseSolvePolicy_t policy_L = CUSPARSE_SOLVE_POLICY_USE_LEVEL;
      const cusparseSolvePolicy_t policy_U = CUSPARSE_SOLVE_POLICY_USE_LEVEL;
#pragma GCC diagnostic pop
      const cusparseOperation_t trans_L = CUSPARSE_OPERATION_NON_TRANSPOSE;
      const cusparseOperation_t trans_U = CUSPARSE_OPERATION_NON_TRANSPOSE;
      const cusparseDirection_t dir = CUSPARSE_DIRECTION_ROW;
    };
  } // namespace linear_solvers
} // namespace opendarts

#endif // WITH_GPU

//--------------------------------------------------------------------------
#endif // OPENDARTS_LINEAR_SOLVERS_LINSOLV_CUSPARSE_ILU_HPP
//--------------------------------------------------------------------------
