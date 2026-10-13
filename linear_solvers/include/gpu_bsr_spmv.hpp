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
#ifndef OPENDARTS_LINEAR_SOLVERS_GPU_BSR_SPMV_HPP
#define OPENDARTS_LINEAR_SOLVERS_GPU_BSR_SPMV_HPP
//--------------------------------------------------------------------------

// gpu_bsr_spmv -- block-CSR sparse matrix-vector products over a
// block_csr_matrix (see SOLVER_REFACTORING_PLAN.md section 12.10, phase A3).
//
// It is the device-SpMV adapter the GPU solver wrappers use; it replaces the
// per-matrix device layer that was bolted onto the legacy csr_matrix<N>. The
// block_csr_matrix already owns the device storage (dual_array); this adapter
// adds only the cuSPARSE handle and descriptor and the BSR SpMV calls, plus
// the in-tree kernel the matrix selects with spmv_kernel_t::custom.

#ifdef WITH_GPU

#include <cusparse.h>

#include "block_csr_matrix.hpp"
#include "data_types.hpp"
#include "gpu_spmv_custom.hpp"

namespace opendarts
{
  namespace linear_solvers
  {
    /** @brief cuSPARSE block-CSR SpMV adapter over a block_csr_matrix.

        Owns a cuSPARSE handle and matrix descriptor. The matrix's device
        mirror must be current -- call sync() (or block_csr_matrix::
        sync_to_device()) after each re-assembly. Move-only. */
    class gpu_bsr_spmv
    {
    public:
      using index_t = opendarts::config::index_t;

      /** Binds to @p matrix and creates the cuSPARSE handle / descriptor.
          The matrix must outlive the adapter. */
      explicit gpu_bsr_spmv(block_csr_matrix &matrix);

      ~gpu_bsr_spmv();

      gpu_bsr_spmv(gpu_bsr_spmv &&) noexcept;
      gpu_bsr_spmv &operator=(gpu_bsr_spmv &&) noexcept;
      gpu_bsr_spmv(const gpu_bsr_spmv &) = delete;
      gpu_bsr_spmv &operator=(const gpu_bsr_spmv &) = delete;

      /** Mirrors the bound matrix (structure + values) to the device. */
      void sync() const { matrix_->sync_to_device(); }

      /** r_d += A * v_d (all device pointers). Returns 0 on success. */
      int matrix_vector_product_d(const double *v_d, double *r_d) const;

      /** r_d = A * v_d (result overwritten). Returns 0 on success. */
      int matrix_vector_product_d0(const double *v_d, double *r_d) const;

      /** r_d = alpha * A * u_d + beta * v_d (one fused kernel with the custom
          SpMV kernel, a copy of v_d plus bsrmv with cuSPARSE). Returns 0 on success. */
      int calc_lin_comb_d(double alpha, double beta, const double *u_d,
        const double *v_d, double *r_d) const;

      /** r_d = A^T * v_d (transposed SpMV; result overwritten). Runs the
       *  generic cuSPARSE SpMV (CUSPARSE_OPERATION_TRANSPOSE) over the
       *  scalar-CSR device view; call build_scalar_csr_device() after each
       *  matrix value change (the view is NOT refreshed implicitly).
       *  Needed by the adjoint (CPRA) transpose-solve stack. */
      int matrix_vector_product_t_d0(const double *v_d, double *r_d);

      /** r_d = alpha * A^T * u_d + beta * v_d (transposed lin. comb). Same
       *  scalar-view freshness contract as matrix_vector_product_t_d0. */
      int calc_lin_comb_t_d(double alpha, double beta, const double *u_d,
        const double *v_d, double *r_d);

      [[nodiscard]] cusparseHandle_t handle() const noexcept { return handle_; }

      /** Drops the structure cache of the custom kernel; the next product
          rebuilds it from the device row pointers. block_csr_matrix calls it
          when it re-uploads its structure. */
      void invalidate_custom() noexcept { custom_.reset(); }

      /** Build a scalar-CSR (point CSR) device view of the bound block
       *  matrix, via cusparseDbsr2csr. Called by GPU solvers that consume
       *  scalar CSR on the device -- AMGX bs1 mode, cuSOLVER QR -- in place
       *  of the legacy csr_matrix<N>::convert_to_ELL pathway.
       *
       *  Structure is built once on the first call; subsequent calls
       *  rebuild *values only* into the existing buffers (cusparseDbsr2csr
       *  rewrites the full output, but the row_ptr/col_ind portions remain
       *  unchanged for fixed-sparsity matrices). Returns 0 on success. */
      int build_scalar_csr_device();

      [[nodiscard]] index_t scalar_csr_nnz() const noexcept { return scalar_csr_nnz_; }
      [[nodiscard]] index_t scalar_csr_n_rows() const noexcept { return scalar_csr_n_rows_; }
      [[nodiscard]] const index_t *scalar_csr_row_ptr_device() const noexcept { return scalar_csr_row_ptr_d_; }
      [[nodiscard]] const index_t *scalar_csr_col_ind_device() const noexcept { return scalar_csr_col_ind_d_; }
      [[nodiscard]] const double *scalar_csr_values_device() const noexcept { return scalar_csr_val_d_; }

    private:
      int bsrmv(double alpha, const double *x_d, double beta, double *y_d) const;
      int spmv_t(double alpha, const double *x_d, double beta, double *y_d);
      void free_scalar_csr_device() noexcept;

      block_csr_matrix *matrix_;
      cusparseHandle_t handle_ = nullptr;
      cusparseMatDescr_t descr_ = nullptr;
      // kernel of spmv_kernel_t::custom with its structure cache (long-row
      // list); mutable because the SpMV entry points are const
      mutable gpu_spmv_custom custom_;

      // Lazily allocated scalar-CSR device buffers + their cuSPARSE descriptor.
      // Built by build_scalar_csr_device() and freed in the destructor.
      cusparseMatDescr_t scalar_csr_descr_ = nullptr;
      index_t *scalar_csr_row_ptr_d_ = nullptr;
      index_t *scalar_csr_col_ind_d_ = nullptr;
      double *scalar_csr_val_d_ = nullptr;
      index_t scalar_csr_n_rows_ = 0;
      index_t scalar_csr_nnz_ = 0;
      int scalar_csr_block_size_ = 0;

      // Generic-API state for the transposed SpMV over the scalar view:
      // SpMat descriptor bound to the scalar-CSR buffers plus the algorithm
      // work buffer. Created on the first spmv_t, freed with the view.
      cusparseSpMatDescr_t scalar_spmat_ = nullptr;
      void *spmv_t_buffer_ = nullptr;
      std::size_t spmv_t_buffer_size_ = 0;
    };
  } // namespace linear_solvers
} // namespace opendarts

#endif // WITH_GPU

//--------------------------------------------------------------------------
#endif // OPENDARTS_LINEAR_SOLVERS_GPU_BSR_SPMV_HPP
//--------------------------------------------------------------------------
