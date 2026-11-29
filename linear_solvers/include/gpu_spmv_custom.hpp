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
#ifndef OPENDARTS_LINEAR_SOLVERS_GPU_SPMV_CUSTOM_HPP
#define OPENDARTS_LINEAR_SOLVERS_GPU_SPMV_CUSTOM_HPP
//--------------------------------------------------------------------------

// gpu_spmv_custom -- the block-CSR SpMV kernels behind spmv_kernel_t::custom
// (gpu_spmv_kernel.hpp): y = alpha * A * x + beta * v on the device, fp64 FMA
// accumulation in a fixed order (deterministic), one thread per (block row,
// output component), so a warp streams the blocks of 32 / N consecutive rows.
// Block rows with more than long_row_blocks blocks (a well row perforating
// nx cells) are left to a second kernel that spreads one such row over a
// whole thread block with a fixed shared-memory tree reduction. The linear
// combination is fused into the kernel, so no staging copy of v is needed.
//
// One object per matrix (a member of csr_matrix<N> and of gpu_bsr_spmv) holds
// the structure cache -- the device list of long rows -- which is built from
// the device row pointers on the first product, rebuilt when the structure
// (block size, row count, block count or row-pointer array) changes, and
// freed by reset() / the destructor. A structure re-upload into the same
// device buffers is invisible to that key, so the owning matrix calls
// reset() from every structure upload (copy_struct_to_device(), and
// sync_to_device() of block_csr_matrix). Plain host API without CUDA
// types, so g++ and nvcc translation units can both use it.
//
// DARTS_SPMV_VERBOSE=1 prints the long-row statistics once per structure.

namespace opendarts
{
  namespace linear_solvers
  {
    class gpu_spmv_custom
    {
    public:
      /// Rows with more than this many blocks go through the long-row kernel.
      static constexpr int long_row_blocks = 64;
      /// Largest block size with a kernel instantiation: the block-size
      /// ceiling of the build (OD_LINSOLV_NMAX, the csr_matrix range).
      static int max_block_size();

      /// Return codes of bsrmv().
      enum : int
      {
        ok = 0,
        failed = 1,     // device allocation, copy or kernel launch failed
        unsupported = 2 // block size outside 1..max_block_size(): use cuSPARSE
      };

      gpu_spmv_custom() = default;
      ~gpu_spmv_custom();
      gpu_spmv_custom(const gpu_spmv_custom &) = delete;
      gpu_spmv_custom &operator=(const gpu_spmv_custom &) = delete;
      gpu_spmv_custom(gpu_spmv_custom &&other) noexcept;
      gpu_spmv_custom &operator=(gpu_spmv_custom &&other) noexcept;

      /** y = alpha * A * x + beta * v, all device pointers. @p v may be @p y
          (the cusparseDbsrmv convention) and may be null when beta == 0; @p x
          must not alias @p y. @p bs is the block size, @p mb the number of
          block rows, @p nnzb the number of nonzero blocks. */
      int bsrmv(int bs, int mb, int nnzb, const int *rows_ptr_d, const int *cols_ind_d, const double *vals_d,
        double alpha, const double *x_d, double beta, const double *v_d, double *y_d);

      /// Drops the structure cache (device memory); the next bsrmv() rebuilds
      /// it. Call it whenever the row structure is re-uploaded.
      void reset();

      /// Statistics of the bound structure (0 before the first product).
      int n_long_rows() const { return n_long_; }
      int longest_row() const { return max_len_; }

    private:
      int bind_structure(int bs, int mb, int nnzb, const int *rows_ptr_d);

      int bs_ = 0, mb_ = 0, nnzb_ = 0;
      const int *rows_ptr_d_ = nullptr; // row pointers the long-row list was built from
      int *long_rows_d_ = nullptr;      // device list of the long rows (non-null once bound)
      int n_long_ = 0, max_len_ = 0;
      bool unsupported_reported_ = false;
    };
  } // namespace linear_solvers
} // namespace opendarts

//--------------------------------------------------------------------------
#endif // OPENDARTS_LINEAR_SOLVERS_GPU_SPMV_CUSTOM_HPP
//--------------------------------------------------------------------------
