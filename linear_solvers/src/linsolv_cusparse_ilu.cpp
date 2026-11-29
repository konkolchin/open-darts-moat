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

#ifdef WITH_GPU

#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>

#include <cuda_runtime.h>

#include "linsolv_cusparse_ilu.hpp"
#include "csr_matrix.hpp"
#include "gpu_tools.hpp"

// CUDA 12+ deprecates the legacy block-CSR cuSPARSE routines (bsrilu02,
// bsrsv2, ...). They remain functional and have no drop-in generic-API
// replacement, so the deprecation diagnostic is silenced for this wrapper;
// migrating to the generic cuSPARSE API is tracked separately.
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"

namespace opendarts
{
  namespace linear_solvers
  {
    namespace ilu_decouple
    {
      // dst[k] = src[map[k]] blockwise (bs2 values per block), converting to
      // the ILU storage precision: the value refresh of a filtered structure.
      template <typename fp_dst>
      __global__ void gather_blocks_kernel(const long long n_values, const int bs2, const int *map,
        const double *src, fp_dst *dst)
      {
        const long long t = blockIdx.x * (long long)blockDim.x + threadIdx.x;
        if (t >= n_values)
          return;
        const long long k = t / bs2, e = t - k * bs2;
        dst[t] = static_cast<fp_dst>(src[(long long)map[k] * bs2 + e]);
      }
    } // namespace ilu_decouple

    namespace ilu_jacobi
    {
      // Gauss-Jordan inversion of the U diagonal blocks of the combined
      // bsrilu02 LU factors (descr_U is NON_UNIT: the diagonal block position
      // holds U_ii). One thread per block row.
      template <uint8_t N>
      __global__ void invert_u_diag_kernel(const int mb, const int *diag_ind, const double *lu, double *inv_udiag)
      {
        const int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= mb)
          return;
        double a[N * N], inv[N * N];
        const double *db = lu + (size_t)diag_ind[i] * N * N;
        for (int k = 0; k < N * N; k++)
        {
          a[k] = db[k];
          inv[k] = 0;
        }
        for (int k = 0; k < N; k++)
          inv[k * N + k] = 1;
        for (int col = 0; col < N; col++)
        {
          int piv = col;
          double pv = fabs(a[col * N + col]);
          for (int r = col + 1; r < N; r++)
            if (fabs(a[r * N + col]) > pv)
            {
              pv = fabs(a[r * N + col]);
              piv = r;
            }
          if (piv != col)
            for (int c = 0; c < N; c++)
            {
              double t = a[col * N + c];
              a[col * N + c] = a[piv * N + c];
              a[piv * N + c] = t;
              t = inv[col * N + c];
              inv[col * N + c] = inv[piv * N + c];
              inv[piv * N + c] = t;
            }
          const double d = 1.0 / a[col * N + col];
          for (int c = 0; c < N; c++)
          {
            a[col * N + c] *= d;
            inv[col * N + c] *= d;
          }
          for (int r = 0; r < N; r++)
          {
            if (r == col)
              continue;
            const double f = a[r * N + col];
            if (f != 0)
              for (int c = 0; c < N; c++)
              {
                a[r * N + c] -= f * a[col * N + c];
                inv[r * N + c] -= f * inv[col * N + c];
              }
          }
        }
        double *out = inv_udiag + (size_t)i * N * N;
        for (int k = 0; k < N * N; k++)
          out[k] = inv[k];
      }

      // One Jacobi sweep of the block-unit-lower solve L y = r:
      //   y_new_i = r_i - sum_{pos < diag(i)} LU_pos * y_old[col(pos)]
      template <uint8_t N>
      __global__ void l_sweep_kernel(const int mb, const int *rows_ptr, const int *cols_ind, const int *diag_ind,
        const double *lu, const double *r, const double *y_old, double *y_new)
      {
        const int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= mb)
          return;
        double acc[N];
        for (int c = 0; c < N; c++)
          acc[c] = r[(size_t)i * N + c];
        const int dj = diag_ind[i];
        for (int pos = rows_ptr[i]; pos < dj; pos++)
        {
          const int col = cols_ind[pos];
          const double *blk = lu + (size_t)pos * N * N;
          for (int c = 0; c < N; c++)
          {
            double sum = 0;
            for (int v = 0; v < N; v++)
              sum += blk[c * N + v] * y_old[(size_t)col * N + v];
            acc[c] -= sum;
          }
        }
        for (int c = 0; c < N; c++)
          y_new[(size_t)i * N + c] = acc[c];
      }

      // One Jacobi sweep of the block-upper solve U z = y:
      //   z_new_i = invU_ii * (y_i - sum_{pos > diag(i)} LU_pos * z_old[col(pos)])
      template <uint8_t N>
      __global__ void u_sweep_kernel(const int mb, const int *rows_ptr, const int *cols_ind, const int *diag_ind,
        const double *lu, const double *inv_udiag, const double *y, const double *z_old, double *z_new)
      {
        const int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= mb)
          return;
        double acc[N];
        for (int c = 0; c < N; c++)
          acc[c] = y[(size_t)i * N + c];
        const int row_end = rows_ptr[i + 1];
        for (int pos = diag_ind[i] + 1; pos < row_end; pos++)
        {
          const int col = cols_ind[pos];
          const double *blk = lu + (size_t)pos * N * N;
          for (int c = 0; c < N; c++)
          {
            double sum = 0;
            for (int v = 0; v < N; v++)
              sum += blk[c * N + v] * z_old[(size_t)col * N + v];
            acc[c] -= sum;
          }
        }
        const double *Di = inv_udiag + (size_t)i * N * N;
        for (int c = 0; c < N; c++)
        {
          double sum = 0;
          for (int v = 0; v < N; v++)
            sum += Di[c * N + v] * acc[v];
          z_new[(size_t)i * N + c] = sum;
        }
      }
    } // namespace ilu_jacobi

    template <uint8_t N_BLOCK_SIZE>
    linsolv_cusparse_ilu<N_BLOCK_SIZE>::linsolv_cusparse_ilu(int factorize_in_place_input, int single_precision_input)
      : factorize_in_place(factorize_in_place_input), single_precision(single_precision_input)
    {
      // Register as the linear_solver_base behind the block interface.
      opendarts::linear_solvers::linsolv_iface_bos<N_BLOCK_SIZE>::solver = this;
      values_d_ilu = nullptr;
      values_d_ilu_sfp = ilu_rhs = ilu_sol = d_z_sfp = nullptr;
      d_x = d_y = d_z = nullptr;
      d_bsrRowPtr = d_bsrColInd = nullptr;
      mb = nnzb = 0;
      pBufferSize_M = pBufferSize_L = pBufferSize_U = pBufferSize = 0;
      structural_zero = numerical_zero = 0;
      // Jacobi-iterated triangular solves (see header). Double copy-mode only:
      // the sweeps read the factored copy values_d_ilu.
      // "k" (both solves) or "kL:kU" (asymmetric; "1:2" is the first-order
      // Neumann/ISAI truncation M_L = I - E, M_U = (I - F) D^-1 -- higher
      // orders diverge transiently on ill-scaled high-contrast factors).
      const char *jac_env = std::getenv("DARTS_ILU0_JACOBI");
      jacobi_sweeps = 0;
      jacobi_sweeps_u = 0;
      if (jac_env)
      {
        jacobi_sweeps = atoi(jac_env);
        const char *colon = strchr(jac_env, ':');
        jacobi_sweeps_u = colon ? atoi(colon + 1) : jacobi_sweeps;
      }
      if (jacobi_sweeps < 0)
        jacobi_sweeps = 0;
      if (jacobi_sweeps_u < 0)
        jacobi_sweeps_u = 0;
      if (single_precision || factorize_in_place)
        jacobi_sweeps = jacobi_sweeps_u = 0;
      if (jacobi_sweeps > 0)
        printf("ILU(0): Jacobi-iterated triangular solves enabled (%d L / %d U sweeps per solve)\n",
          jacobi_sweeps, jacobi_sweeps_u);
    }

    template <uint8_t N_BLOCK_SIZE>
    void linsolv_cusparse_ilu<N_BLOCK_SIZE>::free_decoupled_structure() noexcept
    {
      if (decouple_rows_ptr_d_)
        cudaFree(decouple_rows_ptr_d_);
      if (decouple_cols_ind_d_)
        cudaFree(decouple_cols_ind_d_);
      if (decouple_diag_ind_d_)
        cudaFree(decouple_diag_ind_d_);
      if (decouple_map_d_)
        cudaFree(decouple_map_d_);
      decouple_rows_ptr_d_ = decouple_cols_ind_d_ = decouple_diag_ind_d_ = decouple_map_d_ = nullptr;
      n_decoupled_rows_ = 0;
    }

    template <uint8_t N_BLOCK_SIZE>
    const int *linsolv_cusparse_ilu<N_BLOCK_SIZE>::diag_ind_d() const
    {
      return decouple_map_d_ ? decouple_diag_ind_d_ : A_matrix->get_diag_ind_d();
    }

    template <uint8_t N_BLOCK_SIZE>
    int linsolv_cusparse_ilu<N_BLOCK_SIZE>::build_decoupled_structure()
    {
      if (factorize_in_place)
      {
        printf("Error! cusparse ILU(0): row decoupling (set_decouple_rows) is not available in "
               "matrix-free mode (factorize_in_place)\n");
        return -1;
      }
      free_decoupled_structure();
      // Host copy of the matrix structure from the device: the same source for
      // the legacy csr_matrix and the unified block_csr_matrix.
      std::vector<int> rows_ptr(mb + 1), cols_ind(nnzb);
      if (cudaMemcpy(rows_ptr.data(), d_bsrRowPtr, sizeof(int) * (mb + 1), cudaMemcpyDeviceToHost) != cudaSuccess
          || cudaMemcpy(cols_ind.data(), d_bsrColInd, sizeof(int) * nnzb, cudaMemcpyDeviceToHost) != cudaSuccess)
      {
        printf("Error! Can't copy the matrix structure to the host (linsolv_cusparse_ilu)\n");
        return -1;
      }
      std::vector<char> long_row(mb, 0);
      n_decoupled_rows_ = 0;
      for (int i = 0; i < mb; i++)
        if (rows_ptr[i + 1] - rows_ptr[i] > decouple_max_blocks_)
        {
          long_row[i] = 1;
          n_decoupled_rows_++;
        }
      // A block (i, j) survives when it is diagonal or neither its row nor its
      // column is decoupled; the order within a row is kept.
      std::vector<int> rows_ptr_f(mb + 1, 0), cols_ind_f, map, diag_ind_f(mb, -1);
      cols_ind_f.reserve(nnzb);
      map.reserve(nnzb);
      for (int i = 0; i < mb; i++)
      {
        for (int k = rows_ptr[i]; k < rows_ptr[i + 1]; k++)
        {
          const int j = cols_ind[k];
          if (j == i || (!long_row[i] && !long_row[j]))
          {
            if (j == i)
              diag_ind_f[i] = (int)cols_ind_f.size();
            cols_ind_f.push_back(j);
            map.push_back(k);
          }
        }
        rows_ptr_f[i + 1] = (int)cols_ind_f.size();
      }
      const int nnzb_f = (int)cols_ind_f.size();
      if (!decouple_reported_)
      {
        printf("cusparse ILU(0): %d block rows with more than %d blocks decoupled (nnzb %d -> %d)\n",
          n_decoupled_rows_, decouple_max_blocks_, nnzb, nnzb_f);
        decouple_reported_ = true;
      }
      // No row exceeds the threshold: the ILU(0) keeps the matrix's own structure.
      if (n_decoupled_rows_ == 0)
        return 0;
      if (cudaMalloc((void **)&decouple_rows_ptr_d_, sizeof(int) * (mb + 1)) != cudaSuccess
          || cudaMalloc((void **)&decouple_cols_ind_d_, sizeof(int) * nnzb_f) != cudaSuccess
          || cudaMalloc((void **)&decouple_diag_ind_d_, sizeof(int) * mb) != cudaSuccess
          || cudaMalloc((void **)&decouple_map_d_, sizeof(int) * nnzb_f) != cudaSuccess
          || cudaMemcpy(decouple_rows_ptr_d_, rows_ptr_f.data(), sizeof(int) * (mb + 1), cudaMemcpyHostToDevice) != cudaSuccess
          || cudaMemcpy(decouple_cols_ind_d_, cols_ind_f.data(), sizeof(int) * nnzb_f, cudaMemcpyHostToDevice) != cudaSuccess
          || cudaMemcpy(decouple_diag_ind_d_, diag_ind_f.data(), sizeof(int) * mb, cudaMemcpyHostToDevice) != cudaSuccess
          || cudaMemcpy(decouple_map_d_, map.data(), sizeof(int) * nnzb_f, cudaMemcpyHostToDevice) != cudaSuccess)
      {
        printf("Error! Can't allocate or upload the decoupled structure (linsolv_cusparse_ilu)\n");
        free_decoupled_structure();
        return -1;
      }
      d_bsrRowPtr = decouple_rows_ptr_d_;
      d_bsrColInd = decouple_cols_ind_d_;
      nnzb = nnzb_f;
      return 0;
    }

    template <uint8_t N_BLOCK_SIZE>
    void linsolv_cusparse_ilu<N_BLOCK_SIZE>::free_device_resources() noexcept
    {
      // The filtered structure is allocated before the rest of init() and is
      // released even when that init() did not complete.
      free_decoupled_structure();
      if (!initialized_)
        return;
      if (single_precision)
      {
        cudaFree(ilu_rhs);
        cudaFree(ilu_sol);
        cudaFree(d_z_sfp);
        cudaFree(values_d_ilu_sfp);
        ilu_rhs = ilu_sol = d_z_sfp = values_d_ilu_sfp = nullptr;
      }
      else
      {
        cudaFree(d_z);
        d_z = nullptr;
        if (!factorize_in_place)
          cudaFree(values_d_ilu);
        values_d_ilu = nullptr;
        if (jac_y0)
          cudaFree(jac_y0);
        if (jac_y1)
          cudaFree(jac_y1);
        if (jac_z0)
          cudaFree(jac_z0);
        if (inv_udiag_d)
          cudaFree(inv_udiag_d);
        jac_y0 = jac_y1 = jac_z0 = nullptr;
        inv_udiag_d = nullptr;
      }

      cudaFree(pBuffer);
      pBuffer = nullptr;
      if (pBuffer_t)
        cudaFree(pBuffer_t);
      pBuffer_t = nullptr;
      cusparseDestroyMatDescr(descr_M);
      cusparseDestroyMatDescr(descr_L);
      cusparseDestroyMatDescr(descr_U);
      descr_M = descr_L = descr_U = 0;
      cusparseDestroyBsrilu02Info(info_M);
      cusparseDestroyBsrsv2Info(info_L);
      cusparseDestroyBsrsv2Info(info_U);
      info_M = 0;
      info_L = info_U = 0;
      if (info_Lt)
        cusparseDestroyBsrsv2Info(info_Lt);
      if (info_Ut)
        cusparseDestroyBsrsv2Info(info_Ut);
      info_Lt = info_Ut = 0;
      transposed_analysis_done_ = false;
      if (owns_handle_ && handle)
        cusparseDestroy(handle);
      handle = nullptr;
      owns_handle_ = false;
      initialized_ = false;
    }

    template <uint8_t N_BLOCK_SIZE>
    linsolv_cusparse_ilu<N_BLOCK_SIZE>::~linsolv_cusparse_ilu()
    {
      free_device_resources();
      if (cublas_handle_)
      {
        cublasDestroy(cublas_handle_);
        cublas_handle_ = nullptr;
      }
    }

    template <uint8_t N_BLOCK_SIZE>
    int linsolv_cusparse_ilu<N_BLOCK_SIZE>::init(opendarts::linear_solvers::csr_matrix_base *A_input,
      opendarts::config::index_t /*max_iters*/,
      opendarts::config::mat_float /*tolerance*/)
    {
      cudaError_t cudaStat;

      // Re-init guard: the adjoint backward driver re-inits its solver chain
      // once per gradient evaluation, so a reused cusparse_ilu object must not
      // leak the previous device state. Free the old resources and do a FULL
      // fresh init (destroy-then-recreate, the same pattern as linsolv_amgx).
      // NB: a "skip if the structure is unchanged" shortcut is NOT safe here --
      // the cached device row/col pointers and the bsrsv2 analyses go stale
      // across the forward run and re-fetching them is exactly what the fresh
      // init does. These buffers are solver-internal (nothing external holds a
      // reference), so freeing them dangles nothing.
      if (initialized_)
        free_device_resources();

      A_matrix = A_input;
      mb = A_matrix->n_rows;
      nnzb = A_matrix->n_non_zeros;
      d_bsrRowPtr = A_matrix->get_rows_ptr_d();
      d_bsrColInd = A_matrix->get_cols_ind_d();

      // Row decoupling rebinds the structure (and nnzb) before anything is
      // sized on it. It runs before the cuSPARSE handle is created, so that a
      // failed decoupling leaves nothing allocated.
      if (decouple_max_blocks_ > 0 && build_decoupled_structure())
        return -1;

      // Try to share the cuSPARSE handle the matrix already owns (legacy
      // csr_matrix<N> creates one per matrix); if the matrix is a
      // block_csr_matrix (or any csr_matrix_base subclass without a
      // matrix-owned handle), create our own. The owned handle is destroyed
      // in the destructor.
      cusparseHandle_t matrix_handle = nullptr;
      if (auto *A_typed = dynamic_cast<opendarts::linear_solvers::csr_matrix<N_BLOCK_SIZE> *>(A_input))
        matrix_handle = A_typed->cus_handle;
      if (matrix_handle != nullptr)
      {
        handle = matrix_handle;
        owns_handle_ = false;
      }
      else
      {
        if (cusparseCreate(&handle) != CUSPARSE_STATUS_SUCCESS)
        {
          printf("Error! cusparseCreate failed (linsolv_cusparse_ilu)\n");
          return -1;
        }
        owns_handle_ = true;
      }

      if (single_precision)
      {
        // Single-precision ILU storage on device.
        cudaStat = cudaMalloc((void **)&values_d_ilu_sfp, sizeof(float) * nnzb * N_BLOCK_SIZE * N_BLOCK_SIZE);
        if (cudaStat != cudaSuccess)
        {
          printf("Error! Can't allocate device memory (linsolv_cusparse_ilu)\n");
          return -1;
        }
        cudaStat = cudaMalloc((void **)&ilu_rhs, sizeof(float) * A_matrix->n_rows * N_BLOCK_SIZE);
        if (cudaStat != cudaSuccess)
        {
          printf("Error! Can't allocate device memory (linsolv_cusparse_ilu)\n");
          return -1;
        }
        cudaStat = cudaMalloc((void **)&ilu_sol, sizeof(float) * A_matrix->n_rows * N_BLOCK_SIZE);
        if (cudaStat != cudaSuccess)
        {
          printf("Error! Can't allocate device memory (linsolv_cusparse_ilu)\n");
          return -1;
        }
        cudaStat = cudaMalloc((void **)&d_z_sfp, sizeof(float) * A_matrix->n_rows * N_BLOCK_SIZE);
        if (cudaStat != cudaSuccess)
        {
          printf("Error! Can't allocate device memory (linsolv_cusparse_ilu)\n");
          return -1;
        }
      }
      else
      {
        if (factorize_in_place)
        {
          // Matrix-free mode: factorise into the matrix values themselves.
          values_d_ilu = A_matrix->get_values_d();
          printf("ILU(0): matrix-free mode\n");
        }
        else
        {
          // Double-precision ILU storage on device.
          cudaStat = cudaMalloc((void **)&values_d_ilu, sizeof(double) * nnzb * N_BLOCK_SIZE * N_BLOCK_SIZE);
          if (cudaStat != cudaSuccess)
          {
            printf("Error! Can't allocate device memory (linsolv_cusparse_ilu)\n");
            return -1;
          }
        }
        cudaStat = cudaMalloc((void **)&d_z, sizeof(double) * A_matrix->n_rows * N_BLOCK_SIZE);
        if (jacobi_sweeps > 0)
        {
          const size_t vec_bytes = sizeof(double) * (size_t)A_matrix->n_rows * N_BLOCK_SIZE;
          cudaMalloc((void **)&jac_y0, vec_bytes);
          cudaMalloc((void **)&jac_y1, vec_bytes);
          cudaMalloc((void **)&jac_z0, vec_bytes);
          cudaMalloc((void **)&inv_udiag_d, sizeof(double) * (size_t)A_matrix->n_rows * N_BLOCK_SIZE * N_BLOCK_SIZE);
        }
        if (cudaStat != cudaSuccess)
        {
          printf("Error! Can't allocate device memory (linsolv_cusparse_ilu)\n");
          return -1;
        }
      }

      // step 1: matrix descriptors for M (= L*U), the unit-lower L and the
      // non-unit-upper U, all base-0.
      cusparseCreateMatDescr(&descr_M);
      cusparseSetMatIndexBase(descr_M, CUSPARSE_INDEX_BASE_ZERO);
      cusparseSetMatType(descr_M, CUSPARSE_MATRIX_TYPE_GENERAL);

      cusparseCreateMatDescr(&descr_L);
      cusparseSetMatIndexBase(descr_L, CUSPARSE_INDEX_BASE_ZERO);
      cusparseSetMatType(descr_L, CUSPARSE_MATRIX_TYPE_GENERAL);
      cusparseSetMatFillMode(descr_L, CUSPARSE_FILL_MODE_LOWER);
      cusparseSetMatDiagType(descr_L, CUSPARSE_DIAG_TYPE_UNIT);

      cusparseCreateMatDescr(&descr_U);
      cusparseSetMatIndexBase(descr_U, CUSPARSE_INDEX_BASE_ZERO);
      cusparseSetMatType(descr_U, CUSPARSE_MATRIX_TYPE_GENERAL);
      cusparseSetMatFillMode(descr_U, CUSPARSE_FILL_MODE_UPPER);
      cusparseSetMatDiagType(descr_U, CUSPARSE_DIAG_TYPE_NON_UNIT);

      // step 2: one info structure for bsrilu02 and two for bsrsv2.
      cusparseCreateBsrilu02Info(&info_M);
      cusparseCreateBsrsv2Info(&info_L);
      cusparseCreateBsrsv2Info(&info_U);

      // Pivot-boost configuration (see linsolv_cusparse_ilu.hpp). cublas is
      // used only for the one-call max|a_ij| that sets the absolute threshold.
      if (const char *boost_env = std::getenv("DARTS_ILU0_BOOST"))
      {
        const double v = atof(boost_env);
        numeric_boost_enabled = (v != 0.0);
        if (v > 0.0)
          numeric_boost_rel_val = v;
      }
      if (numeric_boost_enabled && !cublas_handle_)
        cublasCreate(&cublas_handle_);

      // step 3: query and allocate the work buffer.
      if (single_precision)
      {
        cusparseSbsrilu02_bufferSize(handle, dir, mb, nnzb, descr_M, values_d_ilu_sfp,
          d_bsrRowPtr, d_bsrColInd, N_BLOCK_SIZE, info_M, &pBufferSize_M);
        cusparseSbsrsv2_bufferSize(handle, dir, trans_L, mb, nnzb, descr_L, values_d_ilu_sfp,
          d_bsrRowPtr, d_bsrColInd, N_BLOCK_SIZE, info_L, &pBufferSize_L);
        cusparseSbsrsv2_bufferSize(handle, dir, trans_U, mb, nnzb, descr_U, values_d_ilu_sfp,
          d_bsrRowPtr, d_bsrColInd, N_BLOCK_SIZE, info_U, &pBufferSize_U);
      }
      else
      {
        cusparseDbsrilu02_bufferSize(handle, dir, mb, nnzb, descr_M, values_d_ilu,
          d_bsrRowPtr, d_bsrColInd, N_BLOCK_SIZE, info_M, &pBufferSize_M);
        cusparseDbsrsv2_bufferSize(handle, dir, trans_L, mb, nnzb, descr_L, values_d_ilu,
          d_bsrRowPtr, d_bsrColInd, N_BLOCK_SIZE, info_L, &pBufferSize_L);
        cusparseDbsrsv2_bufferSize(handle, dir, trans_U, mb, nnzb, descr_U, values_d_ilu,
          d_bsrRowPtr, d_bsrColInd, N_BLOCK_SIZE, info_U, &pBufferSize_U);
      }

      pBufferSize = pBufferSize_M + pBufferSize_L + pBufferSize_U;

      cudaStat = cudaMalloc((void **)&pBuffer, pBufferSize);
      if (cudaStat != cudaSuccess)
      {
        printf("Error! Can't allocate device memory (linsolv_cusparse_ilu)\n");
        return -1;
      }

      pBufferM = pBuffer;
      pBufferL = (char *)pBufferM + pBufferSize_M;
      pBufferU = (char *)pBufferL + pBufferSize_L;

      // step 4: analyse the factorisation and both triangular solves.
      if (single_precision)
      {
        cusparseSbsrilu02_analysis(handle, dir, mb, nnzb, descr_M, values_d_ilu_sfp,
          d_bsrRowPtr, d_bsrColInd, N_BLOCK_SIZE, info_M, policy_M, pBufferM);
        cusparseSbsrsv2_analysis(handle, dir, trans_L, mb, nnzb, descr_L, values_d_ilu_sfp,
          d_bsrRowPtr, d_bsrColInd, N_BLOCK_SIZE, info_L, policy_L, pBufferL);
        cusparseSbsrsv2_analysis(handle, dir, trans_U, mb, nnzb, descr_U, values_d_ilu_sfp,
          d_bsrRowPtr, d_bsrColInd, N_BLOCK_SIZE, info_U, policy_U, pBufferU);
      }
      else
      {
        cusparseDbsrilu02_analysis(handle, dir, mb, nnzb, descr_M, values_d_ilu,
          d_bsrRowPtr, d_bsrColInd, N_BLOCK_SIZE, info_M, policy_M, pBufferM);
        cusparseDbsrsv2_analysis(handle, dir, trans_L, mb, nnzb, descr_L, values_d_ilu,
          d_bsrRowPtr, d_bsrColInd, N_BLOCK_SIZE, info_L, policy_L, pBufferL);
        cusparseDbsrsv2_analysis(handle, dir, trans_U, mb, nnzb, descr_U, values_d_ilu,
          d_bsrRowPtr, d_bsrColInd, N_BLOCK_SIZE, info_U, policy_U, pBufferU);
      }
      initialized_ = true;
      return 0;
    }

    template <uint8_t N_BLOCK_SIZE>
    int linsolv_cusparse_ilu<N_BLOCK_SIZE>::setup(opendarts::linear_solvers::csr_matrix_base *matrix)
    {
      cudaError_t cudaStat;

      this->timer_setup->node["ILU(0)"].start();

      // May still be uninitialised when invoked through the block interface.
      if (!A_matrix)
        init(matrix, 0, 1.0);

      if (decouple_map_d_)
      {
        // Filtered structure: gather the surviving blocks through the map
        // (converting to float in single-precision mode).
        constexpr int bs2 = N_BLOCK_SIZE * N_BLOCK_SIZE;
        const long long n_values = (long long)nnzb * bs2;
        const unsigned grid = (unsigned)((n_values + 255) / 256);
        if (single_precision)
          ilu_decouple::gather_blocks_kernel<float><<<grid, 256>>>(n_values, bs2, decouple_map_d_,
            A_matrix->get_values_d(), values_d_ilu_sfp);
        else
          ilu_decouple::gather_blocks_kernel<double><<<grid, 256>>>(n_values, bs2, decouple_map_d_,
            A_matrix->get_values_d(), values_d_ilu);
        cudaStat = cudaGetLastError();
        if (cudaStat != cudaSuccess)
        {
          printf("Error! Can't gather the matrix values (linsolv_cusparse_ilu)\n");
          return -1;
        }
      }
      else if (single_precision)
      {
        opendarts::linear_solvers::copy_device_data(values_d_ilu_sfp, A_matrix->get_values_d(),
          nnzb * N_BLOCK_SIZE * N_BLOCK_SIZE);
      }
      else
      {
        if (!factorize_in_place)
        {
          // Not matrix-free: copy the matrix values into the ILU storage first.
          cudaStat = cudaMemcpy(values_d_ilu, A_matrix->get_values_d(),
            sizeof(double) * nnzb * N_BLOCK_SIZE * N_BLOCK_SIZE, cudaMemcpyDeviceToDevice);
          if (cudaStat != cudaSuccess)
          {
            printf("Error! Can't copy memory within device\n");
            return -1;
          }
        }
      }

      // step 5: M = L * U. Boost degenerate pivots first so that a singular
      // diagonal block (the exhausted-mineral row) yields a usable, merely
      // under-correcting factorisation instead of aborting the linear solve
      // and triggering a timestep cut -- see the header for the rationale.
      if (numeric_boost_enabled && !single_precision && cublas_handle_)
      {
        int imax = 0;
        const int n_values = nnzb * N_BLOCK_SIZE * N_BLOCK_SIZE;
        double scale = 0.0;
        if (cublasIdamax(cublas_handle_, n_values, values_d_ilu, 1, &imax)
                == CUBLAS_STATUS_SUCCESS && imax > 0)
          cudaMemcpy(&scale, values_d_ilu + (imax - 1), sizeof(double),
                     cudaMemcpyDeviceToHost);
        scale = std::fabs(scale);
        if (scale > 0.0)
        {
          // ABSOLUTE tolerance: only an exact zero may be boosted. Scaling it
          // by max|a_ij| would catch ordinary pivots whenever the matrix has a
          // wide dynamic range -- see the header.
          numeric_boost_tol_ = numeric_boost_abs_tol;
          numeric_boost_val_ = numeric_boost_rel_val * scale;
          cusparseDbsrilu02_numericBoost(handle, info_M, 1, &numeric_boost_tol_,
                                         &numeric_boost_val_);
          if (!numeric_boost_reported_)
          {
            numeric_boost_reported_ = true;
            printf("cusparse ILU(0): pivot boosting on (|a|max %.3e, tol %.3e, "
                   "boost %.3e); set DARTS_ILU0_BOOST=0 to disable\n",
                   scale, numeric_boost_tol_, numeric_boost_val_);
          }
        }
      }
      if (single_precision)
        cusparseSbsrilu02(handle, dir, mb, nnzb, descr_M, values_d_ilu_sfp,
          d_bsrRowPtr, d_bsrColInd, N_BLOCK_SIZE, info_M, policy_M, pBufferM);
      else
        cusparseDbsrilu02(handle, dir, mb, nnzb, descr_M, values_d_ilu,
          d_bsrRowPtr, d_bsrColInd, N_BLOCK_SIZE, info_M, policy_M, pBufferM);

      // Query the zero-pivot report: a structural/numerical zero pivot means
      // the triangular factors contain garbage (previously never checked --
      // a singular diagonal block produced a silent NaN preconditioner).
      // Report failure so the caller (CPR-GPU / BiCGStab -> engine) can cut
      // the timestep.
      {
        int pivot_row = -1;
        cusparseStatus_t piv_stat =
            cusparseXbsrilu02_zeroPivot(handle, info_M, &pivot_row);
        if (piv_stat == CUSPARSE_STATUS_ZERO_PIVOT)
        {
          numerical_zero = pivot_row;
          printf("cusparse ILU(0): zero pivot at block row %d -- "
                 "factorisation unusable (pivot boosting %s)\n", pivot_row,
                 numeric_boost_enabled ? "on" : "off");
          this->timer_setup->node["ILU(0)"].stop();
          return -1;
        }
      }

      if (jacobi_sweeps > 0 && !single_precision)
      {
        // Refresh the inverted U diagonal blocks for the Jacobi-iterated apply.
        const int grid = (mb + 255) / 256;
        ilu_jacobi::invert_u_diag_kernel<N_BLOCK_SIZE><<<grid, 256>>>(
          mb, diag_ind_d(), values_d_ilu, inv_udiag_d);
      }

      this->timer_setup->node["ILU(0)"].stop();
      return 0;
    }

    template <uint8_t N_BLOCK_SIZE>
    int linsolv_cusparse_ilu<N_BLOCK_SIZE>::solve(opendarts::config::mat_float *cur_rhs,
      opendarts::config::mat_float *sol)
    {
      this->timer_solve->node["ILU(0)"].start();

      if (single_precision)
      {
        this->timer_solve->node["ILU(0)"].node["double <-> float"].start();
        opendarts::linear_solvers::copy_device_data(ilu_rhs, cur_rhs, mb * N_BLOCK_SIZE);
        this->timer_solve->node["ILU(0)"].node["double <-> float"].stop();

        // step 6: solve L*z = x.
        cusparseSbsrsv2_solve(handle, dir, trans_L, mb, nnzb, &alpha_sfp, descr_L, values_d_ilu_sfp,
          d_bsrRowPtr, d_bsrColInd, N_BLOCK_SIZE, info_L, ilu_rhs, d_z_sfp, policy_L, pBufferL);

        // step 7: solve U*y = z.
        cusparseSbsrsv2_solve(handle, dir, trans_U, mb, nnzb, &alpha_sfp, descr_U, values_d_ilu_sfp,
          d_bsrRowPtr, d_bsrColInd, N_BLOCK_SIZE, info_U, d_z_sfp, ilu_sol, policy_U, pBufferU);

        this->timer_solve->node["ILU(0)"].node["double <-> float"].start();
        opendarts::linear_solvers::copy_device_data(sol, ilu_sol, mb * N_BLOCK_SIZE);
        this->timer_solve->node["ILU(0)"].node["double <-> float"].stop();
      }
      else
      {
        if (jacobi_sweeps > 0 && jacobi_sweeps_u > 0)
        {
          // Jacobi-iterated triangular solves on the exact ILU0 factors:
          // 2*k data-parallel sweeps replace the two wavefront-latency-bound
          // level-scheduled solves. Each sweep's error contracts through the
          // strictly-triangular (nilpotent) iteration matrix; k is the
          // accuracy/cost knob (DARTS_ILU0_JACOBI).
          const int *diag_ind = diag_ind_d();
          const int grid = (mb + 255) / 256;
          const size_t vec_bytes = sizeof(double) * (size_t)mb * N_BLOCK_SIZE;

          // L y = r, y^0 = r (exact when L is block-unit diagonal-only)
          double *y_old = jac_y0, *y_new = jac_y1;
          cudaMemcpyAsync(y_old, cur_rhs, vec_bytes, cudaMemcpyDeviceToDevice);
          for (int sweep = 0; sweep < jacobi_sweeps; sweep++)
          {
            ilu_jacobi::l_sweep_kernel<N_BLOCK_SIZE><<<grid, 256>>>(
              mb, d_bsrRowPtr, d_bsrColInd, diag_ind, values_d_ilu, cur_rhs, y_old, y_new);
            double *t = y_old;
            y_old = y_new;
            y_new = t;
          }
          // U z = y, z^0 = 0 (the first sweep is then the block-diagonal
          // solve invU_ii * y_i). Strict ping-pong between two scratch
          // buffers keeps every sweep deterministic -- the apply must be a
          // fixed linear operator under (non-flexible) GMRES.
          double *z_old = jac_z0, *z_new = y_new; // y_new is free after the L loop
          cudaMemsetAsync(z_old, 0, vec_bytes);
          for (int sweep = 0; sweep < jacobi_sweeps_u; sweep++)
          {
            ilu_jacobi::u_sweep_kernel<N_BLOCK_SIZE><<<grid, 256>>>(
              mb, d_bsrRowPtr, d_bsrColInd, diag_ind, values_d_ilu, inv_udiag_d, y_old, z_old, z_new);
            double *t = z_old;
            z_old = z_new;
            z_new = t;
          }
          // result of the last sweep is in z_old after the final swap
          cudaMemcpyAsync(sol, z_old, vec_bytes, cudaMemcpyDeviceToDevice);
        }
        else
        {
          // step 6: solve L*z = x.
          cusparseDbsrsv2_solve(handle, dir, trans_L, mb, nnzb, &alpha, descr_L, values_d_ilu,
            d_bsrRowPtr, d_bsrColInd, N_BLOCK_SIZE, info_L, cur_rhs, d_z, policy_L, pBufferL);

          // step 7: solve U*y = z.
          cusparseDbsrsv2_solve(handle, dir, trans_U, mb, nnzb, &alpha, descr_U, values_d_ilu,
            d_bsrRowPtr, d_bsrColInd, N_BLOCK_SIZE, info_U, d_z, sol, policy_U, pBufferU);
        }
      }

      this->timer_solve->node["ILU(0)"].stop();
      return 0;
    }

    template <uint8_t N_BLOCK_SIZE>
    int linsolv_cusparse_ilu<N_BLOCK_SIZE>::solve_transposed(opendarts::config::mat_float *cur_rhs,
      opendarts::config::mat_float *sol)
    {
      // (L U)^T = U^T L^T: apply U^{-T} first, then L^{-T}, with transposed
      // bsrsv2 solves on the SAME factor values as the forward apply. The
      // analysis is sparsity-only, so it is created once and reused across
      // setups (the solves read the current values_d_ilu).
      if (single_precision)
      {
        printf("linsolv_cusparse_ilu::solve_transposed: single-precision mode "
               "is not supported on the adjoint path\n");
        return -1;
      }

      this->timer_solve->node["ILU(0)"].start();

      if (!transposed_analysis_done_)
      {
        cusparseCreateBsrsv2Info(&info_Lt);
        cusparseCreateBsrsv2Info(&info_Ut);

        int buf_Lt = 0, buf_Ut = 0;
        cusparseDbsrsv2_bufferSize(handle, dir, CUSPARSE_OPERATION_TRANSPOSE, mb, nnzb,
          descr_L, values_d_ilu, d_bsrRowPtr, d_bsrColInd, N_BLOCK_SIZE, info_Lt, &buf_Lt);
        cusparseDbsrsv2_bufferSize(handle, dir, CUSPARSE_OPERATION_TRANSPOSE, mb, nnzb,
          descr_U, values_d_ilu, d_bsrRowPtr, d_bsrColInd, N_BLOCK_SIZE, info_Ut, &buf_Ut);

        if (cudaMalloc(&pBuffer_t, static_cast<std::size_t>(buf_Lt) + buf_Ut) != cudaSuccess)
        {
          printf("Error! Can't allocate device memory (linsolv_cusparse_ilu, transposed)\n");
          this->timer_solve->node["ILU(0)"].stop();
          return -1;
        }
        pBufferLt = pBuffer_t;
        pBufferUt = (char *)pBufferLt + buf_Lt;

        cusparseDbsrsv2_analysis(handle, dir, CUSPARSE_OPERATION_TRANSPOSE, mb, nnzb,
          descr_L, values_d_ilu, d_bsrRowPtr, d_bsrColInd, N_BLOCK_SIZE, info_Lt, policy_L, pBufferLt);
        cusparseDbsrsv2_analysis(handle, dir, CUSPARSE_OPERATION_TRANSPOSE, mb, nnzb,
          descr_U, values_d_ilu, d_bsrRowPtr, d_bsrColInd, N_BLOCK_SIZE, info_Ut, policy_U, pBufferUt);

        transposed_analysis_done_ = true;
      }

      // step 1: solve U^T * z = rhs.
      cusparseDbsrsv2_solve(handle, dir, CUSPARSE_OPERATION_TRANSPOSE, mb, nnzb, &alpha,
        descr_U, values_d_ilu, d_bsrRowPtr, d_bsrColInd, N_BLOCK_SIZE, info_Ut,
        cur_rhs, d_z, policy_U, pBufferUt);

      // step 2: solve L^T * x = z.
      cusparseDbsrsv2_solve(handle, dir, CUSPARSE_OPERATION_TRANSPOSE, mb, nnzb, &alpha,
        descr_L, values_d_ilu, d_bsrRowPtr, d_bsrColInd, N_BLOCK_SIZE, info_Lt,
        d_z, sol, policy_L, pBufferLt);

      this->timer_solve->node["ILU(0)"].stop();
      return 0;
    }

    // Explicit template instantiations — generated by CMake's
    // od_emit_template_instantiations(); see solvers/src/CMakeLists.txt.
    // Edit the block-size range there, not here.
#include "linsolv_cusparse_ilu_instantiations.inc"
  } // namespace linear_solvers
} // namespace opendarts

#pragma GCC diagnostic pop

#endif // WITH_GPU
