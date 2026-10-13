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

// Kernels of gpu_spmv_custom (see gpu_spmv_custom.hpp). Only the CUDA
// runtime is needed, no cuSPARSE.

#ifdef WITH_GPU

#include <cstdio>
#include <cstdlib>
#include <utility>
#include <vector>

#include <cuda_runtime.h>

#include "gpu_spmv_custom.hpp"

// Block-size ceiling of the build, passed by the linear_solvers CMake
// (max(OPENDARTS_MAX_DIMS + 1, 13), the range of the per-N solvers).
#ifndef OD_LINSOLV_NMAX
#define OD_LINSOLV_NMAX 13
#endif

namespace opendarts
{
  namespace linear_solvers
  {
    namespace
    {
      constexpr int tpc_threads = 256;  // thread-per-component kernel
      constexpr int long_threads = 256; // one block per long row

      bool verbose()
      {
        static int v = -1;
        if (v < 0)
        {
          const char *e = std::getenv("DARTS_SPMV_VERBOSE");
          v = (e && e[0] && e[0] != '0') ? 1 : 0;
        }
        return v != 0;
      }

      // y[i*N+r] = alpha * sum_j A_ij[r,:] . x_j + beta * v[i*N+r], one thread
      // per (block row i, output component r); consecutive threads hold
      // consecutive components of one row, so a warp covers 32 / N rows. Rows
      // with more than long_row_blocks blocks are skipped here and handled by
      // bsrmv_long_kernel. v may alias y: each thread reads and writes the
      // same entry.
      template <int N>
      __global__ void __launch_bounds__(tpc_threads) bsrmv_tpc_kernel(int mb, const int *__restrict__ rows_ptr,
        const int *__restrict__ cols_ind, const double *__restrict__ vals, double alpha, const double *__restrict__ x,
        double beta, const double *v, double *y)
      {
        const size_t g = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
        const int i = (int)(g / N);
        const int r = (int)(g - (size_t)i * N);
        if (i >= mb)
          return;
        const int jb = __ldg(rows_ptr + i), je = __ldg(rows_ptr + i + 1);
        if (je - jb > gpu_spmv_custom::long_row_blocks)
          return;
        double acc = 0.0;
        for (int j = jb; j < je; j++)
        {
          const double *blk = vals + (size_t)j * N * N + r * N;
          const double *xc = x + (size_t)__ldg(cols_ind + j) * N;
#pragma unroll
          for (int c = 0; c < N; c++)
            acc += __ldg(blk + c) * __ldg(xc + c);
        }
        double out = alpha * acc;
        if (beta != 0.0)
          out += beta * v[(size_t)i * N + r];
        y[(size_t)i * N + r] = out;
      }

      // One thread block per long row: its blocks are strided over the
      // threads, each thread keeps N partial sums, then a fixed shared-memory
      // tree reduction per component (deterministic).
      template <int N>
      __global__ void __launch_bounds__(long_threads) bsrmv_long_kernel(const int *__restrict__ long_rows,
        const int *__restrict__ rows_ptr, const int *__restrict__ cols_ind, const double *__restrict__ vals,
        double alpha, const double *__restrict__ x, double beta, const double *v, double *y)
      {
        __shared__ double sh[long_threads];
        const int i = long_rows[blockIdx.x];
        const int jb = rows_ptr[i], je = rows_ptr[i + 1];
        double acc[N];
#pragma unroll
        for (int r = 0; r < N; r++)
          acc[r] = 0.0;
        for (int j = jb + (int)threadIdx.x; j < je; j += (int)blockDim.x)
        {
          const double *blk = vals + (size_t)j * N * N;
          const double *xc = x + (size_t)cols_ind[j] * N;
#pragma unroll
          for (int r = 0; r < N; r++)
          {
            double s = 0.0;
#pragma unroll
            for (int c = 0; c < N; c++)
              s += blk[r * N + c] * xc[c];
            acc[r] += s;
          }
        }
        for (int r = 0; r < N; r++)
        {
          sh[threadIdx.x] = acc[r];
          __syncthreads();
          for (int s = (int)blockDim.x / 2; s > 0; s >>= 1)
          {
            if ((int)threadIdx.x < s)
              sh[threadIdx.x] += sh[threadIdx.x + s];
            __syncthreads();
          }
          if (threadIdx.x == 0)
          {
            double out = alpha * sh[0];
            if (beta != 0.0)
              out += beta * v[(size_t)i * N + r];
            y[(size_t)i * N + r] = out;
          }
          __syncthreads();
        }
      }

      template <int N>
      int launch(int mb, int n_long, const int *long_rows_d, const int *rows_ptr, const int *cols_ind,
        const double *vals, double alpha, const double *x, double beta, const double *v, double *y)
      {
        const size_t work = (size_t)mb * N;
        const unsigned grid = (unsigned)((work + tpc_threads - 1) / tpc_threads);
        bsrmv_tpc_kernel<N><<<grid, tpc_threads>>>(mb, rows_ptr, cols_ind, vals, alpha, x, beta, v, y);
        if (n_long > 0)
          bsrmv_long_kernel<N><<<(unsigned)n_long, long_threads>>>(long_rows_d, rows_ptr, cols_ind, vals, alpha, x,
            beta, v, y);
        const cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess)
        {
          printf("gpu_spmv_custom: kernel launch failed: %s\n", cudaGetErrorString(err));
          return gpu_spmv_custom::failed;
        }
        return gpu_spmv_custom::ok;
      }

      // Instantiates the kernels for the block sizes N..OD_LINSOLV_NMAX and
      // launches the one for bs.
      template <int N>
      int launch_block_size(int bs, int mb, int n_long, const int *long_rows_d, const int *rows_ptr,
        const int *cols_ind, const double *vals, double alpha, const double *x, double beta, const double *v, double *y)
      {
        if (bs == N)
          return launch<N>(mb, n_long, long_rows_d, rows_ptr, cols_ind, vals, alpha, x, beta, v, y);
        if constexpr (N < OD_LINSOLV_NMAX)
          return launch_block_size<N + 1>(bs, mb, n_long, long_rows_d, rows_ptr, cols_ind, vals, alpha, x, beta, v, y);
        else
          return gpu_spmv_custom::unsupported;
      }
    } // namespace

    int gpu_spmv_custom::max_block_size() { return OD_LINSOLV_NMAX; }

    gpu_spmv_custom::~gpu_spmv_custom() { reset(); }

    gpu_spmv_custom::gpu_spmv_custom(gpu_spmv_custom &&other) noexcept
      : bs_(other.bs_), mb_(other.mb_), nnzb_(other.nnzb_), rows_ptr_d_(other.rows_ptr_d_),
        long_rows_d_(other.long_rows_d_), n_long_(other.n_long_), max_len_(other.max_len_),
        unsupported_reported_(other.unsupported_reported_)
    {
      other.long_rows_d_ = nullptr;
      other.rows_ptr_d_ = nullptr;
      other.bs_ = other.mb_ = other.nnzb_ = other.n_long_ = other.max_len_ = 0;
    }

    gpu_spmv_custom &gpu_spmv_custom::operator=(gpu_spmv_custom &&other) noexcept
    {
      if (this != &other)
      {
        reset();
        std::swap(bs_, other.bs_);
        std::swap(mb_, other.mb_);
        std::swap(nnzb_, other.nnzb_);
        std::swap(rows_ptr_d_, other.rows_ptr_d_);
        std::swap(long_rows_d_, other.long_rows_d_);
        std::swap(n_long_, other.n_long_);
        std::swap(max_len_, other.max_len_);
        unsupported_reported_ = other.unsupported_reported_;
      }
      return *this;
    }

    void gpu_spmv_custom::reset()
    {
      if (long_rows_d_)
      {
        cudaFree(long_rows_d_);
        long_rows_d_ = nullptr;
      }
      rows_ptr_d_ = nullptr;
      bs_ = mb_ = nnzb_ = n_long_ = max_len_ = 0;
    }

    // (Re)builds the long-row list when the structure changed: one synchronous
    // D2H copy of the row pointers per structure.
    int gpu_spmv_custom::bind_structure(int bs, int mb, int nnzb, const int *rows_ptr_d)
    {
      if (long_rows_d_ && bs_ == bs && mb_ == mb && nnzb_ == nnzb && rows_ptr_d_ == rows_ptr_d)
        return ok;
      reset();
      std::vector<int> rp((size_t)mb + 1);
      if (cudaMemcpy(rp.data(), rows_ptr_d, sizeof(int) * ((size_t)mb + 1), cudaMemcpyDeviceToHost) != cudaSuccess)
      {
        printf("gpu_spmv_custom: row pointer copy to the host failed\n");
        return failed;
      }
      std::vector<int> lr;
      int max_len = 0;
      for (int i = 0; i < mb; i++)
      {
        const int len = rp[(size_t)i + 1] - rp[(size_t)i];
        if (len > max_len)
          max_len = len;
        if (len > long_row_blocks)
          lr.push_back(i);
      }
      // always allocated: a non-null list marks the structure as bound
      if (cudaMalloc((void **)&long_rows_d_, sizeof(int) * (lr.empty() ? 1 : lr.size())) != cudaSuccess)
      {
        long_rows_d_ = nullptr;
        printf("gpu_spmv_custom: long-row list allocation failed\n");
        return failed;
      }
      if (!lr.empty() &&
          cudaMemcpy(long_rows_d_, lr.data(), sizeof(int) * lr.size(), cudaMemcpyHostToDevice) != cudaSuccess)
      {
        printf("gpu_spmv_custom: long-row list copy to the device failed\n");
        reset();
        return failed;
      }
      bs_ = bs;
      mb_ = mb;
      nnzb_ = nnzb;
      rows_ptr_d_ = rows_ptr_d;
      n_long_ = (int)lr.size();
      max_len_ = max_len;
      if (verbose())
        printf("gpu_spmv_custom: block size %d, %d block rows, %d blocks: %d long rows (> %d blocks), longest row "
               "%d blocks\n",
          bs, mb, nnzb, n_long_, long_row_blocks, max_len_);
      return ok;
    }

    int gpu_spmv_custom::bsrmv(int bs, int mb, int nnzb, const int *rows_ptr_d, const int *cols_ind_d,
      const double *vals_d, double alpha, const double *x_d, double beta, const double *v_d, double *y_d)
    {
      if (bs < 1 || bs > max_block_size())
      {
        if (!unsupported_reported_)
        {
          unsupported_reported_ = true;
          printf("gpu_spmv_custom: no kernel for block size %d (1..%d); using cuSPARSE\n", bs, max_block_size());
        }
        return unsupported;
      }
      if (mb <= 0)
        return ok; // no block rows: nothing to launch (cusparseDbsrmv accepts an empty matrix too)
      if (bind_structure(bs, mb, nnzb, rows_ptr_d) != ok)
        return failed;
      if (beta != 0.0 && v_d == nullptr)
        v_d = y_d;
      return launch_block_size<1>(bs, mb, n_long_, long_rows_d_, rows_ptr_d, cols_ind_d, vals_d, alpha, x_d, beta, v_d,
        y_d);
    }
  } // namespace linear_solvers
} // namespace opendarts

#endif // WITH_GPU
