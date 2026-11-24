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

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#ifdef WITH_GPU
#include <cuda_runtime.h>
#endif

#include "linsolv_block_row_perm.hpp"

namespace opendarts
{
  namespace linear_solvers
  {
    namespace
    {
      using opendarts::config::index_t;
      using opendarts::config::mat_float;

      // block_src entry: source block index with this flag set when the row the
      // block belongs to gets the equation permutation
      constexpr index_t BRP_PERM_FLAG = index_t(1) << 30;

#if defined(WITH_GPU) && defined(__CUDACC__)
      constexpr int BRP_BLOCK = 256;

      // One thread per scalar of the permuted copy: dst block e, local (r, c)
      // <- src block block_src[e], local (perm[r] or r, c). Consecutive threads
      // read and write consecutive addresses inside a block.
      template <uint8_t N>
      __global__ void brp_values_kernel(size_t n_elems, const index_t *block_src, const uint8_t *perm,
        const mat_float *src, mat_float *dst)
      {
        const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= n_elems)
          return;
        constexpr int NN = N * N;
        const size_t e = i / NN;
        const int rc = (int)(i - e * NN);
        const int r = rc / N;
        const int c = rc - r * N;
        const index_t packed = block_src[e];
        const size_t s = (size_t)(packed & ~BRP_PERM_FLAG);
        const int sr = (packed & BRP_PERM_FLAG) ? (int)perm[r] : r;
        dst[i] = src[s * NN + (size_t)sr * N + c];
      }

      // inner RHS: dst[k, r] = src[l2g[k], perm[r] or r] (l2g null = identity)
      template <uint8_t N>
      __global__ void brp_rhs_kernel(index_t n_rows, const index_t *l2g, const uint8_t *mask, const uint8_t *perm,
        const mat_float *src, mat_float *dst)
      {
        const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= (size_t)n_rows * N)
          return;
        const index_t k = (index_t)(i / N);
        const int r = (int)(i - (size_t)k * N);
        const index_t g = l2g ? l2g[k] : k;
        const int sr = mask[g] ? (int)perm[r] : r;
        dst[i] = src[(size_t)g * N + sr];
      }

      // dst[k, :] = src[l2g[k], :]
      template <uint8_t N>
      __global__ void brp_gather_kernel(index_t n_rows, const index_t *l2g, const mat_float *src, mat_float *dst)
      {
        const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= (size_t)n_rows * N)
          return;
        const index_t k = (index_t)(i / N);
        const int r = (int)(i - (size_t)k * N);
        dst[i] = src[(size_t)l2g[k] * N + r];
      }

      // dst[l2g[k], :] = src[k, :]
      template <uint8_t N>
      __global__ void brp_scatter_kernel(index_t n_rows, const index_t *l2g, const mat_float *src, mat_float *dst)
      {
        const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= (size_t)n_rows * N)
          return;
        const index_t k = (index_t)(i / N);
        const int r = (int)(i - (size_t)k * N);
        dst[(size_t)l2g[k] * N + r] = src[i];
      }

      inline unsigned brp_grid(size_t n_elems)
      {
        return (unsigned)((n_elems + BRP_BLOCK - 1) / BRP_BLOCK);
      }
#endif
    } // namespace

    template <uint8_t N_BLOCK_SIZE>
    linsolv_block_row_perm<N_BLOCK_SIZE>::linsolv_block_row_perm(bool on_device_,
      const std::vector<int> &perm_, index_t n_perm_rows_, const std::vector<int> &skip_rows_)
      : on_device(on_device_), n_perm_rows_requested(n_perm_rows_), skip_rows(skip_rows_)
    {
      constexpr int N = N_BLOCK_SIZE;
      if ((int)perm_.size() != N)
        throw std::invalid_argument("linsolv_block_row_perm: perm must have exactly N = " +
            std::to_string(N) + " entries, got " + std::to_string(perm_.size()));
      std::vector<bool> seen(N, false);
      for (int p : perm_)
      {
        if (p < 0 || p >= N || seen[p])
          throw std::invalid_argument("linsolv_block_row_perm: perm is not a permutation of 0..N-1");
        seen[p] = true;
      }
      perm.assign(perm_.begin(), perm_.end());
#ifndef WITH_GPU
      if (on_device)
        throw std::invalid_argument("linsolv_block_row_perm: on_device requested in a build without GPU support");
#endif
    }

    template <uint8_t N_BLOCK_SIZE>
    linsolv_block_row_perm<N_BLOCK_SIZE>::~linsolv_block_row_perm()
    {
      // ORDER MATTERS: the inner chain borrows `permuted` (linsolv_cusparse_ilu
      // keeps its cuSPARSE handle, CPR/GMRES its device arrays), so it goes first.
      if (inner_owned)
        delete inner;
      inner = nullptr;
      free_device();
    }

    template <uint8_t N_BLOCK_SIZE>
    void linsolv_block_row_perm<N_BLOCK_SIZE>::set_cell_order(const std::vector<int> &l2g_)
    {
      // The inner chain keeps device structure built from the permuted copy
      // across re-inits (the pressure matrix of linsolv_cpr_gpu), so the cell
      // order is fixed once the copy exists.
      if (permuted)
        throw std::logic_error("linsolv_block_row_perm: set_cell_order() must precede the first init()");
      const index_t n = (index_t)l2g_.size();
      std::vector<bool> seen((size_t)n, false);
      for (int g : l2g_)
      {
        if (g < 0 || g >= n || seen[(size_t)g])
          throw std::invalid_argument("linsolv_block_row_perm: cell_order is not a permutation of 0.." +
              std::to_string(n - 1));
        seen[(size_t)g] = true;
      }
      l2g.assign(l2g_.begin(), l2g_.end());
    }

    template <uint8_t N_BLOCK_SIZE>
    void linsolv_block_row_perm<N_BLOCK_SIZE>::free_device()
    {
#ifdef WITH_GPU
      if (perm_d) { cudaFree(perm_d); perm_d = nullptr; }
      if (permute_mask_d) { cudaFree(permute_mask_d); permute_mask_d = nullptr; }
      if (l2g_d) { cudaFree(l2g_d); l2g_d = nullptr; }
      if (block_src_d) { cudaFree(block_src_d); block_src_d = nullptr; }
      if (b_perm_d) { cudaFree(b_perm_d); b_perm_d = nullptr; }
      if (x_perm_d) { cudaFree(x_perm_d); x_perm_d = nullptr; }
      // csr_matrix<N> has no destructor: its device arrays, work vectors and
      // cuSPARSE handle are only released by an explicit free_device().
      if (permuted && on_device)
        permuted->free_device();
#endif
      delete permuted;
      permuted = nullptr;
    }

    template <uint8_t N_BLOCK_SIZE>
    int linsolv_block_row_perm<N_BLOCK_SIZE>::init(opendarts::linear_solvers::csr_matrix_base *A,
      index_t max_iters, mat_float tolerance)
    {
      constexpr uint8_t N = N_BLOCK_SIZE;
      if (!inner)
      {
        printf("linsolv_block_row_perm: no inner solver attached (set_prec) before init\n");
        return 1;
      }
      A_saved = A;
      const index_t *rows_ptr = A->get_rows_ptr();
      // Re-init (model.reset(), the adjoint driver) hands the engine's own
      // Jacobian, whose sparsity the mesh fixes, so equal sizes keep the existing
      // permuted matrix and block map -- the inner chain holds pointers into it,
      // and csr_matrix device storage is expensive to cycle. Same policy as the
      // pressure matrix of linsolv_cpr_gpu.
      if (permuted && n_rows == A->n_rows && n_nnz == rows_ptr[A->n_rows])
      {
        permuted->set_spmv_kernel(A->spmv_kernel());
        inner->init_timer_nodes(this->timer_setup, this->timer_solve);
        return inner->init(permuted, max_iters, tolerance);
      }
      free_device();

      n_rows = A->n_rows;
      n_nnz = rows_ptr[n_rows];
      const bool reorder_cells = !l2g.empty();
      if (reorder_cells && (index_t)l2g.size() != n_rows)
      {
        printf("linsolv_block_row_perm: cell_order has %d entries, the matrix %d block rows\n",
            (int)l2g.size(), (int)n_rows);
        return 1;
      }
      if (n_nnz >= BRP_PERM_FLAG)
      {
        printf("linsolv_block_row_perm: %d nonzero blocks exceed the block map range\n", (int)n_nnz);
        return 1;
      }
      // which block rows get the equation permutation (ORIGINAL numbering): the
      // leading n_perm_rows_requested (0 = all) minus the explicitly skipped
      // ones; none for the identity order of a cell_order-only wrapper
      const index_t n_leading = std::is_sorted(perm.begin(), perm.end()) ? 0
          : (n_perm_rows_requested <= 0 || n_perm_rows_requested > n_rows) ? n_rows : n_perm_rows_requested;
      permute_mask.assign((size_t)n_rows, 0);
      std::fill(permute_mask.begin(), permute_mask.begin() + n_leading, 1);
      for (int row : skip_rows)
        if (row >= 0 && row < n_rows)
          permute_mask[row] = 0;
      n_perm_rows = (index_t)std::count(permute_mask.begin(), permute_mask.end(), (uint8_t)1);

      // permuted structure: row k of the copy is original row l2g[k] with its
      // columns renumbered through g2l and sorted ascending; the diagonal block
      // keeps its identity through the original diag_ind
      const index_t *cols_ind = A->get_cols_ind();
      const index_t *diag_ind = A->get_diag_ind();
      permuted = new opendarts::linear_solvers::csr_matrix<N>;
      permuted->init(n_rows, n_rows, n_nnz);
      permuted->set_spmv_kernel(A->spmv_kernel()); // the inner chain's SpMVs run on the copy
      permuted->diag_ind.resize(n_rows);
      block_src.resize((size_t)n_nnz);
      if (reorder_cells)
      {
        g2l.resize((size_t)n_rows);
        for (index_t k = 0; k < n_rows; ++k)
          g2l[(size_t)l2g[(size_t)k]] = k;
        std::vector<std::pair<index_t, index_t>> row;   // (permuted column, original block)
        permuted->rows_ptr[0] = 0;
        for (index_t k = 0; k < n_rows; ++k)
        {
          const index_t g = l2g[(size_t)k];
          row.clear();
          for (index_t e = rows_ptr[g]; e < rows_ptr[g + 1]; ++e)
            row.emplace_back(g2l[(size_t)cols_ind[e]], e);
          std::sort(row.begin(), row.end());
          const index_t start = permuted->rows_ptr[k];
          const index_t flag = permute_mask[(size_t)g] ? BRP_PERM_FLAG : 0;
          permuted->diag_ind[k] = -1;
          for (size_t q = 0; q < row.size(); ++q)
          {
            permuted->cols_ind[start + q] = row[q].first;
            block_src[(size_t)start + q] = row[q].second | flag;
            if (row[q].second == diag_ind[g])
              permuted->diag_ind[k] = start + (index_t)q;
          }
          if (permuted->diag_ind[k] < 0)
          {
            printf("linsolv_block_row_perm: block row %d has no diagonal block\n", (int)g);
            free_device();
            return 1;
          }
          permuted->rows_ptr[k + 1] = start + (index_t)row.size();
        }
      }
      else
      {
        std::memcpy(permuted->rows_ptr.data(), rows_ptr, sizeof(index_t) * (n_rows + 1));
        std::memcpy(permuted->cols_ind.data(), cols_ind, sizeof(index_t) * n_nnz);
        std::memcpy(permuted->diag_ind.data(), diag_ind, sizeof(index_t) * n_rows);
        for (index_t i = 0; i < n_rows; ++i)
        {
          const index_t flag = permute_mask[(size_t)i] ? BRP_PERM_FLAG : 0;
          for (index_t e = rows_ptr[i]; e < rows_ptr[i + 1]; ++e)
            block_src[(size_t)e] = e | flag;
        }
      }

#ifdef WITH_GPU
      if (on_device)
      {
        // A failed allocation must stop HERE: continuing would let the first
        // setup() kernel write through a null pointer and surface later as a
        // sticky CUDA error inside an unrelated call.
        bool ok = permuted->init_device(n_rows, n_nnz) == 0 && permuted->copy_struct_to_device() == 0 &&
            cudaMalloc((void **)&perm_d, N) == cudaSuccess &&
            cudaMalloc((void **)&permute_mask_d, (size_t)n_rows) == cudaSuccess &&
            cudaMalloc((void **)&block_src_d, sizeof(index_t) * (size_t)n_nnz) == cudaSuccess &&
            cudaMalloc((void **)&b_perm_d, sizeof(mat_float) * (size_t)n_rows * N) == cudaSuccess &&
            cudaMemcpy(perm_d, perm.data(), N, cudaMemcpyHostToDevice) == cudaSuccess &&
            cudaMemcpy(permute_mask_d, permute_mask.data(), (size_t)n_rows, cudaMemcpyHostToDevice) == cudaSuccess &&
            cudaMemcpy(block_src_d, block_src.data(), sizeof(index_t) * (size_t)n_nnz, cudaMemcpyHostToDevice) == cudaSuccess;
        if (ok && reorder_cells)
          ok = cudaMalloc((void **)&l2g_d, sizeof(index_t) * (size_t)n_rows) == cudaSuccess &&
              cudaMalloc((void **)&x_perm_d, sizeof(mat_float) * (size_t)n_rows * N) == cudaSuccess &&
              cudaMemcpy(l2g_d, l2g.data(), sizeof(index_t) * (size_t)n_rows, cudaMemcpyHostToDevice) == cudaSuccess;
        if (!ok)
        {
          printf("linsolv_block_row_perm: device allocation failed (%.2f GB for the permuted values)\n",
              (double)n_nnz * N * N * sizeof(mat_float) / 1e9);
          free_device();
          return 1;
        }
      }
      else
#endif
      {
        b_perm.assign((size_t)n_rows * N, 0);
        if (reorder_cells)
          x_perm.assign((size_t)n_rows * N, 0);
      }

      std::string order;
      for (uint8_t r = 0; r < N; ++r)
        order += (r ? "," : "") + std::to_string((int)perm[r]);
      printf("linsolv_block_row_perm<%d>: local equation order [%s] applied to %d of %d block rows%s\n",
          (int)N, order.c_str(), (int)n_perm_rows, (int)n_rows,
          reorder_cells ? ", block rows and columns permuted (cell_order)" : "");

      inner->init_timer_nodes(this->timer_setup, this->timer_solve);
      return inner->init(permuted, max_iters, tolerance);
    }

    template <uint8_t N_BLOCK_SIZE>
    int linsolv_block_row_perm<N_BLOCK_SIZE>::setup(opendarts::linear_solvers::csr_matrix_base *A)
    {
      constexpr uint8_t N = N_BLOCK_SIZE;
      if (!permuted || !inner)
      {
        printf("linsolv_block_row_perm: setup() before init()\n");
        return 1;
      }
      A_saved = A;
      // declared outside the GPU guard: the host path below times itself too
      ::timer_node *t = this->timer_setup ? &this->timer_setup->node["BLOCK_ROW_PERM"] : nullptr;
#ifdef WITH_GPU
      if (on_device)
      {
#if defined(__CUDACC__)
        const size_t n_elems = (size_t)n_nnz * N * N;
        if (t)
          t->start();
        brp_values_kernel<N><<<brp_grid(n_elems), BRP_BLOCK>>>(n_elems, block_src_d, perm_d,
            A->get_values_d(), permuted->values_d);
        const cudaError_t launch = cudaGetLastError();
        if (t)
          t->stop();   // launch only, unless DARTS_TIMER_SYNC=1 makes the timer synchronise
        if (launch != cudaSuccess)
        {
          printf("linsolv_block_row_perm: values kernel launch failed\n");
          return 1;
        }
#else
        printf("linsolv_block_row_perm: device path needs a CUDA-compiled translation unit\n");
        return 1;
#endif
        return inner->setup(permuted);
      }
#endif
      const mat_float *src = A->get_values();
      mat_float *dst = permuted->values.data();
      if (t)
        t->start();
      for (index_t e = 0; e < n_nnz; ++e)
      {
        const index_t packed = block_src[(size_t)e];
        const size_t s = (size_t)(packed & ~BRP_PERM_FLAG);
        const bool permute = (packed & BRP_PERM_FLAG) != 0;
        for (uint8_t r = 0; r < N; ++r)
          std::memcpy(dst + ((size_t)e * N + r) * N,
                      src + (s * N + (permute ? perm[r] : r)) * N, sizeof(mat_float) * N);
      }
      if (t)
        t->stop();
      return inner->setup(permuted);
    }

    template <uint8_t N_BLOCK_SIZE>
    int linsolv_block_row_perm<N_BLOCK_SIZE>::solve(mat_float *B, mat_float *X)
    {
      constexpr uint8_t N = N_BLOCK_SIZE;
      ::timer_node *t = this->timer_solve ? &this->timer_solve->node["BLOCK_ROW_PERM"] : nullptr;
      const bool reorder_cells = !l2g.empty();
#ifdef WITH_GPU
      if (on_device)
      {
#if defined(__CUDACC__)
        const unsigned grid = brp_grid((size_t)n_rows * N);
        if (t)
          t->start();
        brp_rhs_kernel<N><<<grid, BRP_BLOCK>>>(n_rows, l2g_d, permute_mask_d, perm_d, B, b_perm_d);
        // the inner Krylov solve starts from the guess handed in through X
        if (reorder_cells)
          brp_gather_kernel<N><<<grid, BRP_BLOCK>>>(n_rows, l2g_d, X, x_perm_d);
        const cudaError_t launch = cudaGetLastError();
        if (t)
          t->stop();
        if (launch != cudaSuccess)
        {
          printf("linsolv_block_row_perm: rhs kernel launch failed\n");
          return -1;
        }
        if (!reorder_cells)
        {
          // P A x = P b has the SAME solution x: nothing to transform back.
          return inner->solve(b_perm_d, X);
        }
        const int rc = inner->solve(b_perm_d, x_perm_d);
        if (t)
          t->start();
        brp_scatter_kernel<N><<<grid, BRP_BLOCK>>>(n_rows, l2g_d, x_perm_d, X);
        if (t)
          t->stop();
        if (cudaGetLastError() != cudaSuccess)
        {
          printf("linsolv_block_row_perm: scatter kernel launch failed\n");
          return -1;
        }
        return rc;
#else
        printf("linsolv_block_row_perm: device path needs a CUDA-compiled translation unit\n");
        return -1;
#endif
      }
#endif
      if (t)
        t->start();
      for (index_t k = 0; k < n_rows; ++k)
      {
        const index_t g = reorder_cells ? l2g[(size_t)k] : k;
        const bool permute = permute_mask[(size_t)g];
        for (uint8_t r = 0; r < N; ++r)
          b_perm[(size_t)k * N + r] = B[(size_t)g * N + (permute ? perm[r] : r)];
        if (reorder_cells)
          std::memcpy(x_perm.data() + (size_t)k * N, X + (size_t)g * N, sizeof(mat_float) * N);
      }
      if (t)
        t->stop();
      if (!reorder_cells)
        return inner->solve(b_perm.data(), X);
      const int rc = inner->solve(b_perm.data(), x_perm.data());
      if (t)
        t->start();
      for (index_t k = 0; k < n_rows; ++k)
        std::memcpy(X + (size_t)l2g[(size_t)k] * N, x_perm.data() + (size_t)k * N, sizeof(mat_float) * N);
      if (t)
        t->stop();
      return rc;
    }

    // Explicit template instantiations are generated by CMake via
    // od_emit_template_instantiations(); see solvers/src/CMakeLists.txt.
    // Edit the block-size range there, not here.
#include "linsolv_block_row_perm_instantiations.inc"
  } // namespace linear_solvers
} // namespace opendarts
