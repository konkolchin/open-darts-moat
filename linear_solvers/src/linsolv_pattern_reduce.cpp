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
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef WITH_GPU
#include <cuda_runtime.h>
#endif

#include "linsolv_pattern_reduce.hpp"

namespace opendarts
{
  namespace linear_solvers
  {
    namespace
    {
      using opendarts::config::index_t;
      using opendarts::config::mat_float;

      // position of block (i, j) in a structure with ascending columns, -1 when absent
      inline index_t find_block(const index_t *rows, const index_t *cols, index_t i, index_t j)
      {
        const index_t *first = cols + rows[i], *last = cols + rows[i + 1];
        const index_t *it = std::lower_bound(first, last, j);
        return (it != last && *it == j) ? (index_t)(it - cols) : -1;
      }

#if defined(WITH_GPU) && defined(__CUDACC__)
      constexpr int PR_BLOCK = 256;

      // One thread per scalar of the copy: block t, local entry rc <- weighted sum of the same local
      // entry of the source blocks of t.
      template <uint8_t N>
      __global__ void pr_collapse_kernel(size_t n_elems, const index_t *map_ptr, const index_t *map_src,
        const mat_float *map_weight, const mat_float *src, mat_float *dst)
      {
        const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= n_elems)
          return;
        constexpr int NN = N * N;
        const size_t t = i / NN;
        const size_t rc = i - t * NN;
        mat_float sum = 0;
        for (index_t q = map_ptr[t]; q < map_ptr[t + 1]; ++q)
          sum += map_weight[q] * src[(size_t)map_src[q] * NN + rc];
        dst[i] = sum;
      }

      // One thread per block outside the pattern: raises the flag when the block has a nonzero value.
      template <uint8_t N>
      __global__ void pr_outside_kernel(index_t n_outside, const index_t *outside, const mat_float *src, int *nonzero)
      {
        const index_t e = blockIdx.x * blockDim.x + threadIdx.x;
        if (e >= n_outside)
          return;
        constexpr int NN = N * N;
        const mat_float *block = src + (size_t)outside[e] * NN;
        for (int rc = 0; rc < NN; ++rc)
          if (block[rc] != 0)
          {
            *nonzero = 1;
            return;
          }
      }
#endif
    } // namespace

    template <uint8_t N_BLOCK_SIZE>
    linsolv_pattern_reduce<N_BLOCK_SIZE>::linsolv_pattern_reduce(bool on_device_,
      const std::vector<index_t> &pattern_rows, const std::vector<index_t> &pattern_cols)
      : on_device(on_device_), p_rows(pattern_rows), p_cols(pattern_cols)
    {
      const index_t n = (index_t)p_rows.size() - 1;
      if (n < 0 || p_rows[0] != 0 || p_rows[(size_t)n] != (index_t)p_cols.size())
        throw std::invalid_argument("linsolv_pattern_reduce: inconsistent pattern arrays");
      for (index_t i = 0; i < n; ++i)
      {
        for (index_t q = p_rows[i] + 1; q < p_rows[i + 1]; ++q)
          if (p_cols[q - 1] >= p_cols[q])
            throw std::invalid_argument("linsolv_pattern_reduce: pattern columns of block row " +
                std::to_string(i) + " are not ascending");
        if (find_block(p_rows.data(), p_cols.data(), i, i) < 0)
          throw std::invalid_argument("linsolv_pattern_reduce: block row " + std::to_string(i) +
              " of the pattern has no diagonal block");
      }
#ifndef WITH_GPU
      if (on_device)
        throw std::invalid_argument("linsolv_pattern_reduce: on_device requested in a build without GPU support");
#endif
    }

    template <uint8_t N_BLOCK_SIZE>
    linsolv_pattern_reduce<N_BLOCK_SIZE>::~linsolv_pattern_reduce()
    {
      // the inner chain borrows the copy, so it goes first
      if (inner_owned)
      {
        delete inner;
        delete full;
      }
      inner = full = active = nullptr;
      free_device();
    }

    template <uint8_t N_BLOCK_SIZE>
    void linsolv_pattern_reduce<N_BLOCK_SIZE>::free_device()
    {
#ifdef WITH_GPU
      if (map_ptr_d) { cudaFree(map_ptr_d); map_ptr_d = nullptr; }
      if (map_src_d) { cudaFree(map_src_d); map_src_d = nullptr; }
      if (map_weight_d) { cudaFree(map_weight_d); map_weight_d = nullptr; }
      if (outside_d) { cudaFree(outside_d); outside_d = nullptr; }
      if (outside_nonzero_d) { cudaFree(outside_nonzero_d); outside_nonzero_d = nullptr; }
      if (reduced && on_device)
        reduced->free_device();
#endif
      delete reduced;
      reduced = nullptr;
    }

    template <uint8_t N_BLOCK_SIZE>
    int linsolv_pattern_reduce<N_BLOCK_SIZE>::build_map(opendarts::linear_solvers::csr_matrix_base *A)
    {
      const index_t *rows = A->get_rows_ptr(), *cols = A->get_cols_ind();
      const index_t *pr = p_rows.data(), *pc = p_cols.data();
      // (target, source, weight) of every contribution, in the order of the matrix blocks
      std::vector<index_t> target, source;
      std::vector<mat_float> weight;
      target.reserve((size_t)n_nnz);
      source.reserve((size_t)n_nnz);
      weight.reserve((size_t)n_nnz);
      auto add = [&](index_t t, index_t s, mat_float w)
      {
        target.push_back(t);
        source.push_back(s);
        weight.push_back(w);
      };
      std::vector<index_t> path;
      n_out = n_nopath = 0;
      outside.clear();
      for (index_t i = 0; i < n_rows; ++i)
        for (index_t s = rows[i]; s < rows[i + 1]; ++s)
        {
          const index_t k = cols[s];
          const index_t t = find_block(pr, pc, i, k);
          if (t >= 0)
          {
            add(t, s, 1.0);
            continue;
          }
          ++n_out;
          if (full)
            outside.push_back(s);
          // the blocks (i, j) of the common neighbours j of i and k
          path.clear();
          for (index_t q = pr[i]; q < pr[i + 1]; ++q)
            if (pc[q] != i && find_block(pr, pc, pc[q], k) >= 0)
              path.push_back(q);
          if (path.empty())
          {
            ++n_nopath;
            add(find_block(pr, pc, i, i), s, 1.0);
            continue;
          }
          for (index_t q : path)
            add(q, s, 1.0 / (mat_float)path.size());
        }
      if (target.size() >= (size_t)std::numeric_limits<index_t>::max())
      {
        printf("linsolv_pattern_reduce: the block map exceeds the index range\n");
        return 1;
      }
      // counting sort by target
      const size_t n_red = p_cols.size();
      map_ptr.assign(n_red + 1, 0);
      for (index_t t : target)
        ++map_ptr[(size_t)t + 1];
      for (size_t t = 0; t < n_red; ++t)
        map_ptr[t + 1] += map_ptr[t];
      map_src.resize(target.size());
      map_weight.resize(target.size());
      std::vector<index_t> next(map_ptr.begin(), map_ptr.end() - 1);
      for (size_t e = 0; e < target.size(); ++e)
      {
        const index_t q = next[(size_t)target[e]]++;
        map_src[(size_t)q] = source[e];
        map_weight[(size_t)q] = weight[e];
      }
      return 0;
    }

    template <uint8_t N_BLOCK_SIZE>
    int linsolv_pattern_reduce<N_BLOCK_SIZE>::init(opendarts::linear_solvers::csr_matrix_base *A,
      index_t max_iters, mat_float tolerance)
    {
      constexpr uint8_t N = N_BLOCK_SIZE;
      if (!inner)
      {
        printf("linsolv_pattern_reduce: no inner solver attached (set_prec) before init\n");
        return 1;
      }
      if ((index_t)p_rows.size() != A->n_rows + 1)
      {
        printf("linsolv_pattern_reduce: the pattern has %d block rows, the matrix %d\n",
            (int)p_rows.size() - 1, (int)A->n_rows);
        return 1;
      }
      const index_t *rows_ptr = A->get_rows_ptr();
      inner->init_timer_nodes(this->timer_setup, this->timer_solve);
      inner->set_reference_matrix(A);
      active = inner;
      if (full)
      {
        full->init_timer_nodes(this->timer_setup, this->timer_solve);
        if (full->init(A, max_iters, tolerance))
          return 1;
      }
      // a re-init with the structure the map was built for keeps the copy: the inner chain holds
      // pointers into it
      if (reduced && n_rows == A->n_rows && n_nnz == rows_ptr[A->n_rows])
      {
        reduced->set_spmv_kernel(A->spmv_kernel());
        return inner->init(reduced, max_iters, tolerance);
      }
      free_device();
      n_rows = A->n_rows;
      n_nnz = rows_ptr[n_rows];
      if (build_map(A))
        return 1;

      const index_t n_red = (index_t)p_cols.size();
      reduced = new opendarts::linear_solvers::csr_matrix<N>;
      reduced->init(n_rows, n_rows, n_red);
      reduced->set_spmv_kernel(A->spmv_kernel());
      reduced->diag_ind.resize(n_rows);
      std::memcpy(reduced->rows_ptr.data(), p_rows.data(), sizeof(index_t) * (n_rows + 1));
      std::memcpy(reduced->cols_ind.data(), p_cols.data(), sizeof(index_t) * n_red);
      for (index_t i = 0; i < n_rows; ++i)
        reduced->diag_ind[i] = find_block(p_rows.data(), p_cols.data(), i, i);

#ifdef WITH_GPU
      if (on_device)
      {
        const size_t n_map = map_src.size();
        const bool ok = reduced->init_device(n_rows, n_red) == 0 && reduced->copy_struct_to_device() == 0 &&
            cudaMalloc((void **)&map_ptr_d, sizeof(index_t) * ((size_t)n_red + 1)) == cudaSuccess &&
            cudaMalloc((void **)&map_src_d, sizeof(index_t) * n_map) == cudaSuccess &&
            cudaMalloc((void **)&map_weight_d, sizeof(mat_float) * n_map) == cudaSuccess &&
            cudaMemcpy(map_ptr_d, map_ptr.data(), sizeof(index_t) * ((size_t)n_red + 1), cudaMemcpyHostToDevice) == cudaSuccess &&
            cudaMemcpy(map_src_d, map_src.data(), sizeof(index_t) * n_map, cudaMemcpyHostToDevice) == cudaSuccess &&
            cudaMemcpy(map_weight_d, map_weight.data(), sizeof(mat_float) * n_map, cudaMemcpyHostToDevice) == cudaSuccess &&
            (outside.empty() ||
             (cudaMalloc((void **)&outside_d, sizeof(index_t) * outside.size()) == cudaSuccess &&
              cudaMalloc((void **)&outside_nonzero_d, sizeof(int)) == cudaSuccess &&
              cudaMemcpy(outside_d, outside.data(), sizeof(index_t) * outside.size(), cudaMemcpyHostToDevice) == cudaSuccess));
        if (!ok)
        {
          printf("linsolv_pattern_reduce: device allocation failed\n");
          free_device();
          return 1;
        }
        // the device copies serve setup(); the host map is no longer needed
        std::vector<index_t>().swap(map_src);
        std::vector<mat_float>().swap(map_weight);
        std::vector<index_t>().swap(map_ptr);
      }
#endif
      printf("linsolv_pattern_reduce<%d>: %d of %d blocks in the pattern, %d collapsed onto it (%d of them onto the "
             "diagonal)%s\n", (int)N, (int)(n_nnz - n_out), (int)n_nnz, (int)n_out, (int)n_nopath,
          full ? "; matrices with nonzero blocks outside the pattern keep their own" : "");
      return inner->init(reduced, max_iters, tolerance);
    }

    template <uint8_t N_BLOCK_SIZE>
    int linsolv_pattern_reduce<N_BLOCK_SIZE>::setup(opendarts::linear_solvers::csr_matrix_base *A)
    {
      constexpr uint8_t N = N_BLOCK_SIZE;
      constexpr int NN = N * N;
      if (!reduced || !inner)
      {
        printf("linsolv_pattern_reduce: setup() before init()\n");
        return 1;
      }
      ::timer_node *t = this->timer_setup ? &this->timer_setup->node["PATTERN_REDUCE"] : nullptr;
      // a matrix with a nonzero block outside the pattern goes to the second chain, when there is one
      if (full && !outside.empty())
      {
        int nonzero = 0;
        if (t)
          t->start();
#ifdef WITH_GPU
        if (on_device)
        {
#if defined(__CUDACC__)
          const index_t n_outside = (index_t)outside.size();
          cudaMemset(outside_nonzero_d, 0, sizeof(int));
          pr_outside_kernel<N><<<(unsigned)((n_outside + PR_BLOCK - 1) / PR_BLOCK), PR_BLOCK>>>(n_outside, outside_d,
              A->get_values_d(), outside_nonzero_d);
          if (cudaMemcpy(&nonzero, outside_nonzero_d, sizeof(int), cudaMemcpyDeviceToHost) != cudaSuccess)
            nonzero = 1;
#else
          nonzero = 1;
#endif
        }
        else
#endif
        {
          const mat_float *src = A->get_values();
          for (size_t e = 0; e < outside.size() && !nonzero; ++e)
            for (int rc = 0; rc < NN && !nonzero; ++rc)
              nonzero = src[(size_t)outside[e] * NN + rc] != 0;
        }
        if (t)
          t->stop();
        if (nonzero)
        {
          active = full;
          return full->setup(A);
        }
      }
      active = inner;
      const size_t n_elems = reduced->rows_ptr[(size_t)n_rows] * (size_t)NN;
      if (t)
        t->start();
#ifdef WITH_GPU
      if (on_device)
      {
#if defined(__CUDACC__)
        pr_collapse_kernel<N><<<(unsigned)((n_elems + PR_BLOCK - 1) / PR_BLOCK), PR_BLOCK>>>(n_elems, map_ptr_d,
            map_src_d, map_weight_d, A->get_values_d(), reduced->values_d);
        const cudaError_t launch = cudaGetLastError();
        if (t)
          t->stop();
        if (launch != cudaSuccess)
        {
          printf("linsolv_pattern_reduce: collapse kernel launch failed\n");
          return 1;
        }
#else
        if (t)
          t->stop();
        printf("linsolv_pattern_reduce: device path needs a CUDA-compiled translation unit\n");
        return 1;
#endif
      }
      else
#endif
      {
        const mat_float *src = A->get_values();
        mat_float *dst = reduced->values.data();
        for (size_t e = 0; e < n_elems; ++e)
        {
          const size_t b = e / NN, rc = e - b * NN;
          mat_float sum = 0;
          for (index_t q = map_ptr[b]; q < map_ptr[b + 1]; ++q)
            sum += map_weight[(size_t)q] * src[(size_t)map_src[(size_t)q] * NN + rc];
          dst[e] = sum;
        }
        if (t)
          t->stop();
      }
      inner->set_reference_matrix(A);
      return inner->setup(reduced);
    }

    // Explicit template instantiations are generated by CMake via
    // od_emit_template_instantiations(); see solvers/src/CMakeLists.txt.
#include "linsolv_pattern_reduce_instantiations.inc"
  } // namespace linear_solvers
} // namespace opendarts
