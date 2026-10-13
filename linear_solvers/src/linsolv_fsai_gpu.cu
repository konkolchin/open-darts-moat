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

#ifdef WITH_GPU

#include <algorithm>
#include <limits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <type_traits>
#include <vector>

#include <cuda_runtime.h>

#include "linsolv_fsai_gpu.hpp"

namespace opendarts
{
  namespace linear_solvers
  {
    namespace
    {
      using opendarts::config::index_t;
      using opendarts::config::mat_float;

      constexpr int FSAI_SETUP_THREADS = 128;
      constexpr int FSAI_APPLY_THREADS = 256;
      // dynamic shared memory above this default needs the opt-in attribute;
      // the budget itself is the device opt-in limit minus a margin (static
      // shared variables, runtime reserve). Rows whose local system needs more
      // fall back to identity (counted at init).
      constexpr size_t FSAI_SHMEM_DEFAULT = 48 * 1024;
      constexpr size_t FSAI_SHMEM_MARGIN = 2048;
      // a D_i whose max-norm condition estimate max|D_i| max|D_i^-1| exceeds
      // this is treated as singular (identity fallback)
      constexpr double FSAI_COND_MAX = 1e15;
      // round-off-relative pivot tolerance of the local LU and of the D_i
      // inverse: a pivot below this times the maximum of the original column
      // marks the system rank deficient
      constexpr double FSAI_PIVOT_REL = 1e-13;

#define FSAI_CUDA_TRY(call)                                                              \
      do                                                                                 \
      {                                                                                  \
        const cudaError_t fsai_err_ = (call);                                            \
        if (fsai_err_ != cudaSuccess)                                                    \
        {                                                                                \
          printf("Error! %s failed: %s (linsolv_fsai_gpu, %s:%d)\n", #call,              \
            cudaGetErrorString(fsai_err_), __FILE__, __LINE__);                          \
          return -1;                                                                     \
        }                                                                                \
      } while (0)

      // Shared-memory layout of the setup kernel for a maximal local size
      // mmax = smax * N (doubles first, then ints).
      template <uint8_t N>
      __host__ __device__ inline size_t fsai_shmem_bytes(int smax, int threads)
      {
        const size_t mmax = (size_t)smax * N;
        size_t nd = mmax * mmax          // Aloc
                  + 2 * mmax * N         // BL, BU
                  + 2 * (size_t)N * N    // Dm, Dinv
                  + (size_t)threads      // reduction scratch
                  + (size_t)N + (N & 1)  // fcol (+ pad to 16 bytes)
                  + mmax + N;            // colmax (original columns of Aloc), dcolmax (D_i)
        size_t ni = mmax                           // piv
                  + (size_t)smax * smax + 2 * smax // keep flags
                  + 2;                             // pad
        return nd * sizeof(double) + ni * sizeof(int);
      }

      template <uint8_t N>
      __device__ inline double fsai_frob(const mat_float *blk)
      {
        double s = 0;
        for (int k = 0; k < N * N; k++)
          s += blk[k] * blk[k];
        return sqrt(s);
      }

      // ||A_ii||_F per row (prefilter metric only).
      template <uint8_t N>
      __global__ void fsai_diag_norm_kernel(index_t n_rows, const index_t *diag_ind, const mat_float *values,
        mat_float *diag_norm)
      {
        const index_t i = blockIdx.x * (index_t)blockDim.x + threadIdx.x;
        if (i >= n_rows)
          return;
        diag_norm[i] = fsai_frob<N>(values + (size_t)diag_ind[i] * N * N);
      }

      // -----------------------------------------------------------------------
      // Setup: one thread block per block row i.
      //   gather Aloc = A[S_i,S_i] (m x m, m = |S_i| N), BL = -A[i,S_i]^T, BU = -A[S_i,i]
      //   LU with partial pivoting of Aloc (P Aloc = L U)
      //   Z = Aloc^-1 BU            -> [F_U]_{S_i,i}   (L y = P BU, U Z = y)
      //   Y = Aloc^-T BL            -> [F_L]_{i,S_i}^T (U^T w = BL, L^T v = w, Y = P^T v)
      //   D_i = A_ii + A[i,S_i] Z,  D_i^-1 by Gauss-Jordan with partial pivoting
      //   row i of F_L  <- D_i^-1 [F_L]_{i,S_i}, diagonal slot D_i^-1
      //   column i of F_U <- Z (scattered through fu_slot), diagonal slot I
      // Fallbacks: singular local LU -> identity row/column, D_i = A_ii;
      //            singular D_i      -> identity row/column, D_i^-1 = I.
      // Singularity tests are round-off relative and column-relative: a pivot
      // below piv_rel times the maximum of the ORIGINAL column of the local
      // system (or of D_i) marks the system rank deficient, so rank-deficient
      // blocks carrying round-off (pivots ~1e-17 max) are caught while badly
      // scaled columns (pressure vs composition) are not flagged. Non-finite
      // factor entries and max|D_i| max|D_i^-1| > FSAI_COND_MAX also fall back.
      // -----------------------------------------------------------------------
      template <uint8_t N>
      __global__ void __launch_bounds__(FSAI_SETUP_THREADS)
      fsai_setup_kernel(const index_t *diag_ind, const mat_float *values,
        const index_t *fl_rows_ptr, const index_t *fl_cols_ind, const size_t *ss_ptr, const index_t *ss_map,
        const index_t *is_map, const index_t *si_map, const index_t *fu_slot, const index_t *fu_rows_ptr,
        const mat_float *diag_norm, mat_float filter_tol, mat_float piv_rel, int smax,
        mat_float *fl_values, mat_float *fu_values, int *counters)
      {
        extern __shared__ double sh[];
        constexpr int NN = N * N;
        const int T = blockDim.x, tid = threadIdx.x;
        const index_t i = blockIdx.x;
        const int mmax = smax * N;
        double *Aloc = sh;
        double *BL = Aloc + (size_t)mmax * mmax;
        double *BU = BL + (size_t)mmax * N;
        double *Dm = BU + (size_t)mmax * N;
        double *Dinv = Dm + NN;
        double *red = Dinv + NN;
        double *fcol = red + T;
        double *colmax = fcol + N + (N & 1);
        double *dcolmax = colmax + mmax;
        int *piv = (int *)(dcolmax + N);
        int *keep = piv + mmax;
        __shared__ int status; // 0 ok, 1 singular local LU, 2 singular D_i
        __shared__ int pivrow;

        const index_t beg = fl_rows_ptr[i];
        const int s = (int)(fl_rows_ptr[i + 1] - beg) - 1;
        const int m = s * N;
        const index_t *Si = fl_cols_ind + beg;
        const bool filtering = filter_tol > 0;
        if (tid == 0)
          status = 0;
        __syncthreads();

        if (s > 0)
        {
          // --- prefilter flags per gathered block --------------------------
          if (filtering)
          {
            for (int q = tid; q < s * s + 2 * s; q += T)
            {
              index_t idx, r, c;
              if (q < s * s)
              {
                idx = ss_map[ss_ptr[i] + q];
                r = Si[q / s];
                c = Si[q % s];
              }
              else if (q < s * s + s)
              {
                idx = is_map[beg + (q - s * s)];
                r = i;
                c = Si[q - s * s];
              }
              else
              {
                idx = si_map[beg + (q - s * s - s)];
                r = Si[q - s * s - s];
                c = i;
              }
              int k = 1;
              if (idx >= 0 && r != c)
              {
                const double nrm = fsai_frob<N>(values + (size_t)idx * NN);
                if (nrm < filter_tol * sqrt(diag_norm[r] * diag_norm[c]))
                  k = 0;
              }
              keep[q] = k;
            }
            __syncthreads();
          }

          // --- gather ------------------------------------------------------
          double lmax = 0;
          for (int e = tid; e < m * m; e += T)
          {
            const int r = e / m, c = e - r * m;
            const int a = r / N, rr = r - a * N, b = c / N, cc = c - b * N;
            const int q = a * s + b;
            const index_t idx = ss_map[ss_ptr[i] + q];
            double v = 0;
            if (idx >= 0 && (!filtering || keep[q]))
              v = values[(size_t)idx * NN + rr * N + cc];
            Aloc[e] = v;
            lmax = fmax(lmax, fabs(v));
          }
          for (int e = tid; e < m * N; e += T)
          {
            const int c = e / N, r = e - c * N; // c: local column 0..m-1, r: 0..N-1
            const int b = c / N, cc = c - b * N;
            index_t idx = is_map[beg + b];
            BL[e] = (idx >= 0 && (!filtering || keep[s * s + b])) ? -values[(size_t)idx * NN + r * N + cc] : 0.0;
            idx = si_map[beg + b];
            BU[e] = (idx >= 0 && (!filtering || keep[s * s + s + b])) ? -values[(size_t)idx * NN + cc * N + r] : 0.0;
          }
          red[tid] = lmax;
          __syncthreads();
          for (int w = T / 2; w > 0; w >>= 1)
          {
            if (tid < w)
              red[tid] = fmax(red[tid], red[tid + w]);
            __syncthreads();
          }
          const double amax = red[0];
          // original column maxima of Aloc for the column-relative pivot test
          for (int c = tid; c < m; c += T)
          {
            double cm = 0;
            for (int r = 0; r < m; r++)
              cm = fmax(cm, fabs(Aloc[r * m + c]));
            colmax[c] = cm;
          }
          if (tid == 0 && !isfinite(amax))
            status = 1;
          __syncthreads();

          // --- LU with partial pivoting (row swaps applied to BU) ----------
          for (int k = 0; k < m; k++)
          {
            if (tid == 0)
            {
              int p = k;
              double pv = fabs(Aloc[k * m + k]);
              for (int r = k + 1; r < m; r++)
              {
                const double v = fabs(Aloc[r * m + k]);
                if (v > pv)
                {
                  pv = v;
                  p = r;
                }
              }
              if (!(pv > piv_rel * colmax[k]) || !isfinite(pv))
                status = 1;
              pivrow = p;
              piv[k] = p;
            }
            __syncthreads();
            if (status)
              break;
            const int p = pivrow;
            if (p != k)
            {
              for (int c = tid; c < m; c += T)
              {
                const double t = Aloc[k * m + c];
                Aloc[k * m + c] = Aloc[p * m + c];
                Aloc[p * m + c] = t;
              }
              for (int c = tid; c < N; c += T)
              {
                const double t = BU[k * N + c];
                BU[k * N + c] = BU[p * N + c];
                BU[p * N + c] = t;
              }
              __syncthreads();
            }
            const double dkk = Aloc[k * m + k];
            for (int r = k + 1 + tid; r < m; r += T)
              Aloc[r * m + k] /= dkk;
            __syncthreads();
            const int w = m - k - 1;
            for (int e = tid; e < w * w; e += T)
            {
              const int r = k + 1 + e / w, c = k + 1 + e % w;
              Aloc[r * m + c] -= Aloc[r * m + k] * Aloc[k * m + c];
            }
            __syncthreads();
          }

          if (status == 0)
          {
            // --- Z = U^-1 L^-1 (P BU) ----------------------------------------
            for (int k = 0; k < m; k++)
            {
              const int w = m - k - 1;
              for (int e = tid; e < w * N; e += T)
              {
                const int r = k + 1 + e / N, c = e % N;
                BU[r * N + c] -= Aloc[r * m + k] * BU[k * N + c];
              }
              __syncthreads();
            }
            for (int k = m - 1; k >= 0; k--)
            {
              for (int c = tid; c < N; c += T)
                BU[k * N + c] /= Aloc[k * m + k];
              __syncthreads();
              for (int e = tid; e < k * N; e += T)
              {
                const int r = e / N, c = e % N;
                BU[r * N + c] -= Aloc[r * m + k] * BU[k * N + c];
              }
              __syncthreads();
            }
            // --- Y = P^T L^-T U^-T BL -----------------------------------------
            for (int k = 0; k < m; k++)
            {
              for (int c = tid; c < N; c += T)
                BL[k * N + c] /= Aloc[k * m + k];
              __syncthreads();
              const int w = m - k - 1;
              for (int e = tid; e < w * N; e += T)
              {
                const int r = k + 1 + e / N, c = e % N;
                BL[r * N + c] -= Aloc[k * m + r] * BL[k * N + c];
              }
              __syncthreads();
            }
            for (int k = m - 1; k >= 0; k--)
            {
              for (int e = tid; e < k * N; e += T)
              {
                const int r = e / N, c = e % N;
                BL[r * N + c] -= Aloc[k * m + r] * BL[k * N + c];
              }
              __syncthreads();
            }
            if (tid < N)
            {
              for (int k = m - 1; k >= 0; k--)
              {
                const int p = piv[k];
                if (p != k)
                {
                  const double t = BL[k * N + tid];
                  BL[k * N + tid] = BL[p * N + tid];
                  BL[p * N + tid] = t;
                }
              }
            }
            __syncthreads();
            // non-finite factor entries (overflow in a near-singular solve) -> identity
            for (int e = tid; e < m * N; e += T)
              if (!isfinite(BL[e]) || !isfinite(BU[e]))
                status = 1;
            __syncthreads();
          }
        }

        // --- D_i = A_ii + A[i,S_i] Z (A_ii alone for s == 0 or a singular LU) ----
        {
          const mat_float *aii = values + (size_t)diag_ind[i] * NN;
          for (int e = tid; e < NN; e += T)
          {
            const int r = e / N, cc = e - r * N;
            double d = aii[e];
            if (s > 0 && status == 0)
            {
              for (int b = 0; b < s; b++)
              {
                const index_t idx = is_map[beg + b];
                if (idx < 0 || (filtering && !keep[s * s + b]))
                  continue;
                const mat_float *blk = values + (size_t)idx * NN + r * N;
                for (int cp = 0; cp < N; cp++)
                  d += blk[cp] * BU[(b * N + cp) * N + cc];
              }
            }
            Dm[e] = d;
            Dinv[e] = (r == cc) ? 1.0 : 0.0;
          }
          __syncthreads();
        }

        // --- Gauss-Jordan inverse of D_i with partial pivoting ---------------
        {
          __shared__ int dstat;
          if (tid == 0)
          {
            double dm = 0;
            for (int c = 0; c < N; c++)
            {
              double cm = 0;
              for (int r = 0; r < N; r++)
                cm = fmax(cm, fabs(Dm[r * N + c]));
              dcolmax[c] = cm;
              dm = fmax(dm, cm);
            }
            red[0] = dm;
            dstat = isfinite(dm) ? 0 : 1;
          }
          __syncthreads();
          const double dmax = red[0];
          for (int col = 0; col < N; col++)
          {
            if (tid == 0)
            {
              int p = col;
              double pv = fabs(Dm[col * N + col]);
              for (int r = col + 1; r < N; r++)
              {
                const double v = fabs(Dm[r * N + col]);
                if (v > pv)
                {
                  pv = v;
                  p = r;
                }
              }
              if (!(pv > piv_rel * dcolmax[col]) || !isfinite(pv))
                dstat = 1;
              pivrow = p;
            }
            __syncthreads();
            if (dstat)
              break;
            const int p = pivrow;
            if (p != col)
            {
              for (int c = tid; c < N; c += T)
              {
                double t = Dm[col * N + c];
                Dm[col * N + c] = Dm[p * N + c];
                Dm[p * N + c] = t;
                t = Dinv[col * N + c];
                Dinv[col * N + c] = Dinv[p * N + c];
                Dinv[p * N + c] = t;
              }
              __syncthreads();
            }
            for (int r = tid; r < N; r += T)
              fcol[r] = Dm[r * N + col];
            __syncthreads();
            const double inv_p = 1.0 / fcol[col];
            for (int c = tid; c < 2 * N; c += T)
            {
              if (c < N)
                Dm[col * N + c] *= inv_p;
              else
                Dinv[col * N + (c - N)] *= inv_p;
            }
            __syncthreads();
            for (int e = tid; e < N * 2 * N; e += T)
            {
              const int r = e / (2 * N), c = e - r * 2 * N;
              if (r == col)
                continue;
              const double f = fcol[r];
              if (f != 0)
              {
                if (c < N)
                  Dm[r * N + c] -= f * Dm[col * N + c];
                else
                  Dinv[r * N + (c - N)] -= f * Dinv[col * N + (c - N)];
              }
            }
            __syncthreads();
          }
          if (tid == 0 && !dstat)
          {
            // near-singular D_i that passed the pivot test: max-norm condition estimate
            double im = 0;
            for (int e = 0; e < NN; e++)
              im = fmax(im, fabs(Dinv[e]));
            if (!isfinite(im) || im * dmax > FSAI_COND_MAX)
              dstat = 1;
          }
          __syncthreads();
          if (dstat)
          {
            for (int e = tid; e < NN; e += T)
              Dinv[e] = (e / N == e % N) ? 1.0 : 0.0;
            if (tid == 0)
              status = 2;
          }
          __syncthreads();
        }

        // --- write row i of D^-1 F_L and column i of F_U -------------------------
        if (s > 0)
        {
          if (status == 0)
          {
            for (int e = tid; e < s * NN; e += T)
            {
              const int a = e / NN, rc = e - a * NN, r = rc / N, cp = rc - r * N;
              double acc = 0;
              const double *y = BL + (a * N + cp) * N; // [F_L]_{i, S_a}(k, cp) = Y[(a N + cp) N + k]
              for (int k = 0; k < N; k++)
                acc += Dinv[r * N + k] * y[k];
              fl_values[(size_t)(beg + a) * NN + rc] = acc;
            }
            for (int e = tid; e < s * NN; e += T)
            {
              const int a = e / NN, rc = e - a * NN;
              fu_values[(size_t)fu_slot[beg + a] * NN + rc] = BU[a * NN + rc];
            }
          }
          else
          {
            for (int e = tid; e < s * NN; e += T)
            {
              const int a = e / NN, rc = e - a * NN;
              fl_values[(size_t)(beg + a) * NN + rc] = 0.0;
              fu_values[(size_t)fu_slot[beg + a] * NN + rc] = 0.0;
            }
          }
        }
        for (int e = tid; e < NN; e += T)
        {
          fl_values[(size_t)(beg + s) * NN + e] = Dinv[e];
          fu_values[(size_t)fu_rows_ptr[i] * NN + e] = (e / N == e % N) ? 1.0 : 0.0;
        }
        if (tid == 0 && status)
          atomicAdd(&counters[status - 1], 1);
      }

      // y = F x, one thread per (block row, output component).
      template <uint8_t N>
      __global__ void fsai_bsrmv_kernel(index_t n_rows, const index_t *rows_ptr, const index_t *cols_ind,
        const mat_float *vals, const mat_float *x, mat_float *y)
      {
        const size_t g = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
        const index_t i = (index_t)(g / N);
        const int r = (int)(g - (size_t)i * N);
        if (i >= n_rows)
          return;
        double acc = 0;
        for (index_t j = rows_ptr[i]; j < rows_ptr[i + 1]; j++)
        {
          const mat_float *blk = vals + (size_t)j * N * N + r * N;
          const mat_float *xc = x + (size_t)cols_ind[j] * N;
          for (int v = 0; v < N; v++)
            acc += blk[v] * xc[v];
        }
        y[(size_t)i * N + r] = acc;
      }

      // host helper: block index of (r, c) in A, or -1 (binary search in the
      // per-row column order sorted at init)
      struct fsai_lookup
      {
        const index_t *rows_ptr;
        const index_t *cols_ind;
        std::vector<index_t> order; // [nnz] entry positions, sorted by column within each row
        index_t find(index_t r, index_t c) const
        {
          const index_t *lo = order.data() + rows_ptr[r];
          const index_t *hi = order.data() + rows_ptr[r + 1];
          const index_t *it = std::lower_bound(lo, hi, c, [&](index_t pos, index_t col) { return cols_ind[pos] < col; });
          return (it != hi && cols_ind[*it] == c) ? *it : (index_t)-1;
        }
      };
    } // namespace

    template <uint8_t N_BLOCK_SIZE>
    linsolv_fsai_gpu<N_BLOCK_SIZE>::linsolv_fsai_gpu(int pattern_power, double filter, int hub_degree_input)
      : power(std::max(1, pattern_power)),
        hub_degree_set(hub_degree_input > 0 ? hub_degree_input : -1),
        filter_tol(filter > 0 ? filter : 0.0)
    {
      // Register as the linear_solver_base behind the block interface.
      opendarts::linear_solvers::linsolv_iface_bos<N_BLOCK_SIZE>::solver = this;
      if (const char *e = std::getenv("DARTS_FSAI_VERBOSE"))
        verbose = atoi(e) != 0;
    }

    template <uint8_t N_BLOCK_SIZE>
    linsolv_fsai_gpu<N_BLOCK_SIZE>::~linsolv_fsai_gpu()
    {
      free_all();
    }

    template <uint8_t N_BLOCK_SIZE>
    void linsolv_fsai_gpu<N_BLOCK_SIZE>::free_all()
    {
      void *ptrs[] = {fl_rows_ptr_d, fl_cols_ind_d, fu_rows_ptr_d, fu_cols_ind_d, ss_ptr_d, ss_map_d, is_map_d,
        si_map_d, fu_slot_d, fl_values_d, fu_values_d, diag_norm_d, tmp_d, counters_d};
      for (void *p : ptrs)
        if (p)
          cudaFree(p);
      fl_rows_ptr_d = fl_cols_ind_d = fu_rows_ptr_d = fu_cols_ind_d = nullptr;
      ss_ptr_d = nullptr;
      ss_map_d = is_map_d = si_map_d = fu_slot_d = nullptr;
      fl_values_d = fu_values_d = diag_norm_d = tmp_d = nullptr;
      counters_d = nullptr;
      if (counters_h)
        cudaFreeHost(counters_h);
      counters_h = nullptr;
      if (counters_ev)
        cudaEventDestroy(counters_ev);
      counters_ev = nullptr;
      counters_pending = false;
      n_setups = n_setups_polled = n_setups_with_fallback = 0;
      fl_rows_ptr.clear();
      fl_cols_ind.clear();
      fu_rows_ptr.clear();
      fu_cols_ind.clear();
      fallback_rows_h.clear();
      nnz_l = nnz_u = 0;
      nss = 0;
      n_nnz = 0;
      n_rows = 0;
      s_max = 0;
      n_hub = n_fallback_cap = n_fallback_shmem = 0;
      n_fallback_num_lu = n_fallback_num_d = 0;
      printed_num_fallback = false;
      setup_shmem = 0;
      shmem_limit = 0;
      hub_p95 = -1;
    }

    template <uint8_t N_BLOCK_SIZE>
    int linsolv_fsai_gpu<N_BLOCK_SIZE>::init(opendarts::linear_solvers::csr_matrix_base *A,
      opendarts::config::index_t /*max_iters*/,
      opendarts::config::mat_float /*tolerance*/)
    {
      constexpr int N = N_BLOCK_SIZE;
      free_all(); // repeated init (adjoint re-init) must not leak / keep stale patterns

      A_saved = A;
      n_rows = A->n_rows;
      const index_t *rows_ptr = A->get_rows_ptr();
      const index_t *cols_ind = A->get_cols_ind();
      n_nnz = rows_ptr[n_rows];

      // --- per-row column order (A's rows are sorted in the engine; do not rely on it)
      fsai_lookup look;
      look.rows_ptr = rows_ptr;
      look.cols_ind = cols_ind;
      look.order.resize(n_nnz);
      for (index_t i = 0; i < n_rows; i++)
      {
        for (index_t j = rows_ptr[i]; j < rows_ptr[i + 1]; j++)
          look.order[j] = j;
        std::sort(look.order.begin() + rows_ptr[i], look.order.begin() + rows_ptr[i + 1],
          [&](index_t a, index_t b) { return cols_ind[a] < cols_ind[b]; });
      }

      // --- symmetrised 1-hop block pattern P1 (CSR, self included), degrees, hubs
      std::vector<index_t> p1_ptr(n_rows + 1, 0), p1_ind;
      {
        std::vector<index_t> cnt(n_rows, 1); // self
        for (index_t i = 0; i < n_rows; i++)
          for (index_t j = rows_ptr[i]; j < rows_ptr[i + 1]; j++)
          {
            const index_t c = cols_ind[j];
            if (c != i)
            {
              cnt[i]++;
              cnt[c]++;
            }
          }
        for (index_t i = 0; i < n_rows; i++)
          p1_ptr[i + 1] = p1_ptr[i] + cnt[i];
        p1_ind.assign(p1_ptr[n_rows], 0);
        std::vector<index_t> cur(p1_ptr.begin(), p1_ptr.end() - 1);
        for (index_t i = 0; i < n_rows; i++)
          p1_ind[cur[i]++] = i;
        for (index_t i = 0; i < n_rows; i++)
          for (index_t j = rows_ptr[i]; j < rows_ptr[i + 1]; j++)
          {
            const index_t c = cols_ind[j];
            if (c != i)
            {
              p1_ind[cur[i]++] = c;
              p1_ind[cur[c]++] = i;
            }
          }
        // sort + unique per row (compact in place)
        index_t w = 0;
        std::vector<index_t> new_ptr(n_rows + 1, 0);
        for (index_t i = 0; i < n_rows; i++)
        {
          index_t *b = p1_ind.data() + p1_ptr[i], *e = p1_ind.data() + p1_ptr[i + 1];
          std::sort(b, e);
          index_t *u = std::unique(b, e);
          for (index_t *q = b; q < u; q++)
            p1_ind[w++] = *q;
          new_ptr[i + 1] = w;
        }
        p1_ind.resize(w);
        p1_ptr = new_ptr;
      }
      if (hub_degree_set > 0)
        hub_degree = hub_degree_set;
      else if (n_rows > 0)
      {
        // derived: hubs are the rows far above the bulk of the 1-hop degree
        // distribution (well bodies with many perforations), not a fixed count
        std::vector<int> degs(n_rows);
        for (index_t i = 0; i < n_rows; i++)
          degs[i] = (int)(p1_ptr[i + 1] - p1_ptr[i]) - 1;
        const size_t q = (size_t)(n_rows - 1) * 95 / 100;
        std::nth_element(degs.begin(), degs.begin() + q, degs.end());
        hub_p95 = degs[q];
        hub_degree = std::max(2 * hub_p95, hub_p95 + 4);
      }
      std::vector<unsigned char> hub(n_rows, 0);
      n_hub = 0;
      for (index_t i = 0; i < n_rows; i++)
      {
        const int deg = (int)(p1_ptr[i + 1] - p1_ptr[i]) - 1;
        if (deg > hub_degree)
        {
          hub[i] = 1;
          n_hub++;
        }
      }

      // --- pattern power with hub exclusion: Pp <- Pp U (Pp . P1_nonhub), p-1 times
      std::vector<std::vector<index_t>> pp;
      if (power > 1)
      {
        pp.resize(n_rows);
        for (index_t i = 0; i < n_rows; i++)
          pp[i].assign(p1_ind.begin() + p1_ptr[i], p1_ind.begin() + p1_ptr[i + 1]);
        std::vector<index_t> scratch;
        for (int hop = 1; hop < power; hop++)
        {
          std::vector<std::vector<index_t>> next(n_rows);
          for (index_t i = 0; i < n_rows; i++)
          {
            scratch.assign(pp[i].begin(), pp[i].end());
            for (index_t k : pp[i])
              if (!hub[k])
                scratch.insert(scratch.end(), p1_ind.begin() + p1_ptr[k], p1_ind.begin() + p1_ptr[k + 1]);
            std::sort(scratch.begin(), scratch.end());
            scratch.erase(std::unique(scratch.begin(), scratch.end()), scratch.end());
            next[i] = scratch;
          }
          pp.swap(next);
        }
      }
      auto row_begin = [&](index_t i) { return power > 1 ? pp[i].data() : p1_ind.data() + p1_ptr[i]; };
      auto row_end = [&](index_t i) { return power > 1 ? pp[i].data() + pp[i].size() : p1_ind.data() + p1_ptr[i + 1]; };

      // --- lower sets S_i = { j < i } and the cap policy
      std::vector<index_t> s_size(n_rows, 0);
      int s_max_nonhub = 0, s_max_all = 0;
      for (index_t i = 0; i < n_rows; i++)
      {
        int s = 0;
        for (const index_t *q = row_begin(i); q < row_end(i) && *q < i; q++)
          s++;
        s_size[i] = s;
        if (!hub[i] && s > s_max_nonhub)
          s_max_nonhub = s;
        if (s > s_max_all)
          s_max_all = s;
      }
      // shared-memory budget from the device opt-in limit: largest |S| whose local system fits
      {
        int dev = 0, optin = 0;
        FSAI_CUDA_TRY(cudaGetDevice(&dev));
        FSAI_CUDA_TRY(cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev));
        shmem_limit = optin > (int)(FSAI_SHMEM_DEFAULT + FSAI_SHMEM_MARGIN) ? (size_t)optin - FSAI_SHMEM_MARGIN
                                                                              : FSAI_SHMEM_DEFAULT;
      }
      int cap_shmem = 0;
      while (fsai_shmem_bytes<N>(cap_shmem + 1, FSAI_SETUP_THREADS) <= shmem_limit)
        cap_shmem++;
      bool cap_degenerate = false;
      if (s_max_nonhub == 0 && s_max_all > 0)
      {
        // every row with a non-empty S_i is a hub: cap 0 would silently turn
        // the stage into block Jacobi
        cap_used = std::min(s_max_all, cap_shmem);
        cap_degenerate = true;
      }
      else
        cap_used = s_max_nonhub;
      n_fallback_cap = n_fallback_shmem = 0;
      s_max = 0;
      for (index_t i = 0; i < n_rows; i++)
      {
        if (s_size[i] > cap_used)
        {
          n_fallback_cap++;
          s_size[i] = 0;
          fallback_rows_h.push_back(i);
        }
        else if (s_size[i] > cap_shmem)
        {
          n_fallback_shmem++;
          s_size[i] = 0;
          fallback_rows_h.push_back(i);
        }
        if (s_size[i] > s_max)
          s_max = s_size[i];
      }

      // --- F_L structure (row i: S_i ascending, then i), gather maps, F_U structure + scatter
      fl_rows_ptr.assign(n_rows + 1, 0);
      std::vector<size_t> ss_ptr(n_rows + 1, 0); // sum |S_i|^2 exceeds 32 bits before nnzb(F) does
      {
        size_t nnz_l_total = 0;
        for (index_t i = 0; i < n_rows; i++)
          nnz_l_total += (size_t)s_size[i] + 1;
        if (nnz_l_total > (size_t)std::numeric_limits<index_t>::max())
        {
          printf("FSAI<%d>: nnzb(F_L) = %zu exceeds the index range\n", N, nnz_l_total);
          return -1;
        }
      }
      for (index_t i = 0; i < n_rows; i++)
      {
        fl_rows_ptr[i + 1] = fl_rows_ptr[i] + s_size[i] + 1;
        ss_ptr[i + 1] = ss_ptr[i] + (size_t)s_size[i] * s_size[i];
      }
      nnz_l = fl_rows_ptr[n_rows];
      nss = ss_ptr[n_rows];
      fl_cols_ind.assign(nnz_l, 0);
      std::vector<index_t> ss_map(nss, -1), is_map(nnz_l, -1), si_map(nnz_l, -1), fu_slot(nnz_l, -1);
      fu_rows_ptr.assign(n_rows + 1, 0);
      for (index_t i = 0; i < n_rows; i++)
      {
        const int s = s_size[i];
        index_t *Si = fl_cols_ind.data() + fl_rows_ptr[i];
        int a = 0;
        for (const index_t *q = row_begin(i); a < s; q++)
          Si[a++] = *q; // the first s entries are < i (rows are sorted ascending)
        Si[s] = i;
        for (int aa = 0; aa < s; aa++)
        {
          is_map[fl_rows_ptr[i] + aa] = look.find(i, Si[aa]);
          si_map[fl_rows_ptr[i] + aa] = look.find(Si[aa], i);
          fu_rows_ptr[Si[aa] + 1]++;
          for (int b = 0; b < s; b++)
            ss_map[ss_ptr[i] + aa * s + b] = look.find(Si[aa], Si[b]);
        }
      }
      for (index_t i = 0; i < n_rows; i++)
        fu_rows_ptr[i + 1] += fu_rows_ptr[i] + 1; // + diagonal
      nnz_u = fu_rows_ptr[n_rows];
      fu_cols_ind.assign(nnz_u, 0);
      {
        std::vector<index_t> cur(n_rows);
        for (index_t j = 0; j < n_rows; j++)
        {
          fu_cols_ind[fu_rows_ptr[j]] = j;
          cur[j] = fu_rows_ptr[j] + 1;
        }
        for (index_t i = 0; i < n_rows; i++) // ascending i -> ascending columns within each F_U row
          for (index_t k = fl_rows_ptr[i]; k < fl_rows_ptr[i + 1] - 1; k++)
          {
            const index_t j = fl_cols_ind[k];
            fu_slot[k] = cur[j];
            fu_cols_ind[cur[j]++] = i;
          }
      }
      if (nnz_l != nnz_u)
      {
        printf("FSAI<%d>: internal error, nnzb(F_L)=%d != nnzb(F_U)=%d\n", N, (int)nnz_l, (int)nnz_u);
        return -1;
      }

      // --- device mirrors
      auto up = [&](auto *&dst, const auto &src) -> int
      {
        using TT = typename std::remove_reference<decltype(src)>::type::value_type;
        const size_t n = src.size();
        FSAI_CUDA_TRY(cudaMalloc((void **)&dst, sizeof(TT) * std::max<size_t>(n, 1)));
        if (n)
          FSAI_CUDA_TRY(cudaMemcpy(dst, src.data(), sizeof(TT) * n, cudaMemcpyHostToDevice));
        return 0;
      };
      if (up(fl_rows_ptr_d, fl_rows_ptr) || up(fl_cols_ind_d, fl_cols_ind) || up(fu_rows_ptr_d, fu_rows_ptr)
        || up(fu_cols_ind_d, fu_cols_ind) || up(ss_ptr_d, ss_ptr) || up(ss_map_d, ss_map) || up(is_map_d, is_map)
        || up(si_map_d, si_map) || up(fu_slot_d, fu_slot))
        return -1;
      FSAI_CUDA_TRY(cudaMalloc((void **)&fl_values_d, sizeof(mat_float) * (size_t)nnz_l * N * N));
      FSAI_CUDA_TRY(cudaMalloc((void **)&fu_values_d, sizeof(mat_float) * (size_t)nnz_u * N * N));
      FSAI_CUDA_TRY(cudaMalloc((void **)&tmp_d, sizeof(mat_float) * (size_t)n_rows * N));
      FSAI_CUDA_TRY(cudaMalloc((void **)&diag_norm_d, sizeof(mat_float) * (size_t)n_rows));
      FSAI_CUDA_TRY(cudaMalloc((void **)&counters_d, sizeof(int) * 2));
      FSAI_CUDA_TRY(cudaMemset(counters_d, 0, sizeof(int) * 2));
      FSAI_CUDA_TRY(cudaMallocHost((void **)&counters_h, sizeof(int) * 2));
      counters_h[0] = counters_h[1] = 0;
      FSAI_CUDA_TRY(cudaEventCreateWithFlags(&counters_ev, cudaEventDisableTiming));
      counters_pending = false;
      n_setups = n_setups_polled = n_setups_with_fallback = 0;

      // --- setup-kernel launch configuration: a warp per row for small local
      // systems (s_max * N <= 16), 64 threads otherwise
      setup_threads = s_max * N <= 16 ? 32 : 64;
      setup_shmem = fsai_shmem_bytes<N>(std::max(s_max, 1), setup_threads);
      if (setup_shmem > FSAI_SHMEM_DEFAULT)
        FSAI_CUDA_TRY(cudaFuncSetAttribute(fsai_setup_kernel<N>, cudaFuncAttributeMaxDynamicSharedMemorySize,
          (int)setup_shmem));

      char hub_policy[64];
      if (hub_degree_set > 0)
        snprintf(hub_policy, sizeof(hub_policy), "given");
      else
        snprintf(hub_policy, sizeof(hub_policy), "derived from degree p95 = %d", hub_p95);
      printf("FSAI<%d>: %d rows, nnzb(A)=%d, pattern power %d, hub degree > %d (%s, %d hubs), cap %d (%s), "
             "max |S_i| %d (local system %d x %d, %zu B shared, limit %zu B), nnzb(F_L)+nnzb(F_U)=%d (x%.2f nnzb(A)), "
             "identity-fallback rows: %d over cap, %d over shared-memory budget, filter %g, pivot tol %g (column-relative), "
             "cond max %g, setup block %d threads\n",
        N, (int)n_rows, (int)n_nnz, power, hub_degree, hub_policy, n_hub, cap_used,
        cap_degenerate ? "derived, degenerate" : "derived",
        s_max, s_max * N, s_max * N, setup_shmem, shmem_limit, (int)(nnz_l + nnz_u), (double)(nnz_l + nnz_u) / std::max(n_nnz, 1),
        n_fallback_cap, n_fallback_shmem, filter_tol, FSAI_PIVOT_REL, FSAI_COND_MAX, setup_threads);
      if (cap_degenerate)
        printf("FSAI<%d>: warning: every row with a non-empty S_i is a hub (degree > %d); cap set to %d instead of 0 "
               "(which would reduce the stage to block Jacobi); pass an explicit hub_degree\n",
          N, hub_degree, cap_used);
      if ((n_fallback_cap + n_fallback_shmem) * 50 > n_rows)
        printf("FSAI<%d>: warning: %d of %d rows (%.1f%%) use identity factor rows (block Jacobi on those rows)\n",
          N, n_fallback_cap + n_fallback_shmem, (int)n_rows, 100.0 * (n_fallback_cap + n_fallback_shmem) / std::max<int>(n_rows, 1));
      if (verbose && !fallback_rows_h.empty())
      {
        printf("FSAI<%d>: fallback rows:", N);
        for (size_t k = 0; k < fallback_rows_h.size() && k < 64; k++)
          printf(" %d", (int)fallback_rows_h[k]);
        printf("%s\n", fallback_rows_h.size() > 64 ? " ..." : "");
      }
      fflush(stdout); // the engine's C stdout is a fully buffered file under redirect_darts_output
      return 0;
    }

    template <uint8_t N_BLOCK_SIZE>
    int linsolv_fsai_gpu<N_BLOCK_SIZE>::setup(opendarts::linear_solvers::csr_matrix_base *A)
    {
      constexpr int N = N_BLOCK_SIZE;
      // the node stops on every return, the error returns of FSAI_CUDA_TRY included
      using timer_ptr_t = decltype(this->timer_setup);
      struct timer_scope
      {
        timer_ptr_t node;
        ~timer_scope() { if (node) node->stop(); }
      } timer{this->timer_setup ? &this->timer_setup->node["FSAI"] : nullptr};
      if (timer.node)
        timer.node->start();
      A_saved = A;
      const index_t *diag_ind_d = A->get_diag_ind_d();
      const mat_float *values_d = A->get_values_d();

      if (filter_tol > 0)
      {
        const index_t grid = (n_rows + FSAI_APPLY_THREADS - 1) / FSAI_APPLY_THREADS;
        fsai_diag_norm_kernel<N><<<grid, FSAI_APPLY_THREADS>>>(n_rows, diag_ind_d, values_d, diag_norm_d);
        FSAI_CUDA_TRY(cudaGetLastError());
      }
      // counters of the previous setup (non-blocking: the CPR overlaps this setup with the AMGX one)
      if (poll_counters(false))
        return -1;
      FSAI_CUDA_TRY(cudaMemsetAsync(counters_d, 0, sizeof(int) * 2));
      fsai_setup_kernel<N><<<n_rows, setup_threads, setup_shmem>>>(diag_ind_d, values_d,
        fl_rows_ptr_d, fl_cols_ind_d, ss_ptr_d, ss_map_d, is_map_d, si_map_d, fu_slot_d, fu_rows_ptr_d,
        diag_norm_d, (mat_float)filter_tol, (mat_float)FSAI_PIVOT_REL, std::max(s_max, 1), fl_values_d, fu_values_d, counters_d);
      FSAI_CUDA_TRY(cudaGetLastError());
      FSAI_CUDA_TRY(cudaMemcpyAsync(counters_h, counters_d, sizeof(int) * 2, cudaMemcpyDeviceToHost, 0));
      FSAI_CUDA_TRY(cudaEventRecord(counters_ev, 0));
      counters_pending = true;
      n_setups++;
      // first setup (and every setup when verbose): synchronous, unconditional report
      if ((n_setups == 1 || verbose) && poll_counters(true))
        return -1;
      return 0;
    }

    template <uint8_t N_BLOCK_SIZE>
    int linsolv_fsai_gpu<N_BLOCK_SIZE>::poll_counters(bool block)
    {
      constexpr int N = N_BLOCK_SIZE;
      if (!counters_pending)
        return 0;
      if (block)
        FSAI_CUDA_TRY(cudaEventSynchronize(counters_ev));
      else
      {
        const cudaError_t q = cudaEventQuery(counters_ev);
        if (q == cudaErrorNotReady)
          return 0;
        FSAI_CUDA_TRY(q);
      }
      counters_pending = false;
      n_fallback_num_lu = counters_h[0];
      n_fallback_num_d = counters_h[1];
      const bool any = n_fallback_num_lu > 0 || n_fallback_num_d > 0;
      if (any)
        n_setups_with_fallback++;
      if (n_setups_polled == 0 || (any && (!printed_num_fallback || verbose)))
      {
        printf("FSAI<%d>: setup %d: numerical identity fallback on %d rows with a singular local system, %d with a "
               "singular D_i%s\n", N, n_setups, n_fallback_num_lu, n_fallback_num_d,
          n_setups_polled == 0 ? " (first setup, always reported)" : (verbose ? "" : " (reported once)"));
        fflush(stdout);
        if (any)
          printed_num_fallback = true;
      }
      n_setups_polled++;
      return 0;
    }

    template <uint8_t N_BLOCK_SIZE>
    int linsolv_fsai_gpu<N_BLOCK_SIZE>::solve(opendarts::config::mat_float *B, opendarts::config::mat_float *X)
    {
      constexpr int N = N_BLOCK_SIZE;
      if (this->timer_solve)
        this->timer_solve->node["FSAI"].start();
      // X = F_U (D^-1 F_L B): both products overwrite their output, X is fully overwritten.
      const size_t n = (size_t)n_rows * N;
      const index_t grid = (index_t)((n + FSAI_APPLY_THREADS - 1) / FSAI_APPLY_THREADS);
      fsai_bsrmv_kernel<N><<<grid, FSAI_APPLY_THREADS>>>(n_rows, fl_rows_ptr_d, fl_cols_ind_d, fl_values_d, B, tmp_d);
      FSAI_CUDA_TRY(cudaGetLastError());
      fsai_bsrmv_kernel<N><<<grid, FSAI_APPLY_THREADS>>>(n_rows, fu_rows_ptr_d, fu_cols_ind_d, fu_values_d, tmp_d, X);
      FSAI_CUDA_TRY(cudaGetLastError());
      if (this->timer_solve)
        this->timer_solve->node["FSAI"].stop();
      return 0;
    }

    template <uint8_t N_BLOCK_SIZE>
    int linsolv_fsai_gpu<N_BLOCK_SIZE>::solve_transposed(opendarts::config::mat_float * /*B*/,
      opendarts::config::mat_float * /*X*/)
    {
      // X = F_L^T D^-T F_U^T B would need the transposed factor structures; not
      // needed by the forward chain. Unsupported (same status as linsolv_mcsgs).
      return -1;
    }

#undef FSAI_CUDA_TRY

    // Explicit template instantiations -- generated by CMake's
    // od_emit_template_instantiations(); see linear_solvers/src/CMakeLists.txt.
#include "linsolv_fsai_gpu_instantiations.inc"
  } // namespace linear_solvers
} // namespace opendarts

#endif // WITH_GPU
