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

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <cstring>
#include <vector>

#include <cuda_runtime.h>

#include "linsolv_cpr_gpu.hpp"
#include "csr_matrix.hpp"
#include "linear_solvers_data_types.hpp"

// Active code path: accurate block inversion. The PRESSURE_EQUATION_SUM and
// SATURATION_EQUATIONS_START_FIRST variants are kept (via #ifdef) for parity
// with the reference source but are not enabled.
#define ACCURATE_INVERSION

namespace opendarts
{
  namespace linear_solvers
  {
    using opendarts::config::index_t;
    typedef opendarts::config::mat_float value_t;

    // Linear-solve counter, kept for parity with the reference source.
    static int lin_it = 0;

    // DARTS_CPR_DUMP_DIR=<dir> writes, once per setup, the coarse pressure
    // system CPR actually hands AMG:
    //   <dir>/cpr_Ap_<k>.csr   the scalar pressure matrix A_p
    //   <dir>/cpr_w_<k>.vec    the True-IMPES weights D_ps * inv(D_ss), row major
    //   <dir>/cpr_mults_<k>.vec the per-row multiplier applied to A_p and to the
    //                           restricted residual
    // The engine's own print_linear_system dumps the BLOCK Jacobian, which says
    // nothing about the operator the preconditioner is built from -- and that
    // operator is where CPR's behaviour is decided.
    static const char *cpr_dump_dir = std::getenv("DARTS_CPR_DUMP_DIR");

    // In-place block inversion (ADGPRS routine): inverts the n_block_size x
    // n_block_size dense block D with full pivoting. Returns false on a
    // singular block. is/js point at a 2*n_block_size scratch array.
    template <uint8_t n_block_size>
    __device__ bool calcDinv_Opt_obls(double *D, int ldd, int *is)
    {
      int i, j, k;
      double d, p;
      double *D_l, *D_u, *D_v;
      double *D_kldd = D;

      int *const js = is + n_block_size; // is[n]: first scratch half; js[n]: second half

      for (k = 0; k < n_block_size; k++)
      {
        // --- choose the diagonal term ---
        d = 0.0;
        for (i = k; i < n_block_size; i++)
        {
          for (j = k, D_l = D + (i * ldd + k); j < n_block_size; j++, ++D_l)
          {
            p = fabs(*D_l);
            if (p > d)
            {
              d = p;
              is[k] = i;
              js[k] = j;
            }
          }
        }

        if (d + 1.0 == 1.0)
        { // singularity is encountered
          printf("CPR error: Matrix D can't be inversed\n");
          return false;
        }

        // --- start forward elimination ---
        if (is[k] != k)
        {
          for (j = 0, D_u = D_kldd, D_v = D + is[k] * ldd; j < n_block_size; j++, ++D_u, ++D_v)
          {
            p = *D_u;
            *D_u = *D_v;
            *D_v = p;
          }
        }

        if (js[k] != k)
        {
          for (i = 0, D_u = D + k, D_v = D + js[k]; i < n_block_size; i++, D_u += ldd, D_v += ldd)
          {
            p = *D_u;
            *D_u = *D_v;
            *D_v = p;
          }
        }

        D_l = D_kldd + k;
        *D_l = 1.0 / *D_l;

        for (j = 0; j < n_block_size; j++)
          if (j != k)
            D_kldd[j] *= *D_l;

        for (i = 0, D_u = D; i < n_block_size; i++, D_u += ldd)
        {
          if (i != k)
          {
            for (j = 0; j < n_block_size; j++)
            {
              if (j != k)
                D_u[j] -= D_u[k] * D_kldd[j];
            }
          }
        }

        for (i = 0, D_u = D + k; i < n_block_size; i++, D_u += ldd)
          if (i != k)
            *D_u *= -(*D_l);

        D_kldd += ldd; // equivalent to k*ldd when k++
      }

      // --- do backward elimination ---
      for (k = n_block_size - 1; k >= 0; k--)
      {
        if (js[k] != k)
        {
          for (j = 0, D_u = D + k * ldd, D_v = D + js[k] * ldd; j < n_block_size; j++, ++D_u, ++D_v)
          {
            p = *D_u;
            *D_u = *D_v;
            *D_v = p;
          }
        }

        if (is[k] != k)
        {
          for (i = 0, D_u = D + k, D_v = D + is[k]; i < n_block_size; i++, D_u += ldd, D_v += ldd)
          {
            p = *D_u;
            *D_u = *D_v;
            *D_v = p;
          }
        }
      }
      return true; // inversion succeeds
    }

    // CPR setup kernel: builds the reduced pressure matrix values (p_vals) and
    // the D_ps * inv(D_ss) constraint. This variant assumes the diagonal block
    // is stored first in each row.
    template <uint8_t n_block_size>
    __global__ void cpr_setup_kernel(index_t n_rows, index_t *rows, index_t *diags, index_t *block_p_col_ptr,
      index_t *block_p_jac_idx, value_t *vals, value_t *p_vals,
      value_t *D_ps_ss, value_t *rhs_mults, index_t *inverse_fail_counter, int normalize_rows,
      value_t *diag_acc = 0)
    {
      index_t i = threadIdx.x + blockIdx.x * blockDim.x;

      if (i >= n_rows)
        return;

      value_t colsum_block[(n_block_size) * (n_block_size - 1)];

#ifdef ACCURATE_INVERSION
      int inv_wrkspc[2 * (n_block_size - 1)];
      value_t tmp_val;
#endif

      // 1. Work out diagonal: colsum + D_sp * inv(D_ss) -> D_spss
      // Make the last equation the "pressure" so D_ss has a non-zero diagonal.
#ifdef SATURATION_EQUATIONS_START_FIRST
      value_t *D_ss = colsum_block;
      value_t *D_ps = colsum_block + (n_block_size - 1) * (n_block_size - 1);
#else
      value_t *D_ps = colsum_block;
      value_t *D_ss = colsum_block + (n_block_size - 1);
#endif

      index_t j1 = rows[i];
      index_t j2 = rows[i + 1];
      index_t jd = diags[i];

      // colsum into the work block, initialised with the diagonal values
      for (int v = 1; v < n_block_size; ++v)
        for (int e = 0; e < n_block_size; ++e)
        {
          colsum_block[e * (n_block_size - 1) + v - 1] = vals[jd * n_block_size * n_block_size + e * n_block_size + v];
        }

      // add up all column off-diagonal non-pressure derivatives: the blocks (j, i), j != i
      for (index_t k = block_p_col_ptr[i]; k < block_p_col_ptr[i + 1]; ++k)
      {
        index_t jo = block_p_jac_idx[k];
        for (int v = 1; v < n_block_size; ++v)
          for (int e = 0; e < n_block_size; ++e)
          {
            colsum_block[e * (n_block_size - 1) + v - 1] += vals[jo + e * n_block_size + v];
          }
      }

      if (diag_acc)
      {
        index_t jda = i * n_block_size * n_block_size;
        for (int e = 0; e < n_block_size; ++e)
        {
          diag_acc[jda + e * n_block_size] = vals[jd * n_block_size * n_block_size + e * n_block_size];
        }
        for (int v = 1; v < n_block_size; ++v)
        {
          for (int e = 0; e < n_block_size; ++e)
          {
            diag_acc[jda + e * n_block_size + v] = colsum_block[e * (n_block_size - 1) + v - 1];
          }
        }
      }

#ifdef PRESSURE_EQUATION_SUM
      for (int e = 0; e < n_block_size - 1; ++e)
      {
        for (int v = 0; v < n_block_size - 1; ++v)
        {
          D_ps[v] += colsum_block[e * (n_block_size - 1) + v];
        }
      }
#endif

      // Now calculate D_ps = D_ps * inv(D_ss).
#ifdef ACCURATE_INVERSION
      // transpose D_ss to make it column-major
      for (int e = 0; e < (n_block_size - 1); ++e)
      {
        for (int v = e; v < (n_block_size - 1); ++v)
        {
          if (e != v)
          {
            tmp_val = D_ss[v + e * (n_block_size - 1)];
            D_ss[v + e * (n_block_size - 1)] = D_ss[e + v * (n_block_size - 1)];
            D_ss[e + v * (n_block_size - 1)] = tmp_val;
          }
        }
      }
      if (!calcDinv_Opt_obls<n_block_size - 1>(D_ss, n_block_size - 1, inv_wrkspc))
      {
        atomicAdd(inverse_fail_counter, 1);
        return;
      }

      // finally calc D_ps = D_ps * inv(D_ss)
      for (int e = 0; e < (n_block_size - 1); ++e)
        for (int v = 0; v < (n_block_size - 1); ++v)
          D_ps_ss[i * (n_block_size - 1) + e] += D_ps[v] * D_ss[e * (n_block_size - 1) + v];
#endif

      // 2. Calculate pressure values A_pp -= A_sp * (D_ps * inv(D_ss)).
      // The diagonal block must be placed first for the default AMG solver.
      j1 = rows[i];
      j2 = rows[i + 1];
      jd = diags[i];

      // lower triangle
      for (index_t j = j1; j < jd; ++j)
      {
#if defined(SATURATION_EQUATIONS_START_FIRST) || defined(PRESSURE_EQUATION_SUM)
        p_vals[j + 1] = vals[j * n_block_size * n_block_size + n_block_size * (n_block_size - 1)];
#else
        p_vals[j + 1] = vals[j * n_block_size * n_block_size];
#endif
#ifdef PRESSURE_EQUATION_SUM
        for (int e = 0; e < n_block_size - 1; ++e)
        {
          p_vals[j + 1] += vals[j * n_block_size * n_block_size + n_block_size * e];
        }
#endif
        for (int e = 0; e < (n_block_size - 1); ++e)
        {
#ifdef SATURATION_EQUATIONS_START_FIRST
          p_vals[j + 1] -= vals[j * n_block_size * n_block_size + n_block_size * e] * D_ps_ss[i * (n_block_size - 1) + e];
#else
          p_vals[j + 1] -= vals[j * n_block_size * n_block_size + n_block_size * (e + 1)] * D_ps_ss[i * (n_block_size - 1) + e];
#endif
        }
      }
      // diagonal
#if defined(SATURATION_EQUATIONS_START_FIRST) || defined(PRESSURE_EQUATION_SUM)
      p_vals[j1] = vals[jd * n_block_size * n_block_size + n_block_size * (n_block_size - 1)];
#else
      p_vals[j1] = vals[jd * n_block_size * n_block_size];
#endif
#ifdef PRESSURE_EQUATION_SUM
      for (int e = 0; e < n_block_size - 1; ++e)
      {
        p_vals[j1] += vals[jd * n_block_size * n_block_size + n_block_size * e];
      }
#endif
      for (int e = 0; e < (n_block_size - 1); ++e)
      {
#ifdef SATURATION_EQUATIONS_START_FIRST
        p_vals[j1] -= vals[jd * n_block_size * n_block_size + n_block_size * e] * D_ps_ss[i * (n_block_size - 1) + e];
#else
        p_vals[j1] -= vals[jd * n_block_size * n_block_size + n_block_size * (e + 1)] * D_ps_ss[i * (n_block_size - 1) + e];
#endif
      }

      // upper triangle
      for (index_t j = jd + 1; j < j2; ++j)
      {
#if defined(SATURATION_EQUATIONS_START_FIRST) || defined(PRESSURE_EQUATION_SUM)
        p_vals[j] = vals[j * n_block_size * n_block_size + n_block_size * (n_block_size - 1)];
#else
        p_vals[j] = vals[j * n_block_size * n_block_size];
#endif
#ifdef PRESSURE_EQUATION_SUM
        for (int e = 0; e < n_block_size - 1; ++e)
        {
          p_vals[j] += vals[j * n_block_size * n_block_size + n_block_size * e];
        }
#endif
        for (int e = 0; e < (n_block_size - 1); ++e)
        {
#ifdef SATURATION_EQUATIONS_START_FIRST
          p_vals[j] -= vals[j * n_block_size * n_block_size + n_block_size * e] * D_ps_ss[i * (n_block_size - 1) + e];
#else
          p_vals[j] -= vals[j * n_block_size * n_block_size + n_block_size * (e + 1)] * D_ps_ss[i * (n_block_size - 1) + e];
#endif
        }
      }
      // No dominance guard here: this diagonal-first kernel stores the row as
      // {diagonal, off-diagonals} rather than in column order, and it is
      // unreachable in the open-source build (init() forces
      // p_solver_requires_diag_first = 0), so the guard would be untestable.
      // See cpr_setup_kernel_no_first_diag for it.
      //
      // See linsolv_cpr_gpu.hpp (normalize_pressure_rows): sign only by
      // default; full diagonal normalisation only where an upstream transform
      // has given the rows an arbitrary scale to divide back out.
      const value_t pressure_diagonal = p_vals[j1];
      value_t row_scale = pressure_diagonal < 0 ? -1 : 1;
      if (normalize_rows && pressure_diagonal != 0)
      {
        const value_t inv = 1 / pressure_diagonal;
        // reject a scale that would overflow the row rather than the scale
        // itself: |1/d| can be finite while |a_ij / d| is not.
        value_t row_max = 0;
        for (index_t entry = j1; entry < j2; ++entry)
          row_max = fmax(row_max, fabs(p_vals[entry]));
        if (isfinite(inv) && isfinite(row_max * inv))
          row_scale = inv;
      }
      rhs_mults[i] = row_scale;
      for (index_t entry = j1; entry < j2; ++entry)
        p_vals[entry] *= row_scale;
    }

    // CPR setup kernel variant that does not assume a diagonal-first layout.
    template <uint8_t n_block_size>
    __global__ void cpr_setup_kernel_no_first_diag(index_t n_rows, index_t *rows, index_t *diags,
      index_t *block_p_col_ptr, index_t *block_p_jac_idx, const value_t *w_vals, const index_t *w_diags,
      value_t *vals, value_t *p_vals,
      value_t *D_ps_ss, value_t *rhs_mults, index_t *inverse_fail_counter, int normalize_rows,
      value_t *diag_acc = 0)
    {
      index_t i = threadIdx.x + blockIdx.x * blockDim.x;

      if (i >= n_rows)
        return;

      value_t colsum_block[(n_block_size) * (n_block_size - 1)];

#ifdef ACCURATE_INVERSION
      int inv_wrkspc[2 * (n_block_size - 1)];
      value_t tmp_val;
#endif

#ifdef SATURATION_EQUATIONS_START_FIRST
      value_t *D_ss = colsum_block;
      value_t *D_ps = colsum_block + (n_block_size - 1) * (n_block_size - 1);
#else
      value_t *D_ps = colsum_block;
      value_t *D_ss = colsum_block + (n_block_size - 1);
#endif

      index_t j1 = rows[i];
      index_t j2 = rows[i + 1];
      index_t jd = diags[i];

      for (int v = 1; v < n_block_size; ++v)
        for (int e = 0; e < n_block_size; ++e)
        {
          colsum_block[e * (n_block_size - 1) + v - 1] = w_vals[w_diags[i] * n_block_size * n_block_size + e * n_block_size + v];
        }

      // the blocks (j, i), j != i, of column i
      for (index_t k = block_p_col_ptr[i]; k < block_p_col_ptr[i + 1]; ++k)
      {
        index_t jo = block_p_jac_idx[k];
        for (int v = 1; v < n_block_size; ++v)
          for (int e = 0; e < n_block_size; ++e)
          {
            colsum_block[e * (n_block_size - 1) + v - 1] += w_vals[jo + e * n_block_size + v];
          }
      }

      if (diag_acc)
      {
        index_t jda = i * n_block_size * n_block_size;
        for (int e = 0; e < n_block_size; ++e)
        {
          diag_acc[jda + e * n_block_size] = vals[jd * n_block_size * n_block_size + e * n_block_size];
        }
        for (int v = 1; v < n_block_size; ++v)
        {
          for (int e = 0; e < n_block_size; ++e)
          {
            diag_acc[jda + e * n_block_size + v] = colsum_block[e * (n_block_size - 1) + v - 1];
          }
        }
      }

#ifdef PRESSURE_EQUATION_SUM
      for (int e = 0; e < n_block_size - 1; ++e)
      {
        for (int v = 0; v < n_block_size - 1; ++v)
        {
          D_ps[v] += colsum_block[e * (n_block_size - 1) + v];
        }
      }
#endif

#ifdef ACCURATE_INVERSION
      for (int e = 0; e < (n_block_size - 1); ++e)
      {
        for (int v = e; v < (n_block_size - 1); ++v)
        {
          if (e != v)
          {
            tmp_val = D_ss[v + e * (n_block_size - 1)];
            D_ss[v + e * (n_block_size - 1)] = D_ss[e + v * (n_block_size - 1)];
            D_ss[e + v * (n_block_size - 1)] = tmp_val;
          }
        }
      }
      if (!calcDinv_Opt_obls<n_block_size - 1>(D_ss, n_block_size - 1, inv_wrkspc))
      {
        atomicAdd(inverse_fail_counter, 1);
        return;
      }

      for (int e = 0; e < (n_block_size - 1); ++e)
        for (int v = 0; v < (n_block_size - 1); ++v)
          D_ps_ss[i * (n_block_size - 1) + e] += D_ps[v] * D_ss[e * (n_block_size - 1) + v];
#endif

      j1 = rows[i];
      j2 = rows[i + 1];
      jd = diags[i];

      // lower triangle
      for (index_t j = j1; j < jd; ++j)
      {
#if defined(SATURATION_EQUATIONS_START_FIRST) || defined(PRESSURE_EQUATION_SUM)
        p_vals[j] = vals[j * n_block_size * n_block_size + n_block_size * (n_block_size - 1)];
#else
        p_vals[j] = vals[j * n_block_size * n_block_size];
#endif
#ifdef PRESSURE_EQUATION_SUM
        for (int e = 0; e < n_block_size - 1; ++e)
        {
          p_vals[j] += vals[j * n_block_size * n_block_size + n_block_size * e];
        }
#endif
        for (int e = 0; e < (n_block_size - 1); ++e)
        {
#ifdef SATURATION_EQUATIONS_START_FIRST
          p_vals[j] -= vals[j * n_block_size * n_block_size + n_block_size * e] * D_ps_ss[i * (n_block_size - 1) + e];
#else
          p_vals[j] -= vals[j * n_block_size * n_block_size + n_block_size * (e + 1)] * D_ps_ss[i * (n_block_size - 1) + e];
#endif
        }
      }
      // diagonal
#if defined(SATURATION_EQUATIONS_START_FIRST) || defined(PRESSURE_EQUATION_SUM)
      p_vals[jd] = vals[jd * n_block_size * n_block_size + n_block_size * (n_block_size - 1)];
#else
      p_vals[jd] = vals[jd * n_block_size * n_block_size];
#endif
#ifdef PRESSURE_EQUATION_SUM
      for (int e = 0; e < n_block_size - 1; ++e)
      {
        p_vals[jd] += vals[jd * n_block_size * n_block_size + n_block_size * e];
      }
#endif
      for (int e = 0; e < (n_block_size - 1); ++e)
      {
#ifdef SATURATION_EQUATIONS_START_FIRST
        p_vals[jd] -= vals[jd * n_block_size * n_block_size + n_block_size * e] * D_ps_ss[i * (n_block_size - 1) + e];
#else
        p_vals[jd] -= vals[jd * n_block_size * n_block_size + n_block_size * (e + 1)] * D_ps_ss[i * (n_block_size - 1) + e];
#endif
      }

      // upper triangle
      for (index_t j = jd + 1; j < j2; ++j)
      {
#if defined(SATURATION_EQUATIONS_START_FIRST) || defined(PRESSURE_EQUATION_SUM)
        p_vals[j] = vals[j * n_block_size * n_block_size + n_block_size * (n_block_size - 1)];
#else
        p_vals[j] = vals[j * n_block_size * n_block_size];
#endif
#ifdef PRESSURE_EQUATION_SUM
        for (int e = 0; e < n_block_size - 1; ++e)
        {
          p_vals[j] += vals[j * n_block_size * n_block_size + n_block_size * e];
        }
#endif
        for (int e = 0; e < (n_block_size - 1); ++e)
        {
#ifdef SATURATION_EQUATIONS_START_FIRST
          p_vals[j] -= vals[j * n_block_size * n_block_size + n_block_size * e] * D_ps_ss[i * (n_block_size - 1) + e];
#else
          p_vals[j] -= vals[j * n_block_size * n_block_size + n_block_size * (e + 1)] * D_ps_ss[i * (n_block_size - 1) + e];
#endif
        }
      }
      // See linsolv_cpr_gpu.hpp (normalize_pressure_rows): sign only by
      // default; full diagonal normalisation only where an upstream transform
      // has given the rows an arbitrary scale to divide back out.
      const value_t pressure_diagonal = p_vals[jd];
      value_t row_scale = pressure_diagonal < 0 ? -1 : 1;
      if (normalize_rows && pressure_diagonal != 0)
      {
        const value_t inv = 1 / pressure_diagonal;
        // reject a scale that would overflow the row rather than the scale
        // itself: |1/d| can be finite while |a_ij / d| is not.
        value_t row_max = 0;
        for (index_t entry = j1; entry < j2; ++entry)
          row_max = fmax(row_max, fabs(p_vals[entry]));
        if (isfinite(inv) && isfinite(row_max * inv))
          row_scale = inv;
      }
      rhs_mults[i] = row_scale;
      for (index_t entry = j1; entry < j2; ++entry)
        p_vals[entry] *= row_scale;
    }

    // Restrict the full RHS B to the pressure RHS P_B.
    template <uint8_t n_block_size>
    __global__ void cpr_solve_reduce_kernel(index_t n_rows, value_t *B, value_t *P_B,
      value_t *D_ps_ss, value_t *rhs_mults)
    {
      index_t i = threadIdx.x + blockIdx.x * blockDim.x;
      value_t P_B_local;

      if (i >= n_rows)
        return;

#if defined(SATURATION_EQUATIONS_START_FIRST) || defined(PRESSURE_EQUATION_SUM)
      P_B_local = B[i * n_block_size + (n_block_size - 1)];
#else
      P_B_local = B[i * n_block_size];
#endif

#ifdef PRESSURE_EQUATION_SUM
      for (int e = 0; e < n_block_size - 1; ++e)
      {
        P_B_local += B[i * n_block_size + e];
      }
#endif

      for (int e = 0; e < (n_block_size - 1); ++e)
      {
#ifdef SATURATION_EQUATIONS_START_FIRST
        P_B_local -= B[i * n_block_size + e] * D_ps_ss[i * (n_block_size - 1) + e];
#else
        P_B_local -= B[i * n_block_size + e + 1] * D_ps_ss[i * (n_block_size - 1) + e];
#endif
      }
      P_B_local *= rhs_mults[i];

      P_B[i] = P_B_local;
    }

    // Prolongate the pressure solution P_X into the pressure slot of X and
    // zero the remaining slots -- fused replacement for the former
    // cudaMemset(X) + pressure-slot scatter (halves the store traffic and
    // makes the stores fully coalesced).
    template <uint8_t n_block_size>
    __global__ void cpr_solve_prolongate_kernel(index_t n_rows, value_t *X, value_t *P_X)
    {
      index_t i = threadIdx.x + blockIdx.x * blockDim.x;

      if (i >= n_rows)
        return;

      const value_t p = P_X[i];
#pragma unroll
      for (uint8_t c = 1; c < n_block_size; c++)
        X[i * n_block_size + c] = 0;
      X[i * n_block_size] = p;
    }

    // Add the pressure solution P_X back into the pressure slot of X.
    template <uint8_t n_block_size>
    __global__ void cpr_solve_sum_up_kernel(index_t n_rows, value_t *X, value_t *P_X)
    {
      index_t i = threadIdx.x + blockIdx.x * blockDim.x;

      if (i >= n_rows)
        return;

      X[i * n_block_size] += P_X[i];
    }

    // ---- CPRA (transposed apply) kernels -----------------------------------

    // C^T restriction: the transpose of cpr_solve_prolongate_kernel's
    // pressure-slot injection is a plain pressure-slot extraction (no weights,
    // no row scales -- those belong to the transposed reduction, below).
    template <uint8_t n_block_size>
    __global__ void cpr_solve_restrict_t_kernel(index_t n_rows, value_t *B, value_t *P_B)
    {
      index_t i = threadIdx.x + blockIdx.x * blockDim.x;

      if (i >= n_rows)
        return;

      P_B[i] = B[i * n_block_size];
    }

    // W^T D_m prolongation: the transpose of cpr_solve_reduce_kernel's
    // weighted reduction R = D_m W. The stored P carries the row diagonal
    // normalisation D_m, so the true
    // (P_orig^T)^{-1} solution is D_m y for the y computed on the stored P^T;
    // the mults therefore multiply on the prolongation side. Mirrors the
    // reduce kernel's slot/macro structure exactly.
    template <uint8_t n_block_size>
    __global__ void cpr_solve_prolongate_t_kernel(index_t n_rows, value_t *X, value_t *P_X,
      value_t *D_ps_ss, value_t *rhs_mults)
    {
      index_t i = threadIdx.x + blockIdx.x * blockDim.x;

      if (i >= n_rows)
        return;

      const value_t val = rhs_mults[i] * P_X[i];

#if defined(SATURATION_EQUATIONS_START_FIRST) || defined(PRESSURE_EQUATION_SUM)
      X[i * n_block_size + (n_block_size - 1)] += val;
#else
      X[i * n_block_size] += val;
#endif

#ifdef PRESSURE_EQUATION_SUM
      for (int e = 0; e < n_block_size - 1; ++e)
      {
        X[i * n_block_size + e] += val;
      }
#endif

      for (int e = 0; e < (n_block_size - 1); ++e)
      {
#ifdef SATURATION_EQUATIONS_START_FIRST
        X[i * n_block_size + e] -= D_ps_ss[i * (n_block_size - 1) + e] * val;
#else
        X[i * n_block_size + e + 1] -= D_ps_ss[i * (n_block_size - 1) + e] * val;
#endif
      }
    }

    // Gather-transpose of the scalar pressure values: p_vals_t[j] =
    // p_vals[t_map[j]], with t_map built once on the host (structurally
    // symmetric pattern, so P^T shares P's rows/cols arrays).
    __global__ void cpr_transpose_p_vals_kernel(index_t n_nnz, const value_t *p_vals,
      const index_t *t_map, value_t *p_vals_t)
    {
      index_t j = threadIdx.x + blockIdx.x * blockDim.x;

      if (j >= n_nnz)
        return;

      p_vals_t[j] = p_vals[t_map[j]];
    }

    template <uint8_t n_block_size>
    linsolv_cpr_gpu<n_block_size>::linsolv_cpr_gpu()
    {
      opendarts::linear_solvers::linsolv_iface_bos<n_block_size>::solver = this;
      P = new opendarts::linear_solvers::csr_matrix<1>;

      A_base = nullptr;
      D_ps_ss = nullptr;
      block_p_col_ptr = nullptr;
      block_p_jac_idx = nullptr;
      inverse_fail_counter = nullptr;
      P_B = nullptr;
      P_X = nullptr;
      P_B_h = nullptr;
      P_X_h = nullptr;
      full_B = nullptr;
      rhs_mults = nullptr;
      p_vals = nullptr;
      diag_acc = nullptr;
      p_system_preconditioner = nullptr;
      full_system_preconditioner = nullptr;
      setup_block_size = solve_reduce_block_size = 0;
      solve_prolongate_block_size = solve_sum_up_block_size = 0;
      min_grid_size = grid_size = 0;
    }

    template <uint8_t n_block_size>
    linsolv_cpr_gpu<n_block_size>::~linsolv_cpr_gpu()
    {
      delete (P);
      delete (full_system_preconditioner);
      if (D_ps_ss)
      {
        cudaFree(D_ps_ss);
        cudaFree(P_B);
        cudaFree(P_X);
        cudaFree(full_B);
        cudaFree(rhs_mults);
        cudaFree(block_p_jac_idx);
        cudaFree(block_p_col_ptr);
        cudaFree(inverse_fail_counter);
        if (!p_solver_setup_gpu)
        {
          cudaFree(p_vals);
        }
      }
      // Host pressure buffers (new[]'d in init() when !p_solver_solve_gpu;
      // nullptr otherwise -- delete[] nullptr is a no-op).
      delete[] P_B_h;
      delete[] P_X_h;
      if (p_system_preconditioner)
        delete (p_system_preconditioner);
      // Transposed (CPRA) chain.
      if (t_map_d)
        cudaFree(t_map_d);
      delete P_T;
      if (p_system_preconditioner_t)
        delete p_system_preconditioner_t;
    }

    template <uint8_t n_block_size>
    void linsolv_cpr_gpu<n_block_size>::setup_kernel()
    {
    }

    template <uint8_t n_block_size>
    int linsolv_cpr_gpu<n_block_size>::init(opendarts::linear_solvers::csr_matrix_base *A,
      opendarts::config::index_t /*max_iters*/,
      opendarts::config::mat_float /*tolerance*/)
    {
      index_t n_rows = A->n_rows;
      const index_t n_nnz = A->n_non_zeros;

      // The pressure matrix repeats the reservoir matrix structure, block size 1.
      P->init(n_rows, n_rows, 1, n_nnz);
      P->type = opendarts::linear_solvers::MATRIX_TYPE_CSR;
      P->is_square = 1;

      std::memcpy(P->get_rows_ptr(), A->get_rows_ptr(), (n_rows + 1) * sizeof(index_t));
      std::memcpy(P->get_cols_ind(), A->get_cols_ind(), P->get_n_non_zeros() * sizeof(index_t));

      // The diagonal-first reordering (csr_matrix::set_diag_first) is not part
      // of the open-source csr_matrix; force the flag off and use the
      // non-diagonal-first kernel path.
      if (p_solver_requires_diag_first)
      {
        printf("CPR GPU: diagonal-first pressure solvers are not supported in the "
               "open-source build; falling back to the non-diagonal-first path\n");
        p_solver_requires_diag_first = 0;
      }
      std::memcpy(P->get_diag_ind(), A->get_diag_ind(), n_rows * sizeof(index_t));

      if (p_solver_setup_gpu && P->gpu_mode != 1)
      {
        // Allocate the pressure-matrix device mirror ONCE. The pressure
        // structure is fixed across re-inits (same Jacobian sparsity), so on a
        // repeated init() -- the adjoint backward driver re-inits its solver
        // chain once per gradient evaluation -- we reuse the existing device
        // storage rather than re-allocating it. This avoids both the leak
        // (csr_matrix::init_device has no re-init guard) and a dangling
        // reference (freeing buffers the pressure preconditioner still holds).
        // P->init() above only refreshes the HOST structure and leaves
        // gpu_mode set, so this guard fires exactly once. Values are refreshed
        // every setup() by the CPR setup kernel writing p_vals.
        P->init_device(n_rows, n_nnz);
        P->copy_struct_to_device();
      }

      // Free-before-realloc for the device work buffers (D_ps_ss non-null ==
      // this is a re-init). Includes inverse_fail_counter, the separately
      // allocated non-setup_gpu p_vals, and the host pressure buffers -- all
      // previously leaked on every re-init.
      if (D_ps_ss)
      {
        cudaFree(D_ps_ss);
        cudaFree(P_B);
        cudaFree(P_X);
        cudaFree(full_B);
        cudaFree(rhs_mults);
        cudaFree(block_p_jac_idx);
        cudaFree(block_p_col_ptr);
        cudaFree(inverse_fail_counter);
        if (!p_solver_setup_gpu)
          cudaFree(p_vals); // setup_gpu p_vals aliases P->values_d (freed above)
        delete[] P_B_h;
        delete[] P_X_h;
        P_B_h = nullptr;
        P_X_h = nullptr;
      }

      cudaError_t cudaStat;

      cudaStat = cudaMalloc((void **)&D_ps_ss, sizeof(value_t) * A->n_rows * (n_block_size - 1));
      if (cudaStat != cudaSuccess)
      {
        printf("Error! Can't allocate device memory in CPR\n");
        return -1;
      }
      cudaStat = cudaMalloc((void **)&P_B, sizeof(value_t) * A->n_rows);
      if (cudaStat != cudaSuccess)
      {
        printf("Error! Can't allocate device memory in CPR\n");
        return -1;
      }
      cudaStat = cudaMalloc((void **)&P_X, sizeof(value_t) * A->n_rows);
      if (cudaStat != cudaSuccess)
      {
        printf("Error! Can't allocate device memory in CPR\n");
        return -1;
      }
      cudaStat = cudaMalloc((void **)&full_B, sizeof(value_t) * A->n_rows * n_block_size);
      if (cudaStat != cudaSuccess)
      {
        printf("Error! Can't allocate device memory in CPR\n");
        return -1;
      }
      cudaStat = cudaMalloc((void **)&rhs_mults, sizeof(value_t) * A->n_rows);
      if (cudaStat != cudaSuccess)
      {
        printf("Error! Can't allocate device memory in CPR\n");
        return -1;
      }
      // the column sums are those of the reference matrix when one is set
      opendarts::linear_solvers::csr_matrix_base *W = reference ? reference : A;
      const index_t n_offdiag = W->n_non_zeros - n_rows;
      cudaStat = cudaMalloc((void **)&block_p_jac_idx, sizeof(index_t) * n_offdiag);
      if (cudaStat != cudaSuccess)
      {
        printf("Error! Can't allocate device memory in CPR\n");
        return -1;
      }
      cudaStat = cudaMalloc((void **)&block_p_col_ptr, sizeof(index_t) * (n_rows + 1));
      if (cudaStat != cudaSuccess)
      {
        printf("Error! Can't allocate device memory in CPR\n");
        return -1;
      }
      cudaStat = cudaMalloc((void **)&inverse_fail_counter, sizeof(index_t));
      if (cudaStat != cudaSuccess)
      {
        printf("Error! Can't allocate device memory in CPR\n");
        return -1;
      }

      // initialise the inverse-fail counter with 0
      int inverse_fail_counter_host = 0;
      cudaMemcpy(inverse_fail_counter, &inverse_fail_counter_host, sizeof(index_t), cudaMemcpyHostToDevice);

      diag_acc = 0;

      if (p_solver_setup_gpu)
      {
        p_vals = P->values_d;
      }
      else
      {
        cudaStat = cudaMalloc((void **)&p_vals, sizeof(value_t) * P->get_n_non_zeros());
        if (cudaStat != cudaSuccess)
        {
          printf("Error! Can't allocate device memory in CPR\n");
          return -1;
        }
      }

      if (!p_solver_solve_gpu)
      {
        P_B_h = new value_t[A->n_rows];
        P_X_h = new value_t[A->n_rows];
      }

      // Offsets of the off-diagonal blocks (j, i) of every column i, in ascending j, for the column sums of
      // the setup kernels. The Jacobian of a multi-point flux or of a WENO2 stencil need not be structurally
      // symmetric, so the column is collected from the rows that hold it rather than from row i.
      std::vector<index_t> block_p_col_ptr_h(n_rows + 1, 0);
      std::vector<index_t> block_p_jac_idx_h(n_offdiag);
      index_t *rows = W->get_rows_ptr();
      index_t *cols = W->get_cols_ind();
      for (index_t j = 0; j < n_rows; ++j)
        for (index_t k = rows[j]; k < rows[j + 1]; ++k)
          if (cols[k] != j)
            ++block_p_col_ptr_h[cols[k] + 1];
      for (index_t i = 0; i < n_rows; ++i)
        block_p_col_ptr_h[i + 1] += block_p_col_ptr_h[i];
      if (block_p_col_ptr_h[n_rows] != n_offdiag)
      {
        printf("Error! CPR GPU needs exactly one diagonal block in every row\n");
        return -1;
      }
      std::vector<index_t> next(block_p_col_ptr_h.begin(), block_p_col_ptr_h.end() - 1);
      for (index_t j = 0; j < n_rows; ++j)
        for (index_t k = rows[j]; k < rows[j + 1]; ++k)
          if (cols[k] != j)
            block_p_jac_idx_h[next[cols[k]]++] = k * n_block_size * n_block_size;

      cudaStat = cudaMemcpy(block_p_jac_idx, block_p_jac_idx_h.data(), sizeof(index_t) * n_offdiag,
        cudaMemcpyHostToDevice);
      if (cudaStat == cudaSuccess)
        cudaStat = cudaMemcpy(block_p_col_ptr, block_p_col_ptr_h.data(), sizeof(index_t) * (n_rows + 1),
          cudaMemcpyHostToDevice);
      if (cudaStat != cudaSuccess)
      {
        printf("Error! Can't copy memory to device\n");
        return -1;
      }

      // run a single cycle only -- tolerance is irrelevant for a preconditioner
      p_system_preconditioner->init(P, 1, 0);
      full_system_preconditioner->init(A, 1, 0);

      p_system_preconditioner->init_timer_nodes(&this->timer_setup->node["CPR"],
        &this->timer_solve->node["CPR"]);
      full_system_preconditioner->init_timer_nodes(&this->timer_setup->node["CPR"],
        &this->timer_solve->node["CPR"]);

      setup_block_size = 1024;
      solve_reduce_block_size = 1024;
      solve_prolongate_block_size = 1024;
      solve_sum_up_block_size = 1024;
      cudaOccupancyMaxPotentialBlockSize(&min_grid_size, &setup_block_size,
        cpr_setup_kernel<n_block_size>, 0, A->n_rows);
      printf("cpr_setup_kernel %d %d\n", min_grid_size, setup_block_size);
      cudaOccupancyMaxPotentialBlockSize(&min_grid_size, &solve_reduce_block_size,
        cpr_solve_reduce_kernel<n_block_size>, 0, A->n_rows);
      printf("cpr_solve_reduce_kernel %d %d\n", min_grid_size, solve_reduce_block_size);
      cudaOccupancyMaxPotentialBlockSize(&min_grid_size, &solve_prolongate_block_size,
        cpr_solve_prolongate_kernel<n_block_size>, 0, A->n_rows);
      printf("solve_prolongate_kernel %d %d\n", min_grid_size, solve_prolongate_block_size);
      cudaOccupancyMaxPotentialBlockSize(&min_grid_size, &solve_sum_up_block_size,
        cpr_solve_sum_up_kernel<n_block_size>, 0, A->n_rows);
      printf("solve_sum_up_kernel %d %d\n", min_grid_size, solve_sum_up_block_size);

      return 0;
    }

    template <uint8_t n_block_size>
    int linsolv_cpr_gpu<n_block_size>::setup(opendarts::linear_solvers::csr_matrix_base *A_)
    {
      cudaError_t cudaStat;

      this->timer_setup->node["CPR"].start();
      A_base = A_;

      // Polymorphic device-pointer access -- works with either the legacy
      // csr_matrix<N> or the unified block_csr_matrix. The previous code
      // static_cast'd to csr_matrix<n_block_size>*, which is UB when the
      // engine hands in a block_csr_matrix.
      index_t n_rows = A_->n_rows;
      index_t *rows = A_->get_rows_ptr_d();
      index_t *diags = A_->get_diag_ind_d();
      value_t *vals = A_->get_values_d();

#ifdef ACCURATE_INVERSION
      cudaMemset(D_ps_ss, 0, n_rows * (n_block_size - 1) * sizeof(value_t));
#endif

      int grid_size = (n_rows + setup_block_size - 1) / setup_block_size;

      if (p_solver_requires_diag_first)
      {
        cpr_setup_kernel<n_block_size><<<grid_size, setup_block_size>>>(n_rows, rows, diags,
          block_p_col_ptr, block_p_jac_idx, vals, p_vals, D_ps_ss, rhs_mults, inverse_fail_counter,
          normalize_pressure_rows);
      }
      else
      {
        cpr_setup_kernel_no_first_diag<n_block_size><<<grid_size, setup_block_size>>>(n_rows, rows,
          diags, block_p_col_ptr, block_p_jac_idx, reference ? reference->get_values_d() : vals,
          reference ? reference->get_diag_ind_d() : diags, vals, p_vals, D_ps_ss, rhs_mults,
          inverse_fail_counter, normalize_pressure_rows, diag_acc);
      }
      int inverse_fail_counter_host;
      cudaMemcpy(&inverse_fail_counter_host, inverse_fail_counter, sizeof(index_t), cudaMemcpyDeviceToHost);

      if (cpr_dump_dir)
      {
        static int dump_counter = 0;
        const std::string stem =
            std::string(cpr_dump_dir) + "/cpr_" + std::to_string(dump_counter++);
        std::vector<value_t> host_vals(A_->n_non_zeros);
        cudaMemcpy(host_vals.data(), p_vals, sizeof(value_t) * A_->n_non_zeros,
            cudaMemcpyDeviceToHost);
        std::vector<value_t> host_w((std::size_t)n_rows * (n_block_size - 1));
        cudaMemcpy(host_w.data(), D_ps_ss, sizeof(value_t) * host_w.size(),
            cudaMemcpyDeviceToHost);
        std::vector<value_t> host_mults(n_rows);
        cudaMemcpy(host_mults.data(), rhs_mults, sizeof(value_t) * n_rows,
            cudaMemcpyDeviceToHost);
        const index_t *rp = A_->get_rows_ptr();
        const index_t *ci = A_->get_cols_ind();
        FILE *fm = fopen((stem + "_Ap.csr").c_str(), "w");
        if (fm)
        {
          fprintf(fm, "%d %d\n", (int)n_rows, (int)A_->n_non_zeros);
          for (index_t r = 0; r <= n_rows; ++r)
            fprintf(fm, "%d\n", (int)rp[r]);
          for (index_t j = 0; j < A_->n_non_zeros; ++j)
            fprintf(fm, "%d %.17g\n", (int)ci[j], host_vals[j]);
          fclose(fm);
        }
        FILE *fw = fopen((stem + "_w.vec").c_str(), "w");
        if (fw)
        {
          for (std::size_t k = 0; k < host_w.size(); ++k)
            fprintf(fw, "%.17g\n", host_w[k]);
          fclose(fw);
        }
        FILE *fr = fopen((stem + "_mults.vec").c_str(), "w");
        if (fr)
        {
          for (index_t r = 0; r < n_rows; ++r)
            fprintf(fr, "%.17g\n", host_mults[r]);
          fclose(fr);
        }
        printf("CPR: dumped %s_{Ap.csr,w.vec,mults.vec} (%d rows, %d nnz)\n",
            stem.c_str(), (int)n_rows, (int)A_->n_non_zeros);
      }

      if (inverse_fail_counter_host)
      {
        printf("CPR inverse failed for %d blocks\n", inverse_fail_counter_host);
        // re-initialise the inverse-fail counter with 0
        inverse_fail_counter_host = 0;
        cudaMemcpy(inverse_fail_counter, &inverse_fail_counter_host, sizeof(index_t), cudaMemcpyHostToDevice);
        this->timer_setup->node["CPR"].stop();
        return -1;
      }

      if (!p_solver_setup_gpu)
      {
        value_t *p_vals_h = P->get_values();
        this->timer_setup->node["CPR"].node["P_comm"].start();
        cudaStat = cudaMemcpy(p_vals_h, p_vals, sizeof(value_t) * A_->n_non_zeros, cudaMemcpyDeviceToHost);
        this->timer_setup->node["CPR"].node["P_comm"].stop();
        if (cudaStat != cudaSuccess)
        {
          printf("Error! Can't copy memory to host\n");
          return -1;
        }
      }

      // set up the second stage first to benefit from asynchronous execution.
      // Forward the polymorphic csr_matrix_base*; the downstream preconditioner
      // will accept either the legacy csr_matrix<N> or block_csr_matrix.
      if (full_system_preconditioner->setup(A_))
      {
        printf("CPR GPU: full-system preconditioner setup failed\n");
        this->timer_setup->node["CPR"].stop();
        return -1;
      }

      // Synchronise before the first-stage setup. Removing this allows the two
      // setups to overlap when they run on different devices (CPU and GPU).
      cudaDeviceSynchronize();

      if (p_system_preconditioner->setup(P))
      {
        printf("CPR GPU: pressure-system preconditioner setup failed\n");
        this->timer_setup->node["CPR"].stop();
        return -1;
      }

      lin_it = 0;
      // Invalidate the transposed (CPRA) chain: P changed, so P^T and the
      // second pressure hierarchy are refreshed lazily on the next
      // solve_transposed().
      ++setup_generation_;
      this->timer_setup->node["CPR"].stop();
      return 0;
    }

    template <uint8_t n_block_size>
    int linsolv_cpr_gpu<n_block_size>::refresh_transpose_chain()
    {
      if (!A_base)
        return -1;
      if (!p_system_preconditioner_t)
      {
        printf("CPR GPU: solve_transposed requires a transposed pressure "
               "preconditioner -- call set_p_system_prec_t()\n");
        return -1;
      }

      const index_t n_rows = P->n_rows;
      const index_t n_nnz = P->get_n_non_zeros();

      if (!P_T)
      {
        // One-time: host transpose map over P's (structurally symmetric,
        // column-sorted) pattern -- t_map[jj] = position of the mirrored
        // entry (cols[jj], i) -- plus the P^T shell sharing that pattern.
        index_t *rows = P->get_rows_ptr();
        index_t *cols = P->get_cols_ind();
        std::vector<index_t> t_map(n_nnz);
        for (index_t i = 0; i < n_rows; ++i)
        {
          for (index_t jj = rows[i]; jj < rows[i + 1]; ++jj)
          {
            const index_t j = cols[jj];
            index_t lo = rows[j], hi = rows[j + 1];
            index_t pos = -1;
            while (lo < hi)
            {
              const index_t mid = lo + (hi - lo) / 2;
              if (cols[mid] < i)
                lo = mid + 1;
              else if (cols[mid] > i)
                hi = mid;
              else
              {
                pos = mid;
                break;
              }
            }
            if (pos < 0)
            {
              printf("CPR GPU: pressure pattern is not structurally symmetric "
                     "(missing (%d,%d)) -- cannot build P^T\n", (int)j, (int)i);
              return -1;
            }
            t_map[jj] = pos;
          }
        }

        if (cudaMalloc((void **)&t_map_d, sizeof(index_t) * n_nnz) != cudaSuccess)
        {
          printf("CPR GPU: can't allocate the transpose map\n");
          return -1;
        }
        cudaMemcpy(t_map_d, t_map.data(), sizeof(index_t) * n_nnz, cudaMemcpyHostToDevice);

        P_T = new opendarts::linear_solvers::csr_matrix<1>;
        P_T->init(n_rows, n_rows, 1, n_nnz);
        P_T->type = opendarts::linear_solvers::MATRIX_TYPE_CSR;
        P_T->is_square = 1;
        std::memcpy(P_T->get_rows_ptr(), P->get_rows_ptr(), (n_rows + 1) * sizeof(index_t));
        std::memcpy(P_T->get_cols_ind(), P->get_cols_ind(), n_nnz * sizeof(index_t));
        std::memcpy(P_T->get_diag_ind(), P->get_diag_ind(), n_rows * sizeof(index_t));
        P_T->init_device(n_rows, n_nnz);
        P_T->copy_struct_to_device();
      }

      // Per-refresh: gather the transposed values from the current p_vals.
      {
        const int block = 256;
        const int grid_gather = (n_nnz + block - 1) / block;
        cpr_transpose_p_vals_kernel<<<grid_gather, block>>>(n_nnz, p_vals, t_map_d, P_T->values_d);
      }
      if (!p_solver_setup_gpu)
      {
        // Host-setup pressure preconditioners read the host values.
        cudaMemcpy(P_T->get_values(), P_T->values_d, sizeof(value_t) * n_nnz, cudaMemcpyDeviceToHost);
      }

      // Keep the transposed block SpMV (scalar-CSR view of A) in step with
      // the current matrix values as well -- solve_transposed() needs
      // A^T products even when driven standalone (unit tests).
      if (A_base->refresh_transpose_spmv_d())
      {
        printf("CPR GPU: the system matrix does not support transposed device SpMV\n");
        return -1;
      }

      if (!p_prec_t_initialized_)
      {
        p_system_preconditioner_t->init(P_T, 1, 0);
        if (this->timer_setup && this->timer_solve)
          p_system_preconditioner_t->init_timer_nodes(&this->timer_setup->node["CPR"],
            &this->timer_solve->node["CPR"]);
        p_prec_t_initialized_ = true;
      }
      if (p_system_preconditioner_t->setup(P_T))
      {
        printf("CPR GPU: transposed pressure-system preconditioner setup failed\n");
        return -1;
      }

      transpose_generation_ = setup_generation_;
      return 0;
    }

    template <uint8_t n_block_size>
    int linsolv_cpr_gpu<n_block_size>::solve(value_t *B, value_t *X)
    {
      this->timer_solve->node["CPR"].start();

      cudaError_t cudaStat;
      index_t n_rows = A_base->n_rows;

      // Reduce B to the pressure RHS P_B.
      int grid_size = (n_rows + solve_reduce_block_size - 1) / solve_reduce_block_size;
      cpr_solve_reduce_kernel<n_block_size><<<grid_size, solve_reduce_block_size>>>(n_rows, B, P_B,
        D_ps_ss, rhs_mults);

      // Solve the pressure system.
      if (!p_solver_solve_gpu)
      {
        this->timer_solve->node["CPR"].node["P_comm"].start();
        cudaStat = cudaMemcpy(P_B_h, P_B, sizeof(value_t) * n_rows, cudaMemcpyDeviceToHost);
        if (cudaStat != cudaSuccess)
        {
          printf("Error! Can't copy memory to host\n");
          return -1;
        }
        this->timer_solve->node["CPR"].node["P_comm"].stop();
        std::memset(P_X_h, 0, n_rows * sizeof(value_t));
        if (p_system_preconditioner->solve(P_B_h, P_X_h))
        {
          this->timer_solve->node["CPR"].stop();
          return -1;
        }

        this->timer_solve->node["CPR"].node["P_comm"].start();
        cudaStat = cudaMemcpy(P_X, P_X_h, sizeof(value_t) * n_rows, cudaMemcpyHostToDevice);
        if (cudaStat != cudaSuccess)
        {
          printf("Error! Can't copy memory to device\n");
          return -1;
        }
        this->timer_solve->node["CPR"].node["P_comm"].stop();
      }
      else
      {
        cudaMemset(P_X, 0, sizeof(value_t) * n_rows);
        if (p_system_preconditioner->solve(P_B, P_X))
        {
          this->timer_solve->node["CPR"].stop();
          return -1;
        }
        // no sync needed: everything below is stream-ordered on the default stream
      }

      // Prolongate P_X into X (the kernel zeroes the non-pressure slots).
      grid_size = (n_rows + solve_prolongate_block_size - 1) / solve_prolongate_block_size;
      cpr_solve_prolongate_kernel<n_block_size><<<grid_size, solve_prolongate_block_size>>>(n_rows, X, P_X);

      // Correct the RHS for the full system: full_B = B - A * X.
      A_base->calc_lin_comb_d(-1.0, 1.0, X, B, full_B);

      // Solve the full system.
      if (full_system_preconditioner->solve(full_B, X))
      {
        this->timer_solve->node["CPR"].stop();
        return -1;
      }

      // Add up the two-stage solutions.
      grid_size = (n_rows + solve_sum_up_block_size - 1) / solve_sum_up_block_size;
      cpr_solve_sum_up_kernel<n_block_size><<<grid_size, solve_sum_up_block_size>>>(n_rows, X, P_X);

      this->timer_solve->node["CPR"].stop();
      lin_it++;

      return 0;
    }

    template <uint8_t n_block_size>
    int linsolv_cpr_gpu<n_block_size>::solve_transposed(value_t *B, value_t *X)
    {
      // CPRA: M^{-T} = W^T D_m (P^T)^{-1} C^T + (I - W^T D_m (P^T)^{-1} C^T A^T) ILU^{-T}
      // -- each forward stage transposed, applied in reverse order. All
      // pointers are device pointers, like solve().
      if (!A_base || !full_system_preconditioner)
        return -1;

      this->timer_solve->node["CPR"].start();

      // Lazy CPRA: the P^T chain is built on the first transposed solve and
      // refreshed after every setup() -- forward-only runs never pay for it.
      if (transpose_generation_ != setup_generation_)
      {
        if (refresh_transpose_chain())
        {
          this->timer_solve->node["CPR"].stop();
          return -1;
        }
      }

      cudaError_t cudaStat;
      index_t n_rows = A_base->n_rows;

      // Step 1: X = ILU^{-T} B (transposed second stage first).
      if (full_system_preconditioner->solve_transposed(B, X))
      {
        this->timer_solve->node["CPR"].stop();
        return -1;
      }

      // Step 2: full_B = B - A^T X (transposed block SpMV, scalar-CSR view).
      if (A_base->calc_lin_comb_t_d(-1.0, 1.0, X, B, full_B))
      {
        this->timer_solve->node["CPR"].stop();
        return -1;
      }

      // Step 3: P_B = C^T full_B (pressure-slot extraction).
      int grid = (n_rows + solve_reduce_block_size - 1) / solve_reduce_block_size;
      cpr_solve_restrict_t_kernel<n_block_size><<<grid, solve_reduce_block_size>>>(n_rows, full_B, P_B);

      // Step 4: P_X = (P^T)^{-1} P_B via the second pressure preconditioner.
      if (!p_solver_solve_gpu)
      {
        cudaStat = cudaMemcpy(P_B_h, P_B, sizeof(value_t) * n_rows, cudaMemcpyDeviceToHost);
        if (cudaStat != cudaSuccess)
        {
          printf("Error! Can't copy memory to host\n");
          this->timer_solve->node["CPR"].stop();
          return -1;
        }
        std::memset(P_X_h, 0, n_rows * sizeof(value_t));
        if (p_system_preconditioner_t->solve(P_B_h, P_X_h))
        {
          this->timer_solve->node["CPR"].stop();
          return -1;
        }
        cudaStat = cudaMemcpy(P_X, P_X_h, sizeof(value_t) * n_rows, cudaMemcpyHostToDevice);
        if (cudaStat != cudaSuccess)
        {
          printf("Error! Can't copy memory to device\n");
          this->timer_solve->node["CPR"].stop();
          return -1;
        }
      }
      else
      {
        cudaMemset(P_X, 0, sizeof(value_t) * n_rows);
        if (p_system_preconditioner_t->solve(P_B, P_X))
        {
          this->timer_solve->node["CPR"].stop();
          return -1;
        }
        cudaDeviceSynchronize();
      }

      // Step 5: X += W^T (D_m P_X) -- weights + row scales on the
      // prolongation side (exact transpose of the forward weighted reduction).
      grid = (n_rows + solve_prolongate_block_size - 1) / solve_prolongate_block_size;
      cpr_solve_prolongate_t_kernel<n_block_size><<<grid, solve_prolongate_block_size>>>(n_rows, X, P_X,
        D_ps_ss, rhs_mults);

      this->timer_solve->node["CPR"].stop();
      lin_it++;

      return 0;
    }

    // Explicit template instantiations — generated by CMake's
    // od_emit_template_instantiations(); see solvers/src/CMakeLists.txt.
    // Edit the block-size range there, not here.
#include "linsolv_cpr_gpu_instantiations.inc"
  } // namespace linear_solvers
} // namespace opendarts

#endif // WITH_GPU
