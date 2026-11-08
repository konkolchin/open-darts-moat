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
#ifndef OPENDARTS_LINEAR_SOLVERS_OMP_PARTITION_HPP
#define OPENDARTS_LINEAR_SOLVERS_OMP_PARTITION_HPP
//--------------------------------------------------------------------------

// omp_partition -- the block-row thread partition used by the OpenMP-parallel
// engine Jacobian assembly (and the NUMA first-touch that precedes it).
//
// The engine's assembly parallel regions give every thread a contiguous range
// of block rows [row_thread_starts[id], row_thread_starts[id + 1]) and let it
// write only its own rows, so the assembly is race-free as long as the matrix
// hands back a partition sized to the team that will run those regions. This
// header centralises how that partition is built -- the open-source port of the
// reference CALCULATE_START_END(n_rows) default split in darts-linear-solvers'
// omp_tools.h (which the original open-source matrix had stubbed out to a single
// thread, disabling multi-threaded assembly).

#include <algorithm>
#include <cstddef>

#include "data_types.hpp"

#ifdef _OPENMP
#include <omp.h>
#endif

namespace opendarts
{
  namespace linear_solvers
  {
    /** Number of threads the engine's OpenMP assembly / SpMV parallel regions
        will run with. This mirrors omp_get_max_threads(): the team size of a
        plain `#pragma omp parallel` when dynamic teams are disabled (the engine
        disables them at init so the running team matches this partition), capped
        by OMP_THREAD_LIMIT and 1 when called where a nested region would be
        inactive. A partition with more parts than the team leaves rows
        unassembled. Builds without OpenMP return 1, so the partition collapses
        to a single range. */
    inline int omp_assembly_n_threads()
    {
#ifdef _OPENMP
      int nt = omp_get_max_threads();
#if _OPENMP >= 200805  // OpenMP 3.0 (MSVC has 2.0)
      nt = std::min(nt, omp_get_thread_limit());
      if (omp_get_active_level() >= omp_get_max_active_levels())
        nt = 1;
#endif
      return nt > 0 ? nt : 1;
#else
      return 1;
#endif
    }

    /** Fills out[0 .. n_threads] with a contiguous, write-disjoint even split of
        the block-row range [0, n_block_rows): out[t] = n_block_rows * t /
        n_threads. Thread t owns rows [out[t], out[t + 1]); the union covers every
        row exactly once (empty ranges when n_block_rows < n_threads), which keeps
        the per-thread Jacobian assembly race-free. @p out must hold n_threads + 1
        entries. */
    inline void fill_even_row_partition(opendarts::config::index_t *out,
      opendarts::config::index_t n_block_rows, int n_threads)
    {
      if (n_threads < 1)
        n_threads = 1;
      for (int t = 0; t <= n_threads; ++t)
        out[t] = static_cast<opendarts::config::index_t>(
          static_cast<long long>(n_block_rows) * t / n_threads);
    }

    /** Writes @p value to data[0, n) from the assembly thread team, thread t
        filling the same even share [n * t / nt, n * (t + 1) / nt) that
        fill_even_row_partition() gives it for rows. Called right after an
        uninitialised allocation, it makes each page's first touch come from the
        thread that works on that part of the array, so on a multi-socket
        machine the page lands on that thread's NUMA node. For per-row arrays the
        split coincides with the assembly partition; for per-entry arrays
        (column indices, values) it is an even approximation, since the row
        extents are not known yet. Without OpenMP it is a plain fill. */
    template <class T>
    inline void first_touch_fill(T *data, std::size_t n, T value)
    {
#ifdef _OPENMP
#pragma omp parallel num_threads(omp_assembly_n_threads())
      {
        const std::size_t nt = static_cast<std::size_t>(omp_get_num_threads());
        const std::size_t id = static_cast<std::size_t>(omp_get_thread_num());
        std::fill(data + n * id / nt, data + n * (id + 1) / nt, value);
      }
#else
      std::fill(data, data + n, value);
#endif
    }
  } // namespace linear_solvers
} // namespace opendarts

//--------------------------------------------------------------------------
#endif // OPENDARTS_LINEAR_SOLVERS_OMP_PARTITION_HPP
//--------------------------------------------------------------------------
