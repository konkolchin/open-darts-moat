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

//--------------------------------------------------------------------------
#ifndef OPENDARTS_LINEAR_SOLVERS_LINSOLV_BLOCK_SIZES_HPP
#define OPENDARTS_LINEAR_SOLVERS_LINSOLV_BLOCK_SIZES_HPP
//--------------------------------------------------------------------------

// Block sizes of the per-N solvers. OD_LINSOLV_NMAX is a compile definition of
// the linear_solvers CMake target: the largest engine block size,
// OPENDARTS_MAX_DIMS + 1, or the poromechanics block size
// min(OPENDARTS_MAX_DIMS, 3) + 4 where that is larger. The explicit
// instantiations of every block-size template are generated for N up to it, and
// every runtime dispatch over block sizes goes through dispatch_block_size, so a
// block size the solvers are built for is also one the factories accept.
#ifndef OD_LINSOLV_NMAX
#error "OD_LINSOLV_NMAX is not defined: it is a compile definition of the linear_solvers CMake target"
#endif

#include <utility>

namespace opendarts
{
  namespace linear_solvers
  {
    /// Largest block size the per-N solvers are instantiated for.
    inline constexpr int linsolv_nmax = OD_LINSOLV_NMAX;

    /** Returns build.template operator()<N>() for N == block_size, N in
        N_MIN..OD_LINSOLV_NMAX, and unsupported() for any other block size.
        build is a lambda with a template parameter list and one return type
        for every N, e.g. [&]<int N>() -> handle { return make<N>(); }. */
    template <int N_MIN, class Build, class Unsupported>
    auto dispatch_block_size(int block_size, Build &&build, Unsupported &&unsupported)
        -> decltype(build.template operator()<N_MIN>())
    {
      static_assert(N_MIN >= 1 && N_MIN <= OD_LINSOLV_NMAX, "N_MIN outside 1..OD_LINSOLV_NMAX");
      if (block_size == N_MIN)
        return build.template operator()<N_MIN>();
      if constexpr (N_MIN < OD_LINSOLV_NMAX)
        return dispatch_block_size<N_MIN + 1>(
            block_size, std::forward<Build>(build), std::forward<Unsupported>(unsupported));
      else
        return unsupported();
    }
  } // namespace linear_solvers
} // namespace opendarts

//--------------------------------------------------------------------------
#endif // OPENDARTS_LINEAR_SOLVERS_LINSOLV_BLOCK_SIZES_HPP
