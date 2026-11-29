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
#ifndef OPENDARTS_LINEAR_SOLVERS_GPU_SPMV_KERNEL_HPP
#define OPENDARTS_LINEAR_SOLVERS_GPU_SPMV_KERNEL_HPP
//--------------------------------------------------------------------------

// The device block-SpMV implementation a matrix uses, a per-matrix setting of
// csr_matrix_base (set_spmv_kernel / spmv_kernel). Plain host-only header:
// csr_matrix_base.hpp includes it in CPU builds too, where the setting is
// carried but never read.

#include <string>

namespace opendarts
{
  namespace linear_solvers
  {
    enum class spmv_kernel_t : int
    {
      cusparse = 0, // cusparseDbsrmv (the default)
      custom = 1    // in-tree thread-per-component kernel with a long-row kernel for
                    // well rows and a fused linear combination (gpu_spmv_custom.hpp)
    };

    /** Parses the user-facing name of a kernel: "" and "cusparse" select the
        default, "custom" the in-tree kernel. Returns false for any other name
        and leaves @p kernel untouched. */
    inline bool spmv_kernel_from_name(const std::string &name, spmv_kernel_t &kernel)
    {
      if (name.empty() || name == "cusparse")
        kernel = spmv_kernel_t::cusparse;
      else if (name == "custom")
        kernel = spmv_kernel_t::custom;
      else
        return false;
      return true;
    }

    inline const char *spmv_kernel_name(spmv_kernel_t kernel)
    {
      return kernel == spmv_kernel_t::custom ? "custom" : "cusparse";
    }
  } // namespace linear_solvers
} // namespace opendarts

//--------------------------------------------------------------------------
#endif // OPENDARTS_LINEAR_SOLVERS_GPU_SPMV_KERNEL_HPP
//--------------------------------------------------------------------------
