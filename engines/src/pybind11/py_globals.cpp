#ifdef PYBIND11_ENABLED
#include <pybind11/stl_bind.h>
#include <algorithm>
#include "py_globals.h"
#include "globals.h"
#include "engines_build_info.h"
#include <cctype>
#include <iostream>
#include <fstream>

#ifdef OPENDARTS_LINEAR_SOLVERS
#include "version.hpp"
#else
#include "linsolv_build_info.h"
#endif // OPENDARTS_LINEAR_SOLVERS

#ifdef OPENDARTS_LINEAR_SOLVERS
using namespace opendarts::config;
#endif // OPENDARTS_LINEAR_SOLVERS

#ifdef _OPENMP
#include <omp.h>
#endif

namespace py = pybind11;




void redirect_darts_output(std::string file_name) {
  // check if output stream was already opened - close it
  if (log_stream.is_open())
    log_stream.close();

  // if new name is empty, then all output will be suppressed
  if (file_name.length() != 0)
    log_stream.open(file_name.c_str());

  std::cout.rdbuf(log_stream.rdbuf());
}

#ifdef WITH_GPU
void set_gpu_device(int device_idx)
{
  int device_count = 0;
  cudaError_t cnt_err = cudaGetDeviceCount(&device_count);
  if (cnt_err != cudaSuccess)
  {
    std::cerr << "CUDA get device count error: " << cudaGetErrorString(cnt_err) << "(" << cnt_err << ") " << std::endl;
    return;
  }

  if (device_idx < 0 || device_idx >= device_count)
  {
    std::cerr << "CUDA set device error: invalid device index " << device_idx
              << ", available indices: 0.." << (device_count - 1) << std::endl;
    return;
  }

  cudaError_t err = cudaSetDevice(device_idx);
  if (err == cudaSuccess)
  {
    device_num = device_idx;
    return;
  }

  std::cerr << "CUDA set device error: " << cudaGetErrorString(err) << "(" << err << ") " << std::endl;
};

void cuda_device_reset()
{
  cudaDeviceReset();
}
#endif

void print_build_info()
{
  std::cout << "darts-linear-solvers built on " << LINSOLV_BUILD_DATE << " by " << LINSOLV_BUILD_MACHINE << " from " << LINSOLV_BUILD_GIT_HASH << std::endl;
  std::cout << "darts-engines built on " << ENGINES_BUILD_DATE << " by " << ENGINES_BUILD_MACHINE << " from " << ENGINES_BUILD_GIT_HASH << std::endl;
}

// Write a string to the darts standard output stream — i.e. the same destination
// redirect_darts_output() points std::cout at (the log file, the terminal if not
// redirected, or suppressed if redirected to ""). Lets Python helpers send text to the
// redirected log instead of the Python-level stdout.
void write_to_darts_output(std::string s)
{
  std::cout << s << std::flush;
}

void pybind_globals(py::module &m)
{
  using namespace pybind11::literals;

  // The uint128 Python binding was removed alongside __uint128_t support across the
  // interpolators (which is what used to consume it for legacy mixed-radix
  // hypercube enumeration in N_DIMS=20 grids). Adaptive storage now keys on a
  // signed multi-index (cell_key_t), and the legacy point_data integer keys fit
  // in uint64_t.

  py::class_<sim_params> sim_params(m, "sim_params", "Class simulation parameters");

  sim_params.def(py::init<>())
    //properties
    .def_readwrite("max_i_linear", &sim_params::max_i_linear)
    .def_readwrite("tolerance_linear", &sim_params::tolerance_linear)
    .def_readwrite("gmres_restart", &sim_params::gmres_restart)
    .def_readwrite("linear_type", &sim_params::linear_type)
    .def_readwrite("linear_params", &sim_params::linear_params)
    .def_readwrite("enable_permporo", &sim_params::enable_permporo)
    .def_readwrite("sim_eps", &sim_params::sim_eps)
    .def_readwrite("assembly_kernel", &sim_params::assembly_kernel)
    .def_readwrite("schur_elim_count", &sim_params::schur_elim_count,
        "K = number of cell-local (diagonal-block-only) equation/unknown pairs the GPU "
        "solver Schur-eliminates before preconditioning (0 = off; CPU chains use "
        "SchurEliminationSpec)")
    .def_readwrite("schur_elim_rows", &sim_params::schur_elim_rows,
        "Preferred eliminated equation rows (length K) for GPU local Schur elimination")
    .def_readwrite("schur_elim_cols", &sim_params::schur_elim_cols,
        "Eliminated unknown columns (length K) for GPU local Schur elimination")
    .def_readwrite("block_row_perm", &sim_params::block_row_perm,
        "Block-local equation order for the GPU linear solver (empty = off): entry r is the "
        "original local equation placed in local row r. The solver works on P A x = P b. "
        "Natural order for a model whose first equation is a non-flowing mineral balance: "
        "[n_vars-1, 0, .., n_vars-2]. Combines with schur_elim_count (pairs in the original numbering).")
    .def_readwrite("cell_order", &sim_params::cell_order,
        "Block-row (cell) order for the GPU linear solver (empty = natural): cell_order[k] is the original "
        "block row placed at position k, length n_blocks. The chain works on P A P^T (rows and columns) and "
        "scatters the solution back; see darts.linear_solvers.orderings.tile_red_black_permutation.")
    .def_readwrite("ilu0_decouple_rows", &sim_params::ilu0_decouple_rows,
        "GPU block ILU(0): block rows with more than this many blocks (and the matching columns) keep only "
        "their diagonal block in the factorised structure (0 = off); removes the serial level of a well row "
        "with many perforations.")
    .def_readwrite("precond_pattern", &sim_params::precond_pattern,
        "Block pattern the preconditioner of the GPU AMGX-CPR chain is built on: 0 = the Jacobian itself, "
        "1 = its collapse onto the connection graph of the mesh (the Krylov solver keeps the Jacobian), "
        "2 = the collapse for the matrices it does not change and the Jacobian itself for the others.")
    .def_readwrite("spmv_kernel", &sim_params::spmv_kernel,
        "Device block SpMV of the GPU Jacobian (and of the matrices the solver wrappers derive from it): "
        "'' or 'cusparse' = cusparseDbsrmv (default), 'custom' = the in-tree kernel (fp64, long-row kernel "
        "for well rows, fused linear combination). An unknown name fails the engine init.")
    .def_readwrite("finalize_mpi", &sim_params::finalize_mpi)
    .def_readwrite("phase_existence_tolerance", &sim_params::phase_existence_tolerance)
    .def_readwrite("transport_scheme", &sim_params::transport_scheme)
    .def_readwrite("weno_epsilon", &sim_params::weno_epsilon)
    .def_readwrite("weno_power", &sim_params::weno_power)
    .def_readwrite("weno_bound_fallback", &sim_params::weno_bound_fallback)
    .def_readwrite("weno_face_bound", &sim_params::weno_face_bound)
    .def_readwrite("weno_condition_limit", &sim_params::weno_condition_limit)
    .def_readwrite("weno_max_candidates", &sim_params::weno_max_candidates)
    .def_readwrite("gravity_face_density", &sim_params::gravity_face_density,
        "Face density of a phase in the gravity term of engine_super_cpu/gpu: grav_density_mean (default) - mean of "
        "the two cells; grav_density_saturation - saturation-weighted mean (Bosma et al., CMAME 2022, Eq. 14)")
    .def_readwrite("phase_existence_ramp", &sim_params::phase_existence_ramp,
        "0 (default): molecular diffusion and conduction of a phase through a connection stop where "
        "UPSAT_i * UPSAT_j falls to phase_existence_tolerance; > 0: they fade out with a C1 smoothstep below "
        "phase_existence_ramp * phase_existence_tolerance, which removes the residual jump at the tolerance. Super "
        "CPU and GPU engines (TPFA), not with MPFA or adjoints")
    .def_readwrite("linear_print_level", &sim_params::linear_print_level);


  py::class_<linear_solver_params>(m, "linear_solver_params", "Class linear solver parameters") \
    .def(py::init<>())
    .def_readwrite("max_i_linear", &linear_solver_params::max_i_linear)
    .def_readwrite("tolerance_linear", &linear_solver_params::tolerance_linear)
    .def_readwrite("linear_type", &linear_solver_params::linear_type);
  py::bind_vector<std::vector<linear_solver_params>>(m, "vector_linear_solver_params", py::module_local());

  py::enum_<sim_params::newton_solver_t>(sim_params, "newton_solver_t", "Available types of newton solvers")
    .value("newton_std", sim_params::newton_solver_t::NEWTON_STD)
    .value("newton_global_chop", sim_params::newton_solver_t::NEWTON_GLOBAL_CHOP)
    .value("newton_local_chop", sim_params::newton_solver_t::NEWTON_LOCAL_CHOP)
    .export_values();

  py::enum_<sim_params::transport_scheme_t>(sim_params, "transport_scheme_t", "Advective transport schemes")
    .value("spu", sim_params::transport_scheme_t::SPU)
    .value("weno2", sim_params::transport_scheme_t::WENO2)
    .export_values();

  py::enum_<sim_params::linear_solver_t>(sim_params, "linear_solver_t", "Available types of linear solvers")
    .value("cpu_gmres_cpr_amg", sim_params::linear_solver_t::CPU_GMRES_CPR_AMG)
    .value("cpu_gmres_ilu0", sim_params::linear_solver_t::CPU_GMRES_ILU0)
    .value("cpu_gmres_mgr", sim_params::linear_solver_t::CPU_GMRES_MGR)
    .value("cpu_superlu", sim_params::linear_solver_t::CPU_SUPERLU)
    .value("cpu_gmres_cpr_amg1r5", sim_params::linear_solver_t::CPU_GMRES_CPR_AMG1R5)
    .value("cpu_gmres_fs_cpr", sim_params::linear_solver_t::CPU_GMRES_FS_CPR)
    .value("cpu_samg", sim_params::linear_solver_t::CPU_SAMG)
    .value("gpu_gmres_cpr_amg", sim_params::linear_solver_t::GPU_GMRES_CPR_AMG)
    .value("gpu_gmres_ilu0", sim_params::linear_solver_t::GPU_GMRES_ILU0)
    .value("gpu_gmres_cpr_aips", sim_params::linear_solver_t::GPU_GMRES_CPR_AIPS)
    .value("gpu_gmres_cpr_amgx_ilu", sim_params::linear_solver_t::GPU_GMRES_CPR_AMGX_ILU)
    .value("gpu_gmres_cpr_amgx_ilu_sp", sim_params::linear_solver_t::GPU_GMRES_CPR_AMGX_ILU_SP)
    .value("gpu_gmres_cpr_amgx_amgx", sim_params::linear_solver_t::GPU_GMRES_CPR_AMGX_AMGX)
    .value("gpu_gmres_amgx", sim_params::linear_solver_t::GPU_GMRES_AMGX)
    .value("gpu_amgx", sim_params::linear_solver_t::GPU_AMGX)
    .value("gpu_bicgstab_cpr_amgx", sim_params::linear_solver_t::GPU_BICGSTAB_CPR_AMGX)
    .value("gpu_cusolver", sim_params::linear_solver_t::GPU_CUSOLVER)
    .value("gpu_cudss", sim_params::linear_solver_t::GPU_CUDSS)
    .export_values();

  py::enum_<sim_params::nonlinear_norm_t>(sim_params, "nonlinear_norm_t", "Available types of nonlinear norm")
    .value("L1", sim_params::nonlinear_norm_t::L1)
    .value("L2", sim_params::nonlinear_norm_t::L2)
    .value("LINF", sim_params::nonlinear_norm_t::LINF)
    .export_values();

  py::enum_<sim_params::gravity_face_density_t>(sim_params, "gravity_face_density_t",
                                                "Face densities of a phase in the gravity term of the super engines")
    .value("grav_density_mean", sim_params::gravity_face_density_t::GRAV_DENSITY_MEAN)
    .value("grav_density_saturation", sim_params::gravity_face_density_t::GRAV_DENSITY_SATURATION)
    .export_values();

  // HYPRE MGR strategy constants exposed on sim_params for Python-side solver setup.
  // These are plain integer constants because the MGR solver module consumes HYPRE's
  // numeric option values directly. Keep the names category-qualified so a value is
  // not accidentally passed to the wrong HYPRE MGR option family.
  sim_params.attr("mgrWellEliminateBlock") = py::int_(0);
  sim_params.attr("mgrWellKeepPrimary") = py::int_(1);

  sim_params.attr("mgrBilu0FallbackIdentity") = py::int_(0);
  sim_params.attr("mgrBilu0FallbackShiftedDense") = py::int_(1);
  sim_params.attr("mgrBilu0FallbackBoundedDiagonal") = py::int_(2);
  sim_params.attr("mgrBilu0FallbackShiftedDenseThenDiagonal") = py::int_(3);

  sim_params.attr("mgrLocalSolverNone") = py::int_(0);
  sim_params.attr("mgrLocalSolverBlockJacobi") = py::int_(1);
  sim_params.attr("mgrLocalSolverBlockILU0") = py::int_(2);
  sim_params.attr("mgrLocalSolverBlockILU1") = py::int_(3);

  sim_params.attr("mgrCprReductionPressureRow") = py::int_(0);
  sim_params.attr("mgrCprReductionTrueIMPES") = py::int_(1);
  sim_params.attr("mgrCprReductionTrueIMPESWellElim") = py::int_(2);

  sim_params.attr("mgrVarPressure") = py::int_(0);
  sim_params.attr("mgrVarComposition") = py::int_(1);
  sim_params.attr("mgrVarSaturation") = py::int_(2);
  sim_params.attr("mgrVarTemperature") = py::int_(3);
  sim_params.attr("mgrVarVolumeConstraint") = py::int_(4);
  sim_params.attr("mgrVarWellPressure") = py::int_(100);
  sim_params.attr("mgrVarWellSecondary") = py::int_(101);
  sim_params.attr("mgrVarFacility") = py::int_(200);
  sim_params.attr("mgrVarRockMechanics") = py::int_(300);
  sim_params.attr("mgrVarDisplacement") = py::int_(301);
  sim_params.attr("mgrVarStress") = py::int_(302);
  sim_params.attr("mgrVarOther") = py::int_(999);

  sim_params.attr("mgrFRelaxNone") = py::int_(-1);
  sim_params.attr("mgrFRelaxWeightedJacobi") = py::int_(0);
  sim_params.attr("mgrFRelaxSingleVCycle") = py::int_(1);
  sim_params.attr("mgrFRelaxAMG") = py::int_(2);
  sim_params.attr("mgrFRelaxHybridGaussSeidelForward") = py::int_(3);
  sim_params.attr("mgrFRelaxHybridGaussSeidelBackward") = py::int_(4);
  sim_params.attr("mgrFRelaxHybridChaoticGaussSeidel") = py::int_(5);
  sim_params.attr("mgrFRelaxHybridSymmetricGaussSeidel") = py::int_(6);
  sim_params.attr("mgrFRelaxJacobi") = py::int_(7);
  sim_params.attr("mgrFRelaxL1HybridSymmetricGaussSeidel") = py::int_(8);
  sim_params.attr("mgrFRelaxGaussianElimination") = py::int_(9);
  sim_params.attr("mgrFRelaxL1GaussSeidelForward") = py::int_(13);
  sim_params.attr("mgrFRelaxL1GaussSeidelBackward") = py::int_(14);
  sim_params.attr("mgrFRelaxFCFJacobi") = py::int_(17);
  sim_params.attr("mgrFRelaxL1Jacobi") = py::int_(18);
  sim_params.attr("mgrFRelaxSparseDirectSolver") = py::int_(29);
  sim_params.attr("mgrFRelaxILU") = py::int_(32);
  sim_params.attr("mgrFRelaxGaussianEliminationWithPivoting") = py::int_(99);
  sim_params.attr("mgrFRelaxDirectInverse") = py::int_(199);

  sim_params.attr("mgrInterpInjection") = py::int_(0);
  sim_params.attr("mgrInterpL1Jacobi") = py::int_(1);
  sim_params.attr("mgrInterpJacobi") = py::int_(2);
  sim_params.attr("mgrInterpClassicalModified") = py::int_(3);
  sim_params.attr("mgrInterpApproximateInverse") = py::int_(4);
  sim_params.attr("mgrInterpBlockJacobi") = py::int_(12);
  sim_params.attr("mgrInterpBlockRowSum") = py::int_(13);
  sim_params.attr("mgrInterpBlockRowSumAbs") = py::int_(14);

  sim_params.attr("mgrRestrictInjection") = py::int_(0);
  sim_params.attr("mgrRestrictUnscaled") = py::int_(1);
  sim_params.attr("mgrRestrictJacobi") = py::int_(2);
  sim_params.attr("mgrRestrictApproximateInverse") = py::int_(3);
  sim_params.attr("mgrRestrictPAIRDistance1") = py::int_(4);
  sim_params.attr("mgrRestrictPAIRDistance2") = py::int_(5);
  sim_params.attr("mgrRestrictBlockJacobi") = py::int_(12);
  sim_params.attr("mgrRestrictCPRLike") = py::int_(13);
  sim_params.attr("mgrRestrictBlockColLumped") = py::int_(14);
  sim_params.attr("mgrRestrictPartialColLumped") = py::int_(15);

  sim_params.attr("mgrCoarseGalerkin") = py::int_(0);
  sim_params.attr("mgrCoarseNonGalerkinBlockDiag") = py::int_(1);
  sim_params.attr("mgrCoarseNonGalerkinCPRDiag") = py::int_(2);
  sim_params.attr("mgrCoarseNonGalerkinCPRBlockDiag") = py::int_(3);
  sim_params.attr("mgrCoarseNonGalerkinSparseApproxInv") = py::int_(4);
  sim_params.attr("mgrCoarseNonGalerkinA_CC") = py::int_(5);

  sim_params.attr("mgrSmootherNone") = py::int_(-1);
  sim_params.attr("mgrSmootherBlockJacobi") = py::int_(0);
  sim_params.attr("mgrSmootherBlockGaussSeidel") = py::int_(1);
  sim_params.attr("mgrSmootherJacobi") = py::int_(2);
  sim_params.attr("mgrSmootherGaussSeidelSequential") = py::int_(3);
  sim_params.attr("mgrSmootherGaussSeidelParallel") = py::int_(4);
  sim_params.attr("mgrSmootherHybridGaussSeidelForward") = py::int_(5);
  sim_params.attr("mgrSmootherHybridGaussSeidelBackward") = py::int_(6);
  sim_params.attr("mgrSmootherEuclidILU") = py::int_(8);
  sim_params.attr("mgrSmootherHypreILU") = py::int_(16);
  sim_params.attr("mgrSmootherL1Jacobi") = py::int_(18);


  // timer_node is registered by darts.interpolators (imported at module init).
  // Re-export it so that `from darts.engines import timer_node` still works.
  m.attr("timer_node") = py::module_::import("darts.interpolators").attr("timer_node");

  m.def("redirect_darts_output", &redirect_darts_output, "Redirect darts standard output to a file. \n"
                                                         "If empty filename is specified, then no output will be produced.",
        "file_name"_a);

  m.def("print_build_info", &print_build_info, "Print build information: date, user, machine, git hash");

  m.def("write_to_darts_output", &write_to_darts_output,
        "Write a string to the darts output stream (the file set by redirect_darts_output, "
        "the terminal if not redirected, or nothing if redirected to an empty filename).",
        "text"_a);


#ifdef _OPENMP
  // omp_get_max_threads() is the configured team size ("threads to be used");
  // omp_get_num_threads() returns 1 outside a parallel region, which made
  // every Python-side thread-count check (e.g. the THMCModel no-OpenMP guard)
  // dead code.
  m.def("get_num_threads", &omp_get_max_threads, "Get the number of OpenMP threads to be used");
  m.def("set_num_threads", &omp_set_num_threads, "Set the number of OpenMP threads to be used", "num_threads"_a);
  // if the amount of threads is not defined explicitly, use a half of available threads
  if (!std::getenv("OMP_NUM_THREADS"))
    {
      // std::max keeps single-core hosts at 1 (omp_set_num_threads(0) is
      // non-conforming and silently mutates the ICV on some runtimes).
      omp_set_num_threads(std::max(1, omp_get_max_threads() / 2));
    }
#endif

#ifdef WITH_GPU
  m.def("set_gpu_device", &set_gpu_device, "Set the index of GPU device to be used", "device_idx"_a);
  m.def("cuda_device_reset", &cuda_device_reset, "Reset gpu device for memory leak check");
#endif

}


#endif //PYBIND11_ENABLED
