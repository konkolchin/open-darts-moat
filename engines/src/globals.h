#ifndef GLOBALS_H
#define GLOBALS_H

#ifdef OPENDARTS_LINEAR_SOLVERS
#include "timer_node.hpp"
#else
#include "timer_node.h"
#endif // OPENDARTS_LINEAR_SOLVERS

#include <fstream>
#include <string>
#include <vector>

#include <cstdint>
using namespace std;

typedef int index_t;
typedef double value_t;
typedef int interp_index_t;
typedef double interp_value_t;
#define INTERP_BLOCK_SIZE 64

// the following two are optimised for engine_nc, SPE10 with N_VARS=2
#define ASSEMBLY_N_VARS_N_VARS_BLOCK_SIZE 512
#define ASSEMBLY_N_VARS_BLOCK_SIZE 256

#define ASSEMBLY_BLOCK_SIZE 64
#define SIMPLE_OPS_BLOCK_SIZE 256

#define PORO_MIN 0.001
static const double LOWER_LIMIT = 1.0e-12;
static const double UPPER_LIMIT = 1.0 - LOWER_LIMIT;
static std::ofstream log_stream;

// Max number of components for engine template instantiation (engine_nc_*,
// engine_super_*). Recursive_instantiator_nc / nc_np loops cover NC ∈ [2, MAX_NC].
// Driven by the OPENDARTS_MAX_DIMS cmake variable (-DMAX_NC=N) so it stays in
// sync with MAX_DIMS in interpolation_config.h — for thermal physics the
// interpolator parameter-space dim is NC+1, so MAX_DIMS must be ≥ MAX_NC.
//
// Fail loudly rather than silently defaulting: a TU compiled without -DMAX_NC
// would land at a different value than the rest of the binary and produce
// ODR-incoherent template instantiations with silent runtime corruption.
#ifndef MAX_NC
#error "MAX_NC must be defined (typically via the OPENDARTS_MAX_DIMS CMake variable, propagated as -DMAX_NC=N)."
#endif

#define GET_RAND_I(START, END) \
  START + rand() / (RAND_MAX / (END - START + 1) + 1)

#define GET_RAND_F(START, END) \
  START + rand() / (RAND_MAX / (END - START))

// workaround for vscode grammar checker
#ifdef __INTELLISENSE__
#define __global__
#define __constant__
#endif

#ifdef WITH_GPU
extern int device_num;
#endif

/// Main simulation parameters including tolerances
class sim_params
{

public:
  enum newton_solver_t
  {
    NEWTON_STD = 0,
    NEWTON_GLOBAL_CHOP,
    NEWTON_LOCAL_CHOP
  };

  enum linear_solver_t
  {
    CPU_GMRES_CPR_AMG = 0,
    CPU_GMRES_CPR_AMG1R5,
    CPU_GMRES_FS_CPR,
    CPU_SAMG,
    CPU_GMRES_ILU0,
    CPU_SUPERLU,
    CPU_GMRES_MGR, // keep ALL CPU methods before the GPU block: several engines
                   // classify a solver as GPU via `linear_type >= GPU_GMRES_CPR_AMG`
                   // (device Jacobian copies etc.), so a CPU method placed after the
                   // boundary would be silently mis-bucketed as GPU.
    GPU_GMRES_CPR_AMG, // <<<---- Should be the first GPU method for correct Jacobian treatment
    GPU_GMRES_ILU0,
    GPU_GMRES_CPR_AIPS,
    GPU_GMRES_CPR_AMGX_ILU,
    GPU_GMRES_CPR_AMGX_ILU_SP,
    GPU_GMRES_CPR_AMGX_AMGX,
    GPU_GMRES_AMGX,
    GPU_AMGX,
    GPU_BICGSTAB_CPR_AMGX,
    GPU_CUSOLVER,
    GPU_CUDSS // cuDSS sparse direct solver (GPU build with WITH_CUDSS)
  };

  enum nonlinear_norm_t
  {
    L1 = 0,
    L2,
    LINF
  };

  enum transport_scheme_t
  {
    SPU = 0,
    WENO2
  };

  enum precond_pattern_t
  {
    PRECOND_PATTERN_FULL = 0,         // the preconditioner is built on the Jacobian itself
    PRECOND_PATTERN_CONNECTIONS,      // ... on its collapse onto the connection graph of the mesh
    PRECOND_PATTERN_CONNECTIONS_EXACT // ... on the collapse when it changes nothing, on the Jacobian otherwise
  };

  // face density of a phase in the gravity term of engine_super_cpu/gpu
  enum gravity_face_density_t
  {
    GRAV_DENSITY_MEAN = 0,  // mean of the two cells
    GRAV_DENSITY_SATURATION // saturation-weighted mean (Bosma et al., CMAME 2022, Eq. 14)
  };

  sim_params()
  {
    // set default params
    max_i_linear = 50;
    tolerance_linear = 1e-5;
    gmres_restart = 50;

#ifdef OPENDARTS_LINEAR_SOLVERS
    linear_type = CPU_SUPERLU;
#else
    linear_type = CPU_GMRES_CPR_AMG;
#endif
    linear_print_level = 0;

    enable_permporo = false;
    sim_eps = 1e-12;
    assembly_kernel = 0;
    schur_elim_count = 0;
    schur_elim_rows.clear();
    schur_elim_cols.clear();
    block_row_perm.clear();
    cell_order.clear();
    ilu0_decouple_rows = 0;
    precond_pattern = PRECOND_PATTERN_FULL;
    spmv_kernel.clear();

    finalize_mpi = 1;

    phase_existence_tolerance = 1.e-6;
    transport_scheme = SPU;
    weno_epsilon = 1.e-12;
    weno_power = 2;
    weno_bound_fallback = true;
    weno_face_bound = 2.0;
    weno_condition_limit = 1.e8;
    weno_max_candidates = 16;
    gravity_face_density = GRAV_DENSITY_MEAN;
    phase_existence_ramp = 0;
  }

  index_t max_i_linear;     // maximum number of linear iterations
  value_t tolerance_linear; // tolerance for linear solver
  int gmres_restart;        // Krylov subspace dimension of the outer restarted GMRES.
                            // Consumed by the GPU engine solver factory; CPU chains take it
                            // from GMRESSolverSpec.restart instead.
                            //
                            // Restarting discards the accumulated Krylov basis, so GMRES(m)
                            // only converges once m exceeds the number of outlier eigenvalues
                            // of the preconditioned operator. Measured on a calcite
                            // dissolution model (237145 cells, NV=5) at a late, mineral-
                            // depleted state where CPR stagnates: m=50 and m=75 never reach
                            // 1e-5 (1000 iterations, residual 5.7e-2 and 8.8e-4), m=100 needs
                            // 584 iterations / 2.14 s, m=150 needs 144 iterations / 0.70 s.
                            // 144 < 150, i.e. that run never restarted; m=160 reproduces it
                            // exactly. Early in the same run 40 iterations suffice and m=50
                            // and m=150 are indistinguishable (0.2356 s both), so a larger
                            // value costs GPU memory -- one basis vector is n_cells * NV *
                            // sizeof(value_t), here 9.49 MB -- but no time when unused.

  bool enable_permporo;        // flag enabling transmissibility multiplier in assembly
  value_t sim_eps;             // offset from axes that solution should remain inside
  int assembly_kernel;         // select non-default assebly kernel (for GPU)
  int schur_elim_count;     // K = number of cell-local (diagonal-block-only) equation/
                               // unknown pairs to Schur-eliminate before preconditioning
                               // (0 = off). Consumed by the GPU engine solver factory; CPU
                               // chains use SchurEliminationSpec instead. The eliminated
                               // (row, column) pairs are given explicitly by schur_elim_rows/
                               // schur_elim_cols (each of length K); no built-in row/column
                               // convention. (In a chemistry model these are the mineral
                               // balances, but the transform is physics-agnostic.)
  std::vector<int> schur_elim_rows;  // preferred eliminated equation rows (length K)
  std::vector<int> schur_elim_cols;  // eliminated unknown columns (length K)
  std::vector<int> block_row_perm;   // block-local EQUATION order handed to the GPU linear solver
                               // (empty = off): entry r = original local equation placed in
                               // local row r, length n_vars. The solver then works on P A x = P b
                               // (same x). Needed when the first local equation does not couple
                               // to pressure -- a non-flowing mineral balance: unpivoted block
                               // ILU(0) then divides by d(mineral)/dp -> 0 and returns updates
                               // whose TRUE residual is O(1) while GMRES reports 1e-5. The natural
                               // order is the cyclic shift {n_vars-1, 0, .., n_vars-2}. Measurements
                               // in linear_solvers/include/linsolv_block_row_perm.hpp. Every block
                               // row except the well heads (control equations); well bodies carry
                               // the same balances. Combines with schur_elim_count: the pairs stay in
                               // the original numbering (translated here), the reduced system keeps
                               // the permuted order and the Schur chain then uses the sign-only
                               // pressure scaling of the default chain (see engine_base_gpu.h).
  std::vector<int> cell_order; // Block-row (cell) order handed to the GPU linear solver (empty =
                               // natural order): cell_order[k] = ORIGINAL block row placed at
                               // position k, length n_blocks (reservoir + well blocks). The chain
                               // then works on the symmetrically permuted system P A P^T (block
                               // rows AND columns) and scatters the solution back, so the engine
                               // keeps its own numbering. A tile red-black order (see
                               // darts.linear_solvers.orderings) shortens the level chain of the
                               // cuSPARSE triangular solves of the block ILU(0). Combines with
                               // block_row_perm (equation order inside each block).
  int ilu0_decouple_rows;      // GPU block ILU(0): block rows with more than this many blocks
                               // (and the matching columns) keep only their diagonal block in the
                               // factorised structure (0 = off). Removes the serial level that a
                               // well row with many perforations adds to the triangular solves.
  int precond_pattern;         // Block pattern the preconditioner of the GPU AMGX-CPR chain is built on
                               // (precond_pattern_t). With PRECOND_PATTERN_CONNECTIONS the Krylov solver
                               // keeps the Jacobian and CPR (pressure hierarchy, block ILU(0)) is set up on
                               // its collapse onto the connection graph: for a Jacobian with a wider
                               // stencil (WENO2 transport, multi-point flux) the preconditioner then costs
                               // what it costs for the two-point first-order scheme. The solution of the
                               // linear system is unchanged. PRECOND_PATTERN_CONNECTIONS_EXACT keeps a second
                               // CPR on the Jacobian itself and uses the collapsed one only for the matrices
                               // without a nonzero block outside the graph: the SPU iterations of
                               // a Newton loop that starts on the first-order scheme.
                               // See linear_solvers/include/linsolv_pattern_reduce.hpp.
  std::string spmv_kernel;     // Device block SpMV of the GPU Jacobian and of the matrices the
                               // solver wrappers derive from it: "" or "cusparse" = cusparseDbsrmv
                               // (default), "custom" = the in-tree thread-per-component kernel with
                               // a long-row kernel for well rows and a fused linear combination
                               // (linear_solvers/include/gpu_spmv_custom.hpp); an unknown name
                               // fails init. Set on the Jacobian by the GPU engine (engine_base_gpu.h).

  linear_solver_t linear_type;          // Linear solver type
  int linear_print_level;               // Linear solver verbosity (HYPRE print level)

  std::vector<value_t> linear_params;


  index_t finalize_mpi;         // flag to run MPI_Finalize in relevant solvers (required for multiple model run)

  value_t phase_existence_tolerance;    // tolerance defining presence of phase in a cell
  transport_scheme_t transport_scheme;  // advective transport reconstruction
  value_t weno_epsilon;                 // nonlinear WENO weight regularization
  index_t weno_power;                   // nonlinear WENO weight exponent
  bool weno_bound_fallback;             // revert non-finite/negative reconstructions to SPU
  value_t weno_face_bound;              // largest face value as a multiple of the cell value, 0: unbounded
  value_t weno_condition_limit;         // setup-time condition-number ceiling
  index_t weno_max_candidates;          // setup-time candidates retained per cell
  gravity_face_density_t gravity_face_density; // face density of a phase in the gravity term of engine_super_cpu/gpu
  // 0: diffusion of a phase through a connection stops where UPSAT_i * UPSAT_j falls to phase_existence_tolerance;
  // > 0: it fades out smoothly below phase_existence_ramp * phase_existence_tolerance (phase_existence_weight)
  value_t phase_existence_ramp;
};

#ifdef __CUDACC__
#define OPENDARTS_HOST_DEVICE __host__ __device__
#else
#define OPENDARTS_HOST_DEVICE
#endif

// Weight of the diffusion of a phase through a connection, w(P) with P = UPSAT_i * UPSAT_j, and dw/dP. ramp <= 0: the
// step at the tolerance (w = 1 for P > tol, else 0); ramp > 0: the C1 smoothstep x^2 (3 - 2x), x = P / (ramp tol),
// clamped to [0, 1]. The step makes the residual jump where a drying cell crosses the tolerance, so that a Newton
// iterate on either side can have no solution on its own side.
OPENDARTS_HOST_DEVICE inline value_t phase_existence_weight(value_t P, value_t tol, value_t ramp, value_t &dw_dP)
{
  dw_dP = 0;
  if (!(ramp > 0))
    return P > tol ? 1 : 0;
  const value_t width = ramp * tol;
  if (!(P > 0))
    return 0;
  if (P >= width)
    return 1;
  const value_t x = P / width;
  dw_dP = 6 * x * (1 - x) / width;
  return x * x * (3 - 2 * x);
}

class linear_solver_params
{
public:
  sim_params::linear_solver_t linear_type;          // Linear solver type
  index_t max_i_linear;                 // maximum number of linear iterations
  value_t tolerance_linear;             // tolerance for linear solver

  linear_solver_params()
  {
#ifdef OPENDARTS_LINEAR_SOLVERS
    linear_type = sim_params::CPU_SUPERLU;
#else
    linear_type = sim_params::CPU_GMRES_CPR_AMG;
#endif
    max_i_linear = 50;
    tolerance_linear = 1e-5;
  };
};

void write_vector_to_file(std::string file_name, std::vector<value_t> &v);

template <class T>
inline void numa_set(T *src, int value, index_t start, index_t end)
{
  memset(&src[start], value, (end - start) * sizeof(T));
}

template <class T>
inline void numa_cpy(T *dsc, T *src, index_t start, index_t end)
{
  memcpy(dsc + start, src + start, (end - start) * sizeof(T));
}

// instantiator helper class for <NC> template

template <template <uint8_t NC> class templated_t, uint8_t NC_START, uint8_t NC_STOP>
struct recursive_instantiator_nc
{
  static void instantiate()
  {
    templated_t<NC_START> a;
    recursive_instantiator_nc<templated_t, NC_START + 1, NC_STOP>::instantiate();
  }
};

// partial specialization to stop recusrion
template <template <uint8_t NC> class templated_t, uint8_t NC_STOP>
struct recursive_instantiator_nc<templated_t, NC_STOP, NC_STOP>
{
  static void instantiate()
  {
    templated_t<NC_STOP> a;
  }
};

// instantiator helper class for <NC, NP> template

template <template <uint8_t NC, uint8_t NP> class templated_t, uint8_t NC_START, uint8_t NC_STOP, uint8_t NP>
struct recursive_instantiator_nc_np
{
  static void instantiate()
  {
    templated_t<NC_START, NP> a;
    recursive_instantiator_nc_np<templated_t, NC_START + 1, NC_STOP, NP>::instantiate();
  }
};

// partial specialization to stop recusrion

template <template <uint8_t NC, uint8_t NP> class templated_t, uint8_t NC_STOP, uint8_t NP>
struct recursive_instantiator_nc_np<templated_t, NC_STOP, NC_STOP, NP>
{
  static void instantiate()
  {
    templated_t<NC_STOP, NP> a;
  }
};

// instantiator helper class for <NC, NP> template

template <template <uint8_t NC, uint8_t NP, bool... EFFECTS> class templated_t, uint8_t NC_START, uint8_t NC_STOP, uint8_t NP, bool... EFFECTS>
struct recursive_instantiator_nc_np_effects
{
  static void instantiate()
  {
    templated_t<NC_START, NP, EFFECTS...> a;
    recursive_instantiator_nc_np_effects<templated_t, NC_START + 1, NC_STOP, NP, EFFECTS...>::instantiate();
  }
};

// partial specialization to stop recusrion

template <template <uint8_t NC, uint8_t NP, bool... EFFECTS> class templated_t, uint8_t NC_STOP, uint8_t NP, bool... EFFECTS>
struct recursive_instantiator_nc_np_effects<templated_t, NC_STOP, NC_STOP, NP, EFFECTS...>
{
  static void instantiate()
  {
    templated_t<NC_STOP, NP, EFFECTS...> a;
  }
};

template <template <uint8_t NC> class exposer_t, typename pymodule_t, uint8_t NC, uint8_t NC_STOP>
struct recursive_exposer_nc
{
  static void expose(pymodule_t &m)
  {
    exposer_t<NC> e;
    e.expose(m);

    recursive_exposer_nc<exposer_t, pymodule_t, NC + 1, NC_STOP>::expose(m);
  }
};

// partial specialization to stop recusrion
template <template <uint8_t NC> class exposer_t, typename pymodule_t, uint8_t NC_STOP>
struct recursive_exposer_nc<exposer_t, pymodule_t, NC_STOP, NC_STOP>
{
  static void expose(pymodule_t &m)
  {
    exposer_t<NC_STOP> e;
    e.expose(m);
  }
};

// helper class to recursevely expose <NC, NP> templated classes

template <template <uint8_t NC, uint8_t NP> class exposer_t, typename pymodule_t, uint8_t NC, uint8_t NC_STOP, uint8_t NP>
struct recursive_exposer_nc_np
{
  static void expose(pymodule_t &m)
  {
    exposer_t<NC, NP> e;
    e.expose(m);

    recursive_exposer_nc_np<exposer_t, pymodule_t, NC + 1, NC_STOP, NP>::expose(m);
  }
};

// partial specialization to stop recusrion
template <template <uint8_t NC, uint8_t NP> class exposer_t, typename pymodule_t, uint8_t NC_STOP, uint8_t NP>
struct recursive_exposer_nc_np<exposer_t, pymodule_t, NC_STOP, NC_STOP, NP>
{
  static void expose(pymodule_t &m)
  {
    exposer_t<NC_STOP, NP> e;
    e.expose(m);
  }
};

// helper class to recursevely expose <NC, NP, THERMAL> templated classes

template <template <uint8_t NC, uint8_t NP, bool THERMAL> class exposer_t, typename pymodule_t, uint8_t NC, uint8_t NC_STOP, uint8_t NP, bool THERMAL>
struct recursive_exposer_nc_np_t
{
  static void expose(pymodule_t &m)
  {
    exposer_t<NC, NP, THERMAL> e;
    e.expose(m);

    recursive_exposer_nc_np_t<exposer_t, pymodule_t, NC + 1, NC_STOP, NP, THERMAL>::expose(m);
  }
};

// partial specialization to stop recusrion
template <template <uint8_t NC, uint8_t NP, bool THERMAL> class exposer_t, typename pymodule_t, uint8_t NC_STOP, uint8_t NP, bool THERMAL>
struct recursive_exposer_nc_np_t<exposer_t, pymodule_t, NC_STOP, NC_STOP, NP, THERMAL>
{
  static void expose(pymodule_t &m)
  {
    exposer_t<NC_STOP, NP, THERMAL> e;
    e.expose(m);
  }
};

// Recursive exposer helpers moved to interpolation library (recursive_exposers.h).
// Include that header directly where needed (e.g. via py_interpolator_exposer.hpp).

#endif
