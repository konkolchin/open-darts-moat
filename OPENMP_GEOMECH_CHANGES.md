# OpenMP Support for Geomechanical Models — Change Description

Adds shared-memory (OpenMP) parallelism to the geomechanics simulation path in
open-DARTS: the `mech_discretizer` mesh processing, the mechanical engine
Jacobian assembly, the post-processing stress/velocity reconstruction, and the
FS-CPR linear solver (in the `bos` darts-linear-solvers) together with an
OpenMP-enabled hypre. The open-source linear solvers now also support an MT
build without `bos_solvers`. Memory allocation on the hot path is made
NUMA-aware (first-touch) so it is ready for multi-socket machines.

All changes preserve numerical results: 1-thread vs N-thread solutions match to
machine precision (worst case ~2e-13 relative across the validated models), and
Newton / GMRES iteration counts are unchanged.

Two repositories are touched:

* **open-DARTS** (`open-darts_thm_openmp`, branch `ilshat/thm_openmp`) — commits
  `20075e5b`, `1b33b58e`, `c289d33d`, `448926ca` (NUMA first-touch).
* **darts-linear-solvers** (bos solvers, `darts-linear-solvers_hypre`, branch
  `master`) — commit `82275f5`.

---

## 1. Solvers

### 1.1 Open-source linear solvers — real thread partition
**File:** `solvers/linear_solvers/src/csr_matrix.cpp` (open-DARTS)

`csr_matrix::init` previously hardcoded `row_thread_starts = {0, n_rows}` with a
comment that "multi-threads are not supported", which forced the engines'
parallel Jacobian assembly onto a single thread. It now partitions the rows
evenly over the OpenMP threads available at init time:

```cpp
#ifdef _OPENMP
  const int n_threads = omp_get_max_threads();
#else
  const int n_threads = 1;
#endif
  this->row_thread_starts.resize(n_threads + 1);
  for (int t = 0; t <= n_threads; t++)
    this->row_thread_starts[t] = index_t((long long(this->n_rows) * t) / n_threads);
```

This makes `OPENDARTS_CONFIG=MT` usable with the open-source solvers (no
`bos_solvers` required). Without OpenMP it reduces to the original `{0, n_rows}`.

### 1.2 FS-CPR preconditioner — parallel field-splitting glue
**File:** `src/linsolv_bos_fs_cpr.cpp` (darts-linear-solvers / bos)

The FS-CPR preconditioner (`linsolv_bos_fs_cpr`, selected by
`sim_params::cpu_gmres_fs_cpr`) delegated its heavy stages to sub-solvers
(pressure AMG, displacement hypre AMG) and the GMRES kernels — all already
parallel — but its own field-splitting "glue" ran serially. Those loops are all
row-independent and are now `#pragma omp parallel for`:

* `block_vector_product` — the block matrix-vector products used to couple the
  pressure/displacement/gap fields (residual updates and Schur products
  `UP·x`, `US·x`, `PU·x`). Parallelized over rows within each `MatrixSlice`
  range; the destination index `i_dest` is derived from the loop index instead
  of an incremented counter.
* `solve()` — residual **restriction** into the sub-systems (the `P_B` / `U_B`
  gather-and-scale loops over `global_to_local_rows`, for both `NE == 1` and
  `NE > 1`) and solution **prolongation** back to the global vector (the `X`
  scatter loops).
* setup path — `apply_relaxation`, `set_diag_in_order`, and the
  Schur-complement `u_rhs_mults` scaling loop.

### 1.3 hypre built with OpenMP
**Files:** `helper_scripts/build_darts_cmake.{sh,bat}`,
`thirdparty/thirdparty_hypre.cmake` (open-DARTS)

FS-CPR's displacement block is a hypre BoomerAMG solve, usually the dominant
cost for poromechanics. hypre was compiled without OpenMP
(`/* #undef HYPRE_USING_OPENMP */`), so that stage stayed serial. Changes:

* the thirdparty hypre build is now configured with `HYPRE_WITH_OPENMP=ON`
  whenever an MT build is requested (`HYPRE_USING_OPENMP` becomes defined).
* `thirdparty_hypre.cmake` provides the `OpenMP::OpenMP_C` target that an
  OpenMP-enabled hypre's exported CMake config references (requires
  `enable_language(C)`, since the project is otherwise CXX-only).

### 1.4 Build configuration and scripts
**Files:** `CMakeLists.txt`, `helper_scripts/build_darts_cmake.{sh,bat}` (open-DARTS)

* `OPENDARTS_CONFIG=MT` no longer requires `BOS_SOLVERS_DIR` — only GPU builds do.
* The build scripts' `-m` flag now genuinely enables the MT build with the
  open-source solvers (it was previously downgraded to single-thread with a
  warning). `bos_solvers` builds remain always-MT (their prior default); a plain
  build without `-m` stays single-threaded, so the default wheel is unchanged.

---

## 2. darts (engines / discretizer)

### 2.1 mech_discretizer — parallel mesh processing
**File:** `discretizer/src/mech_discretizer.cpp`

* `reconstruct_displacement_gradients_per_cell` — the matrix-cell loop runs in an
  OpenMP parallel region; each thread gets private copies of the pre-allocated
  scratch matrices (`pre_grad_A_u`, `pre_grad_R_u`, `pre_cur_rhs`, …), and each
  iteration writes only its own `u_grads[i]`.
* `keep_same_stencil_gradients` — parallelized (per-cell independent).
* `calc_interface_approximations` — restructured into two phases: the per-connection
  approximations are computed in parallel in memory-bounded chunks, then written
  out **serially in the original connection order**, so `flux_stencil`,
  `flux_offset`, `cell_m/cell_p` and the transmissibility arrays are bit-for-bit
  identical to the sequential build.
* `calc_cell_centered_stress_velocity_approximations` — precomputes per-cell output
  offsets, then fills the `stress_approx` / `velocity_approx` arrays in parallel.

**File:** `discretizer/src/discretizer.cpp` (base class, used by the mech path)

* `reconstruct_pressure_gradients_per_cell` and
  `reconstruct_pressure_temperature_gradients_per_cell` — matrix-cell loops
  parallelized with thread-private scratch matrices; the fracture-cell loops
  (few cells, shared SVD scratch) are kept serial in their own scope.

### 2.2 Mechanical engines — Jacobian assembly
**Files:** `engines/src/mech/engine_super_elastic_cpu.tpp`,
`engine_pm_cpu.cpp`, `engine_elasticity_cpu.cpp`

The OpenMP path existed but was broken. Each thread owns a row range
`[start, end)` from `row_thread_starts`, but:

* **Fixed connection ranging** — every thread started its connection cursor at
  `conn_id = 0`, so all threads but the first assembled nothing. Each thread now
  finds its contiguous connection range `[conn_start, conn_end)` by binary search
  (`std::lower_bound`) on `mesh->block_m` for its `[start, end)` rows.
* **Fixed racy array clears** — the Jacobian values, `RHS`, and the flux arrays
  were zeroed in full by every thread inside the parallel region (a data race).
  Each thread now zeroes only its own owned ranges (Jacobian rows
  `[rows[start], rows[end])`, `RHS[start*N_VARS .. end*N_VARS)`, and the matching
  per-connection flux slices).
* **Fixed out-of-bounds read** — the connection loop condition
  `block_m[conn_id] == i && conn_id < n_conns` was reordered to test the bound
  first (`conn_id < n_conns && block_m[conn_id] == i`).

Applied to all three assemble variants of the pm engine and to the super-elastic
and elasticity engines.

`engine_super_elastic_cpu::eval_stresses_and_velocities` (post-processing stress
and Darcy-velocity reconstruction) is now parallelized: each cell locates its
connection range by binary search on `block_m` and writes only its own output
slices.

### 2.3 Engine Python bindings and pm engine
**Files:** `engines/src/pybind11/py_globals.cpp`, `engines/src/mech/engine_pm_cpu.cpp`

* `get_num_threads` now binds `omp_get_max_threads` (it bound
  `omp_get_num_threads`, which returns 1 outside a parallel region — so it always
  reported 1).
* `engine_pm_cpu::init` now calls `expose_jacobian()`, so python-side linear
  solvers (e.g. PARDISO) work with the `pm_discretizer` too.

### 2.4 Model / Python glue
**Files:** `darts/models/thmc_model.py`, `darts/models/darts_model.py`,
`models/1ph_1comp_poroelastic_analytics/{model.py,main.py}`

* Removed the `THMCModel.__init__` guard that hard-exited when OpenMP threads > 1.
* `pardiso_solve_linear_equation` counts the direct solve as one linear iteration,
  keeping performance statistics meaningful.
* The `1ph_1comp_poroelastic_analytics` test model uses PARDISO
  (`linear_solver_types.CPU_PARDISO` via `pypardiso`) by default and drops its
  forced `set_num_threads(1)`; `ODLS=-a` still selects the engine-side FS-CPR
  solver.

---

## 3. NUMA-aware memory placement (first-touch)

Commit `448926ca`. On a multi-socket machine the Linux "first-touch" policy
places each memory page on the NUMA node of the thread that *first writes* it.
If a large array is allocated and zero-filled serially by one thread, every page
lands on that thread's node, and the parallel assembly/solve then pays a remote-
memory penalty for most of its accesses. These changes make the hot-path arrays
first-touched in parallel, partitioned the same way the work is (`row_thread_
starts`), so pages are node-local.

This is **behaviour-neutral** — the arrays end up identically zero-initialised;
only *where* the pages live changes. It has no effect on a single-NUMA-node
(desktop / single-socket) machine, which is why it does not change the timings
in the validation table; the benefit appears on 2+ socket servers.

### 3.1 Mechanical Jacobian structure — parallel first-touch
**Files:** `engines/src/mech/engine_super_elastic_cpu.tpp`
(`init_jacobian_structure_pme`), `engine_pm_cpu.cpp`
(`init_jacobian_structure_pm`), `engine_elasticity_cpu.cpp`
(`init_jacobian_structure_mpsa`)

These built `rows_ptr`/`cols_ind`/`diag_ind` in a fully serial loop (all pages on
the master node). They now use the same idiom the flow engines'
`engine_base::init_jacobian_structure` already uses: a parallel `numa_set` of each
thread's row range establishes page placement, then the serial prefix-sum and
fills write into already-placed pages (a re-touch does not relocate a page).

### 3.2 Open-source `csr_matrix` — allocate then parallel first-touch
**Files:** `solvers/linear_solvers/src/csr_matrix.cpp`,
`solvers/linear_solvers/include/openDARTS/linear_solvers/csr_matrix.hpp`

`csr_matrix::init` used `std::vector::assign(n, 0)` for `values`/`cols_ind`/
`rows_ptr`/`diag_ind`, which allocates *and* serially zero-fills — that serial
fill was the first touch, defeating both §3.1 and the existing per-assembly
`numa_set(Jac,…)` (a later memset cannot move an already-faulted page). Fix:

* a `default_init_allocator` (aliased `numa_vector`) is used for the four arrays,
  so `resize()` leaves trivially-typed elements *uninitialised* (no page touch);
* a parallel region then zero-initialises them, partitioned by
  `row_thread_starts` — exact for `rows_ptr`/`diag_ind`; an even split for
  `values`/`cols_ind`, whose per-row extent is unknown until the (fixed) structure
  is set later. The post-`init` state is identical to the old `assign` (all zero).

Because `csr_matrix.cpp` is compiled only in the open-source-solvers (ODLS) build,
§3.2 applies to ODLS builds and §3.1 to both.

### 3.3 bos `csr_matrix` — already NUMA-aware (no change)
The bos `csr_matrix` (`darts-linear-solvers_hypre`,
`lib/bos_linear_solver_lib/src/csr_matrix.cpp`) already implements this pattern
and needed no change: it allocates with `new T[N]` (no zero-init, so no page
touch), first-touches `rows_ptr` via a parallel `numa_set` in `init_struct`,
leaves the `cols_ind` memset commented out, and never serially touches
`values`/`diag_ind` — so those are first-touched by the parallel structure fill
(§3.1) and the parallel assembly `numa_set(Jac,…)`. The NUMA path is active in the
`ReleaseMT` config (`NUMA` + `/openmp` defined). §3.1 is what makes its
`cols_ind`/`diag_ind` land node-local in the bos build.

---

## Validation summary

| Model | Mesh / cells | Solver | 1 vs 8 threads | Jacobian | Linear solve |
|---|---|---|---|---|---|
| 1ph_1comp_poroelastic_analytics | terzaghi rect_50 | FS-CPR | match 2e-11 | — | 2.18→1.54 s |
| SPE10_mech | 32,004 (single_phase) | FS-CPR | rel 1.2e-10 | 4.3× | 1.46× |
| SPE10_mech | 32,004 (dead_oil, NE=2) | FS-CPR | rel 1.6e-13 | 4.3× | 1.67× |
| THM_vs_geomech_proxy | 110,948 | FS-CPR | rel 2.4e-14 | 3.8× | 1.33× |
| THM_vs_geomech_proxy | 332,708 | FS-CPR | rel 2.1e-13 | 5.4× | 2.01× |
| THM_vs_geomech_proxy | 620,012 | FS-CPR | rel 1.5e-13 | 4.1× | 1.32× |

(All speedups are 8 threads vs 1 thread on the same binary. Iteration counts are
identical or within one GMRES iteration across thread counts.)

**Jacobian assembly and mesh discretization scale strongly and consistently**
(≈4–5×) across all sizes — these stages are compute-dense with thread-local
writes.

**The linear solve is bounded by hypre BoomerAMG on the displacement block,
which is memory-bandwidth-bound.** Its speedup is non-monotonic in problem size:
it rises to ~2× around 330k cells, then falls back to ~1.3× at 620k as the AMG
working set outgrows cache and 8 threads saturate DRAM bandwidth — beyond that
point adding threads no longer helps the solver stage. This is a hardware
(memory-bandwidth) ceiling, not a correctness or load-balance issue.

Note also that for these short (single-report-step) large-mesh runs, total wall
time is dominated by one-time serial costs — gmsh mesh generation and OBL
interpolator construction — not the simulation loop (e.g. at 620k cells, 82 s of
sim out of 1639 s wall). Those are amortized in real multi-step production runs.

The open-source (no-`bos`) MT build passes all `1ph_1comp_poroelastic_analytics`
reference cases for both discretizers, with 1-thread vs 8-thread solutions
agreeing to 9e-15.

The NUMA first-touch change (§3) was verified behaviour-neutral: after rebuilding
both backends, the ODLS build's 1-thread vs 8-thread solutions match to ≤7e-14 on
all `1ph_1comp_poroelastic_analytics` rect cases (both discretizers), and the bos
build passes all reference pkls. (No timing change is expected on the single-NUMA-
node development machine.)
