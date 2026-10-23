# Native fluid-space operators: traced operator programs for mineral chemistry

Design proposal, October 2026. Follow-up of the fluid-space evaluation of element-based
reactive flow (`ElementBasedReactiveFlow(fields_mode='table')`, MR !328). Line numbers
refer to `open-darts-small-fixes` for `engines/` and `interpolation/`, and to
`open-darts-minerals` for `darts/` and the minerals-branch fixes.

Status (October 2026): phases P0-P2 of section 13 are implemented in a reduced form. The
composition is `FluidSpaceOperators.compose_expr(A, x, f)` (`A` is `DualAlgebra` or the
tracer's `TapeBuilder`, in place of the `ctx` API), traced by
`darts/physics/base/op_program.py` and run by `operator_set_program_evaluator`
(`interpolation/include/op_program.hpp`: OpenMP tiles on the host, a CUDA kernel on a GPU
fields table), selected with `ElementBasedReactiveFlow(composer='native')`. Not
implemented: the `CHK` codes (a non-finite output returns -2, a finite `vol_sum <= 0` is
accepted), the deferred device status (the device entry reads its status once per call),
the GPU adjoint test, and phases P3-P8, among them `retrace` / `set_param`: a program keeps
the constants of the laws as they were when it was traced.

## 1. Summary and decision

The fluid-space evaluation removed the mineral axes from the OBL table: the table spans
pressure and the fluid element fractions, and the operators that depend on the minerals
(accumulation, kinetic source, permeability multiplier) are composed per cell. The
composition runs in Python with vectorised dual numbers (`FluidSpaceOperators.compose`).
A full-grid call costs 7-7.6 us per cell (about 5 us of it composition, the rest the
table wrapper), and the engine makes about 1.25 full-grid calls per Newton iteration,
plus a small call for the well blocks. On GPU every call also crosses PCIe. In a
200x200 run on one A100 the composition takes 49% of the wall time, and the table wrapper
another 16% (20% with flashes). At 1e8 cells the composition alone would take about a
quarter of an hour per Newton iteration.

Decision: **the composition stays written once in Python, is traced into a straight-line
operator program, and is executed natively, on CPU and GPU, by a physics-free operator
set that writes the engine's operator arrays directly.**

* The physics is one Python function, `mineral_program(ctx)`, written against a small
  `ctx` API that mirrors the dual-number operations. Run on dual numbers it is the
  reference composer, IEEE-equal to today's `compose`. Run on a tracer it yields an
  operator program: a few hundred bytes of SSA instructions with constants, gradient
  masks and a register allocation.
* A native operator set, `operator_set_program_evaluator`, evaluates the fluid-space
  table at `y = x[y_axes]` and interprets the program per cell with forward-mode duals:
  an OpenMP loop over tiles of 16 cells on CPU, and a CUDA kernel with one lane per
  gradient column on GPU. It writes `op_vals_arr`/`op_ders_arr` in the engine layout and
  implements both the host and the device entry points. There is no Python and no host
  round trip on the per-Newton path; Python only runs to generate supporting points of new
  hypercubes, as for every OBL physics.
* On GPU, the program kernel is the dedicated assembly-phase kernel. It runs inside
  `engine_base_gpu::evaluate_operators_d`, on the engine stream, immediately before
  `assemble_jacobian_array_kernel`. The assembly kernels in `engine_super_cpu.tpp` and
  `engine_super_gpu.tpp` are unchanged. Fusing the mineral terms into them saves at most
  0.2-1% of a Newton iteration (section 10.5), so fusion is only an option behind a gate.
* The engines get small changes that do not depend on the physics:
  * one evaluation per unique operator set, which removes the separate well-block call;
  * failure codes propagated, including a deferred device status;
  * a layout guard.

  Opt-in storage policies cut the per-cell operator memory for more than 1e7 cells per
  device.
* Once the composition is native, the fields table becomes the main CPU cost. The design
  therefore includes four table changes:
  * slots trimmed to what the program reads (81 to 26 or 36, padded to 30 or 41);
  * interpolation in blocks of operators;
  * a parallel hit path in the CPU adaptive interpolator;
  * a projected input/output mode that reads the engine state and writes engine operator
    slots directly.

A prototype of the tracer and both executors was run on the three-mineral composition
(section 11):

* **Parity:** on synthetic states the CPU executor equals the dual-number composer
  exactly. The GPU executor differs only in the `pow`-based permeability row, by at most
  2 ulp.
* **Speed:** the composition costs 0.84-0.92 us/cell on one CPU core (0.074 us/cell on
  16 threads) and 7.5 ns/cell on an A100, against about 5 us/cell for the Python
  composition.
* **200x200 GPU run:** projected to drop from 63 to about 22 minutes, after which the
  linear solver dominates.

## 2. Requirements and non-goals

Requirements:

| Requirement | Target |
| --- | --- |
| Composition cost, CPU | <= 1 us per cell per call on one core, scaling with OpenMP to the memory bandwidth |
| Composition cost, GPU | <= 10 ns per cell per call on an A100, no per-cell host<->device traffic |
| Operator stage (table + composition) per Newton iteration | <= 10% of the Newton iteration from 1e4 to 1e7 cells per device |
| Exactness | Values and Jacobian are the exact derivative of the composed interpolant. Native vs Python reference: equal for arithmetic and select rows, a few ulp for transcendental rows (section 12) |
| Flexibility | Laws, terms, stoichiometry, constants and per-cell parameters can be changed from Python without rebuilding C++/CUDA. The physics has one source |
| Integration | Uses the existing OBL tables, supporting-point generation (`ParallelEvaluator`), `operator_set_gradient_evaluator_iface`, `engine_super` templates and `PhysicsBase` wiring. Other physics are unaffected |
| Portability | Wheels need no compiler at run time and no new runtime dependency |

Non-goals:

* **Distributed memory.** For 8 variables a cell needs about 14-17 KB: operator arrays
  5.2 KB, Jacobian 2.6-3.6 KB, ILU(0) factors as much again, GMRES(50) basis 3.2 KB,
  other engine arrays about 1 KB. So 1e8 cells need 1.4-1.7 TB and a domain-decomposed
  engine. This design keeps everything per cell and partition-local so it carries over,
  and section 10.4 reduces the operator share of the per-cell memory.
* **Minerals that the flash reads.** This covers equilibrium minerals and, more
  generally, any mineral-dependent passthrough operator. The split requires that the
  flash and every passthrough operator ignore the mineral entries; section 4 extends
  today's probe accordingly.
* **Thermal chemistry.** The program and executors do not depend on the physics and
  would take a temperature axis in `y_axes`, but the thermal composition is not designed
  here.
* **History fields** (`n_history > 0`). The native op set rejects them, as `fields_mode`
  does today.

## 3. Current state and measured costs

Data flow per Newton iteration today (`fields_mode='table'`, GPU engine):

1. `engine_base_gpu::evaluate_operators_d` (`engines/src/engine_base_gpu.cpp:160-196`)
   calls `evaluate_with_derivatives_d` of each region's op set. For the chemistry op set,
   the host mirror of `operator_set_gradient_evaluator_cpu` copies indices and states to
   the host, calls Python, and copies 65 values plus 65x8 derivatives per cell back.
2. `FluidSpaceOperators.evaluate_with_derivatives` gathers `y` and calls the fields table
   (an 81-slot 5-D CPU table). It then builds dense `(n, 65, 8)` arrays, runs the
   dual-number algebra and scatters into the engine arrays.
3. `assemble_jacobian_array_kernel` reads the operator arrays.

The same op-set object is registered for the reservoir and the well blocks
(`acc_flux_w_itor = acc_flux_itor[0]`). Each assembly therefore makes one call over the
reservoir blocks and one over the well segments. That gives 2.5 calls per Newton
iteration, of which about 1.25 cover the grid. With the host mirror, the small well
call still copies the full state array, because the mirror sizes it to the largest index
plus one.

Measured (2D carbonated water, calcite + dolomite + magnesite, Reaktoro):

| Grid (GPU A100) | Wall | Python composition | Table wrapper (incl. flashes) | Linear solver | Newton its |
| --- | --- | --- | --- | --- | --- |
| 25x25 | 82 s | 18 s (22%) | 19 s (11 s) | 31 s | 2837 |
| 50x50 | 283 s | 92 s (33%) | 66 s (25 s) | 96 s | 4323 |
| 100x100 | 1075 s | 476 s (44%) | 212 s (55 s) | 316 s | 6425 |
| 200x200 | 3795 s | 1862 s (49%) | 742 s (127 s) | 972 s | 7259 |

At 200x200 composition and wrapper together cost (1862 + 742 - 127) / 7259 / 4e4 =
8.5 us per cell per Newton iteration.

Per call at 10,000 cells (100x100 state) the total is 70-76 ms:

| Part | Time per call |
| --- | --- |
| Dense `(n, 65, 8)` gradient array, table operators copied in | about 26 ms |
| Table wrapper (8.7 ms interpolation, 6 ms buffer allocation, about 7 ms checks and reshapes) | 21-24 ms |
| Dual-number algebra | 17 ms |
| Copy into the engine arrays | 7 ms |

That puts the composition alone at about 5 us/cell. numpy-level fixes were measured at
no more than 1.5x in total. The cost is intrinsic: dense temporaries, Python dispatch,
one thread under the GIL.

### 3.1 Pre-existing issues found while designing this

1. **Passthrough operators that depend on minerals.** `PropertyContainer` evaluates the
   capillary pressure on `sat_overall`, the phase volume fractions of the whole mixture
   including solids (`darts/physics/chemistry/property_container.py`, around 165-192).
   With a non-zero Pc law, `PC_OP` therefore depends on the minerals. The fluid-space
   path copies it from the zero-mineral table, so the result differs from the full-state
   OBL path. The one-time probe (`fluid_space.py:245-263`) checks only the flash.
   `carbonated_water` sets no Pc law and is not affected.
2. **The GPU interpolators' host entry zeroes rows it was not asked for.**
   `operator_set_gradient_evaluator_gpu::evaluate_with_derivatives`
   (`interpolation/src/evaluator_iface.cpp:48-80`) allocates zero-initialised device
   arrays of full size, evaluates the requested rows and copies the whole arrays back.
   With separate reservoir and well op sets, the second host call wipes the rows of the
   first. This hits host-side evaluation on GPU builds, for example the adjoint driver
   (`engine_base.cpp:759, 853`). It was found by reading the code and is not reproduced
   yet.
3. **Evaluator failures are ignored in `open-darts-small-fixes`.** On a negative return
   code, `assemble_linear_system` returns 0 (`engine_base.cpp:3190-3203`,
   `engine_base_gpu.cpp:237, 498`). The minerals branch already propagates the code on
   both paths. `init_base` ignores the return codes of the initial evaluation.

## 4. The composition contract

State (NC = 8 components, NP = 2, isothermal):
`x = [p, z_CaCO3, z_CaMg(CO3)2, z_MgCO3, z_Ca, z_Mg, z_C, z_O]`. The mineral entries
(`s_axes = [1, 2, 3]`) are overall mole fractions; the fluid entries
(`f_axes = [4, 5, 6, 7]`) are fluid-normalised element fractions, and H closes the fluid
composition. The table axes are `y_axes = [0, 4, 5, 6, 7]`.

Operator slots (`engines/src/engine_super_cpu.hpp:46-69`), N_OPS = 65:

| Operator | Slots |
| --- | --- |
| ACC | 0-7 |
| FLUX | 8-23 |
| DENS | 24-25 |
| UPSAT | 26-27 |
| GRAD | 28-43 |
| KIN | 44-51 |
| GRAV | 52-53 |
| PC | 54-55 |
| MULT | 56 |
| LAMBDA | 57-58 |
| SAT | 59-60 |
| ENTH | 61-62 |
| TEMP | 63 |
| PRES | 64 |

The table returns these fields at `y`, each with its gradient `dF/dy` (the multilinear
interpolant's):
* the reservoir operators evaluated at zero mineral content;
* the fluid molar volume `v_f`;
* the kinetic fields: one surface rate `R_m` per mineral (`kinetic_fields='rates'`, the
  default), or `L`, log10 of the `kin_state` entries the kinetic laws read
  (`kinetic_fields='log_kin_state'`; for the Palandri-Kharaka laws of the three minerals:
  the three `SR`, `a(H+)` and `a(CO2)`).

With `'log_kin_state'` the composition evaluates the kinetic laws on `10^L`. `log SR` is
affine in the log activities, so `SR_dolomite = K SR_calcite SR_magnesite` (`K > 1`) holds
between the table nodes as at them, while interpolated rates can dissolve dolomite where
calcite and magnesite precipitate. It is not the default: in the first interval of an
axis, whose node at the composition floor has saturation ratios orders of magnitude below
the next node's, the interpolated `L` moves the saturation point away from the flash's.

The composed operators use `S = sum_m z_s,m`, `rho_s,m = rho_m(p) / Mw_m` and the closure
`z_f,last = min(max(1 - sum z_f, eps), 1 - (nc-1) eps)`:

```
vol_sum = (1 - S) v_f + sum_m z_s,m / rho_s,m          rho_t = 1 / vol_sum
ACC_m   = z_s,m rho_t                                    (minerals)
ACC_i   = (1 - S) z_f,i rho_t                            (fluid elements, incl. the closure)
sat_m   = z_s,m / rho_s,m * rho_t
R_m     = R_m(y), or law_m(10^L(y)) with 'log_kin_state'   (surface rate, mol/m2/s)
rate_m  = -area_m(sat_m) * rho_s,m * R_m * 86400
KIN_i   = sum_m stoich[m, i] * rate_m
MULT    = permporo((1 - S) v_f rho_t)
```

Row classes:

| Class | Rows (3 minerals) | Derivative columns |
| --- | --- | --- |
| Composed | ACC 0-7, KIN of the reacting elements, MULT: 16 rows | all 8 |
| Passthrough (table) | FLUX of the 5 fluid elements x 2 phases (10), DENS 2, UPSAT 2, GRAV 2, PC 2, LAMBDA 2, SAT 2: **22 rows**; GRAD of the fluid elements (10) when diffusion is on: **32 rows** | the 5 y-columns; exact zeros in the 3 mineral columns |
| Declared zero | FLUX/GRAD of the solid components, KIN of non-reacting elements, ENTH and TEMP when isothermal | none |
| State | PRES = p | e_0 |

Today the PRES row is the interpolant of p, which is not exactly p, and `engine_super`
does not read `PRES_OP`. The PRES row is therefore excluded from parity comparisons.

The Jacobian is the exact derivative of this composed interpolant: forward-mode
derivatives through the chain `y = x[y_axes]`, the product and quotient rules and the
laws. As with any OBL operator, derivatives are one-sided at hypercube faces and at
`min`/`max` ties. The tie rules are those of the dual numbers: `minimum` keeps the first
argument when `a <= b`, `maximum` when `a >= b`.

Precondition: no passthrough row may depend on the mineral entries (see 3.1, item 1). At
construction the probe, which today checks only the flash, is extended to every
passthrough slot. It evaluates `ReservoirOperators` at zero and at non-zero mineral
content. A slot that differs is either rejected with a message or routed to the program,
where it can use the mineral entries.

## 5. Architecture

### 5.1 Layers

| Layer | Where | Owns |
| --- | --- | --- |
| L0 Physics source | `darts/physics/chemistry/fluid_space.py`: `mineral_program(ctx)` and the overridable laws | The composition, written once |
| L1 Program compiler | `darts/physics/base/op_program.py` (new): tracer, optimiser, register allocation, validation, numpy reference executor | The operator program (`OpProgram`) |
| L2 Native executors | `interpolation/include/op_program/`, `interpolation/src/op_program/` (new): `op_program`, `op_program_exec_cpu<NV>`, `op_program_kernel<NV>` | Per-cell interpretation |
| L3 Native operator set | `operator_set_program_evaluator` (new; implements `operator_set_gradient_evaluator_iface` directly, host and device entry points) | Fields source, program, scratch, status, statistics |
| L4 Fields table | Existing adaptive CPU/GPU interpolators, with the changes in section 9 | Hypercubes, supporting points via `evaluate_batch` / `ParallelEvaluator` |
| L5 Engines | `engine_base`, `engine_base_gpu`, `engine_super_cpu/gpu` with the changes in section 10 | `X`, operator arrays, assembly |

The operator set does not depend on the physics: it knows the state stride, the table
axes, the program and the slot routing, and nothing about minerals. The removed
`operator_composition_cpu_interpolator` (added in 1bb61ebf, removed in e372f5b7) followed
the same split ("user physics is prescribed in Python, C++ only executes it"). It could
only express sums of products, ran on CPU only and needed a full-state inner table. The
operator program is a strict superset: it adds division, laws, select, checks, a
fluid-only table and a device path.

### 5.2 Per-Newton data flow

```
                    GPU engine                                      CPU engine
X_d ─► [check] all cells: key, hash probe                X ─► phase 1-2 over the batch: keys,
         │  existing status read: miss count                  misses ─► evaluate_batch (Python)
         │  misses ─► evaluate_batch (Python, workers)        │
         ▼                                                     ▼
       per chunk of 32k cells:                             per tile of 16 cells:
       [table]   passthrough rows ─► op_vals_d/op_ders_d     interpolate table slots
                 v_f, R_m (+ y-grad) ─► aux (192 B/cell)     passthrough rows ─► op arrays
       [program] composed rows ─► op_vals_d/op_ders_d        run program on the tile
                 failure bits ─► device status word          composed rows ─► op arrays
         ▼                                                     ▼
       assemble_jacobian_array_kernel (unchanged)          assemble_jacobian_array (unchanged)
       RHS copy to host (existing sync): status word read  return code of the op set
       ─► negative code from assemble_linear_system
```

GPU details:

* **Check stage.** The check kernel runs over all requested cells, because its miss
  count gates point generation. Its status read is the one the GPU interpolator already
  does.
* **Chunked stages.** Only the table and program kernels run per 32k-cell chunk, so a
  chunk's aux records and operator-value lines stay in the 40 MB L2 between the kernels.
* **Failure flags.** Table lookup failures (today the table kernels only `printf`) and
  program failures (non-finite outputs, `CHK` violations) set bits in a device status
  word.
* **Deferred read.** The engine reads the word together with the synchronous RHS copy
  that already follows the assembly (`engine_base_gpu.cpp:251`). If any bit is set,
  `assemble_linear_system` returns the negative code before the linear solve of the same
  Newton iteration, so the step is never solved with a bad Jacobian. This needs a virtual
  `get_deferred_status()` on the evaluator interface (default 0). The alternative is one
  extra 4-byte synchronisation per call, about 10-20 us.

On CPU one thread handles a whole tile, so the table and the program are fused and the
tile's fields never leave L1; failures are returned directly.

### 5.3 Why the operator-set seam, and how it is part of the assembly

The engines evaluate operator sets at several call sites:
* the initial evaluation in `init_base`;
* Newton (`engine_base.cpp:3190, 3200`);
* `test_assembly` (3121);
* the adjoint driver (759, 853);
* the thermal correction (`engine_super_cpu.tpp:968`);
* `engine_base_gpu::evaluate_operators_d`;
* the Python callers of `acc_flux_itor`.

An operator set covers all of them by construction. An engine-side transform stage at
the same pipeline position would need a hook at every site, and a missed site would feed
raw table fields into the 65-op layout.

Every operator has to be materialised once per cell before the assembly in any case:
* The assembly needs the MULT, FLUX, GRAV, PC and LAMBDA rows of both cells of every
  connection (`engines/src/engine_super_cpu.tpp:318-464`).
* The GPU assembly kernel runs 64 threads per cell for 8 variables
  (`engines/src/engine_super_gpu.tpp:406-470`).

Computing the composition inside the assembly would repeat it per connection or per
(equation, variable) thread. The program kernel is therefore the assembly-phase kernel
that the mineral terms need. It runs in the "jacobian assembly / interpolation" timer
node, immediately before `assemble_jacobian_array_kernel`.

## 6. Python interface

### 6.1 One source for the composition

```python
# darts/physics/chemistry/fluid_space.py
def mineral_program(ctx):
    """Element-based reactive flow with kinetic minerals: composed ACC, KIN and MULT."""
    p, z_s, z_f = ctx.x[0], ctx.xs(ctx.s_axes), ctx.xs(ctx.f_axes)
    eps = ctx.table_param('eps_z')                 # also used by the table: immutable at run time
    z_f.append(ctx.minimum(ctx.maximum(1.0 - ctx.sum(z_f), eps), 1.0 - (ctx.nc - 1) * eps))
    v_f = ctx.field('v_f')
    rho_s = [ctx.law('rock_density', k)(p) / ctx.param(f'Mw_{k}') for k in ctx.minerals]
    S = ctx.sum(z_s)
    vol_s = [z / r for z, r in zip(z_s, rho_s)]
    vol_sum = (1.0 - S) * v_f + ctx.sum(vol_s)
    ctx.require(vol_sum > 0.0, code=-3)            # CHK: sets the status, returns -3
    rho_t = 1.0 / vol_sum
    out = {ctx.ACC_OP + m: z_s[m] * rho_t for m in range(ctx.n_min)}
    out.update({ctx.ACC_OP + ctx.n_min + i: (1.0 - S) * z * rho_t for i, z in enumerate(z_f)})
    for m, k in enumerate(ctx.minerals):
        rate = ctx.hook('rate_law')(ctx, m, vol_s[m] * rho_t, rho_s[m], ctx.field('R', m))
        for i, nu in ctx.stoich_nonzeros(m):
            ctx.accumulate(out, ctx.KIN_OP + i, nu * rate)
    out[ctx.MULT_OP] = ctx.hook('perm_mult')(ctx, (1.0 - S) * v_f * rho_t)
    return out
```

`ctx` has two implementations with the same surface:

* **`DualContext(X, F, dF, block_idx)`** evaluates on `Dual` arrays. `block_idx` is
  needed for `ctx.cell`.
  * `FluidSpaceOperators.compose(X)` becomes `run(mineral_program, DualContext(...))`.
    With the default hooks it is IEEE-equal to today's `compose`: negation commutes with
    rounding and multiplication is commutative, so results differ at most in the sign of
    zero.
  * It is the `composer='python'` backend, the oracle of the tests, and the reference for
    the check mode.
* **`TraceContext`** records the same calls into an `OpProgram` (section 7).

The default hooks reproduce today's physics:
* `rate_law` returns `-law('surface_area', k)(sat) * rho_s * R * 86400`;
* `perm_mult` returns `law('permporo')(phi)`.

Users override them by subclassing `FluidSpaceOperators` or by passing a program
function.

### 6.2 Configuration

```python
physics = ElementBasedReactiveFlow(timer, elements, phases, axes_step,
                                   extrapolation_flag=False,     # required by the fluid-space fields
                                   fields_mode='table',
                                   composer='native',            # 'native' | 'python' | 'check'
                                   operators_class=FluidSpaceOperators,
                                   program=mineral_program)
```

The program is traced and executed in the main process only. `ParallelEvaluator` workers
rebuild the model (`ModelEvaluatorFactory`: `model_cls(*init_args)` followed by
`physics.set_operators()`) and never run `set_interpolators`. They therefore stay
layout-free:
* A worker returns the full vector of fields for each supporting point. One flash yields
  them all, so the cost is the same.
* The main-process wrapper selects the tabulated slots, asserts the declared zeros and
  inserts the points.

The alternative would be to send a field list to the workers and check a layout hash on
every batch. A mismatch must then fail hard, because the pool's fallback after a worker
exception is serial evaluation with only a warning (`parallel_evaluator.py:519-530`),
which would silently run 32 workers' flashes on one core.

`composer='check'` runs the native path and compares a sample of rows with the
dual-number reference:
* Default sample: 256 cells every 50 assemblies.
* When: from the Python Newton loop after `assemble_linear_system`, on host copies of the
  sampled rows and their table values.
* Criterion, per row: `|d| <= rtol * max|row| + atol`. An elementwise relative test would
  false-alarm on cancellations, for example KIN rows that sum dissolution and
  precipitation of similar size.
* Thresholds: `rtol = 0` on CPU arithmetic rows, 1e-13 otherwise.
* On a violation it reports the slot and the cell; it raises only if configured to, and
  never inside the assembly.

### 6.3 Control surface

```python
class GatedRates(FluidSpaceOperators):
    params = {'sat_min': 0.0}                          # user parameters with defaults

    def rate_law(self, ctx, m, sat, rho_s, R):
        area = ctx.law('surface_area', ctx.minerals[m])
        return -area(ctx.maximum(sat - ctx.param('sat_min'), 0.0)) * rho_s * R * 86400.0

physics = ElementBasedReactiveFlow(..., composer='native', operators_class=GatedRates)

opset = physics.acc_flux_itor[0]                       # operator_set_program_evaluator
print(opset.program.disassemble())                      # 'r20 = div r9, r20 ; cols {0..7}' ... 'store op[56] <- r8'
print(opset.explain())                                  # routing, registers, bytes/cell, table slots
opset.set_param('sat_min', 1e-6)                        # runtime parameter (LDP): no retrace
opset.set_cell_data('area_mult', arr)                   # per-block input (LDC), length n_blocks incl. wells
physics.set_law('surface_area', mineral_key, lambda s: 0.925 * (s + 1e-6) ** (2 / 3) - 0.925e-4)
physics.set_law('permporo', ctx_table1d(kozeny_carman, lo=0.0, hi=1.0, n=4097))   # non-traceable law
physics.retrace(region=0)                               # after editing a law or hook: ~1 ms
report = opset.verify(X_sample, block_idx_sample)       # native vs dual reference on given rows
opset.stats()                                           # calls, cells, ns/cell (table, program), misses, failures
```

Rules:

* **Parameter registry.** It is built from the property container: `Mw_<component key>`
  for each mineral (keys as in `prop.minerals`, e.g. the component names), plus the user
  parameters declared on the operators class with their defaults. Unknown names raise
  `KeyError`. Table parameters (those the fields evaluator also reads, such as `eps_z`,
  which enters `ReservoirOperators.get_overall_composition`) are immutable at run time;
  changing one rebuilds the table.
* **Changes take effect only at timestep boundaries.** This applies to `set_param`,
  `set_law`, `retrace` and `set_cell_data`. The accumulation residual is
  `PV * (ACC(X) - ACC_n)` with `ACC_n` from the previous program
  (`engine_super_cpu.tpp:233`, `engine_super_gpu.tpp:457`). A change that enters `rho_t`
  would otherwise create a spurious mass source. At the boundary the op set re-evaluates
  `op_vals_arr_n` (and `op_vals_arr_n_d`) at `X_n` with the new program, through a new
  engine call `refresh_old_operators()`. Mid-timestep calls are queued.
* **`table1d` replaces the law in both contexts.** `DualContext` evaluates the same
  monotone cubic Hermite approximant as the native code, so the check mode compares like
  with like. Knots go to global memory (a 4097-knot table is 65.5 KB, more than the
  constant bank).
* **Outputs for reporting.** Fluid-only output properties (species fractions,
  activities, saturation ratios: tens of fields for a carbonate system) go to a separate,
  report-only 5-D output table on the same grid, filled by the same supporting-point
  evaluation (one flash serves both tables). Mineral-dependent outputs (porosity, mineral
  volume fractions, rates) are `OUT` instructions of an explicit
  `evaluate_outputs(X)` pass at the converged state; on GPU they are copied to the host
  on request. The Newton-path table keeps its slot count, and VTK output of a fields-mode
  run no longer needs the 8-D property table (6.24M flashes at 25x25).

### 6.4 Tracing rules

The program uses arithmetic operators on traced values and the `ctx` functions:
* `ctx.exp`, `ctx.log`, `ctx.sqrt`, `ctx.pow` (constant exponent);
* `ctx.minimum`, `ctx.maximum`, `ctx.where`;
* comparisons that return masks (`<`, `<=`, `>`, `>=`);
* `ctx.logical_and`, `ctx.logical_or`, `ctx.logical_not`, with comparisons involving NaN
  false as in IEEE;
* `ctx.sum`, `ctx.require`.

numpy functions are accepted only if `Dual` handles them identically. Today `np.exp`,
`np.log`, `np.sqrt` and `np.power` work on `Dual` through numpy's object loop. On the
other hand `np.minimum` and `np.maximum` raise, and `np.where` returns an object array.
P0 either adds `__array_ufunc__` / `__array_function__` to `Dual` with the dual tie rules,
or the tracer rejects those numpy calls with a hint to use `ctx`. A test asserts that
every construct the tracer accepts also runs on `Dual`.

Conversions of traced values to `bool` or `float` raise `TraceError` at construction,
naming the law and the line. A Python branch on a constant attribute is baked in at trace
time and needs a retrace when the attribute changes.

Laws that cannot be traced (external libraries, iterations) can:
* be rewritten with `where`;
* become a `table1d`;
* move into the fields table when they depend only on `y`.

The existing `_probe_laws` check already rejects non-arithmetic laws, so the shipped laws
trace.

## 7. Operator program and tracer

`OpProgram` (Python) and `op_program` (C++ POD) hold:

* **Instructions:** `int32[n, 4]` (opcode, dst, a, b) with an immediate pool.
* **Opcodes:**

  | Group | Opcodes |
  | --- | --- |
  | Loads | `LDX k` (state, gradient e_k), `LDF j` (field value, gradient on `y_axes`), `LDP k` (runtime parameter), `LDC k` (per-block data), `CONST` |
  | Arithmetic | `ADD`, `SUB`, `MUL`, `DIV`, `NEG`, `POWC`, `EXP`, `LOG`, `SQRT` |
  | Comparisons and masks | `LT`, `LE`, `GT`, `GE`, `AND`, `OR`, `NOT` |
  | Select | `SEL` (with the dual tie rules) |
  | Laws | `T1D` (`table1d`) |
  | Checks | `CHK r, code`: sets a status bit when the mask is false or the value is non-finite |
  | Stores | `STO slot`, `ACC slot` (accumulate), `OUT k` (report output) |
* **Gradient masks:** static bitsets over the `NV` columns, per register. A state load k
  gives {k}, a field gives `y_axes`, binary ops take the union. Executors skip structural
  zeros and store them as +0.0.
* **Passes:**
  * hash-consing CSE at trace time;
  * dead-code elimination and constant folding;
  * only exact peepholes (`x*1`, `x*(-1)` to `NEG`, immediate operands);
  * store-at-definition scheduling;
  * linear-scan register allocation.
* **Validation:**
  * every operator slot of every cell is written exactly once: by `STO`/`ACC`, by a
    passthrough route, as a declared zero or as a state row;
  * register and slot bounds;
  * the engine layout (N_OPS, ACC_OP, KIN_OP, MULT_OP, N_VARS), taken from
    `engine.get_layout()`.
* **Structural hash:** excludes the constant values. It is used for logs and to select
  ahead-of-time specialisations. It is never part of the fields-table cache tag
  (section 9.5), so editing a hook does not invalidate the supporting points.

The dual operations are replayed exactly:
* `MUL` gives `a'*b + b'*a`;
* `DIV` gives `inv = 1/b`, `val = a*inv`, `der = a'*inv - b'*(val*inv)`;
* sums are left folds.

The DualContext oracle raises on a failed `CHK` with the same code.

Prototype trace of the three-mineral composition: 102 SSA nodes, 118 instructions
including 16 stores, 21 registers, about 1.2 kflop per cell, mean 4.45 live gradient
columns per register.

## 8. Native executors

### 8.1 CPU: `op_program_exec_cpu<NV, B>`

* **Tiling:** OpenMP over tiles of `B = 16` cells of the requested block list. Each
  thread has an SoA register file `val[R][B]`, `der[R][NV][B]` (24 KB for R = 21,
  NV = 8), resident in L1.
* **Dispatch:** the outer loop runs over instructions and the inner `omp simd` loop over
  the tile, so dispatch costs about 0.1 ns per cell and instruction. Gradient loops visit
  only the columns in the instruction's mask.
* **Stores:** each store writes the value and the 64-byte derivative row in the engine
  layout `((block*N_OPS + op)*N_VARS + var)`. Optionally, rows of consecutive cells are
  streamed with 16-byte non-temporal stores (`_mm_stream_pd`). That needs no change to the
  allocation of the engine arrays, which are `std::vector` behind `value_vector` and the
  evaluator interface.
* **Failures:** non-finite stored outputs and failed `CHK` set a per-thread flag; the
  call returns -2 (non-finite) or the `CHK` code (-3 for `vol_sum <= 0`).
* **Compilation:** the file is compiled with `-ffp-contract=off -fno-math-errno`. In the
  fused tiles of section 9.4 the interpolation itself stays in the interpolator's
  translation unit (`interpolate_prepared`), with that unit's flags. GPU builds add
  `-march=native` globally, and g++ 13 contracts the interpolation arithmetic into FMA.
  Keeping the units separate keeps the table rows equal to the standalone interpolator.
* **Templates and determinism:** templated only on `NV` (1..16); N_OPS is a runtime
  stride. Results do not depend on the thread count, because there are no cross-cell
  reductions.

### 8.2 GPU: `op_program_kernel<NV, CPB>`

* **Lane mapping:** one lane per gradient column, with `L = next power of two >= NV`
  lanes per cell, so a cell never spans two warps. That is 8 lanes for NV = 8 and 16 for
  NV = 9, where the idle lanes skip the derivative stores. `CPB = 128 / L` cells per
  128-thread block.
* **Values and derivatives:** values are computed redundantly by the lanes of a cell
  and kept once per cell in shared memory. Each lane keeps its derivative column in
  shared memory (`R` doubles), so there are no cross-lane reductions.
* **Program storage:**
  * Instructions, immediates and parameters sit in a `__constant__` pool (64 KB, about
    8k instructions), or in global memory read through `__ldg` for larger programs.
  * All threads execute the same instruction stream, so there is no divergence.
  * `T1D` knot data stays in global memory, because the knot index differs between
    cells.
* **Stores:** the lanes of a cell write each 64-byte derivative row as one coalesced
  store. Lane `v` writes the values of outputs `k` with `k mod L == v`.
* **Status:** a warp vote plus one `atomicOr` per warp records failures in the deferred
  status word (section 5.2).
* **Compilation:** `--fmad=false`. Arithmetic and select rows are bitwise equal to the
  CPU executor. Rows that use `POWC`, `EXP` or `LOG` differ by a few ulp: CUDA documents
  double `pow` at 2 ulp and `exp`/`log` at 1 ulp, and derivatives add one more rounding.
  In the prototype only the MULT row (`phi^8`) differed: 1828 entries at 1 ulp and 67 at
  2 ulp.
* **Prototype, measured on an A100** with the three-mineral program at 4e6 cells:
  * resources: 48 registers per thread, 24.2 KB of shared memory per block, 6 blocks
    per SM;
  * speed: 7.4-7.6 ns/cell with the table fields from HBM, 5.8 ns/cell when they are
    cache resident;
  * copy roofline for the same bytes: 5.5 ns/cell.

  NV = 9 has not been measured.

Rejected kernel shapes:
* One interpreted thread per cell: the register file falls into local memory (R x 9
  doubles = 1.5 KB per thread) and thrashes L1.
* A compiled thread per cell: needs 230-380 registers, so it spills at 12.5% occupancy,
  and its row stores are uncoalesced.
* An earlier lane-private variant measured 14.8 ns/cell.

### 8.3 Optional ahead-of-time specialisation

`OpProgram.emit_cpp()` and `emit_cuda()` generate straight-line, register-allocated code
for the programs of shipped models:
* A CMake option compiles them into the wheel.
* A registry selects them by structural hash, with the interpreter as fallback.
* Constants stay in the parameter pool, so parameter changes keep the specialised kernel.
* No compiler is needed at run time.

The interpreter is already at the CPU memory roofline and 1.3-1.4x above it on GPU, so
specialisation recovers at most 10-25% of the program stage. NVRTC (`CUDA::nvrtc` is
found but not linked, `CMakeLists.txt:432`) is a further option, not a default.

## 9. Fields table changes

### 9.1 Slots trimmed to what the program needs

The trace lists the table slots that are read: the passthrough rows and the fields used
by the program. Declared zeros and the state row are not tabulated. For three isothermal
minerals:

| Case | Passthrough rows | Extra fields (`v_f`, 3 `R_m`) | Slots | Padded instantiation |
| --- | --- | --- | --- | --- |
| No diffusion | 22 | 4 | 26 | `_d_5_30` |
| Diffusion (carbonated_water) | 32 | 4 | 36 | `_d_5_41` |
| Today | 65 | 4 | 69 | `_d_5_81` |

Available 5-D instantiations on CPU and GPU are 1-8, 10, 14, 18, 19, 24, 30, 31, 41, 47,
48, 64 and 81. Exact `_d_5_26` and `_d_5_36` instantiations would save the padding;
otherwise blocking (9.2) keeps the padding cheap. Each slot is interpolated
independently, so the retained slots equal the 81-slot table exactly, and hypercube
memory drops by 49% (36 slots in 41) to 63% (26 in 30).

Workers stay layout-free (section 6.2). The main process selects the tabulated slots
from the full field vector and asserts the declared zeros at every generated supporting
point.

### 9.2 Interpolation in blocks of operators (CPU)

`interpolate_point_with_derivatives_ws` (`interpolation/include/multilinear_interpolator_common.h:206`)
uses a workspace of `(2*2^N - 1) * N_OPS` doubles. At 81 slots that is 40.8 KB, larger
than the 32 KB L1 of the measured Zen 2 cores. Processing operators in blocks of 16 keeps
it at 8 KB. Measured on one core, with bitwise identical results:

| Slots | Monolithic | Blocks of 16 |
| --- | --- | --- |
| 81 | 5.24 us/cell | 3.16 us/cell |
| 64 | 4.70 | 2.00 |
| 41 | 2.74 | 1.55 |
| 30 | 1.30 | 0.96 |

The GPU table kernel runs one thread per (state, operator), with a single-operator
workspace (`interpolate_operator_with_derivatives`, `multilinear_interpolator_common.h:296`),
so there is nothing to block there. On GPU the gains come from the trimmed slots (fewer
threads and bytes) and from one hash probe per state (9.4).

### 9.3 Parallel hit path in the CPU adaptive interpolator

`multilinear_adaptive_cpu_interpolator::interpolate_with_derivatives` does three serial
passes:
* copy, sort and deduplicate the keys of all requested cells (`.tpp`, around lines
  416-418);
* stamp the LRU epoch of every unique key (around 441-442);
* look each hypercube up again in phase 3 (line 476).

At 1e6 cells the 30-slot call measured 162 ms on 16 threads but 353-365 ms on 64-128
threads.

The change:
* a parallel read-only `find` per cell that keeps the hypercube pointer;
* per-thread miss lists, so only the misses are sorted and deduplicated;
* the LRU epoch kept as a relaxed atomic in the hypercube record;
* eviction single-threaded after the parallel region, as today.

Outputs are bitwise identical. Eviction order can change, so an LRU test and the full CI
matrix gate the change.

### 9.4 Projected input and output

New optional entry points on the adaptive interpolators (default: not implemented):

* input: the engine state with its stride and an axis map (`y_axes`), instead of a
  gathered `y` array;
* output: a slot map that writes passthrough fields straight into the engine operator
  arrays (value, the 5 y-columns, exact zeros elsewhere), and an aux map that writes
  `v_f` and `R_m` with their y-gradients into a 4 x 6 doubles (192 B) record per cell.

On CPU this is a split API: `prepare` runs phases 1-2 over the batch, and
`interpolate_prepared` runs per point into the L1 tile buffer. The operator set then
fuses the table and the program per tile.

On GPU, the check and interpolation kernels take a `StateAccess` functor. Today the stage
kernel probes the hash map once per (state, operator). The change resolves the payload
location once per state instead. Payloads are stored inline in the open-addressed slots
(`gpu_hashmap_async.h`). The miss path of the same call can reallocate the map
(`expand_hashmap`) or clear it at the cap, so locations are resolved after point
generation:
* either re-probe when the map pointer or size changed during the call;
* or keep payloads in a stable pool addressed by index.

The split into cached and newly generated stages stays, so cached cells do not wait for
flashes.

Without projection (phases P1-P3), the operator set gathers `y` and calls the existing
interpolator into a chunked scratch buffer. The buffer holds `chunk x slots x 48 B`: for
example 2^18 cells x 81 slots = 1 GB, or 0.5 GB at 41 slots. The chunk size follows the
free device memory. With projection (P4) the only extra memory is the 192 B/cell aux,
within L2-sized chunks on GPU.

### 9.5 Platform, memory and cache

* **Platform:** the fields table follows the engine platform, so GPU engines get a GPU
  table instead of the forced `platform='cpu'` in `_create_fluid_space_operators`. The
  host mirror of `operator_set_gradient_evaluator_cpu` remains for Python op sets,
  `DirectFields` and `composer='python'`.
* **Hypercube cap:** the GPU interpolator clears its whole device map when
  `hypercube_cap` is exceeded. Size the cap at 2-4x the working set; the working set is
  at most the number of cells.
* **Cache tag:** the tag is a hash of the ordered field list, the
  `FluidFieldsEvaluator`/`ReservoirOperators` `cache_version`, and the identity of the
  flash backend and database. It never includes the program hash, so a physics edit that
  keeps the field list reuses the supporting points (2.12M at 200x200). Today the OBL
  cache key does not include the flash or database, which has already caused silent
  stale reuse; this change closes that hole for the fields table.

## 10. Engine integration

### 10.1 One evaluation per unique operator set

At initialisation `engine_base` builds `op_set_groups`: one entry per unique pointer in
`acc_flux_op_set_list`, with the merged, sorted block list of all regions that use it
(and a device copy). The non-customised evaluation loops iterate over the groups:
* `engine_base.cpp:759, 853, 3121, 3190, 3200`;
* the initial evaluation in `init_base` (`engine_base.h` around 1225-1235);
* `engine_base_gpu::evaluate_operators_d`.

The customised single-operator paths (1412-1621, 3357) are unchanged.

For chemistry this removes the separate well-block call per assembly (2.5 to 1.25 calls
per Newton iteration). The saving is that call's fixed cost: one key discovery, one
status read and one set of launches; with today's host mirror, also a full-state copy. It
does not halve the per-cell work. Every block is still evaluated by the same op set, so
results are bitwise identical; only the timing of LRU epochs changes. Only chemistry
aliases op sets today, so other physics see identical groups.

### 10.2 Failure propagation

* On a negative return code from an operator set, `assemble_linear_system` returns that
  code on CPU and GPU (already done in the minerals branch).
* On GPU it also reads the deferred status word (5.2).
* `init_base` throws on a negative initial evaluation.

Codes of the native op set: -1 table or flash failure, -2 non-finite output, and the
program's `CHK` codes (-3 for `vol_sum <= 0`). A `RecoverableEvaluationError` raised by a
flash during point generation still reaches the Newton loop as today, and the GPU timers
are stopped on every early return.

### 10.3 Layout guard

`engine_super_cpu/gpu::init` checks `op->get_n_ops() == N_OPS` for every op set that
reports a size, and exposes `get_layout()` (N_OPS, N_VARS and every `*_OP` offset) to
Python. The engine exists before the interpolators are built, so the tracer validates the
program against the real layout. A consistent mis-ordering within the correct N_OPS is
caught by the reference tests and the check mode, not by the guard.

### 10.4 Storage policies for 1e7 and more cells per device (opt-in)

| Policy | Change | Saving per cell |
| --- | --- | --- |
| Compact derivative rows | `engine_super_cpu/gpu<..., DerLayout = Compact>` stores per row only the columns declared for it (0, 1, 5 or 8). An inline accessor returns 0.0 for absent columns; on GPU it uses `__constant__` row offsets and column positions | op_ders 4160 -> 2312 B (16x8 + 32x5 + 1 doubles): -1.85 KB |
| Old-time values | `op_vals_arr_n` keeps only the slots read at time n (ACC, plus SAT, GRAV and TEMP when thermal), with a strided copy kernel on accepted steps | -456 B |
| Lazy host op_ders | GPU engines allocate the host `op_ders_arr` on first adjoint or history use | -4.16 KB host |
| Constant-row elision | `bind_persistent_outputs(op_vals, op_ders, n, device)` on the evaluator interface (no-op default) lets an op set write rows that never change only once | -1.1 KB of writes per evaluation |

Compact affects writers as well as readers. Every writer of `op_ders_arr` assumes dense
rows today: the CPU and GPU interpolators, the host mirror, the customised path, and
Python consumers that reshape to `(n, n_ops, n_vars)`. The engine therefore passes a
layout descriptor to every op set at bind time, and all writers write through it.
Alternatively, Compact is restricted to engines whose op sets are all program op sets.
Python sees dense views.

Compact also touches every derivative access in the assembly, dispersion, velocity
reconstruction and adjoint kernels. It is therefore a template policy with Dense as the
default, gated by bitwise-identical CI results. The engine members are shared with the
mechanics engines, so the policy is set per engine.

### 10.5 Fusing ACC/KIN into the assembly (optional, gated)

A `STAGE_FUSED_ACC_KIN` path would compute the ACC and KIN rows from `X` and the aux
record in a per-cell prologue of `assemble_jacobian_array(_kernel)`, instead of storing
them.

Net saving: about 2 KB per cell per evaluation. That is at most 1.5 ns per cell on an
A100 and 0.25 us per cell and core on CPU, i.e. 0.2-1% of a Newton iteration.

Costs:
* Neighbours still need MULT, so its row stays.
* The GPU prologue needs blocks that hold whole cells (N_VARS in {1, 2, 4, 8}).
* There are four code paths: forward CPU and GPU, and both adjoint paths.
* A template flag doubles the assembly instantiations.
* ACC values are still needed for `op_vals_arr_n`.

Start only if, after section 9.4, the stage write-back plus the ACC/KIN reads exceed 5%
of the Newton time at 1e6 cells. Accept only with a gain of at least 3% and unchanged
adjoint results.

### 10.6 Adjoint

The adjoint driver calls the host entry of the op sets at historical states
(`engine_base.cpp:757-761, 851-855`). The native op set implements its own host entry:
* it evaluates the table on the host for the requested rows (on GPU builds, into
  op-set-owned scratch);
* it runs the CPU executor;
* it writes only the requested rows.

It does not inherit `operator_set_gradient_evaluator_gpu`'s host entry, which overwrites
rows it was not asked for (3.1, item 2). Fixing that entry to copy back only the
requested rows is a separate change for all GPU interpolators. With write-back the
adjoint needs no further change. The fused path of 10.5 would have to be mirrored in both
adjoint paths, which is one reason it is not the default.

## 11. Performance and memory model

Measured on the prototype (three-mineral program, EPYC 7742, A100 80 GB, shared node,
synthetic states and fields):

| Stage | CPU, 1 core | CPU, 16 threads | GPU A100 |
| --- | --- | --- | --- |
| Python composition only (today) | ~5.0 us/cell | (single thread) | same, plus PCIe |
| Program, composed rows only | 0.51 us/cell | 0.040 us/cell | - |
| Program + passthrough rows (unfused) | 0.84-0.92 us/cell | 0.074 us/cell | 7.4-7.6 ns/cell |
| Program + passthrough (fields cache resident) | 0.76 us/cell | 0.062 us/cell | 5.8 ns/cell |
| Roofline for the same bytes | 0.57 us/cell | 0.063 us/cell | 5.5 ns/cell |
| Fields table, 81 slots | 5.24 us/cell | | 5.9 ns/cell (coherent), 17 (random) |
| Fields table, 41 slots, blocks of 16 | 1.55 us/cell | | 3.1 ns/cell (coherent), 8.6 (random) |
| Fields table, 30 slots, blocks of 16 (16-thread column: not blocked) | 0.96 us/cell | 0.16 us/cell (coherent), 0.82 (random) | 2.3 ns/cell (coherent) |

Per Newton iteration, with 1.25 full-grid calls and the 41-slot table of
`carbonated_water`:

| Cells | Today (GPU, Python) | Native GPU | Native CPU, 64 threads (estimate) |
| --- | --- | --- | --- |
| 1e4 | ~0.09 s | ~0.2-0.3 ms (latency bound) | ~2 ms (16 threads) |
| 1e6 | ~9 s | 11-20 ms | 75-100 ms |
| 1e8 | ~15 min | 1.1-2.0 s (needs 1.4-1.7 TB: distributed) | 8-10 s |

200x200 GPU run:

| Part | Today | Native |
| --- | --- | --- |
| Composition | 1862 s | about 5 s |
| Table wrapper, excluding flashes | 615 s | about 1-3 s |
| Flashes | 127 s | 127 s (unchanged) |
| Whole run | 3795 s (63 min) | about 1330 s (22 min) |

The remaining cost is the linear solver (972 s). Its time per linear iteration grows
roughly linearly with nx (0.9, 1.4, 2.7, 5.4 ms from 25x25 to 200x200). The most likely
cause is the level-scheduled block-ILU(0) triangular solves on a 2D grid; that is a
separate topic.

Memory per cell for NC = 8 (Dense), against a total of 14-17 KB (section 2):
* operator arrays 5.2 KB: values 520 B, derivatives 4160 B, old-time values 520 B;
* scratch: P1-P3 use a chunked buffer (9.4); projected mode (P4) adds 192 B per cell of
  aux, chunked on GPU;
* the native path removes the 4.7 KB per cell of host mirror;
* the policies of section 10.4 save a further 2.3 KB per cell on the device and 4.2 KB
  per cell on the host.

Caveat: these figures come from a prototype on a loaded shared node, with table fields
from a fake flash and synthetic or replicated states. Real runs lie between the coherent
and the random table cases. Phase P0 replaces them with ncu/nsys/likwid counts on real
states.

## 12. Correctness and validation

"Equal" means `np.array_equal`: signed zeros compare equal and NaN positions must match.
Equality is required for arithmetic and select rows. Rows that use `POWC`, `EXP` or `LOG`
are compared at 4 ulp, or the parity tests pin numpy's dispatch
(`NPY_DISABLE_CPU_FEATURES`). On AVX-512 hosts numpy uses its own SIMD `exp`/`log`/`pow`
kernels, while the prototype's host (no AVX-512) matched glibc.

Tests:
* **Oracle.** The real `mineral_program`, run with `DualContext` and the default hooks,
  equals today's `compose` on states dumped from `carbonated_water` runs. Constructed
  states are added for both closure clamps and exact ties (`1 - sum z_f == eps`),
  exhausted minerals (`z_s = 0` and at the engine floor), gas and no gas, and states
  outside the initial table window.
* **Tracer.** `OpProgram.run_numpy` equals `DualContext` on the same states, with the
  final routing (declared zeros, PRES state row, trimmed table). The 2- and 3-mineral
  programs trace. Every construct the tracer accepts also runs on `Dual`.
* **CPU executor.** It equals the reference under the definition above, also on an
  AVX-512 runner. The prototype had 0 mismatches over 4000 synthetic states x 65 slots x
  9, but those exercised only the lower clamp and plain passthrough.
* **GPU executor.** It equals the CPU executor on arithmetic rows and is within 4 ulp on
  transcendental rows, for NV = 8 and NV = 9.
* **Jacobian.** The central-difference check of `tests/test_fluid_space.py` (gradients to
  4e-7) runs on the native path. A full-Jacobian finite-difference test flags rows wrongly
  declared zero. The passthrough probe of section 4 gets a test with a non-zero Pc law.
* **Failure paths:**
  * injecting a NaN field or `vol_sum <= 0` gives code -2 or -3, a cut timestep and
    stopped GPU timers;
  * a flash error inside the native op set reaches the Newton loop as
    `RecoverableEvaluationError`.
* **Workers.** `parallel_evaluation=True` with the trimmed layout gives the same points
  as serial evaluation, with no serial fallback.
* **Conservation.** Across a `set_param` or `retrace` at a timestep boundary, the FIPS
  change equals fluxes plus sources.
* **Regions and adjoint:**
  * a model with two regions using different programs plus wells exercises the merged
    groups and per-region programs;
  * the adjoint gradient on the GPU build with the native op set equals the CPU one,
    including two distinct op sets.
* **End to end:**
  * 1D and 2D (25x25, 50x50) `carbonated_water` on CPU: identical timestep, Newton and
    linear counts between `composer='python'` and `'native'`;
  * 200x200 on an A100: counts within +/-1 Newton iteration of the CPU native run, and
    wall time at most 25 min.
* **Other physics.** SPE10, 2ph_comp and Norne references stay bitwise identical with
  the merged evaluation and the interpolator changes.

Behaviour change to document: a law that is singular at zero (e.g. `sat^(2/3)`), or a
state with `vol_sum <= 0`, now aborts the Newton iteration and cuts the step. The
dual-number path puts `inf` into the Jacobian instead.

Exhausted minerals: the default program keeps today's first-order sink at the
composition floor, the known slow "crawl" once a mineral is exhausted everywhere.
Changing it is a Python edit with exact derivatives (the `GatedRates` example in 6.3).

## 13. Migration plan

| Phase | Deliverable | Gate | Effort |
| --- | --- | --- | --- |
| P0 | `mineral_program` with `DualContext`; `op_program.py` (tracer, passes, numpy executor, disassembler); `ctx` surface and `Dual` numpy protocol decision; golden dumps; benchmark scripts | Oracle and tracer tests of section 12 pass; baseline byte and flop counts recorded on CPU and GPU | 4 d |
| P1 | `op_program`, `op_program_exec_cpu<NV,16>`, `operator_set_program_evaluator` (host entry; gathered `y`, chunked scratch); pybind; `composer` wiring; layout-free workers | Native CPU equals Python on dumped states; 1D, 25x25 and 50x50 give identical counts; composition stage >= 25x faster (about 50 ms -> <= 2 ms per 1e4 cells) and the whole call >= 5x | 6 d |
| P2 | GPU path: `op_program_kernel`, device entry, GPU fields table, deferred status, `CHK`; no host mirror for chemistry; GPU adjoint test | GPU vs CPU as in section 12; 200x200 run <= 25 min with matching counts; nsys: no per-call transfers beyond the existing miss read, failures reported in the same Newton iteration | 6 d |
| P3 | Engine: merged evaluation groups, failure propagation in small-fixes, `init_base` codes, layout guard and `get_layout()`. Table: trimmed slots with zero assertions, blocks of 16, parallel hit path, cache tag; passthrough probe | Non-chemistry references bitwise identical; chemistry counts identical, retained slots bitwise. CPU table at 1e6 cells <= 0.15 us/cell on 16 threads for 41 slots (<= 0.1 for 30), scaling to 64 threads. GPU table <= 3.5 ns/cell (coherent) | 5 d |
| P4 | Projected input/output: CPU fused tiles, GPU `StateAccess`, payload location per state with invalidation, direct passthrough writes, aux records, L2-sized chunks | Equal to P3; GPU DRAM <= 5.5 KB/cell per call; stage <= 14 ns/cell (GPU) and <= 0.2 us/cell on 16 threads at 1e6 cells | 6 d |
| P5 | Control surface: parameter registry, cell data with block indices, `table1d`, hooks, `retrace`/`set_param` at timestep boundaries with `refresh_old_operators()`, check mode, `verify`, `stats`; report-only output table and `evaluate_outputs` | `GatedRates` example runs on CPU and GPU without rebuild; conservation test across a parameter switch; 25x25 VTK needs 0 property-table flashes; Newton-path slot count unchanged | 5 d |
| P6 | Documentation, CHANGELOG, CI job with check mode; `add_operator_program` for other physics | Docs build; CPU and GPU CI green; one non-chemistry physics reproduces its reference through a program | 3 d |
| P7 (optional) | Storage policies (10.4) with the writer contract | Bitwise CI with Dense; measured savings; assembly no slower | 10 d |
| P8 (optional) | AOT specialisation, NVRTC, fused ACC/KIN (10.5) | Each on its own gate (>= 1.5x on the program kernel for AOT; >= 3% Newton gain for fusion) | 5-11 d |

Core effort P0-P6 is about 35 days. P1 alone (CPU, unfused, existing table) already
removes the Python composition from the critical path; P2 does the same on GPU.

## 14. Risks and mitigations

| Risk | Mitigation |
| --- | --- |
| A law or hook does not trace | `TraceError` at construction naming the law; `where` rewrite, `table1d`, move into the fields table, or `composer='python'` |
| The dual-number reference and the program diverge (tie rules, constant lifting, numpy calls) | The tracer mirrors `Dual` operation by operation; one `ctx` surface for both; the numpy executor runs the same program; oracle tests; check mode in CI |
| Workers and main process use different table layouts | Workers stay layout-free; trimming happens in the main process. With a field-list alternative, a hard failure instead of the serial fallback |
| A passthrough row depends on the minerals (e.g. Pc on `sat_overall`) | Probe of every passthrough slot at construction; rejection or routing to the program; Pc test |
| A wrongly declared zero slot removes physics | Exact-zero assertion at every generated supporting point; full-Jacobian FD test; check mode |
| Parameter or program changes break conservation | Changes only at timestep boundaries, with `op_vals_arr_n` re-evaluated; conservation test |
| GPU payload locations are invalidated by map growth or clearing during a call | Resolution after point generation, or a stable payload pool |
| Layout mismatch between Python slot constants and the engine template | Init guard on N_OPS; program validation against `get_layout()`; reference tests |
| Interpreter slower than projected for larger programs (more minerals, thermal, NV = 9) | Register allocation; lanes and cells per block adapted to NV and the register count; AOT for shipped models; impact bounded because the stage is memory bound |
| GPU fields-table memory (device map cleared at the cap) | Trimmed slots (-49 to -63%), cap sizing guidance, finer eviction if profiles show spikes |
| Interpolator changes affect all OBL physics | Bitwise CI matrix, LRU test, opt-in projected mode |
| ulp-level drift between CPU, GPU, numpy builds and the Python path | Comparison rules of section 12; +/-1 Newton iteration in end-to-end gates; AVX-512 runner |
| Behaviour change on singular laws (step cut instead of `inf` in the Jacobian) | CHANGELOG; regularised laws in the examples |
| Maintenance of a small compiler and two executors (about 0.7 kLOC Python, 1.5-2 kLOC C++/CUDA) | Physics-free design reused by other physics through `add_operator_program`; the Python composer stays as the oracle |

## 15. Alternatives considered

| Alternative | Why not |
| --- | --- |
| Hand-written C++/CUDA mineral kernel with a law catalogue | The physics would live in two languages that drift apart, and every new law needs a rebuild that users cannot do without a compiler. It would be about 2-4x faster on the program sub-step, which is at most 1-2% of a Newton iteration |
| numba (`@njit`, `numba.cuda`) port of the composer | Not an open-DARTS dependency; JIT warm-up per process and per worker; a numba.cuda kernel cannot be launched by the C++ engine without a Python round trip; a third dialect of the physics |
| Runtime JIT (NVRTC, LLVM) as the primary path | New runtime dependency, and no compiler-free CPU equivalent. The interpreter is already near the roofline, so it would gain at most 10-25% of a stage that is at most about 5% of a Newton iteration |
| Fusing the composition into the assembly kernels by default | The neighbours' rows are needed anyway, so it means per-connection or per-thread recomputation, for a 0.2-1% gain over four code paths (section 10.5) |
| Engine-side transform stage after the operator sets | Needs a hook at every evaluation site and side arrays for the extra fields; the operator-set seam covers all sites by construction |
| Reviving the sums-of-products composition interpolator | Cannot express division, laws, clamps or select; CPU only; runs as a post-pass over a dense inner output |
| Reverse-mode tape | With 16 outputs and 8 inputs, forward mode maps onto SIMD and GPU lanes; reverse mode would need 16 sweeps and per-cell tape storage |
| SymPy differentiation and code generation | Expression swell (1/vol_sum enters all 16 outputs); needs a compiler for user edits |
| Full 8-D table of all operators | 29.7M flashes and 133 GB RSS at 25x25, against 140k flashes for the fluid table |
| Further numpy optimisation, CuPy | At most 1.5x measured; GIL-bound; dense temporaries; host round trip on GPU |
| float32 hypercube payloads or derivative arrays | Payload accuracy already rejected in the OBL memory study; float32 derivatives affect Newton and adjoint precision |
| 64-byte aligned engine arrays for streaming stores | The arrays are `std::vector` behind `value_vector` and the evaluator interface; changing the allocator is an interface change. 16-byte streaming stores work without it |

## 16. Open questions

1. **Default composer.** Should `fields_mode='table'` switch to `composer='native'` by
   default once P1-P2 pass, keeping `'python'` for debugging?
2. **Program location.** The executors are templated only on `NV` and live in
   `interpolation/`. Is an engine-side instantiation preferred for the GPU kernel, at the
   cost of engine template growth?
3. **Pc semantics.** Should capillary pressure take the fluid saturation instead of
   `sat_overall` (3.1, item 1), or should Pc rows always be composed by the program?
4. **Report outputs.** Which output properties should the report-only table and the
   program provide by default?
5. **Exhausted minerals.** Keep today's first-order sink as the default, or ship the
   gated rate law as the default program?
6. **Generalisation.** Which other physics should use `add_operator_program` first, for
   example rock-compaction or permeability laws that depend on variables outside the
   table?
7. **1e8 cells.** The per-cell design is partition-local; the domain decomposition of the
   super engines needs its own design.
