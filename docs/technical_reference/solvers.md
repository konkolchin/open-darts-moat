# Nonlinear and linear solvers

Every model configures its solvers in one place: the `set_solver()` hook of
`DartsModel`. This page lists what can be prescribed there, the defaults, and the
solvers available on CPU and GPU with their most important parameters. Discretizations
and approximations are set in `model.discretization`, see
[Discretization and approximations](discretization.md).

## Where solvers are prescribed

`set_solver()` is called at the start of `reset()` — after the reservoir/mesh and the
engine object exist, but before `engine.init()`. Override it in a model to declare:

* time-stepping, via `self.ts_control.dt_first` / `.dt_mult` / `.dt_max` / `.runtime`
  etc.;
* the nonlinear solver, via `self.nonlinear_solver = NewtonSolver(...)`;
* the linear solver, via `self.linear_solver.spec = <LinearSolverSpec>`.

`nonlinear_solver` holds a *runtime* `NewtonSolver`, which a model replaces outright to
change the Newton driver — so it is (re)bound to the model on every `init()`/`reset()`.
`linear_solver` is a composed `darts.linear_solvers.LinearSolver` instance, created once
by `DartsModel.__init__` **with the model already attached** and never reassigned — so
there is no bind step. It owns the declarative `spec` as well as every method that binds a
model to its linear solver (`update_solver()`, `get_linear_system()`, ...). Because it
exists from construction, it is safe to touch
before `init()` — from a subclass `__init__` or a driver script. Assign a **spec** to
`.spec` to choose a solver:

```python
self.linear_solver.spec = MGRSolverSpec(tolerance=1e-4)
```

Assigning a spec is **build-safe**: in proprietary and GPU builds no C++ backend is
constructed from it, and the engine factory selects the backend instead.

There are two idiomatic ways to override. Replace a solver outright:

```python
def set_solver(self):
    super().set_solver()
    self.nonlinear_solver = NewtonSolver(tolerance=1e-4, chop=ChopSpec(mode='global'))
    self.linear_solver.spec = MGRSolverSpec(tolerance=1e-4)
```

or keep the defaults and tune them through `.spec`:

```python
def set_solver(self):
    self.ts_control.dt_first = ...                  # time-stepping
    self.ts_control.dt_max = ...
    super().set_solver()                            # default solvers
    self.nonlinear_solver.spec.tolerance = 1e-4
    self.linear_solver.spec.tolerance = 1e-6
```

The default implementation is idempotent and lazy: it keeps whatever a subclass already
assigned and only materializes a default for what is still unset. After `init()`, the
live backend is reachable as `linear_solver.handle` (engine-injected C++ solver) or
`linear_solver.python_solver` (PETSc / Pardiso).

## Defaults

| Platform | Default linear solver |
|---|---|
| CPU | `GMRESSolverSpec(restart=50, prec=CPRSolverSpec())` — FGMRES around two-stage CPR (HYPRE BoomerAMG on pressure + ILU(0) on the full system) |
| GPU | `AMGXCPRSolverSpec()` — GMRES + AMGX-CPR (AMGX on the pressure subsystem + ILU on the full system) |

Both defaults use `tolerance=1e-5`, `max_iterations=50`, `print_level=0`. `set_solver()`
spells out every default field explicitly, so the effective configuration of a model that
does not override it is readable in one place rather than hidden in dataclass defaults.

The nonlinear default is a `NewtonSolver` with:

| Parameter | Default | Meaning |
|---|---|---|
| `tolerance` | `1e-3` | reservoir-block residual tolerance |
| `well_tolerance_multiplier` | `100.0` | well tolerance = `tolerance × this` |
| `max_iterations` | `20` | max Newton iterations per timestep |
| `stationary_point_tolerance` | `1e-3` | residual-stagnation detection |
| `stationary_point_repeats` | `2` | earlier residuals within `stationary_point_tolerance` of the current one that are tolerated before the iteration counts as stationary and the timestep is cut (`0`: the first repeat) |
| `norm` | `Norm.L2` | residual norm |
| `coupled_well_res_norm_method` | `1` | DFM coupled well-residual norm (`1` or `2`) |
| `chop` | `ChopSpec(mode='local', factor=0.1, log_transform=False)` | update limiting; `mode` is `'local'`, `'global'` or `None`, `factor` is the max composition change per iteration |
| `on_linear_nonconvergence` | `'cut'` | policy for a linear solve that exhausted its budget on a usable iterate: `'cut'` the timestep or `'accept'` the inexact-Newton step (see below) |
| `obl_bounds` | `OBLBoundsSpec(mode=None)` | optional per-axis clamping to the OBL box; `mode='obl_axes'` with `axis_min` / `axis_max` |
| `max_residual` | `None` | divergence guard: fail the step when the reservoir residual exceeds this absolute value (see below) |
| `max_residual_growth` | `None` | divergence guard: fail the step when the residual exceeds this factor × the smallest residual of the timestep so far |
| `residual_growth_floor` | `None` (= `100 × tolerance`) | residuals at or below this are never judged by growth |
| `max_update_ratio` | `None` | divergence guard: bound on `max|dX_i| / ts_control.eta[i]` of the *proposed* update; scalar or one entry per state variable (`inf`/`None` exempts one) |
| `max_hypercube_jump` | `None` | divergence guard: bound on the number of OBL hypercubes any block may hop along an axis in one update; scalar or per variable |
| `phase_stop` | `PhaseStopSpec(boundary=None)` | off; stops the update of a block at a phase boundary instead of letting it jump across (see below) |
| `low_order_start` | `LowOrderStartSpec(enabled=False)` | off; runs the first iterations of every timestep of a WENO2 model on SPU (see below) |

`NewtonSolver` also takes `pre_routines`, `post_routines` and `fallbacks` (all empty by
default) for user procedures around each nonlinear iteration.

### Non-convergence policy of the linear solve

Every linear solver reports one of three outcomes per solve (the unified
`linear_solver::solve()` convention): **converged**, **not converged but usable** (the
iteration budget ran out on a finite, non-regressing residual), or **hard failure**
(non-finite or growing residual, non-finite solution, backend error). A hard failure always
aborts the Newton iteration and cuts the timestep. What happens on a *usable but
non-converged* solve is a nonlinear-solver policy, not the linear solver's decision:

```python
self.nonlinear_solver.spec.on_linear_nonconvergence = 'cut'      # default
self.nonlinear_solver.spec.on_linear_nonconvergence = 'accept'
```

`'accept'` applies the inexact-Newton step and lets the Newton residual gate decide —
the classical inexact-Newton treatment and the historical behaviour of the default
FGMRES+CPR solver. `'cut'` treats it as a failed solve and cuts the timestep — the
historical behaviour of MGR, and the default: an inexact step from a poor solve can push
cells out of the OBL box or into a state where a PH flash fails, which ends a run that a
cut timestep would have carried on. With one policy in force, different linear solvers run the
same Newton trajectory on the same problem, which makes solver comparisons
like-for-like. Non-converged solves are marked ` NC` in the per-iteration log line and
counted in `nonlinear_solver.status.n_linear_nonconverged`.

### Divergence guard of the Newton iteration

A Newton iteration that has left its basin of attraction does not stop by itself: every
further iterate costs a full assembly — with adaptive OBL that means supporting-point
evaluations (flashes, PHREEQC calls, ...) at states nobody will ever visit — and a linear
solve on a Jacobian that means nothing, until `max_iterations` is spent. On a reactive
transport case this was measured as 99 % of the wall time spent inside the few timesteps
that eventually failed, and five single garbage iterates producing 83 % of a 14 M-point
supporting-point cache.

The guard fails the timestep as soon as the residual history or the *proposed* update says
the iteration has diverged. All thresholds are off (`None`) by default; set them next to
`tolerance` and `max_iterations`:

```python
self.nonlinear_solver = NewtonSolver(
    tolerance=1e-4, max_iterations=10,
    max_residual=1e3,                    # absolute residual bound
    max_residual_growth=1e3,             # x the smallest residual of the timestep
    max_update_ratio=[None, 4, 4, 4, 4], # per variable, in units of ts_control.eta
    max_hypercube_jump=[None, 100, 100, 100, 100],
)
```

- **Residual side**, judged before each linear solve: `max_residual` (absolute) and
  `max_residual_growth`, measured against the *smallest* residual seen in the timestep so
  far — a healthy early transient may go 0.16 → 28 → 7.6 → 0.46 → 2e-3, so the previous
  iterate is not the reference. Residuals at or below `residual_growth_floor` (default
  100 × `tolerance`) are not judged: the ratio of two tiny residuals is noise. A residual
  below `tolerance` is always accepted first.
- **Update side**, judged after the linear solve and *before* the update is applied — the
  assembly it would trigger is the cost that must not be paid: `max_update_ratio` bounds
  the change of each variable in any block relative to the per-timestep change target
  `ts_control.eta[i]` (exempt a variable with `inf`/`None`, e.g. the pressure when a
  boundary switch moves it by a fixed amount whatever `dt` is); `max_hypercube_jump`
  bounds the number of OBL hypercubes (lattice from `physics.axes_origin` / `axes_step`)
  any block may hop along an axis, since every newly entered hypercube costs up to
  `2**n_vars` supporting-point evaluations. The *raw* Newton direction is judged, not
  the update the engine applies after clamping it into the `obl_bounds` box: a block
  that wants to leave the box is parked on its face by the clamp, the hop then looks
  small and the divergence goes unnoticed. Measured on the calcite model, with the same
  code either way: judging the clamped update failed 17 % of the timestep attempts,
  judging the raw one 2.6 %.

A guard abort takes the ordinary failed-step path (engine rollback, timestep cut,
`stats.n_timesteps_wasted`); the reason is in `status.divergence_reason` and the count in
`stats.n_divergence_aborts`. The linear-solver status stays `0`, so adaptive
linear-solver switching sees a *nonlinear* failure, which it is. Set the thresholds from a
measured envelope of your model (healthy maximum vs. diverging minimum of each signal);
the values above stem from a calcite-dissolution wellbore case where the guard reduced a
failed attempt from minutes (and millions of supporting points) to 0.3 s.
`MechanicsNewtonSolver` runs its own loop and ignores these fields.

**Timestep regrowth after a failure.** The plain controller retries at `dt / dt_mult` and,
once that is accepted, regrows by `dt_mult` straight back into the size that just failed —
a fail/accept alternation. `ts_control.regrowth_hold_steps = N` (default 0 = off) keeps the
next `N` accepted steps below `ts_control.regrowth_cap × dt_failed` (default 0.75) and lets
them grow by at most `ts_control.regrowth_factor` (default 1.25) per accepted step, i.e.
relative to the step just accepted (a controller-driven decrease lowers the reference too;
the last step of a `run()` interval, clipped to the stop time, does not). `dt_max` itself is
never modified — `run()` applies the bound through `ts_control.effective_dt_max()` — so a
model may change `ts_control.dt_max` at any time.

### Phase stop of the Newton update

A Newton update can make a phase vanish from a block in one iteration — the last free water
of a drying block, the gas of a block at a dissolution front — while the converged state of
the timestep still holds it; Newton then cycles across the phase boundary until
`max_iterations`. The chop does not catch it when the change of composition is small and
the change of saturation is large. `NewtonSpec.phase_stop` (off by default) scales the
update of such a block so that it ends at the boundary instead: the fraction to the boundary
along the raw Newton direction, applied to the fluid compositions before the composition
correction, the chop and the OBL clamp. The global chop of a fluid without solids
(`ChopSpec(mode='global')`, `engine.n_solid == 0`) scales the whole update by one factor;
there the stop follows the composition correction and the chop. Either way a stopped block
gets the smaller of the stop and chop factors. The last composition correction, after the
OBL clamp and before the thermal one, checks the stopped blocks on the final update. A block
that a later correction carried across its boundary — the composition correction where the
straight path to the boundary left the composition simplex (three or more fluid
components), the OBL clamp, a chop of only some of the stopped variables — is stopped again
on the final update; a factor below 1 moves the landing towards the iterate, so it stays
inside the simplex and the OBL box. Only the iteration path changes, not the converged
state. The blocks that end on a boundary are counted in `status.n_phase_stops` and logged
as `Phase stop applied in N block(s)`; a stopped block that a later correction left short
of its boundary (a chop to a smaller step) is not counted and keeps its allowance of
`max_stops_per_cell`, so that its next crossing is stopped.

```python
from darts.nonlinear_solvers import PhaseStopSpec, phase_disappearance

def set_solver(self):
    super().set_solver()
    # the dew point of the aqueous phase of an H2O-CO2 fluid
    self.nonlinear_solver.spec.phase_stop = PhaseStopSpec(
        boundary=phase_disappearance(self.physics, 'Aq', 'V', key='H2O'))
```

`phase_disappearance(physics, phase, remaining, ...)` takes the boundary from the tie-line
of the iterate — the phase compositions `FLUX / DENS` of its operator values, frozen within
the iteration — and the lever rule: `lever='key'` (the fraction of one component, by
default per block the one the disappearing phase is most enriched in), `'rr'` (the
frozen-K Rachford-Rice boundary, exact for constant K values) or `'ls'` (the tie-line
direction). The operator layout comes from the physics' reservoir operators, the state map
from the state: the solids are the first components when `engine.n_solid > 0` (as in the
element-based chemistry models) and the last ones with `nc_sol`; `state_map=(cols, A, b)`
covers other formulations. A list of boundaries (e.g. a dew and a bubble point) applies the
smallest scaling factor; a custom boundary is any function
`boundary(solver, X, dX, ops) -> (g0, dg)` (see `PhaseStopSpec`).

- **`margin`** (default `1e-3`, relative to the remaining phase's lever value; for
  `lever='ls'` the phase fraction itself) sets where a stopped block lands. `margin > 0`
  lands it just past the boundary: the phase has gone, so the next iteration normally
  leaves the block alone. `margin < 0` lands it just inside, with a small amount of the
  phase left; the next iterations can stop it again and again, so combine it with
  `max_stops_per_cell=1`, which lets each block be stopped once per timestep attempt.
- **`saturation`** (default `None`) replaces the margin by a landing just inside at that
  saturation of the disappearing phase, through the molar densities of the iterate: a gas
  that a brine dissolves at a bubble point keeps a few percent of saturation whatever its
  solubility, and the next iteration starts on the two-phase side. Like `margin < 0` it
  needs `max_stops_per_cell`.
- `PhaseStopSpec.variables` (default: the fluid compositions) must hold all or none of the
  fluid compositions, which the composition correction projects as one group, and not the
  thermal variable of a PH or PS state, which the thermal correction rewrites afterwards.
  The stop and its count use the update the engine applies,
  `X - newton_update_coefficient * dX`.
- A block is left alone where the remaining phase is absent, where the disappearing phase
  is a trace (frozen-tie-line phase fraction ≤ `presence`, default `1e-6`), where it
  already lies on its target to round-off, and where the boundary lies on the composition
  floor (`face_tol`), whatever the sign of the margin: e.g. a brine with dissolved salt
  next to a salt-free gas disappears only when the salt is gone, which the composition
  correction handles. It is also left alone where another fluid phase (one of the first
  `np_fl` phases of the property container) is present with some of the components of the
  two, e.g. the liquid CO2 of an Aq-V-L model: it holds a share of the fluid amounts that
  the lever rule of two phases leaves out. A solid phase, or an immobile phase that holds
  only components the two lack (the hydrate of a molar formulation), does not count.
- `phase_disappearance` reads the compositions of the state, so it refuses
  `ChopSpec(log_transform=True)`, which solves in their logarithms, with a `ValueError`.
- **Cost.** The stop runs on the host. With `phase_disappearance` it adds, per Newton
  iteration on one core, about 4 ms for 2.3·10⁵ blocks of which none holds both phases,
  8 ms when 5 % do and 20-35 ms when all do, and as much again in an iteration in which a
  later correction (e.g. the chop) changes a stopped block, whose boundary the final check
  evaluates again. It reads the operator values of the iterate,
  which a GPU assembly leaves stale on the host: `NonlinearSolver.iterate_op_vals()`
  refreshes them at most once per Newton iteration (through `engine.sync_op_vals_to_host()`
  where the engine binds it, otherwise through the L1 residual norm, which copies them
  first), shared with a residual hook that reads them too. With the default `Norm.L2`
  that is one device-to-host copy of `op_vals_arr` per Newton iteration,
  `n_blocks × n_ops × 8` bytes, e.g. 108 MB or about 4 ms for 2.3·10⁵ blocks with 58
  operators; `Norm.L1` and `Norm.LINF` copy them for the residual already, and the stop
  adds none. The refreshed copy counts as current until the next `update()` or Newton
  iteration; code that assembles before either (its own Newton loop, a trial assembly in
  a hook) calls `invalidate_op_vals()` after the assembly.

`MechanicsNewtonSolver` applies the C++ update directly and ignores `phase_stop`.

### Low-order start of the Newton loop

A WENO2 iteration costs more than an SPU one: the reconstruction and its derivatives in the
assembly, and a linear system with a wider stencil. Most iterations of a timestep only bring
the state close to the solution, and for that the first-order scheme is as good as the
second-order one. `NewtonSpec.low_order_start` (off by default) therefore assembles the
first iterations of every timestep of a WENO2 model with SPU and finishes the loop on WENO2:

```python
self.nonlinear_solver.spec.low_order_start.enabled = True
```

The loop leaves SPU after at least one SPU iteration, once the SPU residuals are converged
or the larger of them (reservoir and wells, each in units of its tolerance) has dropped by
`residual_drop` (default 10) from its first value, or after `max_iterations` (default 8)
SPU iterations. The same iterate is then assembled with WENO2. The timestep is accepted on
the WENO2 residuals only, and after at least one WENO2 update, so the accepted state is the
WENO2 state to the tolerance of the loop: against a plain WENO2 run it differs by what two
Newton loops stopped at the same tolerance differ, and the difference shrinks with the
tolerance. From an SPU state close to the solution WENO2 typically needs two iterations,
and the SPU iterations replace WENO2 iterations one for one, so the total count stays about
the same. Each solve of the run log is marked `SPU` when it is one, and
`stats.n_low_order_total` counts them over the accepted timesteps.

It pays where a timestep takes several Newton iterations at a tight tolerance. With a loose
tolerance, where wells or the linear solver decide the iteration count, expect little.
The engines read the scheme at every assembly (Super engines, TPFA and MPFA, CPU and GPU);
a model whose scheme is SPU is not affected. On the GPU combine it with
`preconditioner_pattern='connections_exact'` or `'connections'` of the linear solver spec
(see the GPU solvers below): the SPU iterations then also get the preconditioner of an SPU
model, instead of one built on the WENO2 stencil.

## Solvers and preconditioners

Every spec plays one of three roles, given in the `Role` column of the tables below:

* a **solver** is assigned to `self.linear_solver` and drives the solve to a tolerance;
* a **preconditioner** is passed as `prec=` to a solver and is applied once per Krylov
  iteration — it never converges anything by itself;
* a **wrapper** composes another solver rather than replacing it (see *Composing solvers*).

## Linear solvers — CPU

All specs inherit `tolerance` (`1e-5`), `max_iterations` (`50`) and `print_level` (`0`).

| Spec | Role | Library | Type | Most important parameters |
|---|---|---|---|---|
| `GMRESSolverSpec` | solver | open-DARTS | restarted FGMRES, right-preconditioned | `restart` (Krylov subspace dimension, dataclass default `30`; the model default passes `50`), `prec` (a preconditioner spec, e.g. `CPRSolverSpec()`) |
| `CPRSolverSpec` | preconditioner | open-DARTS + HYPRE | two-stage CPR | `weight_scheme` (`1` = True-IMPES), `amg_max_iters` (V-cycles on the pressure stage), `stage2_type` (`1` = in-tree block ILU(0), the default; `0` = HYPRE scalar ILU(k)), `ilu_fill_level` (fill level for the `stage2_type=0` path only — inert at the default), plus the full BoomerAMG configuration (`amg_coarsen_type=8` PMIS, `amg_interp_type=8` extended+i, `amg_relax_type=3`, `amg_strong_threshold=0.75`, `amg_max_coarse_size=100`, …) and hierarchy reuse (`reuse_amg_hierarchy`, `adaptive_amg_rebuild`, `adaptive_iter_threshold`, `adaptive_consecutive_bad`) |
| `MGRSolverSpec` | preconditioner, assigned as a solver | HYPRE | MGR multigrid reduction + its own FlexGMRES/GMRES | `kdim` (Krylov dimension, `30`), `use_flex_gmres`, `use_physics_scaling`, level controls (`enable_well_level`, `enable_composition_level`, `pressure_level`, `custom_levels`), `use_bcsr_cpr`, `bilu0`, `local_correction`, `pressure_amg` |
| `FSCPRSolverSpec` | preconditioner | HYPRE | FS-CPR poromechanics preconditioner | `u_amg_max_iters`, `p_amg_max_iters`, `stage_growth_cap` (divergence guard, default `1e12` -- see *FS-CPR flow stage* below), `p_stage_type` (flow-block strategy when `NE = N_VARS - 3 > 1`: `2` = block-diagonal-decoupled systems AMG, the default; `1` = nested block CPR; `0` = raw systems AMG, diagnostic only — see *FS-CPR flow stage* below), `force_amg_asymmetric`, the problem layout `n_res` / `n_fracs` / `n_wells` / `p_var` / `z_var` / `u_var` / `nc`, and `u_amg_relax_type` / `p_amg_relax_type` (BoomerAMG smoother of the U / flow stage; the U stage defaults to `18`, l1-Jacobi; `None` keeps the stage default, hybrid symmetric Gauss-Seidel `6` (`3` in the nested CPR of `p_stage_type=1`), whose convergence depends on the thread count; `13`/`14` (l1-Gauss-Seidel) and `18` keep converging with many threads) |
| `SuperLUSolverSpec` | solver / preconditioner | SuperLU | sparse direct | none beyond the inherited fields (a direct solve takes no tolerance) |
| `PETScSolverSpec` | solver | PETSc | Krylov, Python-resident | `variant` (default `'cpr'`); builds a scalar PETSc `AIJ` matrix |
| `PardisoSolverSpec` | solver | Pardiso | direct, Python-resident | none beyond the inherited fields |

> **`MGRSolverSpec` is the exception to the solver/preconditioner split.** MGR is a
> preconditioner exactly like CPR — HYPRE attaches it with
> `HYPRE_ParCSRFlexGMRESSetPrecond(gmres, HYPRE_MGRSolve, HYPRE_MGRSetup, mgr_precond)`, and
> `use_mgr=False` runs the Krylov solver *without* it. But the spec names the whole **bundle**:
> FlexGMRES (or GMRES) *plus* MGR as its preconditioner. So it is assigned directly to
> `self.linear_solver`, and it cannot be passed as `prec=` —
> `GMRESSolverSpec(prec=MGRSolverSpec(...))` would nest one Krylov solver inside another,
> making the inner operator *varying*, which breaks the outer non-flexible GMRES and diverges
> into HYPRE NaNs. It raises `ValueError`. Hence the asymmetry in the names: `CPRSolverSpec`
> is a bare preconditioner that *needs* a `GMRESSolverSpec` around it, while `MGRSolverSpec`
> already contains its Krylov driver — despite both ending in `SolverSpec`.

### FS-CPR flow stage (`p_stage_type`)

FS-CPR splits the poromechanics Jacobian into a displacement block `U` (3
components per node) and a flow block, each preconditioned by its own
BoomerAMG inside the outer GMRES. When the model has a single flow equation
(`NE = N_VARS - 3 == 1`, poroelasticity) the flow block is a scalar pressure
system and a plain BoomerAMG is the right tool.

When `NE > 1` — thermoporoelasticity, or multiphase flow coupled to mechanics —
the flow block is a *coupled system* of component mass balances plus, when
thermal, the energy balance. There is no pressure equation among those rows.
BoomerAMG relaxes **point-wise** (hybrid Gauss–Seidel), so handing it those
rows unmodified means smoothing equations whose cell-local coupling is
dominated by the off-diagonal: `∂R_mass/∂z` is the accumulation term while
`∂R_mass/∂p` is only compressibility-small. On `SPE10_mech/dead_oil` that ratio
is ~700 and the resulting Gauss–Seidel spectral radius is ~400, i.e. the
smoother *amplifies* error and the solve makes no progress at all.
`HYPRE_BoomerAMGSetNumFunctions` cannot rescue this: it changes interpolation,
not the smoother. The block has to be decoupled first.

`p_stage_type` selects how:

| Value | Flow stage | Notes |
|---|---|---|
| `2` (default) | block-diagonal (ABF / quasi-IMPES) scaling of the flow block, then a systems BoomerAMG | Every flow unknown keeps multigrid treatment. Best on the thermal cases. |
| `1` | nested block CPR (`linsolv_cpr<NE>`) | Mirrors the proprietary FS-CPR. BoomerAMG on a true-IMPES-decoupled scalar *pressure* matrix, block ILU(0) carrying the rest. |
| `0` | systems BoomerAMG on the raw block | Pre-decoupling behaviour; diagnostic only, diverges on advective flow. |

Both `1` and `2` converge on every mechanics case in the test suite. `2` is the
default because demoting temperature to an ILU(0) second stage costs a large
factor on diffusive problems, while the extra cost of `2` on advective ones is
small:

| Case | `0` raw | `1` nested CPR | `2` decoupled AMG |
|---|---|---|---|
| `bai` (thermoporoelastic, 3 meshes) | 738 | 9352 | 757 |
| `SPE10_mech/single_phase_thermal` | 363 | 370 | 421 |
| `SPE10_mech/dead_oil` | *no progress* | 1695 | 1997 |
| `SPE10_mech/dead_oil_thermal` | *no progress* | 1610 | 1900 |

(total linear iterations, with identical timestep and Newton counts
throughout; `NE == 1` cases are unaffected by this field and are bit-identical
across all three.)

`2` is not the cheapest on any single row, but it is the only setting that runs
every case, and its cost against the best available option is bounded and
small. `0` cannot run multiphase flow at all. `1` is catastrophic on `bai` --
12x -- because it hands the energy balance to an ILU(0) second stage instead of
multigrid. Models that are known to be diffusive can set `p_stage_type=0`, and
models that are known to be advective can set `1`, but neither is safe as a
default.


### When FS-CPR cannot work at all

> **Historical note.** Between 2025-11-25 and the fix, FS-CPR appeared to fail on
> highly-resolved heterogeneous meshes. That was not a preconditioner problem: an
> unqualified `abs()` in the discretizer was truncating MPFA projection distances
> and SVD pivots to integers (see the CHANGELOG entry), which destroyed the
> M-matrix structure of the pressure block. With that fixed, FS-CPR solves
> `SPE10_mech/data_20_40_40` in ~14 linear iterations per Newton. The guidance
> below applies to operators that are genuinely outside classical AMG's reach --
> check the discretization first.

FS-CPR's stages are single BoomerAMG V-cycles, and a V-cycle is a contraction
only when the operator is close enough to an M-matrix for its point smoother to
converge. An MPFA pressure block on a strongly heterogeneous full-tensor field
need not be: on `SPE10_mech/data_20_40_40` only 41.7% of pressure rows are
diagonally dominant (99.8% on the 32x smaller `data_10_10_10`), 808 of 32004
rows carry a negative diagonal, and `cond_1(A_pp)` is 1.3e13 against 4.0e9.

The V-cycle then diverges, and it does so **silently**: HYPRE returns no error
and the vector is finite, just enormous — one apply amplifies the RHS by ~1.6e17.
FGMRES stalls at relative residual 1.0, reports "budget exhausted, residual did
not regress", and under `on_linear_nonconvergence='accept'` (the default until
the policy switched to `'cut'`) the step is applied, so the Newton loop spins
indefinitely.

`stage_growth_cap` catches this: a stage apply that is non-finite, or that
exceeds the cap times its own input in max-norm, fails the solve so the
timestep is cut. Healthy models peak at 106.5x amplification (measured over
1067 applies), so the `1e12` default has ten orders of headroom and still
catches the pathology five orders below it.

This makes such a failure diagnosable in under a second; it does not make the
operator solvable. If you hit it, the flow block is outside what a classical
AMG V-cycle can precondition — retuning BoomerAMG does not help (strength
threshold 0.25/0.5/0.75/0.9, `RelaxType` 3 + `RelaxOrder` 1, three
interpolation variants and the full CPR profile all still stall), raising the
V-cycle budget does not help, and neither does the proprietary BOS AMG: linked
from its prebuilt library and run against the same matrices it stalls
identically (8–18 iterations per solve on `data_10_10_10`, relative residual
~1.0 after 1001 iterations on `data_20_40_40`). Even a two-level hierarchy with
an *exact* coarse solve amplifies by 1.4e7, and ILUT either hits singular
pivots or diverges — on such an operator use a direct solver for the flow
stage or for the whole system.


## Linear solvers — GPU

GPU specs name the backend that the GPU engine factory builds; the AMG configuration
lives in the engine factory / AMGX JSON rather than in Python. The Python knobs are the
inherited three plus local Schur elimination.

| Spec | Role | Library | Type | Most important parameters |
|---|---|---|---|---|
| `AMGXCPRSolverSpec` | solver | AMGX + open-DARTS | GMRES + AMGX-CPR (**GPU default**) | `tolerance`, `max_iterations`, `print_level`, `schur_elim_count` / `schur_elim_rows` / `schur_elim_cols`, `cell_order`, `ilu0_decouple_rows`, `spmv_kernel`, `preconditioner_pattern` |
| `GPUBiCGStabCPRSolverSpec` | solver | AMGX + open-DARTS | BiCGStab + AMGX-CPR | as above |
| `GPUGMRESILU0SolverSpec` | solver | cuSPARSE + open-DARTS | GMRES + cuSPARSE-ILU(0), single-stage fallback when the GPU build has no AMGX | as above |
| `CuDSSSolverSpec` | solver | cuDSS | sparse **direct** solver | as above; `WITH_CUDSS` is ON by default, but the GPU build silently omits cuDSS if the prebuilt library is not found |
| `GPUCuSolverSpec` | solver | cuSOLVER | QR sparse direct; NVIDIA deprecates this API in favour of cuDSS | as above |

`schur_elim_count` (`0` = off) statically condenses that many cell-local equations before
the solve; `schur_elim_rows` / `schur_elim_cols` name the eliminated equation rows and
unknown columns and must have `schur_elim_count` entries. Combine it with `block_row_perm`
(pairs in the original numbering): the reduced system then keeps the permuted order, its
pressure reference equation is the retained flowing balance, and the chain uses the
default sign-only pressure scaling. Without the permutation the reduced reference row has
an arbitrary scale and the chain normalizes every pressure row by its diagonal, which costs
AMG its effectiveness.

`cell_order` (`None` or empty = natural order) hands the chain a block-row (cell) order: entry k
is the original block row placed at position k, one entry per mesh block (cells + well blocks).
The chain works on the symmetrically permuted system P A P^T and scatters the solution back, so
the engine keeps its numbering. The cuSPARSE triangular solves of the block ILU(0) are
level-scheduled and latency-bound: natural order on an `nx x ny x nz` grid is a diagonal sweep of
`nx + ny + nz - 2` levels. `darts.linear_solvers.tile_red_black_permutation(nx, ny, nz, tile,
n_extra)` colours cubic tiles of `tile` cells like a chessboard and lists the colour-0 tiles
first (well blocks last): at most `3 tile - 1` levels on one layer whatever `nx`, `3 tile - 2 +
min(nz, tile)` on `nz` layers, for a few percent more iterations, e.g. `spec.cell_order =
tile_red_black_permutation(nx, ny, 1, 16, n_extra=mesh.n_blocks - mesh.n_res_blocks)`; a mesh
with inactive cells also passes its `local_to_global` (grid cell of every reservoir block).
On SPE10 (60 x 220 x 85, tiles of 8: 30 levels instead of 363) it takes 13 % off the GMRES
solve of the complete 2000-day run. Combines with `block_row_perm`. The label of the chain
carries `+ CELL_ORDER`.

`tile_red_black_permutation` needs a structured grid, and its level bound assumes a stencil that
couples face neighbours only: MPFA or fault (non-neighbour) connections couple tiles of one
colour, which keeps the order valid but adds levels. An unstructured mesh can pass any
permutation as `cell_order`, e.g. a multicolour order of graph partitions; open-DARTS does not
generate one yet.

`ilu0_decouple_rows` (0 = off) keeps only the diagonal block of every block row with more than
that many blocks -- and of the matching columns -- in the structure the block ILU(0)
factorises, so a well row with many perforations is no longer one serial level of the
triangular solves. The label of the chain carries `+ ILU0_DECOUPLE(<rows>)` when it is active.
It pays when a well row is long against the level count of the ordered grid: -8 % wall time
on a 2D 200^2 OBL model whose producer perforates a 200-cell column, for 1.4 % more linear
iterations. On SPE10 (five 85-perforation wells, tile-ordered) the well couplings the ILU(0)
loses cost 15 % more linear and 9 % more Newton iterations, which gives back most of the gain
of the ordering, so it is a per-model setting.

In the open-source GPU build `cell_order` is honoured by every chain at block sizes > 1 (a direct
solver factorises the permuted system) and `ilu0_decouple_rows` by the chains with a block ILU(0)
stage: the AMGX-CPR chains (also with `schur_elim_count`) and the BiCGStab + ILU(0) fallback.
Both change only the speed, so the engine prints a warning when a set option is not applied to
the chain it built; an unhonoured `block_row_perm`, without which an unpivoted ILU(0) can break
down, fails the init instead.

`preconditioner_pattern` (`None` = `'full'`) chooses the block pattern the CPR
preconditioner of the AMGX-CPR chains is built on. The Krylov solver always multiplies by
the Jacobian, so the solution of the linear system does not depend on it; it decides what
the pressure hierarchy and the block ILU(0) cost and how well they precondition.

- `'full'`: the Jacobian itself.
- `'connections'`: the collapse of the Jacobian onto the connection graph of the mesh
  (the pattern of a two-point, first-order Jacobian). A block outside the graph is shared
  among the blocks of the common neighbours of its row and column, so every block row keeps
  its sum and the collapsed matrix acts on a locally constant vector as the Jacobian does;
  the True-IMPES weights still come from the column sums of the Jacobian. For a Jacobian
  with a wider stencil (WENO2 transport, multi-point flux) the factorisation, the triangular
  solves and the AMG setup then cost what they cost for SPU on TPFA, for more Krylov
  iterations. How many more grows with the Courant number of the step: it is a setting for
  runs whose timestep follows the fronts, and it can exhaust the iteration budget in a
  loosely converged run that takes steps of many pore volumes of the cells.
- `'connections_exact'`: two CPR preconditioners. A matrix without a nonzero block outside
  the graph is preconditioned on the collapse, which changes nothing in it; any other
  matrix on the Jacobian itself. This is for the low-order start of the Newton loop (see
  above): its SPU iterations assemble a first-order Jacobian on the WENO2 graph and get the
  preconditioner of an SPU model, while the WENO2 iterations keep the full one, with the
  iteration counts of `'full'`. It costs the memory of the second preconditioner.

The label of the chain carries `+ PATTERN_REDUCE` or `+ PATTERN_REDUCE(exact)`; the init
log reports how many blocks of the Jacobian are in the pattern and how many are collapsed.
Combines with `cell_order`, `block_row_perm` and `schur_elim_count`.

`spmv_kernel` (`None` = engine default = `'cusparse'`) selects the device block SpMV of the
Jacobian, which every GPU chain runs twice per Krylov iteration (the GMRES matvec / initial
residual and the CPR residual update). `'custom'` replaces `cusparseDbsrmv` by an in-tree fp64
kernel (`linear_solvers/include/gpu_spmv_custom.hpp`): one thread per (block row, output
component) with a fixed summation order, a second kernel that spreads a block row with more
than 64 blocks (a well perforating many cells) over a whole thread block, and the linear
combination `r = alpha A u + beta v` fused in, so the staging copy of `v` disappears. The two
kernels agree to round-off (1e-15 relative on random block matrices), so a run changes only as
much as round-off changes it (the same counts on SPE10). On an A100 at 800^2 cells with a well
row the custom kernel is 1.3x (2x2 blocks), 3.0x (5x5) and 1.6x (8x8) faster per product, as
`cusparseDbsrmv` reaches about a quarter of the memory bandwidth with 5x5 blocks; in a run that
is -14 % of the GMRES time per linear iteration and -6 % wall time at 200^2 cells with 5x5 blocks
in tile order, and -2.6 % of the GMRES solve of the complete SPE10 run (2x2 blocks). The gain
depends on the GPU: where `cusparseDbsrmv` already streams at the memory bandwidth the custom
kernel is not faster, so `'cusparse'` stays the default. Kernels exist for every block size up
to the block-size ceiling of the build, `OD_LINSOLV_NMAX` (see Build availability). The setting
is a property of the Jacobian: the `block_row_perm` / `cell_order` and `schur_elim_count`
wrappers copy it onto the permuted and reduced matrices they build, so it applies to every
chain; the label of the chain carries `+ SPMV_CUSTOM`. `DARTS_SPMV_VERBOSE=1` prints the
long-row statistics of every matrix the custom kernel binds.


`GMRESSolverSpec` is the only spec exposing a `prec` field, so it is the composition point
on CPU. `MGRSolverSpec` is the exception to the pattern — see the note under the CPU table.

## Backends

Solver components are either **in-tree** (no external dependency) or built on a
**third-party** library. HYPRE is the only third-party library the CPU default requires, and
only for its pressure-stage AMG; the rest are independently optional.

**Every Krylov driver except MGR's is open-DARTS's own.** `GMRESSolverSpec` is in-tree even
  when preconditioned by HYPRE BoomerAMG, and the GPU GMRES/BiCGStab are in-tree cuBLAS code
  even when preconditioned by AMGX. Only `MGRSolverSpec` runs a HYPRE Krylov solver
  (`HYPRE_ParCSRFlexGMRESCreate` / `HYPRE_ParCSRGMRESCreate`).

**"GMRES" has three different implementations**: in-tree CPU (`linsolv_gmres.cpp`), in-tree
  GPU (`linsolv_gmres_gpu.cpp`, cuBLAS) and HYPRE's. They are not interchangeable and are not
  selected independently of the spec.

## Composing solvers

Two specs wrap another solver rather than being one:

* `SchurEliminationSpec(inner=..., elim_rows=..., elim_cols=..., pivot_eps=0.0)` — exact
  local block-Schur elimination of cell-local (e.g. mineral) equations around an inner
  solver, on CPU.
* `AdaptiveSolverSpec(candidates=[...], policy=..., on_timestep_failed=...)` — switches
  between candidate solvers during a run; `candidates[0]` is used first, and the policy
  decides per timestep from the previous step's state. At least one candidate is required.
  Candidates must be **engine-resident CPU registry specs** (`MGRSolverSpec`,
  `GMRESSolverSpec`, `CPRSolverSpec`, `SuperLUSolverSpec`, …): switching rebuilds the
  candidate through the open-source registry and injects it into the live engine, which a
  `GPUSolverSpec` (enum-selected by the engine factory) and a Python-resident solver
  (`PETScSolverSpec`, `PardisoSolverSpec`, owned by the model) cannot support. Both raise
  `TypeError` at construction rather than hours into a run. To retune the *current* solver
  instead of replacing it, call `model.linear_solver.update_solver(...)`, which reconfigures
  the injected solver in place without touching the Jacobian.

The open-source version has two types of linear solvers, and they cannot be mixed:

* **HYPRE-based** -- `MGRSolverSpec`: matrix storage, Krylov driver and preconditioner are all HYPRE's.
* **open-darts implementation** -- every other CPU spec (`GMRESSolverSpec`, `CPRSolverSpec`, `FSCPRSolverSpec`,
  `SuperLUSolverSpec`, ...): in-tree matrix storage and Krylov drivers. HYPRE BoomerAMG appears here only as the
  pressure-stage component of CPR / FS-CPR.

Mixing is not supported in either of two ways:

* **In time**: a run cannot switch from a HYPRE solver to an open-darts one and back.
* **By matrix storage / solver / preconditioner**: e.g. the in-tree GMRES with HYPRE's MGR preconditioner is not
  supported (the `ValueError` above), nor is an MGR cycle with an in-tree preconditioner.

Choose the family once, in `set_solver()`. Within a family you may retune the current solver with
`model.linear_solver.update_solver(...)`.

## Spec field notes

Details behind the short comments in `darts/linear_solvers/specs.py`.

**`LinearSolverSpec.proprietary_linear_type`.** The `darts.engines.linear_solver_t` enum that the
engine factory selects in builds without the open-source solver registry (the proprietary `-a`
build), where `build()` is unavailable. It lets a model declare its solver only through
`self.linear_solver` in every build: on the proprietary path `LinearSolver._apply_solver` writes
it to `params.linear_type`, but only for a spec the model chose, not for the platform default.
`None` leaves `params.linear_type` as `init()` set it (the engine or GPU default). The
open-source CPU build ignores it, because there the spec itself is built.

**`MGRSolverSpec` composite knobs** (`scaling_type`, `composite_mode`, `local_solver` and the
fields after them). Each one is applied only when set; `None` keeps the built-in behaviour of
`linsolv_mgr`, so a bare `MGRSolverSpec()` is the plain MGR solver. Setting them reproduces the
composite-model configuration that was otherwise built as a raw C++ solver.

**`GMRESSolverSpec(prec=MGRSolverSpec(...))` raises `ValueError`.** MGR runs its own
FlexGMRES / MGR cycle to a tolerance, so as a preconditioner it is a varying operator. The outer
in-tree GMRES is not flexible, its Krylov relations no longer hold, and the solve diverges into
HYPRE NaNs. Assign `MGRSolverSpec` directly to `self.linear_solver`; it contains its own flexible
Krylov driver (see the note under the CPU table).

**`FSCPRSolverSpec` layout fields** (`p_var`, `z_var`, `u_var`, `nc`). `None` is passed to C++ as
`-1`, and the factory then derives the `engine_super_elastic_cpu` layout from the block size.
`engine_pm_cpu` (displacement first, no composition variable) needs them set explicitly;
`THMCModel` does this for the pm discretizer.

**`SchurEliminationSpec` normalizes the inner CPR pressure rows.** Condensing a cell-local
equation changes the True-IMPES reference equation, so every pressure row of the reduced system
carries an arbitrary per-cell factor: the reduced and full pressure operators are the same
operator up to that factor. `build()` therefore sets `normalize_pressure_rows = 1` on every
`CPRSolverSpec` reachable from `inner` (unless already set), dividing each pressure row by its
diagonal. The GPU Schur chain (`make_gpu_schur_elim_chain`) does the same. It is not a CPR
default because without the elimination it harms convergence.

**`GPUSolverSpec.schur_elim_count`.** `K > 0` wraps the GPU chain in an exact per-cell
block-Schur elimination (`linsolv_schur_elim`) of `K` cell-local equation/unknown pairs, i.e.
pairs coupled only through the diagonal block. The chain is then built at the reduced block size
`N - K`. `schur_elim_rows` / `schur_elim_cols` (length `K` each) give the eliminated
(row, column) pairs explicitly. The AMGX-CPR family honours it; it is the GPU counterpart of
`SchurEliminationSpec`.

**`GPUSolverSpec.gmres_restart`.** Krylov subspace dimension of the outer restarted GMRES (the CPU
equivalent is `GMRESSolverSpec.restart`). `0` keeps the engine default of 50. Only the open-source
GMRES + AMGX-CPR chain reads it (`AMGXCPRSolverSpec`, with or without `schur_elim_count`); the
other GPU chains ignore it.

**`GPUSolverSpec.block_row_perm`.** Block-local equation order handed to the GPU chain (`None` =
off). Entry `r` is the original local equation placed in local row `r`; the chain solves
`P A x = P b`, which has the same solution `x`. DARTS puts local equation `k` on the diagonal of
unknown `k-1` (equation 0 on pressure). That is harmless for flowing components, but not when
equation 0 is a non-flowing mineral balance: unpivoted block ILU(0) then divides by
`d(mineral)/dp -> 0`, and the chain returns updates whose true residual is far from zero while
GMRES reports convergence (see `linear_solvers/include/linsolv_block_row_perm.hpp`). The natural
order is the cyclic shift `[n_vars-1, 0, .., n_vars-2]`. For combining it with
`schur_elim_count`, see the GPU section above.

## Build availability

The open-source solver stack is in-tree and needs no proprietary library. The proprietary
BOS backends remain optional behind the CMake switch `ENABLE_BOS_SOLVERS` (default `OFF`).
Builds that link the prebuilt proprietary `darts-linear-solvers` library have no compiled
`darts.linear_solvers.linear_solvers` extension; the spec classes still import, and only their
`build()` calls fail.
For fine control, a model may build a raw C++ solver object directly into
`self.linear_solver.handle` (for example `linear_solvers.create_mgr_solver_for_block_size(...)`);
this is valid only in the open-source build, so guard it with
`self.linear_solver.open_source_solvers_available()` and name it via
`self.linear_solver.label` for the log.

Block sizes: every block-size template of `linear_solvers` is built for block sizes up to
`OD_LINSOLV_NMAX`, the largest block size an engine is compiled for: `OPENDARTS_MAX_DIMS + 1`
(the thermal flow engines; 9 in the default build), or the poromechanics block size
`min(OPENDARTS_MAX_DIMS, 3) + 4` (components capped at 3, plus 3 displacements and
temperature) where that is larger, i.e. when `OPENDARTS_MAX_DIMS < 6`. The
top-level CMake computes it and linear_solvers passes it on as a compile definition; the solver
factories, the Python `MGRSolver_N` / `LinearSolverBOS_N` bindings and
`create_mgr_solver_for_block_size` accept the same range (the GPU CPR and Schur elimination
from 2, FS-CPR from 4). A solver for a larger block size needs a larger `OPENDARTS_MAX_DIMS`.
The HYPRE scalar preconditioners are built for block size 1 only.
