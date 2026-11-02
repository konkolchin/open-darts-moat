# Drift-flux model (DFM) wells

In a DFM well (`ms_well.MS_Type.DFM`), the phase velocities at the interfaces of the
well segments come from a drift-flux model and the mixture momentum equation of
DARTS-well (Moslehi et al., CMAME 2026), not from the Darcy flux of the other
multi-segment wells. A `Pipe` (`darts.pipes.pipe`) describes each DFM well: geometry,
initial conditions, sources, friction and drift-flux closures, and how the velocities
are evaluated. The model derives from `DFMWellModel` (`darts.models.dfm_model`), adds the
DFM wells in `set_wells` and stores their pipes in `self.wells` under the well names:

```python
class Model(DFMWellModel):
    def set_wells(self):
        self.wells = {"I1": Pipe("I1", geometry, self.physics, self.reservoir, ic)}
        self.reservoir.add_well("I1", ms_well.MS_Type.DFM, well_geometry=geometry)
```

DFM wells run on the CPU platform, with the TPFA discretization and without the adjoint
method. To combine them with live plots, list `DartsModelWithLivePlots` first among the
base classes: `class Model(DartsModelWithLivePlots, DFMWellModel)`. The models in
`models/dfm_well/` are examples. Segment 0 of a DFM well is its wellhead block;
interface m joins segments m and m + 1, and a positive velocity points from m to m + 1.

## Lifecycle

### Initialization

1. `DartsModel.init` calls `set_wells` and, before it builds the mesh, flags a DFM well
   dense (`w.dfm.dense`) if its pipe takes the momentum flux at the current state
   (`momentum='fully_implicit'`): its Jacobian block then couples every pair of its
   segments.
2. `DFMWellModel.reset`, called by `init`, registers the linear IPR connections of
   `dfm_iprs` with the engine and initializes it, which sizes the DFM arrays `w.dfm` of
   every DFM well `w` and finds the Jacobian blocks of the connections. It then enables
   the lateral heat of the wells of `dfm_heat`, clears the state of every pipe and the run
   record `dfm_history`, and binds every pipe to its well with `Pipe.bind_engine`, which
   checks the source of the pipe's properties (see the options) and writes the static
   data of a native pipe into `w.dfm`.

### Newton iterations

The Newton solver assembles with `DFMWellModel.assemble_dfm_linear_system(dt, t, i)`.
At iteration 0 of every timestep attempt:

1. `accept_pipe_states` accepts the last timestep if another Newton loop converged it
   without accepting it; otherwise it does nothing.
2. `engine.prepare_assembly(dt)` updates the well controls and the injector wellheads and
   interpolates the operators at the current state.
3. `begin_dfm_attempt` runs `Pipe.begin_attempt` of every native pipe, which evaluates
   the lagged terms of the attempt from the accepted state into `w.dfm.lag`: the profile
   parameter, the drift velocity, the momentum weight and the momentum source, among
   others.
4. The pipes evaluated in Python begin their attempt and write their velocities and
   derivatives into `w.phases_vels` and `w.phases_vels_ders`.
5. `_write_attempt_inputs` writes the source rates of the attempt, `dfm_sources(t)`, into
   `engine.dfm_src`, and the heat conductances into `w.dfm.heat`.
6. `engine.finish_assembly(dt)` evaluates the native pipes, assembles the Jacobian and
   the residual, adds `engine.dfm_src * dt` to the residual, and adds the linear IPR
   connections and the lateral heat to both.

Steps 2 and 6 release the GIL, and the pipes run between them. From iteration 1 on, an
assembly with only native pipes is one `engine.assemble_linear_system(dt)` call, which
runs no DFM Python; with a pipe evaluated in Python, it is steps 2, 4 and 6. After each
assembly the solver calls `apply_rhs_flux` and `commit_dfm_iterate`, which commits the
flow direction at every interface for the implicit momentum presets. A Newton loop of
its own calls `assemble_dfm_linear_system` in place of `engine.assemble_linear_system`
and fails the attempt on a negative status, since the linear system then holds terms of
an earlier iterate or non-finite values; its line-search trials pass `max(1, i)` and do
not call `commit_dfm_iterate`.

`assemble_dfm_linear_system` returns 0, or the negative status of the engine call that
failed, on which the Newton solver cuts the timestep:

- −1: an operator interpolation failed, and the assembly was skipped (the current
  interpolators do not report this);
- −2: a native well was not begun in this attempt, a velocity or derivative is not
  finite, or an implicit momentum evaluation failed with `momentum_fallback=False`.

### Accepted timesteps

When the Newton loop converges, `stage_dfm_accept` evaluates the segment properties of
every pipe at the converged state; a `RecoverableEvaluationError` there fails the
timestep. The engine then commits the timestep (`post_newtonloop`), and
`accept_pipe_states` stores the accepted state of every pipe, from which the next
timestep starts, and appends the time, `w.phases_vels` [m/day] and `w.dfm.level` to
`dfm_history[w.name]`. A failed attempt leaves the accepted states unchanged, so its
retry starts from the same lagged terms.

### Output and restart

- `save_dfm_well_props(..., include_phase_velocities=True)` (`darts.pipes.save_results`)
  writes the velocities of `dfm_history` if it covers every saved time, and otherwise
  those of a replay of the saved timesteps (`Pipe.replay_step`).
- `load_restart_data` resets the model, so the pipes restart from rest. To continue them
  as in an uninterrupted run, keep `state = model.get_dfm_state()` with the restart
  data, set `w.init_state = value_vector(state["blocks"][w.name])` for every DFM well
  `w` before `load_restart_data`, and call `model.set_dfm_state(state)` after it. A new
  model object also restarts the timestep size from `ts_control.dt_first`, whatever
  `restart_dt` is passed to `run`; keep `model.prev_dt` with the restart data and set it
  on the new model to continue with the same timesteps. `engine.init` writes the
  injection stream into the wellhead block of a controlled injector: if the saved block
  differs from it, as in `1ph_1comp_thermal_dfm_well_vs_olga`, `set_dfm_state` raises
  unless the saved block is first written back into `engine.X` and `engine.Xn`.

## Pipe options

| Option | Values | Default `None` |
|---|---|---|
| `prop_eval_method` | `'OBL'`: segment properties interpolated by `physics.property_itor[0]` from the `output_props` of the property container; `'direct'`: evaluated by the property evaluators, a flash per segment | `'OBL'`; `'direct'` for a pipe that needs the legacy backend |
| `backend` | `'native'`: velocities and derivatives evaluated in C++ inside the engine's assembly; `'python'`: the same arithmetic in Python between the engine calls, the reference of `'native'`; `'legacy'`: Python, with the segment properties of `prop_eval_method` | `'native'`; `'legacy'` for a pipe that needs it |
| `momentum` | `'semi_explicit'` (default), `'implicit_friction'`, `'implicit_local'` or `'fully_implicit'` (see the momentum presets) | |
| `momentum_flux` | stencil of the momentum flux: `'centred'` or `'upwind'` | `'upwind'` under `'fully_implicit'`, otherwise `'centred'` |

The `'native'` and `'python'` backends take the phase saturations and mass densities of
the segments from the engine's well operators, which the assembly interpolates anyway,
so the pipe's `'OBL'` properties must equal them. A pipe needs the legacy backend if

1. it has `diff_method='numerical'`;
2. its class overrides a per-iteration method (see the attribute contract);
3. it has `prop_eval_method='direct'`;
4. its properties fail the check of `bind_engine`, which runs after every `engine.init`:
   the well operators must be the `WellOperators` of `physics.property_containers[0]`,
   and `property_itor[0]` must give their saturations and densities bit for bit at the
   state of the well. `output_props` needs `sG`, `rhoG`, `muG` and `x<component>_in_G_mass`
   for every component, and the same for `L`, or for `L_a` and `L_b`.

The options resolve as follows; `Pipe.__init__` decides needs 1-3 and `bind_engine` need 4.

- With the defaults, a pipe that needs the legacy backend runs `backend='legacy'` and,
  unless `prop_eval_method` is given, `'direct'`, with a warning that names the need.
- An explicit `backend='native'` or `'python'` raises `ValueError` instead, and so does
  an implicit momentum preset, which needs the native backend. An implicit preset also
  raises with `backend='legacy'` or `'python'`.
- `momentum_flux='upwind'` raises unless `momentum='fully_implicit'`, the only preset
  that takes the momentum flux at the current state.
- `momentum_properties` takes only `'lagged'` and `drift_saturation` only `'face'`; other
  values raise `NotImplementedError`.

The pipe's attributes `prop_eval_method`, `backend`, `momentum_flux` and
`momentum_policy` hold the resolved values.

## Momentum presets

The momentum equation of an interface gives the mixture mass flux G there, and the
drift-flux closures split G into the phase velocities. The engine eliminates G at every
assembly in every preset, so the Newton update, restarts and the linear solvers are
those of any other model. The presets differ in the terms they take at the current
Newton iterate instead of the last accepted timestep:

| `momentum` | Current terms (`Pipe.momentum_policy`) | G | Jacobian of the well |
|---|---|---|---|
| `'semi_explicit'` | pressure gradient and gravity (`0`) | closed form in the two adjacent segments | adjacent segments |
| `'implicit_friction'` | also the wall friction (`POL_FRICTION`) | Newton solve per interface | adjacent segments |
| `'implicit_local'` | also the drift-flux closures (`POL_CLOSURES`) | Newton solve per interface | adjacent segments |
| `'fully_implicit'` | also the momentum flux (`POL_ACCEL`, with `'upwind'` also `POL_UPWIND`) | one solve per well | every pair of segments |

- `'semi_explicit'` is the scheme of DARTS-well and T2Well, with the friction, the
  closures and the momentum flux lagged. It is the default and the only preset of the
  Python backends; the native backend gives the results of `'python'`, and of `'legacy'`
  with `'OBL'` properties, bit for bit.
- The other presets need the native backend.
  - `'implicit_friction'` approaches a steady state monotonically also at timesteps far
    above the friction time, where the lagged friction oscillates from step to step.
  - `'implicit_local'` also takes the profile parameter and the drift velocity of
    `shi_t2well` or `tang_2019` at the current iterate.
  - `'fully_implicit'` also takes the momentum flux, for wells of at most 100 segments.
    Its `'upwind'` stencil can cycle where a feed joins or splits the flow; `'centred'`
    is the stencil of the lagged momentum flux.
- Every preset lags the viscosities, the interfacial tension and the momentum flux of the
  sources at the ends of the well, which `begin_attempt` evaluates from the accepted
  state.
- `Pipe.momentum_policy` holds the bits the pipe runs. They drop below the preset's,
  with a warning, where a current term is not available:
  - an override of a friction method makes any implicit preset `'semi_explicit'`;
  - an override of a closure method, a drift-flux model other than `shi_t2well` and
    `tang_2019`, or `enable_profile_parameter` or `enable_drift_velocity` set to False
    lags the closures: `'implicit_local'` runs `'implicit_friction'`, and
    `'fully_implicit'` runs with lagged closures, which raises for a pipe with immobile
    phases.
- With `momentum_fallback=True` (the default), a well whose evaluation fails in an
  assembly, because a face or well solve does not converge or a value is not finite,
  drops one level for the rest of the attempt: `'fully_implicit'` to `'implicit_local'`
  (`'implicit_friction'` with lagged closures), then to the closed form of
  `'semi_explicit'`. `w.dfm.level` holds the level in force and `w.dfm.n_fallback` the
  drops of the attempt, and `dfm_history` records the level of every accepted timestep.
  With `momentum_fallback=False`, the assembly fails with status −2.
- Under `'implicit_local'` and `'fully_implicit'`, a face that held no liquid at the last
  accepted timestep, in a well that held none, takes `sigma_default` [N/m] and, with
  `tang_2019`, `mu_liquid_default` [Pa s] if it gains liquid within the timestep. If a
  default it reads is `None`, the well then falls back to the closed form for the rest of
  the attempt.

## Sources, linear IPR and lateral heat

- The mass and energy rates of a source go into `DFMWellModel.dfm_sources(t)`, which
  returns a list of (block, rates) with the rate of every engine variable, in the sign
  of `set_rhs_flux`: negative for an inflow. It runs once per attempt, after the pipes
  have updated `current_rate`, and the engine adds `rates * dt` to the residual at every
  Newton iteration of the attempt, so the rates cannot depend on the iterate. The blocks
  of the first call hold until the next `reset`, which may change the blocks but not
  their number once it is non-zero; a source that starts later declares zero rates from
  the first attempt. A source on the head block of a well with a control other than NONE
  is skipped, with one warning, since the control equations replace the rows of that
  block. A model without a DFM well whose class defines `dfm_sources` raises `TypeError`
  at `reset`, since the Newton solver would never call it.
- A model that overrides `set_rhs_flux` keeps that path, which adds a dense array at
  every Newton iteration and can depend on the iterate: `dfm_sources` is not called, so
  that no source counts twice, and a source on a controlled wellhead enters its control
  equations.
- A `LinearDFMWellIPR` created in `set_wells` adds itself to `dfm_iprs`. The engine
  evaluates its connections in the assembly: the total rate `intercept + pi * (p_well -
  p_res - offset)`, positive into the reservoir, converts to molar rates with the state
  and the operators of the upstream block. The molar enthalpy is the last variable in
  PH, and the sum of the `S_j D_j H_j` over the sum of the `S_j D_j` otherwise. A
  connection on the head block of a well with a control other than NONE is skipped on
  both its blocks, with the warning of the sources. Every instance in `dfm_iprs` acts, so
  a second instance on a perforation raises `ValueError`; connections that add up go into
  one instance. `LinearDFMWellIPR.apply` does nothing, with one warning, so a model drops
  the call from its `apply_rhs_flux`.
- A `SemiAnalyticalWellLateralHeatTransferAssembler` created in `set_wells` adds itself to
  `dfm_heat`. Once per attempt, the model writes the conductance `C(t + dt)` of every
  segment, zero at a perforated one, and the earth temperature `T_earth` into
  `w.dfm.heat`. At every Newton iteration the engine subtracts `C * (T_earth - T) * dt`
  from the energy row of the segment, with `T` from the temperature operator, and adds
  `C * dt * dT/dx` to the Jacobian. The head block of a well with a control other than
  NONE takes no heat, since the control equations replace its rows. A model that keeps
  `set_rhs_flux` gets the heat too. The assembler's `apply` does nothing, with one
  warning, so a model drops the call from its `apply_rhs_flux`.
- `reset` registers the instances of `dfm_iprs` and `dfm_heat` with the engine. If the
  lists or the connections of an instance change after it, for example by an instance
  created later, the next attempt raises `RuntimeError`: create it in `set_wells`, or call
  `reset`, which restarts the run.

## Attribute contract

### Overriding `Pipe` methods

| Methods | Run | An override |
|---|---|---|
| friction (`Pipe.friction_methods`): `calc_Fanning_friction_factor` and the methods it calls through `self`, `calc_Reynolds_number`, `wang_darcy_friction_factor` and `colebrook` | once per attempt, in `begin_attempt` | keeps the backend; lags the friction, so an implicit preset runs `'semi_explicit'`, with a warning |
| drift-flux closures (`Pipe.closure_methods`): `update_profile_parameter`, `update_drift_velocity` | once per attempt, in `begin_attempt` | keeps the backend; lags the closures, so `'implicit_local'` and `'fully_implicit'` drop their current closures, with a warning (see the momentum presets) |
| per iteration (`Pipe.per_iteration_methods`): `eval_phase_vels`, `eval_phase_vels_and_ders`, `evaluate`, `_segment_props`, `_get_local_op_derivatives`, `_interface_derivative_blocks`; also a subclass method named `calc_mixture_densities`, which nothing calls | at every Newton iteration | keeps the legacy backend, with `'direct'` properties by default and a warning; raises with an explicit `'native'` or `'python'` backend or an implicit preset |

- An override of `begin_attempt` calls `super().begin_attempt(...)`, which commits the
  lagged terms of a native pipe: an assembly fails with status −2 for a native well
  whose lagged terms were not committed in the attempt.
- Sources enter through `source_sinks` (`RampUpRate` and its subclasses) once per
  attempt. A source with `get_boundary_momentum_flux` gives the momentum flux at its end
  of the well, and under `momentum_flux='upwind'` its `phase_momentum_fluxes` must add
  up to it. Its mass and energy rates go into `dfm_sources` (see sources, linear IPR and
  lateral heat).

An override of a per-iteration method keeps the contract of the Python evaluation:

- `evaluate` takes every operator derivative through `self._get_local_op_derivatives`
  and its interface blocks through `self._interface_derivative_blocks`;
- `_segment_props` writes the derivatives of its `'OBL'` properties into `self.dvalues`;
- an override of `eval_phase_vels` sets `vG`, `vL` and, with `diff_method='OBL'`,
  `vG_der` and `vL_der` before it returns, since `eval_phase_vels_and_ders` builds its
  output from them;
- the model calls `eval_phase_vels_and_ders`, never `evaluate`; at iteration 0,
  `eval_phase_vels` calls `begin_attempt`.

### Pipe attributes

- **Accepted state.** When the Newton solver returns a converged timestep,
  `iter_phases_props` (the segment `xG_mass`, `xL_mass`, `sG`, `sL`, `rhoG`, `rhoL`,
  `muG` and `muL`), `iter_phases_props_face` (the interface `sG`, `sL`, `rhoG` and
  `rhoL`), `rhoM_face`, `rhoM_vM`, `vM`, `vG` and `vL` [m/s] hold the accepted state.
  A native pipe keeps them until the next accepted timestep; the Python backends
  overwrite them at every iteration, except that `'python'` keeps `iter_phases_props`
  until the next accepted timestep.
- **Lagged terms.** `begin_attempt` sets the lagged terms of the attempt, among them
  `iter_phases_props0`, `iter_phases_props0_face`, `C00`, `vD0`, `w0` and `S_m`.
- **Values of the last evaluation.** For a native pipe they are in the engine:
  `w.dfm.out`, with the rows `OUT_VG`, `OUT_VL`, `OUT_VM` [m/s], `OUT_G` [kg/m2/s],
  `OUT_RHOM`, `OUT_SG`, `OUT_SL`, `OUT_RHOG` and `OUT_RHOL` of `darts.pipes.pipe`, and
  `w.phases_vels` [m/day]. The Python backends set the interface attributes at every
  iteration and, with `diff_method='OBL'`, their derivatives (`vG_der` and `vL_der`
  [m/day], `rhoM_vM_der`, `iter_phases_props_face_ders` and others), which exist only
  with these backends.

## Python inside the assembly: adaptive OBL

No DFM code runs Python inside the engine calls `prepare_assembly`, `finish_assembly`
and `assemble_linear_system`, which release the GIL: the pipes run between them. Python
can still enter these calls through the engine's adaptive OBL, as in every model. An
interpolator that reaches an OBL hypercube without supporting points evaluates them with
the operator evaluators of the physics, whose property evaluators and flash are often
Python, and takes the GIL for them. In an assembly this happens

- in `prepare_assembly`: in the operator interpolation, and in the wellhead update,
  through `well_ctrl_itor` in the checks of the well constraints and `thermal_var_itor`
  when a thermal multi-component injector is re-initialized;
- in `finish_assembly`: in the rows of the well controls (`well_ctrl_itor`).

`engine.correct_thermal` generates points in the Newton update too, outside the
assembly. DFM wells add no site. An evaluator that can run there

- evaluates only the state it is given. The engine is half-way through the assembly, so
  the evaluator does not call the engine or the model, and does not read or write the
  engine arrays (`X`, `op_vals_arr`, the Jacobian and the residual), the `w.dfm` arrays
  or the pipes;
- returns the same values for the same state: the engine caches every supporting point
  for the rest of the run, and with `cache=True` on the physics for later runs too;
- raises `RecoverableEvaluationError` (`darts.nonlinear_solvers`) for a state it cannot
  evaluate, e.g. a flash that does not converge at an overshooting Newton iterate. The
  exception leaves the engine call, no point of the failed batch is cached, and the
  Newton solver cuts the timestep. Any other exception aborts the run.

A non-finite operator value is cached with the warning "OBL generation warning:
non-finite operator detected!"; a non-finite DFM velocity then fails the assembly with
status −2, and a non-finite residual fails the Newton iteration. Point generation can
take most of the run time with a cold cache. A warm cache (`cache=True`) avoids most of
it, with the same results as long as the evaluators have not changed since the cache was
written. The parity harness `tests/dfm_trace.py` counts the entries: its `stats` command
lists, for every interpolator of a recorded trace, the supporting points generated and
the entries into its Python evaluator per stage of the assembly.
