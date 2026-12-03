# #.#.# [Future]
- DFM wells ([!350](https://gitlab.com/open-darts/open-darts/-/merge_requests/350)):
  - Add a closed-loop U-shaped geothermal water example to the test suite in models/dfm_well/1ph_1comp_u_shaped_well.
  - Support U-shaped and other non-monotonic-depth trajectories: `PETREL_PipeGeometry` derives depths and connection inclinations from the survey. Hydrostatic initialization handles both legs consistently, with temperature referenced to the selected pipe-head segment.
  - Add `TrajectoryRadialReservoir`, a radial grid swept along a three-dimensional well trajectory, with true vertical depths for simulation, trajectory-axis annulus centers in HDF5 output, and swept VTK visualization. DFM wells can run without reservoir perforations, including closed-loop configurations.
  - Add `well_segments_idx` to numerical and semi-analytical lateral heat exchange. Numerical heat exchange creates all selected connections, including perforated segments; exclude controlled wellheads and unwanted or duplicate perforation heat paths explicitly. Semi-analytical exchange automatically excludes a controlled wellhead.
- Output:
  - Well VTP output follows the three-dimensional pipe trajectory, converting positive-downward depth to ParaView Z. PETREL coordinates are relative to the first survey point. Live well-profile plots use the selected well instead of assuming a well named `I1` or the first well in the mesh. ([!350](https://gitlab.com/open-darts/open-darts/-/merge_requests/350))
  - `save_dfm_well_props()` exports scalar secondary properties in batches through OBL by default, retaining direct evaluation as an option. Optional velocity and rate reconstruction uses exact accepted timestep sizes and start times, with checks against the saved well states. ([!350](https://gitlab.com/open-darts/open-darts/-/merge_requests/350))
  - `StructReservoir` VTK output (`output_to_vtk()`) writes the same files about ten times faster, e.g. 1.2 instead of 15.4 s for 22 snapshots of SPE10 (1.1M cells) ([!391](https://gitlab.com/open-darts/open-darts/-/merge_requests/391)).
  - The CFL number saved with the initial state (e.g. `dynamic/CFL_max` in `reservoir_solution.h5`) is 0 instead of an uninitialised value ([!386](https://gitlab.com/open-darts/open-darts/-/merge_requests/386)).
  - `plot_well_time_data()` draws the simulated and history well rates as steps ([!354](https://gitlab.com/open-darts/open-darts/-/merge_requests/354)).
- When the injection composition of a rate-controlled injector changes during a run (e.g. CO2/water switches in WAG), its complete wellhead state is reinitialized (pressure, composition and, in thermal models, temperature or enthalpy), preventing failures caused by a stale injector wellhead state during control switches ([!378](https://gitlab.com/open-darts/open-darts/-/merge_requests/378)). Changing only the injection temperature updates the temperature target enforced during Newton iterations, but does not automatically reinitialize the wellhead temperature or enthalpy in `X` and `Xn`. Single-component injectors also skip this automatic reinitialization.
- OBL and operators:
  - Element-based reactive flow can tabulate its operators in fluid space, `ElementBasedReactiveFlow(..., fields_mode='table')`: no OBL axes for the minerals, exact mineral dependence, far fewer flashes for multi-mineral chemistry (e.g. `carbonated_water` with calcite, dolomite and magnesite); `fields_mode='direct'` evaluates every cell without a table. Off by default; isothermal, kinetic minerals only, a capillary pressure that does not change with the mineral content; a GPU engine reads the operators composed on the host. ([`e372f5b7`](https://gitlab.com/open-darts/open-darts/-/commit/e372f5b7))
  - `fields_mode='table'` with `composer='native'` (also `carbonated_water` `Model(..., composer='native')`) runs that composition natively, on the CPU or as a CUDA kernel on a GPU fields table, from the same Python formulas traced once into an operator program (`darts.physics.base.op_program`): the results of `composer='python'` up to the last bits of `pow`, `exp` and `log` (libm), 2D `carbonated_water` with 3 minerals at 200x200 cells 63 -> 19 min on an A100. ([`82432ff1`](https://gitlab.com/open-darts/open-darts/-/commit/82432ff1))
  - `ElementBasedReactiveFlow(..., fields_mode='table', kinetic_fields='log_kin_state')` (also `carbonated_water` `Model`) evaluates the kinetic laws per cell on interpolated log10 saturation ratios and activities, so minerals that share species (calcite, dolomite, magnesite) no longer react against their saturation ratios inside a table cell. Off by default (`'rates'`): it costs Newton iterations and, on a coarse table, shifts the saturation point of a fluid in the first interval of an axis. ([!NNN](https://gitlab.com/open-darts/open-darts/-/merge_requests/NNN))
  - Adaptive GPU interpolators keep their cached hypercubes when a device map grows past 2^31 stored values (beyond 2^20 hypercubes of a 5-D table with 81 operators); such runs stopped with a CUDA "invalid argument" error or interpolated hypercubes reported missing. ([`82432ff1`](https://gitlab.com/open-darts/open-darts/-/commit/82432ff1))
  - A Python object can now serve as the engine's operator set (`darts.interpolators.operator_set_gradient_evaluator_cpu`); a failing operator evaluation aborts the Newton iteration instead of assembling a stale Jacobian. ([`e372f5b7`](https://gitlab.com/open-darts/open-darts/-/commit/e372f5b7))
- Physics:
  - Poromechanics (`mech_discretizer`, mechanics coupled to the flow): the gravity part of the Biot volumetric strain enters the mass accumulation as a time difference, like the displacement part. It had no old-time term, so every timestep added the same mass: a coupled model with its wells shut in gained about 18.5 bar per step in a low-permeability layer, whatever the step size ([!397](https://gitlab.com/open-darts/open-darts/-/merge_requests/397)).
  - Permeability multipliers per phase: the super engines (CPU, GPU) scale each phase's flux by the harmonic connection average of its own multiplier, and `permporo_mult_ev` may return one value per fluid phase, e.g. to reduce the permeability of one phase only ([!386](https://gitlab.com/open-darts/open-darts/-/merge_requests/386)).
  - Tortuosity of molecular diffusion: `tortuosity_ev` of the property container holds one evaluator per fluid phase whose factor multiplies the diffusion weight `poro * phi_f * s_j` of the phase; the default is 1. `TortuosityPowerLaw` (e.g. Millington-Quirk, Archie) and `TortuosityRelPerm` are provided, for isothermal models on the super engines except the chemistry physics ([!386](https://gitlab.com/open-darts/open-darts/-/merge_requests/386)).
  - Thermal models with explicit solids (`nc_sol`, `np_sol`): the energy balance counts a solid's enthalpy in proportion to its saturation, like its mass (it entered with the square of the saturation), and solid phases conduct heat with their `conductivity_ev` ([!NNN](https://gitlab.com/open-darts/open-darts/-/merge_requests/NNN)).
  - `EoSPhysics`/`IAPWSPhysics`: `get_density_ev_from_flash()`, `get_enthalpy_ev_from_flash()`, `get_fugacity_ev_from_flash()` and the new `get_entropy_ev_from_flash()` return EoS property evaluators that read the phase properties from the flash result of the property container, for both P/PT and PH/PS formulations ([!351](https://gitlab.com/open-darts/open-darts/-/merge_requests/351)). `EoSDensity(eos=...)` remains for evaluation at an arbitrary (p, T, x) without a flash, e.g. by DFM pipes, and now refuses an aqueous (`AQEoS`) object, which has no volume model. `set_mixture()` calls `init_flash()` with its keyword arguments, creates the PT-flash used for initialization for PH/PS, and sets `flash_ev` of the property container of its `region` if that was added before; `IAPWSPhysics` inherits it, and the physics components may end with explicit-solid components that darts-flash does not hold (e.g. `ICE` in `moonwater`). The new static `EoSPhysics.get_flash_evs(mixture, state_spec, **init_flash_kwargs)` returns the `{PT, PH}` flash dict for a custom `PhysicsBase`.
  - Thermoporoelasticity (`mech_discretizer`): the initial temperature is the stress-free state, so the thermal load of the momentum balance and the temperature part of the Biot volumetric strain use `T - T_ref` instead of the absolute temperature. `UnstructReservoirMech.init_boundary_reference_temperature()` sets the reference of the boundary faces (`mesh.bc_ref`) ([!388](https://gitlab.com/open-darts/open-darts/-/merge_requests/388)).
  - `Initialize` (hydrostatic depth tables) takes a `gravity` argument [bar/m per kg/m3]; pass the gravity of the reservoir (`conn_mesh` default 9.80665e-5) for an initial state in discrete hydrostatic balance. The default 9.81e-5 keeps existing tables. `THM_vs_nucleus_of_strain` passes its reservoir gravity, so its initial state no longer drifts with the wells shut in ([!388](https://gitlab.com/open-darts/open-darts/-/merge_requests/388)).
  - Fixed the mineral accumulation of element-based reactive flow (mixture molar density; the balances of minerals of different density were inconsistent) and the aqueous phase fraction with gas and minerals present; a gas phase reported with zero density is treated as absent, its moles counted as aqueous (output properties no longer divide by its density). Results of multi-mineral and gas-bearing chemistry runs change. ([`e372f5b7`](https://gitlab.com/open-darts/open-darts/-/commit/e372f5b7))
  - `carbonated_water` can include an inert mineral, immobile and non-reacting, with a prescribed volume fraction per cell (`Model(..., inert_fraction=...)`, also `run_1d`, `run_2d`, `run_3d`): no extra unknown, it lowers the porosity, permeability and reacting volume of each cell. Porosity and reaction-rate outputs are per unit cell volume.
  - Super engines (CPU, GPU, adjoint) multiply the permeability-porosity multipliers of each block (one per phase) by a static factor, `mesh.mult_factor` (default 1), before its harmonic mean at a connection, so a static and a state-dependent permeability factor are averaged as their product; results of existing models are unchanged.
  - Mineral kinetics: new rate databases `kinetic_database='HermanskaOelkers'` (quartz, calcite, dolomite, magnesite, siderite; rates per BET area, converted to a geometric surface area by `KineticRate(..., roughness=...)` with `LinearReactionSurfaceArea(..., area_basis='geometric')`) and `'Rimstidt2015'` (sodium-catalysed quartz dissolution); `mechanisms=None` takes all mechanisms of a mineral. The PHREEQC and Reaktoro flashes support quartz and report the HCO3- and CO3-2 activities and the dissolved Na molality. ([!NNN](https://gitlab.com/open-darts/open-darts/-/merge_requests/NNN))
  - `carbonated_water` takes the kinetics database and roughness, `Model(..., kinetic_database='HermanskaOelkers', kinetic_mechanisms=None, roughness=8.0)` (also `run_simulation`), and has a calcite + quartz mineral set, `minerals=['calcite', 'quartz']`. ([!NNN](https://gitlab.com/open-darts/open-darts/-/merge_requests/NNN))
  - `carbonated_water` with calcite, dolomite and magnesite (`run_simulation`, `run_1d`, `run_2d`, `run_3d`) runs on the fluid-space table with `kinetic_fields='log_kin_state'` unless `fields_mode` is given: it keeps its dolomite through the 365-day initialization, in which the full-state OBL table turned all dolomite into calcite and magnesite (with `two_phase_flag=True`, all calcite into dolomite), and a 1D `run_1d` runs 3-5 times faster (16 times fewer flashes). ([!NNN](https://gitlab.com/open-darts/open-darts/-/merge_requests/NNN))
- Solvers:
  - Timestep and Newton-iteration histories contain only accepted steps, including successful solver fallbacks; `ts_control.time` stores their start times and `ts_control.time_step_size` preserves the exact sizes ([!350](https://gitlab.com/open-darts/open-darts/-/merge_requests/350)).
  - DFM wells: the phase-velocity derivatives use the operators of the current Newton iterate, evaluated after the injector wellhead update, so DFM models need fewer Newton iterations ([!380](https://gitlab.com/open-darts/open-darts/-/merge_requests/380)).
  - A NaN in the reservoir or well residual (e.g. from a property evaluation that fails at a non-physical Newton iterate) now fails the convergence test and cuts the timestep in every engine (flow on CPU and GPU, poromechanics) and in the Newton loops of the SPE11b, reaktoro-kinetics and displaced-fault models; the residual norms used to skip it and could accept the broken step. When every attempt fails, the time loops of the poromechanics examples now stop at the minimum timestep, as `DartsModel.run()` does, instead of cutting it without end. ([`c0535bf4`](https://gitlab.com/open-darts/open-darts/-/commit/c0535bf4), [`0f2b6cfe`](https://gitlab.com/open-darts/open-darts/-/commit/0f2b6cfe))
  - A linear solve whose solution contains a NaN or Inf now fails and cuts the timestep in every engine, also with the direct solvers SuperLU, cuDSS and cuSOLVER, which report success for a NaN right-hand side. ([`cf1a55a4`](https://gitlab.com/open-darts/open-darts/-/commit/cf1a55a4))
  - A Newton loop stops at a stationary point only while its reservoir residual stalls above the tolerance. A converged or zero reservoir residual (e.g. a reservoir decoupled from its wells, as in `CoaxWell`) no longer cuts timesteps whose wells are still converging. ([!381](https://gitlab.com/open-darts/open-darts/-/merge_requests/381))
  - `stationary_point_repeats` of the nonlinear solver spec (default 2, as before) sets how many earlier residuals within `stationary_point_tolerance` end a Newton attempt as stationary: 0 cuts an attempt stuck at a residual floor or in a cycle after one repeat instead of three ([!386](https://gitlab.com/open-darts/open-darts/-/merge_requests/386)).
  - `NewtonSpec.phase_stop` (`PhaseStopSpec`, off by default) stops the Newton update of a block at a phase boundary instead of letting it jump across and cycle; `phase_disappearance()` builds the boundary of a disappearing phase, e.g. the dew point of a drying block or the bubble point of dissolving gas, from the tie-line of the Newton iterate, on CPU and GPU (`docs/technical_reference/solvers.md`) ([!386](https://gitlab.com/open-darts/open-darts/-/merge_requests/386)).
  - GPU AMGX-CPR chain: three opt-in `GPUSolverSpec` options make the linear solver faster. `cell_order` with `darts.linear_solvers.tile_red_black_permutation` orders the cells of a structured grid in red-black tiles, which shortens the ILU(0) triangular solves (a 3-mineral model runs 1.7-2.0x faster at 200^2-800^2 cells, 2.0-2.5x with all three options); `ilu0_decouple_rows` takes long well rows out of the ILU(0); `spmv_kernel='custom'` replaces the cuSPARSE block SpMV by an in-tree kernel with the same results ([!362](https://gitlab.com/open-darts/open-darts/-/merge_requests/362)).
  - GPU engines free their device memory when `engine.init()` runs again on the same engine (`DartsModel.reset()`, called by `load_restart_data()` and at every evaluation of the optimization module); each re-initialization used to leak about 1.3 GB on SPE10 (1.1M cells), so GPU optimization loops ran out of memory. Deleted GPU models also free their velocity-reconstruction buffers ([!391](https://gitlab.com/open-darts/open-darts/-/merge_requests/391)).
  - The `FlashError` of the PHREEQC and Reaktoro flashes is a `RecoverableEvaluationError`, so `NewtonSolver` cuts the timestep on a flash failure, with a GPU rollback, instead of stopping the run. ([`35f3e5c8`](https://gitlab.com/open-darts/open-darts/-/commit/35f3e5c8))
  - Round-off stalls of the Newton iteration can be accepted (`roundoff_accept_factor` of the nonlinear solver spec, off by default; on in `carbonated_water`): a stationary point reached while the updates no longer move the state passes when the residuals are within that factor of the tolerances, instead of cutting the timestep. Such a floor appears where a stiff coupling needs a correction below the resolution of a double, e.g. the producer cells of 2D `carbonated_water` at 800x800.
- Models:
  - `BaseModels`, `CCS`, `SPE11b`, `CoaxWell`, `GeoRising`, `fracture_network`, `effect_of_potential_energy`, `cpg_sloping_fault` and `Adjoint_PXflash_geothermal` take their EoS densities and enthalpies from the flash via `get_*_ev_from_flash()`; the DFM well models keep the plain-EoS evaluators ([!351](https://gitlab.com/open-darts/open-darts/-/merge_requests/351)).
  - `moonwater`: lunar regolith with water ice at 1 Pa, heated and produced from the upper half of a borehole for 28 days (axisymmetric r-z, rarefied vapour flow, ice as an explicit solid kept at equilibrium with the vapour through darts-flash fugacities) in a closed crucible and in situ with an open far field; both run in the CPU regression suite, and `plotting.py` animates the runs `main.py` saves, with the extraction performance and the P-T and P-h state of every cell ([!NNN](https://gitlab.com/open-darts/open-darts/-/merge_requests/NNN)).
  - `chemistry/carbonated_water`: the change of the mineral volume fractions limits the timestep (`ts_control.eta` = 0.02), also in the first step after a report time, so the permeability multiplier no longer grows several-fold within a step at the dissolution front, where the Newton iteration failed and evaluated PHREEQC far from the physical states. Its timesteps and results change slightly ([!383](https://gitlab.com/open-darts/open-darts/-/merge_requests/383)).
  - `chemistry/carbonated_water` on GPU: after a PHREEQC failure the shorter retry starts from the last converged state; it used to restart from the failed state until the minimum timestep stopped the run ([!383](https://gitlab.com/open-darts/open-darts/-/merge_requests/383)).
  - `THM_vs_nucleus_of_strain`: the thermal cases start from a geothermal gradient on an absolute temperature scale instead of T = 0 ([!388](https://gitlab.com/open-darts/open-darts/-/merge_requests/388)).
  - `THM_vs_nucleus_of_strain`: the bottom face is a roller instead of fixed (`STUCK(0, 0)`), and which z face is the free surface follows `idata.mesh.z_axis_direction` ([!388](https://gitlab.com/open-darts/open-darts/-/merge_requests/388)).
- Geomechanical models run multithreaded, and additional optimizations done ([!358](https://gitlab.com/open-darts/open-darts/-/merge_requests/358)):
  - Jacobian assembly of the mechanics engines, mesh discretization and the stress and Darcy-velocity post-processing are parallelized on CPUs; `pm_discretizer` models keep them serial.
  - Faster reading of large gmsh meshes.
  - FS-CPR smooths the mechanics stage with l1-Jacobi, whose convergence does not depend on the thread count, instead of hybrid Gauss-Seidel; it is faster on large 3D models with many threads and can be slower at 1 thread. New `FSCPRSolverSpec` options `u_amg_relax_type` / `p_amg_relax_type` select the BoomerAMG smoothers of the mechanics and flow stages.
  - `THMCModel` solves with GMRES + FS-CPR by default instead of SuperLU; models with fault contacts or `enable_dynamic_mode` keep SuperLU.
  - `pm_discretizer` models: fixed a Jacobian entry for inflow through the first boundary and the reported `CFL_max` under OpenMP.
  - `THM_vs_nucleus_of_strain`: `rect_*` meshes are regenerated only when their inputs change, and VTK output computes the constant rock fields once (optimization).
  - Windows: `build_darts_cmake.bat` built hypre without OpenMP before - fixed now; need to rebuild the thirdparty libraries with `-c` to take effect.
- Tools:
  - Reading well controls that change in time from Eclipse schedule files (only some keywords and parameters are supported) and xlsx files, with an option to coarsen the timestep, so the injected volume and heat are preserved (`docs/technical_reference/well_controls.md`) ([!354](https://gitlab.com/open-darts/open-darts/-/merge_requests/354)).
- Build system and CI/CD:
  - Requires `open-darts-flash==0.15.0` ([!351](https://gitlab.com/open-darts/open-darts/-/merge_requests/351)).
  - `helper_scripts/install_darts.sh` accepts `-j N`, `-jN` and `--jobs N` in any position, and its non-editable install with `--with-deps` replaces an installed open-darts of the same version ([!386](https://gitlab.com/open-darts/open-darts/-/merge_requests/386)).
  - The reference checks of the model test suite (`check_performance`, `THMCModel.check_performance_data`, `compare_vtk_with_ref`, the well time-series comparison), the poroelastic convergence test and the linear-solver unit tests fail on a NaN or inf in the results; a NaN solution used to pass them. ([`6232b457`](https://gitlab.com/open-darts/open-darts/-/commit/6232b457))
  - Linear solvers are built for exactly the block sizes the engines use, up to `OPENDARTS_MAX_DIMS + 1` (9 by default) instead of at least 13, which cuts the compile time of the block-size-dependent solver sources by a third; every solver accepts that whole range, also in builds with `OPENDARTS_MAX_DIMS >= 13` (FS-CPR took block sizes 4-8 only) ([!362](https://gitlab.com/open-darts/open-darts/-/merge_requests/362)).
- Breaking changes:
  - Results of poromechanical models with the mechanics coupled to the flow change (e.g. SPE10_mech); decoupled runs (`decouple_geomech()`) are unchanged. Re-baseline the reference data of coupled models ([!397](https://gitlab.com/open-darts/open-darts/-/merge_requests/397)).
  - Super-engine operator layout: `MULT_OP` holds one operator per phase, so `LAMBDA_OP` and the later operators move by `nph - 1` and a physics has `n_vars * (2 * nph + 2) + 8 * nph + 2` operators. Custom operator evaluators with their own layout must follow ([!386](https://gitlab.com/open-darts/open-darts/-/merge_requests/386)):\
  {- Before: self.LAMBDA_OP = self.MULT_OP + 1;          values[self.MULT_OP] = mult -}\
  {+ Now:    self.LAMBDA_OP = self.MULT_OP + self.nph;  values[self.MULT_OP : self.MULT_OP + self.np_fl] = mult +}
  - DFM `Pipe` now defaults to `prop_eval_method="OBL"` (previously `"direct"`). Register phase saturations, densities, viscosities, and component mass fractions in `output_props`, or pass `prop_eval_method="direct"` to retain direct evaluation. ([!395](https://gitlab.com/open-darts/open-darts/-/merge_requests/395))
  - DFM pipe-model base class renamed. Before: `from darts.models.dfm_model import DFMWellModel`; now: `from darts.models.dfm_pipe_model import DFMPipeModel`. Update imports and model base classes ([!350](https://gitlab.com/open-darts/open-darts/-/merge_requests/350)).
  - `save_dfm_well_props()`: before, secondary properties were evaluated directly; now the default is `prop_eval_method="OBL"`. Pass `prop_eval_method="direct"` to retain direct evaluation. Velocity/rate reconstruction requires a complete in-memory accepted-step history aligned with all saved well states; incomplete or restarted histories raise `ValueError` instead of reconstructing from timestamp differences ([!350](https://gitlab.com/open-darts/open-darts/-/merge_requests/350)).
  - Numerical DFM lateral heat exchange no longer skips perforated segments automatically. Use `well_segments_idx` to exclude perforated segments where the lateral heat exchange is not intended ([!350](https://gitlab.com/open-darts/open-darts/-/merge_requests/350)).
  - Results of models with DFM wells change slightly; re-baseline their reference data ([!380](https://gitlab.com/open-darts/open-darts/-/merge_requests/380)).
  - Solvers for block sizes above `OPENDARTS_MAX_DIMS + 1` are no longer built: a default build (`OPENDARTS_MAX_DIMS = 8`) has no Python `MGRSolver_10`-`MGRSolver_13` / `LinearSolverBOS_10`-`LinearSolverBOS_13`, and `create_mgr_solver_for_block_size` / `create_linear_solver` reject block sizes 10-13; raise `OPENDARTS_MAX_DIMS` for them. ([!362](https://gitlab.com/open-darts/open-darts/-/merge_requests/362))
  - The MCSGS stage of the GPU AMGX-CPR chain is removed: `DARTS_CPR_STAGE2=mcsgs` now runs the default block ILU(0); the stage is kept on branch `avnovikov/gpu_fsai_mcsgs` ([!362](https://gitlab.com/open-darts/open-darts/-/merge_requests/362)).
  - Models whose Newton loops stalled on a converged reservoir residual take different timesteps, e.g. `CoaxWell` and `fracture_network` case 1; re-baseline their reference data ([!381](https://gitlab.com/open-darts/open-darts/-/merge_requests/381)).
  - Thermoporoelastic models with a non-zero initial temperature give different displacements and stresses, and, with the mechanics coupled to the flow (`decouple_geomech=False`), a different porosity next to free boundaries; re-baseline their reference data ([!388](https://gitlab.com/open-darts/open-darts/-/merge_requests/388)).
  - Results of thermal models with explicit solids change; re-baseline their reference data, and drop model-side corrections of the solid enthalpy term, which would now count it twice ([!NNN](https://gitlab.com/open-darts/open-darts/-/merge_requests/NNN)).
  - Geomechanical models that do not choose a linear solver solve with GMRES + FS-CPR instead of SuperLU, so their results change at the solver tolerance; set `self.linear_solver.spec = SuperLUSolverSpec()` before `super().set_solver()` to keep the direct solve ([!358](https://gitlab.com/open-darts/open-darts/-/merge_requests/358)).
  - FS-CPR mechanics-stage smoother. Before: hybrid symmetric Gauss-Seidel; now: l1-Jacobi (`FSCPRSolverSpec.u_amg_relax_type=18`). Linear iteration counts and results of models with FS-CPR change; re-baseline their reference data, or pass `u_amg_relax_type=None` to keep the previous smoother ([!358](https://gitlab.com/open-darts/open-darts/-/merge_requests/358)).
  - Geomechanical models in MT builds run with the `darts.engines` default thread count (half of the cores) unless `OMP_NUM_THREADS` or `set_num_threads()` sets it, so their results depend on the machine; set `OMP_NUM_THREADS=1` for single-thread runs ([!358](https://gitlab.com/open-darts/open-darts/-/merge_requests/358)).
  - Re-baseline reference results of element-based reactive-flow models with several minerals or with a gas phase (`carbonated_water` calcite+dolomite and three-mineral cases). ([`e372f5b7`](https://gitlab.com/open-darts/open-darts/-/commit/e372f5b7))
  - The nested-kinetics option of the chemistry physics and of the `carbonated_water` model is replaced by `fields_mode` (`AffinityFieldsReservoirOperators` and `operator_composition_cpu_interpolator` are removed) ([`e372f5b7`](https://gitlab.com/open-darts/open-darts/-/commit/e372f5b7)):\
  {- Before: physics.nested_kinetics = True   # or Model(..., nested_kinetics=True) -}\
  {+ Now:    ElementBasedReactiveFlow(..., fields_mode='table')   # or Model(..., fields_mode='table') +}
  - `engine.assemble_linear_system(dt)` returns the negative code of a failed operator evaluation instead of 0; C++ callers that tested the return value for 0 must treat negative values as a failed assembly. ([`e372f5b7`](https://gitlab.com/open-darts/open-darts/-/commit/e372f5b7))
  - `ReactionMechanism` (`darts.physics.properties.kinetics`) takes its reaction orders per `kin_state` key and its options after `Ea` as keywords, and `evaluate()` takes the flash's `kin_state` instead of one activity ([!NNN](https://gitlab.com/open-darts/open-darts/-/merge_requests/NNN)):\
  {- Before: ReactionMechanism('acidic', T_ref, k, Ea, n, p, q).evaluate(T, activity, SR) -}\
  {+ Now:    ReactionMechanism('acidic', T_ref, k, Ea, p=p, q=q, orders={'Act(H+)': n}).evaluate(T, kin_state, SR) +}
  - OBL caches of chemistry runs with a subset of the kinetic mechanisms (e.g. `carbonated_water` with `kinetic_mechanisms=['acidic', 'neutral']`) have their own file names; delete the caches such runs wrote before, which can mix the values of different mechanism sets. ([!NNN](https://gitlab.com/open-darts/open-darts/-/merge_requests/NNN))
  - The Reaktoro flash leaves the duplicate dissolved-silica species `H4SiO4(aq)` of supcrtbl out of the aqueous phase: Si-bearing systems change their results (quartz solubility about halves) and lose that aqueous-species column; their OBL caches get new file names ([!NNN](https://gitlab.com/open-darts/open-darts/-/merge_requests/NNN)):\
  {- Before: AqueousPhase(speciate(elements)) with SiO2(aq) and H4SiO4(aq) -}\
  {+ Now:    the same species without H4SiO4(aq) +}
  - A kinetic law used with `kinetic_fields='log_kin_state'` lists the `kin_state` entries it reads and takes the minimum function as an argument, as `KineticRate` does (and passes it on to `ReactionMechanism.evaluate(..., minimum=min)`) ([!NNN](https://gitlab.com/open-darts/open-darts/-/merge_requests/NNN)):\
  {- Before: KineticRate.surface_rate(kin_state, temperature) -}\
  {+ Now:    KineticRate.surface_rate(kin_state, temperature, minimum=min), KineticRate.kin_state_keys +}
  - `carbonated_water` `run_simulation` and `run_2d` default to `fields_mode='auto'` (see Physics), which changes the results of calcite + dolomite + magnesite runs; the initialization lets the maximum timestep grow back to 5 days after a cut, which changes runs whose initialization cuts it ([!NNN](https://gitlab.com/open-darts/open-darts/-/merge_requests/NNN)):\
  {- Before: run_simulation(..., fields_mode=None), run_2d(..., fields_mode=None) -}\
  {+ Now:    run_simulation(..., fields_mode='auto', kinetic_fields=None), run_2d(..., fields_mode='auto') +}

# 2.1.0 [26-10-2026]
- **PT evaluation for saturation initialization is now inferred automatically.** `PropertyContainer.compute_saturation(state_pt=None, evaluate_PT_from_PHflash=False)` is now `compute_saturation(state_pt=None)`. When `state_pt` is supplied, PH/PS flash objects automatically use their direct PT evaluation path. **Migration:** `compute_saturation(state, evaluate_PT_from_PHflash=True)` → `compute_saturation(state)`.
- Add OLGA-style linear IPR support for controlling injectivity/productivity of DFM wells ([!305](https://gitlab.com/open-darts/open-darts/-/merge_requests/305))
- Add `AirViscositySutherland` to `darts/physics/properties/viscosity.py` ([!305](https://gitlab.com/open-darts/open-darts/-/merge_requests/305))
- GPU runtime container image ([!352](https://gitlab.com/open-darts/open-darts/-/merge_requests/352)):
  - New Apptainer image with open-DARTS for NVIDIA GPUs, `oras://registry.gitlab.com/open-darts/open-darts/darts-gpu`: runs on any Linux host with an AVX2 CPU and an NVIDIA driver r525 or newer and includes the cuDSS GPU direct solver (`CuDSSSolverSpec`); Reaktoro chemistry is not included, IPhreeqc is (`docs/containers/apptainer.md`).
  - New CMake variable `CPU_ARCH` (default `native`) sets `-march` of GPU builds, so that GPU wheels also run on CPUs older than the build host's.
  - GPU engine: `get_mesh_tran_d()`, `get_mesh_tranD_d()` and `get_Xn_d()` return the device copies, so that a host edit of `mesh.tran`, `mesh.tranD` or `Xn` after `init()` can be pushed with `copy_data_to_device()`; before, it was ignored on `platform='gpu'`.
  - CI: the GPU tests run inside the runtime image, `development` pipelines publish it, the builder image is ~3 GB smaller, and `RUN_TESTBENCH=1` (off by default, e.g. for scheduled pipelines) triggers the model testbench; `RUN_APPTAINER_DEPLOY` is replaced by `RUN_RUNTIME_IMAGE` and `RUN_RUNTIME_IMAGE_DEPLOY` (`docs/for_developers/ci_cd_gpu_images.md`).
- **Three-phase physics with OBL history variables now runs** (`history_fields=[HistoryField(...)]`, e.g. Killough hysteresis with `sg_max`, or a velocity-dependent property with a lagged velocity axis). The interpolators for three-phase operator sets with one or two history axes (`*_d_4_48`, `*_d_5_56`, `*_d_6_56`, ...) were not compiled, and the fallback to a wider interpolator deadlocked the first assembly; they are now exposed. Composition extrapolation at the simplex boundary (`OperatorsBase.extrapolate`) treated history values as compositions and dropped them from the reference states, which failed with a shape error; history values are now kept unchanged. Two-phase models and models without history variables are unaffected. ([!361](https://gitlab.com/open-darts/open-darts/-/merge_requests/361))
- **Super-engine assembly skips the diffusion/conduction block exactly where it is zero (CPU and GPU).** Structured grids hand the engine a geometric `tranD` on every connection, so the block ran on every isothermal model and only produced zeros: per assembly the engines now check whether any reservoir block has a non-zero gradient operator (value or derivative) in the mass rows / the energy row and skip the rows that have none; the flags are sticky, so a model with diffusion or conduction pays one scan. Bit-identical results. Assembly loop per Newton iteration on SPE10: 60 -> 34 ms (66k cells, 1 thread), 174 -> 128 ms (1.1M cells, 8 threads), GPU kernel 2.9 -> 2.2 ms (1.1M cells, A100); Norne (3 components) 87 -> 53 ms; thermal models with diffusion unchanged, conduction-only thermal models -25 %.
- **The well-control interpolator stays on the CPU on the GPU platform.** Its operators are only ever evaluated on the host one well state at a time (constraints, rates, well-head Jacobian rows), and a device interpolator turned each evaluation into a host-device-host round trip: 0.78 -> 0.11 ms per assembly for the 5 SPE10 wells, identical iteration counts. CPU interpolators evaluate fewer than 64 states without an OpenMP parallel region, so these single-state evaluations stay cheap with many threads and on a busy host.
- **The output-property interpolators (`physics.property_itor`) also stay on the CPU on the GPU platform**, as do the initialization interpolators (`comp_itor`) of `ElementBasedReactiveFlow`: only host code evaluates them (reporting, VTK output, initialization), so GPU models no longer allocate device memory for them. Report values are unchanged. ([!349](https://gitlab.com/open-darts/open-darts/-/merge_requests/349))
- **Faster OBL supporting-point generation for property containers with a batch form** (new optional `PropertyContainer.evaluate_batch()`): the reservoir, well and well-control operators then evaluate the new points of an interpolation together with numpy arrays, also in `ParallelEvaluator` workers and, in the CPU adaptive interpolator, for the missing vertices of a single-point lookup (the well controls), and give the values of `evaluate()` when the batch form repeats its arithmetic (`docs/for_developers/parallel_operators.md`). Containers without it are unaffected. ([!349](https://gitlab.com/open-darts/open-darts/-/merge_requests/349))
- **Adaptive GPU interpolators: lower fixed cost per call and smaller device maps.** A call whose hypercubes are all cached waits for one small status read-back instead of device-wide synchronizations and blocking copies, and each device hypercube map starts at 2048 slots instead of about 50-100 MiB and doubles as it fills (a failed allocation while it grows stops the run with a message). Results are bit-identical. Testbench Norne (123 GPU interpolators per assembly): a cached assembly takes 3.7 instead of 16 ms, and peak GPU memory drops from 27.0 to 8.1 GiB together with the CPU property interpolators. ([!349](https://gitlab.com/open-darts/open-darts/-/merge_requests/349))
- **GPU thermal super engines: exact rock-conduction Jacobian.** In the assembly kernel of `engine_super_gpu.tpp` the rock-conduction block looped `for (uint8_t v = 0; v < N_VARS; v++)` inside a thread that owns column `v` of the block, so every energy-row entry received `gamma * sum_v' dT/dx_v'` instead of `gamma * dT/dx_v` (`gamma = tranD dt ((1-phi_i) k_i + (1-phi_j) k_j) / 2`); the residual was right, so Newton still converged, but only linearly wherever conduction matters. Introduced by 9a63ea37 (2024-12-02); affects every `engine_super_gpu<NC>_<NP>_t` with `rcond > 0` (CPU and isothermal GPU engines are unaffected). A finite-difference check of the assembled Jacobian against the engine's own residual on `models/2ph_geothermal` gives an error of 290.3 (= 2 gamma) before and 2.3e-3 (as on the CPU) after the fix; on a PH CO2-hydrate model the GPU needed 12,574 instead of 37 timesteps and returned 20 % less hydrate. Thermal GPU reference results committed after 2024-12-02 embed the error (the GPU CI tolerances do not detect it).
- **`RecoverableEvaluationError`** (`darts.nonlinear_solvers`): raise it from a property/flash evaluator (it propagates out of the OBL supporting-point generation of the assembly or of `correct_thermal`) or from a Newton pre/post routine when the current trial state cannot be evaluated, e.g. a PH flash that does not converge at an overshooting iterate. `NewtonSolver` then fails the attempt through the ordinary failed-step path (rollback to the last accepted state, timestep cut) and reports the message as `status.divergence_reason`; the OBL batch that raised is not cached. Any other exception still aborts the run. Not caught by `MechanicsNewtonSolver`; with `parallel_evaluation=True` a worker exception makes the pool batch fall back to serial evaluation, so the error reaches `NewtonSolver` in the same way.
- **Four-phase thermal super engines** `engine_super_cpu2_4_t`, `engine_super_cpu3_4_t`, `engine_super_gpu2_4_t`, `engine_super_gpu3_4_t`: CO2-H2O physics with aqueous, gaseous CO2, liquid CO2 and hydrate (or ice) phases -- with the kinetic hydrate pseudo-component for `NC=3` -- failed in `PhysicsBase.set_engine` with a `NameError`. The CPU bindings are from `sajjad/ipr`; the matching OBL interpolators (`*_d_3_61`, `*_d_4_71`) were already exposed.
- **GPU Schur elimination converges like the full chain once combined with `block_row_perm`.** The reduced system's True-IMPES reference equation was the first retained balance (the Ca balance in a calcite model), whose scale varies by orders of magnitude between cells, and the full pressure-row normalization that compensated for it raises the pressure matrix's asymmetry and leaves AMG ineffective: GMRES(50) made no progress on the hard captured systems and the model crawled at 370 linear iterations per Newton. With the permutation applied outside the Schur wrapper (pairs translated by the engine) the reference is the retained flowing balance, the chain keeps the sign-only scaling, and the calcite model runs 0.98 simulated days in the 4 minutes the full chain needs for 0.52, at 30 linear iterations per Newton. `DARTS_CPR_NORMALIZE_ROWS` overrides the scaling choice.
- **The end-of-run `----- TS/NI/LI -----` totals now reach the run log as well as the console** (`SolverStats.log()`, INFO level on the darts output stream, called by `DartsModel.run()` whatever `verbose` is; the console copy stays `SolverStats.print()` behind `verbose`, as before). The line moved from the C++ engine to Python in [!327](https://gitlab.com/open-darts/open-darts/-/merge_requests/327) and became a `print()`: stdout is not the stream `redirect_darts_output()` captures, so a redirected run had the per-`run()` totals nowhere in its log -- the one place a finished or crashed run is read back from -- while `verbose >= 2` did put the timer breakdown there. A run that does not redirect now shows the line twice at `verbose >= 1`, both copies being the terminal. Silence the log copy with `logging.set_logging_level(logging.LoggingLevel.WARNING)`; both share one `stats.format()`.
- **Divergence guard for the Newton iteration** (`NewtonSpec.max_residual`, `max_residual_growth`, `residual_growth_floor`, `max_update_ratio`, `max_hypercube_jump`; all off by default). A diverging Newton iteration used to run to `max_iterations`, paying a full assembly per garbage iterate -- with adaptive OBL that is supporting-point evaluation at states nobody will ever visit (measured on a reactive-transport case: 99% of the wall time in the timesteps that eventually failed; five single iterates produced 83% of a 14M-point cache). The guard fails the timestep as soon as the residual history (absolute bound, or growth against the smallest residual of the timestep) or the *proposed* update (change per variable relative to `ts_control.eta`, or OBL hypercubes hopped per axis, judged BEFORE the update is applied) says the iteration has diverged. It takes the ordinary failed-step path; the reason is in `status.divergence_reason`, the count in `stats.n_divergence_aborts`. See `docs/technical_reference/solvers.md`.
- **Timestep regrowth limiter after a failed step** (`TimestepControl.regrowth_hold_steps` / `regrowth_factor` / `regrowth_cap`; off by default). With the plain controller a failed step is retried at `dt/dt_mult` and then regrown by `dt_mult` straight back into the size that failed. During the hold `DartsModel.run()` bounds the step through `ts_control.effective_dt_max()` (growth relative to the step just accepted; a step clipped to the stop time keeps the previous reference); `dt_max` itself is never modified.
- **ILU(0) on GPU: an exact-zero pivot no longer aborts the linear solve** (`cusparseXbsrilu02_numericBoost`; `DARTS_ILU0_BOOST=0` disables). The tolerance that decides what counts as a zero pivot is ABSOLUTE (`std::numeric_limits<double>::min()`), only the boost value is scaled from `max|a_ij|`. A tolerance relative to `max|a_ij|` looks scale-invariant but is anchored to the largest entry of the whole matrix rather than the local pivot scale.
- **A failed AMGX setup now fails the linear-solver setup** instead of being ignored: the return code of `AMGX_solver_setup` was discarded, so a failure surfaced only as GMRES reaching its iteration cap. The next setup rebuilds the AMG hierarchy.
- **`gmres_restart`** (`sim_params` / `GPUSolverSpec`): the restart length of the GPU GMRES was hard-wired to 50 and unreachable from Python.
- **`block_row_perm`** (`sim_params` / `GPUSolverSpec`): block-local equation reordering for the GPU chain (`linsolv_block_row_perm`). DARTS places local equation 0 on the pressure diagonal; when that equation is a non-flowing mineral balance its `d/dp` vanishes as the mineral is exhausted and the unpivoted cuSPARSE block-ILU(0) divides by it -- GMRES then reported 1e-5 while the TRUE residual was O(1)..1e5. The permutation `[n_vars-1, 0, .., n_vars-2]` re-pairs every balance with the unknown it controls (combines with `schur_elim_count`: the pairs stay in the original numbering). Applied to every block row except the well heads.
- **Flow models with MPFA discretization can now be run multithreaded (CPU).** With more than one OpenMP thread, flow models discretized with MPFA (C++ discretizer, MPFA super engine) ran without an error but with a wrong Jacobian and residual, which is why the MPFA examples forced one thread; they now give the results of a 1-thread run within the linear-solver tolerance, and `2ph_do_thermal_mpfa` and `Adjoint_mpfa` no longer call `set_num_threads(1)`. MPFA-MPSA geomechanics models are not affected by this change. ([!347](https://gitlab.com/open-darts/open-darts/-/merge_requests/347))
- OBL and operators:
  - A run that reuses an OBL point cache reads each cache file that fits in a quarter of the RAM once, sequentially, before mapping it, instead of paging it in one page per lookup: runs whose cache is on a rotational disk or a network file system and not in the page cache are no longer I/O-bound. Results are unchanged.
- Solvers:
  - When the injection composition of a rate-controlled injector changes during a run (e.g. CO2/water switches in WAG), its complete wellhead state is reinitialized (pressure, composition and, in thermal models, temperature or enthalpy), preventing failures caused by a stale injector wellhead state during control switches. ([!378](https://gitlab.com/open-darts/open-darts/-/merge_requests/378))
    Changing only the injection temperature updates the temperature target enforced during Newton iterations, but does not automatically reinitialize the wellhead temperature or enthalpy in `X` and `Xn`. Single-component injectors also skip this automatic reinitialization.
  - CPU FGMRES reports a solve whose residual is already below machine precision (a vanishing right-hand side, or a tolerance below round-off) as converged, so it no longer cuts the timestep under the new default `on_linear_nonconvergence='cut'`. ([!373](https://gitlab.com/open-darts/open-darts/-/merge_requests/373))
  - EPM well BHP constraints keep the configured injection maximum or production minimum during zero or reversed flow, preventing spurious control switches at startup and schedule changes. This allows us to activates BHP constraints from initialization for the fracture-network example.
  - CPU CPR (block ILU(0) stage): diagonal blocks are inverted after row equilibration and a singular block falls back to a scaled identity instead of the identity, so the strongly row-scaled well-segment blocks of thermal compositional models (e.g. a shut-in multi-segment producer) no longer make GMRES fail with rc -4. Results of CPU CPR runs change at round-off level. ([!357](https://gitlab.com/open-darts/open-darts/-/merge_requests/357))
- Geomechanical models ([!355](https://gitlab.com/open-darts/open-darts/-/merge_requests/355)):
  - `mech_discretizer`: fixed traction and face displacement where the Biot coefficient or thermal expansion jumps between cells (layered models); the two-layer Terzaghi displacement error drops from 0.213 m to 0.0043 m. Results of such models change; homogeneous cases are unchanged to round-off.
  - `mech_discretizer`: fixed boundary faces on non-orthogonal meshes (loaded no-flow faces were off by up to 30% on hex), the gravity term of the interface pressure, and two crashes/memory corruptions with `neumann_boundaries_grad_reconstruction = False` and `gradients_extended_stencil = True`. `SPE10_mech` thermal runs change by less than 0.1%.
  - `UnstructReservoirMech.init_gravity()` without `gravity_coeff` now uses g instead of Newton's gravitational constant; an unknown direction raises `ValueError`.
  - `pm_discretizer` VTK output now writes E and nu per region.
- Geomechanical models ([!323](https://gitlab.com/open-darts/open-darts/-/merge_requests/323)):
  - DARTS:
    - `mech_discretizer`: boundary rows of the displacement-gradient least squares are equilibrated (no more indefinite diagonal blocks and FS-CPR divergence);
    - new `check_displacement_diagonal()` in `mech_discretizer` and `pm_discretizer`;
    - non-finite pressure/temperature gradient inverses are reported (`RuntimeError`);
    - multi-segment wells in mechanics models: fixed well gravity sign and head depth ([link](https://gitlab.com/open-darts/open-darts/-/work_items/101)), `add_perforation` requires `well_index`; new `idata.mesh.z_axis_direction` (`'downwards'`/`'upwards'`) sets the gravity direction, `SPE10_mech` uses `'upwards'`;
    - optimization: rock properties evaluated once per mesh tag (faster discretization), stencil arrays sized from the actual stencils (reduced memory allocation);
    - vtk output: fixed effective stress (shear components) and viscosity;
    - `darts.physics.geomechanics.nucleus_of_strain`: the C++ nucleus-of-strain solution `_proxygeomech` is built by the open-darts CMake and shipped in the wheel (CUDA path in GPU builds), with a regression test; added thermoelastic stress, fixed total stress;
    - `darts.tools.vtk_io` / `cicd_tools`: vtk and performance comparison with reference files;
    - recovered the MshIO version with the mesh memory fix (41x41x66: 52.5 GB to 9.6 GB).
  - `THM_vs_nucleus_of_strain` model:
    - rock properties set by mesh tags (`idata.other.set_props_by_tags`), inheritable cases, rock-property checks;
    - reworked mesh generation, externally generated meshes, mesh checker (`check_mesh.py`);
    - fault stability analysis and plotting
    - equilibrium (K0) check;
    - temperature-dependent water viscosity (`MaoDuan2009Shifted`) and density;
    - optional discretization cache (`idata.other.cache_discretization`, off by default);
    - checked in the pipelines (`rect_17x17x15`);
    - `main_proxy.py` renamed to `main_nucleus_of_strain.py`, hexahedral meshes only;
    - added README.md.
- Output:
  - `store_well_time_data()` and `plot_well_time_data()` report well energy rates in two ways: `energy_rate` (default) is the phase flow times its enthalpy, and the optional `energy_rate_relative_to_ref_state` is the flow times its enthalpy rise above a reference state. Set the `ref_pressure` [bar] and `ref_temperature` [K] arguments of `store_well_time_data()` to change the defaults of 1 atm and 15 deg C. ([!360](https://gitlab.com/open-darts/open-darts/-/merge_requests/360))
  - Fixed the reference-state subtraction of the advective heat rate. ([`46d32684`](https://gitlab.com/open-darts/open-darts/-/commit/46d32684))
- Models ([!369](https://gitlab.com/open-darts/open-darts/-/merge_requests/369)):
  - Liquid heat conductivity of water in the geothermal examples (`GeoRising`, `cpg_sloping_fault`, `fracture_network`, `CoaxWell`, `Adjoint_PXflash_geothermal`) is now 52.0 kJ/m/day/K instead of 172.8; their results change slightly.
  - `THM_vs_nucleus_of_strain`: the heterogeneous case now uses the rock heat capacity from `idata.rock.heat_capacity`.
- Build system and CI/CD:
  - Data races are checked in CI. ([!347](https://gitlab.com/open-darts/open-darts/-/merge_requests/347))
  - SciPy and pandas are no longer pinned (2.0.0 required `pandas==2.3.3`), so open-darts installs next to other versions of them; Python >= 3.11 now gets pandas 3 by default. The exact versions that reproduce the reference results (`scipy==1.17.1`, `pandas==2.3.3`) live in `.cicd/constraints.txt`, which every CI `pip install` applies through `PIP_CONSTRAINT`; apply it locally with `pip install -c .cicd/constraints.txt ...` to compare against the reference `.pkl` files.
  - Reference files of the open-source CPU lane have no `_odls` suffix (`perf_lin.pkl`, `well_time_data_lin.pkl`); the iterative and GPU lanes keep `_iter` / `_gpu`. Local `pkl_*` dirs used by `helper_scripts/replace_pkls.sh` are named after the lane suffix (`pkl_lin`, `pkl_lin_iter`, `pkl_gpu`, ...). ([!369](https://gitlab.com/open-darts/open-darts/-/merge_requests/369))
  - Performance reference files no longer store wall-clock timers. ([!369](https://gitlab.com/open-darts/open-darts/-/merge_requests/369))
- Breaking changes:
  - `PropertyContainer.check_properties()` now normalizes flash evaluators into state-keyed dictionaries for all subclasses, including custom `evaluate()` and `run_flash()` implementations. Before: custom methods used `self.flash_ev.evaluate(...)`. Now: select `self.flash_ev[flash_key]`, where `flash_key` is the requested state specification or `self.state_spec`. ([!351](https://gitlab.com/open-darts/open-darts/-/merge_requests/351))
  - `EoSDensity`, `EoSEnthalpy` and `EoSFugacity` share the base class `EoSProperty` (new `EoSEntropy`). Before: `EoSDensity(flash_ev=flash, phase_idx=i)` and the `ions` and `combined_ions_stoichiometry` arguments; now: use `physics.get_*_ev_from_flash(phase_idx=i)`, or pass `flash_results_getter` with `flash_ev` and `phase_idx` (the getter returns the current flash result); `ions` and `combined_ions_stoichiometry` are removed ([!351](https://gitlab.com/open-darts/open-darts/-/merge_requests/351)).
  - `EoSPhysics.get_flash_ev()` returns the dict of flash objects keyed by `PhysicsBase.StateSpecification` instead of a single object, and `PropertyContainer.run_flash()`, `evaluate()` and `compute_saturation()` select the flash with `state_spec` instead of `evaluate_PT`. Before: `run_flash(p, T, z, evaluate_PT=True)`; now: `run_flash(p, T, z, state_spec=PhysicsBase.StateSpecification.PT)` ([!351](https://gitlab.com/open-darts/open-darts/-/merge_requests/351)).
  - A linear solve that exhausts its iteration budget now cuts the timestep instead of applying the inexact update; models whose solves hit the budget take more cuts and their results can change. ([!373](https://gitlab.com/open-darts/open-darts/-/merge_requests/373))\
  {- Before: self.nonlinear_solver.spec.on_linear_nonconvergence = 'accept'  # default -}\
  {+ Now:    self.nonlinear_solver.spec.on_linear_nonconvergence = 'cut'     # default; 'accept' restores the old behaviour +}
  - Well profile visualization: import `ScenarioProfile`, `plot_well_property_profile_comparison`, and `plot_well_segment_property_vs_time` from `darts.pipes.viz.plot_scenarios`. Import `plot_well_1d_reservoir_line_graphs` from `darts.pipes.viz.plot_well_property_profiles`, alongside `plot_well_property_profiles` and `WellProfilePlotSpec`.
  - Well heatmaps: Before, import `plot_heat_map_contourf` or `plot_heat_map_pcolormesh` from their separate modules. Now, import `plot_heat_maps` from `darts.pipes.viz.plot_heat_maps` and select `method="contourf"` (default) or `method="pcolormesh"`. Replace `n_cmap_bins_p=20` and similar arguments with `bins={"p": 20}` (keys: `p`, `comp`, `t`, `s`, `rho`, `mu`, `v`).
  - Default model pressure bound: Before, the default `DartsModel` Newton solver left pressure unbounded. Now, it enables OBL update bounds with a pressure floor of `1e-6` bar; other state variables remain unbounded.
  - The `advective_heat_rates` argument of `store_well_time_data()` and `plot_well_time_data()` is replaced by two arguments, and every rate selection argument is now singular, matching the keys it produces:\
  {- Before: m.output.store_well_time_data(phase_molar_rates=True, advective_heat_rates=True) -}\
  {+ Now:    m.output.store_well_time_data(phase_molar_rate=True, energy_rate=True, energy_rate_relative_to_ref_state=False) +}
  - The `advective_heat_rate_<phase>` well time-series keys are renamed to `energy_rate_<phase>`, with `energy_rate_relative_to_ref_state_<phase>` for the reference-state variant. ([`45494939`](https://gitlab.com/open-darts/open-darts/-/commit/45494939))
  - Results of `mech_discretizer` models change in boundary cells. Mechanics engines no longer expose `N_VARS`; use `engine.get_n_vars()`. Results of models with multi-segment wells in `mech_discretizer` change. `UnstructReservoirMech.add_well(name, depth)` is now `add_well(well_name)`, and `add_perforation(well, res_cell_idx, well_index)` is now `add_perforation(well_name, res_cell_idx, ..., well_index=...)` (the well name instead of the `ms_well` object; `well_index` is required). [!323](https://gitlab.com/open-darts/open-darts/-/merge_requests/323)
  - Results of `mech_discretizer` models with Biot or thermal-expansion contrasts, and of models using the default `init_gravity()`, change. Layered models that start from non-zero pressure or temperature should be initialized with `set_equilibrium`. ([!355](https://gitlab.com/open-darts/open-darts/-/merge_requests/355))
  - Models with DFM wells derive from the new `darts.models.dfm_model.DFMWellModel` instead of `DartsModel`, which now raises `TypeError` for them; `wells`, `update_dfm_well_vels_and_ders()` and `accept_pipe_states()` moved to the new class. ([!305](https://gitlab.com/open-darts/open-darts/-/merge_requests/305))
  - `get_performance_data()` (`darts.tools.cicd_tools` and `ThmcModel`) no longer returns `simulation time`, `linearization time`, `linear solver time` and `interpolation incl. generation time`; read them from `m.timer`, e.g. `m.timer.node['simulation'].get_timer()`. ([!369](https://gitlab.com/open-darts/open-darts/-/merge_requests/369))
  - Open-source CPU reference files are renamed from `*_odls.pkl` to the unsuffixed names; tooling that looks for `*_odls.pkl` has to switch. ([!369](https://gitlab.com/open-darts/open-darts/-/merge_requests/369))
  - Models that change the injection composition of an injector during a run take a different Newton path at each switch, so their results can change slightly; `set_bhp_control()`/`set_rate_control()` of an injector raise `ValueError` for a composition with fewer than `nc - 1` fractions. ([!378](https://gitlab.com/open-darts/open-darts/-/merge_requests/378))

# 2.0.0 [10-09-2026]
- Solvers ([!280](https://gitlab.com/open-darts/open-darts/-/merge_requests/280)):
  - The open-source linear-solver stack is now in-tree: FGMRES+CPR (CPU default), AMGX-CPR (GPU default), MGR, SuperLU, all configured through `self.linear_solver.spec`. New GPU direct solvers: NVIDIA cuDSS (`CuDSSSolverSpec`, `WITH_CUDSS=ON` by default, skipped with a warning if the library is not found) and cuSOLVER QR (`GPUCuSolverSpec`).
  - Adaptive linear-solver switching: `AdaptiveSolverSpec(candidates=[...], policy=...)` evaluates a policy after every timestep and rebuilds another candidate mid-run. The default `fallback_on_failure` policy turns `[MGRSolverSpec(), SuperLUSolverSpec()]` into "iterate with MGR, fall back to SuperLU when a timestep fails". Only engine-resident CPU specs are accepted (GPU and Python-resident PETSc/Pardiso specs raise `TypeError` at construction); retune the current solver in place with `linear_solver.update_solver(...)`.
  - GPU builds now run OpenMP on the host as well, so a GPU wheel is also fast on CPU-only runs and for CPU-only models (mechanics). Results are reproducible only at a fixed thread count.
  - FS-CPR works for multiphase poromechanics: `SPE10_mech` `dead_oil` and `dead_oil_thermal` now run on the open-source lane (`FSCPRSolverSpec.p_stage_type`). Together with two stride fixes, linear iterations drop by 26-66% on `bai`, `SPE10_mech/single_phase_thermal` and `dead_oil_thermal`.
  - Fixed MPFA discretizer distances and SVD pivots being truncated to integers. Coarse grids were unaffected; at ~32k cells FS-CPR goes from exhausting a 5000-iteration budget to ~14 iterations per Newton, and MPFA results at fine resolution change.
  - A diverging FS-CPR stage now cuts the timestep instead of silently stalling (looked like a hang); threshold `FSCPRSolverSpec.stage_growth_cap`.
  - Linear non-convergence is now an explicit policy, `NonlinearSolverSpec.on_linear_nonconvergence`: `'accept'` (default, apply the inexact step) or `'cut'`. Under the default, MGR non-convergence is now accepted instead of cutting; residual growth in FGMRES/BiCGStab is a hard failure instead of a silent accept. Non-converged solves are marked ` NC` in the log.
  - Fixed SuperLU resource leaks and silent acceptance of singular factorizations; HYPRE failures in CPR now cut the timestep instead of `std::exit`; `GMRESSolverSpec(prec=MGRSolverSpec())` (unsound composition) now raises `ValueError`.
  - New CMake option `ENABLE_BOS_SOLVERS` (default OFF) replaces the implicit `BOS_SOLVERS_DIR` switch for linking the proprietary BOS solvers; mechanics models default to `cpu_gmres_fs_cpr` in BOS builds.
- Nonlinear solver ([!327](https://gitlab.com/open-darts/open-darts/-/merge_requests/327)):
  - Nonlinear settings moved to `DartsModel.nonlinear_solver`, a `NewtonSolver` built from a serializable `NewtonSpec` (`ChopSpec`, `OBLBoundsSpec`); set it in `set_solver()` or the constructor. `MechanicsNewtonSolver` drives the geomechanics Newton loop. Results were bit-identical on `2ph_do`, `2ph_comp`, `3ph_bo` and `2ph_geothermal`.
  - New: `NewtonSolver(..., obl_bounds=OBLBoundsSpec(...))` clamps each Newton update so the state stays inside per-variable bounds (off by default); `NonlinearSolverSpec.fallbacks` retries a failed timestep with another spec and/or custom pre/post routines before cutting it.
- Physics:
  - DARTS-flash integration ([!324](https://gitlab.com/open-darts/open-darts/-/merge_requests/324)):
    - New `EoSPhysics` (`darts.physics.eos_physics`) and `IAPWSPhysics` (single-component H2O) attach a pre-defined `dartsflash.Mixture` with `set_mixture()`; the mixture and EoS setup stays on the darts-flash side.
    - `EoSDensity`, `EoSEnthalpy` and the new `EoSFugacity` can evaluate from the flash (`flash_ev`, `phase_idx`); `EoSPhysics.get_density_ev_from_flash()`, `get_enthalpy_ev_from_flash()` and `get_fugacity_ev_from_flash()` return ready evaluators.
    - `ConstantK` can use the darts-flash Rachford-Rice solver (`use_dartsflash`, off by default).
    - `PropertyContainer.check_properties()` validates the input evaluators in `init_physics()`.
    - API changes (`EoSDensity`, `energy_source_ev`) are listed under Breaking changes.
  - Bumped `open-darts-flash` to 0.14.0. It adds kinetic (solid) phases (`DARTSFlash.set_kinetic_phase()`, `kinetic=True` in `Mixture.set_ice_eos()`/`set_salt_eos()`/`set_h_eos()`) and the `component_specific_reference_phase` `FlashParams` option; see the [darts-flash changelog](https://gitlab.com/open-darts/darts-flash/-/blob/main/CHANGELOG.md). ([`29789244`](https://gitlab.com/open-darts/open-darts/-/commit/29789244))
  - Hysteresis for OBL-based compositional simulations through per-cell history variables, including Killough scanning curves. Off by default; enabled only when history variables are declared in the physics setup ([!310](https://gitlab.com/open-darts/open-darts/-/merge_requests/310), [!335](https://gitlab.com/open-darts/open-darts/-/merge_requests/335)).
  - Fixed `BlackOilProperties` ignoring its `temperature` argument (thermal `BlackOil` ran isothermal) and `DeadOilProperties.run_flash` leaving the temperature unset. ([!333](https://gitlab.com/open-darts/open-darts/-/merge_requests/333), [`985e030b`](https://gitlab.com/open-darts/open-darts/-/commit/985e030b), [`16aae347`](https://gitlab.com/open-darts/open-darts/-/commit/16aae347))
  - Example models now use the canonical `DeadOilProperties`/`BlackOilProperties` instead of local copies. ([!333](https://gitlab.com/open-darts/open-darts/-/merge_requests/333), [`c9769829`](https://gitlab.com/open-darts/open-darts/-/commit/c9769829))
- OBL and interpolation ([!313](https://gitlab.com/open-darts/open-darts/-/merge_requests/313)):
  - The adaptive OBL grid is unbounded: it is defined by a per-axis origin and step and grows on demand where the solver goes; out-of-window queries return exact linear extrapolation. Newton no longer clips to an OBL window, only to the physical simplex `[0, 1] ± sim_eps`. Requires recompiling.
  - New on-disk OBL cache format (`DRTSFC03`, memory-mapped): cold caches load instantly and no longer need a multi-hundred-GB RAM image. The `obl_point_data_<md5>.pkl` name is kept; old caches still load and are rewritten on the next flush. `OBL_CACHE_BUILD_MMAP=1` forces the memory-bounded builder.
  - `self.physics.hypercube_cap` bounds the in-memory hypercube cache to cap peak RAM on large adaptive runs (`0`/unset: unbounded).
  - More robust boundary extrapolation (singular support sets now warn); `OperatorsBase.dz` may be a scalar or a per-axis vector.
- Parallel evaluation: parallel operator evaluation now covers all physics evaluators through one `SharedEvaluatorPool` (worker count stays `n_workers`). Output property interpolators are separate from the simulation operators, so requesting extra output properties no longer overwrites the simulation's ([!313](https://gitlab.com/open-darts/open-darts/-/merge_requests/313)).
- Chemistry ([!313](https://gitlab.com/open-darts/open-darts/-/merge_requests/313)):
  - The Reaktoro flash reuses its solver state and warm-starts each OBL point, which speeds up Reaktoro-driven flash at identical results.
  - Reaktoro kinetic saturation ratios now resolve to the stable carbonate phases (`Calcite`/`Dolomite`/`Magnesite`) instead of the first formula match (`Aragonite`/ordered dolomite). This changes SR values, and therefore rates and results, for reactive carbonate models; override with `mineral_sr_species={formula: species_name}`.
  - `models/chemistry/carbonated_water` is a working reactive-transport example again.
- Output and package:
  - `vtk` output moved to `meshio` (structured and CPG reservoirs) and `darts/tools/vtk_io.py` (`.vtp` along well trajectories); the `vtk` dependency is removed ([!314](https://gitlab.com/open-darts/open-darts/-/merge_requests/314)). New extras: `open-darts[viz]` (`vtk`, `pyvista`) and `open-darts[all]` (`viz` + `linear_solvers`).
  - `DartsModel.verbose` is an integer level 0-3 (silent / default / + timers / + per-worker evaluator output); booleans still work. Level >= 2 prints the timer breakdown after every `run()`. ([!313](https://gitlab.com/open-darts/open-darts/-/merge_requests/313))
  - Fixed two GPU teardown crashes with a partially initialized model. ([!313](https://gitlab.com/open-darts/open-darts/-/merge_requests/313))
- Build system and CI/CD:
  - Python 3.11 is the default for CI including linting (ruff) and ReadTheDocs; 3.10-3.13 remain supported. ([!322](https://gitlab.com/open-darts/open-darts/-/merge_requests/322))
  - `OPENDARTS_MAX_DIMS` (default 8) sets the maximum number of components in one place (isothermal `N`, thermal `N - 1`); `MAX_NC` is no longer defaulted and building an engine without `-DMAX_NC` is an error. Operator indices are now 16-bit, which raises the supported operator count (e.g. 30 components, 3 phases, thermal); geomechanics engines are capped at `NC <= 3`. ([!313](https://gitlab.com/open-darts/open-darts/-/merge_requests/313))
  - `OPENDARTS_INTERPOLATOR_PROFILE` (`MINIMAL` | `FULL`, default `FULL`) reduces compiler memory; CI and wheels build `MINIMAL` (see Breaking changes). ([!313](https://gitlab.com/open-darts/open-darts/-/merge_requests/313))
  - The open-source lane is the unsuffixed default CI job (`build-linux`, `test-linux`, `build-windows`, `test-windows`); proprietary jobs are the explicit `-BOS` jobs gated by `RUN_BOS_JOBS`. GPU builds always build AMGX. ([!280](https://gitlab.com/open-darts/open-darts/-/merge_requests/280))

- Breaking changes:
  - Linear solvers ([!280](https://gitlab.com/open-darts/open-darts/-/merge_requests/280)):
    - `solvers` is renamed `linear_solvers` (Python package, extension, CMake target, `open-darts[solvers]` extra), and `DartsModel.solver` is now `DartsModel.linear_solver`:\
    {- Before: from darts.solvers import GMRESSolverSpec -}\
    {+ Now:    from darts.linear_solvers import GMRESSolverSpec +}
    - `DartsModel.linear_solver` is a `LinearSolver` instance created once in `__init__`; assign the spec, not the solver (`self.linear_solver.spec = GMRESSolverSpec(...)` in `set_solver()`), and read tolerances via `.spec`. Backend and dispatch methods (`update_solver`, ...) moved from `DartsModel` to `model.linear_solver.<method>()`.
    - The default linear solver changed to open-source FGMRES+CPR on CPU and AMGX-CPR on GPU: iteration counts and timings differ, so re-baseline performance and reference data. Pin the old behaviour with an explicit spec (or `ENABLE_BOS_SOLVERS=ON` + `proprietary_linear_type`). `default_linear_solver()` and `default_linear_solver_spec()` are removed; defaults are declared in `DartsModel.set_solver()`. `LinearSolver` no longer resolves a platform default lazily (`resolve_spec()` is removed) and has no `LinearSolver(tolerance=...)` shortcut: pass a spec.
    - A spec's `tolerance` and `max_iterations` are now applied (the engine used to overwrite them with `sim_params` defaults 1e-5 / 50). Check that a tolerance you declared is one the preconditioner can reach.
    - `ts_control.linear_tol`/`linear_max_iter`/`linear_type`/`linear_print_level` and `set_solver_params()` are removed; assignments to `ts_control.linear_*` are silently inert.
    - `sim_params.linear_solver_t` was renumbered: refer to solvers by name, not by integer. `GPU_GMRES_CPR_NF` is removed; `CPU_GMRES_MGR` and `GPU_CUDSS` are new; `sim_params.global_actnum` is removed.
    - Python-resident solvers (PETSc/Pardiso) now report a non-finite solution as a failure, so the timestep is cut instead of applying a NaN update.
    - Build scripts: building with the proprietary BOS solvers now needs `-D ENABLE_BOS_SOLVERS=ON` (`BOS_SOLVERS_DIR` alone no longer links them), and `build_install_darts_gpu.sh` has no `--amgx` flag any more (AMGX is always built in GPU builds).
  - Timestepping ([!280](https://gitlab.com/open-darts/open-darts/-/merge_requests/280)): `DataTS` is now `TimestepControl` (`darts.timestep_control`), `self.data_ts` is `self.ts_control`, and `model.runtime`, `model.time`, `model.time_step_size` move to `model.ts_control.*` (`model.n_newton_iters` to `model.nonlinear_solver.n_newton_iters`). `ts_control.eta` is empty until `init()`. `TimestepControl` is validated at `init()`, and `DartsModel.print_config()` dumps the effective configuration. Note: `TimestepControl.dt_min` defaults to `1e-12`, while `set_sim_params(min_ts=)` defaulted to `1e-15`.
  - `set_sim_params()` sets the timestep only and moved to `TimestepControl`. The linear (`tol_linear`, `it_linear`) and nonlinear (`tol_newton`, `it_newton`, `newton_type`, `newton_params`, `coupled_well_res_norm_method`) keywords still work for one release with a `DeprecationWarning`; `model.linear_solver.set_sim_params(...)` is removed:\
  {- Before: self.set_sim_params(first_ts=1e-3, tol_newton=1e-4, it_newton=15, tol_linear=1e-6, it_linear=50) -}\
  {+ Now:    self.ts_control.dt_first = 1e-3                   # in set_solver(), before super().set_solver()
             self.nonlinear_solver.spec.tolerance = 1e-4
             self.nonlinear_solver.spec.max_iterations = 15
             self.linear_solver.spec.tolerance = 1e-6
             self.linear_solver.spec.max_iterations = 50 +}
  - Nonlinear solver ([!327](https://gitlab.com/open-darts/open-darts/-/merge_requests/327)): read and write nonlinear settings through `model.nonlinear_solver.spec`, and statistics through `model.nonlinear_solver.stats`/`.status`:\
  {- Before: data_ts.newton_tol / newton_max_iter / newton_tol_stationary / newton_tol_wel_mult -}\
  {+ Now:    nonlinear_solver.spec.tolerance / max_iterations / stationary_point_tolerance / well_tolerance_multiplier +}\
  {- Before: engine.stat.n_newton_total, engine.n_newton_last_dt, engine.n_linear_last_dt, engine.newton_residual_last_dt -}\
  {+ Now:    nonlinear_solver.stats.n_newton_total, nonlinear_solver.status.n_newton / n_linear / newton_residual +}\
    Models that override `run_timestep` or copy the Newton loop should use `NewtonSolver`, and geomechanics models `MechanicsNewtonSolver` hooks. The removed `sim_params` timestep and nonlinear fields (`first_ts`, `max_ts`, `tolerance_newton`, `newton_type`, `line_search`, `log_transform`, ...) now live on `ts_control` and the `NewtonSpec`. Out-of-tree C++ engines: `post_newtonloop(dt, t)` is now `post_newtonloop(dt, t, converged)` and the Newton loop lives in Python.
  - OBL grid API ([!313](https://gitlab.com/open-darts/open-darts/-/merge_requests/313)): physics classes take `axes_step` (required) and `axes_origin` (optional) instead of `n_points`, `min_p`/`max_p`, `min_z`/`max_z`, `min_t`/`max_t`, `min_e`/`max_e`, `axes_min`/`axes_max`, `n_axes_points` (passing any raises `TypeError`); `epsilon_z` became a keyword (default `1e-9`). It affects `Compositional`, `ElementBasedReactiveFlow`, `Poroelasticity` and `PhysicsBase.create_interpolator`. Per axis, `axes_origin = axes_min` (composition axes: `epsilon_z`) and `axes_step = (axes_max - axes_min) / (n_points - 1)` reproduce the previous grid, but a better origin for pressure and thermal axes is the model's initial state (the grid then grows around the operating point):\
  {- Before: Compositional(components, phases, timer, n_points=200, min_p=1, max_p=300, min_z=0., max_z=1., epsilon_z=eps, extrapolation_flag=True) -}\
  {+ Now:    Compositional(components, phases, timer, axes_step=[(300-1)/199, (1-3*eps)/199, (1-3*eps)/199], axes_origin=[1.0, eps, eps], epsilon_z=eps, extrapolation_flag=True) +}\
    `physics.axes_min` is now `physics.axes_origin`; `axes_max`, `n_axes_points`, `PT_axes_min`, `PT_axes_max` are gone. `idata.obl` fields are renamed to `p_step`/`p_origin`, `z_step`/`z_origin`, `t_step`/`t_origin`, `e_step`/`e_origin`. For extrapolation all composition steps must be equal.
  - Interpolators ([!313](https://gitlab.com/open-darts/open-darts/-/merge_requests/313)): shipped wheels and CI build the `MINIMAL` profile, which has no linear adaptive interpolator; use `algorithm='multilinear'` or build with `-D OPENDARTS_INTERPOLATOR_PROFILE=FULL`. Static interpolation and the `itor_mode`/`mode` arguments are removed: delete the argument (adaptive was the only working value). Exposed Python interpolator class names lose the index-type letter and the `adaptive` token (`multilinear_adaptive_cpu_interpolator_l_d_2_10` becomes `multilinear_cpu_interpolator_d_2_10`); only code that instantiates them by name is affected, and the Python layer and compiled module must match, so rebuild. Out-of-tree C++ engines overriding `get_n_ops()` must return `uint16_t`; the `darts.engines.uint128` binding is removed.
  - Output and live plots ([!313](https://gitlab.com/open-darts/open-darts/-/merge_requests/313)): `body_path.txt` and the output header use per-axis `origin step` instead of `n_points min max` (update any parser). `plot_live` no longer derives PH-diagram axes from the OBL grid: set `LivePlotConfig.p_bounds`, `h_bounds` and `n_points` before `enable_ph_diagram`.
  - Package ([!314](https://gitlab.com/open-darts/open-darts/-/merge_requests/314)): `vtk` is no longer installed with open-darts; scripts that import it need `pip install open-darts[viz]`.
  - `Geothermal` physics/engine removed ([!318](https://gitlab.com/open-darts/open-darts/-/merge_requests/318)): single-component water is now the compositional `PhysicsBase` (`IAPWSPhysics`) with `state_spec=PT` and a DARTSFlash IAPWS-95 PT-flash.
    - Unknowns change from `[P, enthalpy]` to `[P, temperature]`: update `engine.X` slicing and `idata.obl.e_step`/`e_origin` to `t_step`/`t_origin`.
    - The built-in IAPWS-IF97 evaluators (`darts.physics.properties.iapws`) are removed. IAPWS-97 to IAPWS-95 shifts BHT/BHP by <= 0.2%, so regenerate reference solutions.
    - Keep the temperature `axes_origin` >= 273.15 K (below it the PT-flash returns NaN), and use `MaoDuan2009(components)` for the liquid viscosity (a constant one rescales BHP-controlled well rates).
    - Migrated models: `GeoRising`, `CoaxWell`, `cpg_sloping_fault`, `fracture_network`. Example: `set_iapws_physics()` in `models/CoaxWell/model.py` is a drop-in replacement for `Geothermal(...)`; it wires the IAPWS flash and all property evaluators.
    - Migration:\
    {- Before: self.physics = Geothermal(idata, timer) -}\
    {+ Now:    self.physics = IAPWSPhysics(phases, timer, state_spec=PhysicsBase.StateSpecification.PT, axes_step=[p_step, t_step], axes_origin=[p_origin, t_origin]) +}
  - Other API changes:
    - `EoSDensity` no longer takes `Mw`; the direct-EoS path is `EoSDensity(eos=..., root_flag=...)` ([!324](https://gitlab.com/open-darts/open-darts/-/merge_requests/324)).
    - `PropertyContainer.energy_source_ev` is now a dict of evaluators instead of a single optional evaluator ([!324](https://gitlab.com/open-darts/open-darts/-/merge_requests/324)).
    - `PropertyBase` is folded into `PropertyContainer`, and `operators_base.py` into `operator_evaluator.py`: import `OperatorsBase`, `WellCtrlOperators`, `ThermalVarOperator`, `PropertyOperators` from `darts.physics.base.operator_evaluator`. Unused `engine_nc*` engines (except `engine_nc_nl`) are removed. ([!318](https://gitlab.com/open-darts/open-darts/-/merge_requests/318))
    - `CICDModel` is removed; its methods are functions in `darts.tools.cicd_tools` ([!333](https://gitlab.com/open-darts/open-darts/-/merge_requests/333), [`b2fbc24b`](https://gitlab.com/open-darts/open-darts/-/commit/b2fbc24b)):\
    {- Before: class Model(CICDModel); model.check_performance(...) -}\
    {+ Now:    class Model(DartsModel); check_performance(model, ...) +}
    - `darts.physics.blackoil`/`deadoil` are renamed `black_oil`/`dead_oil`, the fluid-property presets moved to `darts.input.black_oil`/`darts.input.dead_oil`, and `DeadOil2PFluidProps`/`DeadOil3PFluidProps` are replaced by `DeadOilFluidProps(n_phases=2|3)`; the unused `BlackOilBase`/`DeadOilBase` are removed ([!333](https://gitlab.com/open-darts/open-darts/-/merge_requests/333), [`16aae347`](https://gitlab.com/open-darts/open-darts/-/commit/16aae347), [`985e030b`](https://gitlab.com/open-darts/open-darts/-/commit/985e030b)):\
    {- Before: from darts.physics.deadoil import DeadOil, DeadOil2PFluidProps -}\
    {+ Now:    from darts.physics.dead_oil import DeadOil; from darts.input.dead_oil import DeadOilFluidProps  # DeadOilFluidProps(n_phases=2) +}
    - `PropertyContainer.compute_saturation_full(state)` is merged into `compute_saturation(state)`; `compute_saturation(self.ph)` is now `compute_saturation()`. ([!318](https://gitlab.com/open-darts/open-darts/-/merge_requests/318))
    - `PropertyContainer(rate_ann_mat=...)` is removed (it had no effect): delete the argument ([!333](https://gitlab.com/open-darts/open-darts/-/merge_requests/333), [`031524b6`](https://gitlab.com/open-darts/open-darts/-/commit/031524b6)).
    - History state is opt-in: check `PhysicsBase.has_history`; models that want it set `DartsModel.hysteresis = True` and pass `history_fields`; `models/2ph_hysteresis` keyword `hys=` is now `hysteresis=`; `PhysicsBase.populate_mesh_history_defaults()` is replaced by `physics.history.populate_boundary_defaults(mesh)`. `HistoryField` should now be imported from `darts.physics.base.history_extension` (the old import still works). ([!335](https://gitlab.com/open-darts/open-darts/-/merge_requests/335))

# 1.5.0 [27-05-2026]
- Fluid heat capacity is added into the input data for THM models ([!270](https://gitlab.com/open-darts/open-darts/-/merge_requests/270))
- Support using the OBL method to calculate DFM well phase velocities. Direct method is still the default method since it is safer in terms of stability ([!287](https://gitlab.com/open-darts/open-darts/-/merge_requests/287))
- Add `x_mass` (mass composition of each phase) as a new property to `PropertyContainer` of the super engine because it is needed for evaluation of phase velocities in DFM wells using the OBL method ([!287](https://gitlab.com/open-darts/open-darts/-/merge_requests/287))
- Make DFM velocity calculation independent of the order of the phases specified by the user, so now the order of the phases does not affect the performance of DFM wells, but the user needs to specify `"G"` and `"L"` as names of gas and liquid phases for two-phase flow and `"G"`, `"L_a"`, and `"L_b"` as names of gas and two liquid phases for three-phase flow ([!287](https://gitlab.com/open-darts/open-darts/-/merge_requests/287)).
- Correct derivative of averaged density of the liquid phase for three-phase flow of gas and two liquid phases ([!287](https://gitlab.com/open-darts/open-darts/-/merge_requests/287))
- Improve storage and visualization of properties of DFM wells ([!287](https://gitlab.com/open-darts/open-darts/-/merge_requests/287)):
  - Streamline storage and visualization of DFM well properties
  - Support storage and visualization of multiple DFM wells
  - Support storage of DFM well output in `.vtp` files to be visualized in ParaView
- Support live plotting ([!287](https://gitlab.com/open-darts/open-darts/-/merge_requests/287)):
  - Live (real-time) plots for solver properties (time step size and number of Newton iterations) and tracking the state of a block on the PH diagram
  - Live (real-time) plots for profiles of DFM well properties
  - Save live-plot snapshots and monitor a reservoir block
- Align depth of perforated well segments with reservoir blocks ([!287](https://gitlab.com/open-darts/open-darts/-/merge_requests/287))
- Fix BHT calculation for PH formulation in the method `store_bhp_bht` in `output.py` ([!287](https://gitlab.com/open-darts/open-darts/-/merge_requests/287))
- Store the arrays `time`, `n_newton_iters`, and `time_step_size` in the class `DartsModel` ([!287](https://gitlab.com/open-darts/open-darts/-/merge_requests/287))
- Implement `engine_base::apply_thermal_var_correction` to improve the issue related to sharp enthalpy updates from the Newton-Raphson solver for the pressure-enthalpy (PH) formulation ([!289](https://gitlab.com/open-darts/open-darts/-/merge_requests/289))
- Support well controls (rate and WHP) for DFM wells consistent with EPM wells. WHP is controlled for DFM wells and BHP is controlled for EPM wells ([!292](https://gitlab.com/open-darts/open-darts/-/merge_requests/292))
- Support total (mass, molar, volumetric, and advective heat) rate control for both EPM and DFM wells. If well rate is controlled and phase is not specified, total rate will be applied ([!292](https://gitlab.com/open-darts/open-darts/-/merge_requests/292))
- Fix the issue in the derivative of wellhead equation for rate control of EPM wells ([!292](https://gitlab.com/open-darts/open-darts/-/merge_requests/292))
- Fix bugs when using DFM wells for three-phase (gas + two liquid phases) fluid flow ([!292](https://gitlab.com/open-darts/open-darts/-/merge_requests/292))
- Enable pipe flow calculations in DARTS-well for systems containing immobile phases ([!292](https://gitlab.com/open-darts/open-darts/-/merge_requests/292))
- Enable line search in `darts_model.py` to work with models containing DFM wells ([!292](https://gitlab.com/open-darts/open-darts/-/merge_requests/292))
- Fix output perforation rates when `ms_epm` is `False` by considering the gravity component in `output.py` + store `mesh.grav_coef` in the h5 file + expose `mesh.grav_ceof` to Python ([!292](https://gitlab.com/open-darts/open-darts/-/merge_requests/292))
- Unstructured reservoir [!298](https://gitlab.com/open-darts/open-darts/-/merge_requests/298):
	- fixed the order in store_depth_all_cells (could affect the initialization by gradient)
	- vtk output is fixed for 3D meshes (order)
	- separate vtk files for matrix and fracture data
	- reservoir cache is fixed
- Improve CI model tests by comparing generated well time-series reference files (`well_time_data.pkl`) and by extending performance-reference checks to include well primary variables in addition to reservoir primary variables ([!312](https://gitlab.com/open-darts/open-darts/-/merge_requests/312)).
- Extracted interpolators into a standalone `darts.interpolators` Python module / shared library, decoupled from `darts.engines` at link time (header-only coupling via `interpolation_config.h`). Template instantiations split across multiple translation units to enable parallel compilation and cut per-TU memory (full build down to ~6 min on multi-core; valgrind job pre-builds at `-j NT/2` to avoid OOM). Interpolator tests moved to `tests/interpolators/`. Breaking change: interpolator types are no longer exposed under `darts.engines` — import from `darts.interpolators` ([!301](https://gitlab.com/open-darts/open-darts/-/merge_requests/301))
- Parallel operator update ([!297](https://gitlab.com/open-darts/open-darts/-/merge_requests/297)): adaptive interpolators rewritten as a three-phase OpenMP update (discover / materialize / interpolate) governed by `OMP_NUM_THREADS`; new `evaluate_batch` interface and `ParallelEvaluator` that evaluates missing supporting points across a multiprocessing pool. Enable per model with `init(parallel_evaluation=True, n_workers=...)`; the default `DartsModel.get_evaluator_factory` (`ModelEvaluatorFactory`) needs no per-model code and works under both `fork` and `spawn`. `Chem_benchmark_new` runs on the parallel path in CI. See `docs/for_developers/parallel_operators.md`.
- Physics / Wells:
  - Generalize the potential-energy contribution in the energy equation to multi-component systems
  - Add `Pipe` options to enable/disable the profile parameter and drift velocity in the DFM closure
  - Unify EPM and DFM well-control operators into a single `WellCtrlOperators` class
- Examples / Models:
  - Add DFM-well validation scenarios against OLGA: `1ph_1comp_thermal_dfm_well_vs_olga`, `2ph_2comp_isothermal_dfm_vertical_well_vs_olga`, `2ph_2comp_isothermal_dfm_inclined_well_vs_olga`
  - Add `2ph_dead_oil_coupled_well_reservoir` and a constant-rate gaseous-phase injection example
  - Add a live-plotting example to the coupled well–reservoir model
- Dependencies: bump minimum `open-darts-flash` to `>=0.12.1`
- Breaking changes:
  - Rock thermal conductivity was renamed in the input data for geomechanical models:
  \
  {- Before: idata.rock.conductivity -}\
  {+ Now:    idata.rock.thermal_conductivity +}
  \
  - Equilibrium initialization function name was changed from version 1.3.2:
  \
  {- Before: init.solve() -}\
  {+ Now:    init.solve_up_and_downwards() +}
  \
  - Geothermal `PropertyContainer` field `saturation` renamed to `sat` to match the super-engine container:
  \
  {- Before: property_container.saturation -}\
  {+ Now:    property_container.sat +}
  \
  - In well outputs, `saturation` renamed to `volume_fraction`; well-side fields now use the same `pressure` and `temperature` names as the reservoir side
  - DFM example scenarios were renamed:
  \
  {- Before: two_phase_isothermal_dfm_well_flow, single_phase_thermal_dfm_well_flow, coupled_dfm_well_reservoir -}\
  {+ Now:    2ph_2comp_isothermal_dfm_vertical_well_vs_dwell, 1ph_1comp_thermal_dfm_well_vs_dwell, 2ph_1comp_coupled_dfm_well_reservoir +}
  \

# 1.4.0 [17-02-2026]
- OBL and operators:
  - Extrapolation of operators at supporting points with negative last compositions for consistent interpolation in hypercubes at the edge of the compositional domain - current logic works only for equal compositional axes across all dimensions. ([!204](https://gitlab.com/open-darts/open-darts/-/merge_requests/204))
  - Consistent composition bounds using min_z/max_z (e.g., 0 to 1), epsilon (for min_axis_z/max_axis_z: eps_z, 1-(nc-1)*eps_z) and sim_eps (min_axis_z + sim_eps, max_axis_z - sim_eps) - current logic only fully verified with equal compositional axes across all dimensions. ([!204](https://gitlab.com/open-darts/open-darts/-/merge_requests/204))
  - Change operators by splitting density out of `GRAD_OP` and introducing new `DENS_OP`. ([!237](https://gitlab.com/open-darts/open-darts/-/merge_requests/237))
  - Change operators by splitting `FLUX_OP` operator into two operators and introducing `SAT_OP`. ([!234](https://gitlab.com/open-darts/open-darts/-/merge_requests/234))
  - More robust OBL cache saving using atomic writes. [!238](https://gitlab.com/open-darts/open-darts/-/merge_requests/238)
  - Always use `WellOperators` for wells (in the past, `ReservoirOperators` was used for wells for thermal scenarios) ([!284](https://gitlab.com/open-darts/open-darts/-/merge_requests/284)).

- Physics:
  - Added the Drift-Flux Model (DFM) as a new multi-segment well model. ([!230](https://gitlab.com/open-darts/open-darts/-/merge_requests/230))
  - Added potential energy to the energy conservation equation. This feature is off by default ([!246](https://gitlab.com/open-darts/open-darts/-/merge_requests/246), [!263](https://gitlab.com/open-darts/open-darts/-/merge_requests/263))
  - Chemistry: Built-in interfaces to third-party geochemical flashes (PHREEQC and Reaktoro), databases (`phreeqc.dat`, `pitzer.dat`, `supcrtbl.dat`) and reaction kinetics model (`KineticRate`) for carbonate minerals (`PalandriKharaka.json`). New Element-based physics for reactive flow and transport in `ElementBasedReactiveFlow` supporting built-in thirdparty solvers and databases. [!238](https://gitlab.com/open-darts/open-darts/-/merge_requests/238)

- Reservoirs:
  - Add StructRadialReservoir and UnstructRadialReservoir classes, derived from (Un/)StructuredReservoir classes. Implementation in darts/models/ccs and darts/models/dfm_well ([!169](https://gitlab.com/open-darts/open-darts/-/merge_requests/169))
  - Easy setting of rock properties by regions is [implemented](https://gitlab.com/open-darts/open-darts/-/merge_requests/251) for CPG reservoir (ROCKNUM)

- Output:
  - Cell centroids are now included under static variables in the output file `reservoir_solution.h5`. ([!282](https://gitlab.com/open-darts/open-darts/-/merge_requests/282))
  - Reduced runtime by saving well output after DartsModel.run(). ([!228](https://gitlab.com/open-darts/open-darts/-/merge_requests/228))
  - Reduced well output evaluation time by using vectorized interpolators. In the past two for loops were used over time steps + over connection ids (wellheads and perforations). Now, they are removed. In addition, all operators now are evaluated using interpolators.
  - Added Output.output_to_plt() method for StructReservoir classes using xarray interface. ([!169](https://gitlab.com/open-darts/open-darts/-/merge_requests/169))
  - `CFL_max` is added to the H5 well output. [!238](https://gitlab.com/open-darts/open-darts/-/merge_requests/238)
  - Strain rate and additional output to vtk for poroelastic model: [link](https://gitlab.com/open-darts/open-darts/-/merge_requests/274)
  - Custom arrays output support for [fracture data](https://gitlab.com/open-darts/open-darts/-/merge_requests/241)

- Solvers:
  - An option to use PARDISO linear solver is [added](https://gitlab.com/open-darts/open-darts/-/merge_requests/247)
  - An optional use of PETSc linear solver for Geothermal and Poromechanical physics is [added](https://gitlab.com/open-darts/open-darts/-/merge_requests/235)

- Models:
  - Added a simple example of a thermal model with foam (models/3ph_comp_w_foam)
  - fracture_network model: 3D meshes are added, perforation dpeth range is supported, supported meshes without fractures [link](https://gitlab.com/open-darts/open-darts/-/merge_requests/271); related [fix](https://gitlab.com/open-darts/open-darts/-/merge_requests/243)

- Tools:
  - added a [script](https://gitlab.com/open-darts/open-darts/-/merge_requests/271) to convert meshes from paraview format to gmsh format

- Build system and CI/CD:
  - Python 3.13 is [supported](https://gitlab.com/open-darts/open-darts/-/merge_requests/261) and Python 3.9 support is [no longer supported](https://gitlab.com/open-darts/open-darts/-/merge_requests/248)
  - Switched to ubuntu2018 docker image and conda environments in the [pipelines](https://gitlab.com/open-darts/open-darts/-/merge_requests/267)
  - Support -e --with-deps -j arguments in installation scripts. [!238](https://gitlab.com/open-darts/open-darts/-/merge_requests/238)
  - CI/CD jobs moved from `helper_scripts/ci_jobs` to `.cicd/jobs`, splitted for platforms, improved job rules
  - Added pre-commit/linting in the pipelines, switched to ruff-based formatting [link](https://gitlab.com/open-darts/open-darts/-/merge_requests/233) and added [gitingest](https://gitlab.com/open-darts/open-darts/-/merge_requests/239)
  - Added [Valgrind](https://gitlab.com/open-darts/open-darts/-/merge_requests/201) checks in the pipelines
  - Added an additional job for GPU Linux platform based on an apptainer [image](https://gitlab.com/open-darts/open-darts/-/merge_requests/232)

- Breaking changes:
  - Input arguments to facilitate consistent compositional axes and extrapolation:
  \
  {- Before: Compositional(..., min_z=zero/10, max_z=1-zero/10) -}\
  {+ Now:    Compositional(..., min_z=0, max_z=1, epsilon_z=zero/10, sim_eps_multiplier=10, extrapolation_flag=True) +}
  \
  {- Before: PropertyContainer(..., min_z=zero) -}\
  {+ Now:    PropertyContainer(..., eps_z=epsilon) +}
  \
  {- Before: OperatorsBase(...) -}\
  {+ Now:    OperatorsBase(..., extrapolation_flag=True, dz: float) +}
  - Rename an input argument of the method `add_well`:\
  {- Before: self.reservoir.add_well(..., wellbore_diameter) -}\
  {+ Now:    self.reservoir.add_well(..., well_diameter) +}
  - Rename input arguments of the method `add_perforation`:\
  {- Before: self.reservoir.add_perforation(..., cell_index, well_radius, multi_segment) -}\
  {+ Now:    self.reservoir.add_perforation(..., res_cell_idx, well_diameter, ms_epm) +}
  - Plotting methods for structured data `plot_xarray()` has become `output_to_plt()` and has options to plot from solution file, xarray dataset or engine.X:\
  {- Before: self.output.plot_xarray(xarray_data, output_properties, timestep, ...) -}\
  {+ Now:    self.output.output_to_plt(sol_filepath, xarray_data, output_properties, timestep, ) +}

# 1.3.2 [03-07-2025]
- Porosity-permeability relationship: permporo_mult_ev
  - Introduce permporo_mult_ev, turn PORO_OP into MULT_OP, use harmonic mean for facial averaging of multiplier
- EoSDensity and EoSEnthalpy API changes:
  - Update darts-flash enthalpy call in EoSEnthalpy class: eos.H_PT() to eos.H()
  - Add optional arguments to pass ions and lumped ions to EoSDensity and EoSEnthalpy constructors
- Contact mechanics generalization:
  - Fixed logic in displaced_fault model: call self.reservoir_depletion() anyway since it is needed to check hash for objects for example porosity remove 'self.unstr_discr', 'self.pm' from checking hash as they are not available at check hash stage fix hash comparison (it was not comparing hash of the current data)
  - added run_tests() to be able to run tests within a displaced_fault model, locally.
  - Code refactoring (continues [link](https://gitlab.com/open-darts/open-darts/-/merge_requests/188)):
     1. get_normal_to_bound_face, get_parametrized_fault_props, write_fault_props are moved to the base class
     2. code piece is put into a function 'init_fractures' of the base class
- New feauture: pass property array dictionaries directly to output_to_vtk()

# 1.3.1 [10-06-2025]
- Add IPhreeqc to thirdparty dependencies, added phreeqc_dissolution model with CO2 injection and dissolution-precipitation kinetics [link](https://gitlab.com/open-darts/open-darts/-/merge_requests/173)
- Apply_rhs_flux supported for GPU platform [link](https://gitlab.com/open-darts/open-darts/-/merge_requests/173)
- Added .pvd file generation for unstructured meshes for Time in ParaView [link](https://gitlab.com/open-darts/open-darts/-/merge_requests/216)
- Reconstruct Darcy velocity for water and steam phases in Geothermal engine [link](https://gitlab.com/open-darts/open-darts/-/merge_requests/209)
- Switched to Python 3.10 by default in CI/CD pipelines
- well_indexD set to 0 by default in cpg_model [link](https://gitlab.com/open-darts/open-darts/-/merge_requests/213)

# 1.3.0 [16-05-2025]
- Unify well controls:
  - A single C++ class well_control_iface class has been generalized to handle bhp and different rate controls (inj/prod) for all engines
  - An instance of well_control_iface is created for every ms_well object upon init_rate_parameters()
  - Well controls and constraints are accessed through setters, with the aid of the PhysicsBase.set_well_controls() method
  - The set of WellControlOperators calculates BHP, BHT and each phase's volumetric, mass and molar rates
  - An enum of class well_control_iface specifies the control/constraint type: -1) BHP, 0) MOLAR_RATE, 1) MASS_RATE, 2) VOLUMETRIC_RATE, 3) ADVECTIVE_HEAT_RATE; default is BHP
  - API of set_well_controls(): control_type: well_control_iface.WellControlType, is_inj: bool, target: float,
                                phase_name: str, inj_composition: list, inj_temp: float, is_control: bool
  - A WellInitOperator translates PT-based controls to the given state specification (PT, PH, ...)
- Unify set_initial_conditions():
  - 1) Uniform or array -> specify constant or array of values for each variable to self.physics.set_initial_conditions_from_array()
  - 2) Depth table -> specify depth table with depths and initial distributions of unknowns over depth to self.physics.set_initial_conditions_from_depth_table()
  - DartsModel.set_uniform_conditions(): forces user to overload this method in Model() and set initial conditions according to 1) or 2)
  - PhysicsBase.set_initial_conditions_from_array() to set initial conditions uniformly/with array
  - PhysicsBase.set_initial_conditions_from_depth_table() to interpolate/calculate properties based on depth table
  - On the C++ level, there is an array initial_state that lives in the conn_mesh class, which is to be filled with the initial state of all the primary variables in PhysicsBase.set_initial_conditions_from_*()
  - The method set_initial_conditions() initializes the mesh for **RESERVOIR BLOCKS ONLY**. Well cell initialization is done inside the engine
- PhysicsBase class constructor contains StateSpecification enum to define state variables
  - Unifies P (isothermal), PT (pressure-temperature) and PH (pressure-enthalpy)
  - Compositional constructor contains state_spec variable rather than thermal (bool)
  - Geothermal is PH by default (as before)
  - All engines have a WellInitOperator to translate PT-based well controls to the given state specification
- DartsModel.output() class now contains all output related functions of open-DARTS. Please refer to this [example](https://gitlab.com/open-darts/open-darts/-/blob/main/tutorials/output_and_restart.py?ref_type=heads) as a reference.
  - The output folder is defined in DartsModel.set_output(output_folder=output) instead of in DartsModel.init()
  - The default name for save file 'solution.h5' is changed to 'reservoir_solution.h5' and now only contains reservoir blocks instead of the entire solution vector.
  - DartsModel.output.output_properties()'s new default behavior is to return primary variables if the properties list is not defined. If defined, only the listed primary (states) and/or secondary (properties) variables are returned as a dictionary.
  - DartsModel.output.store_well_time_data() is added to store well time data. The reported well time data include BHP, BHT, phases molar rates, phases mass rates, phases volumetric rates, components molar rates, components mass rates, and phases heat
  rates over time. The rates are reported for each perforation as well. Total rates for each well are reported in two different ways: summation of perforations rates and rates calculated at wellhead. New naming scheme of the new well time data is explained in [documentation](https://gitlab.com/open-darts/open-darts/-/blob/development/docs/technical_reference/wells.md).
  - DartsModel.output.plot_well_time_data() is added for saving the figures of well time data.
  - C++ rate calculations will be replaced in the near future with python based rate calculations in the DartsModel.output(). Currently, both are available. However, it is recomended that you start transitioning to the new python rates.
- Save data to *.hdf5 with compression and/or single precision in order to manage file size.
- Evaluate properties from engine or saved data.
- New option: DartsModel.set_output(all_phase_props=True), creates an extensive list of phase properties in the DartsModel.physics.
- Build system:
	- The GPU configuration is supported in cmake. [Details](https://gitlab.com/open-darts/open-darts/-/merge_requests/179)
	- C++ standard was changed to C++20. [Details](https://gitlab.com/open-darts/open-darts/-/merge_requests/182)
	  - a custom dockerfile usage with gcc-13 compiler for open-DARTS compilation in gitlab pipelines (Linux only).
	  - libstc++ added to the wheels (for Linux).
	  - DARTS command line interface (CLI) added.
	- The required cmake version changed to 3.26.
- Jacobian, Newton and Timestepping:
	- The BCSR jacobain matrix class exposed to Python. [Changes](https://gitlab.com/open-darts/open-darts/-/merge_requests/155/diffs?commit_id=766b876deb925ffeba1d6971402c93b80256b5a7)
	- Row-wise jacobian scaling for Geothermal engine. Turned off by default [Changes](https://gitlab.com/open-darts/open-darts/-/merge_requests/155/diffs?file=611eddccefa3651138d3f99d5c57b29072c40eed#611eddccefa3651138d3f99d5c57b29072c40eed_414_492)
	- Line search for Newton iterations. Turned off by default, can be enabled with model.params.line_search = True. [Changes](https://gitlab.com/open-darts/open-darts/-/merge_requests/155/diffs?file=4111fc0a9161b7a085b99b1cd0ac668b08efcff7#4111fc0a9161b7a085b99b1cd0ac668b08efcff7_585_613)
    - An optional timestep control by the variable change from the previous newton iteration [added](https://gitlab.com/open-darts/open-darts/-/merge_requests/197) with a new DataTS Python class grouping the simulation parameters
- Fluxes storage in arrays. Turned off by default, can be enabled by a call `engine.enable_flux_output()`. [Changes](https://gitlab.com/open-darts/open-darts/-/merge_requests/155/diffs?commit_id=23fd4fdfb9cbcbce7f0f72e0874c83bccae0be73)
- Unstructured mesh
  - A mesh generation script [added](https://gitlab.com/open-darts/open-darts/-/merge_requests/184)
  - An option to pass .geo file [added](https://gitlab.com/open-darts/open-darts/-/merge_requests/188/diffs?commit_id=009d0f65538d905c31ea23184ed0a33c930bed97), and .msh file will be generated using gmsh command line
- Geomechanics:
	- Convergence tests for geomechanical models [added](https://gitlab.com/open-darts/open-darts/-/merge_requests/184)
	- Displaced fault reactivation model [added] (https://gitlab.com/open-darts/open-darts/-/merge_requests/188)
	- pvd file creation (with Time in addition to Timestep index)[added] (https://gitlab.com/open-darts/open-darts/-/merge_requests/188)
	- SPE10_mech model is enabled in pipelines.
- CPG Reservoir:
  - Fault transmissibility multiplier application fixed.
  - A test case with a fault transmissibility multiplacator [added](https://gitlab.com/open-darts/open-darts/-/blob/development/models/cpg_sloping_fault/main.py?ref_type=heads#L239).
  - The heat capacity and rock conduction storage to vtk file in the cpg model fixed.
  - Description [added](https://gitlab.com/open-darts/open-darts/-/blob/development/models/cpg_sloping_fault/README.md?ref_type=heads)
  - A case with inactive cells [added] (https://gitlab.com/open-darts/open-darts/-/merge_requests/206) to tests
  - Reading permeability when PERMX is defined and PERMY is not defined, [fixed](https://gitlab.com/open-darts/open-darts/-/merge_requests/206)
- CPG and Struct reservoirs:
  - Fixed a check for perforations in the inactive block.
  - Save the \*.pvd file in the associated output directory, together with \*.vtk/\*.vtu files [Changes](https://gitlab.com/open-darts/open-darts/-/merge_requests/200)
- Struct Reservoir:
	- No-flow boundary conditions in reconstruction of velocities on structured grid. [Changes](https://gitlab.com/open-darts/open-darts/-/merge_requests/155/diffs?commit_id=cbdd7d97937c1c44b4ed5c947f46357dc72fa2cf)
	- Enable the visualization of large volume from mesh.vts for StructReservoir [added](https://gitlab.com/open-darts/open-darts/-/merge_requests/198)
- Mesh processing for DFN model with the Python discretizer [optimized](https://gitlab.com/open-darts/open-darts/-/merge_requests/194).
- Breaking changes:\
	- For open-DARTS wheels installed from pip or gitlab pipelines running command was changed. This is neccessary to ensure the libstdc++ provided with open-DARTS is loaded first. This doesn't impact Windows runs. However, DARTS command line interface (CLI) can also be used on Windows. [Details](https://gitlab.com/open-darts/open-darts/-/merge_requests/182).\
	{- Before, python main.py -}\
	{+ Now, darts main.py +}
	- Physics (P, PT, PH):\
	{- Before: self.physics = Compositional(..., thermal=True/False) -}\
	{+ Now:    state_spec = Compositional.StateSpecification.P/PT/PH +}\
	{+ Compositional(..., state_spec=state_spec) +}
	- Initialization:\
	{- Before: self.initial_values = {self.physics.vars[0]: 50, self.physics.vars[1]: 0.1} -}\
	{+ Now:    def set_initial_conditions(self): +}\
	{+ input_distribution = {self.physics.vars[0]: 50, self.physics.vars[1]: 0.1 +}\
    {+ self.physics.set_initial_conditions_from_array(mesh=self.reservoir.mesh, input_distribution=input_distribution) +}
	- Well controls:\
	{- Before: well.control = self.physics.new_bhp_prod(50) -}\
	{+ Now:    BHP: self.physics.set_well_controls(wctrl=well.control, control_type=well_control_iface.BHP, is_inj=False, target=50) +}\
	{- Before: well.control = self.physics.new_rate_inj(100, inj_stream, phase_index) -} \
	{+ Now:    MOLAR_RATE, MASS_RATE, VOLUMETRIC_RATE: self.physics.set_well_controls(wctrl=well.control, control_type=well_control_iface.MOLAR_RATE, is_inj=False, target=100, phase_name="phase_name", inj_composition=inj_comp, inj_temp=inj_temp) +}
	The `inj_stream` is split into `inj_comp` and `inj_temp` for thermal models. The integer parameter `phase_index` was replaced with the string `phase_name` which is the same as specified in physics.
	To keep the consistency with the previous model, for Geothermal physics `VOLUMETRIC_RATE` should be used, and for Compositional MOLAR_RATE should be used.
	Each of the different control types can also be uniformly applied to both Geothermal and Compositional models.

	- Output (hdf5 and well rates):\
	{- Before: m.init(output_folder=...) -}\
			   {- m.run(100)-}\
			   {- time_data_df = pd.DataFrame.from_dict(n.physics.engine.time_data)) -}\
	{+ Now:    m.init() +}\
			   {+ m.set_output(output_folder=...) +}\
			   {+ m.run(100)+}\
			   {+ time_data_dict = m.output.store_well_time_data()+}\
               {+ time_data_df = pd.DataFrame.from_dict(time_data_dict)+}\
			   {+ m.output.plot_well_time_data(phase_volumetric_rates=True)+}\

		{- Before: m.save_data_to_h5('solution') -}\
		{+ Now: m.output.save_data_to_h5('reservoir') +}
	- Timesteps: any model should have a `set_sim_params(...)` call after physics initialization and before `model.init()`, where a DataTS instance is created.

# 1.2.2 [27-01-2025]
- Remove rock thermal operators; linear rock compressibility is ignored in rock thermal terms
- Temperature and pressure operators are added
- Add enthalpy operators to elastic super engine
- Fix in operator indexing in mechanical models
- GPU-version tests added in CI/CD
- Keep only rates, super, pze_gra and pz_cap_gra interpolators
- Breaking changes (only if InputData was used in a model):
	- The well class is modified and renamed to WellData which now contains a dictionary of Well objects
	- WellControlsConst is replaced by more generic 'WellControl's list from InputData

# 1.2.1 [25-11-2024]
- Remove "IAPWS" suffix from Geothermal PropertyContainer and predefined GeothermalIAPWS physics for backward compatibility.
- Few small changes:
	- CI/CD job updates
 	- empty list of output properties if none have been specified
	- remove SolidFlash class
	- fix to FluidFlower mesh generation
	- Mesh tags and boundary conditions are added to the input_data

# 1.2.0 [15-11-2024]
- Python 3.7-3.8 support dropped.
- Changes to physics/engines:
	- Correct approximation of diffusion fluxes (including energy)
	- Simple mechanical dispersion term
	- Predefined physics Geothermal, GeothermalPH, DeadOil and BlackOil
	- Phase velocities in structured reservoir
- Changes to OBL interpolation:
	- Barycentric linear interpolation with Delaunay triangulation
	- Support of higher-dimensional linear interpolation (requires re-compilation)
	- Tests
- Changes to linear solvers:
	- Hypre added as a submodule
	- FS_CPR preconditioner by default for mechanical tests (in configuration with iter. solvers)
	- Tests
- Changes to CPG model:
	- well perforations definition by X,Y,Z coordinates in addition to I,J,K indices
	- setting rock thermal properties based on the porosity
	- output wells and center points to separate vtk files
	- added extracted energy plot
	- added 2 options for physics: geothermal and dead oil

# 1.1.4 [07-09-2024]
- Generalize super engine physics for solid formulation[(See details)](https://gitlab.com/open-darts/open-darts/-/merge_requests/112)
- Python 3.12 support
- Recover the well control and constraints in case of switching between BHP and rate control
- Fix local build script for Windows: don't turn off OpenMP if '-b' is specified

# 1.1.3 [13-07-2024]
- Support for *.h5
	- Save well states of well blocks to 'output/well_data.h5': [save well data](https://gitlab.com/open-darts/open-darts/-/blob/v1.1.3/darts/models/darts_model.py#L450)
	- Save states of all reservoir blocks to 'output/solution.h5': [save solution data](https://gitlab.com/open-darts/open-darts/-/blob/v1.1.3/darts/models/darts_model.py#L463)
- Breaking changes:\
	{- Before, input states in the `DartsModel output_properties()` function were read from engine.X}\
	{+ Now, input states in the `DartsModel output_properties()` are read from a user specified time-step in 'solution.h5'}\
	{- Before, the properties_list in the `DartsModel output_properties()` function contained variable names and property names'}\
	{+ Now, the 'properties_list' contains only the property names}\
    {- Before `DartsModel output_to_vtk()` function returned a single *.vtk file}\
    {+ Now, by default `DartsModel output_to_vtk()` returns a *.vtk file for every timestep contained in 'solution.h5'}
- Two examples of models that use the new output_functions: [example](https://gitlab.com/open-darts/darts-models/-/tree/development/publications/24_geothermal_chapter/basic_1d.py) 1, [example](https://gitlab.com/open-darts/darts-models/-/tree/development/publications/24_geothermal_chapter/basic_3d.py) 2
- Molar and phase volumetric well rate calculators.
- Support of restarts.
- Molar and phase volumetric well rate calculators.
- Support of restarts.


# 1.1.2 [12-06-2024]
- Thermo-hydro-mechanical-compositional (THMC) modeling:
 	- Coupled Multi-Point Stress and Multi-Point Flux Approximations
 	- Fully implicit thermo-poroelasticity resolved with collocated FVM and coupled with compositional multiphase transport
	- Tests to compare to Mandel, Terzaghi, two-layer Terzaghi and Bai analytics [(link))](https://gitlab.com/open-darts/open-darts/-/tree/development/models/1ph_1comp_poroelastic_analytics)
	- [Convergence test](https://gitlab.com/open-darts/open-darts/-/tree/development/models/1ph_1comp_poroelastic_convergence)
	- Interface to block-partitioned preconditioner
- Improved performance of discretization (C++)
- [InputData class](https://gitlab.com/open-darts/open-darts/-/blob/development/darts/input/input_data.py) added and used in THM tests
- C++ standard is changed from 14 to 20
- Discretizer binary type changed from shared to static library
- Enable linking to external library (iterative solvers) compiled in debug mode if compiling openDARTS in debug mode.
- Improve documentation on multi-thread version.
- Add `opmcpg` as a main dependency.

# 1.1.1 [15-03-2024]

# 1.1.0 [16-02-2024]
- Migrated to cmake build system [(See details)](https://gitlab.com/open-darts/open-darts/-/merge_requests/58). We kept the old Visual Studio projects, but they will be removed later.
- Well rates in SuperEngine ("Compositional") are defined in reservoir conditions now, the units are kmol/day
- VTK output unified for all the reservoir classes [(See details)](https://gitlab.com/open-darts/open-darts/-/merge_requests/79)
- Discrete Fracture mesh generation tool and model added [(See details)](https://gitlab.com/open-darts/open-darts/-/merge_requests/79)
- Windows build script supports optional arguments  [(See details)](https://gitlab.com/open-darts/open-darts/-/merge_requests/82)
- Removed python exposures [(See details)](https://gitlab.com/open-darts/open-darts/-/merge_requests/74)
- Breaking changes:
    - The function `darts_model run_python()` is renamed to `run()`.
	- Changes in unstructured mesh processing. It is required to specify tags in mesh file for all control elements now  (matrix, fractures and optionally boundary faces).
	- Changes in vtk output:\
	    {- Before: input properties were saved to the first timestep vtk file -}\
        {+ Now: input properties saved to the separate "mesh.vtk" file +}\
		{- Struct/CPG: DartsModel.export_vtk(file_name, local_cell_data, global_cell_data, vars_data_dtype, export_grid_data) -}\
		{- Unstruct: UnstructReservoir.output_to_vtk(output_directory, output_filename, property_data, ith_step) -}\
        {+ DartsModel.output_to_vtk(ith_step, output_directory, output_properties) +}
	- No need to call `super().set_physics(physics)`, `super().set_reservoir()` and `super().set_physics()` in user's model: \
	    {- reservoir = UnstructReservoir(...) -}\
		{- super().set_reservoir(reservoir)-}\
        {+ self.reservoir = UnstructReservoir(...) +}
	- Discretization moved from the reservoir constructor to `init_reservoir()` method, which is called in `DartsModel.init()`.
	Thus, reservoir.mesh is not available right after the self.reservoir initialization. If it is needed, one can call `self.reservoir.init_reservoir()`. For example:
	```python
	self.reservoir = StrucReservoir(...)
	self.reservoir.init_reservoir()
	volume = np.array(reservoir.mesh.volume, copy=False)
	# set boundary volume
	m.init()
	```
	- Adding additional properties to the report changed. Examples:\
	{- from darts.physics.super.operator_evaluator import PropertyOperators -}\
	{- props = [('Brine saturation', 'sat', 1), ('Gas saturation', 'sat', 0)] -} \
	{- physics.add_property_operators(PropertyOperators(props, property_container)) -}\
	{+ property_container.output_props = {'Brine saturation': lambda: property_container.sat[1], 'Gas saturation': lambda: property_container.sat[0]} +}
	- `property_container` and `property_container` are now dictionaries with a key=region index. Examples:
	{- sat = self.physics.property_operators.property_container.compute_saturation_full(state) -}\
	{- properties = self.physics.vars + self.physics.property_operators.props_name -}\
	{+ sat = self.physics.property_containers[0].compute_saturation_full(state)  # 0 - is a region index +}\
	{+ properties = self.physics.vars + self.physics.property_operators[0].props_name +}
	- The engine object moved to physics (as before, in version 1.0.4):\
	{- m.engine -}\
    {+ m.physics.engine +}

	- Wells object moved to Reservoir :\
	{- m.wells -}\
    {+ m.reservoir.wells +}

# 1.0.5 [20-11-2023]
- Adjoints with MPFA (C++ discretizer for the unstructured grid)
- MPFA for the heat conduction (C++ discretizer for the unstructured grid)
- Fast and accurate version of CPG discretizer
	- Transmissibility computation at fault cells (NNC)
	- Set boundary volume takes into account cells inactivity
	- Fault transmissibility multiplier
	- Initialization with arrays dictionary
	- Added over- and underburden layers generation
	- Faster grid initialization and vtk export
	- Added export to grdecl files
- Interface for the direct control of RHS from Python
- Initial project documentation (readthedocs)
- Maximum number of equations increased to 8
- Fully functioning darts-flash
- Simple well index computation for the unstructured reservoir (Python discretizer)
- Generic structure for different engines and reservoirs
	physics_base and reservoir_base classes added
- vtk and shapely added to the requirements
- fixes for GPU version, CUDA12 and updated AMGX compatibility
- Folders reorganized
- Breaking changes:
    - Reservoir classes moved:
        - Before: from darts.models.reservoirs.struct_reservoir import StructReservoir
        - Now:    from darts.reservoirs.struct_reservoir import StructReservoir
    - Changes in base darts model:
        - Before: self.mesh
        - Now:    self.reservoir.mesh
	- Changes in add_perforation() function of reservoir classes:
		- Before: three arguments: i, j, k
        - Now:    tuple of IJK indices: (i,j,k) as one argument
		- Before: default values: well_index=-1, well_indexD=-1
        - Now:    default values: well_index=None, well_indexD=None
	- set_initial_conditions in DartsModel class using self.initial_values dictionary
		- self.initial_values = {'pressure': 200, 'w': 0.001}
	- Physics initialization:
		- Before: self.physics = Geothermal(...); self.physics.init_physics()
		- Now:    physics = Geothermal(...); super().set_physics(physics)
	- Reservoir initialization:
		- Before: self.reservoir = StructReservoir(...)
		- Now:    reservoir = StructReservoir(...); super().set_reservoir(reservoir)
	- Added method set_wells to the DartsModel class (function with the same name in user's model should be renamed)
		- Before: set_boundary_conditions() # well controls were here
		- Now:	rename it to set_wells() and added return super().set_wells() in the end of this method
	- The 'platform' parameter moved from the engine constructor to set_physics:
		- Before: Geothermal(..., platform='gpu')
		- Now:	Geothermal(...); super().set_physics(physics, platform='gpu')

# 1.0.4 [11-09-2023]
Small fixes.

# 1.0.3 [11-09-2023]
- Folders reorganized.
- Breaking changes: physics creation changed:\
	{- Before: -}
	```python
	self.physics = Geothermal(...)
	```
	{+ Now: +}
	```python
	from darts.physics.geothermal.property_container import PropertyContainer
	property_container = PropertyContainer()
	self.physics = Geothermal(...)
	self.physics.add_property_region(property_container)
	self.physics.init_physics()
	```

# 1.0.2 [30-06-2023]
- Wheels creation for Python 3.11 added.

# 1.0.0 [16-06-2023]
- Folders reorganized.
- Breaking changes: import paths changed:\
    {- Before: -}
	```python
	from darts.models.physics.geothermal import Geothermal
	from darts.models.physics.iapws.iapws_property_vec import _Backward1_T_Ph_vec
	```
    {+ Now: +}
	```python
	from darts.physics.geothermal.physics import Geothermal\
	from darts.physics.properties.iapws.iapws_property_vec import _Backward1_T_Ph_vec
	```
- Stop wheels creation for Python 3.6

# 0.1.4 [13-04-2023]
- Added heat losses from wellbore. It works by default for all thermal models.
- Added capability for connection arbitrary well segments for modeling closed-loop wells. 
- Adedd CoaxWell model which models closed loop well with surrounded reservoir. 
- Added poromechanics tests.

# 0.1.3 [06-03-2023]
Initial release.
