# Pipe-flow refactor: architecture and implementation record

Temporary verification runners, diagnostic scripts and generated build outputs
referenced in this implementation history are not distributed with the source.
The permanent regression checks are the `tests/test_pipe_*.py` tests and their
committed-source fixtures; run them with `python -m pytest -q tests/test_pipe_*.py`.

## Scope and status

Mixed EPM/DFM pipe-network connectivity, variable-area transition models and
EPM-well equipment support are outside the active scope. These
are exclusions, not pending implementation tasks. Existing EPM functionality is
retained. GPU support and changes requiring DARTS-flash source modifications
are deferred. No cross-extension bridge or EPM equipment implementation is included.
The equal-area restriction on direct DFM series links
remains; different branch diameters are supported by the explicit plenum model.

This is an incremental implementation record, not a claim that the complete
network/equipment/GPU refactor is finished. The first increment replaces three
Python/Numba numerical kernels with compiled C++ implementations and introduces
standalone equipment characteristics and work relations. The continuation moves
mixture momentum, five drift-closure families, friction, surface tension,
lagged transport, source momentum and formation heat assembly into C++. Existing DFM
configuration and the split assembly lifecycle remain in place. EPM equations
and assembly are unchanged.

Thermal DFM liquid-pump connections are now implemented, using the explicitly
incompressible approximation below. Thermal DFM gas compressors couple corrected
mass-flow/speed pressure and temperature maps with polytropic fluid work. Equal-area DFM series
links and finite-volume mixing plenums are implemented. Junction-model
limitations are described below; DFM GPU execution remains deferred.

The supplied `Adding Pumps Compressors to DFM.pdf` was read (12 pages). It
supersedes the inaccessible shared conversation as the equipment design input.
It specifies liquid-water/liquid-CO2 pumps, geothermal production pumps, and
CO2/other gas compressors; it recommends prescribed speed, an interface pressure
jump, and fluid work consistent with the EOS.

## Architecture before the refactor

This section describes the baseline. Current implementations and verification
are recorded in the continuation sections below.

| Area | Implementation | Consequence |
| --- | --- | --- |
| DFM orchestration | `darts/models/dfm_pipe_model.py` | `prepare_assembly`, Python velocity update, then `finish_assembly`; CPU-only guard |
| DFM momentum and closures | `darts/pipes/pipe.py` | Transient mixture momentum, lagged accepted-state friction/transport/slip closures, local OBL or numerical derivatives |
| Thermodynamics | `darts/physics/eos_physics.py`, property containers and operator interpolation | P/PT/PH/PS support exists; a compiled machine-specific inlet entropy/outlet PS enthalpy path still needs integration |
| Component and energy equations | `engines/src/engine_super_cpu.tpp` | DFM uses area times upstream saturation times phase velocity; reservoir/EPM uses transmissibility times upstream phase mobility times pressure potential |
| EPM configuration and controls | reservoir classes, `ms_well.*`, `well_controls.*` | Ghost control block, reservoir perforations, pressure/rate controls and constraints; this path does not implement DFM transient pipe momentum |
| Connectivity | `engines/src/conn_mesh.cpp::add_wells`, `connect_segments`, `reservoir_base.py` | Internal chains plus explicit cross-well links via `connected_well_segments`; cross-links always use non-DFM flux and the first well's transmissibility |
| DFM velocity mapping | `engine_super_cpu.tpp::update_two_way_phase_vels_and_ders` | Assumes `num_segments - 1` contiguous internal connections per well |
| GPU | `engine_super_gpu.tpp`, `engine_base_gpu.h` | Device operator/flux assembly and host well-control updates; DFM connection velocities and derivatives are absent |
| Heat exchange | `darts/pipes/add_lateral_heat_exchange.py` | Numerical surrounding-grid conduction and Python semi-analytical boundary calculations |

DFM pressure gradients are converted from bar to Pa; momentum uses seconds and
SI properties; velocities passed to assembly use m/day. Assembly timestep and
energy/operator units must be converted explicitly for equipment power.

The momentum closure has gas and one effective mobile-liquid velocity; two mobile
liquids share that liquid velocity. Immobile phases have zero velocity, but solid
blockage is not modeled. The coupled energy equation does not include kinetic
energy. These limitations must not silently change during a port.

### Example families

The five public `models/dfm_well` examples cover thermal gas flow, two-phase
vertical/inclined flow, reservoir coupling, and a U-shaped geothermal conduit.
They use `DFMPipeModel` and current EOS/property APIs. The older private
`for_comparison_with_dwell_for_isothermal_two_phase_flow/model.py` uses
`DartsModel`, `darts.physics.super`, explicit phase evaluators, and older flash
interfaces; it cannot be treated as a runnable current regression unchanged.
Private upstream ramp/choke examples introduce boundary momentum and scheduled
component/energy source terms (`set_rhs_flux`). The newer liquid-loading audit
documents the current split assembly, accepted-state history and PH production
control issues. Migrating these examples needs preservation of their distinct
source momentum and enthalpy conventions, not just import renaming.

The EPM `models/CoaxWell/model.py` already joins the end segments of two wells
using `connected_well_segments`, sets zero hydraulic perforation indices while
retaining thermal exchange, and applies different injection/production BHP
controls. This is reusable network infrastructure. Its `connect_segments` path
passes `false` for the DFM flag and takes `well1.well_transmissibility`; using
that unchanged for DFM would mistake pipe area for an EPM transmissibility and
provide no DFM momentum closure. Existing cross-links therefore do not establish
physically consistent mixed-model junction support.

## Proposed common architecture

1. Reuse `conn_mesh`, block states, operator interpolation, sparse Jacobian
   assembly and conservative component/enthalpy fluxes. Keep thermodynamic
   properties in the existing operator system.
2. Extend existing cross-well connectivity with explicit oriented pipe connection records with endpoint block IDs,
   geometry, model type and closure/equipment IDs. Map connection IDs explicitly
   rather than relying on contiguous chain/well indices. Well controls and
   reservoir perforations remain adapters to the graph.
3. Separate stateless scalar numerical kernels from configuration, accepted
   history, and runtime storage. Call the scalar functions from CPU loops.
   Allocate history/work buffers once.
4. Preserve EPM pressure-potential flux and DFM mixture momentum as distinct
   closures feeding the same conservative component/energy assembly. Do not
   replace EPM with an uncalibrated pipe friction model.
5. Give junctions finite control-volume states with component and energy
   balances, and one oriented momentum/flux relation per incident connection.
   Junction volume, mixing and loss laws must be specified explicitly. A
   zero-volume algebraic junction needs its own equations and sparse structure;
   adding a mesh edge alone does not provide momentum coupling.
6. Move all remaining momentum, correlations, state-dependent boundary
   evaluation and heat transfer into C++ before removing Python split assembly.
   Keep geometry, connectivity, schedules, initial conditions, output and
   simulation control in Python.

Main follow-on changes: `pipe.py`, `dfm_pipe_model.py`, reservoir well adapters,
`conn_mesh.*`, `ms_well.*`, `well_controls.*`, CPU/GPU super engines and bindings,
operator layout/configuration, and public model examples. The current kernels
deliberately do not introduce a second graph or a second global solver.

## Equipment formulation

For an oriented machine from u to d, replace the pressure-driving difference
`p_d - p_u` in DFM momentum with `p_d - p_u - delta_p_machine`. Mass and component
flux remain single conservative connection fluxes. Energy must account for
fluid work exactly once, through either a downstream energy source or an
enthalpy-jump flux; adding both would double count work.

Liquid pump: `delta_p = rho_in * g * H(Q_in, speed)`. The head/efficiency curves
are user data, with stated valid flow/speed/phase ranges. The incompressible
approximation `delta_h = delta_p / (rho_in * eta)` is an explicit optional model,
not an appropriate universal liquid-CO2 thermodynamic law. The treatment of
losses dissipated into the fluid must be specified. Motor heat is a separate
optional source, particularly for an ESP versus a surface motor.

Gas compressor: `delta_p = p_in * (Pi - 1)`, with `Pi` and temperature ratio
`Tau` from corrected mass-flow/speed maps. Polytropic work follows the mapped
pressure/temperature relation and uses the configured inlet gas density; see
[gas-compressor map connections](#gas-compressor-map-connections).

Flow-dependent characteristics require an implicit operating-point solve or an
additional connection unknown. If momentum is `F(q, x) = 0`, derivatives must
include `dq/dx = -F_x/F_q`, including the head-curve slope; freezing machine
head at the previous Newton iterate gives the wrong Jacobian. Prescribed speed
does not itself require a motor-dynamics equation.

Open choices before enabling equipment: measured curves and limits, reverse
flow/check-valve law, stopped-machine hydraulic loss, shutoff heating/storage,
NPSH/phase-validity policy, and the compiled thermodynamic property interface.
No arbitrary default performance curves, reverse behavior or gas-volume-fraction
derating law are justified by the supplied discussion.

Equipment characteristics are configurable; synthetic curves are used only
for numerical verification. Production performance
data are therefore optional inputs to the interface; synthetic test curves are
not defaults and do not represent water/CO2 field performance.

## Implemented first increment

- `engines/src/pipe_kernels.cpp`: scalar gas/liquid velocities, local derivatives
  with fixed profile/drift coefficients, and the inverse-root Colebrook solver.
  These CPU functions have no Python, allocation, or container dependencies;
  their declarations are in `pipe_kernels.h`.
- `engines/src/pybind11/py_pipe_kernels.cpp`: shape-checked batch interfaces,
  compiled phase-property averaging and GIL release during numerical loops.
- The Python velocity shim is removed. Kernel tests import the compiled
  functions directly from `darts.engines`; their array contracts are documented
  beside the C++ bindings. The pipe runtime calls native kernels directly.
  Rebuilding the extension is required for numerical changes; there is no
  silent Python fallback.
- CMake and module registration include the kernels in `darts.engines`.
- `tests/test_pipe_kernels.py`: Colebrook equation residuals, phase-property
  limits, finite-difference derivative checks and upstream phase-absence checks.
- `engines/src/pipe_equipment.h`, `darts/pipes/equipment.py`: configurable
  piecewise-linear characteristics with explicit domain checks, an explicitly
  incompressible liquid-pump model with head/efficiency affinity scaling and
  work, and a polytropic compressor work relation. Pump partials include flow,
  density and speed; compressor connection derivatives include inlet properties
  and the implicit map operating point. Equipment attachment and source assembly
  are described in the continuation sections. Pump losses represented by efficiency enter
  the fluid; external motor heat is not implicit. Stopped/reverse machine
  operation has no default law.
- `tests/test_pipe_equipment.py`: synthetic water-pump operating point, affinity
  laws, zero-flow finite work limit, and polytropic compressor work limits.

The velocity quotient is algebraically regrouped, so roundoff-level differences
are possible. Phase absence and lagged-coefficient conventions are preserved.
The existing SciPy friction fallback outside the migrated kernel remains.

## Continuation: native momentum, closures and formation heat

- `engines/src/pipe_correlations.cpp` provides Shi/T2Well, Tang (OLGAS/TUFFP),
  Bai, Bhagwat-Ghajar and Bravo scalar closures for CPU execution.
  All closures retain their accepted-state/lagged treatment. Geometry,
  parameter selection, and initial conditions remain Python configuration.
- `pipe_kernels.cpp` also contains mixture-density and adjusted-density
  derivatives and transient mixture mass flux/derivatives.
- `py_pipe_numerics.cpp` provides batch evaluation for those functions, native
  Macleod-Sugden surface tension, viscosity/friction, lagged momentum transport,
  endpoint source momentum, and prescribed rate ramps. Numerical loops release
  the GIL. It uses the existing NumPy-facing interface while engine-owned pipe
  history and arbitrary graph connectivity are still pending.
- `darts/pipes/pipe.py` delegates these calculations to the native functions;
  approximately 900 lines of Python correlation/transport formulas were removed.
  `ramp_up_rate.py` and `interfacial_tension.py` delegate their runtime evaluations.
- `engines/src/pipe_heat_transfer.cpp` contains CPU scalar Ramey,
  Chiu-Thakur and Zhang formation resistances and heat conductance.
  `py_pipe_heat.cpp` configures native formation properties and directly
  assembles energy residual and Jacobian contributions into engine buffers.
  `add_lateral_heat_exchange.py` retains geometry and selection configuration.
  Its `configure_native_heat()` rebuilds native data after prescribed formation
  properties or U change. Numerical surrounding-grid conduction is unchanged.
- Formation heat assembly uses the current engine temperature operator and its
  derivatives for both PT and PH. This replaces PH's separate Python flash for
  temperature, making the heat residual consistent with its Jacobian. The
  engine equations and energy units remain unchanged.

Intentional numerical/API changes in this continuation:

1. Colebrook friction always uses the converged inverse-root solve. The
   previous fallback could return a failed SciPy estimate for low friction.
   The previously uncovered `Re == 2400` case now uses the turbulent branch.
   The synthetic friction test checks the Colebrook equation down to smooth
   pipe cases at high Reynolds number rather than preserving a failed root.
2. Native drift accepts Macleod-Sugden or constant IFT. Arbitrary Python IFT
   callbacks need a compiled correlation implementation. Correlation-specific
   Python helper methods were replaced by the native batch interface.
3. Invalid gas/liquid density contrasts, viscosities and surface tensions
   report errors instead of propagating undefined closure calculations.
4. Ramey evaluation outside its positive-resistance domain reports an error;
   it does not silently produce reversed heat conductance. Finite-wall
   Chiu-Thakur/Zhang evaluation at time zero remains supported. The pre-existing
   unimplemented layer-based Willhite branch now fails at configuration;
   prescribed overall `Ui` is required.

The future perforation-level-control consideration added to `instructions.txt`
is retained in the design: numerical connection kernels carry no wellhead
control assumption, and explicit connection/block identities remain the next
integration step. No perforation-level control equations or functionality were
implemented. The formation assembler preserves the existing controlled-wellhead
exclusion in its current well adapter.

Focused checks in this continuation cover 46 cases in total, including sixteen
frozen original-Python closure datasets, mixture/momentum finite differences,
hydrostatic equilibrium in three orientations, surface-tension units, source
momentum, lagged transport, rate ramps and all three formation time functions.
A PH DFM integration check verifies native heat residual and Jacobian entries
against an independent conductance calculation, including controlled-wellhead
exclusion. A reconfiguration check verifies diffusivity is rebuilt after a
formation-property change. All focused checks passed; full DFM comparison
results for this continuation are recorded below. The Shi fixtures include
`Cmax = 1.0, 1.2, 1.5`; the original branch priority is preserved even when
the interpolated transition thresholds reverse order at high Cmax. Bai and
Bhagwat-Ghajar fixtures include horizontal and near-horizontal branch boundaries.

The continuation's five DFM runs reached their configured regression end times
with finite states. Final states, every saved well state and timestamps passed
`rtol=1e-10, atol=1e-10`; accepted/rejected steps and total/wasted Newton and
linear iterations matched the original counts in the first-increment table.

| DFM example | Runtime [s] | Max final-state difference | Max saved well-state difference |
| --- | ---: | ---: | ---: |
| Thermal gas | 600 | 4.55e-13 | 9.95e-10 |
| U-shaped conduit | 600 | 7.55e-11 | 5.31e-11 |
| Coupled two-phase well/reservoir | 60 | 8.05e-10 | 1.17e-9 |
| Inclined two-phase pipe | 300 | 2.42e-13 | 2.10e-11 |
| Vertical two-phase pipe | 300 | 1.99e-13 | 1.44e-11 |

The final non-default Shi branch correction was checked by the expanded
reference fixtures; it does not change the default-Cmax branches used in the
five model runs. The final rebuilt extension was installed with CMake in
the validation environment. Results and logs are in `build/pipe_nativefull_*`, with the
comparison in `build/pipe_nativefull_comparison.json`. Absolute differences
combine variables with different units; the tolerance is applied elementwise.
These are original-implementation comparisons, not new field/OLGA validation
or network-conservation tests.

The user excluded the U-shaped example's 20-year production run from future
testing. Model checks here use a 600-second U-shaped regression scenario;
the local model runner caps that example at 600 seconds even if its configured
runtime is increased later. Other DFM examples retain their short regression
runtimes.

## First-increment verification

Verification used the validation environment, MSVC Release/MT with in-tree open-source solvers,
and source baseline `178902f8983053ed494605405bc603cd0c1fd3b6`.
The original `_velocity.py` was saved before editing and loaded in a separate
process for the baseline runs. Both versions used the same engine formulation,
settings and initial conditions. Comparisons establish port equivalence, not
independent physical validation against OLGA or field data.

All five one-second runs produced finite states and exactly matching final
state arrays. The full configured runtimes were then run for both versions:

| DFM example | Runtime [s] | Accepted/rejected steps | Newton iterations | Max final-state difference | Max saved well-state difference |
| --- | ---: | ---: | ---: | ---: | ---: |
| Thermal gas / OLGA configuration | 600 | 301/1 | 385 | 0 | 0 |
| U-shaped geothermal conduit | 600 | 301/0 | 614 | 0 | 0 |
| Coupled two-phase well/reservoir | 60 | 44/0 | 119 | 3.71e-10 | 1.42e-9 |
| Inclined two-phase pipe | 300 | 160/0 | 330 | 4.26e-14 | 1.34e-11 |
| Vertical two-phase pipe | 300 | 164/0 | 332 | 3.84e-13 | 1.44e-11 |

Step counts, rejected steps, total/wasted Newton and linear iterations matched
exactly. Full final-state arrays, all saved well states and timestamps passed
`rtol=1e-10, atol=1e-10`. Absolute differences in the table combine variables
with different units; the array comparison applies the tolerance elementwise.
The thermal-gas baseline already had one rejected step and six wasted Newton
iterations; this was preserved, not introduced by the port.

Additional checks:

- Sixteen focused kernel/equipment tests passed. They cover finite-difference
  derivatives, upstream phase absence, single-phase limits, reconstruction of
  mixture mass flux from phase velocities, property averaging, Colebrook
  residuals, empty/noncontiguous arrays, synthetic pump power/affinity behavior,
  curve domains and compressor work. The zero-flow pump test checks an
  algebraic limit; shutoff heating and machine storage are not modeled.
- `cmake --build .../build --config Release --target engines --parallel 4`
  and `cmake --install .../build --config Release` succeeded in the validation environment.
- `helper_scripts/install_darts.bat -e` installed the editable package in
  the validation environment; a subsequent explicit CMake install ensured the rebuilt extension
  was copied. The helper rejected `-j4`, so its default job count was used.
- An import smoke check confirmed the installed `darts/engines.cp310-win_amd64.pyd`
  exposes the new curve interface. Focused tests also loaded the newly built
  extension directly before installation, avoiding a locked DLL during baseline runs.
- Pre-commit passed for the edited Python files and the report/changelog;
  `git diff --check` passed. No commits or MR were created, so the changelog
  points to this worktree record rather than inventing an MR/commit link.

Local reproducibility artifacts in the workspace parent:
`pipe_velocity_baseline.py`, `check_pipe_models.py`, and
`compare_pipe_full_runs.py`. The model runner accepts `baseline`, `compiled`,
`baselinefull` and `compiledfull`; the full comparison checks all saved well
states and convergence counts. Logs, state snapshots and JSON results are in
`build/pipe_*`; `build/pipe_full_comparison.json` records the table above.

The native runtime now owns accepted/candidate momentum history, retry buffers,
current-face property aggregation, local derivative assembly and phase packing.
It calls the standard thermodynamic evaluator interface: direct evaluation still
uses the configured Python property container, while OBL uses its interpolator.
Python configures the runtime and accepts converged states. Prescribed inlet
thermodynamics are evaluated at source configuration, not each Newton iteration.

The engine retains a low-order part of each DFM pressure during Newton updates.
The native momentum adapter applies differences of these parts after evaluating
the pressure and gravity terms, so corrections below an absolute-pressure ULP
can change the phase velocities. Fluid-property evaluation uses the rounded
absolute pressures in `X`. Pressure corrections follow timestep acceptance and
rollback, are cleared on initialization, and are ignored when their associated
pressure is replaced or its wellhead is under BHP control. This storage scales
with the DFM segment count; reservoir and EPM updates retain their existing path.

Explicit global block and connection IDs replace the runtime's contiguous-well
assumption. The current engine adapter preserves the existing wellhead control
edge and canonical derivative ordering when publishing velocities. This is
connectivity groundwork; it does not introduce junction equations or controls.
Source changes require `configure_sources()` between timestep attempts; geometry,
backend or layout changes require `configure_native()`, which resets history.
Diagnostics return copies; the old mutable Python history buffers are removed.

Native-runtime validation (2026-10-31): 53 focused tests passed, including
accepted/retried history, failed-property protection, noncontiguous global
operator indices, two-liquid aggregation, reversed physical layout with both
direct and OBL backends, velocity reconstruction, and the legacy prescribed
mass/energy source-rate field. The compiled ramp evaluator updates that field
at iteration zero so existing model source callbacks use the current rate.
The initial coupled-model comparison exposed the missing field update; the
corrected 60-second rerun passed.

All five DFM final states, saved well histories and timestamps passed against
the original baseline at `rtol=1e-10, atol=1e-10`. Accepted/rejected step counts,
Newton and linear iteration counts matched exactly. The U-shaped run was capped
at 600 seconds; the 20-year case was excluded. Maximum final-state differences
were 7.96e-13 (thermal gas), 8.83e-11 (U-shaped), 1.04e-10 (coupled), 7.82e-14
(inclined), and 3.55e-13 (vertical). See
`build/pipe_runtimefull_comparison.json` for saved-history differences and
convergence counts. CMake build/install and Python pre-commit checks passed in
the validation environment. The runner accepts an optional example name after its mode to rerun
only an affected case while preserving the other comparison records.

## Continuation: thermal liquid-pump connections

`Pipe.add_pump(interface, characteristic, speed)` attaches one running liquid
pump to a physical interface before native configuration. Multiple interfaces
may carry independent pumps. Both endpoint states must be single-phase liquid;
two-phase flow and immobile-volume fractions are rejected. Thermal physics is
required so work cannot be silently discarded. The approximation assumes
incompressible machine work even when surrounding fluid properties vary; assess
its suitability for the intended fluid and pressure rise, particularly liquid CO2.

For a frozen DFM momentum coefficient `b = weight / distance`, C++ solves
`J = J_base + b * dp(Q)` with `Q = area * J / rho_face` and
`dp(Q) = rho_in * g * H(Q, speed)`. Here J is the existing DFM mixture mass-flux
variable, not a replacement for the engine's conservative connection flux.
With single-phase liquid, Q equals the connection's advective volumetric rate;
the engine uses the inlet density for its conservative upwind mass flux.
The head curve must be nonincreasing, giving a unique local operating point.
The bracket is the common forward-flow domain of head and efficiency curves
after affinity scaling. No extrapolation or reverse-flow closure is introduced.

The native local solve includes curve slopes in implicit derivatives. For
`F = rho_face * Q / area - J_base - b * dp(Q)`,
`F_Q = rho_face / area - b * dp_Q > 0`. Runtime derivatives chain the local
partials through pressure, face density and inlet density. Numerical
differentiation also reconstructs power derivatives from the same frozen
attempt. Root iterations evaluate only head values, without allocating
equipment result vectors at each iteration.

Fluid power `W = rho_in * Q * g * H / eta` is deposited once into segment i+1.
After `finish_assembly`, native code subtracts `dt_days * 86.4 * W` from its
energy residual (W to kJ/day). Both endpoint blocks receive the corresponding
Jacobian derivatives. Component mass equations and conservative transport
fluxes are unchanged. No additional enthalpy-jump flux is added. Discharge into
a controlled wellhead row is rejected; no new well controls are implemented.

Configuration example (curve data must be supplied for the chosen machine):

```python
from darts.pipes.equipment import EquipmentCurve, IncompressibleLiquidPump

pump = IncompressibleLiquidPump(
    EquipmentCurve(flow_m3_per_s, head_m),
    EquipmentCurve(flow_m3_per_s, efficiency),
    reference_speed, 9.80665, rated_flow=rated_flow_m3_per_s,
)
pipe.add_pump(interface=2, pump=pump, speed=reference_speed)
```

Controlled DFM wellhead endpoints extrapolate the convective momentum of each
outgoing phase from the adjacent accepted face. Incoming phases retain their
existing boundary specification. Explicit momentum sources and network
continuations take priority over this outflow closure. The native well adapter
refreshes the controlled endpoint, and native configuration preserves the same
rule for velocity replay. Momentum remains fixed within each Newton attempt,
consistent with the interior convective discretization. Uncontrolled closed
endpoints retain zero external momentum; plenum storage retains its zero
cell-center momentum rule.


Liquid pumps default to Suter interpolation of head and torque-equivalent power
against `atan(Q/rated_flow)` after division by `1 + (Q/rated_flow)^2`. Rated head,
torque, and density factors cancel in this fixed-speed transformation. Input
power per density is derived from `g*Q*head/efficiency`; speed scaling gives
head proportional to speed squared and power proportional to speed cubed.
Analytical derivatives include both the transform and affinity scaling. The
head is checked for local rises between curve points before use in implicit coupling.
Sparse curves can imply nonphysical efficiency between input points; no
efficiency clipping or extrapolation is applied. `interpolation='linear'`
retains direct head/efficiency interpolation and does not require `rated_flow`.

Synthetic checks cover an analytical linear-head operating point, local
finite-difference partials, out-of-range/rising-head rejection, real-fluid PH
energy residuals and both endpoint Jacobian blocks, gas-state rejection and
failed-candidate protection. A short liquid-CO2 transient at 100 bar and 280 K
with a synthetic curve converged in 8 accepted steps, 12 Newton iterations and
no rejected steps. These checks are not field performance or cavitation
validation. Reverse/stopped operation, NPSH/cavitation, shutoff heating,
machine storage, variable-speed dynamics and external motor heat remain
unsupported. A Newton trial outside the valid curve/phase range raises an
error; there is no automatic extension of the constitutive law.

All 61 focused pipe tests passed against the installed extension after coupling, including both OBL and
numerical shaft-work derivatives. In the closed-domain assembly test the
component residuals sum to zero and the energy residual sums to minus supplied
shaft work. Affinity-scaled curve endpoints are preserved exactly to avoid
roundoff being mistaken for extrapolation. CMake build/install and Python lint
checks passed in the validation environment.

The five no-equipment DFM examples also passed full final-state, saved-history
and timestamp comparisons against the original baseline at
`rtol=1e-10, atol=1e-10`, with identical accepted/rejected steps and Newton/linear
iteration counts. See `build/pipe_pumpfull_comparison.json`. The U-shaped test
remained capped at 600 seconds. No EPM assembly changes or tests were needed
for this DFM-only continuation.

## Gas-compressor map connections

`Pipe.add_compressor(interface, compressor, speed, inlet_properties, security_factor=1)`
attaches a gas compressor at a prescribed positive speed [rpm]. `GasCompressor`
uses rectangular pressure-ratio and temperature-ratio tables indexed by corrected
mass flow and corrected speed. Table rows correspond to mass flow; columns to
speed. Axes may be nonuniform. Reference conditions are exactly 288 K and
101300 Pa absolute:

```text
theta = T_in / 288
delta = p_in / 101300
corrected_mass_rate = mass_rate * sqrt(theta) / delta
corrected_speed = speed / sqrt(theta)
lookup_speed = min(corrected_speed, highest_map_speed)
```

The formulation follows the OLGA 2022.1 compressor model description and
compressor-data-file help supplied for this benchmark: reduced-coordinate
pressure/temperature maps, linear interpolation, and polytropic compression work.
DARTS uses bilinear interpolation within the rectangular map. Above the highest
corrected-speed curve, pressure ratio, temperature ratio and surge mass flow
are held at that curve using the same capped lookup coordinate in the momentum
solve and diagnostics. Actual rpm and corrected mass flow are unchanged; this
lookup policy does not establish physical validity above the supplied speeds.
Speeds below the lowest curve and mass flows outside the map are rejected.
The inlet state is the upstream cell's static absolute pressure and temperature.
Manufacturer maps must use compatible inlet conventions and composition; the coordinate
transform alone does not establish validity for a different gas composition.

C++ eliminates the compressor mass rate from the local momentum relation:

```text
velocity = J / rho_face
mass_rate = rho_in * area * velocity
J = J_base + (weight / distance) * dp_compressor
dp_compressor = p_in * (pressure_ratio - 1)
```

The map and work use the inlet mass rate transported by the engine's upwind
flux; face density converts that rate to the momentum mass flux `J`.
Pressure ratio must be at least one and nonincreasing with flow, making the
scalar solve monotone. Flow extrapolation, reverse flow, and stopped operation
are rejected. The compressor's pressure ratio is a localized machine relation;
the adjacent-cell pressure ratio also reflects the represented piping's
friction, gravity and transient momentum. They are separate validation quantities.

With `Pi` and `Tau` denoting the mapped pressure and temperature ratios, the
polytropic specific work and fluid power are:

```text
alpha = log(Tau) / log(Pi)
w = (p_in / rho_in) * (Pi**alpha - 1) / alpha
fluid_power = mass_rate * w
```

The implementation evaluates the equivalent stable expression
`w = (p_in/rho_in) * log(Pi) * expm1(log(Tau))/log(Tau)` with its continuous
isothermal limit at `Tau=1`. `Pi=Tau=1` gives zero work. Padded map entries with
`Pi=1, Tau>1` are accepted as input data but rejected as work states. There is
no extra efficiency divisor. Pressure is in Pa, density in kg/m3, work in J/kg,
and fluid power in W. This power is the modeled energy supplied to the fluid;
electrical and external motor losses are outside this model.

`CompressorInletProperties` exposes temperature and gas mole fraction from the
pipe's configured property container through the existing evaluator interface.
PT and PH states are supported without an independent PS flash. Both endpoints
must be single-phase gas. C++ deposits fluid power exactly once into downstream
energy, using the same source assembly as pump work. No mass source is added.
The mapped outlet temperature is diagnostic; the actual downstream temperature
comes from the energy balance and fluid properties.

Native endpoint finite differences include map interpolation, corrected
coordinates, inlet density, implicit mass flow, and work. Ordinary connections
retain their selected differentiation method. Accepted history and attempt
closures remain fixed during differentiation. Property/flash tolerances must
resolve the configured perturbations and interpolation cells. Reconfigure/reset
after changing fluid-model data because cached properties do not track mutations.

The reduced surge-flow curve is linearly interpolated at the capped lookup
speed and converted to inlet volume flow. `security_factor` (at least one) is applied once
to this diagnostic, consistent with the documented anti-surge set point.
This is not a surge controller or a post-surge model. Below-surge operating
points remain evaluable within the supplied map but are not validated stable
operating conditions. Recycle, cooling, motor dynamics, wet compression (compression with liquid
in the gaseous phase) and GPU execution are outside this implementation.

Configuration with an OLGA-format `.cmp` file:

```python
from darts.pipes.compressor_map import read_compressor_maps
from darts.pipes.compressor_properties import CompressorInletProperties

compressor = read_compressor_maps("Compressor.cmp")["CMPR-1"]
inlet = CompressorInletProperties(pipe.physics.property_containers[0])
pipe.add_compressor(interface=2, compressor=compressor, speed=10000,
                    inlet_properties=inlet, security_factor=1.2)
```

Native diagnostics `compressor_pressure_ratios`, `compressor_temperature_ratios`
and `compressor_surge_volume_rates` expose the mapped ratios and secured inlet
surge volume rates [m3/s], with zero entries at other connections.
`equipment_pressure` and `equipment_power` report the applied rise [Pa] and
fluid energy rate [W]. Diagnostics are restored to the unperturbed candidate
after Jacobian evaluation.

Focused tests cover corrected coordinates, bilinear interpolation and endpoints,
map rejection, implicit momentum, stable work limits, failed-property acceptance
protection, component/energy conservation, endpoint Jacobians and a short PH
transient. The rebuilt installed extension passes all 169 pipe tests, including
39 compressor/equipment/mixture checks. The supplied compressor-data file also
imports successfully and reproduces its checked map point (pressure ratio 2.30,
temperature ratio 1.267). The complete transient OLGA benchmark remains a separate
validation step.

The constructor converts Python sequences and NumPy arrays to native map storage
in the pybind11 binding; the Python equipment module directly exports the native
class. Installed-extension checks confirm that export and exercise constructor
inputs supplied as lists, tuples and NumPy arrays.

## Continuation: DFM series links and finite-volume mixing plenums

`DFMPipeNetwork`, configured inside `set_wells`, connects explicitly named
existing pipe storage nodes. Connections are inserted after well allocation and
before mesh sorting, with their own DFM flag and cross-sectional area. They do
not inherit the first well's transmissibility and do not duplicate endpoint
storage. Each link's native runtime uses explicit global block/connection IDs.
The engine's existing upwind component/enthalpy fluxes and potential-energy
terms then assemble conservatively on the full graph.

For equal-area series ports, native code exchanges accepted face momentum and
the adjacent centroid distances before each timestep attempt. Both sides
therefore interpolate the same nodal momentum transport. Attempts and Newton
perturbations use frozen accepted history. A split six-cell pipe agrees with
its unsplit representation in residual, Jacobian and transient state, with
and without inlet mass-rate control. The shared control edge remains local
slot zero even when link velocities are appended to its publication owner.
Publication batches links per owner; no additional well-control equations are
introduced. The C++ scatter uses explicit connection counts rather than assuming
every DFM publication contains exactly `num_segments - 1` connections.

A plenum is an explicit low-Mach, well-mixed chamber approximation: one existing
storage cell receives a specified positive fluid volume and supplies a common
pressure/composition/thermal state to all ports. Component and energy storage
and mixing use the ordinary finite-volume conservation equations. Resolved mean
convective momentum at its center is zero; its stationary walls supply the
unresolved momentum reaction. Each incident pipe still solves its DFM momentum
equation. This model does not predict tee loss coefficients, vector momentum
redistribution, or kinetic-energy thermalization, and is not a general junction
law for arbitrary fittings or high-speed gas flow. No loss coefficient is
invented. Different branch diameters are supported at the plenum; ordinary
continuations require equal areas.

Configuration sketch (after adding the referenced pipes/wells):

```python
from darts.pipes.network import DFMPipeNetwork

network = DFMPipeNetwork(self)
network.add_plenum('mixing_chamber', ('inlet', -1), volume=chamber_volume_m3)
network.connect('to_branch_a', ('inlet', -1), ('branch_a', 0),
                distance=centroid_distance_a_m, pipe_ID=branch_a_diameter_m)
network.connect('to_branch_b', ('inlet', -1), ('branch_b', 0),
                distance=centroid_distance_b_m, pipe_ID=branch_b_diameter_m)
```

Omit `add_plenum` to connect two ordinary endpoints in series. A link's
inclination follows the actual node depths and specified along-pipe distance;
inconsistent depth/distance combinations are rejected. Internal ports cannot
use controlled wellhead rows or prescribed momentum boundaries. Connectivity
must be set before mesh initialization. Model reset rebuilds native layouts and
histories together; independently changed native histories/layouts are rejected
before another network attempt. Independent connected-pipe velocity/rate replay
is deliberately unsupported because neighboring accepted momentum is needed at
every reconstructed step. Ordinary state/property output remains available;
complete-network velocity replay and link VTK output remain future work.

Eleven network tests passed against the installed validation build. They
cover split/unsplit residuals, full Jacobians and transient states with/without
rate control and both link orientations; pump work on a network link; a
three-port plenum with 0.08/0.12 m outlet branches; shared
storage and an independently summed junction component/energy flux balance;
global closed-domain conservation; nonzero accepted momentum continuity at
series ports; zero plenum-center momentum after multiple accepted steps; and
coordinated reset/history safeguards. Together with the existing pipe checks,
83 focused tests passed. The transient fixture uses a 1e-6 nonlinear tolerance;
an initial 1e-8 target was below its observed approximately 3e-7 residual floor
in both split and unsplit models. No physical equations were changed to address
that fixture tolerance.

The five existing DFM examples passed final-state and convergence-count checks
against the original saved baseline. Saved histories/timestamps matched the
previously validated `compressorfull` archive exactly (zero difference). The
U-shaped example's live output had been replaced with an 18-sample run, so it
was not reused as a historical reference; its ongoing/output run was left
untouched. `compare_pipe_full_runs.py networkfull compressorfull` records the
explicit history provenance in `build/pipe_networkfull_comparison.json`.
The network regression run itself remained capped at 600 seconds for U-shaped
flow; no 20-year run was started. The native changes were built and installed in
the validation environment; subsequent changes were Python configuration, tests and documentation.

The current network adapter supports DFM cells in the same property region.
Additional verification in `tests/test_pipe_network_mixtures.py` covers two
inlets and one outlet at a shared plenum: CO2/N2 gas mixing, C1/nC4 two-phase
mixing, and a gas compressor on the outlet link. Each case checks separate
component and total energy residual sums, independently reconstructed upwind
plenum fluxes, and five consecutive converged timesteps with synchronized
accepted histories. The calculated compressor power is added exactly once to
the downstream fluid-energy equation.  These fixtures use Peng-Robinson
thermodynamics, synthetic constant transport properties and a synthetic
compressor map; they are numerical verification, not equipment calibration.
The network checks passed with the earlier validation build; compressor cases
require rerunning with the map formulation described above. Field-scale networks,
long-duration mixture behavior and mixture-specific equipment derivative
benchmarks remain unverified. The equal-area rule for direct series
connections is a discretization limitation, not a mass-conservation requirement.
Variable-area transition models are excluded from the active scope.

Deferred: DFM CUDA storage/assembly/history handling. The GPU execution path
was inspected, but no GPU implementation changes were made in this continuation.
EPM equipment coupling and mixed EPM/DFM connectivity are excluded.
The reservoir connection hook and DFM scatter were extended; EPM equations and
the no-network EPM path are unchanged. EPM needs regression coverage when its
connectivity or equipment adapter is implemented. No GPU was available;
host/device annotations do not establish successful CUDA compilation or execution.

The legacy prescribed-outflow momentum boundary still supplies zero external
momentum; this continuation preserves that limitation rather than inventing an
outflow constitutive law. Upstream inlet pressure/temperature thermodynamics
still use the existing property backend. Prescribed source residuals in model
scripts remain migration work, except for the prescribed injection change below.

### Prescribed injection migration

`Pipe(native_source_residuals=True)` configures prescribed inflow component and
energy residuals in the native runtime. For a ramped molar rate q, component
sources are -q*z and thermal energy is -q*(h + cell_spe*mean_Mw), multiplied by
the timestep during assembly. Composition, injection enthalpy and molecular
weight are configured once; these prescribed sources have zero state
derivatives. Explicit pipe block IDs identify storage cells, including wells
other than the first well. Multiple injections accumulate; source
reconfiguration clears both momentum and residual specifications. Controlled
wellhead rows reject prescribed injections.

The vertical/inclined isothermal and coupled thermal DFM examples enable this
option and remove their custom `set_rhs_flux` injection implementations.
Other custom model RHS hooks remain available and must not repeat enabled
native injections. Outflow residuals are not supported by this option;
existing outflow configurations retain their previous custom-source path.
The legacy momentum outflow limitation is unchanged. Linear IPR and remaining
state-dependent thermodynamic callbacks still need migration.

`tests/test_pipe_injection_sources.py` adds schedule, energy, composition,
explicit-block scatter, unchanged-Jacobian and model-hook checks. After rebuilding and installing the extension in the validation environment, all 102 focused pipe tests
passed, including the 13 new injection tests. Python configuration now passes
explicit DARTS `value_vector` objects to the opaque native vector arguments.
The model-hook fixture attaches injection to an external endpoint and calls
the actual DFMPipeModel hook, rather than its fixture's disabled-source hook.
No additional C++ rebuild was needed for these Python corrections.

The `injectionfull` regression run passed all five DFM examples against the
original final-state baselines and matched timestep/rejection/Newton/linear
iteration counts. Histories and timestamps matched the previously validated
`networkfull` archive exactly (zero difference). The comparison is recorded in
`build/pipe_injectionfull_comparison.json`, produced by
`compare_pipe_full_runs.py injectionfull networkfull`. U-shaped simulation time
was capped at 600 seconds; the 20-year run was not used or started.
Prescribed production-source migration remains deferred.

### Linear IPR migration

`engines/src/pipe_linear_ipr.h` implements the existing signed linear IPR,
upstream composition normalization, molar/mass/volumetric rate conversion,
enthalpy and potential-energy transport, and finite-difference endpoint
derivatives. The binding in `py_pipe_runtime.cpp` resolves the current CSR
positions and assembles the conservative residuals and all four endpoint
Jacobian blocks. It completes layout checks and thermodynamic evaluations for
all configured connections before changing the system. A failed property
evaluation therefore cannot leave a partial IPR contribution.

`LinearDFMWellIPR` now configures native connections and validates DFM
perforations with zero WI/WID. The configured PropertyContainer remains the
phase-property backend for upstream molar density and PT enthalpy;
PH enthalpy comes directly from the state in C++. This is not yet removal of
all Python thermodynamic callbacks. The IPR is the existing reservoir
connection law, not the deferred prescribed production-source feature.

The old composition differentiation selected a zero forward step at the upper
simplex boundary. Native differentiation selects an inward step when no
forward room remains; equations and interior finite-difference sizes are
unchanged. `tests/test_pipe_linear_ipr.py` contains 20 checks for three
rate units, both flow directions, isothermal/PT/PH states, endpoint derivatives,
the simplex boundary, CSR assembly and failure atomicity.

After rebuilding and installing the extension in the validation environment, all 122 focused
pipe tests passed, including the 20 new IPR checks. No further native changes
were needed during this validation.

The affected inclined and vertical DFM examples passed original final-state
baseline checks. Convergence counts also matched: inclined 160 accepted steps,
330 Newton iterations; vertical 164 accepted steps, 332 Newton iterations;
neither rejected a step. Results are saved under `build/pipe_iprfull_*`.
The final saved-history comparison passed. Both histories and timestamps match the previously validated
`injectionfull` archive exactly (zero difference). The filtered comparison
`compare_pipe_full_runs.py iprfull injectionfull` records both affected examples
in `build/pipe_iprfull_comparison.json`. No U-shaped run was needed for this
IPR-only increment.

### IPR phase thermodynamics

`pipe_ipr_thermodynamics` now aggregates raw per-phase saturation, molar density,
mole fraction and molar enthalpy into the two thermodynamic fields consumed by
the native IPR. `_IPRPhaseProperties` exposes those fields from the existing
configured property evaluators; the density and enthalpy sums are C++.
Absent-phase outputs are cleared, and the native adapter rejects invalid phase
fields before passing mixture properties to IPR assembly.

For PT states, the phase enthalpy evaluators use the flash results already
obtained by `PropertyContainer.evaluate`. This avoids the old second flash in
`compute_total_enthalpy`. That old IPR path also forced the PX-specific PT-result
interface even with an ordinary PT flash, which raises an AttributeError with
the installed DARTS-flash Flash class. The new IPR path reads ordinary PT
results. It temporarily selects the matching enthalpy-result interface and
restores evaluator flags even on failure. PH IPR enthalpy remains the state
variable; its adapter does not evaluate phase enthalpies.

This does not replace configured fluid models, introduce interpolation, or
remove all Python property/flash callbacks. Generic PropertyContainer and the
compressor inlet-property adapter still coordinate evaluators in Python. The
global PropertyContainer.compute_total_enthalpy implementation is unchanged.

After rebuilding and installing the extension in the validation environment, all 135 focused
tests passed. Eight adapter checks compare gas and
two-phase PT enthalpy with independent Peng-Robinson EOS calculations, check
one flash per evaluation, flag restoration and the PH no-enthalpy path. Five
additional native aggregation/validation tests pass. The gas/two-phase PT checks
also exercise the compiled aggregator with real property callbacks and compare
the resulting mixture values against independent EOS calculations.

Both affected inclined/vertical DFM examples passed original final-state and
convergence-count checks. Histories and timestamps match the validated `iprfull`
archive exactly (zero difference), recorded in
`build/pipe_thermofull_comparison.json` by the filtered
`compare_pipe_full_runs.py thermofull iprfull` comparison. No U-shaped run was
needed. No production source changes or further native rebuild were required
after the native build; only the real-EOS integration tests were strengthened.

Model regression runs are limited to the five
DFM examples because the non-DFM assembly equations have not changed. The attempted broad
suite did not start: the editable install's CLI resolved `darts` as a namespace
package without `__file__`. Subsequent model checks explicitly put the source
tree on `sys.path`; no unrelated packaging changes were made.

## Coupled surface-line and aquifer example

The single-component thermal water example couples a 1-km injection line,
two 2-km wells and a production surface line to a 50-m-thick aquifer. Both wells
have 41 cells of 50 m, with bottom-cell centers at 2000 m and one 50-m open-hole
interval each. Injection is 30 kg/s; the outlet pressure is 5 bar absolute.
The producer ESP is active and the surface booster is disabled.

Hydraulically isolated completion and radial formation envelopes use a separate
400-bar surface pressure reference with hydrostatic variation. The aquifer and
pipe initial states retain their 10-bar surface reference. Cooling trapped water
in these envelopes can substantially reduce pressure; the elevated reference
provides pressure headroom and changes pressure-dependent fluid storage. It does
not change the prescribed rock conductivity or heat capacity. A successful
example run has been reported at this setting; full-duration stability and
physical suitability still depend on the selected thermal and hydraulic model.

## Retained modeling references and open choices

The numerical port preserves the following source-model notes. They document
choices and limitations rather than adding alternative executable closures.

- Historical DWell comparison: differences were recorded in commits
  `b0aa26cb9beb90a10bb1b4e3db5291399607f46d` and
  `0c584d57e8cd20c270057763f3b6bc916cbc695e` in the open-DARTS repository.
  The latter concerns density averaging. The native face averages retain the
  arithmetic-density/viscosity and density-times-holdup composition conventions.
- Coupled energy omits kinetic energy. Immobile phases have zero velocity, but
  C0-adjusted non-gas factors can include immobile holdup as liquid-like; there
  is no solid-blockage model. Source momentum assumes no immobile source holdup.
- Shi parameter interpolation/extrapolation uses the Cmax=1 and 1.2 anchors.
  Applicability away from these anchors was an unresolved source-model question;
  the configuration range [1, 1.5] does not establish experimental validation.
- The Shi mist-flow gas mass fraction does not include C0. Whether a
  C0-weighted alternative is appropriate remains an unresolved modeling question.
- Accepted convective momentum uses center interpolation. The source note
  proposed examining upwinding for stability and cited *A transient geothermal
  wellbore simulator* (2023). No upwind replacement is included in this port.
- For the B&G-family distribution coefficient, the source note distinguished
  B&G equation 10's multiplication by sL and 2/5 from Bai equation 13's power
  sL^(2/5). It reported closer agreement with OLGA in the two isothermal
  comparison cases using the power convention. That convention is retained;
  this observation is not independent validation of the original B&G formula.
- Mixture viscosity follows the saturation-weighted convention cited as
  Beggs and Brill equation 1.38. The source also referenced its author's
  production-engineering notebook. An alternative mass-weighted harmonic mean
  was recorded alongside DOI 10.1016/j.ijmultiphaseflow.2021.103590:

  ```python
  xg = sG * rhoG / (sG * rhoG + sL * rhoL)
  muM = 1 / (xg / muG + (1 - xg) / muL)
  ```

  This alternative is not the implemented viscosity closure; absent-phase and
  zero-viscosity limits require explicit handling before it could be enabled.
- T2Well and Chen explicit friction expressions were commented alternatives
  in the source. The native Colebrook path instead solves the implicit Fanning
  equation in inverse-root coordinates. It does not use the old fsolve cutoff
  or silently substitute an unconverged low-friction estimate.
- Prescribed outflow's external momentum closure remains unspecified. Extending
  it requires a consistent upstream overall molar composition and transport
  convention rather than substituting phase mass fractions for mole fractions.

## Shared interfacial-tension property

`IFT_multicomponent_MCM` and its unchanged parachor/molecular-weight tables live
in `darts/physics/properties/interfacial_tension.py`. The evaluator accepts mass
densities in kg/m3 and mass fractions and returns N/m. Correlation-specific
g/cm3 and dyne/cm conversions are internal. `darts/pipes/library.py` now retains
only material thermal data. Models configure `PropertyContainer.IFT_ev` with the
shared class.

The Macleod-Sugden formula has one implementation: the Python property
evaluator. Its scalar and vectorized batch paths use that same formula. The
native DFM runtime first averages accepted face densities and mass fractions,
then requests IFT from the configured PropertyContainer.IFT_ev through the
standard evaluator interface. It batches only two-phase faces once per attempt;
the result stays fixed through Newton iterations and endpoint perturbations.
An evaluator with only a scalar evaluate method is supported by a batch adapter.
