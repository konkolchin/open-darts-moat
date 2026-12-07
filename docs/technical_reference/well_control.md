# Well controls

`DartsModel.set_well_control(name, **control)` controls a well, EPM or DFM: it is the one interface for both well
types. A control is a status, a rate target and pressure limits, given as the fields of
`darts.models.well_controls.WellControlSpec`. A well with a rate target and limits switches between them on
converged states, as described below. A model calls `set_well_control()` in its `set_well_controls()` hook, and
again between `run()` calls to change the controls.

```python
m.set_well_control("P1", rate=1000.0, bhp=150.0)  # producer on its rate, with a minimum BHP
m.set_well_control("P2", bhp=150.0)  # producer on its BHP
m.set_well_control("P3", rate=1000.0, thp=15.0, bhp=35.0)  # DFM producer on its rate, with minimum THP and BHP
m.set_well_control("P4", thp=28.0)  # DFM producer on its THP
m.set_well_control("I1", rate=500.0, bhp=300.0, is_inj=True, inj_composition=[0.0])  # injector, maximum BHP
m.set_well_control("P5", status="stop")  # wellhead closed, perforations open (Eclipse STOP)
m.set_well_control("P6", status="shut")  # perforations closed (Eclipse SHUT)
```

Every EPM well needs a control. If one has none, the model raises an error before the engine initializes: in
`init()`, or in `load_restart_data()` on a restart. A DFM well may have no control. Its wellhead is then a CV of the
pipe without a control equation.

Source and sink terms are not well controls. Give them with `set_rhs_flux()`: in every Newton iteration,
`apply_rhs_flux()` adds them to the residual. Use them in cells without wells, or in the CVs of a DFM pipe without a
control, as in the OLGA benchmarks of `models/dfm_well`.

## Where a control acts

A well takes its control at its wellhead block:

- The wellhead block of an EPM well is its head block, whose pressure is the BHP. An EPM well has no tubing, so it
  has no THP.
- The wellhead block of a DFM well is segment 0, the top CV of its pipe, whose pressure is the THP. The BHP is the
  pressure of segment `bhp_segment`. By default this is the CV of the shallowest record with a WI > 0.

The rate of a well is the quantity that the engine's rate control uses: the flow into the wellhead block. For an
EPM well it comes from the body block; for a DFM well it crosses the interface below segment 0. Its units are those
of the rate operators of `rate_type` (default `MOLAR_RATE`) in `physics.well_ctrl_operators`, for the phase
`phase_name` or for all phases together.

## When a control takes effect

Controls set before `init()` take effect during `init()`, in two steps:

1. Before the engine initializes the well blocks, the model applies the controls of the EPM wells. It also applies
   the controls of the DFM wells that need no state: those that are not shut and have no BHP limit. The engine then
   initializes the blocks of all these wells from their controls.
2. At the end of `init()`, the model applies the controls of the other DFM wells, from the initial states of their
   pipes. These controls need a state: a shut DFM well holds its current wellhead pressure, and a BHP limit needs the
   pressure column of the pipe. On a restart, `init(restart=True)` leaves this step to `load_restart_data()`, which
   also applies the DFM controls set between the two calls.

Controls set later take effect at once.

## Switching between the rate and the limits

Limits are minima for a producer and maxima for an injector. On every converged state of a timestep, the controller
`m.well_controller` applies three rules to each open well:

1. A well on its rate that violates limits by more than its `pressure_tol` (default 0) goes onto them. It takes the
   most restrictive target of the violated limits for the pressure of its control:
   - an EPM well goes onto BHP control at its BHP limit;
   - a DFM well goes onto THP control. For a THP limit the target is the limit. For a BHP limit the target is the
     THP plus the BHP limit minus the BHP of that state, where BHP − THP is the pressure of the column in the pipe.
2. A well on a limit whose rate exceeds its target by more than `rate_tol` times the target (default 0) goes back
   onto its rate.
3. A well that stays on a limit takes the target of this state for the next timestep. This does not repeat the
   timestep.

A switch fails the attempt, and the nonlinear solver repeats the timestep with the same dt, up to
`NonlinearSolverSpec.max_control_repeats` (default 2) times. If the timestep still fails, it tries the fallbacks of
its spec, if any, and the timestep is cut only if they fail too. A well switches at most once per timestep start, so a
repeated or cut timestep keeps its new control.

With `NonlinearSolverSpec.switch_on_failure=True`, the controller also acts on the last iterate of a failed attempt:
a well on its rate goes onto a limit that the iterate violates, and the attempt is repeated in the same way. This
helps a well that cannot deliver its rate and whose drawdown makes the Newton iteration diverge.

A new control replaces the previous one, with one exception. A well that has switched from its rate onto a limit
stays on the limit under a new control with a rate target and limits for the same well type (producer or injector).
It takes the target that the new limits need at the current state. Any other new control with a rate target starts
on that rate target, and a control without a rate target starts on its THP limit if it has one, else on its BHP limit.

## BHP limits of DFM wells

A DFM well needs no VFP table for its BHP limit, because its pipe computes the column between THP and BHP. The
controller holds the BHP limit with a THP target. This target depends on the column, which changes during the Newton
iterations, so the controller updates it as follows, like NUPCOL in Eclipse:

1. Before the assembly of each of the first `NonlinearSolverSpec.well_target_iterations` (default 3) Newton
   iterations of a timestep, a DFM well on a limit that has a BHP limit takes the target of its limits, computed with
   the column of the current iterate.
2. Later iterations keep the last target.

When the BHP limit sets the target, the converged BHP therefore misses the limit by the change of the column after
those iterations. With `well_target_iterations=0`, the target changes only on converged states, and the converged BHP
misses the limit by the change of the column since the target was set.

## Shut and stopped wells

- `status='stop'` closes the wellhead, at a mass rate of 0, and leaves the perforations open, so fluid can flow
  between them through the well.
- `status='shut'` sets the WIs of the well's records to 0 with `set_connection_factors()`, which needs a TPFA mesh.
  An EPM well then flows nothing. A DFM pipe rests with zero phase velocities, and its wellhead holds its pressure.
- A shut well that is opened again gets back its WIs, and a DFM pipe starts at rest.
- Stopped and shut wells do not switch.

## The controller

- `m.well_controller` holds the `mode` of each well: `'shut'`, `'stop'`, `'rate'` or `'limit'`. Its method
  `pressure(name, segment)` gives the pressure at a segment of a well, and `rate(name)` gives the rate of the well.
- The controller owns the controls of all wells and keeps their engine constraints off.
- `set_well_controls_idata()` gives the wells the controls of `idata.well_data` through the controller. A rate
  control takes its `bhp_constraint` as its BHP limit. [Well controls changing in time](well_controls.md) describes
  these controls.
- `physics.set_well_controls()` is not supported and raises an error.
