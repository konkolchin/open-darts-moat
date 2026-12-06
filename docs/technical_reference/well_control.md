# Well controls

`DartsModel.set_well_control(name, **control)` gives a well, EPM or DFM, a status, a rate target and pressure limits
(the fields of `darts.models.well_controls.WellControlSpec`), which the model switches on converged states. It is the
one interface for both well types: a model calls it in its `set_well_controls()` hook and later between `run()` calls.
Every EPM well needs a control (`init()` raises before the engine starts otherwise); a DFM well may have none, and its
wellhead is then a CV of the pipe without a control equation. Source and sink terms stay with `set_rhs_flux()`, which
`apply_rhs_flux()` adds to the residual in every Newton iteration, in cells without wells or in the CVs of such a pipe
(the OLGA benchmarks of `models/dfm_well`); they control no well:

```python
m.set_well_control("P1", rate=1000.0, bhp=150.0)  # on its rate, a BHP minimum
m.set_well_control("P2", bhp=150.0)  # on its BHP
m.set_well_control("P3", rate=1000.0, thp=15.0, bhp=35.0)  # a DFM producer: THP and BHP minima
m.set_well_control("P4", thp=28.0)  # a DFM producer on its THP
m.set_well_control("I1", rate=500.0, bhp=300.0, is_inj=True, inj_composition=[0.0])  # a BHP maximum
m.set_well_control("P5", status="stop")  # wellhead closed, perforations open (Eclipse STOP)
m.set_well_control("P6", status="shut")  # perforations closed (Eclipse SHUT)
```

- A well takes its control at its wellhead block. That of an EPM well is its head block, whose pressure is the BHP; an
  EPM well has no tubing and so no THP. That of a DFM well is segment 0, the top of its pipe, whose pressure is the
  THP; the BHP is that at `bhp_segment`, by default the CV of the shallowest record with a WI > 0. The rate is the
  engine's rate-control quantity into the wellhead block (from an EPM well's body block, across the interface below a
  DFM well's segment 0), in the units of the rate operators of `rate_type` (default `MOLAR_RATE`) in
  `physics.well_ctrl_operators`, of `phase_name` or total. Calls before `init()` take effect in it: before the engine
  initializes the well blocks from the controls, for EPM wells and for DFM wells whose control needs no state (not
  shut, no BHP limit); for the other DFM wells at its end. Later calls take effect at once.
- On every converged state of a timestep, a well on its rate that violates limits (by more than its `pressure_tol`,
  default 0) goes onto the most restrictive of their targets for the pressure of its control: an EPM well onto a BHP
  control at its BHP limit, a DFM well onto a THP control at its THP limit or, for its BHP limit, the THP plus the BHP
  limit minus the BHP of that state (the column of its pipe). A well on a limit
  whose rate exceeds its target (by more than its `rate_tol` of it, default 0) goes back onto its rate; a well that
  stays on a limit takes the target of this state for the next timestep. A new control with a rate target and limits
  of the same well type (producer or injector) keeps a well that switched onto a limit there; any other new control
  starts on its rate target. A well switches at most once per timestep
  start, and a switch fails the attempt, which is repeated with the same dt up to
  `NonlinearSolverSpec.max_control_repeats` (2) times before the timestep is cut. With
  `NonlinearSolverSpec.switch_on_failure`, the last iterate of a failed attempt also takes a well on its rate onto a
  limit that it violates (a rate the well cannot deliver, whose drawdown makes Newton diverge), and the attempt is
  repeated likewise. Limits are minima of a producer and maxima of an injector.
- A DFM well needs no VFP table for its BHP limit: its pipe gives the column between THP and BHP. Before the assembly
  of each of the first `NonlinearSolverSpec.well_target_iterations` (3) Newton iterations of a timestep, a DFM well on
  a limit with a BHP limit takes the target of its limits with the column of the iterate, and later iterations keep
  the last one (NUPCOL of Eclipse): the converged BHP misses the limit by the change of the column after those
  iterations. With `well_target_iterations=0`, a DFM well's BHP limit holds one converged state later.
- A shut well's records get WI 0 (`set_connection_factors()`): an EPM well flows nothing, a DFM pipe rests with zero
  phase velocities. Opened, it gets back its WIs, and a DFM pipe starts at rest. `m.well_controller` holds the `mode`
  ('shut', 'stop', 'rate' or 'limit') of each well and gives `pressure(name, segment)` and `rate(name)`.
- The controller owns the controls of all wells and keeps their engine constraints off. `set_well_controls_idata()`
  gives the wells the controls of `idata.well_data` through it, a rate with its `bhp_constraint` as a BHP limit.
  `physics.set_well_controls()` is not supported and raises.
