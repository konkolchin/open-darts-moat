# Problem formulation

- Objective: computed by the tool from each member's observations (`references/grid.md`):
  `final` (weighted sum at the last report time: CO2 injected, CO2 at the faults, CO2 stored),
  `cumulative` (time integrals of rates), adapter objectives such as `heat_npv` (doublet NPV with
  declared prices); `cumulative_oil` for cell placement. open-DARTS rates are m3/day, so cumulative
  volumes are m3; never relabel them as STB. State units, sign (maximized) and every declared input
  (prices, weights, discount rate) with its source.
- Decision variables: realization keys of the adapter with their bounds (module docstring):
  doublet `spacing_m` (600 to 1,200 m) and `azimuth_deg` from the channel direction, `rate`,
  `inj_temp`; Johansen injector column `well_ij` and `rate_kg_day`; the UNISIM CO2-WAG bed
  `wag_ratio`, `cycle_days`, `prod_bhp`, `inj_bhp`; Brugge proxy `well_xyz` (cell placement).
- Uncertainty: the study's `parameters` (supplied realizations through `IndexParam`, scalar
  multipliers); every candidate runs on the same `n_scenarios` draws; the ranking uses the mean.
- Constraints: rules of the model are checked before simulation by the adapter (spacing bounds,
  columns near faults or the edge, BHP caps): such candidates are refused, not simulated. Bounds
  on observed quantities (`design.constraints`) are checked after the run at every report time.
  Declared operating limits (the Johansen near-well cap of 464 bar at the data set's well, the
  UNISIM injector cap of 343.2 bar and producer floor of 186.3 bar, a producer liquid limit) are
  never raised to gain objective; report members held at a cap (Johansen `injected_fraction` below
  0.999) and violations.
- Horizon and report times: the objective is only as accurate as the report grid; keep it yearly
  or at ≤ 1/10 of the horizon and identical across candidates.
- Baseline: the current configuration (`design.baseline`, default the adapter's) is always
  simulated on the same scenarios; report the gain over it.
- Budget: at most `(accepted candidates + 1) x n_scenarios` simulations per grid run (`estimate`;
  members simulated before in the same folder are reused, `n_attempts` counts the new ones); state
  the share of the decision space covered and what refinement cost.
- Reporting: best decisions, objective mean ± standard error, P10/P90 over the scenarios, margin
  to the runner-up with its standard error (a tie when below about twice it), baseline, gain,
  numbers feasible/refused/failed, simulations and wall time.
