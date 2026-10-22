# Formulation to keys

- Objective (`design.objective`, computed by the tool from each member's observations,
  `references/grid.md`): `final` (weighted sum at the last report time: CO2 injected, CO2 at the
  faults, CO2 stored), `cumulative` (time integrals of rates), adapter objectives such as
  `heat_npv` (doublet NPV with declared prices); `cumulative_oil` for cell placement. open-DARTS
  rates are m3/day, so cumulative volumes are m3; never relabel them as STB. Every declared input
  (prices, weights, discount rate) is part of the spec and of the report.
- Decision variables (`design.decisions`): realization keys of the adapter with their bounds
  (module docstring): doublet `spacing_m` (600 to 1,200 m) and `azimuth_deg` from the channel
  direction, `rate`, `inj_temp`; Johansen injector column `well_ij` and `rate_kg_day`; the UNISIM
  CO2-WAG bed `wag_ratio`, `cycle_days`, `prod_bhp`, `inj_bhp`; Brugge proxy `well_xyz` (cell
  placement, `references/well-placement.md`).
- Uncertainty (`parameters`, `design.n_scenarios`): supplied realizations through `IndexParam`,
  scalar multipliers; every candidate and the baseline run on the same draws.
- Constraints: rules of the model are checked before simulation by the adapter (doublet spacing
  bounds, Johansen columns near faults or the edge, UNISIM BHP limits): such candidates are
  refused, not simulated. The Johansen BHP cap depends on the injector column and is checked
  when a member is built: a `bhp_max` above it fails every member of the candidate (`n_failed`),
  and the candidate is infeasible, not refused (`references/grid.md`, Rules). Bounds on
  observed quantities (`design.constraints`) are checked after the run at every report time; the
  share of scenarios that must run and keep them is `design.feasible_share`, without a sampling
  margin (a chance constraint: `references/grid.md`, Rules). Declared operating limits (the
  Johansen near-well cap of 464 bar at the data set's well, the UNISIM injector cap of 343.2 bar
  and producer floor of 186.3 bar, a producer liquid limit) are never raised. The summary counts
  violations (`n_violating`) but not members held at a cap, which break no constraint: observe the
  quantity that shows them (Johansen `INJ:injected_fraction`; the delivered-mass gate on its
  minimum over the report times, `references/grid.md`, Rules) and count them in `candidates.json`.
- Horizon and report times (`observations.report_times`): one grid for every candidate; the
  objectives over time (`cumulative`, `cumulative_oil`, NPV) integrate over it, `final` reads its
  last time, and the constraints are tested on it.
- Baseline (`design.baseline`, default the adapter's current configuration): always simulated on
  the same scenarios; `gain_over_baseline` is the paired difference.
- Budget: at most `(accepted candidates + 1) x n_scenarios` members per grid run (`estimate`),
  plus up to `compute.retries` extra attempts per failing member; members simulated before in the
  same folder are reused while the code and inputs are unchanged, and `n_attempts` counts the
  attempts of this run, retries included.
