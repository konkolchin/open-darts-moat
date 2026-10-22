# Output (`analysis.json`, printed by `run` and `analyze`)

Per quantity (`<well>:<quantity>`): the percentiles P10/P50/P90 (P10 is the 10th percentile) with
bootstrap 90 % intervals at every report time (`percentiles_by_time`; printed as
`[value, interval low, high]`; 500 resamples, a count fixed in the code and below the one
`reservoir-simulation-knowledge` asks for, so report the intervals with that count), and at the
last report time the Morris (μ*, σ, μ; per unit of the normalized input range) or Sobol (S1, ST)
indices when the design supports them (point estimates: the tool gives no interval for them);
member counts `n_failed` and `n_not_run`. Declare the report times the question asks about.

Where the numbers of the report are:
- the design, `n`, seed: `study.json` and the manifest; failures and their class: `failures` of
  `run`;
- percentiles with their intervals, indices: `analysis.json`, at full precision; it gives P10, P50
  and P90 at any `n` (linear interpolation) and no minimum or maximum, so where
  `reservoir-simulation-knowledge` asks for the median and range instead (small `n`), the median
  is P50 and the range comes from the members' values in `members/<id>/result.json`;
- members in which a BHP limit acted (Johansen: declare `injected_fraction` in
  `observations.quantities`; apply the delivered-mass gate of `reservoir-simulation-knowledge` to
  `INJ:injected_fraction` at every report time (`members/<id>/result.json`), not only at the last,
  where an early cap fades; the adapter keeps it within 1e-4 of 1 while no limit acts): while the
  limit acts their BHP sits at it and they inject less, so BHP percentiles stop there;
- cost, from the last `run` of each study: simulations (`n_attempts_total`, retries included),
  member seconds (`member_s_total`: the run time of all members, not the wall time of the study),
  wall time (`elapsed_s` of the `run` that simulated the members), workers.

Outputs of studies with different `n` or ranges are not mixed.
