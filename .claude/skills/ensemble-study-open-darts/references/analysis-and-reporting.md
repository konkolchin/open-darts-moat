# Analysis and reporting

`run` and `analyze` print, and `analysis.json` keeps at full precision, per quantity
(`<well>:<quantity>`) the percentiles P10/P50/P90 with bootstrap 90 % intervals at every report
time (`percentiles_by_time`; printed as `[value, interval low, high]`), and at the last report time
the Morris (μ*, σ, μ; per unit of the normalized input range) or Sobol (S1, ST) indices when the
design supports them (no interval); member counts `n_failed` and `n_not_run`. Declare the report
times the question asks about. Take the percentiles, intervals and indices from this output; do
not recompute them by hand.

Report:
- The design, `n`, seed, and how many members failed (and why) or were not run.
- Percentiles with their intervals; call an interval-wide difference "not resolved".
- Sensitivity ranking with the index; say which inputs are inert.
- What was held fixed (controls, physics) and the scope of validity of the ranges.
- Members held at a BHP limit (Johansen: declare `injected_fraction` in `observations.quantities`;
  `INJ:injected_fraction` below 0.999 at the last report time; values just under 1 are
  mass-balance noise): how many; their BHP sits at the limit and they injected less, so BHP
  percentiles stop there.
- Cost, from the last `run` of each study: simulations (`n_attempts_total`, retries included),
  member seconds (`member_s_total`: the run time of all members, not the wall time of the study),
  wall time (`elapsed_s` of the `run` that simulated the members), workers.

Do not: mix studies with different `n` or ranges; report P10/P90 without intervals; call a
one-at-a-time sweep a sensitivity index.
