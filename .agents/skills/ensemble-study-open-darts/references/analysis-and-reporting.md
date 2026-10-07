# Analysis and reporting

`analyze` writes `analysis.json`: per quantity (`<well>:<quantity>`) at the last report time
percentiles P10/P50/P90 with bootstrap 90 % intervals and failure counts; Morris (μ*, σ, per unit
of the normalized input range) or Sobol (S1, ST) when the design supports it; the indices have no
interval.
Values at the other report times are in `members/*/result.json` (`observation.values`, one value
per report time). Use the indices of `analysis.json`; do not recompute them by hand.

Report:
- The design, `n`, seed, and how many members failed and why.
- Percentiles with their intervals; call an interval-wide difference "not resolved".
- Sensitivity ranking with the index; say which inputs are inert.
- What was held fixed (controls, physics) and the scope of validity of the ranges.
- Members held at a BHP limit (Johansen: `INJ:injected_fraction` below 0.999 at the last report
  time; values just under 1 are mass-balance noise): how many; their BHP sits at the limit and
  they injected less, so BHP percentiles stop there.
- Cost: simulations, wall time (`elapsed_s` of `run`), member seconds (`wall_s` per attempt in
  `journal.jsonl`; their sum is the run time of all members, not the wall time of the study; `cpu_s`
  is the CPU time), workers.

Do not: mix studies with different `n` or ranges; report P10/P90 without intervals; call a
one-at-a-time sweep a sensitivity index.
