# Experimental design

| Goal | Design | Runs | Notes |
|---|---|---|---|
| Percentiles, distributions | `lhs` or `sobol_sequence` | `n` | Sobol: `n` a power of two; LHS is fine for n < 64 |
| Screening of D inputs | `morris` | `r·(D+1)` (design key `n_trajectories` = r) | four levels; rank by μ* and σ; cheap first pass at D ≥ 6 |
| Variance decomposition | `saltelli` | `n_base·(D+2)` (`n_base·(2D+2)` with `second_order`) | design key `n_base` (not `n`), a power of two ≥ 128 for stable S1/ST; expensive |

Rules:
- Size by budget first: `estimate` prints the planned range; a 10 s proxy member allows
  hundreds of runs per hour on a shared node, a 40 s full-field member tens. A budget counts
  attempts: a failing member is tried 1 + `compute.retries` times (default 2).
- Never resample failed rows: the journal keeps them as failures; with a member missing,
  analysis.json gives no Morris or Sobol indices (it says why), and the failure count is part of
  the result.
- Fix `seed_root`; the design is reproducible and the manifest stores the design points.
- Supplied realizations: to run each of N supplied fields once use the family `IndexParam` with
  `low: 1`, `high: N` (its default target is `realization`) and `lhs` with `n: N`. A `ScalarParam`
  from 1 to N repeats some fields and skips others. In a Morris design an index takes four values
  only.
- Keep reference sets when you increase `n`: a new `n` is a new study, do not append.
- Sobol indices need the model response to be finite everywhere in the box; check the failure
  class of any crash (numerical vs walltime) before widening ranges.
