# Designs (`design` in `study.json`)

| `method` | Keys | Simulations | Tool requirements and outputs |
|---|---|---|---|
| `lhs` | `n` | `n` | |
| `sobol_sequence` | `n` | `n` | `n` a power of two |
| `morris` | `n_trajectories` (= r) | `r·(D+1)` | four levels; r random trajectories, not selected for spread (as in Campolongo et al. 2007); μ*, σ, μ per input in `analysis.json`, without intervals |
| `saltelli` | `n_base` (not `n`), `second_order` | `n_base·(D+2)`, `n_base·(2D+2)` with `second_order` | `n_base` a power of two; S1 and ST, without intervals; no S2: `second_order` adds `n_base·D` simulations that no index uses, so leave it out |

D is the number of unit coordinates: one per scalar family, one per `GeostatField` (its seed,
`geomodel-open-darts` of the application repository), `n_components` per `LogPermField`, and `n`
per `MultiplierField`, or `max(groups) + 1` when `groups` is given.

A `GeostatField` in a `morris` or `saltelli` design is accepted without a warning. In `morris` its
seed coordinate takes the four levels only: seeds 0, 715827882, 1431655764 and 2147483646 whatever
`seed_root`, so every Morris study with the same field arguments draws the same four fields and
its elementary effects compare the same two pairs of them. In `saltelli` the seed gets S1 and ST
under the parameter's name. `lhs` and `sobol_sequence` give every member a seed of its own; the
design a field prior takes is in `reservoir-simulation-knowledge`. The field's hyperparameters
(`std`, `range_m`, `azimuth_deg`) are fixed family arguments: no family makes them design inputs.

The four `morris` levels include the ends 0 and 1 of the unit coordinate. A uniform or log-uniform
input (`ScalarParam`, `LogScalarParam`) then takes its `low` and `high`; a normal one
(`LogPermField` components, `MultiplierField`) takes its 1e-12 and 1 - 1e-12 quantiles, about
±7 standard deviations (multipliers of 0.008 and 129 at `sigma_log10` 0.3). Screen normal inputs
with `lhs` or `saltelli`, not `morris`, until the levels are mapped to finite quantiles.

Mechanics:
- A budget counts attempts: a failing member is tried 1 + `compute.retries` times (default 2).
- Failed rows stay failures in the journal; with a member missing, `analysis.json` gives no Morris
  or Sobol indices (it says why), and the failure count is part of the result. The percentiles
  are computed whatever share failed: compare `n_failed` with the failure share of the member gates
  in `reservoir-simulation-knowledge`.
- `seed_root` fixes the design; `design_points.npy` stores the design points (the manifest the
  design's metadata).
- Supplied realizations: the family `IndexParam` with `low: 1`, `high: N` (its default target is
  `realization`) and `lhs` with `n: N` runs each of N supplied fields once. A `ScalarParam` from
  1 to N repeats some fields and skips others. In a Morris design an index takes four values only.
- A new `n` or new ranges make a new study folder; a finished study is never extended or appended.
