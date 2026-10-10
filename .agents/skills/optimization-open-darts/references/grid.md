# Grid over decisions (`design.driver = "grid"`)

Candidates are every combination of the listed values of `design.decisions` (realization keys of
the adapter: spacing, azimuth, rates, a column `well_ij`, WAG settings, ...). Each candidate and the
baseline run on the same `n_scenarios` draws of the study's `parameters` (the uncertainty: a Latin
hypercube; `IndexParam` over supplied realizations draws distinct ones when `n_scenarios` divides
their number, else some repeat). The objective is computed by the tool for every member and averaged
over the scenarios that ran; candidates are ranked by that mean (with failed members, on different
scenarios: the paired margins below use common ones).

| Design key | Meaning |
|---|---|
| `driver` | `"grid"` |
| `decisions` | `{key: [values]}`; a value of a pair-valued key stays a list: `"well_ij": [[40, 50], [48, 48]]` |
| `objective` | `{"name": ..., ...parameters}`; see below |
| `n_scenarios` | scenarios per candidate (default 1; more than 1 needs `parameters`) |
| `constraints` | `[{"quantity": "<well>:<quantity>", "max": x}, ...]` (`max` and/or `min`), checked at every report time of every member |
| `feasible_share` | share of a candidate's scenarios that must run and keep every constraint (default 1; 0.9 means "in 90 % of the scenarios") |
| `baseline` | decisions of the current configuration (default `{}`: the adapter's defaults) |

`parameters` may be `[]` (one deterministic scenario). A decision key cannot also be a parameter
target. `estimate` checks the spec before anything runs: unknown keys, the objective's parameters
and the quantities it reads, the adapter's rules (`n_refused` and the first reasons: bounds, columns
near faults, BHP caps) and the simulation count `(accepted candidates + 1) x n_scenarios`.

## Objectives (computed per member; the adapter docstring lists its quantities)

| `name` | Parameters | Value |
|---|---|---|
| `final` | `terms` `{"<well>:<quantity>": weight}` | weighted sum at the last report time: cumulative masses and in-place quantities (Johansen `INJ:co2_injected_kg` and `INJ:co2_mass_fault_columns_kg`; CO2-WAG `FIELD:co2_stored_t`); weights also scale units (1e-9: kg to Mt) |
| `cumulative` | `terms` as above | weighted time integrals of rates over the report times; weights carry the sign of the rates as the adapter reports them (open-DARTS producer rates, Brugge proxy: negative; Eclipse vectors, Egg WOPR: positive) |
| `heat_npv` (doublet adapter) | prices, discount rate, costs (defaults: Willems et al. 2017; docstring) | net present value in million euro over the report times, with CAPEX, heat, pump, OPEX and lifetime as details |

Every quantity named in `terms` or `constraints` must be in `observations` (wells x quantities).
`heat_npv` needs `INJ`, `PRD` x `BHP`, `BHT`. An objective over time (NPV, cumulatives) is only as
good as its report grid: yearly or finer, identical for all candidates.

Example (doublet, expected NPV over 10 of the 100 fields, yearly report times for 30 years):

```json
{"name": "npv-coarse", "workflow": "optimize", "seed_root": 7,
 "model": {"model_dir": "<repo>/models/GeoRising", "adapter": "workflows.adapters.georising"},
 "parameters": [{"name": "field", "family": "IndexParam", "args": {"target": "realization", "low": 1, "high": 100}}],
 "observations": {"wells": ["INJ", "PRD"], "quantities": ["BHP", "BHT"],
                  "report_times": [365.25, 730.5, 1095.75, 1461.0, 1826.25, 2191.5, 2556.75, 2922.0, 3287.25, 3652.5, 4017.75, 4383.0, 4748.25, 5113.5, 5478.75, 5844.0, 6209.25, 6574.5, 6939.75, 7305.0, 7670.25, 8035.5, 8400.75, 8766.0, 9131.25, 9496.5, 9861.75, 10227.0, 10592.25, 10957.5]},
 "design": {"driver": "grid", "n_scenarios": 10,
            "decisions": {"spacing_m": [600, 900, 1200], "azimuth_deg": [0, 90]},
            "objective": {"name": "heat_npv"}},
 "compute": {"max_workers": 6}}
```

## Output

`run` prints the summary (also `optimize_summary.json`; `analyze --study` prints it again): counts
(`n_candidates`, `n_refused`, `n_scenarios`, `n_members`, `n_ok`, `n_failed`, `n_feasible`), `best`
(decisions, `mean`, `se` = standard error over the scenarios, `p10`, `p90`, `n_violating`, objective
`details`, `final` = every observed quantity at the last report time, as a scenario mean, and
`range` = its smallest and largest value over all report times and scenarios),
`top` (five; `best` and `top` are feasible candidates only, the others are in `candidates.json`),
`best_minus_second` and `gain_over_baseline` (paired differences over the common
scenarios: mean and `se`), `baseline` (as `best`, with `feasible`: a current configuration that breaks
a constraint is reported as such), `refused`, `objective_errors`, `n_attempts` (this run),
`n_attempts_total` and `member_s_total` (all runs of the folder). `candidates.json` holds every
candidate with its members (value, violations). A
member is named after its realization (`m<hash>`). Observe the quantities the question asks for (a
sweep efficiency, a pressure) so that they appear in `final`.

## Rules

- Spend the budget in stages: a coarse grid over the whole decision range, then a finer grid around
  the best, run in the same study folder with the new decision values (keep the coarse best among
  them) and the same `seed_root`, `parameters` and `n_scenarios`: the scenarios are the same draws,
  members already simulated (the baseline among them) are reused, and the summary ranks all current
  candidates together. Count only the new members against the budget (`n_attempts`; `estimate`
  counts all). Each run rewrites `candidates.json` and `optimize_summary.json` for its own decision
  values: keep the printed summary of a stage you need later.
- A winner is resolved only when `best_minus_second.mean` exceeds about twice its `se`; otherwise
  report the top candidates as a tie, or run the top few again with more scenarios. With one
  scenario (deterministic) there is no `se`: differences below about 1e-4 of the objective are
  within the solver tolerance and a tie.
- With fewer scenarios than supplied realizations the mean is an estimate of the expectation over
  all of them (its `se` says how good); say so, and check the top few on more scenarios when the
  budget allows. The best of many such means is biased upward (it was picked for being high): its
  value on fresh scenarios is the unbiased one.
- A best candidate on the edge of the grid means the optimum may lie beyond it: extend the grid
  within the declared bounds, or say that the bound is active.
- A constraint is checked at the report times only: a quantity that changes between them (a rate,
  a pressure) needs report times as fine as the limit is meant (the adapter docstring says which
  quantities are averages and over what).
- Declared limits (BHP caps, rate bounds, spacing bounds) are never relaxed to gain objective; the
  adapter refuses candidates outside them. Report candidates held at a cap (Johansen:
  `injected_fraction` below 0.999) and constraint violations.
- Never compute the objective outside the tool (no own scripts over member files): change
  `design.objective` and `run` again; members whose simulation is unchanged are reused.
