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
| `feasible_share` | share of a candidate's scenarios that must run and keep every constraint (default 1), with no sampling margin (Rules: a chance constraint) |
| `baseline` | decisions of the current configuration (default `{}`: the adapter's defaults) |

`parameters` may be `[]` (one deterministic scenario). A decision key cannot also be a parameter
target. `estimate` checks the spec before anything runs: unknown keys, the objective's parameters
and the quantities it reads, the adapter's rules (`n_refused` and the first reasons: bounds, columns
near faults, the UNISIM BHP limits, not the Johansen cap: Rules) and the simulation count
`(accepted candidates + 1) x n_scenarios`.

## Objectives (computed per member; the adapter docstring lists its quantities)

| `name` | Parameters | Value |
|---|---|---|
| `final` | `terms` `{"<well>:<quantity>": weight}` | weighted sum at the last report time: cumulative masses and in-place quantities (Johansen `INJ:co2_injected_kg` and `INJ:co2_mass_fault_columns_kg`; CO2-WAG `FIELD:co2_stored_t`); weights also scale units (1e-9: kg to Mt) |
| `cumulative` | `terms` as above | weighted time integrals of rates over the report times; weights carry the sign of the rates as the adapter reports them (open-DARTS producer rates, Brugge proxy: negative; Eclipse vectors, Egg WOPR: positive) |
| `heat_npv` (doublet adapter) | prices, discount rate, costs (defaults: Willems et al. 2017; docstring) | net present value in million euro over the report times, with CAPEX, heat, pump, OPEX and lifetime as details |
| `lcoe` (EGS adapter) | `market` (`"EU"` default, `"US"`) | levelized cost of electricity in EUR/MWh, NOAK, minimized (`references/egs.md`) |

Every quantity named in `terms` or `constraints` must be in `observations` (wells x quantities).
`heat_npv` needs `INJ`, `PRD` x `BHP`, `BHT`. An objective over time (NPV, cumulatives) is
integrated over the report times, so it is only as good as its report grid: the knowledge skill's
rule, one grid for all candidates.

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
(decisions, `mean`, `se` = standard error over the scenarios, `p10` and `p90` = linear
interpolation between the member values at any `n_scenarios`, with no median, minimum or maximum
of the objective, `n_ok`, `n_violating`, objective `details`, `final` = every observed quantity at
the last report time, as a scenario mean, and `range` = its smallest and largest value over all
report times and scenarios),
`top` (five; `best` and `top` are feasible candidates only, the others are in `candidates.json`),
`best_minus_second` and `gain_over_baseline` (paired differences over the common
scenarios: mean and `se`), `baseline` (as `best`, with `feasible`: a current configuration that breaks
a constraint is reported as such), `refused`, `objective_errors`, `n_attempts` (this run),
`n_attempts_total` and `member_s_total` (all runs of the folder); `n_failed` counts members that
failed after their retries, so a crash retried successfully (a GPU member rerun on CPU) shows only
as `n_attempts_total` above `n_members` and in `journal.jsonl`. `candidates.json` holds every
candidate with its members (value, violations, `final`, and `range` over the member's report
times). A member is named after its realization (`m<hash>`). Observe the quantities the question
asks for (a sweep efficiency, a pressure) so that they appear in `final`. `sense` is `max`, or `min`
for a minimized objective (`lcoe`): candidates then rank lowest first, and `best_minus_second` and
`gain_over_baseline` are reductions, positive when the best is lower.

## Rules

- Stages in one study folder: a coarse grid over the whole decision range, then a finer grid around
  the best, run in the same folder with the new decision values (keep the coarse best among them)
  and the same `seed_root`, `parameters` and `n_scenarios`: the scenarios are the same draws,
  members already simulated (the baseline among them) are reused while the code and inputs are
  unchanged (an edit of a Python source reruns them), and the summary ranks all current
  candidates together. Count only the new members against the budget (`n_attempts`; `estimate`
  counts all). Each run rewrites `candidates.json` and `optimize_summary.json` for its own decision
  values: keep the printed summary of a stage you need later.
- The verdict comes from `best_minus_second` (`mean`, `se`) and `top` as the knowledge skill says;
  with one scenario (deterministic) there is no `se`, and the deterministic tie tolerance and the
  smallest worthwhile gain of the knowledge skill decide. Where the knowledge skill asks for the
  median and range of the best instead of P10 and P90, take them from the member values (`value`)
  of that candidate in `candidates.json`; the summary has neither.
- A constraint is checked at the report times only (the adapter docstring says which quantities
  are averages and over what); how fine they must be is the report-grid rule that the knowledge
  skill points to.
- `feasible_share` has no sampling margin: a candidate is feasible when its failed or violating
  scenarios, V = `n_scenarios` - `n_ok` + `n_violating` of the candidate (`n_violating` counts
  members that ran), are at most (1 - `feasible_share`) x `n_scenarios` (at 0.9: 2 of 20, 5 of 50).
  For a chance constraint at share p, take the largest V the knowledge skill accepts at p and
  `n_scenarios`, and set `feasible_share` = 1 - V / `n_scenarios` (p = 0.9: 1 at 10 scenarios, 0.95
  at 20, 0.94 at 50), exactly or rounded down by less than 1 / `n_scenarios`: the tool tests
  `n_ok` - `n_violating` >= `feasible_share` x `n_scenarios`, so a share rounded up accepts one
  violation fewer (at 30 scenarios and V = 1: 0.966, while 0.967 accepts no violation).
- Declared limits (BHP caps, spacing bounds) are never relaxed. The adapter refuses candidates
  outside the doublet spacing bounds or the UNISIM BHP limits before they are simulated
  (`n_refused`, `refused`). The Johansen cap, 90 % of the fracture pressure at the top
  perforation, depends on the injector column and is checked when a member is built: a `bhp_max`
  above it fails every member of the candidate after the retries (`n_failed`), so the candidate
  is infeasible, not refused. `n_violating` counts the members of a candidate that break a
  constraint. Members held at a cap break none and the summary does not count them: observe the
  quantity that shows them (Johansen: `INJ:injected_fraction`, which the adapter keeps within 1e-4
  of 1 while no limit acts) and apply the delivered-mass gate of `reservoir-simulation-knowledge`
  to its minimum over the report times: the lower end of `range` of `best` and `baseline`, and for
  each candidate the lower end of `range` of each of its members in `candidates.json` (the
  fraction is cumulative from time zero, so an early cap fades from `final`). Do not bound that
  quantity in `constraints`: a held candidate is feasible.
- Never compute the objective outside the tool (no own scripts over member files): change
  `design.objective` and `run` again; members whose simulation is unchanged are reused.
