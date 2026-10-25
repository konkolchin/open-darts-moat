# optimization-open-darts

- 0.4 (2026-10-24): `references/egs.md` for EGS doublets (`workflows.adapters.egs`, fevro): keys,
  site cards, one stage per fluid, baseline, the minimized `lcoe`, the injector cap, refusals and
  failures, what the adapter does not compute, compute, a `study.json`; grid.md: `lcoe` and
  `sense` (min ranks lowest first, gains are reductions); `geothermal-knowledge` named for EGS
  design; from the EGS agent runs: refine on the levels the question allows, report counts and
  failures from the summary files (a crash retried on CPU shows only in `n_attempts_total`), one
  study at a time beside a local LLM, never stop the shared MPS daemon.
- 0.3 (2026-10-15): `feasible_share` has no sampling margin, and grid.md maps a chance constraint
  of the knowledge skill to it; members held at a cap are not counted by the summary, the agent
  counts them from the members' `range` in `candidates.json` (the delivered-mass gate on the
  minimum over the report times, not on `final`); the exhaustive summary has no top list (it gives
  the best cell and the baseline with its regret), the top five come from `candidates.json`.
  `feasible_share` is set exactly or rounded down: rounded up, it accepts one violation fewer.
  Reuse of simulated members holds while the code and inputs are unchanged.
  Report grid and deterministic tie point to the knowledge skill instead of restating them;
  `p10`/`p90` interpolated at any `n_scenarios`, the median and range from `candidates.json`.
  The last report-grid restatements (exhaustive placement, constraints between report times)
  replaced by the tool's behaviour and a pointer to the rule.
  Exhaustive `n_candidates`, `producers`, `parameters: []`; a Johansen `bhp_max` above the cap
  fails members (not refused); retries in the budget; `final` not integrated; no `requirements.txt`.
  A deterministic verdict needs the smallest worthwhile gain of the knowledge skill as well as its
  tie tolerance.
- 0.2 (2026-10-14): tooling only: formulation, winner statistics, the optimizer's curse and the
  budget rules moved to `optimization-knowledge`; the references map the formulation to keys.
- 0.1: the first version, with knowledge and tooling mixed (git history).
