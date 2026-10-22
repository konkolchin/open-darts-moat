---
name: optimization-knowledge
description: Software-agnostic knowledge for optimizing well placement and well controls under geological uncertainty on reservoir simulators (CO2 storage, geothermal doublets, hydrogen storage, EOR), covering problem formulation, robust objectives, search strategies and their cost, the statistics of picking a winner, feasibility, baseline and regret, budget and reporting; read it before designing, running or judging such a study, then execute with the tooling skill.
---

# Optimization under uncertainty knowledge

This file holds what is true of placement and control optimization regardless of software; running a
study on open-DARTS is the job of the tooling skill `optimization-open-darts`.
Labels: [identity], [published: ...], [practice], [local: ...], [provisional] mark the status of
each rule (AGENTS.md of open-darts, Knowledge and tooling skills).

## Core concepts
- A problem is an objective computed from simulated quantities over a horizon (cumulative or stored
  mass, recovery, heat, NPV with declared prices and discount rate), decisions with declared bounds,
  a scenario set carrying the uncertainty (geological realizations or parameter draws), constraints,
  a report grid and a budget [identity], all fixed before the first search run [practice].
- Constraints are of three kinds: model rules checked before simulation (spacing, distance to faults
  or the grid edge, decision bounds) refuse a candidate; limits on observed quantities checked at
  report times (pressure caps, rate or water-cut limits, mass at a fault) make it infeasible; a
  limit the simulator enforces itself (a BHP cap throttling the rate) violates nothing, it lowers
  the objective and marks the candidate as held at the cap [practice].
- Integral objectives (cumulatives, NPV) and limits are known at the report times only [identity];
  the report grid is part of the problem and identical for all candidates [practice].
- The robust objective is the expectation over scenarios [published: van Essen et al. 2009],
  estimated by the mean over the same draws for every candidate (common random numbers), so
  differences are paired and most scenario noise cancels [published: Law 2015]; risk-aware forms
  are P10 and CVaR (mean of the worst 10 to 20 % of scenarios) [practice]; a chance constraint asks
  a limit to hold in a declared share of scenarios, typically 90 % [practice]:
  `references/statistics.md`.
- Search strategies by cost: enumeration over levels, then refinement around the best;
  derivative-free local or population search; gradients (adjoint, or ensemble gradients without
  one); surrogate-assisted search, where a regression or reduced-fidelity model proposes and the
  simulator confirms [practice]. Cost is candidates x scenarios [identity]:
  `references/strategies.md`.
- The baseline (current or benchmark configuration) runs on the same scenarios and the gain is the
  paired difference to it [practice]; with a reference optimum (enumeration, a clairvoyant optimum
  on a twin's truth) the normalized regret (reference - found) / (reference - baseline) scores the
  search: 0 is optimal, 1 is no better than the baseline [identity].
- A mean over n scenarios has standard error s/sqrt(n) [identity]; the best of many sampled means
  is biased upward because it was picked for being high (the optimizer's curse)
  [published: Smith and Winkler 2006]; candidates closer than the resolution are a tie [practice].
- Published magnitudes: robust control optimization gains about 7 to 10 % NPV over a reactive
  baseline and about 6 % over the average nominal (one-scenario) optimum in waterflooding
  benchmarks, with a smaller spread than the nominal strategies
  [published: van Essen et al. 2009; Silva et al. 2020]; placement and development decisions gain
  tens of percent or more over a weak initial plan [published: Silva et al. 2020].

## Decision rules
- Before the first simulation write the problem down: objective (formula, units, maximized),
  decisions with bounds, scenario count and source, each limit with its value and check point,
  horizon, report grid, budget, and the smallest gain worth acting on (1 to 2 % of the baseline
  objective by default [provisional]): differences below that gain are ties whatever their
  standard error [practice].
- Report grid and horizon: the report-grid rule of `reservoir-simulation-knowledge`, with its
  finer grid where a limit on a quantity that varies within a report interval (rate, pressure) is
  checked, one grid for all candidates; an integral objective carries the discretization error of
  `references/statistics.md`; when the objective or a limit can still change after operations end
  (post-injection migration, late breakthrough), a few longer runs settle the horizon before the
  search [practice].
- Every candidate and the baseline run on the same scenario draws [published: Law 2015]; a mean
  over fewer scenarios than the ensemble holds estimates the ensemble expectation and is named so;
  the top candidates are verified on more scenarios or on the full ensemble [practice].
- Use the mean for a risk-neutral decision [identity], CVaR at 10 to 20 % or P10 when a bad outcome
  costs more than its share (containment, a cap) [practice]; a P10 objective needs the sample size
  `reservoir-simulation-knowledge` sets for a percentile one acts on, CVaR at 10 % at least 50
  scenarios (5 values averaged) and a 90 % chance constraint at least 20, better 50 [provisional].
- Enumerate when (candidates + 1) x scenarios x run time fits the budget [practice] (one well, or
  up to 3 decisions with up to 10 levels each [provisional]); then refine around the top 3 to 5
  [provisional] within the declared bounds, reusing finished runs; stop a stage whose gain is below
  t standard errors of the paired difference (t of the resolution test below) or below the physical
  resolution (one cell, one settable rate step) [practice].
- Choose other strategies by `references/strategies.md`: gradients only for continuous controls
  [published: Jansen 2011] and after a gradient check (angle to finite differences below 5 degrees
  [provisional]); population search for integer or discontinuous decisions
  [published: Onwunalu and Durlofsky 2010]; a surrogate only on an initial design of about 10 runs
  per decision variable [published: Loeppky et al. 2009], with its hold-out error reported and
  every proposal re-simulated [practice].
- Resolution test: declare a winner only when the paired difference to the runner-up exceeds t
  standard errors of that difference, t the Student quantile of `references/statistics.md` for the
  number of scenarios (it grows as they get fewer), and the smallest worthwhile gain
  (deterministic: differences below the simulator's convergence tolerance, 1e-4 relative by default
  [provisional], are ties); otherwise report a tie and re-run the top set on more scenarios
  [practice].
- Never relax a declared limit (pressure cap, rate bound, spacing, distance to a fault) or change an
  objective weight to gain objective; a best on the edge of the searched range means extend within
  the bounds or state that the bound is active [practice]; when strategies that may violate a limit
  are compared, count only the objective earned before the first violation beyond a declared
  tolerance [provisional].
- Test the problem before searching: a limit that never binds inside the bounds and an objective
  monotone in a rate make the answer the upper bound (a throttle, not a search) [identity]; when a
  3-level rate scan shows the far-field pressure rise proportional to rate within 10 % [provisional]
  and a two-well run shows it additive, rates under a pressure limit are a small linear program
  on (wells + 1) x scenarios step-response runs [identity], re-simulated once; a decision deserves
  a search only when the best beats the baseline by more than t standard errors and the smallest
  worthwhile gain [practice].
- Budget: (candidates + 1) x scenarios per stage plus retries [identity]; keep 20 to 30 %
  [provisional] for verifying the top candidates on more scenarios or the full ensemble; state the
  share of the decision space covered [practice].

## Checks and pitfalls
- The objective is computed by the tooling from simulated outputs with one declared formula, never
  by hand from per-run output files; a surrogate or proxy value is never a result [practice].
- Optimizer's curse: the sampled best overstates its objective by up to 1.2 to 2.5 standard errors
  when 5 to 100 candidates of similar true value are compared; the unbiased value is the one on
  fresh scenarios [identity]; report both [practice].
- Flat optimum: several candidates within t standard errors of the best (deterministic: within the
  smallest worthwhile gain) are unresolved at this budget; report the set and what else separates it
  (cost, risk, operability) [practice].
- Candidates held at a cap are feasible but deliver less; count them, and when most are throttled
  the limit is the result, not the decision [practice].
- A violation between report times is invisible [identity]; interval averages and instantaneous
  values are different quantities and are not mixed in one limit [practice].
- Units and sign: some simulators report production rates as negative and cumulatives carry that
  sign; state units (m3, kg, Mt, currency) and never relabel them [practice]; P10 and P90 over few
  scenarios rest on the most extreme values [identity] (`references/statistics.md`), so below the
  sample size of `reservoir-simulation-knowledge` for percentiles the median and range replace them.
- A failed run is a violation of its candidate, never silently dropped; failures correlated with a
  decision (high rates fail more often) bias the ranking, so compare candidates on common scenarios
  only [practice].
- One-at-a-time sweeps find conditional optima: a placement optimum holds for the controls it ran
  with and a control optimum for its locations [identity]; say so, or run a joint search
  [practice], which cost about 10x a sequential one and gained up to 20 % in the published case
  [published: Bellout et al. 2012].
- A one-scenario optimum is nominal and loses to the robust one in mean and in spread on the
  ensemble [published: van Essen et al. 2009]; optimize only on a scenario set that passed its own
  checks (prior predictive checks, assimilation gates): a collapsed posterior overstates confidence
  and narrows the search [practice].
- A gain beyond the published magnitudes (a control gain well above 10 % over a sensible reactive
  baseline) is checked for a relaxed limit, an infeasible or mis-set baseline and an objective or
  unit error before it is claimed [practice].

## Reporting
- The problem: objective with units and sign, decisions with bounds, scenarios (count, source), each
  limit with its value and check point, horizon, report grid, the smallest worthwhile
  gain [practice].
- The best decisions with the objective's mean, standard error and spread over scenarios (P10/P90,
  or the median and range below the sample size of `reservoir-simulation-knowledge`); the top
  candidates; the paired margin to the runner-up with its standard error and the verdict: resolved
  or tie [practice].
- The baseline on the same scenarios, its feasibility, the paired gain with its standard error, the
  regret against a reference when one exists [practice].
- Feasibility counts: refused, infeasible, failed and held-at-cap candidates; active bounds; any
  violation by the best [practice].
- The quantities the question asks for (pressures, sweep, stored mass, breakthrough time) for best
  and baseline, at the end and as a range over time [practice].
- The budget: simulations run (retries included), stages and the share of the decision space
  covered, wall time, what was not searched [practice].

## References
- van Essen, Zandvliet, Van den Hof, Bosgra, Jansen (2009). Robust waterflooding optimization of
  multiple geological scenarios. SPE Journal 14(1):202-210.
- Rockafellar, Uryasev (2000). Optimization of conditional value-at-risk. Journal of Risk
  2(3):21-41.
- Smith, Winkler (2006). The optimizer's curse: skepticism and postdecision surprise in decision
  analysis. Management Science 52(3):311-322.
- Law (2015). Simulation Modeling and Analysis, 5th ed., McGraw-Hill: common random numbers, paired
  comparisons, selecting the best.
- Fonseca, Chen, Jansen, Reynolds (2017). A stochastic simplex approximate gradient (StoSAG) for
  optimization under uncertainty. Int. J. Numer. Meth. Eng. 109(13):1756-1776.
- Jansen (2011). Adjoint-based optimization of multi-phase flow through porous media: a review.
  Computers & Fluids 46(1):40-51.
- Onwunalu, Durlofsky (2010). Application of a particle swarm optimization algorithm for determining
  optimum well location and type. Computational Geosciences 14(1):183-198.
- Jones, Schonlau, Welch (1998). Efficient global optimization of expensive black-box functions.
  Journal of Global Optimization 13(4):455-492.
- Onwunalu (2010). Optimization of field development using particle swarm optimization and new
  well pattern descriptions. PhD thesis, Stanford University.
- Silva, Cardoso, Oliveira, de Moraes (2020). Stochastic optimization strategies applied to the
  OLYMPUS benchmark. Computational Geosciences 24(6):1943-1958.
- Silva, Bellout, Giuliani, Camponogara, Pavlov (2022). Derivative-free trust region optimization
  for robust well control under geological uncertainty. Computational Geosciences 26:329-349.
- Fonseca, Della Rossa, Emerick, Hanea, Jansen (2020). Introduction to the special issue: overview
  of OLYMPUS Optimization Benchmark Challenge. Computational Geosciences 24(6):1933-1941.
- Fonseca, Kahrobaei, van Gastel, Leeuwenburgh, Jansen (2015). Quantification of the impact of
  ensemble size on the quality of an ensemble gradient using principles of hypothesis testing. SPE
  Reservoir Simulation Symposium, Houston, SPE-173236-MS.
- Evensen, Oliver, Hanea (2026). Ensemble History Matching: Conditioning Reservoir Models on Dynamic
  Data. Springer (open access).
- Loeppky, Sacks, Welch (2009). Choosing the sample size of a computer experiment: a practical
  guide. Technometrics 51(4):366-376.
- Tang, Durlofsky (2022). Use of low-fidelity models with machine-learning error correction for
  well placement optimization. Computational Geosciences 26(5):1189-1206.
- Aliyev, Durlofsky (2017). Multilevel field development optimization under uncertainty using a
  sequence of upscaled models. Mathematical Geosciences 49(3):307-339.
- Bellout, Echeverría Ciaurri, Durlofsky, Foss, Kleppe (2012). Joint optimization of oil well
  placement and controls. Computational Geosciences 16(4):1061-1079.
- Wang, Echeverría Ciaurri, Durlofsky, Cominelli (2012). Optimal well placement under uncertainty
  using a retrospective optimization framework. SPE Journal 17(1):112-121.
- Jansen, Douma, Brouwer, Van den Hof, Bosgra, Heemink (2009). Closed-loop reservoir management.
  SPE Reservoir Simulation Symposium, The Woodlands, SPE-119098-MS.
