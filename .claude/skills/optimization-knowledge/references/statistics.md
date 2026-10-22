# Statistics for optimization under uncertainty

Notation: J_c,i is the objective of candidate c on scenario i, i = 1..n. The same n scenario draws
(common random numbers) serve every candidate and the baseline [published: Law 2015].

## Estimates per candidate
- Mean J̄_c = (1/n) Σ_i J_c,i; s_c = standard deviation across scenarios; standard error SE_c = s_c
  / sqrt(n) [identity].
- Relative precision SE_c / J̄_c = CV / sqrt(n), with CV = s_c / J̄_c the coefficient of variation
  across scenarios [identity]:

| CV across scenarios | n = 5 | n = 10 | n = 20 | n = 50 | n = 100 |
|---|---|---|---|---|---|
| 0.1 | 4.5 % | 3.2 % | 2.2 % | 1.4 % | 1.0 % [identity] |
| 0.2 | 8.9 % | 6.3 % | 4.5 % | 2.8 % | 2.0 % [identity] |
| 0.5 | 22 % | 16 % | 11 % | 7.1 % | 5.0 % [identity] |

Halving a standard error costs four times the scenarios [identity]. The table is for one
candidate's mean; paired differences need far fewer [published: Law 2015].
- Percentiles: with n ≤ 20, P10 and P90 rest on the two or three most extreme values (with nearest
  rank, ceil(p·n), P10 is the minimum at n ≤ 10 and P90 the maximum at n ≤ 9; with linear
  interpolation both lie between the two most extreme values at n ≤ 10) [identity], so they carry
  little precision [practice]; the sample size below which the median and range replace them is
  the percentile rule of `reservoir-simulation-knowledge`. P10 here is the 10th percentile
  (statistical convention, 10 % of scenarios are worse); the industry convention is reversed (P10
  the optimistic case) [identity]: say which one is used [practice].

## Paired differences (common random numbers)
- d_i = J_a,i − J_b,i on the common scenarios; d̄ = mean of d_i; SE_d = s_d / sqrt(n) [identity].
- Var(J_a − J_b) = Var(J_a) + Var(J_b) − 2 Cov(J_a, J_b) [identity]: on common scenarios the
  covariance is positive (the same geology moves both candidates), so SE_d is smaller than the
  unpaired standard error [published: Law 2015]; the saving is the measured ratio sqrt(s_a² + s_b²)
  / s_d, report it. Candidates on different scenario subsets (after failures) lose the pairing and
  are compared on the common subset only [practice].
- Two candidates or designs with no common draws (independent ensembles) are compared unpaired:
  d̄ = J̄_a − J̄_b, SE_d = sqrt(SE_a² + SE_b²), and t of the resolution test below at the smaller of
  the two n, which is conservative because the Welch degrees of freedom are at least
  min(n_a, n_b) − 1 [identity].
- Resolution test, the one t for the winner, the stage stop, the flat optimum and the worth of a
  search: |d̄| > t · SE_d with t = 2 for n ≥ 20 (about 95 %) [practice]; t = 2.3 at n = 10 and 2.8
  at n = 5 (Student t, 97.5 % quantile, n − 1 degrees of freedom) [identity], and |d̄| above the
  smallest worthwhile gain [practice].
- The runner-up margin after picking the top two of m candidates is itself optimistic (both were
  selected on the same draws) [identity]; the margin on fresh scenarios or on the full ensemble is
  the one to report [practice].
- Deterministic objective (n = 1): no standard error; differences below the simulator's convergence
  tolerance (1e-4 relative by default) [provisional] are ties. A cumulative or NPV integrated from
  rates at the report times (rather than accumulated by the simulator every time step) carries a
  discretization error of the order of the rate change over one interval: a yearly grid over 30
  years with a rate halving over the horizon gives about 1 % with a rectangle rule [identity]; it is
  common to all candidates on the same grid, so it shifts levels more than differences [practice].

## Selection bias of the sampled best (optimizer's curse)
- Picking the largest of m sampled means selects noise with the signal
  [published: Smith and Winkler 2006]. With equal true values and independent noise of standard
  error SE, the expected overshoot of the best is SE × E[max of m standard normals] [identity]:

| m candidates | 2 | 3 | 5 | 10 | 20 | 50 | 100 |
|---|---|---|---|---|---|---|---|
| overshoot / SE | 0.56 | 0.85 | 1.16 | 1.54 | 1.87 | 2.25 | 2.51 [identity] |

- This is the worst case (a flat true surface); when the best truly stands out by several SE the
  bias shrinks [published: Smith and Winkler 2006]. The unbiased estimate is the best candidate's
  mean on fresh scenarios or on the full ensemble [identity]; report the search value and the fresh
  value side by side [practice].

## Risk measures (objective maximized)
- CVaR_α (lower tail): the mean of the worst α·n scenario values [identity], α = 0.1 to 0.2
  [practice]. Rockafellar-Uryasev form: CVaR_α(J) = max_t { t − (1/α) E[(t − J)^+] }; it is concave
  in J and keeps a linear program linear [published: Rockafellar and Uryasev 2000].
- Sample size: α·n values are averaged; at α = 0.1 and n = 10 the CVaR is the single worst scenario
  [identity], so n ≥ 50 is needed to average 5 values [provisional]; its standard error depends on
  the lower tail: about 1.9 times that of the mean at α = 0.1 for normal values, more for a long
  lower tail and less for a short one [identity]; estimate it by a bootstrap over the scenarios
  [practice].
- Mean-variance J̄ − λ s: λ is a declared input, fixed before the search [practice].

## Chance constraints
- "The limit holds in at least a share p of scenarios" (p = 0.9) [practice]: V = violations over n
  scenarios, a failed run counted as one; accept when V ≤ round((1 − p) n − sqrt(n p (1 − p))), one
  binomial standard deviation of margin for sampling error (a convention; state it) [provisional]:
  n = 20 → 1, n = 50 → 3, n = 200 → 16 [identity].
- A scenario satisfies a limit when its maximum over the masked region (or well) and all report
  times is below the limit [identity].

## Gain, regret and reference magnitudes
- Gain = d̄ of (best − baseline) on common scenarios, with SE_d; relative gain = d̄ /
  |J̄_baseline| [identity].
- Normalized regret R = (J* − J_found) / (J* − J_baseline): J* the reference optimum
  (enumeration, clairvoyant on a twin's truth); 0 optimal, 1 no better than the baseline, above 1
  worse [identity].
- When compared strategies may violate a limit, score each by the objective earned up to the first
  report time at which the limit is exceeded by more than a declared numerical tolerance (a
  fraction of a bar on a pressure limit); report the uncapped value beside it [provisional].
- Published control gains over a reactive baseline (shut-in at the economic water cut): +6.7 to
  +8.7 % NPV with closed-loop control on a 12-well channelized waterflood (Jansen et al. 2009,
  SPE-119098-MS); +9.5 % with robust optimization over 100 realizations, and +5.9 % over the average
  of the 100 nominal strategies, with much smaller variance (van Essen et al. 2009); +7 % on the
  OLYMPUS benchmark, where an engineered initial placement was beaten by +660 % (Silva et al. 2020,
  Computational Geosciences 24:1943-1958); joint placement-and-control search gained up to 20 %
  over sequential at about 10x the evaluations (Bellout et al. 2012, Computational Geosciences
  16:1061-1079)
  [published: Jansen et al. 2009; van Essen et al. 2009; Silva et al. 2020; Bellout et al. 2012].
