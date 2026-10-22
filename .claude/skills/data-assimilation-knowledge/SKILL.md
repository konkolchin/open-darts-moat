---
name: data-assimilation-knowledge
description: Software-agnostic knowledge of data assimilation for reservoir models (Bayesian framing, ensemble smoothers and inflation schedules, ensemble size and localization, observation-error models, identifiability, hold-out gates, collapse and overfitting signatures, twin experiments, joint well and seismic data, when gradient methods pay), to read before designing, running or judging any history match or calibration, whatever the simulator or tool.
---

# Data assimilation knowledge

This file holds what is true of history matching regardless of software (equations in
`references/ensemble-update-equations.md`, tables in `references/gates-twins-methods.md`); how to
run it on open-DARTS, with its commands and settings, is in the tooling skill
`history-matching-open-darts`.

Labels: [identity], [published: ...], [practice], [local: ...], [provisional] mark the status of
each rule (AGENTS.md of open-darts, Knowledge and tooling skills).

## Core concepts

- Bayes: posterior ∝ prior × likelihood [identity]. The product of a history match is a sample of
  models whose forecasts carry calibrated uncertainty, not one matched model
  [published: Oliver 2008]; parameters that trade off (permeability-thickness and aquifer support,
  porosity and compressibility) leave the posterior wide along those directions [identity], and a
  good data match does not imply an unbiased forecast [practice].
- Ensemble smoothers update static parameters with the sample cross-covariance between parameters
  and predicted data; the update is exact only for a linear forward model and a Gaussian prior
  [identity], so parameters are updated in Gaussian space (log-permeability, log-multipliers, normal
  scores) [published: Emerick 2025] and every member is re-run from time zero after each update
  [identity]. Bounds are enforced by truncation at physical limits with the clipped fraction
  reported [published: Emerick 2025], or by a bounded transform, which interacts badly with large
  inflation factors [practice].
- ES-MDA applies that update N_a times with the observation-error covariance inflated by α_k,
  Σ 1/α_k = 1 (equal factors α_k = N_a, or decreasing with a large first factor); cost
  (N_a + 1)·N_e forwards including the posterior wave [identity]; the step count cannot be extended
  afterwards, so an insufficient match restarts from the prior with a new schedule
  [published: Emerick 2025].
- An iterative smoother (Levenberg-Marquardt form) minimizes the same objective with a damping
  parameter, needs no step count in advance and rejects an iteration whose objective rises
  [published: Chen 2013]; at 4-16 steps neither method is shown superior [published: Oliver 2021],
  and neither samples the exact posterior of a nonlinear problem [published: Emerick 2013b].
- With N_e members the update has at most N_e − 1 degrees of freedom, and the sample correlation
  between two unrelated quantities has standard deviation about 1/√N_e (0.1 at N_e = 100)
  [identity]: spurious correlations update parameters the data do not sense and drain variance, and
  no data misfit can detect it [published: Emerick 2025]. Localization and data reduction are the
  remedies; inflating the posterior spread afterwards hides the problem [practice].
- Localization confines the update: distance-based (Gaspari-Cohn taper on the gain) when data and
  parameters have positions [published: Gaspari 1999]; correlation-based (keep the gain entries
  whose |correlation| exceeds the sampling-noise level) when distance has no meaning: scalars,
  pressures of a lone injector, compressed or feature data [published: Luo 2018].
- Observation error σ = max(absolute floor, relative share × |d|), set above gauge accuracy to
  absorb model error and neglected correlation [published: Emerick 2025]; a diagonal covariance
  assumes independent errors, which allocated rates, cumulative totals, smoothed series and seismic
  maps violate [practice].
- Identifiability: data constrain only the directions the forward model is sensitive to [identity].
  A well under pressure control yields rates as data and a rate-controlled well yields pressure; the
  control itself is never a datum [practice]. Sensitivity to a single cell fades with distance from
  the wells, so far-field cells keep the prior, which is correct, not a failure [practice]; pressure
  transients are non-local (radius of investigation about 2√(ηt): kilometres within a year at 10 mD
  in brine-filled rock) [identity], so a purely spatial taper is questionable for pressure
  interference [published: Evensen 2022].

## Decision rules

- Ensemble size, for well data, maps or both: 200 whenever correlation-based localization is used
  [published: Evensen 2026]; otherwise 100 for scalar or reduced parameterizations, 200 for
  gridblock fields and whenever posterior uncertainty is the deliverable, never below 50 for fields
  [provisional]. Test adequacy by doubling N_e: the posterior statistics (parameter mean and
  spread, the forecast band) must move less than their seed-to-seed scatter at the original size
  [practice]; a result from a smaller ensemble is reported as below this rule [practice]. Skip
  localization only when N_e exceeds about 3× the number of parameters [provisional].
- Steps: 4 with Σ 1/α_k = 1 (equal 4, 4, 4, 4 [published: Emerick 2025], or geometric with the last
  factor about 1.5 and the first from the discrepancy principle [published: Emerick 2019]); go to 8
  when the training misfit is still above 4 after 4 steps; on the second restart for more steps,
  switch to an iterative smoother [provisional].
- Localization radius on gridded parameters: prior correlation range plus the drainage radius of the
  datum, at least the injector-producer spacing; a too-small radius harms more than a too-large one
  [published: Emerick 2025], but a radius wider than the anomaly localizes nothing inside it
  [identity], so sweep the Gaspari-Cohn half-width c = 1, 2 and 4 prior ranges (cut-off 2c) and
  use a separate, shorter vertical range in 3D [provisional]. A channelized prior has no variogram
  range: use at least the well spacing [practice].
- Correlation-based localization: keep gain entries with |correlation| above about 3/√N_e (0.21 at
  N_e = 200) [published: Evensen 2026], or above the noise level estimated by shuffling members
  [published: Emerick 2025]; it also removes true weak signal [published: Emerick 2025], so it
  needs the ensemble size the rule above sets for it.
- Noise is declared before the run and never tuned to pass a gate [practice]: oil rates 5-10 %,
  water rates and water cut 10-15 %, gas-oil ratio 15-20 %, each with an absolute floor (10 m³/d for
  rates, 0.01 for ratios); flowing pressure 5-10 bar; static pressure 1-5 bar
  [published: Emerick 2025]; temperature from sensor accuracy plus a representativeness term
  [practice]. Data with correlated errors: thin them to the correlation length, or push noise
  realizations through the same reduction to get each reduced datum's σ, or whiten with the full
  covariance [practice].
- Data volume: about 10-40 values per well and quantity, totals and ratios preferred, N_d of 10² to
  10³ for well data [provisional]; drop data with zero ensemble variance [practice]; a datum with
  |d − ensemble mean| > 3(σ_d + ensemble std) is flagged as a possible model deficiency before it is
  dropped or its σ inflated [published: Emerick 2025].
- Prior adequacy before any update: predict the data to be assimilated with every prior member, the
  observation noise added to the predictions [published: Scheidt 2018]; per data type, at least 90 %
  of the observations lie inside the P2.5-P97.5 band of these predictions (about 5 % fall outside
  by chance, whatever the number of data [identity]) with no systematic sign of the misses
  [provisional], and the robust Mahalanobis distance of the data stays below the χ² quantile at
  97.5 % [published: Yin 2020] (`references/ensemble-update-equations.md`). The coverage decides
  only from about 20 independent values of a data type, the minimum of the held-out coverage
  [provisional]: at 3 values one miss refutes, which an adequate prior gives with probability
  1 − 0.95³ = 14 % [identity]; a smaller data type is judged by its Mahalanobis distance alone, or
  pooled with other data types for the coverage [provisional]. Coverage alone is not enough, since
  widening any one parameter buys it [published: Alfonzo 2019]. A refuted prior is widened or
  re-parameterized, never assimilated and never rescued by a larger σ [practice].
- Information before any update: whether data can inform the ensemble is a joint property, so count
  the directions of the noise-whitened prior-predictive spread (the members' predicted-data
  anomalies over σ, scaled by 1/√(N_e − 1), whitened with the full error covariance when errors are
  correlated) whose squared singular value s² exceeds 1, and sum the degrees of freedom for signal
  DFS = Σ s²/(1 + s²), the number of directions a linear-Gaussian update constrains (each keeps
  1/(1 + s²) of its variance), without a threshold [identity]. Several individually weak data can
  add up to such a direction (n data that move together, each at a fraction f of its noise and with
  independent errors, give n f²; errors correlated at ρ give n f²/(1 + (n − 1)ρ)), so never require
  each datum to spread beyond its noise, and a spread below the noise is no reason to drop a datum
  [identity]. With many more data than members, ensemble sampling inflates the smallest singular
  values, since at most N_e − 1 directions share the whole spread [identity], so the sample s² are
  biased upwards: a count of 1 or 2 near the threshold is not a finding, and DFS, continuous in s²,
  is the steadier number [practice]; on one case 100 members resolved only the leading directions
  [local: Johansen box].
- Hold-out: withhold the last 20 % of the history [provisional], or whole wells, or a seismic
  vintage, before the first run and never tune on it; a scored study keeps a second hold-out the
  analyst never sees [practice].
- Joint well and seismic data: reduce each vintage map to 200-2,000 values (mask of the observed ∪
  predicted anomaly; block means at the noise correlation length, hundreds of metres, while the
  total error correlates over 600-2,000 m [published: Oliver 2021], lengths compared with a declared
  range under both readings that `seismic-monitoring-knowledge` gives; wavelet coefficients; front
  distance) [provisional]; assimilate point data first, then seismic from that posterior; separate
  vertical localization range; the ensemble size of the rule above; subspace inversion truncated at
  99-99.9 % of the singular-value energy beyond a few thousand data [provisional]; the joint
  posterior must beat the point-data posterior on a held-out vintage [provisional].
- Gradient (adjoint) methods when one calibrated model or a few randomized-maximum-likelihood
  samples suffice and the forward is smooth [practice]: 1 forward + 1 adjoint per iteration whatever
  the parameter count [identity], 10-50 iterations [practice], about 250 forwards per sample
  [published: Emerick 2013b]; finite-difference gradients only for ≤ 20 parameters (2·N_m forwards
  per iteration) [provisional]; verify the gradient first (angle to finite differences < 5°)
  [provisional]; not for switching controls, non-differentiable physics or a posterior sample of
  fields [practice]. An MCMC reference on a reduced parameterization decides whether the smoother is
  adequate: a difference beyond the seed scatter triggers the change [provisional].

## Checks and pitfalls

- Normalized misfit χ²_N = mean of ((d − g)/σ)² over the data [identity], per member (median and
  interquartile range), per well and per data type [published: Emerick 2025]; values 1, 4 and 9 mean
  residuals of 1, 2 and 3 σ on average; the misfit of the ensemble mean is biased low by up to
  (N_e − 1)/N_d and is reported separately [identity]. Target band 0.5-2 on training data
  [provisional]; an identical twin's sampling band is 1 ± 5√(2/N_d), five standard deviations
  √(2/N_d) [identity], the width of the Oliver-Reynolds-Liu criterion [published: Oliver 2008]:
  [0.29, 1.71] at N_d = 100, [0.78, 1.22] at 1,000 [identity].
- Reading the misfit: 2-4 is still good for a fraternal twin or real data (model error), 4-9 is
  accepted with "more steps or members" named as the remedy [provisional], above 9 is rejected
  [provisional] (Emerick's 3σ reference point, above which he advises re-examining model and σ
  [published: Emerick 2025]), below 0.5 is flagged as overfitting [provisional]. Published
  identical twins ended at about 3-7 and 7-22 after 6 steps [published: Rafiee 2017], the Brugge
  benchmark (a fraternal truth) at about 6, 2 and 1.4 after 4, 8 and 16 steps
  [published: Chen 2013], a field case near 10 [published: Emerick 2025], so a value above 2 after 4
  steps means under-fit, not over-fit [practice].
- Held-out prediction: normalized RMSE decreasing over steps and ≤ 2 at the end; coverage of
  held-out data by the 80 % band ≥ 0.6 (90 % band: 0.80-0.97), each member prediction carrying one
  noise draw; CRPS lower than the prior's [provisional]. Coverage from fewer than about 20
  independent held-out values is not informative [provisional]: the sampling range is ±0.18 at
  nominal 0.8 [identity].
- Global misfit and coverage average over all data, so when most data are already predicted by the
  prior (quiet map elements far from the plume, which every member puts near zero) they dominate
  both and can pass from the prior on [identity], as on one case (χ² 1.21, coverage 0.76 at the
  prior) [local: Johansen box]; evaluate the misfit, the held-out error and the coverage also on
  the signal region, the predicted anomaly: the elements where at least a tenth of the prior members
  predict a change beyond σ, chosen without the data being scored [provisional]. A region that also
  thresholds the scored data selects on their noise: a union with the observed anomaly admits
  noise-only elements, which inflated the region misfit on one case (1.21 to 1.71 after the update)
  [local: Johansen box], and an intersection keeps the elements whose noise lifts them over the
  threshold [identity]; the observed ∪ predicted anomaly is the mask of the assimilated data only
  [practice].
- Spread: posterior/prior standard deviation ≥ 0.1 near the data and about 1 far from them, mean
  variance ratio over the parameters ≥ 0.3 [provisional] (published matches: 0.5 on an identical
  twin [published: Rafiee 2017], 0.8 on a field case [published: Emerick 2025]); dummy parameters
  (independent standard-normal draws that never enter the forward run) keep ≥ 0.8 of their prior
  variance and move their mean by < 0.3 prior σ, posterior against prior over all steps, not per
  step [provisional]; a mean parameter shift above 2 prior σ, or more than 1 % of values clipped at
  bounds by the update, pooled over the members as in the marginal check of `geology-knowledge`
  (beyond the share the prior already has at the bounds, which that check judges), means a
  too-narrow prior or a missing parameter [provisional].
- Overfitting signature: training misfit at or below the band, held-out RMSE poor or rising,
  coverage low, spread collapsed. Remedies in order: fewer or coarser data, stronger localization,
  more members, subspace truncation; a larger declared noise only when the error model justifies it
  [practice].
- Collapse needs no nonlinearity: on one case, a one-dimensional linear-Gaussian toy with 100
  members, 11,000 white-noise data and no localization gave a misfit per datum of 1.17 while the
  posterior was worse than the prior and the spread 18 % of the exact one; a Gaspari-Cohn taper with
  c twice the prior range restored both at 50 members [local: linear-Gaussian toy]. The misfit never
  detects collapse; spread ratios and dummies do [practice].
- Twins: the parameter error (RMSE to the truth) must not rise after any step; the spread-to-error
  ratio (root of the mean variance over the RMSE of the mean) lies in 0.7-1.3; at least 3 seeds per
  twin and 5 truths for a claim [provisional]; identical and fraternal results are reported
  separately; the truth seed is disjoint from the prior seeds and the truth is never read
  [practice].
- Pressure of an injector constrains permeability-thickness and the boundary or aquifer support
  together: the early transient gives near-well permeability, the late one the compressible volume
  [identity], and on one sector of a few km they separated only after years of data
  [local: Johansen box]; a far-field gauge or a longer first period is the remedy [practice].
  Flowing pressure is dominated by the well index, so it constrains the near-well connection before
  the reservoir [published: Emerick 2025]; a producer's temperature is flat until thermal
  breakthrough and carries no reservoir information before it [practice]; 4D seismic responds to
  saturation (the plume) and, only through a stress-sensitive frame, to pressure, so with a
  pressure-free operator the pressure must come from gauges [practice].
- Failed members are dropped from the step and all later steps, never resampled [practice]; the run
  is aborted when they exceed the failure share of the member gates of
  `reservoir-simulation-knowledge`; their class and prior quantiles are reported, because the
  class tells whether they are missing at random (the failure classes of
  `reservoir-simulation-knowledge`) [practice].
- Instantaneous values at report times and interval averages are different quantities and never
  mixed [identity]; a neglected uncertain input is treated as known and the others compensate with
  out-of-range values [published: Emerick 2025]; a calibrated model can predict worse than an
  uncalibrated one when model error is ignored, which an identical twin can never reveal
  [published: Oliver 2018].

## Reporting

- Prior: parameter families, transforms, ranges, N_e, seeds; the prior-adequacy result per data type
  (coverage with its number of values, the Mahalanobis distance against its quantile); the number
  of directions above the noise and DFS per data type with N_d and N_e, since the sample s² are
  biased upwards when N_d ≫ N_e [practice].
- Data: wells, quantities, times, the σ model (floors, shares, correlation treatment), N_d, the
  hold-out definition, the outliers flagged [practice].
- Algorithm: steps and inflation schedule, localization type with radius and vertical range,
  truncation, clipped fraction, failed members with their class [practice].
- Gates per step: misfit per well and data type (median and interquartile range over members),
  held-out RMSE, coverage, CRPS skill, spread ratio, dummy variance ratio and mean shift, the map
  gates also on the signal region; what stayed unidentified (posterior ≈ prior) and where
  [practice].
- Twins: parameter error and spread-to-error ratio per step over seeds; identical and fraternal
  separately; recovery of the truth claimed only in the identifiable subspace [practice].
- Cost (forwards = (steps + 1) × members plus the truth [identity]; wall time) and the deliverable:
  the posterior ensemble's forecast with its 80 or 90 % interval, with the remedy named for every
  failed gate [practice].

## References

- Emerick, A.A., Reynolds, A.C. (2013a). Ensemble smoother with multiple data assimilation.
  Computers & Geosciences 55, 3-15.
- Chen, Y., Oliver, D.S. (2013). Levenberg-Marquardt forms of the iterative ensemble smoother for
  efficient history matching and uncertainty quantification. Computational Geosciences 17, 689-703.
- Gaspari, G., Cohn, S.E. (1999). Construction of correlation functions in two and three dimensions.
  Quarterly Journal of the Royal Meteorological Society 125, 723-757.
- Luo, X., Bhakta, T., Nævdal, G. (2018). Correlation-based adaptive localization with applications
  to ensemble-based 4D-seismic history matching. SPE Journal 23(2), 396-427.
- Oliver, D.S., Reynolds, A.C., Liu, N. (2008). Inverse Theory for Petroleum Reservoir
  Characterization and History Matching. Cambridge University Press.
- Emerick, A.A. (2025). Ensemble Data Assimilation Applied to Geological Reservoir Models.
  Petrobras, Rio de Janeiro (open access, ISBN 978-65-88763-29-2).
- Oliver, D.S., Fossum, K., Bhakta, T., Sandø, I., Nævdal, G., Lorentzen, R.J. (2021). 4D seismic
  history matching. Journal of Petroleum Science and Engineering 207, 109119.
- Evensen, G., Vossepoel, F.C., van Leeuwen, P.J. (2022). Data Assimilation Fundamentals. Springer
  (open access).
- Emerick, A.A., Reynolds, A.C. (2013b). Investigation of the sampling performance of ensemble-based
  methods with a simple reservoir model. Computational Geosciences 17, 325-350.
- Emerick, A.A. (2019). Analysis of geometric selection of the data-error covariance inflation for
  ES-MDA. Journal of Petroleum Science and Engineering 182, 106168.
- Oliver, D.S., Alfonzo, M. (2018). Calibration of imperfect models to biased observations.
  Computational Geosciences 22, 145-161.
- Rafiee, J. (2017). Data assimilation and uncertainty quantification with ensemble methods and
  Markov chain Monte Carlo. PhD thesis, University of Tulsa.
- Evensen, G., Oliver, D.S., Hanea, R.G. (2026). Ensemble History Matching: Conditioning Reservoir
  Models on Dynamic Data. Springer (open access).
- Silva, V.L.S., Seabra, G.S., Emerick, A.A. (2025). Mitigating loss of variance in ensemble data
  assimilation: machine learning-based and distance-free localization. arXiv:2506.13362 (preprint).
- Scheidt, C., Li, L., Caers, J. (2018). Quantifying Uncertainty in Subsurface Systems. AGU
  Geophysical Monograph 236, Wiley. Prior falsification and prior-to-data consistency.
- Yin, Z., Strebelle, S., Caers, J. (2020). Automated Monte Carlo-based quantification and updating
  of geological uncertainty with borehole data (AutoBEL v1.0). Geoscientific Model Development 13,
  651-672. The robust-Mahalanobis falsification test at the χ² 97.5 % quantile.
- Alfonzo, M., Oliver, D.S. (2019). Evaluating prior predictions of production and seismic data.
  Computational Geosciences 23, 1331-1347. Coverage alone does not validate a prior; a shrinkage
  covariance when the data outnumber the members.
