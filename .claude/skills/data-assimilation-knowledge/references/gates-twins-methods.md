# Gates, misfit reading, twins, joint data, method choice

## Gates per step

Training data = assimilated data; the thresholds are starting values for identical twins, calibrated
per case on a linear-Gaussian twin [provisional].

| Gate | Statistic | Pass | Role | On failure |
|---|---|---|---|---|
| Prior adequacy | per data type, coverage of the observations by the P2.5-P97.5 band of the prior predictions with the noise added; robust Mahalanobis distance of the data | ≥ 0.9, misses without a systematic sign [provisional]; below the χ² quantile at 97.5 % [published: Yin 2020] | stops the run before any update; the coverage decides when a data type has n ≥ 20 (fewer: its Mahalanobis distance alone, or pooled with other data types) [provisional] | widen or re-parameterize the prior, never enlarge σ [practice] |
| Training misfit | χ²_N per member (median), per well and data type | 0.5-2 target [provisional]; ≤ 9 accepted [provisional] | decides only above 9 | 2-9: more steps or members, check σ; below 0.5: overfit flag [provisional] |
| Held-out error | normalized RMSE of the ensemble mean on held-out data | decreasing over steps and ≤ 2 at the end | decides | model error or collapse (see below) [provisional] |
| Coverage | share of held-out data in the 80 % band (90 % band), member predictions with noise draws | ≥ 0.6 (0.80-0.97) | decides when n ≥ 20 | under-dispersion: localization, members, fewer data [provisional] |
| CRPS | posterior against prior on held-out data | lower | decides | as coverage [provisional] |
| No collapse | spread ratio near data; mean variance ratio; dummy variance ratio and mean shift, against the prior | ≥ 0.1; ≥ 0.3; ≥ 0.8 and < 0.3 σ | decides | shorter radius or correlation-based taper; double N_e; thin data; truncate [provisional] |
| Plausibility | mean parameter shift in prior σ; fraction clipped at bounds by the update, pooled over the members, beyond the prior's own share | < 2; < 1 % | decides | prior too narrow or a missing parameter [provisional] |
| Calibration | parameter RMSE per step; spread-to-error ratio | never rises; 0.7-1.3 | twins only: needs the truth | data over-weighted after step 1: reduce or thin the data, revisit the taper [provisional] |

## Reading the training misfit χ²_N (per-member median)

| Value | Reading |
|---|---|
| below 0.5 | fits closer than the declared noise: overfit, or σ too large [provisional] |
| 0.5-2 | consistent with the noise model [provisional] |
| 2-4 | good enough for a fraternal twin or real data (model error) [provisional] |
| 4-9 | accepted with the remedy "more steps or members"; check σ and the model [provisional] |
| above 9 | rejected [provisional]: model, parameterization or σ is wrong (re-examine them above 9 [published: Emerick 2025]) |

Reference points, converted to χ²_N (values published with the factor ½ were doubled): identical
twins after 6 steps ended at 2.7 (equal factors) and 7.4 (geometric) on Brugge with 103 members, and
at 7 and 22 on PUNQ-S3 with 400 [published: Rafiee 2017]; the Brugge benchmark (a fraternal truth,
about 4,000 data) at about 6.1, 2.0 and 1.4 after 4, 8 and 16 steps, with the Levenberg-Marquardt
smoother at 1.1-1.2 [published: Chen 2013]; a field case at about 10 [published: Emerick 2025].
What a good run looks like: misfit falls 2-3 orders of magnitude to 1-10, parameter RMSE to the
truth improves 10-20 %, posterior standard deviation falls 20-35 % [practice].

## Twin designs

| Design | Truth | Can claim | Cannot claim |
|---|---|---|---|
| Linear-Gaussian analytic | exact posterior known | the update code is correct; gate thresholds calibrated | anything about reservoirs [practice] |
| Identical twin | same model and prior generator, disjoint seed | algorithm behaviour: localization, schedule, sampling error, collapse; parameter RMSE, spread-to-error and coverage are valid | robustness; the real σ; results are optimistic (inverse crime) [practice] |
| Fraternal or mis-specified twin | finer grid, other physics or mixing law, variogram range or azimuth outside the prior, other relative permeability, correlated noise | robustness to model error; whether σ inflation and the gates suffice; value of information | field performance [practice] |
| Real data | none | held-out prediction only | parameter accuracy [practice] |

Rules: at least 3 seeds per twin and 5 truths per claim [provisional]; identical and mis-specified
results reported separately; the truth passes the same member checks as the ensemble; the analyst
never reads the truth; in an identical twin the declared σ is the generating σ, in a fraternal twin
it is inflated for the declared model error [practice].

## Joint well and seismic assimilation

| Item | Setting |
|---|---|
| Data per vintage | attribute map restricted to the observed ∪ predicted anomaly; block means at the noise correlation length; 200-2,000 values [provisional]; wavelet coefficients or signed front distance as alternatives [published: Oliver 2021] |
| Noise | laterally correlated in the truth (hundreds of metres; the total error including rock-physics and operator error correlates over 600-2,000 m) [published: Oliver 2021]; σ of each reduced datum from noise realizations pushed through the reduction [practice] |
| Ensemble | the ensemble-size rule of SKILL.md; one large-ensemble reference (2,000-5,000, no localization) per data representation on a twin [provisional] |
| Localization | Gaspari-Cohn half-width c swept at 1, 2 and 4 prior ranges (cut-off 2c); a separate vertical range [provisional]; correlation-based for features without position [published: Luo 2018] |
| Order | point data first, seismic from that posterior; misfit reported per data type [provisional] |
| Signal region | misfit, held-out error and coverage also on the predicted anomaly (at least a tenth of the prior members beyond σ), since quiet elements dominate the global values; the region chosen without the scored data, never with a threshold on them, alone, joined or intersected [provisional] |
| Inversion | subspace, truncated at 99-99.9 % of the singular-value energy beyond a few thousand data [provisional] |
| Content | seismic informs saturation (the plume) and, only through a stress-sensitive rock frame, pressure; with a pressure-free operator the pressure comes from gauges [practice] |
| Acceptance (identical twin) | parameter error never rises; plume variance within 0.6-1.5 of the reference; the dummy gate of the No-collapse row; spread-to-error 0.7-1.3; a held-out vintage predicted better than by point data alone [provisional] |
| Acceptance (fraternal twin) | the same, plus 90 % intervals covering 0.80-0.97 of the held-out data with the total-error model active [provisional] |
| Known failure | on one case, 50 members, about 10⁴ independent-noise amplitudes and a taper with c = 750-1,500 m (cut-off 1,500-3,000 m): misfit 1.9-3.9, the spread collapsed in the plume and the parameter error rising after step 1 [local: SPE11b prototype]; in a published test without localization 50 members kept 3 % of the prior variance against 24 % in a 5,000-member reference (Silva, Seabra and Emerick 2025, preprint, single source) [published: Silva 2025] |

## Method choice

| Method | Use when | Cost | Caveats |
|---|---|---|---|
| ES-MDA | default: many parameters, a posterior sample wanted, no gradient [practice] | (N_a + 1) N_e forwards [identity]; 500-1,700 typical [published: Emerick 2025] | linear-Gaussian update; N_a fixed in advance [identity]; variance loss even with localization [published: Emerick 2019] |
| Iterative smoother (LM form) | the step count is unknown; strong nonlinearity; restarts recur [practice] | N_e forwards per iteration [identity]; 5-20 iterations [practice] | needs damping and an acceptance test; the same sampling limits [published: Chen 2013] |
| Adjoint MAP or RML | one model or a few samples; smooth forward; a maintained adjoint [practice]; gradient verified (angle < 5° to finite differences) [provisional] | 1 forward + 1 adjoint per iteration [identity]; 10-50 iterations [practice]; about 250 forwards per RML sample [published: Emerick 2013b] | non-differentiable physics, switching controls; no posterior of fields [practice] |
| MCMC on a reduced parameterization | a reference to judge the smoother | 10⁴-10⁵ forwards, or a surrogate | reduced space only [practice] |
| Data-space inversion | only forecasts are needed | one prior ensemble | no posterior models [published: Emerick 2025] |
| Flow-network proxies | long rate histories; geology unneeded | seconds per evaluation | no spatial posterior; no new wells [practice] |

Triggers to leave ES-MDA: it differs from the MCMC reference by more than its seed scatter; restarts
for a larger step count recur; reduced data exceed about 10⁵; the member cost keeps a field
ensemble below the floor of the ensemble-size rule of SKILL.md; non-Gaussian priors (facies,
channels) enter, which are re-parameterized first [provisional].
