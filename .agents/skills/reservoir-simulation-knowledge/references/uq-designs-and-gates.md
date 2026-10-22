# Designs, sample sizes, priors, gates, qualification and compute

Tables behind the rules of SKILL.md.

## Sampling designs

| Goal | Design | Runs | Size rule | Reading |
|---|---|---|---|---|
| Distribution, percentiles | Latin hypercube (McKay et al. 1979) | n | n below 64 [provisional] | percentiles with bootstrap intervals; Spearman rank correlation per input for direction and monotonicity [practice] |
| Distribution, percentiles, smoother convergence | scrambled Sobol sequence (Sobol 1967; Owen 1998) | n = 2^k | n at least 64, and at least 100 for P10 and P90 that drive a decision; a larger n is a new study, never an extension of an old one [provisional] | as above; lower error than a Latin hypercube at equal n for smooth responses [published: Owen 1998] |
| Screening of D inputs | Morris (1991) elementary effects | r (D+1) [identity] | r = 10 trajectories chosen for spread out of 500 to 1,000 random ones (10 to 50 is the usual range), four levels [published: Campolongo et al. 2007]; worthwhile from D = 6 [provisional] | rank by mu* (mean absolute effect) [published: Campolongo et al. 2007]; large sigma: nonlinear or interacting [published: Morris 1991]; mu* and sigma both small: inert, fix it [practice] |
| Variance decomposition | Saltelli et al. (2010) estimators for S1 and ST | N (D+2) (N (2D+2) with second order) [identity] | N = 2^k, at least 128 for a ranking, at least 512 for reference indices with intervals [provisional]; D at most 10 to 15 [practice] | S1 first order, ST total; ST - S1 interactions; the sum of S1 near 1 means additive [identity]; ST below about 0.05 with an interval that includes 0 means inert [practice] |
| Geostatistical field prior | one draw per member (the seed) | n | the seed is a nuisance factor; sensitivity to the field's hyperparameters (range, variance) through Morris on the hyperparameters | never a Saltelli input [practice] |
| Supplied realizations | index drawn once each | n = number of realizations | equally likely [practice]; a continuous scalar from 1 to N repeats some and skips others; a Morris design on an index takes four values only [identity] | each realization once [practice] |

Reference design for scoring cheaper designs: a Saltelli base of 1,024 with D = 5 is 7,168 runs
[identity]; its bootstrap half-widths should be at most a third of the tolerance of the claim
scored against it [provisional].

## Sample size for percentiles

Standard error of the p-th percentile in probability units: sqrt(p (1 - p) / n), asymptotic and for
independent members. For P10 or P90 in percentile points: n = 25: 6.0; 50: 4.2; 100: 3.0; 200: 2.1;
400: 1.5; 1,000: 0.95 [identity]. Convert to value units with the local slope of the quantile
function or read the 90 % bootstrap interval (at least 1,000 resamples) directly [practice]. Below
n = 50, members of a design or scenarios of a candidate, report the median and the range instead
of P10 and P90 [provisional]. The mean of a skewed quantity differs from the P50: report both
[identity]. Failed members are missing at random only when their failure class says so (wall
time); numerical failures cluster in a region of the box and bias the percentile, so they are
reported next to it [practice].

## Priors and parameterization

| Input | Scale | Typical range | Note |
|---|---|---|---|
| Permeability, transmissibility, well-index multipliers | log10-uniform [practice] | 0.2 to 5 [provisional] | wider only with evidence [practice]; the range sets the variance share [identity] |
| Porosity multiplier | uniform [practice] | 0.7 to 1.3 [provisional] | bounded by core and log data; porosity and permeability are coupled (log-linear) in nature [practice] |
| Vertical-to-horizontal permeability ratio | log10-uniform [practice] | 0.01 to 1 [provisional] | controls override and vertical plume growth; often weakly identifiable from pressure [practice] |
| Fault transmissibility multiplier | log10-uniform [practice] | 1e-3 to 1 [provisional] | on one case it changed the CO2 mass at the fault by a factor of about 2 and the build-up by little, because pressure passed around the end of the fault [local: Johansen box] |
| Boundary pore-volume (aquifer) multiplier | log10-uniform [practice] | 30 to 1,000 [provisional] | sets far-field pressure support; separates from permeability only after years of pressure data [practice] |
| Relative-permeability end points, residual saturations | uniform [practice] | plus or minus 0.1 around measured values [provisional] | after the above; interact with hysteresis [practice] |
| Gaussian log-permeability field | mean, standard deviation, range | sigma 0.3 to 1 in log10 [practice]; range about a quarter of the field extent [provisional] | the geology knowledge skill owns the spatial model; a truncated expansion keeps at least 90 % of the variance [provisional]; the variogram is declared, not tuned [practice] |
| Supplied realizations | index | 1 to N | their spread is the prior; multipliers on top are declared, never implicit [practice] |

Rules: declare every range and scale before the first run and never widen one to hide failures;
copy defaults exactly (rounding a default changes every realization and breaks comparability); keep
D within the budget (Morris first, Saltelli on the survivors) [practice]; the truth of an identical
twin is a draw from the prior with a seed disjoint from the members, a fraternal twin a draw from a
declared different generator (variogram outside the prior, a finer grid, other relative-permeability
tables), and the two are reported separately [practice]; at least three seeds per twin experiment
[provisional].

## Member gates

| Gate | Test | Threshold | Consequence |
|---|---|---|---|
| Finite outputs | every observed value is a finite number | none missing | fail the member [provisional] |
| Mass balance | in place minus initial against cumulative injected minus produced, per component, at every report time | 1e-4 relative [provisional] (1e-6 is reached at a 1e-6 Newton tolerance on one case [local: Johansen box]) | fail the member [provisional] |
| Horizon reached | last simulated time equals the last report time | exact | fail the member; class numerical or wall time [provisional] |
| Delivered mass | delivered fraction, injected mass over rate times time, at every report time; it is cumulative, so an early cut fades by the end [identity] | its minimum over the report times within 1e-4 of 1 | below: flag the member with that minimum, keep it, count it with the mass delivered, name the limit that acted [provisional] |
| State range | initial and simulated cell pressures and temperatures against the validated table or EOS range | inside | flag; fail when the quantity of interest depends on the extrapolated region [provisional] |
| Step limits | minimum step, maximum step and Newton limits of members and truth | identical | otherwise members are not comparable [practice] |
| Failure share | failed members over the design, or over an assimilation ensemble (in an optimization study a failed member counts against its candidate instead: `optimization-knowledge`) | at most 5 % | otherwise the design is not analysed and the assimilation stops; no resampling, no appending [provisional] |

## Qualification ladder of a model

| Level | Meaning | Evidence |
|---|---|---|
| Q0 | runs | a complete run to the horizon [provisional] |
| Q1 | self-consistent | mass balance within 1e-4 at every report time; the shut-in equilibrium test (pressure drift below 0.1 bar, saturation below 0.01) [provisional]; a regression reference whose tolerances pass platform differences (about 1e-5 bar, a few 1e-6 relative in rates on one case [local: Egg]) and catch physics, grid or control changes (0.05 bar in well pressures, 1e-4 relative in masses, 2 % in plume area) [provisional] |
| Q2 | cross-checked | an independent simulator on the same deck or an exact solution: well pressures within about 2 bar, rates within a few percent, cumulatives within about 1 % on a waterflood [provisional]; one 20-year field case showed 2 to 12 % in cumulatives, 30 to 40 % of it from the injector-mobility convention [local: OLYMPUS], so larger systematic differences are traced to a named convention (injector mobility, initialization, PVT interpolation) and documented [practice] |
| Q3 | study-ready | member cost measured on the platform; realization and control paths validated on at least 20 members; quantities of interest shown to vary over the prior [provisional] |
| Q4 | benchmark-ready | hidden references (a large design, exact enumeration or held-out data) built and sealed [provisional] |

A claim carries the level: a ranking from a Q1 model is a ranking of that model, not of the field
[identity]; a sector or box model that reproduces the plume but not the pressure of the full model
is a bed of its own and is worded as such [practice].

## Compute planning

| Item | Rule |
|---|---|
| Member cost | run one member alone first; use its process time, not the wall time of a shared node [practice] |
| Attempts | budget = n x (1 + failure share x retries) [identity]; 1 to 2 retries per failed member [provisional], then record it with its class [practice] |
| Throughput | one thread per member [practice]; members per hour = workers x 3,600 / member seconds when the node is not oversubscribed [identity]; GPU sharing without a sharing service lowers throughput below one at a time; with it 4 to 12 concurrent members raise it 2 to 4 times, although each member slows 1.15 to 1.4 times with 2 at a time, 1.4 to 2.2 with 4 and up to 3.7 with 12 (measured on one workstation; re-measure per platform) [local: one GPU workstation] |
| Before launching | state simulations, wall time and disk; the first member of a new study runs alone and its failure stops the study [practice] |
| Reproducibility | fixed seed, stored design points, platform and code version recorded per member; CPU and GPU members differ at round-off, which solver tolerances and step control can amplify, so they are compared with tolerances, never bit-equality [practice] |
