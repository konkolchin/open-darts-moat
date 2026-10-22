---
name: reservoir-simulation-knowledge
description: Software-agnostic knowledge of dynamic reservoir simulation and uncertainty quantification for geo-energy studies (CO2 storage, geothermal doublets, hydrogen storage, EOR): fit-for-purpose physics, grid and time-step control, well controls and limits, model qualification, member gates, sampling designs and sample sizes, priors, statistical conventions, compute planning and reporting; read it before designing, sizing, running or judging any simulation, ensemble, sensitivity or P10/P50/P90 study on any simulator, then execute with the tooling skill.
---

# Reservoir simulation and uncertainty quantification knowledge

This file holds what is true of reservoir simulation and uncertainty quantification regardless of
software; running a model or a study on open-DARTS, with its commands and settings, is the job of
the tooling skill `ensemble-study-open-darts` (single runs: `model-workflow-open-darts`).
Labels: [identity], [published: ...], [practice], [local: ...], [provisional] mark the status of
each rule (AGENTS.md of open-darts, Knowledge and tooling skills).

## Core concepts

- A dynamic model is a grid with transmissibilities (faults and non-neighbour connections included),
  rock and fluid properties, wells with controls and limits, an initial state in hydrostatic
  equilibrium, a boundary condition (closed, pore-volume multiplier or analytic aquifer: it sets the
  far-field pressure support), a schedule and numerical controls [identity]; a study varies a
  declared subset of these and holds the rest fixed, and the fixed part is part of the result
  [practice].
- Fit-for-purpose physics: black oil (oil, gas and water pseudo-components with PVT tables) for
  depletion, waterflood and immiscible gas; a compositional equation of state when the injected gas
  mixes with or becomes miscible in the in-place fluid (CO2-EOR above the minimum miscibility
  pressure, hydrogen with a cushion gas, condensates); an energy equation when temperature drives
  the question (geothermal, cold or hot injection, Joule-Thomson cooling or hydrates near a CO2
  well) [practice]; table in `references/physics-and-fluids.md`.
- CO2-brine: CO2 is supercritical above 31 C and 73.8 bar [published: Span and Wagner 1996]; at 1
  to 3 km (25 to 35 C/km from 10 C, up to 1.3 times the hydrostatic pressure) it is 500 to 800
  kg/m3 and 0.03 to 0.08 mPa s, and 140 to 930 kg/m3 over 8 to 30 MPa and 35 to 100 C
  [published: Span and Wagner 1996; Fenghour et al. 1998] against 1,000 to 1,150 kg/m3 and 0.3 to
  1 mPa s for brine, so it overrides by buoyancy and fingers by mobility; trapping is structural
  (immediate, as long as the capillary pressure of the CO2 column stays below the seal's entry
  pressure), residual (needs hysteresis), dissolved (slow; raises brine density by about 1 % and
  starts convection) and mineral (centuries); the usual constraints are the injector pressure and
  the plume or pressure build-up at a fault or seal [practice].
- Hydrogen: 7 to 8 kg/m3 and about 0.009 mPa s at 100 bar and 40 C, a viscosity ratio of 30 to 80
  against brine, so override and fingering are strong and coarse grids under-resolve them
  [practice]; cyclic injection and withdrawal need hysteresis [published: Killough 1976], and
  mixing with the cushion gas (methane, nitrogen or CO2) sets the withdrawn purity; dissolution is
  small (about 1e-3 mole fraction), and microbial loss and diffusion are usually outside the
  simulator, so they are declared as neglected [practice].
- Geothermal doublet: the cold front moves at about a third of the pore velocity (porosity 0.2, rock
  2.2 MJ/m3/K against 4.2 for water), lifetime ends when the production temperature falls below a
  declared limit [identity], and conduction from over- and underburden lengthens it
  [published: Lauwerier 1955]; cold water is 2 to 3 times more viscous than the hot water it
  displaces (0.8 against 0.35 mPa s at 30 and 80 C), so the front is stable and the injection
  pressure rises as the cold region grows; placement is inert when breakthrough falls beyond the
  horizon [practice].
- Wells: each has one primary control per period (volume rate at surface or reservoir conditions,
  mass rate, or bottom-hole pressure) and limits; the simulator switches control at any time step in
  which a limit binds, so only the free quantity is observable (rate control observes pressure,
  pressure control observes rate; the control itself is never a datum) [identity]; bottom-hole
  pressure differs from the well-block pressure by the well-index term (Peaceman radius 0.2 cell
  widths for isotropic square cells) [published: Peaceman 1978].
- Numerics: fully implicit steps with Newton iterations; the step grows by a declared factor
  (commonly 1.5 to 3 per accepted step) and is cut on failure; the mass-balance error tracks the
  Newton tolerance [practice]; report times are the output grid, bound the steps and are the only
  times at which a study can test a constraint on an output [identity]; first-order upwinding
  smears a front over 3 to 5 cells, so breakthrough times and plume edges carry that resolution
  [practice].
- Statistics: P10 is the 10th percentile and P90 the 90th (statistical convention; the oil-industry
  convention mirrors them, so state which is used); the mean of a skewed quantity is not the P50,
  report both [identity]; every percentile and sensitivity index carries a bootstrap interval
  [practice]; a one-at-a-time sweep is not a sensitivity index [published: Saltelli et al. 2008].
  Designs, sample sizes, priors, gates, the qualification ladder and compute rules are tabulated in
  `references/uq-designs-and-gates.md`.

## Decision rules

- Choose physics by the question: dissolution when dissolved CO2 mass matters or the horizon runs
  past the injection period; hysteresis when residual trapping or cyclic operation is reported
  [practice]; the energy equation when a temperature change above about 5 K reaches the quantity of
  interest [provisional]; a compositional model when the injected gas mixes with the in-place fluid
  [practice]; never report a trapped fraction from a formulation that lacks the mechanism
  [identity].
- Grid: top layers a few metres thick where plume thickness or area is a result; at least 5 cells
  over a layer that carries a thermal front or a gravity tongue; at least 20 cells between an
  injector and a producer whose breakthrough is a result; accept a grid only when one refinement by
  a factor of 2 moves the quantity of interest by less than the tolerance of the claim [practice].
- Time stepping: first step 0.001 to 1 day after every control change [practice], growth factor at
  most 2 [provisional], maximum step at most the report interval, and identical step limits for
  every member and the truth [practice]; report intervals at most a year and at most a tenth of the
  horizon, finer where an output constraint is checked [provisional], because a study sees outputs
  at report times only (the simulator enforces well limits at every step) [identity].
- Well limits are rules, never tuning variables: an injector cap keeps the injection pressure at
  most 90 % of the fracture pressure (the US Class VI form) [published: US EPA 2010], both taken at
  the top perforation, the injection pressure as the bottom-hole pressure [practice], and it moves
  with the depth of a relocated well [identity]; the fracture gradient is 0.17 bar/m when none is
  given [provisional] (for example, on one case a top perforation at 3,032 m gives a cap of 464 bar
  [local: Johansen box]); a member in which a cap acts is flagged by the delivered-mass gate below
  and kept, not failed [provisional]; caps are never raised to improve an objective [practice].
- Observability: the controlled quantity is never a datum [identity]; monitoring gauges at least 5
  cells from faults and wells read far-field pressure [provisional]; away from the well the
  build-up is close to linear in rate and additive over wells [practice] (for example within 6 to
  8 % on one CO2 case, but not the bottom-hole pressure itself, off by 15 %, nor the near-well
  pressure after a rate cut [local: Johansen box]), so a rate under a far-field pressure limit is a
  throttle found by scaling a step response, not by an optimizer [practice].
- Qualify before any study and report the level: Q0 runs; Q1 self-consistent (mass balance within
  1e-4 relative at every report time; with every well shut no cell pressure moves by more than 0.1
  bar nor any saturation by more than 0.01 over the horizon; a regression reference); Q2
  cross-checked against an independent simulator or an exact solution (Buckley-Leverett, Theis,
  Lauwerier, Gringarten-Sauty); Q3 study-ready (member cost measured, realization and control paths
  validated on at least 20 members, quantities of interest shown to vary over the prior); Q4
  benchmark-ready (hidden references sealed) [provisional].
- Member gates: all outputs finite; mass balance within 1e-4 relative [provisional] (on one case a
  1e-6 Newton tolerance gave about 1e-6 and 1e-3 about 1e-3 [local: Johansen box]); horizon
  reached; delivered fraction (injected mass over rate times time) within 1e-4 of 1 at every report
  time, else the member is flagged with its minimum over the report times, kept, and the limit that
  cut it named [provisional] (the minimum, because the fraction is cumulative and an early cut fades
  by the end [identity]); initial and simulated cell states inside the validated property range;
  failed members at most 5 % of a design or of an assimilation ensemble [provisional], since
  numerical failures cluster in a region of the inputs and bias what the survivors estimate
  [practice], recorded with their class and never resampled or appended [practice]; in an
  optimization study a failed member counts against its candidate instead
  (`optimization-knowledge`), and no study-wide share applies [practice].
- Design by goal: percentiles with a Latin hypercube (n below 64) or a scrambled Sobol sequence (n a
  power of two, 64 or more), n at least 100 for a P10 or P90 you act on [provisional] (standard
  error 3 percentile points at n = 100 [identity]); screening of D at least 6 inputs with Morris
  [provisional], r(D+1) runs [identity], r = 10 trajectories picked for spread, four levels
  [published: Campolongo et al. 2007]; variance decomposition with Saltelli, N(D+2) runs
  [identity], N a power of two, 128 or more for a ranking and 512 or more for reference indices
  [provisional], D at most 10 to 15 after screening [practice]; a field prior enters through its
  seed as a stochastic factor, not as a Saltelli input [practice].
- Priors: log10-uniform for permeability, transmissibility and multipliers and uniform for the
  porosity multiplier [practice], with ranges 0.2 to 5 for multipliers, 0.7 to 1.3 for the porosity
  multiplier, 0.01 to 1 for the vertical-to-horizontal ratio, 1e-3 to 1 for faults and 30 to 1,000
  for the boundary aquifer volume, unless data narrow them [provisional]; supplied realizations as
  an index drawn once each [practice]; field priors as the geology knowledge skill prescribes; the
  truth of an identical twin is a draw from the prior with a disjoint seed, a fraternal twin a draw
  from a declared different generator, and the two are reported separately [practice].
- Compute: run the first member alone and measure its process time [practice]; budget = attempts x
  member seconds / workers [identity], with 1 to 2 retries per failure counted as attempts
  [provisional]; one thread per member [practice]; concurrent members on one GPU without a sharing
  service fall below one-at-a-time throughput, and with it 4 to 12 members reach 2 to 4 times above
  it although each member slows 1.15 to 1.4 times with 2 at a time, 1.4 to 2.2 with 4 and up to 3.7
  with 12 (measured on one platform, re-measured on each) [local: one GPU workstation]; state
  planned simulations, wall time and disk before launching [practice].

## Checks and pitfalls

- A mass-balance error that grows with time points at a leaking boundary, a leaking shut-in well or
  a loose Newton tolerance; check it at every report time, not only at the end [practice].
- A built-in limit can throttle silently: compare delivered mass with rate times time in every
  member [practice] (for example, on one case 4 of 20 low-permeability members of a CO2 prior were
  cut without any message [local: Johansen box]).
- Pressures or temperatures outside the tabulated property range can be extrapolated without
  warning: gate the state range of every member, initial state included, against the table range
  [practice] (for example, on one case the CO2 table covered 230 to 400 bar while thousands of
  cells started below 230 bar [local: Johansen sector]).
- Simulators differ in injector mobility (mobility of the injected fluid in the well block against
  total mobility of the perforated cell) [practice], which on one 20-year field case made the
  injectors several times more injective in the oil zone and changed cumulative water by about 4 %
  [local: OLYMPUS]; on one CO2 case the well-block pressure sat 22 bar below the bottom-hole
  pressure at the same rate for the base case and up to 86 bar in the least permeable member, so a
  cap on the wrong quantity bound at about twice the rate [local: Johansen box].
- Quantities quantized by the grid or the report times (arrival year, plume reach in cells),
  quantities at a floor (mass in boundary cells at the composition minimum) and quantities identical
  across members are inert [practice]; check the range over 20 members before sizing a design
  [provisional], and avoid times at which the event has occurred in a minority of members only
  [practice].
- CPU against GPU and different thread counts differ at round-off, which solver tolerances and step
  control can amplify [practice] (on one case a few 1e-6 of the largest rate and about 1e-5 bar
  [local: Egg]); compare with tolerances, never bit-equality, and record the platform of every
  member [practice].
- Failures at the corners of a box are numerical or wall-time; classify them before widening or
  narrowing ranges [practice], because Sobol indices need a finite response everywhere in the box
  and a failure cluster biases a percentile [identity].
- An isothermal immiscible CO2 model overstates mobile CO2 and understates trapping [identity];
  hydrogen fingers and override are under-resolved on coarse grids; a geothermal breakthrough beyond
  the horizon makes placement inert, so compute it first from the front speed (formula in
  `references/physics-and-fluids.md`) [practice].
- A difference between two candidates or designs is resolved only when it passes the resolution
  test of `optimization-knowledge` (t standard errors of the difference, t its Student quantile;
  the standard error paired on common draws, unpaired when the two share none, as its statistics
  reference states); the best of many means is biased upward and must be re-evaluated on fresh
  draws [identity]; below n = 50, members of a design or scenarios of a candidate, report the
  median and range, not P10 and P90 [provisional].
- Units and signs: state the time unit (days in most simulators) and whether rates are at surface or
  reservoir conditions; production rates are often negative in a simulator's convention, so
  cumulatives carry that sign [practice]; 1 kgf/cm2 = 0.981 bar (350 kgf/cm2 = 343.2 bar); never
  relabel cubic metres as barrels [identity].

## Reporting

- The model: qualification level, physics used and neglected, grid and step controls, horizon and
  report grid, boundary condition, the fixed inputs [practice].
- The design: method, n (or r and N), D, seed, every range with its scale and the scope of validity
  of the ranges [practice].
- Member accounting: attempts, failures with their class, members at a limit with the minimum of
  their delivered fraction, members outside table ranges [practice].
- Percentiles with their bootstrap intervals and the convention used; the sensitivity ranking with
  its indices and the inert inputs; within one study, two indices or two percentiles whose
  intervals overlap reported as "not resolved" [practice]; a difference between candidates or
  designs judged by the resolution test of the checks above.
- Constraints: the maximum over time and location against each limit, and the share of members that
  violate it [practice].
- Cost: simulations, member seconds, wall time, workers, platform and code version [practice].

## References

- Aziz, K. and Settari, A. (1979). Petroleum Reservoir Simulation. Applied Science Publishers,
  London.
- Lie, K.-A. (2019). An Introduction to Reservoir Simulation Using MATLAB/GNU Octave. Cambridge
  University Press.
- Peaceman, D. W. (1978). Interpretation of well-block pressures in numerical reservoir simulation.
  SPE Journal 18(3): 183-194.
- Peaceman, D. W. (1983). Interpretation of well-block pressures in numerical reservoir simulation
  with nonsquare grid blocks and anisotropic permeability. SPE Journal 23(3): 531-543.
- Buckley, S. E. and Leverett, M. C. (1942). Mechanism of fluid displacement in sands. Transactions
  of the AIME 146: 107-116.
- Lauwerier, H. A. (1955). The transport of heat in an oil layer caused by the injection of hot
  fluid. Applied Scientific Research A 5: 145-150.
- Nordbotten, J. M., Ferno, M. A., Flemisch, B., Kovscek, A. R. and Lie, K.-A. (2024). The 11th
  Society of Petroleum Engineers Comparative Solution Project: problem definition. SPE Journal
  29(5): 2507-2524.
- Span, R. and Wagner, W. (1996). A new equation of state for carbon dioxide covering the fluid
  region from the triple-point temperature to 1100 K at pressures up to 800 MPa. Journal of
  Physical and Chemical Reference Data 25(6): 1509-1596.
- Fenghour, A., Wakeham, W. A. and Vesovic, V. (1998). The viscosity of carbon dioxide. Journal of
  Physical and Chemical Reference Data 27(1): 31-44.
- Duan, Z. and Sun, R. (2003). An improved model calculating CO2 solubility in pure water and
  aqueous NaCl solutions from 273 to 533 K and from 0 to 2000 bar. Chemical Geology 193(3-4):
  257-271.
- Spycher, N., Pruess, K. and Ennis-King, J. (2003). CO2-H2O mixtures in the geological
  sequestration of CO2. I. Assessment and calculation of mutual solubilities from 12 to 100 C and up
  to 600 bar. Geochimica et Cosmochimica Acta 67(16): 3015-3031.
- Land, C. S. (1968). Calculation of imbibition relative permeability for two- and three-phase flow
  from rock properties. SPE Journal 8(2): 149-156.
- Killough, J. E. (1976). Reservoir simulation with history-dependent saturation functions. SPE
  Journal 16(1): 37-48.
- Saltelli, A., Ratto, M., Andres, T., Campolongo, F., Cariboni, J., Gatelli, D., Saisana, M. and
  Tarantola, S. (2008). Global Sensitivity Analysis: The Primer. Wiley.
- Saltelli, A., Annoni, P., Azzini, I., Campolongo, F., Ratto, M. and Tarantola, S. (2010). Variance
  based sensitivity analysis of model output. Design and estimator for the total sensitivity index.
  Computer Physics Communications 181(2): 259-270.
- Morris, M. D. (1991). Factorial sampling plans for preliminary computational experiments.
  Technometrics 33(2): 161-174.
- Campolongo, F., Cariboni, J. and Saltelli, A. (2007). An effective screening design for
  sensitivity analysis of large models. Environmental Modelling & Software 22(10): 1509-1518.
- McKay, M. D., Beckman, R. J. and Conover, W. J. (1979). A comparison of three methods for
  selecting values of input variables in the analysis of output from a computer code. Technometrics
  21(2): 239-245.
- Owen, A. B. (1998). Scrambling Sobol' and Niederreiter-Xing points. Journal of Complexity 14(4):
  466-489.
- US EPA (2010). Federal requirements under the Underground Injection Control (UIC) program for
  carbon dioxide (CO2) geologic sequestration (GS) wells; final rule. Federal Register 75(237):
  77230-77303 (40 CFR 146.88(a)).
- Wallmeier, C., Vardon, P. J. and Daniilidis, A. (2025). Predicting the lifetime of geothermal
  doublets analytically. 50th Workshop on Geothermal Reservoir Engineering, Stanford University,
  SGP-TR-229.
