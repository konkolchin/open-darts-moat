# Search strategies: cost and when each is justified

Cost is counted in simulations; n = scenarios per candidate, Ne = ensemble size where the method
uses one, k = number of decision variables. Every strategy ends with the
proposed optimum re-simulated on the full scenario set and checked against every limit [practice].

| Strategy | Simulations | Justified when | Not justified when | Check |
|---|---|---|---|---|
| Enumeration (grid of levels) | (N_cand + 1) × n [identity] | one well, or ≤ 3 decisions with ≤ 10 levels each [provisional]; the full decision map is wanted; the reference solution for one well on a grid (a published reference enumerated 1,600 locations × 10 realizations = 16,000 runs [published: Onwunalu 2010]) [practice] | several wells jointly (N^wells candidates) [identity] | best not on an edge; then refine [practice] |
| Refinement around the best | new levels × n, finished runs reused [identity] | after any coarse stage: levels between and around the top 3 to 5 [provisional] | stage gain below t SE of the paired difference (the resolution test of `statistics.md`), or the step below the physical resolution (one cell, a settable rate step) [practice] | the coarse best stays in the refined set [practice] |
| Local derivative-free (pattern search, trust region) | up to 2k × n per iteration for pattern search [identity]; a derivative-free trust-region method reached near-optimal NPV in under 100 simulations on an 8-well control case [published: Silva et al. 2022] | k ≤ 10 to 20 continuous decisions, a smooth objective, a good start [practice] | multi-modal or discontinuous surfaces [practice] | two starts reach the same optimum [practice] |
| Population search (CMA-ES, PSO, GA) | 10^2 to 10^4 evaluations × n [practice] | integer or discontinuous decisions: locations and well type [published: Onwunalu and Durlofsky 2010], drilling order (a non-smooth objective [published: Fonseca et al. 2020]); expected-value surfaces over location are highly discontinuous with many local maxima [published: Onwunalu 2010] | n large: the cost multiplies (in the OLYMPUS challenge, gradient-free well-control entries ran on about 5 of 50 realizations and were still much less efficient than gradient-based ones; on field development with all 50, gradient-based entries needed about 10× fewer simulations) [published: Fonseca et al. 2020]; or enumeration fits the budget [practice] | repeat with another seed; agree with enumeration on a small case [practice] |
| Adjoint gradient | about 1 forward + 1 adjoint per scenario per iteration, plus line-search forwards [published: Jansen 2011] | continuous controls (rates, BHP, schedules), hundreds of variables, a smooth objective, an adjoint for exactly these variables [published: Jansen 2011] | discrete placement; limits enforced inside the simulator (non-smooth objective); an adjoint that does not cover the decision variables [practice] | angle to a finite-difference gradient below 5 degrees before any optimization [provisional] |
| Ensemble gradient (StoSAG) | Ne per gradient with one control perturbation per realization, plus Ne per line-search trial [published: Fonseca et al. 2017]: 50 to 100 realizations × 20 iterations × 2 to 3 ≈ 2,000 to 6,000 runs [practice] | continuous controls, no adjoint, a robust objective [published: Fonseca et al. 2017] | the linear rate rule or enumeration solves it; Ne small (the gradient is noise) [practice] | one perturbation per realization is within 10 degrees of the exact gradient at 85 % of tested points, ten per realization at 95 % of them (Rosenbrock test function, 95 % confidence; the original EnOpt formulation would need 1,100 per realization) [published: Fonseca et al. 2015]; compare with the mean-model optimum evaluated on the ensemble [practice], "almost as good" in one benchmark [published: Evensen et al. 2026] |
| Surrogate-assisted (regression on simulated runs: Gaussian process, gradient-boosted trees) | an initial design of about 10 runs per decision variable [published: Loeppky et al. 2009], then proposals re-simulated [practice] | continuous decisions, k ≤ 10 to 20 [practice]; a budget at least twice the initial design [provisional]; expected-improvement proposals [published: Jones et al. 1998] | the hold-out error exceeds the margins between candidates [practice] | hold-out error reported; a surrogate value is never a result [practice] |
| Reduced-fidelity model with an error model (upscaled or simplified physics; the error learned from 100 to 150 full-fidelity runs [published: Tang and Durlofsky 2022]) | the full-fidelity runs for the error model, then the search on the cheap model [identity] | placement on large models; a multilevel sequence of upscaled models [published: Tang and Durlofsky 2022; Aliyev and Durlofsky 2017] | the error model's hold-out error exceeds the margins [practice] | speed-ups of 46× with the best within 1 % of full fidelity and 8× in a second case, and 10× or more for the upscaled sequence, in published cases [published: Tang and Durlofsky 2022; Aliyev and Durlofsky 2017]; the optimum re-simulated at full fidelity [practice] |
| Response matrix (superposition) for rates under a pressure limit | (wells + 1) × n step-response runs, then one re-simulation [identity] | a 3-level rate scan shows the far-field pressure rise proportional to rate within 10 % [provisional] and a two-well run shows it additive [practice] | two-phase or compressibility effects near the limit break linearity [practice] | scale the rates once if the chance level is missed; mass at a fault and throttled scenarios are non-linear and come from simulation [practice] |
| Joint placement + control | about 10× a sequential search [published: Bellout et al. 2012] | the budget allows it: gains up to 20 % over sequential in the published case [published: Bellout et al. 2012] | the sequential optimum is already flat [practice] | report both optima [practice] |
| Growing scenario count (retrospective, sample validation) | few scenarios first, more for the survivors [published: Wang et al. 2012] | any staged search [practice]; the same optimum with about 10× fewer runs in the first of three published examples [published: Wang et al. 2012] | the ranking changes with n (n was too small) [practice] | top candidates re-ranked on the full set [practice] |

## Staged protocol (a default; the budget sets the numbers)
1. Pre-checks on a few scenarios: do the limits bind inside the decision bounds (a rate scan at 3
   levels [provisional]); is the objective monotone in a decision; what is the CV across scenarios
   (`statistics.md`) [practice].
2. Coarse stage: the whole declared range at 5 to 10 levels per decision, n = 5 to 10 scenarios, the
   baseline included [provisional].
3. Refinement: the top 3 to 5 within the bounds on the same scenarios [provisional]; stop when the
   stage gain is below t SE (`statistics.md`) or below the physical resolution [practice].
4. Verification: the top 3 to 5 and the baseline on the full ensemble or 2 to 4× the
   scenarios [provisional]; the winner by the paired margin; the fresh value replaces the search
   value [practice].
5. Budget split: about 50 % coarse, 20 to 30 % refinement, 20 to 30 % verification [provisional];
   retries count against it [practice].

## Gradient checks
- Adjoint against central finite differences on 5 to 10 variables, step 1e-3 to 1e-2 of the variable
  range [practice]: median relative error below 1e-3 and the angle between the two gradient
  vectors below 5 degrees [provisional].
- Ensemble gradient: perturbation size a few percent of the control range (too small gives noise,
  too large a smoothed gradient); verify the direction against an adjoint or finite differences on a
  small case first [practice].

Sources of the published numbers: Onwunalu (2010) PhD thesis, Stanford University (enumeration of
1,600 locations over 10 realizations; discontinuous surface); Silva, Bellout, Giuliani,
Camponogara, Pavlov (2022) Computational Geosciences 26:329-349 (trust region under 100
simulations); Fonseca, Della Rossa, Emerick, Hanea, Jansen (2020) Computational Geosciences
24:1933-1941 (OLYMPUS lessons); Fonseca, Kahrobaei, van Gastel, Leeuwenburgh, Jansen (2015)
SPE-173236-MS (ensemble-gradient sample sizes); Evensen, Oliver, Hanea (2026) Ensemble History
Matching, Springer, ch. 12 (mean-model adjoint "almost as good"); Loeppky, Sacks, Welch (2009)
Technometrics 51(4):366-376 (about 10 runs per input for an initial design); Tang, Durlofsky
(2022) Computational Geosciences 26:1189-1206 (46× and 8× with an error model); Aliyev, Durlofsky
(2017) Mathematical Geosciences 49:307-339 (upscaled sequence, 10× or more); Bellout,
Echeverría Ciaurri, Durlofsky, Foss, Kleppe (2012) Computational Geosciences 16:1061-1079 (joint
against sequential); Wang, Echeverría Ciaurri, Durlofsky, Cominelli (2012) SPE Journal 17(1):112-121
(retrospective optimization, an order of magnitude fewer simulations in its first example).
