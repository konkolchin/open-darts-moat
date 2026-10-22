# reservoir-simulation-knowledge

- 0.2 (2026-10-15): status labels on every rule and number; the Johansen numbers (464 bar cap at
  3,032 m, the well-block pressure offset, the 230 to 400 bar fluid table, 4 of 20 throttled
  members, 6 to 8 % rate linearity, mass balance at a 1e-6 and 1e-3 Newton tolerance, the
  fault-multiplier effect) worded as examples from one case, the Egg, OLYMPUS and GPU-sharing
  numbers likewise, while the rules they illustrate (rate linearity and superposition, the
  mass-balance and Q1 gates) keep a label of their own; the injector-mobility effect on cumulative
  water corrected from 5 to 7 % to about 4 % (5.5 to 7 % is the difference left after matching the
  convention) and its share of the 2 to 12 % cross-simulator difference from half to 30 to 40 %;
  the well-block pressure offset corrected from 20 to 90 bar to 22 bar for the base case and up to
  86 bar in the least permeable member; the conduction delay of doublet breakthrough corrected from
  10 % to about 8 %; US EPA 2010 credited with the 90 % rule only, its evaluation with the
  bottom-hole pressure at the top perforation labelled practice; CPU, GPU and thread-count
  differences are round-off amplified by the solver tolerances and step control, not round-off
  alone, in the reproducibility row too; out-of-table values can be, not are, extrapolated
  silently; the porosity multiplier prior is uniform in SKILL.md as in the table, and that scale
  and a finer report grid carry the same label in every file; n of at least 100 for decision
  percentiles moved from the Latin-hypercube row to the Sobol row; US EPA 2010, Wallmeier et al.
  2025 and the works named in labels (Span and Wagner 1996, Fenghour et al. 1998, Duan and Sun
  2003, Spycher et al. 2003, Land 1968, Killough 1976, Peaceman 1983, Lauwerier 1955, Campolongo
  et al. 2007, Owen 1998) added to the references, Saltelli (2010) corrected to Saltelli et al.
  (2010) and added.
  The delivered-mass gate on the minimum of the delivered fraction over the report times, with one
  1e-4 threshold; the 5 % failure share also for assimilation ensembles; the n = 50 percentile rule
  for members and scenarios alike; the resolution of a difference pointed to optimization-knowledge.
  Overlapping intervals decide only for indices and percentiles of one study, candidates and
  designs by the resolution test (unpaired without common draws); the 5 % failure share not for
  optimization studies, whose failures count against their candidate; numerical failures cluster.
  The CO2 density at 1 to 3 km tied to its geotherm and pressure, with the 8 to 30 MPa and 35 to
  100 C range of seismic-monitoring-knowledge; the GPU-sharing gain of 2 to 4 times tied to 4 to 12
  concurrent members, with the slowdown per member count (1.15 to 1.4 with 2, 1.4 to 2.2 with 4, up
  to 3.7 with 12).
- 0.1 (2026-10-14): first version, split out of ensemble-study-open-darts (with the knowledge parts of optimization-open-darts and history-matching-open-darts) / new
