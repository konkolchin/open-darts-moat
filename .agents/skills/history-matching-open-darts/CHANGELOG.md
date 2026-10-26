# history-matching-open-darts

- 0.5 (2026-10-25): `observations.map_times` (maps at the vintages only, dense well series beside
  them), `sigma_abs` per quantity or series, hm-esmda design keys and values checked when the spec
  is loaded; the Johansen-4D and SPE11B-4D twins at 600 members and 8 steps with observation wells
  (Johansen) and well series every 2.5 years.
- 0.4 (2026-10-18): well series are no longer tapered by the Gaspari-Cohn localization (a pressure has no
  distance scale; the map elements keep it); open-darts-flash in the dependency lock and its libraries in
  the engine fingerprint (member keys of studies run before differ); the SPE11B-4D case of agentic-clrm
  (`clrm.adapters.spe11b4d`) as the second twin.
- 0.3 (2026-10-15): correlated map errors (practical `noise_range_m`) in the update, the
  plume-region gates, `prior_information`, member diagnostics.
  The earlier `noise_range_m`, the summary's one flag and the tool's limits stated; `field` dropped.
  The truth's σ and training split that `run` uses stated; `prior_information` not per step.
  The plume region chosen without the data; `dof_signal`; the independent share of the map
  errors; the truth's map errors and sources recorded, and refused by `run` when they differ;
  whitening equal to the full-covariance update only without localization.
  The twin cases marked below the gridblock ensemble size; `bounds_sigma` a statistical bound and
  no clipped fraction reported; dummy parameters not computable (one field family only).
  The twin cases reported below the size rule without a doubling-test waiver; the 90 % band
  coverage and the member gates (no delivered fraction recorded) listed as not computed.
  About 131 effective data; the 15 October folders; `prior_information` per well series; `run`
  needs the truth's map σ; `LogPermField` to 4,000 cells; no sequential mode or iterative smoother.
  The reading of `prior_information` left to the knowledge skill (keys only); the `bounds_sigma`
  clip blinds the geology alarm on extreme updated scores and cuts the prior's tail at step 1.
- 0.2 (2026-10-14): tooling only: method choice, identifiability, the reading of the gates and
  the sizing rules moved to `data-assimilation-knowledge`; map observations, `truth_overrides`,
  `GeostatField` parameters and the noise-aware coverage gate added.
- 0.1: the first version, with knowledge and tooling mixed (git history).
