# ensemble-study-open-darts

- 0.4 (2026-10-24): `workflows.adapters.egs` (EGS doublets of the fevro model) among the adapters,
  with `geothermal-knowledge` to read first.
- 0.3 (2026-10-15): `LogPermField` `range_m` stated as an e-folding length (practical range
  3·`range_m`); no S2 from `second_order`; a `GeostatField` seed in Morris and Saltelli designs,
  indices without intervals, `energy_fraction` not written; the BHP-limit flag by the
  delivered-mass gate at every report time.
  D of a `MultiplierField` with `groups` stated as `max(groups) + 1`.
  Inputs of the testbench adapters: hashed in the store, not snapshotted.
  The `morris` end levels of normal inputs (about ±7 standard deviations) stated.
  `analysis.json` percentiles at any `n` and failure share, without a range; the small-`n` median
  and range located.
  The bootstrap intervals stated as from 500 resamples, below the knowledge skill's count.
  Design points in `design_points.npy`; `LogPermField` to 4,000 cells; the doublet's Egg fields
  unhashed; `morris` trajectories random, not selected for spread.
- 0.2 (2026-10-14): tooling only: the design, prior, gate and reporting rules moved to
  `reservoir-simulation-knowledge` and `geology-knowledge`; `GeostatField` and the application
  adapters added.
- 0.1: the first version, with knowledge and tooling mixed (git history).
