# Well placement on a cell grid (`design.driver = "exhaustive"`)

This driver relocates a well of the Brugge proxy over its cells. For adapters that take the well
position as a decision key (the Johansen injector column `well_ij`, the doublet `spacing_m` and
`azimuth_deg`) use `design.driver = "grid"` (`references/grid.md`).

Design keys: `well` (name to relocate), `objective` (only `cumulative_oil` is implemented; the
key is echoed, not switched on), `min_spacing_m`, `max_candidates` (seeded subset; omit for all
feasible cells), `n_candidates` (the expected number of feasible cells; only `estimate` reads it),
`producers` (the wells whose oil rates the objective sums; default: `observations.wells`).
`estimate` needs `max_candidates` or `n_candidates`, since the feasible cells are known only once
the geometry is built; with neither it stops with a ValueError, not with a list of spec problems.
`parameters`: `[]` (the driver takes the well from `design.well`). Observations give the wells,
quantities and report times.

Procedure (`workflows/optimize.py`): candidates = all active cells at ≥ `min_spacing_m` from
every other well; baseline + each candidate simulated in isolated processes; `candidates.json`
holds every objective; `optimize_summary.json` the best and the baseline regret.

Cost: `1 + n_candidates` simulations (431 cells on the proxy → about 1.2 h serial at 10 s each;
`max_workers` parallelizes). Full-field beds (tens of thousands of cells) need a subset or a
surrogate — see `drivers.md`.

Rules:
- One `observations.report_times` serves the baseline and every candidate, and the objective
  integrates the producers' oil rates over it; the grid follows the report-grid rule that
  `optimization-knowledge` points to.
- Relocating a well keeps its controls; say so, or add a control study.
- Vertical wells only (the adapter overrides the well's x, y and keeps the perforation logic
  of the model).
- `optimize_summary.json` gives the best cell with its centroid (`best.cell`, `best.xyz`); the top
  five are the feasible rows of `candidates.json` other than the baseline, ranked by `objective`
  (the `ranking` figure lists them); whether the top is resolved follows the knowledge skill.
