# Parameter families (`parameters` in `study.json`)

| Family (`workflows/members.py`) | Arguments | Draws |
|---|---|---|
| `ScalarParam` | `target`, `low`, `high` | uniform |
| `LogScalarParam` | `target`, `low`, `high` | uniform in log10 |
| `IndexParam` | `target` (default `realization`), `low`, `high` | equally likely integers, for supplied realizations |
| `MultiplierField` | `n`, `sigma_log10`, `groups` | log-normal multipliers per group |
| `LogPermField` | `mean_log10`, `sigma_log10`, `range_m`, `n_components` | Gaussian log10-permeability field on the cell centroids with exponential covariance exp(-d/`range_m`), Karhunen–Loève truncated to `n_components` (the variance share of the kept modes is not written to the study outputs); at most 4,000 cells (a dense expansion; `estimate` does not check it, `run` stops with a ValueError): larger grids use `GeostatField` |
| `GeostatField` | see `geomodel-open-darts` of the application repository agentic-clrm | property field around a trend of the adapter's geometry, derived permeability; `range_m` are practical ranges |

`range_m` of `LogPermField` is the e-folding length of its covariance, not a practical range: the
correlation is 0.37 at `range_m` and 0.05 at 3·`range_m`, so a practical range R (the convention
of `geology-knowledge` and of `GeostatField`) is `range_m` = R/3.

Defaults: `LogPermField(mean_log10=log10(500)=2.69897, sigma_log10=0.3, range_m=1000, n_components=10)`,
a practical range of 3,000 m. Leave a default implicit or copy it exactly; rounding it (2.7 for
2.69897) changes every realization by 0.2 % and breaks comparability with other studies of the
same design.

A scalar family reaches a realization key of the adapter through `args.target`, for example
`{"name": "perm", "family": "LogScalarParam", "args": {"target": "perm_mult", "low": 0.5, "high": 3.2}}`.
The keys and their limits are in the adapter's module docstring (`estimate` refuses an unknown
key); the Brugge proxy's keys and their cost (`rebuild_scope`):

| Target | Applies to | Cost |
|---|---|---|
| `tran_multiplier`, `wi_multiplier`, `poro`, `bhp` | mesh transmissibility, well index, porosity, well BHP | cheap: apply + reset |
| `permx` | full permeability field | rebuild (mesh, wells) |
| `well_xyz` | well location by name | rebuild |
| relperm/PVT | not exposed as families yet | new process and OBL points |
