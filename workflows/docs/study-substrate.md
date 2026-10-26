# Study substrate (`workflows/`): the one reference the three study skills share

Everything a study needs lives in the repo-root package `workflows/` (no install step).

## Invocation (pinned; never bare `python` or `darts`)

```bash
cd <repo>
PYTHONPATH=<repo> <env>/bin/python -m workflows estimate --spec study.json
PYTHONPATH=<repo> <env>/bin/python -m workflows run      --spec study.json --study <dir>
PYTHONPATH=<repo> <env>/bin/python -m workflows truth    --spec study.json --study <dir>   # hm-esmda twins
PYTHONPATH=<repo> <env>/bin/python -m workflows analyze  --spec study.json --study <dir>   # ensemble
```

`<env>` is the session conda environment that has open-DARTS built or installed plus numpy, scipy,
pandas, h5py and jsonschema (dageo for hm-esmda, gstools for `GeostatField`). Each command prints
its JSON result as the last stdout line, with its wall time `elapsed_s`. `run` blocks until the
study is finished and resumes by default (a member is skipped when its `result.json` carries the
same `member_key`: adapter, inputs, engine, realization, report times, observations, code);
`--no-resume` reruns every member. The code enters by the compiled darts libraries and the content
of the Python sources: for the repositories of `workflows`, of the adapter module and of the model
directory the commit and the `*.py` files that differ from it (tracked and untracked), for a
source outside git (a copied checkout, from the directory with its `.commit` file down) all its
`*.py` files, and the installed `darts/*.py`. An edit of any of these sources reruns the members;
a documentation edit, a file-mode change or a move of the checkout does not. The compiled
libraries of open-darts-flash enter `member_key` with those of darts (`engine_fingerprint`); the
other installed packages (CoolProp, numpy, scipy, gstools) do not, and
`provenance.dependency_lock` in `manifest.json` records their versions: after upgrading one, run
with `--no-resume`. A source edit while members run
does not stop them: the command fails when the running batch has finished (all members of an
ensemble or an optimization, or one ES-MDA wave), removes the results of the members it ran and
prints a traceback (exit status 1, no JSON line); run it again on unchanged sources. `run` and
`truth` write the uncommitted changes to `<study>/provenance/<command>/<repository>.patch` (one
file per repository that has any; older patches of the same command are removed) and the commits
and file hashes to `manifest.json`, so the source of a study can be replayed from the commits and
the patches; `estimate` and `analyze` write neither.
`run`, `truth` and `analyze` hold `<study>/.lock`: a second command on the same study waits for the
first (a line on stderr) and then proceeds, and the members of a stopped or killed run end with it,
so members are never simulated twice and a study is never analyzed half-finished. In a study
without results one member runs alone first; if it fails, the others are not run (`n_not_run`;
ensemble and optimize exit with status 3). Spec problems, including realization keys (targets and
derived keys) the adapter does not accept, are reported before anything runs
(`"error": "invalid study spec"`, `problems`, exit status 2); fix them and run `estimate` again.
The keys of an hm-esmda `design` are checked when the spec is loaded (table below). Progress lines go to stderr.

## Study spec (`study.json`, schema `workflows/spec.py:STUDY_SCHEMA`)

| Field | Meaning |
|---|---|
| `name`, `workflow` | `ensemble`, `hm-esmda`, `optimize` are implemented; `hm-adjoint` is reserved (spike only) |
| `model` | `{"model_dir", "adapter"}`; adapter = dotted module exposing `Adapter(ModelAdapter)`, which imports and builds the model itself; the schema also accepts `module`, `cls` and `kwargs`, which no adapter or workflow reads and `member_key` omits: leave them out |
| `parameters` | list of `{"name", "family", "args"}` (empty only in optimize: one deterministic scenario); families in `workflows/members.py`: `ScalarParam(low, high)`, `IndexParam(low, high)` (integers, for supplied realizations), `LogScalarParam`, `MultiplierField(n, sigma_log10, groups)`, `LogPermField(mean_log10, sigma_log10, range_m, n_components)` (a Gaussian log10-permeability field with exponential covariance exp(-d/`range_m`): `range_m` is the e-folding length, the practical range, correlation 0.05, is 3·`range_m`), `GeostatField(mean, std, range_m, azimuth_deg, model, transform, bounds, trend, derive)` (a correlated field on the cell centroids of the adapter's `geometry()`, one seed coordinate, `range_m` practical ranges; the skill `geomodel-open-darts` of the application repository agentic-clrm); `args.target` selects the realization key (Brugge proxy: `tran_multiplier`, `wi_multiplier`, `poro`, `bhp`, `permx`, `well_xyz`; other adapters: module docstring) |
| `seed_root` | one integer; all streams derive from it (`SeedLedger`: design, geology, observation_noise, assimilation, optimizer, surrogate, agent) |
| `observations` | `wells`, `quantities` (Brugge proxy: `oil_rate`, `wat_rate`, `gas_rate`, `bhp`, `bht`; other adapters: module docstring), `report_times` (days), `held_out_fraction`, `sigma_abs` (a number, or one per quantity or series, the series' own first: `{"bhp": 0.25, "INJ:bhp": 1.0, "sg": 0.05}`; every observed series needs one, other keys are refused)/`sigma_rel`/`sigma_floor`; `maps` = `{"<well>:<quantity>": {"sigma_abs", "noise_range_m"}}`, map quantities an adapter returns as one vector per map time (`map_times`: the vintages, an increasing subset of `report_times`, default every report time; the application's `clrm.adapters.johansen4d`: `SEIS:dip_rel`, `SEIS:time_shift_ms`), with errors correlated within a vintage: Gaussian over the practical range `noise_range_m` (correlation 0.05 at that distance) on 95 % of the variance, independent per element on the rest (`esmda.MAP_NUGGET`); ensemble analysis skips them, hm-esmda assimilates them with that error covariance (the update whitens the map data) |
| `design` | workflow-specific (see the skill); optimize: `driver` `grid` (`decisions`, `objective`, `n_scenarios`, `constraints`, `feasible_share`, `baseline`) or `exhaustive`; hm-esmda: `ne`, `n_steps`, `alphas`, `localization_length_m`, `bounds_sigma`, checked when the spec is loaded: any other key (a `reference` or `compute` placed here included), a missing `ne` or `n_steps` or one that is not a positive whole number, `alphas` that are neither one positive factor per step with inverses summing to 1 nor the integer `n_steps`, a negative `localization_length_m`, a `bounds_sigma` that is null or not positive, and any infinite value are spec problems |
| `reference` | optional; hm-esmda: `truth_seed_index`, `truth_overrides` = family args of a mis-specified twin truth |
| `compute` | `walltime_s`, `max_workers`, `gpu_workers`, `threads_per_member`, `retries`, `memory_per_member_gb` |

`model.model_dir` may name an environment variable (`$WORKFLOWS_TESTBENCH/models/johansen`), expanded
when the spec is loaded.

Older twin truths: a `truth/truth.json` with no `map_errors` and no `sources` entry was drawn by
earlier code, and `run` refuses it whatever the date of its `truth` event; make the truth again in
a new folder instead of resuming one. The date of that event (`ts` in `journal.jsonl`) tells how
its map noise was drawn. Before 15 October 2026 (`esmda_summary.json`: `gates_version` 0.1.0),
`noise_range_m` was the length L of exp(-d²/L²), a practical range of √3·L ≈ 1.73 L (their
1,500 m is a practical range of 2,600 m), without the independent share, and the update treated
the map errors as independent; the truths of `clrm.adapters.johansen4d` made then used isothermal
fluid moduli. Draw them again with `noise_range_m` √3 times the recorded value (2,600 m for
1,500 m) for nearly the same noise. On 15 October 2026 (`gates_version` 0.2.0 with `map_errors`,
no `dof_signal`; patches directly under `provenance/`), `noise_range_m` was the practical range,
as now, but without the independent share, in the truth and in the whitened update: draw them
again with the same `noise_range_m`.

Identities: `workflow_run_hash` (spec), `truth_generation_hash`
(adds provenance), `score_version`; all recorded in `manifest.json`.

## Adapters (`workflows/adapter.py`)

One `ModelAdapter` per model: `input_patterns`, `rebuild_scope` (which realization keys need a
fresh build), `member_seconds`, `build(paths, realization)`, `apply(model, realization)`,
`run(model, report_times)`, `observe(model, observation)`; for optimize studies `objectives`
(objectives beyond `workflows/objectives.py`) and `infeasible(realization)` (why a candidate breaks a
rule of the model; refused candidates are not simulated). Shipped: `workflows.adapters.brugge_proxy`
for `models/Uniform_Brugge` (431 cells, ~10 s per member, BHP-controlled wells),
`workflows.adapters.testbench` for the Egg and Johansen models and the CO2-WAG bed on UNISIM-I-D of
an open-DARTS testbench checkout (`model_dir` = `<testbench>/models/egg`, `.../johansen` or
`.../unisim`, data from `TESTBENCH_STORE`), `workflows.adapters.georising` for the geothermal
doublet `models/GeoRising` (objective `heat_npv`) and `workflows.adapters.egs` for the EGS doublets
of the fevro model (`model_dir` a fevro folder; objective `lcoe`, minimized). The realization keys
and observed quantities of the last three are listed in their module docstrings, those of the
Brugge proxy in the table above; `estimate`, `run` and `truth` refuse, in every workflow, a
realization key (a target or a derived key) that the adapter does not declare. For any other model
write an adapter first and prove it with one member before designing a study.

## Execution model (invariants, not tunables)

- One fresh process per simulation (`IsolatedExecutor`): perm/relperm/PVT edits are not safe in-place.
  `max_workers` members run in parallel processes; `nproc` in a shell with `OMP_NUM_THREADS=1`
  reports 1, not the cores (`python -c "import os; print(len(os.sched_getaffinity(0)))"`).
- Inputs are snapshotted read-only once (`inputs/`) and staged per member by symlink; the member
  writes only inside `members/<id>/`. `workflows.adapters.testbench` and the adapters built on it
  (`clrm.adapters.johansen4d`) copy and stage nothing: they hash the `TESTBENCH_STORE` files in
  place (`inputs/snapshot.json`) and their members read the store, so a study replays only with a
  store of the same content (its path is not recorded; the file hashes are, in the manifest and in
  `member_key`).
- Lean outputs: no VTK, no spreadsheets, `store_well_time_data(save_output_files=False)`.
- Walltime kill + retries with distinct attempt ids; a retry with more threads is a
  non-equivalent attempt and is journaled as such.
- GPU members: of `max_workers` members at a time, `gpu_workers` run on the GPU and the others on
  CPU cores with the GPU hidden; a failed GPU member is retried on a CPU; every attempt records its
  platform. Members share a GPU only under NVIDIA MPS: start the daemon before the study
  (`nvidia-cuda-mps-control -d`, with `CUDA_MPS_PIPE_DIRECTORY` set to a short path) and launch
  the study from that environment; with `gpu_workers` above 1 a study refuses to start without
  the daemon. CPU and GPU results agree to solver tolerance only.
- `journal.jsonl` is append-only; `manifest.json` holds identities, provenance, seeds, design.
- Observations: instantaneous well rows at report times in the simulator's sign convention
  (production rates are negative on the Brugge proxy; `cumulative_production` flips the sign);
  `time_data_report` averages over intervals and is a different quantity.
- Cost gate: run `estimate` and report planned simulations, wall time and disk before `run`.
- Launch studies through the CLI or a script file, never from stdin or an interactive session:
  the executor spawns workers that re-import the main module.
- Never read `workflows/evals/truth/` or any file named as a truth; results are compared by the evaluator.

## Outputs

| Workflow | Files under `--study` |
|---|---|
| all | `study.json`, `manifest.json`, `journal.jsonl`, `inputs/`, `members/<id>/result.json` (the observation, and `diagnostics` an adapter records besides the declared data), `provenance/<command>/<repository>.patch` (uncommitted source changes of `truth` and `run`) |
| ensemble | `design_points.npy`, `analysis.json` (percentiles with bootstrap CI at every report time, Morris/Sobol indices at the last when designed; failed and not-run members) |
| hm-esmda | `truth/truth.json` (twin only: the truth's parameter vector, clean and noisy data, the data layout with `entries` (`[key, k, j]`: `k` the index of the report time, `j` the map element or -1 for a well series; map entries only at the map times) and `map_sizes`, the per-datum σ and training split that `run` assimilates with, the map-error model `map_errors` and the `sources` it was drawn with; `run` refuses a truth whose map errors or source fingerprint differ from its own), `params_step<k>.npy` (the smoother's parameters per member: the scores of a `GeostatField`, the log10 values of a `LogPermField`) and `data_step<k>.npy` per step (flat under the study directory), `esmda_summary.json` (per-step chi² on the training data and on its map part, held-out RMSE, coverage of the held-out data by the noise-blurred ensemble, spread ratio; with maps, the same on the plume region: the map elements where a tenth of the prior members exceed 1σ, chosen without the data; `prior_information` of the training data per well series (`<well>:<quantity>`), per map quantity and in all (`all`; held-out data excluded): the directions of the noise-whitened prior-predictive spread above the noise, the largest squared singular value and `dof_signal`, the sum of s²/(1+s²); `map_errors`: `correlated (whitened in the update)` or `independent`), `geometry.json` (cell centroids, trends, wells, and `maps`: the positions of the map data) |
| optimize | `candidates.json`, `optimize_summary.json`; grid: every candidate's decisions, scenario statistics of the objective and members, the best and top five, the paired margin to the runner-up, baseline and gain, refused candidates; exhaustive: baseline, best, `regret_of_baseline`, `geometry.json` |

Figures: `scripts/plot_ensemble.py`, `plot_history_match.py` and `plot_optimization.py` of the
three study skills read these files and write `figures/` in the study directory; the shared style
and command line are in `workflows/plotting.py`.

Fast tests: `PYTHONPATH=<repo> <env>/bin/python -m unittest discover -s workflows/tests -t .`;
simulator-backed tests add `WORKFLOWS_RUN_DARTS=1`.
