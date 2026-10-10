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
pandas, h5py and jsonschema (dageo for hm-esmda). Each command prints its JSON result as the last stdout line, with
its wall time `elapsed_s`. `run` blocks until the study is finished and resumes by default (a member
is skipped when its `result.json` carries the same `member_key`: adapter, inputs, engine,
realization, report times, observations); `--no-resume` reruns every member. The key holds the
adapter's module name and the compiled libraries, not Python sources: after an edit of an adapter,
of a model module outside the snapshot or of `darts/*.py`, use `--no-resume`.
`run`, `truth` and `analyze` hold `<study>/.lock`: a second command on the same study waits for the
first (a line on stderr) and then proceeds, and the members of a stopped or killed run end with it,
so members are never simulated twice and a study is never analyzed half-finished. In a study
without results one member runs alone first; if it fails, the others are not run (`n_not_run`;
ensemble and optimize exit with status 3). Spec problems, including parameter targets the adapter
does not accept, are reported before anything runs (`"error": "invalid study spec"`, `problems`,
exit status 2); fix them and run `estimate` again. Progress lines go to stderr.

## Study spec (`study.json`, schema `workflows/spec.py:STUDY_SCHEMA`)

| Field | Meaning |
|---|---|
| `name`, `workflow` | `ensemble`, `hm-esmda`, `optimize` are implemented; `hm-adjoint` is reserved (spike only) |
| `model` | `{"model_dir", "adapter", "module"="model", "cls"="Model", "kwargs"}`; adapter = dotted module exposing `Adapter(ModelAdapter)` |
| `parameters` | list of `{"name", "family", "args"}` (empty only in optimize: one deterministic scenario); families in `workflows/members.py`: `ScalarParam(low, high)`, `IndexParam(low, high)` (integers, for supplied realizations), `LogScalarParam`, `MultiplierField(n, sigma_log10, groups)`, `LogPermField(mean_log10, sigma_log10, range_m, n_components)`; `args.target` selects the realization key (Brugge proxy: `tran_multiplier`, `wi_multiplier`, `poro`, `bhp`, `permx`, `well_xyz`; other adapters: module docstring) |
| `seed_root` | one integer; all streams derive from it (`SeedLedger`: design, geology, observation_noise, assimilation, optimizer, surrogate, agent) |
| `observations` | `wells`, `quantities` (Brugge proxy: `oil_rate`, `wat_rate`, `gas_rate`, `bhp`, `bht`; other adapters: module docstring), `report_times` (days), `held_out_fraction`, `sigma_abs`/`sigma_rel`/`sigma_floor` |
| `design` | workflow-specific (see the skill); optimize: `driver` `grid` (`decisions`, `objective`, `n_scenarios`, `constraints`, `feasible_share`, `baseline`) or `exhaustive`; `reference` optional; `compute` = `walltime_s`, `max_workers`, `gpu_workers`, `threads_per_member`, `retries`, `memory_per_member_gb` |

Identities: `workflow_run_hash` (spec), `truth_generation_hash`
(adds provenance), `score_version`; all recorded in `manifest.json`.

## Adapters (`workflows/adapter.py`)

One `ModelAdapter` per model: `input_patterns`, `rebuild_scope` (which realization keys need a
fresh build), `member_seconds`, `build(paths, realization)`, `apply(model, realization)`,
`run(model, report_times)`, `observe(model, observation)`; for optimize studies `objectives`
(objectives beyond `workflows/objectives.py`) and `infeasible(realization)` (why a candidate breaks a
rule of the model; refused candidates are not simulated). Shipped: `workflows.adapters.brugge_proxy`
for `models/Uniform_Brugge` (431 cells, ~10 s per member, BHP-controlled wells) and
`workflows.adapters.testbench` for the Egg and Johansen models and the CO2-WAG bed on UNISIM-I-D of
an open-DARTS testbench checkout (`model_dir` = `<testbench>/models/egg`, `.../johansen` or
`.../unisim`, data from `TESTBENCH_STORE`) and `workflows.adapters.georising` for the geothermal
doublet `models/GeoRising` (objective `heat_npv`). The realization keys
and observed quantities of the last two are listed in their module docstrings, those of the Brugge
proxy in the table above; `estimate` and `run` refuse an ensemble parameter target that the
adapter does not declare. For
any other model write an adapter first and prove it with one member before designing a study.

## Execution model (invariants, not tunables)

- One fresh process per simulation (`IsolatedExecutor`): perm/relperm/PVT edits are not safe in-place.
  `max_workers` members run in parallel processes; `nproc` in a shell with `OMP_NUM_THREADS=1`
  reports 1, not the cores (`python -c "import os; print(len(os.sched_getaffinity(0)))"`).
- Inputs are snapshotted read-only once (`inputs/`) and staged per member by symlink; the member
  writes only inside `members/<id>/`.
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
| all | `study.json`, `manifest.json`, `journal.jsonl`, `inputs/`, `members/<id>/result.json` |
| ensemble | `design_points.npy`, `analysis.json` (percentiles with bootstrap CI at every report time, Morris/Sobol indices at the last when designed; failed and not-run members) |
| hm-esmda | `truth/truth.json` (twin only), `params_step<k>.npy` and `data_step<k>.npy` per step (flat under the study directory), `esmda_summary.json` (per-step chi², held-out RMSE, coverage, spread ratio), `geometry.json` (cell centroids and wells) |
| optimize | `candidates.json`, `optimize_summary.json`; grid: every candidate's decisions, scenario statistics of the objective and members, the best and top five, the paired margin to the runner-up, baseline and gain, refused candidates; exhaustive: baseline, best, `regret_of_baseline`, `geometry.json` |

Figures: `scripts/plot_ensemble.py`, `plot_history_match.py` and `plot_optimization.py` of the
three study skills read these files and write `figures/` in the study directory; the shared style
and command line are in `workflows/plotting.py`.

Fast tests: `PYTHONPATH=<repo> <env>/bin/python -m unittest discover -s workflows/tests -t .`;
simulator-backed tests add `WORKFLOWS_RUN_DARTS=1`.
