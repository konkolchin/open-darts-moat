---
name: ensemble-study-open-darts
description: Run ensemble, sensitivity, and uncertainty-quantification studies of open-DARTS models with the in-repo workflows package (LHS, Sobol, Morris, Saltelli designs; isolated per-member runs; resume of finished members; bootstrap percentiles and sensitivity indices; figures). Use for P10/P50/P90, parametric sensitivity, screening, or any request to run many realizations of a model; the domain knowledge (which design and size, which prior, what to report) is in reservoir-simulation-knowledge.
---

# Ensemble study with `workflows`

Read `reservoir-simulation-knowledge` first (designs and sample sizes, priors, member gates,
reporting); members with generated property fields also need `geology-knowledge` and
`geomodel-open-darts` of the application repository agentic-clrm. This file is how to run the
study here. The `references/` files named
below are in the folder of this file. Preserve existing file line endings; never make
line-ending-only changes.

## Invariants (do not trade these for speed)

- Invoke only `PYTHONPATH=<repo> <env>/bin/python -m workflows ...` (see `workflows/docs/study-substrate.md`).
- One process per simulation, snapshotted inputs (the testbench adapters hash their store files in
  place instead), lean outputs; the executor enforces this — do not
  loop `model.run()` in one process to "save time". The doublet adapter's Egg fields are neither
  snapshotted nor hashed, so a changed field goes unnoticed and finished members are reused: keep
  the store unchanged during and between the runs of a study.
- Run `estimate` and state planned simulations, wall time, disk **before** `run`.
- Failed members are journaled and never resampled; report failures with their class.
- Percentiles, intervals and indices come from `analysis.json`; never recompute them by hand.
- Never read `workflows/evals/truth/`.

## Steps

1. Pick the design the knowledge skill prescribes; `references/experimental-design.md` gives its
   keys and simulation counts. Pick the parameter families and the keys they reach
   (`references/priors-and-parameterization.md`).
2. Write `study.json` (example below), then `estimate`: it checks the spec and the parameter
   targets against the adapter and lists the problems it finds (exit status 2; fix them and run
   it again), else prints the planned simulations; adjust `n` (power of two for Sobol/Saltelli)
   or the parameter set.
3. `run` in the foreground: it returns when every member has finished and prints the analysis and
   its wall time (`elapsed_s`); progress lines go to stderr. In a new study the first member runs
   alone and its failure stops the run (exit status 3, the error in `failures`), so no separate
   smoke study is needed. A run takes minutes: if your tool returns before it ends, wait for that
   command, or issue the same command again: it waits for the running study and then reuses its
   finished members (also after an interruption). Never start a second copy in the background.
4. Report from the output; `references/analysis-and-reporting.md` says where each number is.

## Commands

```bash
PYTHONPATH=<repo> <env>/bin/python -m workflows estimate --spec study.json
PYTHONPATH=<repo> <env>/bin/python -m workflows run     --spec study.json --study runs/<name>
PYTHONPATH=<repo> <env>/bin/python -m workflows analyze --spec study.json --study runs/<name>
```

A complete `study.json` (Brugge proxy; keys and quantities of other models: Adapters below). Report
times are days from the start; the adapter runs the model to each of them, whatever the model's
own schedule. Morris instead of LHS: `"design": {"method": "morris", "n_trajectories": 10}`.

```json
{"name": "ens", "workflow": "ensemble", "seed_root": 11,
 "model": {"model_dir": "<repo>/models/Uniform_Brugge", "adapter": "workflows.adapters.brugge_proxy"},
 "parameters": [
  {"name": "tm", "family": "LogScalarParam", "args": {"target": "tran_multiplier", "low": 0.5, "high": 2.0}},
  {"name": "wi", "family": "LogScalarParam", "args": {"target": "wi_multiplier", "low": 0.5, "high": 2.0}}],
 "observations": {"wells": ["P1", "P2"], "quantities": ["oil_rate"], "report_times": [20, 40, 60]},
 "design": {"method": "lhs", "n": 8},
 "compute": {"max_workers": 4, "gpu_workers": 0}}
```

## Figures

`scripts/plot_ensemble.py` in the folder of this file draws a finished study. It knows no model:
give names, units and unit conversions of quantities and inputs yourself.

```bash
PYTHONPATH=<repo> <env>/bin/python <skill>/scripts/plot_ensemble.py FIGURE runs/<name> \
  --quantity PRD:BHT --label "PRD:BHT=Production temperature" --unit "BHT=°C" \
  --scale "BHT=1,-273.15" --time-scale 0.0027379 --time-label "Time [years]"
```

| Figure | Shows | For |
|---|---|---|
| `fan` | members, P10 to P90 band and P50 over time; bootstrap intervals at the final time | uncertainty over time (two or more report times) |
| `dist` | cumulative distribution at `--time`; P10, P50, P90 with their intervals | the reported percentiles and whether `n` suffices |
| `sensitivity` | Morris μ* ranking and μ*–σ plane, or Sobol S1 and ST | screening (Morris) and variance shares (Saltelli) |
| `scatter` | the quantity against each scalar input, with the Spearman ρ | direction and shape of the effects (LHS, Sobol) |
| `animate` | members as they finished, percentiles settling (MP4 or GIF, last frame as PNG) | presentations; convergence of the percentiles |

Output goes to `runs/<name>/figures/` unless `--out` says otherwise; `--help` lists the options.
Check the names, units and scales you gave; numbers you report come from the analysis, not from
a figure.

Adapters (`model.adapter` in `study.json`): `workflows.adapters.brugge_proxy` (`models/Uniform_Brugge`),
`workflows.adapters.testbench` (Egg and Johansen of a testbench checkout, `model_dir` =
`<testbench>/models/egg` or `.../johansen`, needs `TESTBENCH_STORE`; `$WORKFLOWS_TESTBENCH` in
`model_dir` is expanded), `workflows.adapters.georising` (geothermal doublet `models/GeoRising`),
`workflows.adapters.egs` (EGS doublets in a fevro `model_dir`; read `geothermal-knowledge` first),
and the adapters of the application repository (`clrm.adapters.johansen4d`: Johansen with seismic
maps). The realization keys and the observed quantities of the testbench and doublet adapters are
listed in their module docstrings (Brugge proxy: `workflows/docs/study-substrate.md`); read them
before writing `study.json`. A parameter reaches a scalar key through `args.target`; `wells` and
`well_ij` take a dict or a list and have no parameter family yet. Limits declared there (the
doublet spacing of 600 to 1,200 m, the Johansen injector BHP cap) belong to the problem: keep the
ranges inside them and never raise them; the adapter refuses a member beyond them. Other models
need a `ModelAdapter` first (`workflows/adapter.py`).

Compute: set `compute.max_workers` to the number of members to run at a time (at most the number of
physical cores). `compute.gpu_workers` of them run on the GPU; above 1 it needs a running NVIDIA MPS
daemon (`workflows/docs/study-substrate.md`) and the study refuses to start without one.
