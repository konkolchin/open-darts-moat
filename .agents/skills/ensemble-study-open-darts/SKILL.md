---
name: ensemble-study-open-darts
description: Design, run, and analyze ensemble, sensitivity, and uncertainty-quantification studies of open-DARTS models with the in-repo workflows package (LHS, Sobol, Morris, Saltelli designs; isolated per-member runs; resume of finished members; bootstrap percentiles and sensitivity indices). Use for P10/P50/P90, parametric sensitivity, screening, or any request to run many realizations of a model.
---

# Ensemble study

Use this skill when a question needs many simulations of one model under varied inputs.
The `references/` files named below are in the folder of this file; read them, they are short.
Preserve existing file line endings; never make line-ending-only changes.

## Invariants (do not trade these for speed)

- Invoke only `PYTHONPATH=<repo> <env>/bin/python -m workflows ...` (see `workflows/docs/study-substrate.md`).
- One process per simulation, snapshotted inputs, lean outputs; the executor enforces this — do not
  loop `model.run()` in one process to "save time".
- Run `estimate` and state planned simulations, wall time, disk **before** `run`.
- Failed members are journaled and never resampled; report failures with their class.
- Report P10 as the 10th percentile (statistical convention) with its bootstrap interval.
- Never read `workflows/evals/truth/`.

## Steps

1. Read `references/experimental-design.md`; pick the design from the question (screening →
   Morris; variance decomposition → Saltelli; distribution/percentiles → LHS or Sobol).
2. Read `references/priors-and-parameterization.md`; choose families and ranges, prefer log
   scales for permeability and multipliers; keep the dimension small enough for the budget.
3. Write `study.json` (`workflow: "ensemble"`, `design: {"method", "n", "second_order"?}`),
   then `estimate`; adjust `n` (power of two for Sobol/Saltelli) or the parameter set.
4. Smoke first: `run` a copy of the spec with `design.n` 2 (Morris: `n_trajectories` 1; Saltelli:
   `n_base` 1) into its own study folder. Go on only when all its members are ok; `failures` gives the error of a
   failed member (for example an unknown realization key or quantity). These runs count.
5. `run` in the foreground: it returns when every member has finished and prints the analysis and
   its wall time (`elapsed_s`). `analyze` recomputes the analysis of a finished study; on a study
   that is still running it counts the members that have not finished as failed. If interrupted,
   rerun `run` (resume is the default).
6. Report per `references/analysis-and-reporting.md`.

## Commands

```bash
PYTHONPATH=<repo> <env>/bin/python -m workflows estimate --spec study.json
PYTHONPATH=<repo> <env>/bin/python -m workflows run     --spec study.json --study runs/<name>
PYTHONPATH=<repo> <env>/bin/python -m workflows analyze --spec study.json --study runs/<name>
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
Look at every figure you report before you cite it.

Adapters (`model.adapter` in `study.json`): `workflows.adapters.brugge_proxy` (`models/Uniform_Brugge`),
`workflows.adapters.testbench` (Egg and Johansen of a testbench checkout, `model_dir` =
`<testbench>/models/egg` or `.../johansen`, needs `TESTBENCH_STORE`), `workflows.adapters.georising`
(geothermal doublet `models/GeoRising`). The realization keys and the observed quantities of the
last two are listed in their module docstrings (Brugge proxy: `workflows/docs/study-substrate.md`);
read them before writing `study.json`. A parameter reaches a scalar key through `args.target`;
`wells` and `well_ij` take a dict or a list and have no parameter family yet. Limits declared there
(the doublet spacing of 600 to 1,200 m, the Johansen injector BHP cap) belong to the problem: keep
the ranges inside them and never raise them; the adapter refuses a member beyond them. Other models
need a `ModelAdapter` first (`workflows/adapter.py`).

Compute: set `compute.max_workers` to the number of members to run at a time (at most the number of
physical cores). `compute.gpu_workers` of them run on the GPU; above 1 it needs a running NVIDIA MPS
daemon (`workflows/docs/study-substrate.md`) and the study refuses to start without one.
