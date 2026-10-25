---
name: optimization-open-darts
description: Optimize open-DARTS well placement and controls (EOR, gas/CO2 injection, CO2 storage, geothermal and EGS) with the in-repo workflows package; a grid driver over any decisions of an adapter (spacing, azimuth, rates, injector column, WAG schedule) evaluated on common uncertainty scenarios with tool-computed objectives (NPV, CO2 stored, cumulatives, LCOE) and constraints, exhaustive cell placement, feasibility rules, regret, post-validation; adjoint, derivative-free and surrogate drivers are planned. Use for well placement, injection/production strategy, EGS design, NPV, storage or recovery maximization, LCOE minimization; the domain knowledge (formulation, robust objectives, picking a winner, budget) is in optimization-knowledge.
---

# Optimization

Read `optimization-knowledge` first (formulation, robust objectives, the statistics of picking a
winner, budget); this file is how to run the search here.
Read `geothermal-knowledge` first as well for an EGS design.
Preserve existing file line endings; never make line-ending-only changes.

## Invariants

- Invoke only `PYTHONPATH=<repo> <env>/bin/python -m workflows ...` (`workflows/docs/study-substrate.md`).
- Define the objective, constraints and feasibility rules before any run; report the gain over
  the baseline (and the regret against a reference when one exists), not the raw objective alone.
- The objective is computed by the tool (`design.objective`), never by your own scripts over
  member files; every proposed optimum comes from simulations (surrogate values are never results).
- Cumulatives from rates (`cumulative`, `cumulative_oil`) and NPV are integrals over the report
  times (`observations.report_times`, one grid for all candidates); the grid follows the
  report-grid rule the knowledge skill points to. Cumulatives the adapter reports (read with
  `final`) are taken at the last report time.
- One process per simulation; `estimate` before `run`; never read `workflows/evals/truth/`.

## Steps

1. Formulate the problem as the knowledge skill says; `references/problem-formulation.md` maps
   each element to the keys of the tool and the declared limits of the adapters.
2. Decisions that are realization keys of the adapter (spacing and azimuth, rates, an injector
   column, WAG settings, any control): `design.driver = "grid"`, read `references/grid.md` (keys,
   objectives, a complete `study.json`); EGS doublets (depth, stages, rate, fluid) also
   `references/egs.md`. Cell-by-cell placement on the Brugge proxy:
   `references/well-placement.md`. Gradients, surrogates, CVaR: `references/drivers.md` (planned).
3. Write `study.json` (`workflow: "optimize"`), `estimate` (simulations against the budget, refused
   candidates), `run` (it blocks until done and prints the summary).
4. With budget left, refine around the best, on the levels the question allows when it lists them:
   run the study folder again with new decision values (keep the best among them); members already
   simulated are reused while the code is unchanged.
5. Report from `optimize_summary.json` (`references/grid.md`, Output): best decisions with mean,
   standard error and the spread over scenarios the knowledge skill asks for (`p10` and `p90`, or
   below its sample size the median and range, which only `candidates.json` holds), the margin to
   the runner-up, baseline and gain, violations and refused candidates, the quantities the
   question asks for (`final`, `details`), simulations, failures and wall time read from the summary
   files, not from memory; the verdict (resolved or tie) follows the knowledge skill.

## Commands

```bash
PYTHONPATH=<repo> <env>/bin/python -m workflows estimate --spec study.json
PYTHONPATH=<repo> <env>/bin/python -m workflows run      --spec study.json --study runs/<name>
```

Add the environment the adapter's docstring names (the testbench and doublet adapters read
`TESTBENCH_STORE`).

## Figures

`scripts/plot_optimization.py` in the folder of this file draws the candidates of an
`optimize` study (grid: the scenario means over two decisions, `--x`, `--y`), of an ensemble study
swept over the decision variables (`--objective WELL:QUANTITY`, `--time`, `--x`, `--y`), or of a CSV
table. It knows no model: give names, units and scalings yourself, for the key `objective`
(optimize), the quantity (ensemble) or the column (table).

```bash
PYTHONPATH=<repo> <env>/bin/python <skill>/scripts/plot_optimization.py FIGURE runs/<name> \
  --label "objective=Cumulative oil after 100 days" --unit "objective=m3"
```

| Figure | Shows | For |
|---|---|---|
| `map` | objective over the two decision variables; best, top candidates, failed ones, baseline, other wells | where the optimum lies and how sharp it is |
| `ranking` | feasible candidates sorted by objective against the baseline, top five listed | how flat the top is; how many beat the baseline |
| `compare` | a quantity over time for baseline, best and runners-up (placement: cumulative oil, the objective) | how and when the gain arises |
| `animate` | the search in evaluation order with the best so far (MP4 or GIF) | presentations; how fast the search finds the top |

The objective is maximized unless `--minimize`. Output goes to `runs/<name>/figures/` unless
`--out` says otherwise; `--help` lists the options.
