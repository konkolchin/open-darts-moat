---
name: optimization-open-darts
description: Optimize open-DARTS well placement and controls (EOR, gas/CO2 injection, geothermal) with the in-repo workflows package; exhaustive placement (implemented), adjoint and derivative-free drivers, GBT surrogates, robust objectives, feasibility rules, regret gates, post-validation. Use for well placement, injection/production strategy, NPV or recovery maximization, or surrogate-assisted search.
---

# Optimization

Use this skill to maximize a simulated objective over placement or control decisions.
Preserve existing file line endings; never make line-ending-only changes.

## Invariants

- Invoke only `PYTHONPATH=<repo> <env>/bin/python -m workflows ...` (`workflows/docs/study-substrate.md`).
- Define the objective, constraints and feasibility rules before any run; report regret
  against the baseline (and the reference when one exists), not the raw objective alone.
- Every proposed optimum is re-simulated in the substrate (post-validation); surrogate values
  are never reported as results.
- Cumulative quantities are trapezoids of instantaneous rates at report times; make the report
  grid fine enough (≤ 1/10 of the horizon).
- One process per simulation; `estimate` before `run`; never read `workflows/evals/truth/`.

## Steps

1. Read `references/problem-formulation.md`; write down objective, decision variables,
   constraints, horizon, report times, budget.
2. Placement: read `references/well-placement.md`; `design: {"driver": "exhaustive", ...}` is
   implemented. Controls, gradients, surrogates, robust objectives: read `references/drivers.md`
   for status and protocol before promising anything.
3. Write `study.json` (`workflow: "optimize"`), `estimate`, `run`.
4. Report best decision, objective, regret of the baseline, feasibility summary, cost.

## Commands

```bash
PYTHONPATH=<repo> <env>/bin/python -m workflows estimate --spec study.json
PYTHONPATH=<repo> <env>/bin/python -m workflows run      --spec study.json --study runs/<name>
```

## Figures

`scripts/plot_optimization.py` in the folder of this file draws the candidates of an
`optimize` study, of an ensemble study swept over the decision variables (`--objective
WELL:QUANTITY`, `--time`, `--x`, `--y`), or of a CSV table (for objectives computed elsewhere, such
as NPV). It knows no model: give names, units and scalings yourself, for the key `objective`
(placement), the quantity (ensemble) or the column (table).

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
