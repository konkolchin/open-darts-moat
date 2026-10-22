---
name: history-matching-open-darts
description: History-match open-DARTS models to well data (rates, BHP, temperature) and map data (time-lapse seismic attributes) with ES-MDA (dageo) through the in-repo workflows package - twin truths, the observation spec and its noise, localization, the gates it reports, figures; adjoint gradients as a verified spike. Use for calibration, data assimilation, inversion or matching production history; the domain knowledge (ensemble size, steps, localization, noise, reading the gates) is in data-assimilation-knowledge.
---

# History matching with `workflows`

Read `data-assimilation-knowledge` first; this file is how to run ES-MDA here. The field to
update is built with `geomodel-open-darts` and seismic maps come from `seismic-monitoring-clrm`,
both of the application repository agentic-clrm. Preserve existing file line endings; never make
line-ending-only changes.

## Invariants

- Invoke only `PYTHONPATH=<repo> <env>/bin/python -m workflows ...` (`workflows/docs/study-substrate.md`).
- Observations are instantaneous well values at report times; interval averages
  (`time_data_report`) are a different quantity and must not be mixed in.
- The noise (`sigma_abs`/`sigma_rel`, `maps.<key>.sigma_abs`) is declared in the spec before the
  run and never changed to pass a gate; the tool holds out the last `held_out_fraction` of the
  report times (default 0.2) and never assimilates them.
- The gates come from `esmda_summary.json` (`references/observations-and-gates.md`), never from
  your own scripts over member files; a statistic of the knowledge skill that the summary lacks
  (listed there) is reported as not computed. The truth of a twin is never read
  (`workflows/evals/truth/`).
- One process per simulation; `estimate` before `run`.

## Steps

1. Check what is implemented (`references/method-selection.md`) and define `observations`
   (`references/observations-and-gates.md`: keys, sign convention, noise, maps).
2. Twin test when real data is not yet available: `truth` draws a hidden truth from the prior with
   a disjoint seed (or with `reference.truth_overrides` for a mis-specified twin), then `run`
   assimilates it with the same `observations` (`noise_range_m` included).
3. Write `study.json` (`workflow: "hm-esmda"`; the `design` keys are in `references/esmda.md`),
   `estimate`, `run`.
4. Report per step from `esmda_summary.json`: chi² on the training data and on its map part,
   held-out RMSE, coverage, spread ratio, the distance to the truth of a twin, chi², held-out RMSE
   and coverage on the plume region of the maps; once, `prior_information` of the prior ensemble;
   `final_chi2_in_band` checks only the last `chi2_train`. What they mean and what remained
   unidentified is the knowledge skill's part.

## Commands

```bash
PYTHONPATH=<repo> <env>/bin/python -m workflows estimate --spec study.json
PYTHONPATH=<repo> <env>/bin/python -m workflows truth    --spec study.json --study runs/<name>
PYTHONPATH=<repo> <env>/bin/python -m workflows run      --spec study.json --study runs/<name>
```

## Figures

`scripts/plot_history_match.py` in the folder of this file draws a finished ES-MDA study. It
knows no model: give names, units and unit conversions yourself (`--label`, `--unit`, `--scale`
for a quantity such as `oil_rate`, or `parameters` for the parameter values).

```bash
PYTHONPATH=<repo> <env>/bin/python <skill>/scripts/plot_history_match.py FIGURE runs/<name> \
  --label "oil_rate=Oil rate" --unit "oil_rate=m3/day" --scale "oil_rate=-1" \
  --label "parameters=log10 permeability" --unit "parameters=log10 mD"
```

| Figure | Shows | For |
|---|---|---|
| `match` | observed data with ±σ (filled: assimilated, open: held out), prior and posterior predictions, the truth of a twin | the main result: fit and prediction of held-out data |
| `steps` | per step: mismatch of every member, held-out error and coverage, spread ratio, distance to the truth | the gates; collapse and overfitting |
| `params` | maps of truth, prior mean, posterior mean and spread (cell field with `geometry.json`), else prior and posterior values per parameter | what the data changed, and where |
| `animate` | predictions and mean field from prior to posterior, step by step (MP4 or GIF) | presentations |

Output goes to `runs/<name>/figures/` unless `--out` says otherwise; `--help` lists the options.

Adjoint gradients: `references/adjoint-hm.md`; the reproducible check is
`workflows/evals/spikes/brugge_adjoint_check.py`.
