---
name: production-accounting-open-darts
description: Inspect, interpret, and plot open-DARTS production-accounting CSV tables, including phase rates, cumulative volumes, injected PV, gross/net component recovery, and standard/reservoir-condition comparisons.
---

# Production accounting CSV analysis

Use for saved production-accounting tables and requests to explain their results.
Use the model-workflow skill when simulation setup or execution is also requested.

## Read the table

- Inspect the actual header before selecting columns. Discover available wells,
  phases, components, conditions, and RF columns; these vary between runs.
- Read [column meanings and interpretation](references/columns.md) when selecting
  quantities, assigning units, explaining results, or calculating missing outputs.
- Read only the needed data columns for a plot. Check that the requested columns
  exist, the table is non-empty, and axis/rate values are finite. A NaN GOR when
  oil production is zero is expected; show gaps rather than inventing values.
- For integrations, require finite, strictly increasing reporting times. Identify
  duplicates or restarts before combining runs; do not silently sort or deduplicate.
- Use an existing requested result column directly. If calculations are needed and
  the CSV contains enriched accounting inputs, call
  `darts.tools.production_accounting.calculate_production_accounting` with an
  explicit component list when specified. Explain missing inputs instead of
  substituting zeros or silently rerunning the simulation.

## Plot and explain

- For routine plots, use [scripts/plot_accounting.py](scripts/plot_accounting.py)
  instead of regenerating plotting code. Read [helper usage and examples](references/plotting.md)
  for column selection, exports, multiple runs, and numerical summaries.
- Report relevant final values or peak rates from the helper's summary. Mention
  gross/net overlap when detected. Multiple runs use separate panels with shared
  axes and the same phase/component colors.

- Follow the requested axes and continue the current plot convention in follow-ups.
  Otherwise prefer `injected_pv` when available, then `time`.
- Use red for oil, green for gas, and blue for water (including aqueous/wat
  phase names). Keep each phase colour across wells and reporting conditions.
  For component-only plots, use a consistent colour per component; a component
  name does not by itself identify a phase.
- For condition comparisons, use solid lines for standard conditions and dashed
  lines for reservoir conditions. For RF-only
  comparisons, use solid gross and dashed net. If both distinctions are present,
  separate panels or make the encoding explicit.
- Label the quantity and units: cumulative production is a volume or mass, not a
  rate. Include phase/component and condition/basis in legends. Use the file's
  standard pressure and temperature when reporting numerical conditions.
- Use pandas/Matplotlib for scientific plots. Preserve the source CSV. Save the
  figure in the requested location or task artifact directory, visually inspect
  it, and display it using an absolute image path.
- Support explanations with values from the file. Distinguish observations from
  explanations: gas appearing at a producer is evidence consistent with
  breakthrough, not proof of the origin of every produced molecule.
- Keep plots and calculations scoped to the request. CSV plotting uses pandas and
  Matplotlib; it does not need an initialized reservoir or a compiled engine.

## Invocation examples

- Use $production-accounting-open-darts to plot C1 production mass rate against
  injected PV from the supplied CSV.
- Compare cumulative gas and aqueous production at standard and reservoir
  conditions, with matching phase colours.
- Explain the gross and net CO2 recovery curves using the saved mass totals.
