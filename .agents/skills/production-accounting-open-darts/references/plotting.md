# Plotting helper and examples

Use `scripts/plot_accounting.py` for routine plots. It needs Python with pandas,
NumPy and Matplotlib; it does not import DARTS. Run `--help` for all options.
For requests outside its supported quantities, use a focused plotting script.

## In chat

The agent resolves column names and runs the helper. These prompts can use
"the same CSV" when the file has already been identified in the chat:

- Use $production-accounting-open-darts to plot gross and net C1 recovery
  against injected PV from the same CSV. Export PNG, PDF and SVG.
- Use $production-accounting-open-darts to plot cumulative gas and water
  production at standard and reservoir conditions against injected PV.
- Use $production-accounting-open-darts to plot P1 gas production rates at
  standard and reservoir conditions. Show production as positive.
- Use $production-accounting-open-darts to compare gross and net C1 recovery
  from "C:/runs/base/production_accounting.csv" and
  "C:/runs/modified/production_accounting.csv". Label them Base and Modified.
- Use $production-accounting-open-darts to plot C1 production mass rate
  against time and report its peak value and time.

## PowerShell

Set these absolute paths once (with the environment that contains the packages):

```powershell
$py = "C:/Users/georgehadjisot/AppData/Local/anaconda3/envs/comp11_v3/python.exe"
$plot = "C:/Users/georgehadjisot/Documents/open-DARTS/openDARTS/.agents/skills/production-accounting-open-darts/scripts/plot_accounting.py"
$csv = "C:/Users/georgehadjisot/Documents/open-DARTS/openDARTS/models/2ph_comp/output/production_accounting.csv"
$out = "C:/Users/georgehadjisot/Documents/open-DARTS/openDARTS/models/2ph_comp/output/plots"
```

Recovery and three export formats:

```powershell
& $py $plot $csv --columns RF_mass_gross_C1 RF_mass_net_C1 --x injected_pv --name C1_recovery_vs_injected_pv --formats png pdf svg --output-dir $out
```

Cumulative phase production (quote wildcards so the helper expands them):

```powershell
& $py $plot $csv --columns "cumulative_gas_production_*" "cumulative_aqueous_production_*" --output-dir $out
```

One well, with production shown positive:

```powershell
& $py $plot $csv --columns well_P1_volumetric_rate_gas_at_wh well_P1_volumetric_rate_gas_at_wh_sc --production-positive --name P1_gas_rates_vs_injected_pv --output-dir $out
```

Multiple runs (replace the second CSV path with a real run):

```powershell
& $py $plot $csv "C:/runs/modified/production_accounting.csv" --labels Base Modified --columns RF_mass_gross_C1 RF_mass_net_C1 --name C1_run_comparison --output-dir $out
```

Discover available columns:

```powershell
& $py $plot $csv --list-columns
```

## Outputs and interpretation

- PNG is the default. `--formats png pdf svg` also creates vector exports.
  `--name` sets a filename stem; otherwise selected columns and the x-axis
  form a descriptive name. Set `--output-dir` to the requested destination or
  task artifact directory.
- Every figure has a companion `*_summary.csv` with final values, maxima,
  and x values at the maxima, printed to stdout as well. Report final recovery
  as a percentage when helpful. For rates, report the maximum and its x value;
  for cumulatives, report the final total. These are saved reporting points,
  not interpolated extrema. With raw signed producer rates, the maximum is
  not the largest production magnitude; use `--production-positive` for that.
- Gross/net RF curves that agree at all samples within rtol=1e-6 and atol=1e-10
  are annotated as visually overlapping; the maximum absolute difference is printed and reported in stdout. This numerical agreement
  alone does not establish exactly zero injection.
- Multiple CSVs use separate panels with shared axes and consistent colors.
  They retain their own reporting samples; no interpolation, resampling or
  extrapolation is performed. Require the same selected quantities in all runs.
  Provide meaningful `--labels`; inspect SC metadata before comparing different
  standard-condition definitions.
- Column wildcards select quantities, phases, components, and wells without
  fixed assumptions about names. Choose quantities with matching units in a figure.
  Use separate calls for mass rates, volume rates, and RF.
- Raw well rates retain their signs unless `--production-positive` is passed.
  That option requires constant saved well roles and negates producer rates;
  it never applies abs() or changes net field quantities.
- The source CSV is preserved. Missing selections, non-finite plot data
  (except NaN GOR gaps), and decreasing x values produce errors.
- Inspect the PNG before displaying it. Do not run repository verification for
  ordinary plot requests; validation is needed when the helper itself changes.
