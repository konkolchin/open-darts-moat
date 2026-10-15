# Production accounting column reference

Discover names from the CSV. The definitions below describe the current
`darts/tools/production_accounting.py`; consult that implementation when a file's
schema or provenance differs. Do not assume a fixed set of phases or components.
`C7-C80`, for example, can be one literal pseudo-component name.

## Names and units

`{w}` is a well name, `{p}` a phase, `{c}` a fluid component, and `{k}` is `rc` or
`sc`. A component and a phase are different quantities, even when similarly named.

| Column pattern | Meaning | Units |
|---|---|---|
| `time` | Reporting time | day |
| `injected_pv` | Cumulative total injected RC volume / initial pore volume | dimensionless |
| `VRR` | Total RC injection rate / total RC production rate | dimensionless |
| `well_{w}_BHP`, `well_{w}_BHT` | Bottom-hole pressure and temperature | bar, K |
| `well_{w}_perf_{i}_{r}_rate_{s}` | Rate at perforation i | depends on r |
| `well_{w}_{r}_rate_{s}_by_sum_perfs` | Rate summed over perforations | depends on r |
| `well_{w}_{r}_rate_{s}_at_wh` | Wellhead rate | depends on r |
| `well_{w}_volumetric_rate_{p}_at_wh_sc` | Phase rate after a standard-condition flash | m3/day |
| `well_{w}_molar_fraction_{c}` | Component fraction in the well stream | dimensionless |
| `field_{p}_{d}_rate_{k}` | Phase field rate | m3/day |
| `cumulative_{p}_{d}_{k}` | Integrated phase field volume | m3 |
| `field_{c}_{d}_mass_rate` | Component field mass rate | kg/day |
| `cumulative_produced_mass_{c}` | Produced component mass | kg |
| `cumulative_injected_mass_{c}` | Injected component mass | kg |
| `cumulative_net_produced_mass_{c}` | Produced minus injected component mass | kg |
| `RF_mass_gross_{c}`, `RF_mass_net_{c}` | Component mass recovery | dimensionless |
| `RF_volume_gross_{b}`, `RF_volume_net_{b}` | Oil volume recovery; b = simple/compositional | dimensionless |
| `well_{w}_GOR_m3_m3`, `field_GOR_m3_m3` | Standard-condition gas/oil rate ratio | m3/m3 |
| `well_{w}_GOR_scf_bbl`, `field_GOR_scf_bbl` | The same gas/oil rate ratio in field units | scf/bbl |

For raw rates, r = molar (kmol/day), mass (kg/day), or volumetric (m3/day).
s is a phase for phase rates or a component for component molar/mass rates.
For phase accounting, d = production, injection, or net_production. Component
mass-rate output has production and injection columns; its net quantity is saved
as cumulative net produced mass.

`rc` field totals use the existing `_at_wh` phase volumetric rates; `sc` totals use
`_at_wh_sc`. These are the code's reporting bases. Standard conditions are
recorded in `standard_pressure` [bar] and `standard_temperature` [K]; do not assume
universal standard values or treat RC volume and SC volume as interchangeable.

## Inventory and metadata

- `initial_pore_volume` [m3].
- `initial_mass_{c}` [kg] across all initial fluid phases.
- `initial_volume_{p}_rc` [m3].
- `molecular_weight_{c}` [kg/kmol].
- `well_{w}_role`: producer or injector.
- `STOIIP_compositional` [m3]: initial oil flashed to standard conditions.
- `STOIIP_simple` [m3], when supplied: initial RC oil volume / formation-volume factor.

These values repeat across rows to support ordinary DataFrame/CSV storage. Never
sum repeated initial inventory rows. Check constancy before using an inventory as
a denominator. A table may contain raw rates and inventories for every component
but calculated RF for only a selected subset. `components=None` selects the
heaviest component using the saved molecular weights.

## Interpretation

- Raw well rates use positive injection and negative production. Field production
  is sign-adjusted according to well roles. Preserve signs in net results.
- Gross component RF = cumulative produced mass / initial component mass.
- Net component RF = (cumulative produced mass - cumulative injected mass) /
  initial component mass. Negative net RF indicates net addition through the
  accounted wells, not a failed calculation. Never apply abs() or clip it to zero.
- Gross RF does not distinguish originally resident material from injected material
  of the same component. It can exceed one; source attribution requires additional
  information such as a tracer.
- Under a wells-only conservative component balance, current inventory is initial
  inventory + injected mass - produced mass. Compare with an independently
  calculated inventory before claiming material-balance closure.
- Volume RF uses standard-condition oil volume and the matching STOIIP denominator.
  Subtract the same phase at the same conditions for net volume production.
- Field GOR is the ratio of summed producer gas and oil rates, not the mean of
  individual well ratios. NaN for zero oil production and VRR with no positive
  production is intentional. Oil RF/GOR may be absent in gas/aqueous models.
- Cumulatives start at zero at the first saved reporting time, which may be later
  than simulation time zero. The reporting API defaults to trapezoidal integration;
  left/right integration are also available. Do not integrate an existing
  cumulative column again or change the convention silently.

## Recalculate only when needed

```python
from darts.tools.production_accounting import calculate_production_accounting

accounting = calculate_production_accounting(csv_path, components=["C1"])
```

This requires the enriched rate/inventory/role columns saved by
`output.store_well_time_data(production_accounting=True)`. It does not repeat
flashes. Changing standard pressure or temperature requires preparing new
standard-condition rates and STOIIP with the fluid evaluators, not editing metadata.
