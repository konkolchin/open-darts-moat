# Wells

## Well output (time_data)

### Well Time Data Units
* Time: day
* BHP: bar
* BHT: Kelvin
* Molar rate: kmol/day
* Mass rate: kg/day
* Volumetric rate: m^3/day
* Energy rate: kJ/day


### Well Time Data Key Guide

This guide explains how to access stored well time data (series) using the appropriate dictionary keys.\
Each key follows a **specific naming convention** depending on the type of time data you want to have.

---

### Key Naming Formats

#### 1. **Perforation Rates**

For accessing time-series rates **at individual perforations**:

`well_<well_name>_perf_<perf_number>_<rate_type>_rate_<phase_or_component_name> `

Where:

* `<well_name>` is the name of the well.
* `<perf_number>` is the perforation index (e.g., 0, 1, 2, ...).
* `<rate_type>` is one of:
  * `molar`
  * `mass`
  * `volumetric`
  * `energy`
* `<phase_or_component_name>` is taken from the phase names (e.g., `water`, `gas`, `oil`) or component names (e.g., `CO2`, `C1`).


Examples:

* `well_I1_perf_0_molar_rate_gas`
* `well_P1_perf_2_mass_rate_C1`
* `well_I2_perf_1_energy_rate_water`

Energy rates relative to the reference state do not take a `<rate_type>` and are named in full:

`well_<well_name>_perf_<perf_number>_energy_rate_relative_to_ref_state_<phase_name> `

Example:

* `well_I2_perf_1_energy_rate_relative_to_ref_state_water`


---

#### 2. **Well Rates (Calculated by Summing Rates Over All Perforations)**

For accessing **total well rates by summing rates over all perforations**:

`well_<well_name>_<rate_type>_rate_<phase_or_component_name>_by_sum_perfs `

Examples:

* `well_I1_molar_rate_gas_by_sum_perfs`
* `well_P1_mass_rate_C1_by_sum_perfs`
* `well_I2_energy_rate_water_by_sum_perfs`
* `well_I2_energy_rate_relative_to_ref_state_water_by_sum_perfs`


---

#### 3. Well rates (Calculated at **Wellhead)**

For accessing **rates at the wellhead**:

`well_<well_name>_<rate_type>_rate_<phase_or_component_name>_at_wh `

Examples:

* `well_I1_molar_rate_gas_at_wh`
* `well_P1_mass_rate_C1_at_wh`
* `well_I2_energy_rate_water_at_wh`
* `well_I2_energy_rate_relative_to_ref_state_water_at_wh`


---

#### 4. **Bottom-Hole Pressure (BHP) and Temperature (BHT)**

For accessing **Bottom-Hole Pressure** and **Bottom-Hole Temperature**:

`well_<well_name>_BHP
well_<well_name>_BHT
`

Examples:

* `well_I1_BHP`
* `well_P2_BHT`


---

### Selecting Which Rates Are Stored

`store_well_time_data()` and `plot_well_time_data()` take one boolean per rate type.
Each argument is named after the keys it produces, so `energy_rate=True` yields the
`..._energy_rate_<phase>` series:

| Argument | Default | Quantity |
| --- | --- | --- |
| `phase_molar_rate` | `True` | phase molar flow |
| `phase_mass_rate` | `True` | phase mass flow |
| `phase_volumetric_rate` | `True` | phase volumetric flow |
| `component_molar_rate` | `True` | component molar flow |
| `component_mass_rate` | `True` | component mass flow |
| `energy_rate` | `True` | phase flow times its enthalpy |
| `energy_rate_relative_to_ref_state` | `False` | phase flow times its enthalpy rise above the reference state |

### Notes

* Molar rates are not valid for dead-oil models.
* `BHT` is available for thermal scenarios; otherwise, it is a constant set to the initial reservoir temperature.
* Both energy rates are only available for thermal scenarios.
* `energy_rate` uses no reference state, so its value is shifted by whatever zero the
  enthalpy correlation of the model uses. Differences between two times or two wells are
  meaningful; a single absolute value is only meaningful together with that correlation.
* `energy_rate_relative_to_ref_state` subtracts the enthalpy of the same flowing phase
  composition at the reference state, so it does not depend on that zero.
  Set the arguments of `store_well_time_data()`:
  * `ref_pressure`: pressure in bar, default `1.01325` (1 atm);
  * `ref_temperature`: temperature in K, default `288.15` (15 deg C).

## Rate-control location

Rate-controlled EPM injectors and producers can enforce their target at either
the wellhead connection or the perforation connections. Wellhead control is the
default and preserves the existing ghost/body formulation. Perforation control
uses the signed sum over all well-segment/reservoir connections, so individual
perforations can crossflow while the total meets the target.

```python
from darts.engines import well_control_iface

self.physics.set_well_controls(
    wctrl=well.control,
    control_type=well_control_iface.MOLAR_RATE,
    is_inj=True,
    target=1000.0,
    phase_name="water",
    rate_control_location=well_control_iface.PERFORATIONS,
)
```

The option is also accepted by `WellControl.inj_rate_control`,
`WellControl.prod_rate_control`, `WellData.add_inj_rate_control`, and
`WellData.add_prd_rate_control`, including scheduled controls. Use
`well_control_iface.WELLHEAD` explicitly when desired; omitting the argument has
the same effect.

`InputData` schedules preallocate the required perforation-control row when any
scheduled entry selects `PERFORATIONS`. For a custom schedule that starts at
the wellhead and switches location only after initialization, set
`well.perforation_rate_control_enabled = True` before `model.init()`.

Perforation-rate control currently supports EPM wells with the TPFA super CPU
engine. DFM wells and other engine backends report a clear unsupported-mode
error. Adjoint assembly with the augmented perforation-control stencil is not
yet supported. Perforation-rate constraints, including the reverse constraint
check after switching from perforation-rate control to BHP, are also deferred.

## Multi-segment wells

There is a `ms_epm` argument in `add_perforation` function.

### If `ms_epm = False`

When using multiple perforations with `ms_epm = False`, be cautious that the wellbore will consist of only **one segment**, and fluid flows between the wellbore segment and multiple reservoir cells through perforations.

If depths of reservoir cells are set correctly, there will be flow at perforations due to gravity as well, which does **not happen in reality**.

An example is given below with two perforations:

![image.png](images/wells/ms_epm_false_func.png)
![image.png](images/wells/ms_epm_false_diagram.png)

Therefore, to avoid flow due to gravity at perforations, it is better to always use `ms_epm = True`. In addition, the depths of the reservoir cells need to be specified correctly.

### If `ms_epm = True`

When using multiple perforations with `ms_epm = True`, the wellbore consists of **multiple segments** (one segment in front of each perforated reservoir cell), and this is a more accurate representation of fluid flow in the wellbore.
Be careful to use the correct depths for reservoir cells; otherwise, fluid flow between the reservoir and wellbore will be inaccurate.

An example is given below with two perforations:

![image.png](images/wells/ms_epm_true_func.png)
![image.png](images/wells/ms_epm_true_diagram.png)
