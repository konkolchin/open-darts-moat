# Well controls changing in time

A well can switch between rate and BHP control, and change its target, BHP limit or injection
temperature, during a run. The controls are listed in the input data (`idata.well_data`) with the time
at which each one starts, and `DartsModel.run_simulation()` applies them at the start of the report
steps. The controls can be written in the model script, or read from an Eclipse schedule or an xlsx
time series with the readers in `darts.tools.well_rates`.

## Controls in the input data

Each well in `idata.well_data.wells` has a list of `(time, WellControl)` pairs, filled by the
`WellData` methods:

| method | control | constraint |
|---|---|---|
| `add_inj_rate_control(name, rate, rate_type, bhp_constraint, temperature, phase_name, inj_composition, time)` | injection rate | upper BHP limit |
| `add_inj_bhp_control(name, bhp, temperature, phase_name, inj_composition, time)` | injection BHP | none |
| `add_prd_rate_control(name, rate, rate_type, bhp_constraint, phase_name, time)` | production rate | lower BHP limit |
| `add_prd_bhp_control(name, bhp, time)` | production BHP | none |

`time` is in days from the start of the run (default 0). `rate_type` is a `well_control_iface` rate type
(`MOLAR_RATE`, `MASS_RATE`, `VOLUMETRIC_RATE`, `ADVECTIVE_HEAT_RATE`); `temperature` is the injection
temperature in K, used by thermal physics.

```python
from darts.engines import well_control_iface

wdata = idata.well_data
for year in range(5):
    t = year * 365.25
    wdata.add_inj_rate_control(name='I1', time=t, rate=5000 + 500 * year,
                               rate_type=well_control_iface.VOLUMETRIC_RATE,
                               bhp_constraint=300, temperature=300, phase_name='L')
    wdata.add_prd_rate_control(name='P1', time=t, rate=5000 + 500 * year,
                               rate_type=well_control_iface.VOLUMETRIC_RATE,
                               bhp_constraint=70, phase_name='L')
idata.sim.time_steps = np.full(5, 365.25)  # one report step per control
```

### How the controls are applied

`run_simulation()` loops over the report steps in `idata.sim.time_steps` (step lengths, in days). At the
start of each step it calls `set_well_controls_idata(time)`. For each well, this method takes the controls of
its list that are due (`control time <= step start`) and applies them in their order through
`DartsModel.set_well_control()`. The last of them stays in force. For every control to be in force from its
own time:

* the controls of a well have to be sorted by time;
* each control time within the run has to be the start of a report step. The simplest way is one report
  step per control interval, `idata.sim.time_steps = np.diff(control_times)`;
* no two controls of a well may be due at the same step, since only the last of them would stay in force.

`run_simulation()` checks this before the first step with `WellData.check_control_times()` and raises a
`ValueError` naming the well and the control that would be applied late or replaced. A control time may lie up
to `darts.input.input_data.TIME_TOL` (1e-9 days) before its step start, since the step starts are sums of step
lengths. Controls after the start of the last report step are not applied.

The index of the next control of each well is stored in `idata.well_data.wells_next_control_idx`. A model applies
the controls from where the previous one stopped, so build a new `idata` for each model or rerun.

`run_simulation()` always starts at t = 0. To continue a run restarted with `load_restart_data()` at `t0`, point
the index of each well at the control in force at `t0` (the last one with `time <= t0`), call
`set_well_controls_idata(t0)`, and run the remaining report steps with `set_well_controls_idata(t)` and
`run(dt)` at each step start.

### BHP limits

The BHP limit (`bhp_constraint`) of a rate control becomes the BHP limit of the well's control, as in
`set_well_control(name, rate=..., bhp=...)`. A well that cannot keep its rate within the limit switches on a
converged state: an EPM well onto BHP control at the limit, a DFM well onto the THP target that holds the limit,
as [Well controls](well_control.md) describes.

Each control of the list replaces the previous one as a whole. A rate control with `bhp_constraint=None` has
no BHP limit, and nothing of an earlier control stays in place. There is one exception: a well that has
switched onto its BHP limit stays there under a new rate control with a BHP limit for the same well type
(producer or injector).

## Reading the controls from a data file

### Eclipse schedule

`darts.tools.well_rates.add_well_controls_from_sch(idata, data_file, ...)` reads the well records of an
Eclipse deck and adds them as controls of the wells in `idata.well_data`. The deck is parsed by
`darts.tools.ecl_schedule.read_well_controls()`, which needs only pandas:

* keywords: `START`, `DATES`, `TSTEP`, `INCLUDE`, `END`, `METRIC`, `WCONINJE`, `WCONPROD`, `WCONINJH`,
  `WCONHIST`, `WTEMP`; all other keywords are skipped, except those that change the well controls or the
  units and are not supported (e.g. `WELOPEN`, `WCYCLE`, `FIELD`), which raise an error;
* METRIC units; well name patterns (`'PR*'`) and the time of day in `DATES` are not supported;
* `START` is t = 0; the schedule ends at the last `DATES` record or after the last `TSTEP`.

The records are converted as follows, depending on their control mode (the `CMODE` item: item 4 of
`WCONINJE`, 3 of `WCONPROD` and `WCONHIST`, 12 of `WCONINJH`, where it defaults to `RATE`):

| record, control mode | control |
|---|---|
| `WCONINJE` `RATE`, `WCONINJH` `RATE` | water injection rate `RATE`, m3/day |
| `WCONPROD` `RATE` or `LRAT` | liquid production rate `LRAT`, m3/day |
| `WCONHIST` `RATE` or `LRAT` | production rate `WRAT + ORAT`, m3/day |
| `WCONINJE`, `WCONPROD`, `WCONHIST`, `WCONINJH` `BHP` | BHP control at the `BHP` item |
| `WTEMP` | injection temperature (degrees C in the deck) |

* The BHP limit of a rate control is the `BHP` item of a `WCONINJE` / `WCONPROD` record, or `bhp_limit_inj` /
  `bhp_limit_prod` when it is defaulted. In `WCONINJH` / `WCONHIST` the `BHP` item is the observed BHP: it is
  the target under the control mode `BHP`, and is not used under a rate control, whose limit is always
  `bhp_limit_inj` / `bhp_limit_prod` (`WELTARG` is not supported). The limit of an interval is the one of the
  record in force at its start; with `coarse_timestep`, a limit change splits the interval (see below).
* The injection temperature is the `WTEMP` in force, or `inj_temp` for a well without `WTEMP`. A `WTEMP`
  record starts a new control also when there is no rate record on its date.
* The volumetric rates are converted to mass rates with `density` (default 1000 kg/m3) and set as `MASS_RATE`
  controls of the phase `'L'`, as in the water physics of the examples (e.g. IAPWS geothermal). An injector
  with zero rate is set as a producer with zero rate.
* Only water, status `OPEN`, and one well type per well are supported, and every well needs a record at
  `START`; other input raises a `ValueError` naming the file, keyword, date and well. The rate items of a
  BHP-controlled record are not used as limits.

The function returns the control switch times, starting from 0 and ending with the schedule end:

```python
from darts.tools.well_rates import add_well_controls_from_sch

times = add_well_controls_from_sch(idata, 'meshes/40x40x10/wsch_monthly.DATA', inj_temp=300.,
                                   bhp_limit_inj=300., bhp_limit_prod=70.)
idata.sim.time_steps = np.diff(times)
```

### Doublet time series in xlsx

`darts.tools.well_rates.read_doublet_rates_xlsx(idata, fname, inj_well, prod_well, ...)` reads the time series
of a doublet, an injector and a producer circulating the same rate, from an xlsx file with one row per record:

| quantity | default column | used as |
|---|---|---|
| time | `times` (date and time) | record start |
| circulation rate | `Flow rate[m3/h]` | rate control of both wells (`rate_mult` converts to m3/day) |
| injection temperature | `INJ T[C]` | injection temperature |
| injector pressure | `INJ WHP[bar]` | BHP history (plus `bhp_correction`) |
| production temperature | `PROD T[c]` | BHT history of the producer |

The values of a record hold until the next record; the last record marks the end of the data. Other column
names are passed as `columns` (see `DOUBLET_XLSX_COLUMNS`), and `start_date` / `end_date` select a time range.
The function returns the control switch times.

## Coarser control intervals

A dense schedule (daily records, or a measured log every few minutes) gives as many report steps. With
`coarse_timestep` (days), both readers merge the records into intervals of that length:

* **Rate**: the volume average, `Q_k = (1/dt) * integral of q dt` (`coarsen_rates`). A record crossing an
  interval boundary is split between the two intervals, so each interval injects or produces the same
  volume as its records.
* **Injection temperature**: the rate-weighted average, `T_k = integral of q*T dt / integral of q dt`
  (`coarsen_rate_and_temperature`).
* **BHP limit**: not averaged. In the Eclipse reader a limit change of any well inside an interval splits
  that interval for all wells (they share the report steps), so the new limit applies on its date and each
  interval has one limit; the rate and temperature are averaged over the two parts. The reader prints how many
  intervals were split. The xlsx reader uses the constant `bhp_limit_*`.

The temperature is weighted by the rate so that the interval injects the same heat, `rho * c_p * integral of
q*T dt`, as the records. A time-averaged temperature would differ from it by `-dt * cov(q, T)`: it is exact only
when the rate or the temperature is constant inside the interval. In a heating doublet the rate is high in
winter, when the water comes back cold, and low in summer, so the time average overestimates the injected heat.
For the 5-year plan of the `fracture_network` example with yearly intervals, the rate-weighted temperature is
about 5 K below the time average, and the time average would inject 12.5% more heat than the monthly records.
`coarsen_rate_and_temperature` prints a warning whenever an interval merges injecting records with different
temperatures, also at a constant rate, where the two averages are equal; it adds how far the time average is off.
Records without flow inject no heat and do not count.

Special cases:

* an interval without flow takes the time-averaged temperature; the zero-rate injector is set as a producer
  and does not use it;
* a constant temperature is kept as is;
* a BHP control cannot be averaged: the Eclipse reader raises an error for a BHP-controlled well with
  `coarse_timestep`;
* the xlsx reader drops the data after the last full interval; the Eclipse reader keeps a shorter last interval.

Coarser intervals keep the injected volume and heat, but not the variations inside an interval (e.g. seasonal
BHP and temperature swings at the injector) or effects that are nonlinear in the rate, such as a BHP limit
reached only at the peak rate.

## History data and plots

The readers store the rates of the file as the history of the wells in `idata.well_data.history`, a
pandas `DataFrame` with the end time of each interval in the column `time` and:

| column | unit |
|---|---|
| `hist_rate_<well>` | water rate, m3/day |
| `hist_mass_rate_<well>` | water rate, kg/day |
| `hist_BHP_<well>` | BHP, bars (xlsx reader, injector) |
| `hist_BHT_<well>` | BHT, K (xlsx reader, producer) |

A column without the well suffix (e.g. `hist_BHP`) is shared by all wells. The rate of a BHP-controlled
interval is NaN.

`darts.tools.well_rates.add_history_to_time_data(time_data, history)` adds the history columns to the well time data at
its times: the rates are piecewise constant over the history intervals, BHP and BHT are interpolated linearly.
`Output.plot_well_time_data()` then plots the history as a dashed line over the simulated BHP, BHT and total
(`by_sum_perfs`, `at_wh`) liquid rates; `history_marker` (e.g. `'o'`) adds hollow markers. Rates are drawn as
steps, since a fully implicit step has one rate over the whole step (`Output.plot_steps`). The first step starts
at `Output.t_start`: 0, or the restart time after `DartsModel.load_restart_data()`, whose well data holds only
the steps after the restart. The `t_start` argument of `plot_well_time_data()` overrides it, e.g. to plot a saved
`well_time_data.pkl` of a restarted run.

```python
import pandas as pd
from darts.tools.well_rates import add_history_to_time_data

time_data = pd.DataFrame(m.output.store_well_time_data())
if hasattr(m.idata.well_data, 'history'):
    time_data = add_history_to_time_data(time_data, m.idata.well_data.history)
m.output.plot_well_time_data(history_marker='o')
```

## Examples

* `models/cpg_sloping_fault`: geothermal cases on the 40x40x10 corner-point grid with the
  controls of an Eclipse deck in `meshes/40x40x10/`: `wsch_daily` (one record per day, 1826 report steps),
  `wsch_monthly`, `whist` (`WCONHIST` / `WCONINJH`), `wsch_bhp` (rates above the well capacity, so the BHP limits
  are reached), and `wsch_daily_coarse` (daily records averaged over monthly intervals). The decks are not in the
  repository: `generate_sch_rates.py` writes them on the first run of a schedule case.
* `models/fracture_network`: a doublet in a fractured reservoir (`case_1`) with xlsx controls.
  `case_1_well_rates` coarsens a 2-day log with a record every 200 s to 1-hour controls;
  `case_1_well_rates_monthly` and `case_1_well_rates_yearly` run a 5-year monthly heating plan with monthly and
  with yearly controls. The xlsx files are made by `examples/generate_well_control_schedule.py`.
