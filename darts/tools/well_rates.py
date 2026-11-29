"""
Well rates changing in time, read from a data file into the well controls of idata.well_data:

- readers: add_well_controls_from_sch (Eclipse deck) and read_doublet_rates_xlsx (xlsx time series of a doublet)
- resampling to coarser control intervals: coarsen_rates, coarsen_rate_and_temperature, insert_bounds
- rate controls in mass units: add_water_rate_control
- history data of the wells: add_history_to_time_data, plotted over the simulated well results by Output.plot_well_time_data()

The history of the wells is stored in idata.well_data.history, a pandas.DataFrame with the columns

- 'time' - the end of each history interval, [days]
- 'hist_rate', 'hist_mass_rate' - the water rate of the interval, [m3/day] and [kg/day]
- 'hist_BHP' [bars], 'hist_BHT' [K]

A column of a single well has the well name as a suffix, e.g. 'hist_rate_INJ'. A column without a suffix
is shared by all wells.
"""

import numpy as np
import pandas as pd

from darts.engines import well_control_iface
from darts.input.input_data import TIME_TOL
from darts.tools.ecl_schedule import read_well_controls

# temperature difference below which the rate-weighted and the time-averaged temperatures count as equal, [K]
_TEMP_TOL = 1e-6


def insert_bounds(bounds, extra_bounds):
    """
    Add the times extra_bounds inside (bounds[0], bounds[-1]) to the sorted interval bounds, which splits the
    intervals they fall in. A time closer than TIME_TOL to a bound is not added, so no near-zero interval appears.

    :param bounds: sorted interval bounds, [days]
    :param extra_bounds: times to add, [days]
    :return: sorted interval bounds
    :rtype: numpy.ndarray
    """
    bounds = np.asarray(bounds, dtype=float)
    extra = np.unique(np.asarray(extra_bounds, dtype=float))
    extra = extra[(extra > bounds[0] + TIME_TOL) & (extra < bounds[-1] - TIME_TOL)]
    if extra.size:
        extra = extra[np.abs(extra[:, None] - bounds[None, :]).min(axis=1) > TIME_TOL]
    return np.unique(np.concatenate((bounds, extra)))


def coarsen_rates(times, rates, coarse_timestep, keep_remainder=True, extra_bounds=()):
    """
    Average a piecewise constant rate over the intervals of length coarse_timestep through the cumulative
    volume, which preserves the total volume.

    :param times: switch times with the end time as the last item, [days]
    :type times: numpy.ndarray
    :param rates: rate of each interval, len(times) - 1 items
    :type rates: numpy.ndarray
    :param coarse_timestep: interval length, [days]
    :type coarse_timestep: float
    :param keep_remainder: if True, the last interval is the remainder up to times[-1] (shorter than
        coarse_timestep); if False, the remainder is dropped and the data after the last full interval is not used
    :type keep_remainder: bool
    :param extra_bounds: times that also bound the coarse intervals (insert_bounds), e.g. where a quantity that
        is not averaged changes, [days]
    :return: coarse switch times starting from times[0] with the end time as the last item, and the average rate
        of each coarse interval
    :rtype: tuple[numpy.ndarray, numpy.ndarray]
    """
    times = np.asarray(times, dtype=float)
    t0, t_end = times[0], times[-1]
    n_full = int(np.floor((t_end - t0) / coarse_timestep + TIME_TOL))
    if n_full < 1:
        raise ValueError(
            f'coarse_timestep={coarse_timestep} is longer than the time range of the data, {t_end - t0}'
        )
    t_coarse = t0 + np.arange(n_full + 1) * coarse_timestep
    if keep_remainder and t_end - t_coarse[-1] > TIME_TOL:
        t_coarse = np.append(t_coarse, t_end)
    t_coarse = insert_bounds(t_coarse, extra_bounds)
    volume = np.concatenate(
        [[0.0], np.cumsum(np.asarray(rates, dtype=float) * np.diff(times))]
    )
    rate_coarse = np.diff(np.interp(t_coarse, times, volume)) / np.diff(t_coarse)
    return t_coarse, rate_coarse


def _injected_temperature_range(times, rates, temperatures, t_coarse):
    """
    Lowest and highest temperature of the records with flow inside each coarse interval, nan for an interval
    without flow. A record touching an interval only at a bound (within TIME_TOL) is not inside it.
    """
    times = np.asarray(times, dtype=float)
    temp_min = np.full(len(t_coarse) - 1, np.nan)
    temp_max = temp_min.copy()
    for k in range(len(t_coarse) - 1):
        inside = (
            (times[:-1] < t_coarse[k + 1] - TIME_TOL)
            & (times[1:] > t_coarse[k] + TIME_TOL)
            & (rates > 0)
        )
        if inside.any():
            temp_min[k] = temperatures[inside].min()
            temp_max[k] = temperatures[inside].max()
    return temp_min, temp_max


def coarsen_rate_and_temperature(
    times,
    rates,
    temperatures,
    coarse_timestep,
    keep_remainder=True,
    label='',
    extra_bounds=(),
):
    """
    Average a piecewise constant injection rate and injection temperature over the intervals of length
    coarse_timestep. The rate is the volume average (coarsen_rates). The temperature is weighted by the rate,
    integral(q * T dt) / integral(q dt), so that the interval injects the same heat rho * c_p * integral(q * T dt)
    as the records; the time average would be off by -coarse_timestep * cov(q, T).

    An interval without flow takes the time-averaged temperature: the rate-weighted one is 0/0 there, and
    add_water_rate_control sets a zero-rate injector as a producer, which does not use the temperature.
    A constant temperature is returned as is, not rounded by heat / rate.
    A warning is printed when a coarse interval merges injecting records with different temperatures, also when
    the rate is constant and the rate-weighted temperature equals the time average. Records without flow do not
    count: they inject no heat.

    :param times: switch times with the end time as the last item, [days]
    :param rates: rate of each interval, len(times) - 1 items, >= 0
    :param temperatures: injection temperature of each interval, len(times) - 1 items, [K]
    :param coarse_timestep: interval length, [days]
    :param keep_remainder: see coarsen_rates
    :param label: prefix of the warning, e.g. the file and the well name
    :param extra_bounds: see coarsen_rates
    :return: coarse switch times with the end time as the last item, rate and temperature of each coarse interval
    :rtype: tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray]
    """
    rates = np.asarray(rates, dtype=float)
    temperatures = np.asarray(temperatures, dtype=float)

    def average(values):
        return coarsen_rates(
            times, values, coarse_timestep, keep_remainder, extra_bounds
        )

    t_coarse, rate_coarse = average(rates)
    if np.unique(temperatures).size == 1:
        return t_coarse, rate_coarse, np.full(rate_coarse.size, temperatures[0])

    _, temp_coarse = average(temperatures)
    _, heat_coarse = average(rates * temperatures)
    temp_time_avg = temp_coarse.copy()
    injecting = rate_coarse > 0
    temp_coarse[injecting] = heat_coarse[injecting] / rate_coarse[injecting]

    temp_min, temp_max = _injected_temperature_range(
        times, rates, temperatures, t_coarse
    )
    spread = np.nan_to_num(temp_max - temp_min)
    if spread.max() > _TEMP_TOL:
        i = int(np.argmax(spread))
        message = (
            f'WARNING: {label}coarse_timestep={coarse_timestep:g} days merges different injection temperatures in '
            f'{np.count_nonzero(spread > _TEMP_TOL)} of {spread.size} intervals, up to {spread[i]:.3g} K apart '
            f'(interval at t={t_coarse[i]:g} days: {temp_min[i]:.2f} to {temp_max[i]:.2f} K, set to '
            f'{temp_coarse[i]:.2f} K weighted by the rate)'
        )
        change = np.abs(temp_coarse - temp_time_avg)
        if change.max() > _TEMP_TOL:
            message += (
                f'; the time average differs from it in {np.count_nonzero(change > _TEMP_TOL)} intervals, '
                f'by up to {change.max():.3g} K'
            )
        print(message)
    return t_coarse, rate_coarse, temp_coarse


def add_water_rate_control(
    wdata,
    name,
    time,
    rate,
    is_inj,
    bhp_constraint,
    bhp_constraint_prod,
    temperature=None,
    density=1000.0,
):
    """
    Add a water rate control of a well to wdata. The volumetric rate is converted to the mass rate with the
    density and the MASS_RATE control is set. An injector with zero rate is added as a producer with zero rate,
    because an injection control with zero rate doesn't work properly.

    :param wdata: well data, idata.well_data
    :param name: well name
    :param time: time when the control is set, [days]
    :param rate: volumetric rate, [m3/day]
    :param is_inj: True for an injector
    :param bhp_constraint: BHP constraint of the well, [bars]
    :param bhp_constraint_prod: BHP constraint of a producer, used for an injector with zero rate, [bars]
    :param temperature: injection temperature, [K]
    :param density: water density to convert the volumetric rate to the mass rate, [kg/m3]
    """
    mass_rate = rate * density  # kg/day
    if is_inj and rate > 0:
        wdata.add_inj_rate_control(
            name=name,
            time=time,
            rate=mass_rate,
            rate_type=well_control_iface.MASS_RATE,
            bhp_constraint=bhp_constraint,
            temperature=temperature,
            phase_name='L',
        )  # kg/day | bars | K
    else:
        wdata.add_prd_rate_control(
            name=name,
            time=time,
            rate=mass_rate,
            rate_type=well_control_iface.MASS_RATE,
            bhp_constraint=bhp_constraint_prod if is_inj else bhp_constraint,
            phase_name='L',
        )  # kg/day | bars


def add_history_to_time_data(time_data: pd.DataFrame, history: pd.DataFrame):
    """
    Add the history columns to the simulation well time data, evaluated at its times:
    the rates are piecewise constant over the history intervals, the rest is interpolated linearly.

    :param time_data: well time data with the column 'time', [days]
    :param history: idata.well_data.history
    :return: time_data with the history columns
    """
    t_hist = history['time'].to_numpy()
    t = time_data['time'].to_numpy()
    interval = np.clip(
        # relative above 1 day: the simulated times are sums of time steps, whose rounding error grows with t
        np.searchsorted(t_hist, t - TIME_TOL * np.maximum(1.0, t), side='left'),
        0,
        t_hist.size - 1,
    )
    for col in history.columns:
        if col == 'time':
            continue
        if col.startswith(('hist_rate', 'hist_mass_rate')):
            time_data[col] = history[col].to_numpy()[interval]
        else:
            time_data[col] = np.interp(t, t_hist, history[col].to_numpy())
    return time_data


def add_well_controls_from_sch(
    idata,
    data_file,
    inj_temp=300.0,
    bhp_limit_inj=None,
    bhp_limit_prod=None,
    coarse_timestep=None,
    density=1000.0,
):
    """
    Read the water rate and BHP controls from an Eclipse deck (WCONINJE, WCONPROD, WCONINJH, WCONHIST)
    and add them as the controls changing in time to the wells of idata.well_data. The start of the deck (START)
    corresponds to t = 0.

    The rate is a volumetric water rate [m3/day]: RATE of an injector, LRAT of a WCONPROD producer,
    WRAT + ORAT of a WCONHIST producer. The BHP limit (the upper one for an injector, the lower one for a
    producer) is the BHP item of WCONINJE/WCONPROD when it is specified, otherwise bhp_limit_*. The BHP item of
    WCONINJH/WCONHIST is the observed BHP, not a limit, so a history well always has bhp_limit_*. The limit of an interval
    is the one of the record in force at its start. The limit is not averaged with coarse_timestep: a limit change
    of any well inside a coarse interval splits that interval for all wells, so it applies at its own time.
    The injection temperature is WTEMP (degrees C in the deck), or the argument inj_temp if the deck has no WTEMP
    for the well. Without coarse_timestep, it is the WTEMP in force in the interval: a WTEMP record starts a new
    interval also when there is no rate record on its date. With coarse_timestep, it is the rate-weighted average
    over the interval (coarsen_rate_and_temperature), so the interval injects the same heat as the records.
    A well has to have a control at START.

    The control mode (CMODE item) BHP of WCONINJE, WCONPROD, WCONHIST and WCONINJH sets a BHP control with the
    BHP item as the target; the rate items are not used as limits. A BHP control is not averaged: with
    coarse_timestep, a well with a BHP record raises an error. The history rate of a BHP-controlled interval is nan.

    The volumetric rates are converted to the mass rates with the density to set the MASS_RATE controls.
    The rates are also stored as the history of the wells in idata.well_data.history,
    one column per well: 'hist_rate_<well>' [m3/day] and 'hist_mass_rate_<well>' [kg/day].

    :param idata: InputData with the wells in idata.well_data
    :param data_file: path to the ``*.DATA`` file which includes the schedule
    :param inj_temp: injection temperature, [K]
    :param bhp_limit_inj: default BHP limit of injectors, [bars]
    :param bhp_limit_prod: default BHP limit of producers, [bars]
    :param coarse_timestep: if None, the controls follow the records of the deck. Otherwise the rates are averaged
        over the intervals of this length, [days], to avoid too many (e.g. daily) report steps; the BHP limit
        changes split them
    :param density: water density to convert the volumetric rate to the mass rate, [kg/m3]
    :return: control switch times [days] starting from 0, with the schedule end as the last item
    :rtype: numpy.ndarray
    """
    print('reading well controls from', data_file)
    df, start_date, end_date = read_well_controls(data_file)

    df['DATE'] = pd.to_datetime(df['DATE'])
    df['time'] = (
        df['DATE'] - start_date
    ).dt.total_seconds() / 86400.0  # days from START
    t_end = (end_date - start_date).total_seconds() / 86400.0
    # a WTEMP record without a rate record also starts a new interval
    event_times = df['time'].to_numpy()

    # injection temperature: WTEMP records of each well, K
    wtemp = {}
    for row in df[df['KEYWORD'] == 'WTEMP'].itertuples():
        wtemp.setdefault(row.WELL, []).append((row.time, row.TEMP + 273.15))
    df = df[df['KEYWORD'] != 'WTEMP']

    def temperature_at(wname, time):
        temp = inj_temp
        for t_rec, temp_rec in wtemp.get(wname, []):
            if t_rec <= time + TIME_TOL:
                temp = temp_rec
        return temp

    def limit(value, default):
        # a defaulted BHP limit is reported as nan or as 0 for history keywords
        return value if pd.notna(value) and value > 0 else default

    # one record per well and switch time: time, is injector, rate (nan for BHP control),
    # BHP limit of a rate control or BHP target of a BHP control, is BHP control
    records = {}
    for row in df.itertuples():
        where = f'{data_file}: {row.KEYWORD} on {row.DATE.date()}, well {row.WELL}'
        if row.WELL not in idata.well_data.wells:
            raise ValueError(f'{where}: the well is not defined in COMPDAT')
        if row.STATUS != 'OPEN':
            raise ValueError(
                f'{where}: only OPEN status is supported, got {row.STATUS}'
            )
        if row.CMODE not in ['RATE', 'LRAT', 'BHP']:
            raise ValueError(
                f'{where}: only rate (RATE, LRAT) and BHP control are supported, got {row.CMODE}'
            )
        is_inj = row.KEYWORD in ['WCONINJE', 'WCONINJH']
        # the BHP item of WCONINJH/WCONHIST is the observed BHP: the target under the control mode (CMODE) BHP,
        # not a limit of a rate-controlled well, whose limit comes from bhp_limit_* (WELTARG is not supported)
        is_hist = row.KEYWORD in ['WCONINJH', 'WCONHIST']
        bhp_item = np.nan if is_hist else row.BHP
        if is_inj and row.TYPE != 'WATER':
            raise ValueError(
                f'{where}: only water injection is supported, got {row.TYPE}'
            )
        if row.CMODE == 'BHP':
            if limit(row.BHP, None) is None:
                raise ValueError(f'{where}: BHP control without the BHP target')
            rec = (row.time, is_inj, np.nan, row.BHP, True)
        elif is_inj:
            rec = (row.time, True, row.RATE, limit(bhp_item, bhp_limit_inj), False)
        else:  # WCONPROD, WCONHIST
            rate = row.LRAT if row.KEYWORD == 'WCONPROD' else row.WRAT + row.ORAT
            rec = (row.time, False, rate, limit(bhp_item, bhp_limit_prod), False)
        records.setdefault(row.WELL, []).append(rec)

    for wname, recs in records.items():
        if recs[0][0] != 0.0:
            raise ValueError(
                f'{data_file}: well {wname} has no control at START '
                f'(the first one is {recs[0][0]} days after it)'
            )

    if coarse_timestep is None:
        # a record on the last schedule date starts no interval, the end of the schedule is added below
        switch_times = np.unique(event_times[event_times < t_end - TIME_TOL])
        grid = np.append(switch_times, t_end)
        limit_changes = ()
    else:
        # the BHP limit is not averaged: a change of it bounds the coarse intervals of all wells, which share
        # the report steps, so each interval has one limit and the change is applied on time
        limit_changes = np.array(
            [
                cur[0]
                for recs in records.values()
                for prev, cur in zip(recs[:-1], recs[1:], strict=True)
                if cur[3] != prev[3]
            ]
        )
        grid = np.append(np.arange(0.0, t_end - TIME_TOL, coarse_timestep), t_end)
        n_regular = grid.size
        grid = insert_bounds(grid, limit_changes)
        if grid.size > n_regular:
            print(
                f'{data_file}: {grid.size - n_regular} BHP limit change(s) inside the intervals of '
                f'coarse_timestep={coarse_timestep:g} days split them'
            )

    wdata = idata.well_data
    history = {'time': grid[1:]}
    for wname, recs in records.items():
        t = np.array([r[0] for r in recs])
        rate = np.array([r[2] for r in recs])
        is_inj = recs[0][1]
        if not all(r[1] == is_inj for r in recs):
            raise ValueError(
                f'{data_file}: well {wname} changes between injector and producer, which is not supported'
            )
        bhp = np.array([r[3] for r in recs])
        is_bhp = np.array([r[4] for r in recs])
        # the record in force at the start of each interval of the common grid
        rec_idx = np.searchsorted(t, grid[:-1] + TIME_TOL, side='right') - 1
        if coarse_timestep is not None and is_bhp.any():
            raise ValueError(
                f'{data_file}: well {wname} has BHP control, which cannot be averaged over coarse_timestep; '
                'use coarse_timestep=None'
            )
        if coarse_timestep is None:
            rate = rate[rec_idx]
            temp = np.array([temperature_at(wname, ti) for ti in grid[:-1]])
        else:  # rate and temperature are averaged over the interval, BHP limit is not
            # rate and WTEMP are both piecewise constant: combine them on the union of their switch times
            t_temp = [
                t_rec for t_rec, _ in wtemp.get(wname, []) if t_rec < t_end - TIME_TOL
            ]
            t_fine = np.unique(np.concatenate((t, t_temp)))
            rate_fine = rate[np.searchsorted(t, t_fine + TIME_TOL, side='right') - 1]
            temp_fine = np.array([temperature_at(wname, ti) for ti in t_fine])
            _, rate, temp = coarsen_rate_and_temperature(
                np.append(t_fine, t_end),
                rate_fine,
                temp_fine,
                coarse_timestep,
                label=f'{data_file}, well {wname}: ',
                extra_bounds=limit_changes,
            )
        for ti, q, p, bhp_ctrl, temp_i in zip(
            grid[:-1], rate, bhp[rec_idx], is_bhp[rec_idx], temp, strict=False
        ):
            if bhp_ctrl and is_inj:
                wdata.add_inj_bhp_control(
                    name=wname, bhp=p, temperature=temp_i, phase_name='L', time=ti
                )
            elif bhp_ctrl:
                wdata.add_prd_bhp_control(name=wname, bhp=p, time=ti)
            else:
                add_water_rate_control(
                    wdata,
                    wname,
                    ti,
                    q,
                    is_inj,
                    p,
                    bhp_limit_prod,
                    temperature=temp_i,
                    density=density,
                )
        history['hist_rate_' + wname] = rate
        history['hist_mass_rate_' + wname] = rate * density
    wdata.history = pd.DataFrame(history)

    return grid


# column names in the xlsx file of read_doublet_rates_xlsx for each quantity it uses
DOUBLET_XLSX_COLUMNS = {
    'time': 'times',  # datetime
    'rate': 'Flow rate[m3/h]',  # circulation rate, the same for the injector and the producer
    'inj_temp': 'INJ T[C]',  # injection temperature, degrees C
    'bhp': 'INJ WHP[bar]',  # injector pressure, bars (history, corrected by bhp_correction)
    'prod_temp': 'PROD T[c]',  # production temperature, degrees C (history)
}


def read_doublet_rates_xlsx(
    idata,
    fname,
    inj_well,
    prod_well,
    coarse_timestep,
    bhp_limit_inj,
    bhp_limit_prod,
    bhp_correction=0.0,
    rate_mult=24.0,
    start_date=None,
    end_date=None,
    columns=None,
    density=1000.0,
):
    """
    Read the time series of a doublet (one injector and one producer circulating the same rate) from an xlsx file
    and add the rate controls changing in time to idata.well_data.
    The rate and injection temperature are used as the well controls, the rest is stored as history data
    in idata.well_data.history for the comparison with the simulation results.
    The volumetric rate of the file is converted to the mass rate to set the MASS_RATE controls.
    The values of a record hold until the next record; the last record is the end of the dataset.

    :param idata: InputData with the wells in idata.well_data
    :param fname: xlsx file name
    :param inj_well: injector name
    :param prod_well: producer name
    :param coarse_timestep: None for a schedule: one control per record. A timestep [days] for a dense measured
        log: one control per interval of this length, the rate is averaged over the interval and the injection
        temperature is the rate-weighted average (coarsen_rate_and_temperature); the data after the last full
        interval is not used
    :param bhp_limit_inj: BHP constraint of the injector, [bars]
    :param bhp_limit_prod: BHP constraint of the producer, [bars]
    :param bhp_correction: added to the measured pressure to get the BHP history, [bars]
    :param rate_mult: converts the rate from the file units to m3/day
    :param start_date: start of the time range to use, [days] from the first record; None - no limit
    :param end_date: end of the time range to use, [days] from the first record; None - no limit
    :param columns: column names in the file that differ from DOUBLET_XLSX_COLUMNS
    :param density: water density to convert the volumetric rate to the mass rate, [kg/m3]
    :return: well control switch times, [days], starting from 0; the last one is the end of the dataset
    :rtype: numpy.ndarray
    """
    cols = dict(DOUBLET_XLSX_COLUMNS, **(columns or {}))

    well_df = pd.read_excel(fname)
    well_df = well_df.dropna(subset=[cols['time']])
    time_stamps = pd.to_datetime(well_df[cols['time']])
    time = (
        (time_stamps - time_stamps.iloc[0]).dt.total_seconds() / 86400.0
    ).to_numpy()  # days
    rate = well_df[cols['rate']].to_numpy(dtype=float) * rate_mult  # m3/day
    inj_temp = well_df[cols['inj_temp']].to_numpy(dtype=float) + 273.15  # K
    bhp = well_df[cols['bhp']].to_numpy(dtype=float) + bhp_correction  # bars
    prod_temp = well_df[cols['prod_temp']].to_numpy(dtype=float) + 273.15  # K

    not_increasing = np.flatnonzero(np.diff(time) <= 0)
    if not_increasing.size:
        i = not_increasing[0]
        raise ValueError(
            f'{fname}: the times have to be strictly increasing, record {i + 1} at '
            f'{time_stamps.iloc[i + 1]} is not after {time_stamps.iloc[i]}'
        )

    mask = np.ones(time.shape, dtype=bool)
    if start_date is not None:
        mask &= time >= start_date
    if end_date is not None:
        mask &= time <= end_date
    time, rate, inj_temp, bhp, prod_temp = (
        time[mask],
        rate[mask],
        inj_temp[mask],
        bhp[mask],
        prod_temp[mask],
    )
    if time.size < 2:
        raise ValueError(
            f'{fname}: {time.size} records between start_date={start_date} and end_date={end_date}, '
            'at least 2 are needed'
        )
    time -= time[0]

    # the values of each record are kept until the next one, the last record is the end of the dataset
    if coarse_timestep is None:
        time_coarse, rate_coarse, inj_temp_coarse = time, rate[:-1], inj_temp[:-1]
    else:
        time_coarse, rate_coarse, inj_temp_coarse = coarsen_rate_and_temperature(
            time,
            rate[:-1],
            inj_temp[:-1],
            coarse_timestep,
            keep_remainder=False,
            label=f'{fname}: ',
        )

    wdata = idata.well_data
    for t, q, temp in zip(time_coarse[:-1], rate_coarse, inj_temp_coarse, strict=False):
        # TODO adjust the well rate to have mass balance using difference in density due to tempr difference
        # TODO account for heat loss for prod and warming for inj in the wellbore
        add_water_rate_control(
            wdata,
            inj_well,
            t,
            q,
            True,
            bhp_limit_inj,
            bhp_limit_prod,
            temperature=temp,
            density=density,
        )
        add_water_rate_control(
            wdata,
            prod_well,
            t,
            q,
            False,
            bhp_limit_prod,
            bhp_limit_prod,
            density=density,
        )

    # history at the end of each control interval (the report times); the rate is the interval average
    # the pressure is measured at the injector and the temperature at the producer
    history = {'time': time_coarse[1:]}
    for well in [inj_well, prod_well]:
        history['hist_rate_' + well] = rate_coarse
        history['hist_mass_rate_' + well] = rate_coarse * density
    history['hist_BHP_' + inj_well] = np.interp(time_coarse[1:], time, bhp)
    history['hist_BHT_' + prod_well] = np.interp(time_coarse[1:], time, prod_temp)
    wdata.history = pd.DataFrame(history)

    return time_coarse
