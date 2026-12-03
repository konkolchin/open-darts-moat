"""
Generate the synthetic doublet data of the well rate cases, with the columns of
darts.tools.well_rates.read_doublet_rates_xlsx (DOUBLET_XLSX_COLUMNS).

well_control_schedule.xlsx (case_1_well_rates) imitates a measured field log: a record every 3 min 20 s over 2 days. The operator changes the circulation
rate and the injection temperature a few times; the measured values scatter around the set points. The wellhead
pressure of the injector follows the rate, the production temperature rises slowly.
The case resamples the log to 1-hour controls (coarse_timestep): each control averages 18 records.

well_control_schedule_monthly.xlsx (case_1_well_rates_monthly and case_1_well_rates_yearly) is a 5-year
operation plan of a heating doublet with one record per month: in winter the rate is high and the water comes back
cold, in summer the rate is low and the injection temperature is high. The rate and the injection temperature are
in antiphase, so the rate-weighted yearly injection temperature of case_1_well_rates_yearly is well below the time
average.

Usage: python generate_well_control_schedule.py [--monthly] [output_file]
    (default: well_control_schedule.xlsx, with --monthly well_control_schedule_monthly.xlsx, next to it)
"""

import os
import sys

import numpy as np
import pandas as pd

START = pd.Timestamp('2000-01-01 12:00:00')
DURATION = 2.0  # days
SAMPLING = pd.Timedelta(seconds=200)
# set points: (start hour, value)
RATE_STEPS = [(0, 10.0), (8, 20.0), (20, 30.0), (32, 15.0), (40, 25.0)]  # m3/h
INJ_TEMP_STEPS = [(0, 20.0), (12, 25.0), (30, 30.0)]  # degrees C
RATE_NOISE = 0.5  # m3/h
TEMP_NOISE = 0.3  # degrees C
WHP_NOISE = 0.05  # bars

MONTHLY_START = pd.Timestamp('2000-01-01')
MONTHLY_YEARS = 5
MONTHLY_RATE = (10.0, 5.0)  # m3/h: mean, seasonal amplitude (maximum in January)
MONTHLY_INJ_TEMP = (45.0, 20.0)  # degrees C: mean, seasonal amplitude (minimum in January)


def set_point(steps, hours):
    start = np.array([s[0] for s in steps])
    value = np.array([s[1] for s in steps])
    return value[np.searchsorted(start, hours, side='right') - 1]


def generate(fname):
    rng = np.random.default_rng(0)
    times = pd.date_range(START, START + pd.Timedelta(days=DURATION), freq=SAMPLING)
    hours = (times - START).total_seconds().to_numpy() / 3600.0
    n = len(times)

    rate = set_point(RATE_STEPS, hours) + rng.normal(0.0, RATE_NOISE, n)
    inj_temp = set_point(INJ_TEMP_STEPS, hours) + rng.normal(0.0, TEMP_NOISE, n)
    whp = 43.0 - 0.1 * rate + rng.normal(0.0, WHP_NOISE, n)
    prod_temp = 30.0 + 9.0 * (1.0 - np.exp(-hours / 24.0)) + rng.normal(0.0, TEMP_NOISE, n)

    df = pd.DataFrame(
        {
            'times': times,
            'dt': [str(SAMPLING).split(' ')[-1]] * n,  # time to the next record, as in the field logs
            'Flow rate[m3/h]': rate.round(3),
            'INJ T[C]': inj_temp.round(3),
            'INJ WHP[bar]': whp.round(3),
            'PROD T[c]': prod_temp.round(3),
        }
    )
    df.to_excel(fname, index=False)
    print('written', fname, '-', n, 'records')


def generate_monthly(fname):
    rng = np.random.default_rng(1)
    # the last record is the end of the plan, its values are not used as controls
    times = pd.date_range(MONTHLY_START, MONTHLY_START + pd.DateOffset(years=MONTHLY_YEARS), freq='MS')
    n = len(times)
    season = np.cos(2.0 * np.pi * (times.month.to_numpy() - 1) / 12.0)  # 1 in January, -1 in July
    years = (times - MONTHLY_START).total_seconds().to_numpy() / (365.25 * 86400.0)

    rate = MONTHLY_RATE[0] + MONTHLY_RATE[1] * season + rng.normal(0.0, RATE_NOISE, n)
    inj_temp = MONTHLY_INJ_TEMP[0] - MONTHLY_INJ_TEMP[1] * season + rng.normal(0.0, 1.0, n)
    whp = 30.0 + 0.3 * rate + rng.normal(0.0, WHP_NOISE, n)
    prod_temp = 75.0 - 1.5 * years + rng.normal(0.0, TEMP_NOISE, n)
    dt = np.append(np.diff(times).astype('timedelta64[D]').astype(int), 0)  # days to the next record

    df = pd.DataFrame(
        {
            'times': times,
            'dt': [f'{d} days' for d in dt],
            'Flow rate[m3/h]': rate.round(3),
            'INJ T[C]': inj_temp.round(3),
            'INJ WHP[bar]': whp.round(3),
            'PROD T[c]': prod_temp.round(3),
        }
    )
    df.to_excel(fname, index=False)
    print('written', fname, '-', n, 'records')


if __name__ == '__main__':
    args = sys.argv[1:]
    monthly = '--monthly' in args
    args = [a for a in args if a != '--monthly']
    default_name = 'well_control_schedule_monthly.xlsx' if monthly else 'well_control_schedule.xlsx'
    out = args[0] if args else os.path.join(os.path.dirname(os.path.abspath(__file__)), default_name)
    (generate_monthly if monthly else generate)(out)
