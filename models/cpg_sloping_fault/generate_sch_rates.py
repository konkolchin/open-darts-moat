"""
Generate synthetic well controls in Eclipse format for the 40x40x10 case (single-phase water doublet PRD/INJ).

The water rate changes between 0 and 2000 m3/day over 5 years (START 1 JAN 2021 - 1 JAN 2026, 1826 days):
 - wsch_daily.sch    : WCONINJE/WCONPROD (rate controls) every day
 - wsch_monthly.sch  : the same, every calendar month; the rate is the monthly average of the daily one,
                        so both files inject the same volume
 - whist.sch          : WCONINJH/WCONHIST (history rates) on the 1st and the 15th of each month; the rates are
                        the daily ones with a measurement-like noise
 - wsch_bhp.sch      : 12 intervals of 30 days (1 year), the rate alternates between low values, which the wells
                        deliver under rate control, and very high ones, which they can't: the BHP reaches its limit
                        and the well is under BHP control until the next interval
Each *.sch holds the SCHEDULE section body only; the wsch_daily.DATA, wsch_monthly.DATA, whist.DATA and
wsch_bhp.DATA decks include it, so that darts.tools.ecl_schedule (or res2df) can read it.

The decks are not kept in the repository: set_case.py calls ensure_decks(), which writes them on the first run of
a schedule case. The random parts use fixed seeds, so the decks are the same on every run (for a given numpy).

Usage: python generate_sch_rates.py [output_dir]   (default: meshes/40x40x10)
"""
import os
import shutil
import sys
import tempfile
from datetime import date, timedelta

import numpy as np

START = date(2021, 1, 1)
END = date(2026, 1, 1)
RATE_MAX = 2000.  # m3/day
INJ_TEMP = 26.85  # degrees C (300 K), WTEMP in METRIC units
INJ_BHP_MAX = 300.  # bars
PRD_BHP_MIN = 70.  # bars
# wsch_bhp: m3/day per 30-day interval; the BHP limits of the wells are the ones of the deck, [bars]
BHP_CASE_RATES = [500., 6000., 6000., 800., 300., 8000., 1000., 6000., 400., 500., 7000., 600.]
BHP_CASE_INJ_BHP_MAX = 250.
BHP_CASE_PRD_BHP_MIN = 150.
INJ, PRD = 'INJ', 'PRD'
DECKS = ['wsch_daily', 'wsch_monthly', 'whist', 'wsch_bhp']  # <name>.DATA includes <name>.sch
MONTHS = ['JAN', 'FEB', 'MAR', 'APR', 'MAY', 'JUN', 'JUL', 'AUG', 'SEP', 'OCT', 'NOV', 'DEC']


def fmt_date(d: date) -> str:
    return f"{d.day} '{MONTHS[d.month - 1]}' {d.year}"


def daily_rate(n_days: int, seed: int = 1) -> np.ndarray:
    """
    seasonal swing + weekly cycle + random walk, clipped to [0, RATE_MAX];
    clipping gives periods of zero rate (shut-ins) and of the maximal rate
    """
    rng = np.random.default_rng(seed)
    t = np.arange(n_days)
    q = (1000. + 1100. * np.sin(2 * np.pi * t / 365.25 - 1.0)
         + 250. * np.sin(2 * np.pi * t / 7.)
         + np.cumsum(rng.normal(0., 40., n_days)) * 0.5)
    q -= 150. * np.sin(2 * np.pi * t / 1826.25) * 2  # slow trend over the 5 years
    q = np.clip(q, 0., RATE_MAX)
    # a shut-in of 20 days in the middle of the third year
    q[2 * 365 + 150: 2 * 365 + 170] = 0.
    return np.round(q, 1)


def write_wells_header(f):
    f.write('-- Synthetic single-phase water doublet, rates in m3/day, METRIC units\n\n')


def write_rate_controls(f, rate: float, bhp_max: float = INJ_BHP_MAX, bhp_min: float = PRD_BHP_MIN):
    # a zero-rate injector is written the same way; it is the reader that decides how to apply it
    f.write('WCONINJE\n')
    f.write(f"  '{INJ}' 'WATER' 'OPEN' 'RATE' {rate:.1f} 1* {bhp_max:.1f} /\n/\n")
    f.write('WCONPROD\n')
    f.write(f"  '{PRD}' 'OPEN' 'LRAT' 3* {rate:.1f} 1* {bhp_min:.1f} /\n/\n")


def write_hist_controls(f, rate: float):
    f.write('WCONINJH\n')
    f.write(f"  '{INJ}' 'WATER' 'OPEN' {rate:.1f} /\n/\n")
    f.write('WCONHIST\n')
    f.write(f"  '{PRD}' 'OPEN' 'LRAT' 0 {rate:.1f} 0 /\n/\n")


def month_starts():
    d = START
    out = []
    while d < END:
        out.append(d)
        d = date(d.year + (d.month == 12), d.month % 12 + 1, 1)
    return out


def write_deck(path: str, sch_name: str):
    with open(path, 'w') as f:
        f.write('RUNSPEC\n\nTITLE\n  Synthetic well rates, 5 years\n\nDIMENS\n  40 40 10 /\n\nWATER\n\nMETRIC\n\n')
        f.write(f"START\n  {fmt_date(START)} /\n\n")
        f.write(f"SCHEDULE\n\nINCLUDE\n  '{sch_name}' /\n\nEND\n")


def ensure_decks(out_dir: str):
    """Write the decks to out_dir if any of them is missing; they are not kept in the repository."""
    if not all(os.path.exists(os.path.join(out_dir, name + ext)) for name in DECKS for ext in ('.DATA', '.sch')):
        main(out_dir)


def main(out_dir: str):
    # the files are written to a temporary folder and moved into out_dir, so that a case run in parallel never
    # reads a deck being written
    os.makedirs(out_dir, exist_ok=True)
    tmp_dir = tempfile.mkdtemp(dir=out_dir, prefix='.tmp_sch_')
    try:
        write_decks(tmp_dir)
        for name in os.listdir(tmp_dir):
            os.replace(os.path.join(tmp_dir, name), os.path.join(out_dir, name))
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
    print('well control decks written to', out_dir)


def write_decks(out_dir: str):
    n_days = (END - START).days
    q = daily_rate(n_days)

    # daily: the control of day i is set at the start of the day, TSTEP 1 advances to the next day
    with open(os.path.join(out_dir, 'wsch_daily.sch'), 'w') as f:
        write_wells_header(f)
        f.write(f"WTEMP\n  '{INJ}' {INJ_TEMP:.1f} /\n/\n\n")
        for i in range(n_days):
            write_rate_controls(f, q[i])
            f.write('TSTEP\n  1 /\n\n')

    # monthly: the average of the daily rates over the calendar month
    starts = month_starts() + [END]
    with open(os.path.join(out_dir, 'wsch_monthly.sch'), 'w') as f:
        write_wells_header(f)
        f.write(f"WTEMP\n  '{INJ}' {INJ_TEMP:.1f} /\n/\n\n")
        for d0, d1 in zip(starts[:-1], starts[1:]):
            i0, i1 = (d0 - START).days, (d1 - START).days
            if d0 != START:
                f.write(f"DATES\n  {fmt_date(d0)} /\n/\n\n")
            write_rate_controls(f, np.round(q[i0:i1].mean(), 1))
            f.write('\n')
        f.write(f"DATES\n  {fmt_date(END)} /\n/\n\n")

    # history: records on the 1st and the 15th, the rate is the mean of the daily ones over the interval + noise
    rng = np.random.default_rng(2)
    rec = sorted({d for m in month_starts() for d in (m, m + timedelta(days=14))} | {END})
    with open(os.path.join(out_dir, 'whist.sch'), 'w') as f:
        write_wells_header(f)
        f.write(f"WTEMP\n  '{INJ}' {INJ_TEMP:.1f} /\n/\n\n")
        for d0, d1 in zip(rec[:-1], rec[1:]):
            i0, i1 = (d0 - START).days, (d1 - START).days
            r = float(np.clip(q[i0:i1].mean() * (1. + rng.normal(0., 0.03)), 0., RATE_MAX))
            if d0 != START:
                f.write(f"DATES\n  {fmt_date(d0)} /\n/\n\n")
            write_hist_controls(f, round(r, 1))
            f.write('\n')
        f.write(f"DATES\n  {fmt_date(END)} /\n/\n\n")

    # rates which the wells can't deliver in some intervals: BHP control until the next interval
    with open(os.path.join(out_dir, 'wsch_bhp.sch'), 'w') as f:
        write_wells_header(f)
        f.write(f"WTEMP\n  '{INJ}' {INJ_TEMP:.1f} /\n/\n\n")
        for i, rate in enumerate(BHP_CASE_RATES):
            if i > 0:
                f.write(f"DATES\n  {fmt_date(START + timedelta(days=30 * i))} /\n/\n\n")
            write_rate_controls(f, rate, BHP_CASE_INJ_BHP_MAX, BHP_CASE_PRD_BHP_MIN)
            f.write('\n')
        f.write(f"DATES\n  {fmt_date(START + timedelta(days=30 * len(BHP_CASE_RATES)))} /\n/\n\n")

    for name in DECKS:
        sch_path = os.path.join(out_dir, name + '.sch')
        with open(sch_path) as f:
            text = f.read()
        with open(sch_path, 'w') as f:
            f.write(text.rstrip() + '\n')  # a single newline at the end of the file
        write_deck(os.path.join(out_dir, name + '.DATA'), name + '.sch')


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), 'meshes', '40x40x10'))
