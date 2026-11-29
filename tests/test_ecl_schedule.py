import datetime

import numpy as np
import pandas as pd

from darts.tools.ecl_schedule import read_well_controls

DECK = """\
-- a comment with an apostrophe: it's ignored
RUNSPEC
TITLE
  Some title -- not a keyword START
START
  1 'JAN' 2021 /
SCHEDULE
INCLUDE
  'wells.sch' /
TSTEP
  2 3*1 /
WCONPROD
  'PRD' 'OPEN' 'LRAT' 3* 150.5 1* 70 /
/
DATES
  15 JLY 2021 /
/
WCONHIST
  'PRD' 'OPEN' 'LRAT' 0 100 0 /
/
TSTEP
  10 /
END
"""

INCLUDED = """\
WCONINJE
  'INJ' 'WATER' 'OPEN' 'RATE' 150.5 1* 300 / -- injector
/
"""


def _error_message(tmp_path, deck):
    (tmp_path / 'a.DATA').write_text(deck)
    try:
        read_well_controls(str(tmp_path / 'a.DATA'))
    except ValueError as e:
        return str(e)
    raise AssertionError('no ValueError')


def test_read_well_controls(tmp_path):
    (tmp_path / 'wells.sch').write_text(INCLUDED)
    (tmp_path / 'deck.DATA').write_text(DECK)
    df, start_date, end_date = read_well_controls(str(tmp_path / 'deck.DATA'))

    assert list(df['KEYWORD']) == ['WCONINJE', 'WCONPROD', 'WCONHIST']
    inj, prd, hist = (df.iloc[i] for i in range(3))
    assert inj['WELL'] == 'INJ' and inj['TYPE'] == 'WATER' and inj['CMODE'] == 'RATE'
    assert (
        inj['RATE'] == 150.5
        and inj['BHP'] == 300
        and inj['DATE'] == pd.Timestamp(2021, 1, 1)
    )
    # TSTEP 2 3*1 advances 5 days before the next record
    assert prd['DATE'] == pd.Timestamp(2021, 1, 6)
    assert prd['LRAT'] == 150.5 and prd['BHP'] == 70 and np.isnan(prd['ORAT'])
    assert (
        hist['DATE'] == pd.Timestamp(2021, 7, 15)
        and hist['WRAT'] == 100
        and np.isnan(hist['BHP'])
    )
    assert start_date == pd.Timestamp(2021, 1, 1)
    assert end_date == pd.Timestamp(datetime.date(2021, 7, 25))


def test_start_date_is_the_date_of_start_keyword(tmp_path):
    # the first control is 10 days after START
    deck = "START\n 1 JAN 2021 /\nDATES\n 11 JAN 2021 /\n/\nWCONPROD\n 'PRD' 'OPEN' 'LRAT' 3* 10 /\n/\n"
    (tmp_path / 'a.DATA').write_text(deck + 'DATES\n 31 JAN 2021 /\n/\n')
    df, start_date, end_date = read_well_controls(str(tmp_path / 'a.DATA'))
    assert start_date == pd.Timestamp(2021, 1, 1) and df['DATE'].iloc[
        0
    ] == pd.Timestamp(2021, 1, 11)
    assert end_date == pd.Timestamp(2021, 1, 31)


def test_unsupported_control_keywords_raise(tmp_path):
    for keyword, record in [
        ('WELOPEN', "'INJ' 'SHUT' /"),
        ('WCYCLE', "'INJ' 20 40 /"),
        ('WELTARG', "'PRD' 'LRAT' 5 /"),
    ]:
        msg = _error_message(
            tmp_path,
            f'START\n 1 JAN 2021 /\nDATES\n 5 JAN 2021 /\n/\n{keyword}\n {record}\n/\n',
        )
        assert keyword in msg and '2021-01-05' in msg
    assert 'METRIC' in _error_message(tmp_path, 'FIELD\nSTART\n 1 JAN 2021 /\n')
    assert 'START' in _error_message(
        tmp_path, "WCONPROD\n 'PRD' 'OPEN' 'LRAT' 3* 10 /\n/\n"
    )


def test_wtemp_and_end(tmp_path):
    deck = "START\n 1 JAN 2021 /\nMETRIC\nWTEMP\n 'INJ' 25.5 /\n/\nEND\nWELOPEN\n 'INJ' 'SHUT' /\n/\n"
    (tmp_path / 'a.DATA').write_text(deck)
    df, _, _ = read_well_controls(
        str(tmp_path / 'a.DATA')
    )  # the text after END is not read
    assert list(df['KEYWORD']) == ['WTEMP'] and df['TEMP'].iloc[0] == 25.5


def test_tstep_fraction_of_a_day(tmp_path):
    # two TSTEP of half a day: the second control is one day after START, not at START
    deck = (
        "START\n 1 JAN 2021 /\n"
        "WCONINJE\n 'INJ' 'WATER' 'OPEN' 'RATE' 100 /\n/\n"
        "TSTEP\n 0.5 /\nTSTEP\n 0.5 /\n"
        "WCONINJE\n 'INJ' 'WATER' 'OPEN' 'RATE' 200 /\n/\n"
        "TSTEP\n 0.25 /\n"
    )
    (tmp_path / 'a.DATA').write_text(deck)
    df, start, end = read_well_controls(str(tmp_path / 'a.DATA'))
    assert list((df['DATE'] - start).dt.total_seconds() / 86400.0) == [0.0, 1.0]
    assert (end - start).total_seconds() / 86400.0 == 1.25


def test_unsupported_records_raise(tmp_path):
    head = 'START\n 1 JAN 2021 /\nDATES\n 5 JAN 2021 /\n/\n'
    for record, expected in [
        ("WTEMP\n 'INJ' 1* /", 'no temperature'),
        ("WCONPROD\n 'P*' 'OPEN' 'LRAT' 3* 10 /", 'patterns'),
        (
            "WTEMP\n 'INJ' 20 30 /",
            'more items',
        ),  # WTEMP has two items: well and temperature
    ]:
        msg = _error_message(tmp_path, head + record + '\n/\n')
        assert expected in msg and '2021-01-05' in msg


def test_wconinjh_control_mode(tmp_path):
    # WCONINJH item 12 is the control mode, RATE by default
    deck = (
        'START\n 1 JAN 2021 /\n'
        "WCONINJH\n 'INJ' 'WATER' 'OPEN' 100 250 /\n 'I2' 'WATER' 'OPEN' 100 260 6* 'BHP' /\n/\n"
    )
    (tmp_path / 'a.DATA').write_text(deck)
    df = read_well_controls(str(tmp_path / 'a.DATA'))[0]
    assert list(df['CMODE']) == ['RATE', 'BHP']
    assert list(df['BHP']) == [250.0, 260.0]
