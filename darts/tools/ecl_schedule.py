import os
import re

import pandas as pd

# Reader of the well control keywords of an Eclipse deck. It has no dependencies except pandas, unlike
# res2df, which needs the opm package that is not available for Windows.
#
# Supported keywords: START, DATES, TSTEP, INCLUDE, END, METRIC, WCONINJE, WCONPROD, WCONINJH, WCONHIST, WTEMP.
# The items of the well keywords are named as in res2df.wcon.df(). Well name patterns (e.g. 'PR*') and time of day
# in DATES are not supported.
# The keywords which change the well controls or the units but are not supported (_UNSUPPORTED) raise an error
# instead of being skipped, since skipping them would give a wrong schedule. All other keywords are skipped.

_MONTHS = {
    'JAN': 1, 'FEB': 2, 'MAR': 3, 'APR': 4, 'MAY': 5, 'JUN': 6, 'JUL': 7, 'JLY': 7,
    'AUG': 8, 'SEP': 9, 'OCT': 10, 'NOV': 11, 'DEC': 12,
}  # fmt: skip

# item names in the order of the keyword items
_WELL_ITEMS = {
    'WCONINJE': ['WELL', 'TYPE', 'STATUS', 'CMODE', 'RATE', 'RESV', 'BHP', 'THP', 'VFP_TABLE'],
    'WCONPROD': ['WELL', 'STATUS', 'CMODE', 'ORAT', 'WRAT', 'GRAT', 'LRAT', 'RESV', 'BHP', 'THP', 'VFP_TABLE'],
    'WCONINJH': ['WELL', 'TYPE', 'STATUS', 'RATE', 'BHP', 'THP', 'VFP_TABLE', 'VAPOIL_C', 'SURFACE_OIL_FRACTION',
                 'SURFACE_WATER_FRACTION', 'SURFACE_GAS_FRACTION', 'CMODE'],
    'WCONHIST': ['WELL', 'STATUS', 'CMODE', 'ORAT', 'WRAT', 'GRAT', 'VFP_TABLE', 'ALQ', 'THP', 'BHP'],
    'WTEMP': ['WELL', 'TEMP'],
}  # fmt: skip
# the items which are numbers, the rest are upper case strings (the well name keeps its case)
_NUMERIC_ITEMS = {
    'RATE',
    'RESV',
    'BHP',
    'THP',
    'VFP_TABLE',
    'ORAT',
    'WRAT',
    'GRAT',
    'LRAT',
    'ALQ',
    'TEMP',
    'VAPOIL_C',
    'SURFACE_OIL_FRACTION',
    'SURFACE_WATER_FRACTION',
    'SURFACE_GAS_FRACTION',
}
# keywords which change the well controls in a way this reader does not handle
_UNSUPPORTED = {
    'WELOPEN', 'WELTARG', 'WCYCLE', 'WECON', 'WCONINJP', 'WLIFT', 'GCONPROD', 'GCONINJE', 'WINJTEMP',
}  # fmt: skip
_UNSUPPORTED_UNITS = {
    'FIELD',
    'LAB',
    'PVT-M',
}  # keywords without records; the supported system is METRIC
_NO_RECORDS = {'METRIC', 'END'} | _UNSUPPORTED_UNITS
_KEYWORDS = (
    set(_WELL_ITEMS)
    | {'START', 'DATES', 'TSTEP', 'INCLUDE'}
    | _UNSUPPORTED
    | _NO_RECORDS
)
_SINGLE_RECORD = {
    'START',
    'TSTEP',
    'INCLUDE',
}  # the other keywords end with an empty record: /
_TOKEN = re.compile(r"'[^']*'|\"[^\"]*\"|/|[^\s/]+")


def _strip_comment(line):
    """
    :param line: a line of a deck
    :type line: str
    :return: the line without a comment (-- till the end of the line); '--' inside a quoted string is kept
    :rtype: str
    """
    quote = None
    for i, c in enumerate(line):
        if quote:
            quote = None if c == quote else quote
        elif c in ("'", '"'):
            quote = c
        elif line.startswith('--', i):
            return line[:i]
    return line


def _tokenize(fname):
    """
    Split a deck into tokens: quoted strings (with the quotes), the record terminator '/' and the rest of the
    whitespace separated words. Comments (-- till the end of the line) are removed.

    :param fname: path to the file
    :type fname: str
    :return: tokens
    :rtype: list
    """
    tokens = []
    with open(fname) as f:
        for line in f:
            tokens += _TOKEN.findall(_strip_comment(line))
    return tokens


def _parse_item(token):
    """
    :param token: a token of a record
    :type token: str
    :return: list of the items: None for a defaulted item ('*'), N times None for 'N*',
        the repeated value for 'N*value'; a quoted token is returned as a string without the quotes
    :rtype: list
    """
    if token[0] in '\'"':
        return [token[1:-1]]
    m = re.fullmatch(r'(\d*)\*(.*)', token)
    if m:
        count = int(m.group(1)) if m.group(1) else 1
        return [m.group(2) if m.group(2) else None] * count
    return [token]


def _read_records(tokens, pos, single_record):
    """
    :param tokens: list of tokens
    :param pos: position of the first token after the keyword name
    :param single_record: True if the keyword has one record, otherwise records are read up to the empty one
    :return: list of records (each a list of items), position after the keyword
    """
    records = []
    record = []
    while pos < len(tokens):
        token = tokens[pos]
        pos += 1
        if token != '/':
            record += _parse_item(token)
            continue
        if single_record:
            return [record], pos
        if not record:  # empty record ends the keyword
            return records, pos
        records.append(record)
        record = []
    raise ValueError(
        'Unexpected end of the file inside a keyword, a closing "/" is missing'
    )


def _to_date(items):
    # a Timestamp, not a datetime.date: TSTEP can advance the date by a fraction of a day
    day, month, year = items[:3]
    return pd.Timestamp(int(year), _MONTHS[month.upper()], int(day))


def _to_number(value):
    return None if value is None else float(value)


def _expand_keywords(fname):
    """
    :param fname: path to the file
    :return: list of (keyword name, list of records) in the order of the file, INCLUDE files are expanded
    """
    tokens = _tokenize(fname)
    result = []
    pos = 0
    while pos < len(tokens):
        name = tokens[pos].upper()
        if name not in _KEYWORDS or tokens[pos][0] in '\'"':
            pos += 1  # not a supported keyword (or data of one), skip
            continue
        if name in _NO_RECORDS:
            result.append((name, []))
            pos += 1
            if name == 'END':
                break  # the rest of the file is not a part of the deck
            continue
        records, pos = _read_records(tokens, pos + 1, name in _SINGLE_RECORD)
        if name == 'INCLUDE':
            inc_name = records[0][0]
            if not os.path.isabs(inc_name):
                inc_name = os.path.join(
                    os.path.dirname(os.path.abspath(fname)), inc_name
                )
            result += _expand_keywords(inc_name)
        else:
            result.append((name, records))
    return result


def read_well_controls(fname):
    """
    Read the well controls (WCONINJE, WCONPROD, WCONINJH, WCONHIST) and the injection temperatures (WTEMP, degrees C)
    from an Eclipse deck in METRIC units. The dates are tracked through START, DATES and TSTEP (in days).

    :param fname: path to the deck (``*.DATA``) or to a schedule file; INCLUDE keywords are followed
    :type fname: str
    :return: table with one row per well record and the columns DATE (pandas Timestamp), KEYWORD, and the items of
        the keyword (WELL, TYPE, STATUS, CMODE, RATE, ORAT, WRAT, GRAT, LRAT, BHP, TEMP, ...; missing and defaulted
        items are NaN or None); the date of START; and the date of the end of the schedule: the last DATES record,
        or the date after the last TSTEP
    :rtype: tuple[pandas.DataFrame, pandas.Timestamp, pandas.Timestamp]
    :raises ValueError: if the deck has no START, or has a keyword which changes the well controls or the units
        and is not supported (e.g. WELOPEN, WCYCLE, FIELD)
    """
    date = None
    start_date = None
    rows = []
    for name, records in _expand_keywords(fname):
        if name in _UNSUPPORTED or name in _UNSUPPORTED_UNITS:
            raise ValueError(
                f'{name} is not supported by the schedule reader (date {date}, file {fname}): '
                + (
                    'only METRIC units can be read'
                    if name in _UNSUPPORTED_UNITS
                    else 'it changes the well controls, which would be ignored'
                )
            )
        if name == 'START':
            date = start_date = _to_date(records[0])
        elif name == 'END':
            break
        elif name == 'METRIC':
            continue
        elif name == 'DATES':
            for rec in records:
                date = _to_date(rec)
        elif name == 'TSTEP':
            if date is None:
                raise ValueError('TSTEP requires START')
            date += pd.Timedelta(
                days=sum(float(x) for x in records[0] if x is not None)
            )
        else:
            if date is None:
                raise ValueError(name + ' requires START')
            item_names = _WELL_ITEMS[name]
            for rec in records:
                if len(rec) > len(item_names) and any(
                    x is not None for x in rec[len(item_names) :]
                ):
                    raise ValueError(
                        f'{name} on {date.date()} has more items than supported: '
                        + ' '.join(map(str, rec))
                    )
                row = dict(zip(item_names, rec, strict=False))
                if row.get('WELL') is None or '*' in row['WELL']:
                    raise ValueError(
                        f'{name} on {date.date()}: well name patterns and defaulted well names '
                        f'are not supported, got {row.get("WELL")}'
                    )
                for key in item_names:
                    if key in _NUMERIC_ITEMS:
                        row[key] = _to_number(row.get(key))
                    elif key != 'WELL' and row.get(key) is not None:
                        row[key] = row[key].upper()
                if name == 'WTEMP' and row.get('TEMP') is None:
                    raise ValueError(
                        f'WTEMP on {date.date()}, well {row["WELL"]}: no temperature'
                    )
                if name == 'WCONINJH' and row.get('CMODE') is None:
                    row['CMODE'] = (
                        'RATE'  # the default control mode of WCONINJH (item 12)
                    )
                row['DATE'] = date
                row['KEYWORD'] = name
                rows.append(row)
    if start_date is None:
        raise ValueError(
            f'START is not found in {fname}, the dates of the controls are not defined'
        )
    return pd.DataFrame(rows), start_date, date
