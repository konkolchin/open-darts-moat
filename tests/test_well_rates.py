import numpy as np
import pandas as pd

from darts.engines import well_control_iface
from darts.input.input_data import WellData
from darts.tools.well_rates import (
    add_history_to_time_data,
    add_water_rate_control,
    add_well_controls_from_sch,
    coarsen_rate_and_temperature,
    coarsen_rates,
    insert_bounds,
    read_doublet_rates_xlsx,
)


def test_coarsen_rates_preserves_volume():
    times = np.array([0.0, 1.0, 3.0, 7.0, 10.0])
    rates = np.array([10.0, 0.0, 30.0, 5.0])
    t, q = coarsen_rates(times, rates, 4.0)
    assert np.allclose(t, [0.0, 4.0, 8.0, 10.0])  # the last interval is the remainder
    assert np.allclose(q, [(10 + 0 + 30) / 4, (30 * 3 + 5 * 1) / 4, 5.0])
    assert np.isclose((q * np.diff(t)).sum(), (rates * np.diff(times)).sum())

    t, q = coarsen_rates(times, rates, 4.0, keep_remainder=False)
    assert np.allclose(t, [0.0, 4.0, 8.0])


def test_add_water_rate_control_mass_rate():
    wdata = WellData()
    for name in ['INJ', 'PRD']:
        wdata.add_well(name=name, loc_type='ijk', loc_ijk=(1, 1, 1))
    add_water_rate_control(
        wdata, 'INJ', 0.0, 100.0, True, 300.0, 70.0, temperature=300.0, density=990.0
    )
    add_water_rate_control(
        wdata, 'INJ', 5.0, 0.0, True, 300.0, 70.0, temperature=300.0, density=990.0
    )
    add_water_rate_control(wdata, 'PRD', 0.0, 100.0, False, 70.0, 70.0, density=990.0)

    (t0, c0), (t1, c1) = wdata.wells['INJ'].controls
    assert (
        c0.type == 'inj'
        and c0.rate == 99000.0
        and c0.rate_type == well_control_iface.MASS_RATE
    )
    assert (
        c1.type == 'prod' and c1.rate == 0.0 and c1.bhp_constraint == 70.0
    )  # zero rate injector -> producer
    assert wdata.wells['PRD'].controls[0][1].rate_type == well_control_iface.MASS_RATE


def test_add_history_piecewise_constant_rate():
    history = pd.DataFrame(
        {'time': [10.0, 20.0], 'hist_rate_INJ': [1.0, 2.0], 'hist_BHP': [100.0, 200.0]}
    )
    td = pd.DataFrame({'time': [5.0, 10.0, 15.0, 20.0]})
    td = add_history_to_time_data(td, history)
    assert np.allclose(td['hist_rate_INJ'], [1.0, 1.0, 2.0, 2.0])
    assert np.allclose(td['hist_BHP'], [100.0, 100.0, 150.0, 200.0])


def test_history_column_lookup():
    from darts.models.output import Output

    df = pd.DataFrame(
        columns=[
            'time',
            'hist_BHP',
            'hist_rate',
            'hist_mass_rate_INJ',
            'hist_mass_rate',
        ]
    )
    find = lambda key, well: Output.history_column(None, df, key, well)  # noqa: E731
    assert find('well_INJ_BHP', 'INJ') == 'hist_BHP'
    assert find('well_INJ_BHT', 'INJ') is None  # no hist_BHT column
    assert find('well_INJ_volumetric_rate_L_at_wh', 'INJ') == 'hist_rate'
    assert (
        find('well_INJ_mass_rate_L_at_wh', 'INJ') == 'hist_mass_rate_INJ'
    )  # the column of the well first
    assert find('well_PRD_mass_rate_L_by_sum_perfs', 'PRD') == 'hist_mass_rate'
    assert (
        find('well_INJ_mass_rate_V_at_wh', 'INJ') is None
    )  # only the liquid phase has history
    assert (
        find('well_INJ_perf_0_mass_rate_L', 'INJ') is None
    )  # no history of the perforation rates


def test_plot_history_style():
    import types

    import matplotlib

    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    from darts.models.output import Output

    df = pd.DataFrame(
        {'time': [1.0, 2.0], 'well_INJ_BHP': [200.0, 210.0], 'hist_BHP': [201.0, 209.0]}
    )
    out = types.SimpleNamespace(
        history_column=lambda *a: Output.history_column(None, *a),
        plot_steps=Output.plot_steps,
    )
    for marker, expected in [(None, 'None'), ('o', 'o')]:
        plt.figure()
        plt.plot(df['time'], df['well_INJ_BHP'], marker='o', label='calculated')
        Output.plot_history(out, df, 'well_INJ_BHP', 'INJ', marker)
        calculated, history = (
            plt.gca().lines
        )  # the history is plotted after the calculated data
        assert history.get_label() == 'history' and history.get_linestyle() == '--'
        assert history.get_marker() == expected and calculated.get_marker() == 'o'
        assert (
            history.get_markerfacecolor() == 'none'
        )  # hollow, over the filled markers
        assert history.get_drawstyle() == 'default'  # BHP: a state, not a step
        plt.close()

    # a rate: steps from t=0, history with the sign of the simulated rate (a producer)
    key = 'well_PRD_volumetric_rate_L_at_wh'
    df = pd.DataFrame(
        {'time': [1.0, 3.0], key: [-5.0, -7.0], 'hist_rate_PRD': [6.0, 8.0]}
    )
    plt.figure()
    Output.plot_steps(df['time'], df[key], marker='o', label='calculated')
    Output.plot_history(out, df, key, 'PRD', 'o')
    calculated, history = plt.gca().lines
    for line, y in [(calculated, [-5.0, -5.0, -7.0]), (history, [-6.0, -6.0, -8.0])]:
        assert line.get_drawstyle() == 'steps-pre'
        assert np.allclose(line.get_xdata(), [0.0, 1.0, 3.0])
        assert np.allclose(line.get_ydata(), y)
        assert line.get_markevery() == slice(
            1, None
        )  # no marker on the added t=0 point
    plt.close()


def test_plot_steps_start():
    import matplotlib

    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    from darts.models.output import Output

    plt.figure()
    (line,) = Output.plot_steps([12.0, 15.0], [1.0, 2.0], t_start=10.0)
    assert np.allclose(line.get_xdata(), [10.0, 12.0, 15.0])
    (line,) = Output.plot_steps(
        [0.0, 1.0], [1.0, 2.0]
    )  # already starts at t_start: nothing added
    assert np.allclose(line.get_xdata(), [0.0, 1.0]) and line.get_markevery() is None
    plt.close()


def test_plot_well_time_data_t_start(tmp_path):
    # a run restarted at t = 10: the saved well data starts with the step ending at t = 12, and the rates are drawn
    # from the restart time, not from t = 0
    import types

    import matplotlib

    matplotlib.use('Agg')

    from darts.models.output import Output

    key = 'well_PRD_volumetric_rate_L_at_wh'
    pd.DataFrame(
        {
            'time': [12.0, 15.0],
            key: [-5.0, -7.0],
            'hist_rate_PRD': [6.0, 8.0],
            'well_PRD_perf_0_volumetric_rate_L': [-5.0, -7.0],
            'well_PRD_BHP': [100.0, 99.0],
            'well_PRD_BHT': [350.0, 350.0],
        }
    ).to_pickle(tmp_path / 'well_time_data.pkl')

    out = Output.__new__(Output)
    out.output_folder = str(tmp_path)
    out.thermal = False
    out.t_start = 10.0  # as set by DartsModel.load_restart_data
    out.reservoir = types.SimpleNamespace(
        wells=[types.SimpleNamespace(name='PRD', perforations=[0])]
    )
    out.physics = types.SimpleNamespace(
        property_containers=[
            types.SimpleNamespace(phases_name=['L'], components_name=['H2O'])
        ]
    )
    starts = []

    def plot_steps(time, values, t_start=0.0, **kwargs):
        starts.append(t_start)
        return Output.plot_steps(time, values, t_start=t_start, **kwargs)

    out.plot_steps = plot_steps

    rates = dict(
        phase_molar_rate=False,
        phase_mass_rate=False,
        component_molar_rate=False,
        component_mass_rate=False,
        energy_rate=False,
    )
    out.plot_well_time_data(**rates)
    # perforation rate, total rate and its history, all from the restart time
    assert starts == [10.0, 10.0, 10.0]

    starts.clear()
    out.plot_well_time_data(
        **rates, t_start=0.0
    )  # the argument overrides the output's start
    assert starts == [0.0, 0.0, 0.0]


def test_coarsen_rates_too_long_timestep_raises():
    import pytest

    with pytest.raises(ValueError, match='coarse_timestep'):
        coarsen_rates(np.array([0.0, 1.0]), np.array([5.0]), 2.0)


def test_sch_reader_rejects_unsupported_records(tmp_path):
    import types

    import pytest

    head = 'START\n 1 JAN 2021 /\n'
    inj = "WCONINJE\n 'INJ' 'WATER' 'OPEN' 'RATE' 100 1* 300 /\n/\n"
    prd = "WCONPROD\n 'PRD' 'OPEN' 'LRAT' 3* 100 1* 70 /\n/\n"
    later = 'DATES\n 11 JAN 2021 /\n/\n'
    end = 'DATES\n 31 JAN 2021 /\n/\n'
    cases = [
        (inj.replace("'INJ'", "'XYZ'"), 'not defined in COMPDAT'),
        (inj.replace('OPEN', 'SHUT'), 'got SHUT'),
        (prd.replace('LRAT', 'GRUP'), 'got GRUP'),
        (
            prd.replace("'LRAT' 3* 100 1* 70", "'BHP' 3* 100 1* 1*"),
            'without the BHP target',
        ),
        (inj.replace('WATER', 'GAS'), 'got GAS'),
        (inj + later + prd.replace("'PRD'", "'P2'"), 'no control at START'),
        (
            inj + later + prd.replace("'PRD'", "'INJ'"),
            'changes between injector and producer',
        ),
    ]
    for body, expected in cases:
        (tmp_path / 'a.DATA').write_text(head + body + end)
        wdata = WellData()
        for name in ['INJ', 'PRD', 'P2']:
            wdata.add_well(name=name, loc_type='ijk', loc_ijk=(1, 1, 1))
        idata = types.SimpleNamespace(well_data=wdata)
        with pytest.raises(ValueError, match=expected):
            add_well_controls_from_sch(
                idata,
                str(tmp_path / 'a.DATA'),
                bhp_limit_inj=300.0,
                bhp_limit_prod=70.0,
            )


def test_sch_coarse_temperature_is_rate_weighted(tmp_path):
    import types

    # 20 C at 100 m3/day for 10 days, then 40 C at 400 m3/day for 20 days
    deck = (
        'START\n 1 JAN 2021 /\n'
        "WCONINJE\n 'INJ' 'WATER' 'OPEN' 'RATE' 100 1* 300 /\n/\n"
        "WTEMP\n 'INJ' 20 /\n/\n"
        'DATES\n 11 JAN 2021 /\n/\n'
        "WCONINJE\n 'INJ' 'WATER' 'OPEN' 'RATE' 400 1* 300 /\n/\n"
        "WTEMP\n 'INJ' 40 /\n/\n"
        'DATES\n 31 JAN 2021 /\n/\n'
    )
    (tmp_path / 'a.DATA').write_text(deck)

    def controls(coarse_timestep):
        wdata = WellData()
        wdata.add_well(name='INJ', loc_type='ijk', loc_ijk=(1, 1, 1))
        add_well_controls_from_sch(
            types.SimpleNamespace(well_data=wdata),
            str(tmp_path / 'a.DATA'),
            bhp_limit_inj=300.0,
            bhp_limit_prod=70.0,
            coarse_timestep=coarse_timestep,
            density=1000.0,
        )
        ctrl = wdata.wells['INJ'].controls
        return (
            np.array([c.rate for _, c in ctrl]) / 1000.0,
            np.array([c.inj_bht for _, c in ctrl]) - 273.15,
        )

    rate, temp = controls(None)  # one control per record
    assert np.allclose(rate, [100.0, 400.0]) and np.allclose(temp, [20.0, 40.0])

    rate, temp = controls(30.0)  # one interval: the same volume and heat as the records
    assert np.allclose(rate, [(100 * 10 + 400 * 20) / 30])
    assert np.allclose(
        temp, [(100 * 10 * 20 + 400 * 20 * 40) / (100 * 10 + 400 * 20)]
    )  # 37.8 C, the WTEMP at the interval start would be 20 C


def _read_sch(tmp_path, deck, wells, coarse_timestep=None):
    import types

    (tmp_path / 'a.DATA').write_text(deck)
    wdata = WellData()
    for name in wells:
        wdata.add_well(name=name, loc_type='ijk', loc_ijk=(1, 1, 1))
    times = add_well_controls_from_sch(
        types.SimpleNamespace(well_data=wdata),
        str(tmp_path / 'a.DATA'),
        bhp_limit_inj=300.0,
        bhp_limit_prod=70.0,
        coarse_timestep=coarse_timestep,
    )
    return times, wdata


def test_sch_history_bhp_is_observed(tmp_path):
    # the BHP item of WCONINJH/WCONHIST is the observed BHP: the target under CMODE BHP (WCONINJH item 12),
    # ignored under a rate control, whose limit is bhp_limit_*
    deck = (
        'START\n 1 JAN 2021 /\n'
        "WCONINJH\n 'INJ' 'WATER' 'OPEN' 100 250 /\n/\n"
        "WCONHIST\n 'PRD' 'OPEN' 'LRAT' 0 100 0 3* 120 /\n/\n"
        'DATES\n 11 JAN 2021 /\n/\n'
        "WCONINJH\n 'INJ' 'WATER' 'OPEN' 200 255 /\n/\n"
        "WCONHIST\n 'PRD' 'OPEN' 'LRAT' 0 200 0 3* 115 /\n/\n"
        'DATES\n 21 JAN 2021 /\n/\n'
        "WCONINJH\n 'INJ' 'WATER' 'OPEN' 1* 260 6* 'BHP' /\n/\n"
        "WCONHIST\n 'PRD' 'OPEN' 'BHP' 0 1* 0 3* 110 /\n/\n"
        'DATES\n 31 JAN 2021 /\n/\n'
    )
    times, wdata = _read_sch(tmp_path, deck, ['INJ', 'PRD'])
    inj, prd = wdata.wells['INJ'].controls, wdata.wells['PRD'].controls
    assert np.allclose(times, [0.0, 10.0, 20.0, 30.0])
    assert [(c.mode, c.bhp_constraint) for _, c in inj[:2]] == [('rate', 300.0)] * 2
    assert [(c.mode, c.bhp_constraint) for _, c in prd[:2]] == [('rate', 70.0)] * 2
    assert (inj[2][1].type, inj[2][1].mode, inj[2][1].bhp) == ('inj', 'bhp', 260.0)
    assert (prd[2][1].type, prd[2][1].mode, prd[2][1].bhp) == ('prod', 'bhp', 110.0)


def test_sch_history_bhp_does_not_split(tmp_path, capsys):
    # an observed BHP changing at every record of a rate-controlled history well is not a limit change
    deck = 'START\n 1 JAN 2021 /\n'
    for day in range(1, 21):
        deck += f"WCONHIST\n 'PRD' 'OPEN' 'LRAT' 0 100 0 3* {100 + day} /\n/\n"
        deck += f'DATES\n {day + 1} JAN 2021 /\n/\n'
    times, wdata = _read_sch(tmp_path, deck, ['PRD'], coarse_timestep=10.0)
    assert np.allclose(times, [0.0, 10.0, 20.0])
    assert all(c.bhp_constraint == 70.0 for _, c in wdata.wells['PRD'].controls)
    assert 'split' not in capsys.readouterr().out


def test_sch_coarse_keeps_bhp_limit_changes(tmp_path, capsys):
    import types

    # INJ: 100 m3/day, limit 300 bar, then 400 m3/day, limit 250 bar from day 10; PRD: limit 70 bar, 80 from day 25
    deck = (
        'START\n 1 JAN 2021 /\n'
        "WCONINJE\n 'INJ' 'WATER' 'OPEN' 'RATE' 100 1* 300 /\n/\n"
        "WCONPROD\n 'PRD' 'OPEN' 'LRAT' 3* 100 1* 70 /\n/\n"
        "WTEMP\n 'INJ' 20 /\n/\n"
        'DATES\n 11 JAN 2021 /\n/\n'
        "WCONINJE\n 'INJ' 'WATER' 'OPEN' 'RATE' 400 1* 250 /\n/\n"
        "WTEMP\n 'INJ' 40 /\n/\n"
        'DATES\n 21 JAN 2021 /\n/\n'
        "WCONPROD\n 'PRD' 'OPEN' 'LRAT' 3* 300 1* 70 /\n/\n"  # rate change only: no split
        'DATES\n 26 JAN 2021 /\n/\n'
        "WCONPROD\n 'PRD' 'OPEN' 'LRAT' 3* 300 1* 80 /\n/\n"
        'DATES\n 10 FEB 2021 /\n/\n'
    )
    (tmp_path / 'a.DATA').write_text(deck)
    wdata = WellData()
    for name in ['INJ', 'PRD']:
        wdata.add_well(name=name, loc_type='ijk', loc_ijk=(1, 1, 1))
    times = add_well_controls_from_sch(
        types.SimpleNamespace(well_data=wdata),
        str(tmp_path / 'a.DATA'),
        bhp_limit_inj=300.0,
        bhp_limit_prod=70.0,
        coarse_timestep=20.0,
    )
    # regular bounds 0, 20, 40 split at the limit changes on days 10 and 25
    assert np.allclose(times, [0.0, 10.0, 20.0, 25.0, 40.0])
    assert '2 BHP limit change(s)' in capsys.readouterr().out

    inj = wdata.wells['INJ'].controls
    prd = wdata.wells['PRD'].controls
    assert np.allclose([t for t, _ in inj], times[:-1])
    assert [c.bhp_constraint for _, c in inj] == [300.0, 250.0, 250.0, 250.0]
    assert [c.bhp_constraint for _, c in prd] == [70.0, 70.0, 70.0, 80.0]
    # the rates are still averaged over the (split) intervals: PRD 100 m3/day to day 20, then 300
    assert np.allclose([c.rate / 1000.0 for _, c in prd], [100.0, 100.0, 300.0, 300.0])
    assert np.allclose([c.rate / 1000.0 for _, c in inj], [100.0, 400.0, 400.0, 400.0])
    assert np.allclose([c.inj_bht - 273.15 for _, c in inj], [20.0, 40.0, 40.0, 40.0])
    assert np.allclose(wdata.history['time'], times[1:])


def test_insert_bounds():
    bounds = np.array([0.0, 10.0, 20.0])
    assert np.allclose(
        insert_bounds(bounds, [5.0, 10.0 + 1e-12, -1.0, 20.0, 25.0]), [0, 5, 10, 20]
    )
    assert np.allclose(insert_bounds(bounds, []), bounds)


def test_doublet_xlsx_reader_rejects_unordered_times(tmp_path):
    import pytest

    with pytest.raises(ValueError, match='strictly increasing'):
        _read_doublet_xlsx(tmp_path, [0, 5, 5, 10], [1.0] * 4, [20.0] * 4, None)


def _read_doublet_xlsx(tmp_path, minutes, rate, inj_temp, coarse_timestep):
    import types

    n = len(minutes)
    fname = str(tmp_path / 'schedule.xlsx')
    pd.DataFrame(
        {
            'times': pd.Timestamp('2000-01-01 12:00')
            + pd.to_timedelta(minutes, unit='min'),
            'Flow rate[m3/h]': rate,
            'INJ T[C]': inj_temp,
            'INJ WHP[bar]': np.full(n, 42.0),
            'PROD T[c]': np.full(n, 30.0),
        }
    ).to_excel(fname, index=False)

    wdata = WellData()
    for name in ['I1', 'P1']:
        wdata.add_well(name=name, loc_type='ijk', loc_ijk=(1, 1, 1))
    idata = types.SimpleNamespace(well_data=wdata)
    times = read_doublet_rates_xlsx(
        idata, fname, 'I1', 'P1', coarse_timestep, 400.0, 50.0, rate_mult=24.0
    )
    controls = wdata.wells['I1'].controls
    # a zero-rate injector is set as a producer, which has no injection temperature
    temp = (
        np.array([np.nan if c.inj_bht is None else c.inj_bht for _, c in controls])
        - 273.15
    )
    rate_m3h = np.array([c.rate for _, c in controls]) / 1000.0 / 24.0
    return times, rate_m3h, temp


def test_doublet_xlsx_schedule_one_control_per_record(tmp_path):
    # without coarse_timestep each record holds until the next one; the last record is the end of the data
    minutes = [0, 3, 5, 60, 70]
    times, rate, temp = _read_doublet_xlsx(
        tmp_path,
        minutes,
        [10.0, 15.0, 20.0, 21.0, 30.0],
        [20.0, 21.0, 22.0, 23.0, 30.0],
        None,
    )
    assert np.allclose(times * 24 * 60, minutes)
    assert np.allclose(rate, [10.0, 15.0, 20.0, 21.0])
    assert np.allclose(temp, [20.0, 21.0, 22.0, 23.0])


def test_doublet_xlsx_log_coarse_temperature_is_rate_weighted(tmp_path):
    # hour 1: 10 m3/h at 22 C for 20 min, then 30 m3/h at 30 C for 40 min
    # hour 2: no rate, 20 C then 40 C for 30 min each
    times, rate, temp = _read_doublet_xlsx(
        tmp_path,
        [0, 20, 60, 90, 120],
        [10.0, 30.0, 0.0, 0.0, 0.0],
        [22.0, 30.0, 20.0, 40.0, 40.0],
        1.0 / 24,
    )
    assert np.allclose(times * 24, [0.0, 1.0, 2.0])
    assert np.allclose(rate, [(10 * 20 + 30 * 40) / 60, 0.0])
    # the same injected heat as the records
    assert np.isclose(temp[0], (10 * 20 * 22 + 30 * 40 * 30) / (10 * 20 + 30 * 40))
    assert np.isnan(temp[1])  # hour 2 injects nothing


def test_coarsen_rate_and_temperature_preserves_heat(capsys):
    # 10 m3/day at 300 K for 1 day, 30 m3/day at 340 K for 3 days, then 1 day without flow at 280 K and 320 K
    times = np.array([0.0, 1.0, 4.0, 4.5, 5.0])
    rates = np.array([10.0, 30.0, 0.0, 0.0])
    temps = np.array([300.0, 340.0, 280.0, 320.0])
    t, q, temp = coarsen_rate_and_temperature(times, rates, temps, 4.0, label='INJ: ')
    assert np.allclose(t, [0.0, 4.0, 5.0])
    assert np.allclose(q, [(10 + 90) / 4, 0.0])
    assert np.isclose(
        temp[0], (10 * 300 + 90 * 340) / 100
    )  # the same heat as the records
    assert np.isclose(temp[1], 300.0)  # no flow: the time average
    assert 'WARNING: INJ: coarse_timestep=4' in capsys.readouterr().out

    # a constant rate: the rate-weighted temperature is the time average, the merge is still reported
    t, q, temp = coarsen_rate_and_temperature(
        times[:3], [20.0, 20.0], [300.0, 340.0], 4.0, label='INJ: '
    )
    assert np.isclose(temp[0], 330.0)
    out = capsys.readouterr().out
    assert 'merges different injection temperatures in 1 of 1 intervals' in out
    assert 'time average differs' not in out

    # records without flow inject no heat: their temperature is not reported
    t, q, temp = coarsen_rate_and_temperature(
        times[:3], [20.0, 0.0], [300.0, 340.0], 4.0, label='INJ: '
    )
    assert np.isclose(temp[0], 300.0) and capsys.readouterr().out == ''

    # a constant temperature is kept exactly and gives no warning
    t, q, temp = coarsen_rate_and_temperature(times, rates, np.full(4, 301.15), 4.0)
    assert np.all(temp == 301.15) and capsys.readouterr().out == ''


def test_sch_bhp_control(tmp_path, capsys):
    import types

    import pytest

    # the injector switches from rate to BHP control after 10 days, the producer is BHP-controlled throughout
    deck = (
        'START\n 1 JAN 2021 /\n'
        "WCONINJE\n 'INJ' 'WATER' 'OPEN' 'RATE' 100 1* 300 /\n/\n"
        "WCONPROD\n 'PRD' 'OPEN' 'BHP' 3* 100 1* 120 /\n/\n"
        "WTEMP\n 'INJ' 30 /\n/\n"
        'DATES\n 11 JAN 2021 /\n/\n'
        "WCONINJE\n 'INJ' 'WATER' 'OPEN' 'BHP' 100 1* 280 /\n/\n"
        'DATES\n 31 JAN 2021 /\n/\n'
    )
    (tmp_path / 'a.DATA').write_text(deck)

    def read(coarse_timestep):
        wdata = WellData()
        for name in ['INJ', 'PRD']:
            wdata.add_well(name=name, loc_type='ijk', loc_ijk=(1, 1, 1))
        times = add_well_controls_from_sch(
            types.SimpleNamespace(well_data=wdata),
            str(tmp_path / 'a.DATA'),
            bhp_limit_inj=300.0,
            bhp_limit_prod=70.0,
            coarse_timestep=coarse_timestep,
        )
        return times, wdata

    times, wdata = read(None)
    assert np.allclose(times, [0.0, 10.0, 30.0])
    (_, i0), (_, i1) = wdata.wells['INJ'].controls
    assert (i0.mode, i0.rate, i0.bhp_constraint) == ('rate', 100000.0, 300.0)
    assert (i1.type, i1.mode, i1.bhp) == ('inj', 'bhp', 280.0)
    assert np.isclose(i1.inj_bht, 303.15)  # WTEMP still applies
    assert all(
        c.type == 'prod' and c.mode == 'bhp' and c.bhp == 120.0
        for _, c in wdata.wells['PRD'].controls
    )
    hist = wdata.history
    assert hist['hist_rate_INJ'][0] == 100.0 and np.isnan(hist['hist_rate_INJ'][1])
    assert hist['hist_rate_PRD'].isna().all()

    with pytest.raises(ValueError, match='cannot be averaged'):
        read(15.0)
