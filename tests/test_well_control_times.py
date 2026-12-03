import pytest

from darts.input.input_data import WellData


def check(control_times, time_steps):
    wdata = WellData()
    for name, times in control_times.items():
        wdata.add_well(name=name, loc_type='ijk', loc_ijk=(1, 1, 1))
        wdata.wells[name].controls = [(t, None) for t in times]
    wdata.check_control_times(time_steps)


def test_controls_at_report_step_starts_pass():
    check({'INJ': [0.0, 2.0, 4.0], 'PRD': [0.0]}, [2.0, 2.0, 2.0])
    # the report steps of the cases: one step per control interval
    t = [0.0, 1.0 / 24, 2.0 / 24, 0.3, 1.7]
    check({'INJ': t[:-1]}, [t1 - t0 for t0, t1 in zip(t[:-1], t[1:], strict=False)])
    # a control after the start of the last step is not applied, so it is not checked
    check({'INJ': [0.0, 5.0, 7.0]}, [2.0, 2.0, 2.0])


def test_two_controls_in_one_report_step_fail():
    with pytest.raises(ValueError, match='t = 1.0 days is not at the start'):
        check({'INJ': [0.0, 1.0, 2.0]}, [2.0, 2.0, 2.0])


def test_control_inside_a_report_step_fails():
    with pytest.raises(ValueError, match='t = 1.5 days.*t = 2.0 days'):
        check({'INJ': [0.0, 1.5]}, [2.0, 2.0])


def test_two_controls_at_the_same_time_fail():
    with pytest.raises(ValueError, match='both due'):
        check({'INJ': [0.0, 2.0, 2.0]}, [2.0, 2.0])


def test_unsorted_controls_fail():
    with pytest.raises(ValueError, match='not sorted'):
        check({'INJ': [10.0, 0.0]}, [10.0, 10.0])


def test_step_start_rounding():
    # the step starts are accumulated: 0.1 + 0.2 = 0.30000000000000004
    # a control slightly before the step start is due at that step
    check({'INJ': [0.0, 0.1, 0.3]}, [0.1, 0.2, 0.1])
    # a control slightly after it is due only at the next step
    with pytest.raises(ValueError, match='not at the start of a report step'):
        check({'INJ': [0.0, 0.1, 0.3 + 1e-6]}, [0.1, 0.2, 0.1, 0.1])
