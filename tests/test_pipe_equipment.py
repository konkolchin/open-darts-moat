"""
Synthetic equipment checks; curves do not describe any commercial machine.
"""

import numpy as np
import pytest

from darts.pipes.equipment import (
    EquipmentCurve,
    IncompressibleLiquidPump,
    isentropic_compressor_work,
)


def synthetic_pump() -> IncompressibleLiquidPump:
    return IncompressibleLiquidPump(
        EquipmentCurve([0, 0.02, 0.04], [80, 60, 0]),
        EquipmentCurve([0, 0.02, 0.04], [0.4, 0.8, 0.5]),
        3000,
        9.80665,
        rated_flow=0.02,
        interpolation='suter',
    )


def test_synthetic_water_pump_operating_point() -> None:
    result = synthetic_pump().evaluate(0.02, 1000, 3000)
    np.testing.assert_allclose(result.pressure_rise, 1000 * 9.80665 * 60)
    np.testing.assert_allclose(result.fluid_power, 0.02 * result.pressure_rise / 0.8)
    np.testing.assert_allclose(result.fluid_power, 1000 * 0.02 * result.enthalpy_rise)


def test_affinity_scaling_and_zero_flow() -> None:
    pump = synthetic_pump()
    first = pump.evaluate(0.01, 1000, 3000)
    second = pump.evaluate(0.02, 1000, 6000)
    np.testing.assert_allclose(second.pressure_rise, 4 * first.pressure_rise)
    np.testing.assert_allclose(second.fluid_power, 8 * first.fluid_power)
    stopped_flow = pump.evaluate(0, 1000, 3000)
    assert stopped_flow.fluid_power == 0
    assert np.isfinite(stopped_flow.enthalpy_rise)


def test_pump_partials() -> None:
    pump = synthetic_pump()
    point = np.array([0.012, 997.0, 2900.0])
    base = pump.evaluate(*point)
    for j, step in enumerate([1e-7, 1e-3, 1e-2]):
        delta = np.zeros(3)
        delta[j] = step
        plus, minus = pump.evaluate(*(point + delta)), pump.evaluate(*(point - delta))
        for value, derivative in [
            ('pressure_rise', 'pressure_derivatives'),
            ('fluid_power', 'power_derivatives'),
            ('enthalpy_rise', 'enthalpy_derivatives'),
        ]:
            numerical = (getattr(plus, value) - getattr(minus, value)) / (2 * step)
            np.testing.assert_allclose(
                getattr(base, derivative)[j], numerical, rtol=1e-7, atol=1e-7
            )


def test_compressor_work_and_partials() -> None:
    point = np.array([2.0, 300000.0, 350000.0, 0.8])
    result = isentropic_compressor_work(*point)
    assert result.outlet_enthalpy == 362500
    assert result.fluid_power == 125000
    for j, step in enumerate([1e-5, 0.1, 0.1, 1e-6]):
        delta = np.zeros(4)
        delta[j] = step
        plus = isentropic_compressor_work(*(point + delta))
        minus = isentropic_compressor_work(*(point - delta))
        for value, derivative in [
            ('outlet_enthalpy', 'enthalpy_derivatives'),
            ('fluid_power', 'power_derivatives'),
        ]:
            numerical = (getattr(plus, value) - getattr(minus, value)) / (2 * step)
            np.testing.assert_allclose(
                getattr(result, derivative)[j], numerical, rtol=1e-7, atol=1e-5
            )


def test_curve_validation_and_limits() -> None:
    with pytest.raises(ValueError):
        EquipmentCurve([0, 0], [10, 20])
    curve = EquipmentCurve([0, 1, 2], [20, 10, 5])
    assert curve.evaluate(1) == (10, -5)
    with pytest.raises(IndexError):
        curve.evaluate(3)
    with pytest.raises(ValueError):
        synthetic_pump().evaluate(0.01, 1000, 0)
    with pytest.raises(ValueError):
        isentropic_compressor_work(1, 300000, 350000, 0)
