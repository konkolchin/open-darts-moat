"""
Synthetic pump momentum closure and native shaft-work assembly checks.
"""

import importlib.util
from pathlib import Path

import numpy as np
import pytest
from scipy.optimize import brentq

from darts.engines import pipe_solve_pump_connection, value_vector
from darts.pipes.equipment import EquipmentCurve, IncompressibleLiquidPump


def pump(interpolation='suter') -> IncompressibleLiquidPump:
    return IncompressibleLiquidPump(
        EquipmentCurve([0, 0.5, 1], [80, 40, 0]),
        EquipmentCurve([0, 0.5, 1], [0.8, 0.8, 0.8]),
        3000,
        9.80665,
        rated_flow=1.0,
        interpolation=interpolation,
    )


def test_implicit_pump_operating_point_and_partials() -> None:
    machine = pump()
    point = np.array([100.0, 1000.0, 997.0])

    def solve(x):
        return pipe_solve_pump_connection(machine, *x, 0.01, 0.1, 3000)

    result = solve(point)
    flow_curve_points = np.array([0.0, 0.5, 1.0])
    head_curve_points = np.array([80.0, 40.0, 0.0])
    angles = np.arctan(flow_curve_points)

    def head(q):
        return (1 + q**2) * np.interp(
            np.arctan(q), angles, head_curve_points / (1 + flow_curve_points**2)
        )

    expected_q = brentq(
        lambda q: point[1] * q / 0.01 - point[0] - 0.1 * point[2] * 9.80665 * head(q),
        0.0,
        1.0,
        xtol=1e-15,
    )
    np.testing.assert_allclose(result.volume_rate, expected_q, rtol=1e-14)
    np.testing.assert_allclose(result.mass_flux, point[0] + 0.1 * result.pressure_rise)
    np.testing.assert_allclose(
        result.fluid_power,
        point[2]
        * (1 + expected_q**2)
        * np.interp(
            np.arctan(expected_q),
            angles,
            9.80665
            * flow_curve_points
            * head_curve_points
            / (0.8 * (1 + flow_curve_points**2)),
        ),
    )
    for j in range(3):
        delta = np.zeros(3)
        delta[j] = 1e-3
        plus, minus = solve(point + delta), solve(point - delta)
        for field, derivatives in [
            ('mass_flux', 'flux_derivatives'),
            ('fluid_power', 'power_derivatives'),
        ]:
            numerical = (getattr(plus, field) - getattr(minus, field)) / (2 * delta[j])
            np.testing.assert_allclose(
                getattr(result, derivatives)[j], numerical, rtol=1e-7, atol=1e-8
            )


def test_implicit_pump_rejects_unsupported_operating_ranges() -> None:
    with pytest.raises(ValueError, match='operating point'):
        pipe_solve_pump_connection(pump(), -1e8, 1000, 997, 0.01, 0.1, 3000)
    with pytest.raises(ValueError, match='operating point'):
        pipe_solve_pump_connection(pump(), 1e8, 1000, 997, 0.01, 0.1, 3000)
    rising = IncompressibleLiquidPump(
        EquipmentCurve([0, 1], [0, 80]),
        EquipmentCurve([0, 1], [0.8, 0.8]),
        3000,
        9.80665,
        rated_flow=0.5,
        interpolation='suter',
    )
    with pytest.raises(ValueError, match='nonincreasing'):
        pipe_solve_pump_connection(rising, 100, 1000, 997, 0.01, 0.1, 3000)


def test_affinity_scaled_curve_endpoint_does_not_extrapolate_from_roundoff() -> None:
    machine = IncompressibleLiquidPump(
        EquipmentCurve([0, 0.02, 0.04], [80, 40, 0]),
        EquipmentCurve([0, 0.02, 0.04], [0.8, 0.8, 0.8]),
        3000,
        9.80665,
        rated_flow=0.02,
        interpolation='suter',
    )
    speed = 2501.0
    maximum = speed / 3000 * 0.04
    # Endpoint interpolation can leave roundoff after converting head to pressure.
    assert machine.evaluate(maximum, 1000, speed).pressure_rise == pytest.approx(
        0.0, abs=1e-9
    )
    result = pipe_solve_pump_connection(machine, 0, 1000, 1000, 0.01, 0.1, speed)
    assert 0 < result.volume_rate < maximum


def liquid_model(interpolation='suter'):
    root = Path(__file__).resolve().parents[1]
    path = root / 'models/dfm_well/1ph_1comp_thermal_dfm_well_vs_olga/model.py'
    spec = importlib.util.spec_from_file_location('pump_liquid_ph_model', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    model = module.Model()
    original_set_wells = model.set_wells

    def set_wells():
        original_set_wells()
        well = model.reservoir.wells[0]
        well.segment_volumes[0] = well.segment_volumes[-1] = 1e4
        model.wells['I1'].add_pump(2, pump(interpolation), 3000)

    def initial_conditions():
        physics = model.physics
        physics.set_initial_conditions_from_array(
            mesh=model.reservoir.mesh,
            input_distribution={'pressure': 100.0, 'temperature': 280.0},
        )
        thermal = value_vector([0.0])
        physics.thermal_var_operator.evaluate(value_vector([100.0, 280.0]), thermal)
        for well in model.reservoir.wells:
            well.init_state = value_vector(
                np.tile([100.0, thermal[0]], well.num_segments)
            )

    model.set_wells = set_wells
    model.set_initial_conditions = initial_conditions
    model.set_well_controls = lambda: None
    model.apply_rhs_flux = lambda dt, t: None
    model.init()
    pipe = model.wells['I1']
    pipe.prop_eval_method = 'OBL'
    return model, pipe


@pytest.mark.parametrize('differentiation', ['OBL', 'numerical'])
@pytest.mark.parametrize('interpolation', ['linear', 'suter'])
def test_pump_work_is_added_once_with_both_endpoint_jacobians(
    differentiation, interpolation
) -> None:
    model, pipe = liquid_model(interpolation)
    pipe.diff_method = differentiation
    pipe.eps_p = pipe.eps_temp = 1e-5
    engine, well = model.physics.engine, model.reservoir.wells[0]
    dt = model.ts_control.dt_first
    model.assemble_dfm_linear_system(dt, 0, 0)
    power = pipe.native.diagnostic('equipment_power')
    derivatives = pipe.native.diagnostic('equipment_power_derivatives').reshape(-1, 4)
    assert power[2] > 0
    assert np.count_nonzero(power) == 1
    rhs, jac = np.asarray(engine.RHS).copy(), np.asarray(engine.jac_vals).copy()
    np.testing.assert_allclose(
        rhs.reshape(-1, 2).sum(axis=0),
        [0.0, -dt * 86.4 * power[2]],
        atol=1e-6,
        rtol=1e-10,
    )
    engine.finish_assembly(dt)
    rhs_delta, jac_delta = (
        rhs - np.asarray(engine.RHS),
        jac - np.asarray(engine.jac_vals),
    )
    expected_rhs, expected_jac = np.zeros_like(rhs), np.zeros_like(jac)
    right, left = well.well_head_idx + 3, well.well_head_idx + 2
    expected_rhs[right * 2 + 1] = -dt * 86.4 * power[2]
    rows, cols = np.asarray(engine.jac_rows), np.asarray(engine.jac_cols)
    for side, block in enumerate([left, right]):
        slot = next(
            slot for slot in range(rows[right], rows[right + 1]) if cols[slot] == block
        )
        start = (slot * 2 + 1) * 2
        expected_jac[start : start + 2] = (
            -dt * 86.4 * derivatives[2, side * 2 : side * 2 + 2]
        )
    np.testing.assert_allclose(rhs_delta, expected_rhs, rtol=1e-10, atol=1e-9)
    np.testing.assert_allclose(jac_delta, expected_jac, rtol=1e-9, atol=1e-9)
    for j, block in enumerate([left, right]):
        for v in range(2):
            index = block * 2 + v
            base = np.asarray(engine.X)[index]
            step = 1e-5
            samples = []
            for sign in [1, -1]:
                np.asarray(engine.X)[index] = base + sign * step
                model.assemble_dfm_linear_system(dt, 0, 1)
                samples.append(pipe.native.diagnostic('equipment_power')[2])
            np.asarray(engine.X)[index] = base
            numerical = (samples[0] - samples[1]) / (2 * step)
            np.testing.assert_allclose(
                derivatives[2, j * 2 + v], numerical, rtol=2e-5, atol=1e-4
            )


def test_pump_rejects_gas_and_failed_candidate_cannot_be_accepted() -> None:
    model, pipe = liquid_model()
    engine = model.physics.engine
    thermal = value_vector([0.0])
    model.physics.thermal_var_operator.evaluate(value_vector([5.0, 300.0]), thermal)
    np.asarray(engine.X).reshape(-1, 2)[:] = [5.0, thermal[0]]
    np.asarray(engine.Xn)[:] = np.asarray(engine.X)
    with pytest.raises(ValueError, match='single-phase liquid'):
        model.assemble_dfm_linear_system(model.ts_control.dt_first, 0, 0)
    with pytest.raises(RuntimeError, match='accept'):
        pipe.accept_pipe_state()


def test_invalid_pump_configuration_cannot_leave_a_partial_runtime() -> None:
    model, pipe = liquid_model()
    pipe.pumps[0] = (2, pump(), 0.0)
    with pytest.raises(ValueError, match='pump connection'):
        pipe.configure_native()
    assert pipe.native is None
    pipe.pumps[0] = (2, pump(), 3000.0)
    model.assemble_dfm_linear_system(model.ts_control.dt_first, 0, 0)
    assert pipe.native.diagnostic('equipment_power')[2] > 0


@pytest.mark.parametrize('interpolation', ['linear', 'suter'])
def test_pumped_liquid_transient_converges(tmp_path, interpolation) -> None:
    model, pipe = liquid_model(interpolation)
    model.ts_control.dt_first = 0.001 / 86400
    model.ts_control.dt_max = 0.01 / 86400
    model.set_output(output_folder=str(tmp_path))
    model.run(0.05 / 86400)
    np.testing.assert_allclose(model.physics.engine.t, 0.05 / 86400, atol=1e-15, rtol=0)
    assert pipe.native.accepted_steps > 1
    assert pipe.native.diagnostic('equipment_power')[2] > 0
    assert np.isfinite(np.asarray(model.physics.engine.X)).all()
