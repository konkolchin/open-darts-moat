"""
Native pipe lifecycle, local derivatives and explicit connection identities.
"""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from darts.engines import (
    index_vector,
    operator_set_evaluator_iface,
    pipe_colebrook_fanning,
    pipe_runtime,
    pipe_runtime_config,
    value_vector,
    well_control_iface,
)


class ConstantProperties(operator_set_evaluator_iface):
    def __init__(self, values: list[float]):
        super().__init__()
        self.values = values
        self.fail = False

    def evaluate(self, state, values) -> int:
        if self.fail:
            return -1
        np.asarray(values)[:] = self.values
        return 0


def configuration(numerical: bool = False) -> pipe_runtime_config:
    cfg = pipe_runtime_config()
    cfg.n_vars, cfg.n_phases, cfg.n_components, cfg.n_ops = 1, 2, 1, 5
    cfg.phase_indices = index_vector([0, 1])
    cfg.block_ids = index_vector([0, 1, 2])
    cfg.property_stride = 8
    cfg.property_indices = index_vector(range(8))
    cfg.pressure_operator, cfg.density_operator, cfg.saturation_operator = 0, 1, 3
    cfg.distances = value_vector([10, 20])
    cfg.transport_distances = value_vector([10, 10, 20, 20])
    cfg.inclinations = value_vector([0, 0])
    cfg.area, cfg.perimeter = 0.01, 0.4
    parameters = cfg.drift_flux
    parameters.gravity = 0
    cfg.drift_flux = parameters
    cfg.numerical_derivatives = numerical
    cfg.perturbations = value_vector([1e-4])
    return cfg


def make_runtime(numerical: bool = False):
    provider = ConstantProperties([0, 0, 0, 0, 1, 1000, 1, 1])
    return pipe_runtime(configuration(numerical), provider), provider


def outflow_runtime(side):
    cfg = configuration()
    cfg.distances = value_vector([25.0, 25.0])
    cfg.transport_distances = value_vector([25.0] * 4)
    cfg.area, cfg.perimeter = np.pi * 0.1**2 / 4.0, np.pi * 0.1
    parameters = cfg.drift_flux
    parameters.diameter, parameters.relative_roughness = 0.1, 0.001
    cfg.drift_flux = parameters
    provider = ConstantProperties([0.0, 0.0, 0.0, 0.0, 1.0, 1000.0, 1.0, 1.0])
    runtime = pipe_runtime(cfg, provider)
    runtime.set_outflow_boundary(2 * side)
    states = [1.0, 1.5, 2.0] if side == 0 else [2.0, 1.5, 1.0]
    evaluate(runtime, states, states)
    runtime.accept()
    return runtime, provider, cfg, states


@pytest.mark.parametrize('side', [0, 1])
def test_outflow_pressure_balance_has_no_artificial_momentum_recovery(side):
    runtime, _, cfg, old = outflow_runtime(side)
    friction = pipe_colebrook_fanning(np.array([200000.0]), 0.001)[0]
    pressure_drop = 2.0 * friction * 1000.0 * 2.0**2 * 25.0 / 0.1 / 1e5
    state = [1.0, 1.0 + pressure_drop, 1.0 + 2.0 * pressure_drop]
    if side == 1:
        state.reverse()
    velocity = evaluate(runtime, old, state, time=1 / 86400).reshape(2, 2)[1] / 86400
    edge = 0 if side == 0 else -1
    assert velocity[edge] == pytest.approx(-2.0 if side == 0 else 2.0, rel=1e-12)
    momentum = cfg.area * 1000.0 * 2.0**2
    assert runtime.diagnostic('left_transport')[edge] == pytest.approx(momentum)
    assert runtime.diagnostic('right_transport')[edge] == pytest.approx(momentum)
    # A failed trial and retry continue to use the same accepted outflow.
    evaluate(runtime, old, list(reversed(state)), dt=2 / 86400, time=1 / 86400)
    evaluate(runtime, old, state, time=1 / 86400)
    assert runtime.diagnostic('left_transport')[edge] == pytest.approx(momentum)
    runtime.reset()
    evaluate(runtime, old, old)
    np.testing.assert_array_equal(runtime.diagnostic('left_transport'), np.zeros(2))
    np.testing.assert_array_equal(runtime.diagnostic('right_transport'), np.zeros(2))


@pytest.mark.parametrize('side', [0, 1])
def test_explicit_boundary_source_takes_priority_over_outflow(side):
    runtime, _, cfg, old = outflow_runtime(side)
    momentum = cfg.area * 1000.0 * 2.0**2
    runtime.add_source(2 * side, 1.0, 0.0, 1.0, True, 0.25 * momentum, False)
    evaluate(runtime, old, old, time=1 / 86400)
    transport = runtime.diagnostic('left_transport' if side == 0 else 'right_transport')
    assert transport[0 if side == 0 else -1] == pytest.approx(0.625 * momentum)


@pytest.mark.parametrize('side', [0, 1])
def test_outflow_does_not_extrapolate_incoming_momentum(side):
    runtime, _, cfg, old = outflow_runtime(1 - side)
    runtime.set_outflow_boundary(2 * side)
    evaluate(runtime, old, old, time=1 / 86400)
    transport = runtime.diagnostic('left_transport' if side == 0 else 'right_transport')
    assert transport[0 if side == 0 else -1] == pytest.approx(
        0.5 * cfg.area * 1000.0 * 2.0**2
    )
    runtime.set_outflow_boundary(-1)
    with pytest.raises(ValueError, match='endpoint'):
        runtime.set_outflow_boundary(1)


def test_controlled_wellhead_is_configured_for_native_replay():
    root = Path(__file__).resolve().parents[1]
    path = root / 'models/dfm_well/1ph_1comp_thermal_dfm_well_vs_olga/model.py'
    spec = importlib.util.spec_from_file_location('pipe_outflow_model', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    model = module.Model()
    model.init()
    well = model.reservoir.wells[0]
    model.physics.set_well_controls(
        well.control, well_control_iface.BHP, is_inj=False, target=100.0
    )
    pipe = model.wells[well.name]
    pipe.source_sinks = {}
    pipe.configure_native()
    thermal = value_vector([0.0])
    model.physics.thermal_var_operator.evaluate(value_vector([100.0, 280.0]), thermal)
    state = np.tile([100.0, thermal[0]], (well.num_segments, 1))
    state[:, 0] += 10.0 * np.arange(well.num_segments)
    evaluate(pipe.native, state.ravel(), state.ravel())
    assert pipe.native.diagnostic('vL')[0] < 0
    faces = well.num_segments - 1
    properties = pipe.native.diagnostic('face_properties').reshape(4, faces)
    velocity = pipe.native.diagnostic('vL')[0]
    momentum = (
        pipe.geometry.pipe_internal_A
        * properties[1, 0]
        * properties[3, 0]
        * velocity**2
    )
    pipe.native.accept()
    evaluate(pipe.native, state.ravel(), state.ravel(), time=1 / 86400)
    assert pipe.native.diagnostic('left_transport')[0] == pytest.approx(momentum)


def evaluate(pipe, old, state, dt=1 / 86400, time=0, derivatives=False, operators=None):
    pipe.evaluate(
        value_vector(old),
        value_vector(state),
        dt,
        time,
        0,
        True,
        derivatives,
        value_vector([] if operators is None else operators),
    )
    return pipe.phase_velocities().copy()


def test_native_history_rollback_and_acceptance() -> None:
    pipe, _ = make_runtime()
    reference, _ = make_runtime()
    initial, first, second = [10, 10, 10], [10, 9, 8], [10, 9.5, 9]
    for runtime in (pipe, reference):
        evaluate(runtime, initial, first)
        runtime.accept()
    evaluate(pipe, first, [10, 8, 7], dt=4 / 86400, time=1 / 86400)
    retried = evaluate(pipe, first, second, time=1 / 86400)
    direct = evaluate(reference, first, second, time=1 / 86400)
    np.testing.assert_array_equal(retried, direct)
    assert pipe.accepted_steps == 1
    pipe.accept()
    assert pipe.accepted_steps == 2
    with pytest.raises(RuntimeError, match='accept'):
        pipe.accept()
    pipe.reset()
    assert pipe.accepted_steps == 0
    with pytest.raises(RuntimeError, match='accept'):
        pipe.accept()


def test_failed_backend_cannot_replace_accepted_state() -> None:
    pipe, provider = make_runtime()
    evaluate(pipe, [10, 10, 10], [10, 9, 8])
    pipe.accept()
    provider.fail = True
    with pytest.raises(RuntimeError, match='property evaluation'):
        evaluate(pipe, [10, 9, 8], [10, 8, 7], time=1 / 86400)
    assert pipe.accepted_steps == 1
    with pytest.raises(RuntimeError, match='accept'):
        pipe.accept()
    provider.fail = False
    assert np.isfinite(evaluate(pipe, [10, 9, 8], [10, 9, 8], time=1 / 86400)).all()


def test_local_derivatives_with_noncontiguous_global_blocks() -> None:
    provider = ConstantProperties([0, 0, 0, 0, 1, 1000, 1, 1])
    cfg = configuration()
    cfg.block_ids = index_vector([4, 1, 3])
    analytic = pipe_runtime(cfg, provider)
    cfg.numerical_derivatives = True
    numerical = pipe_runtime(cfg, provider)
    operators = np.zeros((5, 5, 1))
    operators[:, 0, 0] = 1
    old, state = [10, 10, 10], [10, 9, 8]
    a = evaluate(analytic, old, state, derivatives=True, operators=operators.ravel())
    b = evaluate(numerical, old, state, derivatives=True)
    np.testing.assert_array_equal(a, b)
    np.testing.assert_allclose(
        analytic.phase_velocity_derivatives(),
        numerical.phase_velocity_derivatives(),
        rtol=1e-8,
        atol=1e-8,
    )
    expected = np.array([864000, -864000, 432000, -432000])
    np.testing.assert_allclose(analytic.phase_velocity_derivatives()[4:], expected)


def test_two_liquids_share_velocity_and_immobile_phase_stays_zero() -> None:
    cfg = configuration()
    cfg.n_phases, cfg.n_ops = 4, 9
    cfg.phase_indices = index_vector([2, 0, 1])
    cfg.saturation_operator = 5
    cfg.property_stride = 12
    cfg.property_indices = index_vector(range(12))
    provider = ConstantProperties([0.2, 50, 0.02, 1, 0.3, 900, 0.5, 1, 0.5, 1000, 1, 1])
    runtime = pipe_runtime(cfg, provider)
    output = evaluate(runtime, [10, 10, 10], [10, 9, 8]).reshape(4, 2)
    np.testing.assert_array_equal(output[0], output[1])
    np.testing.assert_array_equal(output[3], 0)
    properties = runtime.diagnostic('properties').reshape(8, 3)
    np.testing.assert_allclose(properties[1], 0.8)
    np.testing.assert_allclose(properties[3], (0.3 * 900 + 0.5 * 1000) / 0.8)


def test_native_attempt_updates_rate_and_assembles_mass_energy_source() -> None:
    root = Path(__file__).resolve().parents[1]
    path = root / 'models/dfm_well/2ph_1comp_coupled_dfm_well_reservoir/model.py'
    spec = importlib.util.spec_from_file_location('pipe_source_rate_model', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    model = module.Model()
    model.init()
    pipe = model.wells['I1']
    source = pipe.source_sinks['RampUpRate1']
    time = source.ramp_up_period / 2
    model.assemble_dfm_linear_system(model.ts_control.dt_first, time, 0)
    assert source.current_rate == pytest.approx(source.target_rate / 2)
    engine = model.physics.engine
    before = np.asarray(engine.RHS).copy()
    model.apply_rhs_flux(model.ts_control.dt_first, time)
    flux = (np.asarray(engine.RHS) - before) / model.ts_control.dt_first
    start = pipe.native.block_ids[source.segment_idx] * model.physics.n_vars
    np.testing.assert_allclose(
        flux[start : start + model.physics.nc],
        -source.current_rate * source.inj_fluid_props['composition'],
    )
    assert flux[start + model.physics.n_vars - 1] != 0


@pytest.mark.parametrize('property_method', ['direct', 'OBL'])
def test_reversed_layout_preserves_engine_residual_and_jacobian(
    property_method,
) -> None:
    from darts.pipes.define_pipe_geometry import PipeGeometry

    root = Path(__file__).resolve().parents[1]
    path = root / 'models/dfm_well/1ph_1comp_thermal_dfm_well_vs_olga/model.py'
    spec = importlib.util.spec_from_file_location('pipe_reversed_layout_model', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    model = module.Model()
    model.init()
    pipe = model.wells[model.reservoir.wells[0].name]
    pipe.prop_eval_method = property_method
    pipe.configure_native()
    with pytest.raises(RuntimeError, match='publication requires'):
        pipe.native.publish(model.physics.engine, model.reservoir.wells[0])
    dt = model.ts_control.dt_first
    model.assemble_dfm_linear_system(dt, 0, 0)
    engine, well = model.physics.engine, model.reservoir.wells[0]
    rhs, jac = np.asarray(engine.RHS).copy(), np.asarray(engine.jac_vals).copy()
    published = np.asarray(well.phases_vels).copy()
    start = well.well_head_idx * model.physics.n_vars
    stop = start + well.num_segments * model.physics.n_vars
    pipe.reset_pipe_state()
    reconstructed = pipe.eval_phase_vels(
        np.asarray(engine.Xn)[start:stop], np.asarray(engine.X)[start:stop], dt, 0, 0, 1
    )
    np.testing.assert_array_equal(reconstructed, published)
    pipe.accept_pipe_state()
    assert not pipe.is_first_first_iter
    geometry = pipe.geometry
    pipe.geometry = PipeGeometry(
        pipe.name,
        geometry.segment_lengths[::-1].copy(),
        geometry.pipe_ID,
        inclination_angle=180.0,
        wall_roughness=geometry.wall_roughness,
    )
    pipe.drift_flux_model = 'tang_2019'
    pipe.configure_native(
        block_ids=list(
            reversed(range(well.well_head_idx, well.well_head_idx + well.num_segments))
        )
    )
    model.assemble_dfm_linear_system(dt, 0, 0)
    np.testing.assert_allclose(np.asarray(engine.RHS), rhs, rtol=1e-10, atol=1e-8)
    np.testing.assert_allclose(np.asarray(engine.jac_vals), jac, rtol=1e-10, atol=1e-8)
    assert len(well.dfm_connection_indices) == well.num_segments - 1
