"""
Corrected-flow/speed maps and Peng-Robinson compressor coupling checks.
"""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from darts.engines import operator_set_evaluator_iface, value_vector
from darts.pipes.compressor_properties import CompressorInletProperties
from darts.pipes.equipment import GasCompressor


def compressor() -> GasCompressor:
    return GasCompressor(
        [0, 1], [1000, 20000], [[1.5, 1.5], [1, 1]], [[1.1, 1.1], [1, 1]], [0.1, 0.1]
    )


def test_compressor_implicit_pressure_ratio_characteristic() -> None:
    result = compressor().solve(100, 10, 5e5, 288, 10, 0.01, 0.1, 10000)
    scale = 5e5 / 101300
    expected = (100 + 0.1 * 5e5 * 0.5) / (scale / 0.01 + 0.1 * 5e5 * 0.5)
    np.testing.assert_allclose(result.mass_rate, expected * scale, rtol=1e-14)
    np.testing.assert_allclose(result.mass_flux, 100 + 0.1 * result.pressure_rise)
    np.testing.assert_allclose(result.mass_rate, 10 * result.volume_rate)
    np.testing.assert_allclose(result.discharge_pressure, 5e5 + result.pressure_rise)
    np.testing.assert_allclose(
        result.fluid_power, result.mass_rate * result.specific_work
    )
    np.testing.assert_allclose(result.surge_volume_rate, 0.1 * scale / 10)
    secured = compressor().solve(100, 10, 5e5, 288, 10, 0.01, 0.1, 10000, 1.2)
    np.testing.assert_allclose(
        secured.surge_volume_rate, 1.2 * result.surge_volume_rate
    )
    assert secured.mass_rate == result.mass_rate
    for base in [-1e8, 1e8]:
        with pytest.raises(ValueError, match='operating point'):
            compressor().solve(base, 10, 5e5, 288, 10, 0.01, 0.1, 10000)


def test_map_mass_rate_uses_inlet_density_with_face_momentum() -> None:
    result = compressor().solve(100, 20, 5e5, 288, 10, 0.01, 0.1, 10000)
    scale = 5e5 / 101300
    corrected_flow = (100 + 0.1 * 5e5 * 0.5) / (2 * scale / 0.01 + 0.1 * 5e5 * 0.5)
    np.testing.assert_allclose(result.mass_rate, corrected_flow * scale)
    np.testing.assert_allclose(result.mass_flux, 100 + 0.1 * result.pressure_rise)
    np.testing.assert_allclose(result.mass_rate, 10 * 0.01 * result.mass_flux / 20)
    np.testing.assert_allclose(result.volume_rate, 0.01 * result.mass_flux / 20)


def test_bilinear_map_uses_corrected_inlet_conditions() -> None:
    machine = GasCompressor(
        [0, 1, 3],
        [1000, 2000],
        [[2, 3], [1.8, 2.6], [1, 1.2]],
        [[1.1, 1.3], [1.05, 1.2], [1, 1]],
        [0.1, 0.2],
    )
    np.testing.assert_allclose(
        machine.characteristic(0.5, 101300, 288, 1500), [2.35, 1.1625]
    )
    # Fourfold temperature and double pressure preserve corrected flow; double speed preserves corrected speed.
    np.testing.assert_allclose(
        machine.characteristic(0.5, 202600, 1152, 3000), [2.35, 1.1625]
    )
    np.testing.assert_allclose(machine.characteristic(3, 101300, 288, 2000), [1.2, 1])
    for mass, speed in [(3.01, 1500), (-0.1, 1500), (0.5, 999), (0.5, 0)]:
        with pytest.raises(ValueError):
            machine.characteristic(mass, 101300, 288, speed)


@pytest.mark.parametrize('temperature', [288.0, 1152.0])
def test_upper_speed_cap_matches_repeated_highest_curve(temperature) -> None:
    flows, speeds = [0, 1, 3], [1000, 2000]
    pressure = [[2, 3], [1.8, 2.6], [1, 1.2]]
    thermal = [[1.1, 1.3], [1.05, 1.2], [1, 1]]
    machine = GasCompressor(flows, speeds, pressure, thermal, [0.1, 0.2])
    repeated = GasCompressor(
        flows,
        [*speeds, 10000],
        [row + [row[-1]] for row in pressure],
        [row + [row[-1]] for row in thermal],
        [0.1, 0.2, 0.2],
    )
    root_theta = np.sqrt(temperature / 288.0)
    for corrected_speed in [2000.0, 2001.0, 5000.0, 10000.0]:
        speed = corrected_speed * root_theta
        mass = 0.5 * 2 / root_theta
        np.testing.assert_allclose(
            machine.characteristic(mass, 202600.0, temperature, speed),
            machine.characteristic(mass, 202600.0, temperature, 2000.0 * root_theta),
            rtol=1e-14,
        )
        args = (100.0, 20.0, 202600.0, temperature, 10.0, 0.01, 0.001, speed, 1.2)
        actual, expected = machine.solve(*args), repeated.solve(*args)
        for field in [
            'mass_flux',
            'mass_rate',
            'volume_rate',
            'pressure_rise',
            'discharge_pressure',
            'pressure_ratio',
            'temperature_ratio',
            'specific_work',
            'fluid_power',
            'surge_volume_rate',
        ]:
            np.testing.assert_allclose(
                getattr(actual, field), getattr(expected, field), rtol=1e-14
            )
    np.testing.assert_allclose(
        machine.characteristic(0.5, 101300.0, 288.0, 1e6),
        machine.characteristic(0.5, 101300.0, 288.0, 2000.0),
    )
    with pytest.raises(ValueError):
        machine.solve(
            100.0, 20.0, 202600.0, temperature, 10.0, 0.01, 0.001, 999.0 * root_theta
        )
    with pytest.raises(ValueError):
        machine.characteristic(
            6.01 / root_theta, 202600.0, temperature, 5000.0 * root_theta
        )


@pytest.mark.parametrize('ratios', [[[0.9, 1], [1, 1]], [[1, 1], [1.5, 1.5]]])
def test_invalid_pressure_ratio_map_is_rejected(ratios) -> None:
    with pytest.raises(ValueError, match='ratio'):
        GasCompressor([0, 1], [1000, 2000], ratios, [[1, 1], [1, 1]], [0.1, 0.1])


def gas_model(pressure=5.0, temperature=300.0):
    from dartsflash.mixtures import DARTSFlash

    root = Path(__file__).resolve().parents[1]
    path = root / 'models/dfm_well/1ph_1comp_thermal_dfm_well_vs_olga/model.py'
    spec = importlib.util.spec_from_file_location('compressor_gas_ph_model', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    model = module.Model()
    model.physics.get_flash_ev().init_pxflash(
        flash_type=DARTSFlash.FlashType.PHFlash, pxflash_ftol=1e-12, pxflash_ttol=1e-11
    )
    backend = CompressorInletProperties(model.physics.property_containers[0])
    original_wells = model.set_wells

    def wells():
        original_wells()
        well = model.reservoir.wells[0]
        well.segment_volumes[0] = well.segment_volumes[-1] = 1e4
        model.wells['I1'].add_compressor(2, compressor(), 10000, backend)

    def initial_conditions():
        physics = model.physics
        physics.set_initial_conditions_from_array(
            mesh=model.reservoir.mesh,
            input_distribution={'pressure': pressure, 'temperature': temperature},
        )
        thermal = value_vector([0.0])
        physics.thermal_var_operator.evaluate(
            value_vector([pressure, temperature]), thermal
        )
        for well in model.reservoir.wells:
            well.init_state = value_vector(
                np.tile([pressure, thermal[0]], well.num_segments)
            )

    model.set_wells, model.set_initial_conditions = wells, initial_conditions
    model.set_well_controls = lambda: None
    model.apply_rhs_flux = lambda dt, t: None
    model.init()
    pipe = model.wells['I1']
    pipe.prop_eval_method = 'OBL'
    pipe.eps_p, pipe.eps_temp = 1e-5, 1e-4
    return model, pipe, backend


def test_polytropic_work_and_global_mass_energy_balance() -> None:
    model, pipe, backend = gas_model()
    engine, physics = model.physics.engine, model.physics
    dt = 0.001 / 86400
    model.assemble_dfm_linear_system(dt, 0, 0)
    power = pipe.native.diagnostic('equipment_power')[2]
    dp = pipe.native.diagnostic('equipment_pressure')[2]
    velocity = pipe.native.effective_velocities()[2] / 86400
    backend.property_container.evaluate(
        np.asarray(engine.X).reshape(-1, 2)[model.reservoir.wells[0].well_head_idx + 2]
    )
    density = backend.property_container.dens[0]
    mass_rate = velocity * pipe.geometry.pipe_internal_A * density
    ratio, tau = compressor().characteristic(mass_rate, 5e5, 300, 10000)
    np.testing.assert_allclose(dp, 5e5 * (ratio - 1), rtol=1e-10)
    np.testing.assert_allclose(
        pipe.native.diagnostic("compressor_pressure_ratios")[2], ratio
    )
    np.testing.assert_allclose(
        pipe.native.diagnostic("compressor_temperature_ratios")[2], tau
    )
    exponent = np.log(tau) / np.log(ratio)
    expected = mass_rate * 5e5 / density / exponent * (ratio**exponent - 1)
    np.testing.assert_allclose(power, expected, rtol=2e-6)
    assert power > 0
    np.testing.assert_allclose(
        np.asarray(engine.RHS).reshape(-1, physics.n_vars).sum(axis=0),
        [0, -dt * 86.4 * power],
        atol=1e-7,
        rtol=1e-10,
    )


@pytest.mark.parametrize('differentiation', ['OBL', 'numerical'])
@pytest.mark.parametrize('speed_factor', [0.75, 1.0, 1.1])
def test_compressor_work_endpoint_jacobians_match_central_differences(
    differentiation,
    speed_factor,
) -> None:
    model, pipe, backend = gas_model()
    machine = GasCompressor(
        [0, 1], [1000, 20000], [[1.2, 1.5], [1, 1]], [[1.05, 1.1], [1, 1]], [0.05, 0.1]
    )
    pipe.compressors[0] = (
        2,
        machine,
        speed_factor * 20000 * np.sqrt(300.0 / 288.0),
        backend,
        1.0,
    )
    pipe.diff_method = differentiation
    engine, well = model.physics.engine, model.reservoir.wells[0]
    dt = 0.001 / 86400
    model.assemble_dfm_linear_system(dt, 0, 0)
    nf = pipe.geometry.num_interfaces
    rho = pipe.native.diagnostic('face_properties').reshape(4, nf)[2, 0]
    distance = (pipe.geometry.z_p - pipe.geometry.z_m)[0]
    ordinary_derivative = pipe.native.phase_velocity_derivatives().reshape(2, nf, 4)[
        0, 0, 0
    ]
    np.testing.assert_allclose(
        ordinary_derivative, dt * 86400 * 1e5 / (distance * rho) * 86400, rtol=1e-4
    )
    derivatives = (
        pipe.native.diagnostic('equipment_power_derivatives').reshape(-1, 4)[2].copy()
    )
    rhs, jac = np.asarray(engine.RHS).copy(), np.asarray(engine.jac_vals).copy()
    engine.finish_assembly(dt)
    expected_rhs, expected_jac = np.zeros_like(rhs), np.zeros_like(jac)
    power = pipe.native.diagnostic('equipment_power')[2]
    left, right = well.well_head_idx + 2, well.well_head_idx + 3
    expected_rhs[right * 2 + 1] = -dt * 86.4 * power
    rows, cols = np.asarray(engine.jac_rows), np.asarray(engine.jac_cols)
    for side, block in enumerate([left, right]):
        slot = next(
            slot for slot in range(rows[right], rows[right + 1]) if cols[slot] == block
        )
        start = (slot * 2 + 1) * 2
        expected_jac[start : start + 2] = (
            -dt * 86.4 * derivatives[side * 2 : side * 2 + 2]
        )
        for v, step in enumerate([1e-4, 1e-3]):
            index = block * 2 + v
            original = np.asarray(engine.X)[index]
            samples = []
            for sign in [1, -1]:
                np.asarray(engine.X)[index] = original + sign * step
                model.assemble_dfm_linear_system(dt, 0, 1)
                samples.append(pipe.native.diagnostic('equipment_power')[2])
            np.asarray(engine.X)[index] = original
            np.testing.assert_allclose(
                derivatives[side * 2 + v],
                (samples[0] - samples[1]) / (2 * step),
                rtol=5e-4,
                atol=1e-4,
            )
    model.assemble_dfm_linear_system(dt, 0, 1)
    engine.finish_assembly(dt)
    np.testing.assert_allclose(
        rhs - np.asarray(engine.RHS), expected_rhs, atol=1e-7, rtol=1e-9
    )
    np.testing.assert_allclose(
        jac - np.asarray(engine.jac_vals), expected_jac, atol=1e-7, rtol=1e-9
    )


def test_liquid_inlet_is_rejected() -> None:
    model, pipe, _ = gas_model(100.0, 280.0)
    with pytest.raises(ValueError, match='single-phase gas'):
        model.assemble_dfm_linear_system(0.001 / 86400, 0, 0)
    with pytest.raises(RuntimeError, match='accept'):
        pipe.accept_pipe_state()


class FailedInletProperties(operator_set_evaluator_iface):
    def evaluate(self, state, values):
        return -1


class InvalidInletProperties(operator_set_evaluator_iface):
    def evaluate(self, state, values):
        np.asarray(values)[:] = [300.0, 0.5]
        return 0


def test_failed_inlet_backend_cannot_produce_an_accepted_candidate() -> None:
    model, pipe, _ = gas_model()
    pipe.compressors[0] = (2, compressor(), 10000, FailedInletProperties(), 1.0)
    with pytest.raises(RuntimeError, match='inlet property evaluation failed'):
        model.assemble_dfm_linear_system(0.001 / 86400, 0, 0)
    with pytest.raises(RuntimeError, match='accept'):
        pipe.accept_pipe_state()


def test_invalid_inlet_gas_fraction_is_rejected() -> None:
    model, pipe, _ = gas_model()
    pipe.compressors[0] = (2, compressor(), 10000, InvalidInletProperties(), 1.0)
    with pytest.raises(ValueError, match='single-phase gas'):
        model.assemble_dfm_linear_system(0.001 / 86400, 0, 0)
    with pytest.raises(RuntimeError, match='accept'):
        pipe.accept_pipe_state()


def test_compressed_gas_transient_converges(tmp_path) -> None:
    model, pipe, _ = gas_model()
    discharge_h = (model.reservoir.wells[0].well_head_idx + 3) * 2 + 1
    initial_h = np.asarray(model.physics.engine.X)[discharge_h]
    model.ts_control.dt_first = 0.0001 / 86400
    model.ts_control.dt_max = 0.001 / 86400
    model.set_output(output_folder=str(tmp_path))
    model.run(0.005 / 86400)
    np.testing.assert_allclose(
        model.physics.engine.t, 0.005 / 86400, rtol=0, atol=1e-15
    )
    assert pipe.native.accepted_steps > 1
    assert pipe.native.diagnostic('equipment_power')[2] > 0
    assert np.asarray(model.physics.engine.X)[discharge_h] > initial_h


def test_unit_pressure_and_temperature_ratios_have_zero_work() -> None:
    model, pipe, backend = gas_model()
    pipe.compressors[0] = (
        2,
        GasCompressor(
            [0, 1], [1000, 20000], [[1, 1], [1, 1]], [[1, 1], [1, 1]], [0.1, 0.1]
        ),
        10000,
        backend,
        1.0,
    )
    model.assemble_dfm_linear_system(0.001 / 86400, 0, 0)
    assert pipe.native.diagnostic('equipment_power')[2] == 0
