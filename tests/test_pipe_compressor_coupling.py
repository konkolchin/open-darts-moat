"""
Synthetic fixed-speed maps and Peng-Robinson compressor coupling checks.
"""

import importlib.util
from pathlib import Path

import numpy as np
import pytest
from scipy.optimize import brentq

from darts.engines import operator_set_evaluator_iface, value_vector
from darts.physics.properties.eos_properties import R
from darts.pipes.compressor_thermodynamics import CompressorThermodynamics
from darts.pipes.equipment import EquipmentCurve, FixedSpeedGasCompressor


def compressor() -> FixedSpeedGasCompressor:
    return FixedSpeedGasCompressor(
        EquipmentCurve([0, 1], [1.5, 1.0]), EquipmentCurve([0, 1], [0.7, 0.8])
    )


def test_compressor_implicit_pressure_ratio_characteristic() -> None:
    result = compressor().solve(100, 10, 5e5, 0.01, 0.1)
    expected = (100 + 0.1 * 5e5 * 0.5) / (10 / 0.01 + 0.1 * 5e5 * 0.5)
    np.testing.assert_allclose(result.volume_rate, expected, rtol=1e-14)
    np.testing.assert_allclose(result.mass_flux, 100 + 0.1 * result.pressure_rise)
    np.testing.assert_allclose(result.discharge_pressure, 5e5 + result.pressure_rise)
    np.testing.assert_allclose(result.efficiency, 0.7 + 0.1 * expected)
    for base in [-1e8, 1e8]:
        with pytest.raises(ValueError, match='operating point'):
            compressor().solve(base, 10, 5e5, 0.01, 0.1)


@pytest.mark.parametrize('ratios', [[0.9, 1], [1, 1.5]])
def test_invalid_pressure_ratio_curve_is_rejected(ratios) -> None:
    with pytest.raises(ValueError, match='pressure ratio'):
        FixedSpeedGasCompressor(
            EquipmentCurve([0, 1], ratios), EquipmentCurve([0, 1], [0.7, 0.8])
        )


def gas_model(pressure=5.0, temperature=300.0):
    from dartsflash.components import CompData
    from dartsflash.libflash import EoS
    from dartsflash.mixtures import DARTSFlash, Mixture

    root = Path(__file__).resolve().parents[1]
    path = root / 'models/dfm_well/1ph_1comp_thermal_dfm_well_vs_olga/model.py'
    spec = importlib.util.spec_from_file_location('compressor_gas_ph_model', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    model = module.Model()
    model.physics.get_flash_ev().init_pxflash(
        flash_type=DARTSFlash.FlashType.PHFlash, pxflash_ftol=1e-12, pxflash_ttol=1e-11
    )
    ps = Mixture(CompData(['CO2'], setprops=True))
    ps.set_vl_eos(vl_eos_name='PR', root_order=[EoS.MAX, EoS.MIN])
    ps.init_pxflash(
        flash_type=DARTSFlash.FlashType.PSFlash, pxflash_ftol=1e-12, pxflash_ttol=1e-11
    )
    backend = CompressorThermodynamics(
        model.physics.property_containers[0], ps.eos['PR'], ps
    )
    original_wells = model.set_wells

    def wells():
        original_wells()
        well = model.reservoir.wells[0]
        well.segment_volumes[0] = well.segment_volumes[-1] = 1e4
        model.wells['I1'].add_compressor(2, compressor(), backend)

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


def test_pr_isentropic_work_and_global_mass_energy_balance() -> None:
    model, pipe, backend = gas_model()
    engine, physics = model.physics.engine, model.physics
    dt = 0.001 / 86400
    model.assemble_dfm_linear_system(dt, 0, 0)
    power = pipe.native.diagnostic('equipment_power')[2]
    dp = pipe.native.diagnostic('equipment_pressure')[2]
    q = pipe.native.effective_velocities()[2] / 86400 * pipe.geometry.pipe_internal_A
    ratio, eta = compressor().characteristic(q)
    np.testing.assert_allclose(dp, 5e5 * (ratio - 1), rtol=1e-10)
    eos = backend.eos
    eos.set_root_flag(backend.gas_root)
    entropy = eos.S(5, 300, [1])
    discharge = 5 * ratio
    temperature_is = brentq(
        lambda t: eos.S(discharge, t, [1]) - entropy, 300, 500, xtol=1e-10
    )
    backend.property_container.evaluate(
        np.asarray(engine.X).reshape(-1, 2)[model.reservoir.wells[0].well_head_idx + 2]
    )
    inlet_density = backend.property_container.dens[0]
    expected = (
        inlet_density
        * q
        * (eos.H(discharge, temperature_is, [1]) - eos.H(5, 300, [1]))
        * R
        * 1000
        / 44.01
        / eta
    )
    np.testing.assert_allclose(power, expected, rtol=2e-6)
    assert power > 0
    np.testing.assert_allclose(
        np.asarray(engine.RHS).reshape(-1, physics.n_vars).sum(axis=0),
        [0, -dt * 86.4 * power],
        atol=1e-7,
        rtol=1e-10,
    )


@pytest.mark.parametrize('differentiation', ['OBL', 'numerical'])
def test_compressor_work_endpoint_jacobians_match_central_differences(
    differentiation,
) -> None:
    model, pipe, _ = gas_model()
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


class FailedThermodynamics(operator_set_evaluator_iface):
    def evaluate(self, state, values):
        return -1


class WetThermodynamics(operator_set_evaluator_iface):
    def evaluate(self, state, values):
        np.asarray(values)[:] = [0.0, 1.0, 0.5, 1.0]
        return 0


def test_failed_ps_backend_cannot_produce_an_accepted_candidate() -> None:
    model, pipe, _ = gas_model()
    pipe.compressors[0] = (2, compressor(), FailedThermodynamics())
    with pytest.raises(RuntimeError, match='thermodynamic property evaluation failed'):
        model.assemble_dfm_linear_system(0.001 / 86400, 0, 0)
    with pytest.raises(RuntimeError, match='accept'):
        pipe.accept_pipe_state()


def test_wet_isentropic_discharge_is_rejected() -> None:
    model, pipe, _ = gas_model()
    pipe.compressors[0] = (2, compressor(), WetThermodynamics())
    with pytest.raises(ValueError, match='isentropic discharge'):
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


def test_unit_pressure_ratio_has_exactly_zero_enthalpy_increment() -> None:
    model, pipe, backend = gas_model()
    state = np.asarray(model.physics.engine.X).reshape(-1, 2)[0]
    output = value_vector([0.0] * 4)
    backend.evaluate(value_vector([*state, state[0]]), output)
    assert output[0] == output[1]
    assert output[2] == 1
    pipe.compressors[0] = (
        2,
        FixedSpeedGasCompressor(
            EquipmentCurve([0, 1], [1, 1]), EquipmentCurve([0, 1], [0.8, 0.8])
        ),
        backend,
    )
    model.assemble_dfm_linear_system(0.001 / 86400, 0, 0)
    assert pipe.native.diagnostic('equipment_power')[2] == 0
