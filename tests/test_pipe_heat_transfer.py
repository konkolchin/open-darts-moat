"""
Formation heat laws and their native residual/Jacobian assembly.
"""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from darts.engines import (
    pipe_formation_heat,
    pipe_semi_analytical_lateral_heat_exchange_time_function,
)


@pytest.mark.parametrize(
    ('name', 'time_days'),
    [('RAMEY', 1000.0), ('CHIU_THAKUR', 0.1), ('ZHANG', 0.1), ('ZHANG', 100.0)],
)
def test_formation_heat_against_reference(name: str, time_days: float) -> None:
    temperature = np.array([300.0, 350.0])
    earth = np.array([320.0, 330.0])
    conductivity = np.array([2.0, 3.0])
    diffusivity = np.array([1e-6, 1.5e-6])
    length = np.array([10.0, 20.0])
    time_function = getattr(
        pipe_semi_analytical_lateral_heat_exchange_time_function, name
    )
    heat = pipe_formation_heat(
        (earth, conductivity, diffusivity, length), 0.05, 0.1, 15.0, time_function, []
    )
    td = diffusivity * (time_days * 86400) / 0.1**2
    if name == 'RAMEY':
        resistance = (
            -np.log(0.1 / (2 * np.sqrt(diffusivity * time_days * 86400))) - 0.29
        )
    elif name == 'CHIU_THAKUR':
        resistance = 0.982 * np.log(1 + 1.81 * np.sqrt(td))
    else:
        beta = np.where(
            td < 2.8,
            (np.pi * td) ** -0.5 + 0.5 - 0.25 * np.sqrt(td / np.pi) + 0.125 * td,
            2
            * (
                1 / (np.log(4 * td) - 2 * 0.57722)
                - 0.57722 / (np.log(4 * td) - 2 * 0.57722) ** 2
            ),
        )
        resistance = 1 / beta
    conductance = (
        2 * np.pi * conductivity * length / (resistance + conductivity / (0.05 * 15))
    )
    watts, daily, c = heat.evaluate(temperature, time_days)
    np.testing.assert_allclose(watts, conductance * (earth - temperature), rtol=1e-13)
    np.testing.assert_allclose(daily, watts * 86.4, rtol=1e-13)
    np.testing.assert_allclose(c, conductance * 86.4, rtol=1e-13)
    plus = heat.evaluate(temperature + 1e-4, time_days)[1]
    minus = heat.evaluate(temperature - 1e-4, time_days)[1]
    np.testing.assert_allclose((plus - minus) / 2e-4, -c, rtol=1e-8)


def test_exclusions_and_initial_finite_wall_resistance() -> None:
    fields = (np.full(2, 320.0), np.full(2, 2.0), np.full(2, 1e-6), np.full(2, 10.0))
    heat = pipe_formation_heat(
        fields,
        0.05,
        0.1,
        15.0,
        pipe_semi_analytical_lateral_heat_exchange_time_function.CHIU_THAKUR,
        [1],
    )
    watts, _, _ = heat.evaluate(np.full(2, 300.0), 0)
    np.testing.assert_allclose(watts, [2 * np.pi * 0.05 * 15 * 10 * 20, 0])
    invalid = pipe_formation_heat(
        fields,
        0.05,
        0.1,
        15.0,
        pipe_semi_analytical_lateral_heat_exchange_time_function.RAMEY,
        [],
    )
    with pytest.raises(ValueError, match='domain'):
        invalid.evaluate(np.full(2, 300.0), 0)


def test_native_formation_residual_and_ph_jacobian() -> None:
    from darts.pipes.add_lateral_heat_exchange import (
        SemiAnalyticalWellLateralHeatTransfer,
        SemiAnalyticalWellLateralHeatTransferAssembler,
    )

    root = Path(__file__).resolve().parents[1]
    path = root / 'models/dfm_well/1ph_1comp_thermal_dfm_well_vs_olga/model.py'
    spec = importlib.util.spec_from_file_location('formation_heat_ph_model', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    model = module.Model()
    model.init()
    assert model.physics.state_spec == model.physics.StateSpecification.PH
    dt = model.ts_control.dt_first
    model.assemble_dfm_linear_system(dt, 0, 0)
    engine, physics = model.physics.engine, model.physics
    well = model.reservoir.wells[0]
    pipe = model.wells[well.name]
    n, nv, no = well.num_segments, physics.n_vars, physics.n_ops
    earth = np.full(n, 350.0)
    heat = SemiAnalyticalWellLateralHeatTransfer(
        well.name,
        pipe.geometry,
        {'T': earth, 'K': 2.0, 'rho': 2000.0, 'c': 1000.0},
        0.2,
        Ui=15.0,
    )
    assembler = SemiAnalyticalWellLateralHeatTransferAssembler(model, well, heat)
    before_rhs, before_jac = (
        np.asarray(engine.RHS).copy(),
        np.asarray(engine.jac_vals).copy(),
    )
    assembler.apply(dt, 1.0)
    op = physics.well_operators.TEMP_OP
    values = np.asarray(engine.op_vals_arr).reshape(-1, no)
    derivatives = np.asarray(engine.op_ders_arr).reshape(-1, no, nv)
    expected_rhs = np.zeros_like(before_rhs)
    expected_jac = np.zeros_like(before_jac)
    alpha = 2 / (2000 * 1000)
    resistance = 0.982 * np.log(1 + 1.81 * np.sqrt(alpha * (1 + dt) * 86400) / 0.1)
    c = (
        2
        * np.pi
        * 2
        * pipe.geometry.segment_lengths
        / (resistance + 2 / (0.05 * 15))
        * 86.4
    )
    for i in range(1, n):
        block = well.well_head_idx + i
        expected_rhs[block * nv + nv - 1] = -c[i] * dt * (earth[i] - values[block, op])
        row = (np.asarray(engine.jac_diags)[block] * nv + nv - 1) * nv
        expected_jac[row : row + nv] = c[i] * dt * derivatives[block, op]
    np.testing.assert_allclose(
        np.asarray(engine.RHS) - before_rhs, expected_rhs, rtol=1e-10, atol=1e-8
    )
    np.testing.assert_allclose(
        np.asarray(engine.jac_vals) - before_jac, expected_jac, rtol=1e-9, atol=1e-8
    )


def test_formation_reconfiguration_updates_diffusivity() -> None:
    from darts.pipes.add_lateral_heat_exchange import (
        SemiAnalyticalWellLateralHeatTransfer,
    )
    from darts.pipes.define_pipe_geometry import PipeGeometry

    geometry = PipeGeometry('P', [10, 10], 0.1)
    heat = SemiAnalyticalWellLateralHeatTransfer(
        'P',
        geometry,
        {'T': [320, 320], 'K': 2.0, 'rho': 2000.0, 'c': 1000.0},
        0.2,
        Ui=15.0,
    )
    heat.rho_earth[:] = 1000
    heat.configure_native_heat()
    np.testing.assert_allclose(heat.alpha, 2e-6)
    resistance = 0.982 * np.log(1 + 1.81 * np.sqrt(2e-6 * 86400) / 0.1)
    expected = 2 * np.pi * 2 * 10 * 20 / (resistance + 2 / (0.05 * 15)) * 86.4
    np.testing.assert_allclose(heat.evaluate(np.full(2, 300.0), 1), expected)
