"""
Prescribed injection schedules, energy accounting and explicit block scatter.
"""

import numpy as np
import pytest
from test_pipe_network_mixtures import mixture_network
from test_pipe_runtime import ConstantProperties, configuration

from darts.engines import pipe_runtime, value_vector
from darts.models.dfm_pipe_model import DFMPipeModel
from darts.pipes.ramp_up_rate import RampUpRate


@pytest.mark.parametrize('thermal', [False, True])
@pytest.mark.parametrize(
    'time,factor', [(0.0, 0.0), (1.0, 0.5), (2.0, 1.0), (3.0, 1.0)]
)
def test_prescribed_injection_ramp_and_energy(thermal, time, factor):
    cfg = configuration()
    cfg.thermal = thermal
    cfg.n_vars = 2 if thermal else 1
    cfg.perturbations = value_vector([1e-4] * cfg.n_vars)
    backend = ConstantProperties([0, 0, 0, 0, 1, 1000, 1, 1])
    runtime = pipe_runtime(cfg, backend)
    runtime.add_prescribed_injection(2, 20.0, 2.0, value_vector([1.0]), 44.0, 123.0)
    actual = np.asarray(
        runtime.prescribed_injection_residual(time, value_vector([10.0, 20.0, 30.0]))
    ).reshape(3, -1)
    expected = np.zeros_like(actual)
    expected[2, 0] = -20.0 * factor
    if thermal:
        expected[2, 1] = -20.0 * factor * (123.0 + 30.0 * 44.0)
    np.testing.assert_allclose(actual, expected, rtol=1e-14)
    runtime.clear_sources()
    np.testing.assert_array_equal(
        runtime.prescribed_injection_residual(time, value_vector([10.0, 20.0, 30.0])),
        0.0,
    )


def test_multicomponent_injection_scatter_adds_once_without_jacobian_changes():
    model = mixture_network()
    dt, time = 0.001 / 86400, 1.0
    model.assemble_dfm_linear_system(dt, 0.0, 0)
    engine = model.physics.engine
    pipe = model.wells['B'].native
    pipe.add_prescribed_injection(1, 10.0, 0.0, value_vector([0.25, 0.75]), 32.0, 150.0)
    pipe.add_prescribed_injection(1, 2.0, 0.0, value_vector([0.5, 0.5]), 36.0, 200.0)
    rhs, jac = np.asarray(engine.RHS).copy(), np.asarray(engine.jac_vals).copy()
    block = pipe.block_ids[1]
    potential = model.reservoir.mesh.cell_spe[block]
    expected = np.zeros_like(rhs).reshape(-1, 3)
    expected[block] = -dt * np.array(
        [3.5, 8.5, 10 * (150.0 + potential * 32.0) + 2 * (200.0 + potential * 36.0)]
    )
    pipe.apply_prescribed_injections(engine, dt, time)
    np.testing.assert_allclose(
        np.asarray(engine.RHS) - rhs, expected.ravel(), atol=1e-12
    )
    np.testing.assert_array_equal(engine.jac_vals, jac)


@pytest.mark.parametrize('composition', [[0.5], [-1.0], [float('nan')]])
def test_invalid_injection_composition_is_rejected(composition):
    backend = ConstantProperties([0, 0, 0, 0, 1, 1000, 1, 1])
    runtime = pipe_runtime(configuration(), backend)
    with pytest.raises(ValueError, match='composition'):
        runtime.add_prescribed_injection(
            0, 1.0, 0.0, value_vector(composition), 44.0, 0.0
        )


def test_model_hook_uses_configured_source_and_explicit_well_block():
    model = mixture_network()
    pipe = model.wells['B']
    pipe.source_sinks['inlet'] = RampUpRate(
        'B',
        pipe.geometry,
        model.physics,
        1e-8,
        2,
        'inflow',
        10.0,
        2.0,
        {'composition': [0.25, 0.75], 'molar_enthalpy': 150.0},
    )
    pipe.native_source_residuals = True
    dt = 0.001 / 86400
    model.assemble_dfm_linear_system(dt, 0.0, 0)
    pipe.configure_sources()
    engine = model.physics.engine
    rhs = np.asarray(engine.RHS).copy()
    DFMPipeModel.apply_rhs_flux(model, dt, 1.0)
    block = pipe.native.block_ids[2]
    mass = np.dot([0.25, 0.75], model.physics.property_containers[0].Mw)
    expected = np.zeros_like(rhs).reshape(-1, 3)
    expected[block] = (
        -dt
        * 5.0
        * np.array([0.25, 0.75, 150.0 + model.reservoir.mesh.cell_spe[block] * mass])
    )
    np.testing.assert_allclose(
        np.asarray(engine.RHS) - rhs, expected.ravel(), atol=1e-12
    )
