"""
Raw IPR phase properties and native thermodynamic aggregation.
"""

from types import SimpleNamespace

import numpy as np
import pytest
from test_pipe_network_mixtures import mixture_network

from darts.engines import operator_set_evaluator_iface, value_vector
from darts.physics.properties.eos_properties import R
from darts.pipes.linear_dfm_well_ipr import _IPRPhaseProperties


@pytest.mark.parametrize('multiphase', [False, True])
@pytest.mark.parametrize('composition', [0.4, 0.5, 0.6])
def test_raw_pt_fields_match_independent_eos_enthalpy(multiphase, composition):
    from dartsflash.libflash import EoS

    from darts.engines import pipe_ipr_thermodynamics

    model = mixture_network(multiphase)
    physics = model.physics
    pc = physics.property_containers[0]
    state = value_vector(
        [20.0 if multiphase else 5.0, composition, 300.0 if multiphase else 320.0]
    )
    pc.evaluate(state)
    expected_density = np.sum(pc.sat[pc.ph] * pc.dens_m[pc.ph])
    eos = physics.get_flash_ev().eos['PR']
    expected_enthalpy = 0.0
    for phase in pc.ph:
        eos.set_root_flag(EoS.MAX if phase == 0 else EoS.MIN)
        expected_enthalpy += (
            pc.nu[phase] * eos.H(state[0], state[-1], pc.x[phase, :]) * R
        )
    original_flash = pc.run_flash
    flash_calls = []

    def counted_flash(*args, **kwargs):
        flash_calls.append(1)
        return original_flash(*args, **kwargs)

    pc.run_flash = counted_flash
    backend = _IPRPhaseProperties(physics)
    raw = value_vector(np.full(4 * pc.np_fl, np.nan))
    backend.evaluate(state, raw)
    assert len(flash_calls) == 1
    fields = np.asarray(raw).reshape(-1, 4)
    np.testing.assert_allclose(
        np.sum(fields[:, 0] * fields[:, 1]), expected_density, rtol=1e-12
    )
    np.testing.assert_allclose(
        np.sum(fields[:, 2] * fields[:, 3]), expected_enthalpy, rtol=1e-12, atol=1e-10
    )
    assert np.isfinite(fields).all()
    native = pipe_ipr_thermodynamics(backend, pc.np_fl, True)
    result = value_vector([0.0, 0.0])
    native.evaluate(state, result)
    np.testing.assert_allclose(
        result, [expected_density, expected_enthalpy], rtol=1e-12, atol=1e-10
    )


def test_phase_enthalpy_failure_restores_evaluator_flag():
    class Failure:
        evaluate_PT_bool = True

        def evaluate(self, *args):
            raise RuntimeError('enthalpy failed')

    evaluator = Failure()
    pc = SimpleNamespace(
        evaluate=lambda state: None,
        ph=[0],
        sat=[1.0],
        dens_m=[2.0],
        nu=[1.0],
        phases_name=['G'],
        enthalpy_ev={'G': evaluator},
        pressure=5.0,
        temperature=300.0,
        x=np.array([[1.0]]),
    )
    physics = SimpleNamespace(
        property_containers=[pc],
        thermal=True,
        state_spec='PT',
        StateSpecification=SimpleNamespace(PH='PH'),
    )
    backend = _IPRPhaseProperties(physics)
    with pytest.raises(RuntimeError, match='enthalpy failed'):
        backend.evaluate(value_vector([5.0, 300.0]), value_vector([0.0] * 4))
    assert evaluator.evaluate_PT_bool is True


class RawProperties(operator_set_evaluator_iface):
    def __init__(self, fields):
        super().__init__()
        self.fields = fields

    def evaluate(self, state, values):
        np.asarray(values)[:] = self.fields
        return 0


def test_ph_adapter_does_not_evaluate_phase_enthalpy():
    pc = SimpleNamespace(
        evaluate=lambda state: None, ph=[0], sat=[1.0], dens_m=[2.0], nu=[1.0]
    )
    physics = SimpleNamespace(
        property_containers=[pc],
        thermal=True,
        state_spec='PH',
        StateSpecification=SimpleNamespace(PH='PH'),
    )
    backend = _IPRPhaseProperties(physics)
    raw = value_vector([float('nan')] * 8)
    backend.evaluate(value_vector([5.0, 100.0]), raw)
    np.testing.assert_array_equal(raw, [1.0, 2.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0])


@pytest.mark.parametrize('thermal', [False, True])
def test_native_phase_aggregation(thermal):
    from darts.engines import pipe_ipr_thermodynamics

    raw = RawProperties([0.25, 2.0, 0.1, 100.0, 0.75, 8.0, 0.9, -20.0])
    backend = pipe_ipr_thermodynamics(raw, 2, thermal)
    values = value_vector([0.0, 0.0])
    backend.evaluate(value_vector([5.0, 300.0]), values)
    np.testing.assert_allclose(values, [6.5, -8.0 if thermal else 0.0])


@pytest.mark.parametrize(
    'fields',
    [[1.0, 0.0, 1.0, 0.0], [1.0, 2.0, 1.0, float('nan')], [-1.0, 2.0, 1.0, 0.0]],
)
def test_native_invalid_phase_properties_are_rejected(fields):
    from darts.engines import pipe_ipr_thermodynamics

    raw = RawProperties(fields)
    backend = pipe_ipr_thermodynamics(raw, 1, True)
    with pytest.raises(ValueError, match='phase properties'):
        backend.evaluate(value_vector([5.0, 300.0]), value_vector([0.0, 0.0]))
