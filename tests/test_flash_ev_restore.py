"""Flash results restored from a flash-store row make the DARTSFlash results, from which the EoS property evaluators
(``EoSPhysics.get_*_from_flash()``) read the phase EoS and root, those of the restored state."""

import numpy as np
import pytest
from dartsflash.components import CompData
from dartsflash.libflash import EoS, FlashResults
from dartsflash.mixtures import DARTSFlash, Mixture

from darts.physics.base.physics import PhysicsBase
from darts.physics.base.property_container import PropertyContainer
from darts.physics.properties.eos_properties import EoSDensity, EoSEnthalpy

pytestmark = pytest.mark.skipif(
    not hasattr(FlashResults, "set_flash_results"),
    reason="dartsflash does not expose FlashResults.set_flash_results()",
)

PRESSURE, TEMPERATURE = 50.0, 300.0


def make_container():
    comp_data = CompData(["C1", "nC4"], setprops=True)
    mixture = Mixture(comp_data)
    mixture.set_vl_eos("PR", root_order=[EoS.MAX, EoS.MIN])
    mixture.init_flash(flash_type=DARTSFlash.FlashType.PTFlash)

    pc = PropertyContainer(
        phases_name=["V", "L"],
        components_name=["C1", "nC4"],
        Mw=comp_data.Mw,
        temperature=TEMPERATURE,
    )
    pc.flash_ev = {PhysicsBase.StateSpecification.PT: mixture}
    pc.state_spec = PhysicsBase.StateSpecification.PT
    getter = lambda: pc.flash_ev[pc.state_spec].get_flash_results()  # noqa: E731
    pc.density_ev = {
        "V": EoSDensity(mixture, 0, getter),
        "L": EoSDensity(mixture, 1, getter),
    }
    pc.enthalpy_ev = {
        "V": EoSEnthalpy(mixture, 0, getter),
        "L": EoSEnthalpy(mixture, 1, getter),
    }
    return pc


def phase_properties(pc):
    return [
        (
            pc.density_ev[ph].evaluate(pc.pressure, pc.temperature, pc.x[j]),
            pc.enthalpy_ev[ph].evaluate(pc.pressure, pc.temperature, pc.x[j]),
        )
        for j, ph in enumerate(pc.phases_name)
        if pc.nu[j] > 0
    ]


def test_restored_row_sets_flash_ev_results():
    pc = make_container()

    state_two_phase = [PRESSURE, 0.5]
    state_one_phase = [2 * PRESSURE, 1e-6]

    pc.evaluate_flash(state_two_phase)
    nu, x = pc.nu.copy(), pc.x.copy()
    reference = phase_properties(pc)
    flash_results = pc.flash_ev[pc.state_spec].get_flash_results()
    eos_idx, root_type = list(flash_results.eos_idx), list(flash_results.root_type)
    assert len(reference) == 2
    row = np.zeros(pc.flash_row_width())
    pc.get_flash_snapshot(row)

    # The DARTSFlash holds the results of another state when the row is restored
    pc.evaluate_flash(state_one_phase)
    pc.set_flash_results(row, state_two_phase)
    results = pc.flash_results  # what the EoS property evaluators read
    assert results is not None
    assert results.pressure == pytest.approx(PRESSURE)
    assert list(results.nu) == pytest.approx(list(nu))
    assert list(results.X) == pytest.approx(list(x.ravel()))
    assert list(results.eos_idx) == eos_idx
    assert list(results.root_type) == root_type
    assert np.allclose(phase_properties(pc), reference, rtol=1e-12)


def test_restored_ph_row_sets_flash_results():
    S = PhysicsBase.StateSpecification
    comp_data = CompData(["C1", "nC4"], setprops=True)
    ph_flash = Mixture(comp_data)
    ph_flash.set_vl_eos("PR", root_order=[EoS.MAX, EoS.MIN])
    pt_flash = ph_flash.get_copy()
    ph_flash.init_flash(flash_type=DARTSFlash.FlashType.PHFlash)
    pt_flash.init_flash(flash_type=DARTSFlash.FlashType.PTFlash)

    pc = PropertyContainer(
        phases_name=["V", "L"],
        components_name=["C1", "nC4"],
        Mw=comp_data.Mw,
        temperature=None,
    )
    pc.flash_ev = {S.PT: pt_flash, S.PH: ph_flash}
    pc.state_spec = S.PH
    getter = lambda: pc.flash_results  # noqa: E731
    pc.density_ev = {
        ph: EoSDensity(ph_flash, j, getter) for j, ph in enumerate(pc.phases_name)
    }
    pc.enthalpy_ev = {
        ph: EoSEnthalpy(ph_flash, j, getter) for j, ph in enumerate(pc.phases_name)
    }

    def enthalpy_at(z, p):  # molar enthalpy of the mixture of a PT flash at TEMPERATURE
        pc.run_flash(p, TEMPERATURE, z, S.PT)
        return sum(
            pc.nu[j] * pc.enthalpy_ev[ph].evaluate(p, TEMPERATURE, pc.x[j])
            for j, ph in enumerate(pc.phases_name)
            if pc.nu[j] > 0
        )

    state_two_phase = [PRESSURE, 0.5, enthalpy_at([0.5, 0.5], PRESSURE)]
    state_one_phase = [
        2 * PRESSURE,
        1 - 1e-6,
        enthalpy_at([1 - 1e-6, 1e-6], 2 * PRESSURE),
    ]

    pc.evaluate_flash(state_two_phase)
    reference = phase_properties(pc)
    assert len(reference) == 2
    row = np.zeros(pc.flash_row_width())
    pc.get_flash_snapshot(row)

    pc.evaluate_flash(state_one_phase)
    pc.set_flash_results(row, state_two_phase)
    assert pc.temperature == pytest.approx(TEMPERATURE)
    assert np.allclose(phase_properties(pc), reference, rtol=1e-10)
